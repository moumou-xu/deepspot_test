"""将 HER2ST 或标准 Visium 的表达、坐标和图像转换成 DeepSpot 训练输入。"""

import argparse
import csv
import gzip
import json
import random
import shutil
import zlib
from pathlib import Path
from tempfile import mkdtemp

from filelock import FileLock, Timeout

from _her2st_data import CONFIG_PATH, ENCODERS, cli_config, dataset_paths, encoder_weights, load_config


def gzip_header(path):
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.readline()
            # Reading to EOF verifies that the gzip trailer and checksum are present.
            while stream.read(1024 * 1024):
                pass
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError(f"HER2ST 压缩文件不完整或已损坏：{path}。请重新上传这个文件。") from exc
    if not header:
        raise ValueError(f"HER2ST 输入表为空：{path}")
    return header.decode("utf-8-sig")


def prepare(data_dir, output_dir, feature_batch_size, encoder_name=None, *, config=None, existing_output=None):
    config = load_config() if config is None else config
    encoder_name = config["encoder"] if encoder_name is None else encoder_name
    if config.get("dataset", "her2st") == "visium_breast_v1":
        return prepare_visium(data_dir, output_dir, feature_batch_size, encoder_name, config, existing_output)
    count_paths = {p.name.removesuffix(".tsv.gz"): p for p in (data_dir / "count-matrices").glob("*.tsv.gz")}
    samples = sorted(count_paths)
    groups = {patient: [s for s in samples if s[0] == patient] for patient in sorted({s[0] for s in samples})}
    if len(samples) != 36 or len(groups) != 8:
        raise ValueError("预期 HER2ST 包含 36 张切片、8 位患者。")
    rng = random.Random(config["seed"])
    test = sorted(rng.choice(groups[patient]) for patient in rng.sample(list(groups), 4))
    train = [s for s in samples if s not in test]
    coord_paths = {sample: data_dir / "spot-selections" / f"{sample}_selection.tsv.gz" for sample in samples}
    headers = {}
    for sample in samples:
        headers[sample] = next(csv.reader([gzip_header(count_paths[sample])], delimiter="\t"))[1:]
        gzip_header(coord_paths[sample])
    shared = set.intersection(*(set(genes) for genes in headers.values()))
    n_genes = config["target_genes"]
    genes = [gene for gene in headers[train[0]] if gene in shared][:n_genes]
    if len(genes) != n_genes or len(set(genes)) != n_genes:
        raise ValueError(f"找不到 {n_genes} 个不重复的共有基因。")

    import numpy as np
    import pandas as pd
    import pyvips
    from deepspot.utils.utils_dataloader import spot_pitch

    tables = output_dir / "data"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gene_name": genes}).to_csv(output_dir / "genes.csv", index=False)
    encoder, transform, feature_dim, device = load_feature_encoder(encoder_name, config)
    split_rows = []

    for number, sample in enumerate(samples, start=1):
        counts = pd.read_csv(count_paths[sample], sep="\t", index_col=0,
                             dtype={gene: np.float32 for gene in headers[sample]})
        coord = pd.read_csv(coord_paths[sample], sep="\t")
        coord.index = coord["x"].astype(str) + "x" + coord["y"].astype(str)
        coord = coord.loc[counts.index].copy()
        spots = coord.rename(columns={"x": "x_array", "y": "y_array", "pixel_y": "x_pixel", "pixel_x": "y_pixel"})
        pitch = spot_pitch(spots[["x_pixel", "y_pixel"]].to_numpy())
        # ST 采样点直径约为中心间距的一半。crop_tile 接收图像的行、列。
        diameter = 2 * max(1, round(pitch / 4))
        image_path = data_dir / "images" / "HE" / f"{sample}.jpg"
        image = pyvips.Image.new_from_file(str(image_path))
        selected = counts.loc[:, genes]
        write_slice_tables(tables, sample, selected, counts.drop(columns=genes).sum(axis=1), spots)

        folder = tables / "image_features" / encoder_name / sample
        print(f"[{number}/36] {sample}", flush=True)
        clipped = extract_features(image, spots, diameter, folder, feature_batch_size,
                                   encoder, transform, feature_dim, device)
        split_rows.append({"sample_id": sample, "patient_id": sample[0],
                           "split": "test" if sample in test else "train", "spots": len(spots),
                           "crop_pixels": diameter, "edge_adjusted_spots": clipped})
    pd.DataFrame(split_rows).to_csv(output_dir / "split.csv", index=False)
    return train, test, genes, feature_dim


def visium_test_mask(spots, test_fraction):
    import numpy as np

    if not test_fraction:
        return np.zeros(len(spots), dtype=bool)
    # Keep each capture-array row intact and hold out the high-row end of the slide.
    rows, row_counts = np.unique(spots["x_array"], return_counts=True)
    train_sizes = row_counts.cumsum()[:-1]
    candidates = np.flatnonzero((train_sizes >= 2) & (len(spots) - train_sizes >= 2))
    if not len(candidates):
        raise ValueError("Visium 空间划分需要训练和测试区域各至少有 2 个 spot。")
    boundary = candidates[np.abs(train_sizes[candidates] - len(spots) * (1 - test_fraction)).argmin()]
    return spots["x_array"].to_numpy() >= rows[boundary + 1]


def read_visium_counts(data_dir, prefix, n_genes, min_detection, test_fraction):
    import h5py
    import numpy as np
    import pandas as pd
    from scipy.sparse import csc_matrix

    matrix_path = data_dir / f"{prefix}_filtered_feature_bc_matrix.h5"
    with h5py.File(matrix_path, "r") as source:
        matrix = source["matrix"]
        barcodes = pd.Index(matrix["barcodes"].asstr()[:])
        is_expression = matrix["features/feature_type"].asstr()[:] == "Gene Expression"
        names = pd.Index(matrix["features/name"].asstr()[:][is_expression])
        counts = csc_matrix((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                            shape=tuple(matrix["shape"][:])).T[:, is_expression].astype(np.float32)
    if not len(barcodes) or barcodes.has_duplicates:
        raise ValueError(f"表达矩阵缺少唯一的 spot 条码：{matrix_path}")

    names_and_columns = ["barcode", "in_tissue", "x_array", "y_array", "x_pixel", "y_pixel"]
    positions = pd.read_csv(data_dir / "spatial/tissue_positions_list.csv", header=None,
                            names=names_and_columns, index_col="barcode")
    if positions.index.has_duplicates:
        raise ValueError("Visium 坐标表包含重复条码。")
    spots = positions.reindex(barcodes)
    if spots.isna().any().any() or not spots["in_tissue"].eq(1).all():
        raise ValueError("Visium 过滤矩阵中的 spot 条码必须与组织内坐标一一匹配。")
    test = visium_test_mask(spots, test_fraction)
    counts.eliminate_zeros()
    totals = np.asarray(counts.sum(axis=1)).ravel()
    normalized = counts[~test].multiply((10000 / np.maximum(totals[~test], 1))[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    eligible = np.flatnonzero(
        (normalized.getnnz(axis=0) >= normalized.shape[0] * min_detection)
        & ~names.duplicated(keep=False) & (names != "")
    )
    if len(eligible) < n_genes:
        raise ValueError(f"Visium 中只找到 {len(eligible)} 个满足检出率和唯一命名条件的基因，需要 {n_genes} 个。")
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean**2
    selected = eligible[np.argsort(-variance[eligible], kind="stable")[:n_genes]]
    expression = pd.DataFrame(counts[:, selected].toarray(), index=barcodes, columns=names[selected])
    other_counts = totals - expression.sum(axis=1)
    return expression, other_counts, spots, test


def prepare_visium(data_dir, output_dir, feature_batch_size, encoder_name, config, existing_output):
    import pandas as pd
    import pyvips

    dataset = "visium_breast_v1"
    options = config[dataset]
    prefix = options["sample_prefix"]
    sample = prefix.replace("_", "")
    test_fraction = options["test_fraction"]
    image_path = data_dir / f"{prefix}_image.tif"
    if not image_path.is_file():
        raise ValueError(f"未找到全分辨率 H&E 图像：{image_path}")
    expression, other_counts, spots, test_mask = read_visium_counts(
        data_dir, prefix, config["target_genes"], options["min_gene_detection_fraction"], test_fraction,
    )
    scales = json.loads((data_dir / "spatial/scalefactors_json.json").read_text(encoding="utf-8"))
    diameter = round(scales["spot_diameter_fullres"])
    image = pyvips.Image.new_from_file(str(image_path), access="random")
    if image.format != "uchar" or image.bands not in (3, 4) or image.interpretation == "cmyk":
        raise ValueError("Visium 原图需要使用 8 位 RGB 或 RGBA。")
    tables = output_dir / "data"
    tables.mkdir(parents=True, exist_ok=True)
    genes = list(expression.columns)
    pd.DataFrame({"gene_name": genes}).to_csv(output_dir / "genes.csv", index=False)

    training_sample = f"{sample}Train" if test_fraction else sample
    testing_samples = []
    regions = [("train", training_sample, spots.loc[~test_mask])]
    legacy_features = None
    if test_fraction:
        testing_samples = [f"{sample}Test"]
        regions.append(("test", testing_samples[0], spots.loc[test_mask]))
        feature_root = (existing_output or output_dir) / "data/image_features" / encoder_name
        legacy_features = feature_root / sample
    print(f"{sample} | 训练 {len(spots) - test_mask.sum():,} 个 spot，测试 {test_mask.sum():,} 个 spot",
          flush=True)
    encoder, transform, feature_dim, device = load_feature_encoder(encoder_name, config)
    split_rows = []
    for split, region, region_spots in regions:
        barcodes = region_spots.index
        write_slice_tables(tables, region, expression.loc[barcodes], other_counts.loc[barcodes], region_spots)
        folder = tables / "image_features" / encoder_name / region
        clipped = extract_features(image, region_spots, diameter, folder, feature_batch_size,
                                   encoder, transform, feature_dim, device, legacy_features=legacy_features)
        split_rows.append({"dataset": dataset, "sample_id": region, "patient_id": sample, "split": split,
                           "spots": len(barcodes), "crop_pixels": diameter, "edge_adjusted_spots": clipped,
                           "test_fraction": test_fraction})
    pd.DataFrame(split_rows).to_csv(output_dir / "split.csv", index=False)
    return [training_sample], testing_samples, genes, feature_dim


def load_feature_encoder(encoder_name, config):
    import torch
    from deepspot.utils.utils_image import get_morphology_model_and_preprocess

    weights = encoder_weights(encoder_name, config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    encoder, transform, feature_dim = get_morphology_model_and_preprocess(encoder_name, device, model_path=weights)
    encoder = encoder.to(device, memory_format=torch.channels_last).eval()
    print(f"图像编码器 {encoder_name}，设备 {device}，特征维度 {feature_dim}", flush=True)
    return encoder, transform, feature_dim, device


def write_slice_tables(tables, sample, expression, other_counts, spots):
    import anndata as ad
    import pandas as pd

    for name in ("inputX", "h5ad"):
        (tables / name).mkdir(parents=True, exist_ok=True)
    selected = expression.assign(__other_counts__=other_counts)
    selected.index = selected.index.map(lambda barcode: f"{barcode}_{sample}")
    ad.AnnData(expression.to_numpy(), obs=spots[["x_array", "y_array", "x_pixel", "y_pixel"]],
               var=pd.DataFrame(index=expression.columns)).write_h5ad(tables / "h5ad" / f"{sample}.h5ad")
    selected.to_pickle(tables / "inputX" / f"{sample}.pkl")


def extract_features(image, spots, diameter, folder, feature_batch_size, encoder, transform, feature_dim, device,
                     *, legacy_features=None):
    import numpy as np
    import torch
    from tqdm import tqdm
    from deepspot.utils.utils_image import SpotTileDataset, compute_mini_tiles, crop_tile, tile_loader

    class SpotAndTiles(SpotTileDataset):
        def __getitem__(self, index):
            tile = crop_tile(self.image, self.x_pixel[index], self.y_pixel[index], self.diameter)
            return torch.stack([self.preprocess(patch) for patch in [tile, *compute_mini_tiles(tile, 9)]])

    if not 3 <= diameter <= min(image.height, image.width):
        raise ValueError(f"裁块直径 {diameter} 与图像尺寸不兼容。")
    rows = spots["x_pixel"].round().astype(int)
    cols = spots["y_pixel"].round().astype(int)
    half = diameter // 2
    ys = rows.clip(half, image.height - diameter + half)
    xs = cols.clip(half, image.width - diameter + half)
    clipped = int(((ys != rows) | (xs != cols)).sum())
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{barcode}.npy" for barcode in spots.index]
    if legacy_features is not None and legacy_features.is_dir():
        # A spot's image embedding does not depend on its split or expression panel.
        for path in paths:
            source = legacy_features / path.name
            if not path.is_file() and source.is_file():
                tmp = path.with_suffix(".tmp")
                shutil.copyfile(source, tmp)
                tmp.replace(path)
    pending = [index for index, path in enumerate(paths) if not path.is_file()]
    print(f"{folder.name}: {len(paths)} spots, patch {diameter}px, 待提取 {len(pending)}", flush=True)
    if not pending:
        return clipped
    patches = SpotAndTiles(None, ys.tolist(), xs.tolist(), diameter, transform)
    patches.image = image
    patches = torch.utils.data.Subset(patches, pending)
    offset = 0
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        batches = tile_loader(patches, feature_batch_size, device)
        for batch in tqdm(batches, desc=folder.name, disable=len(pending) < 1000):
            size = len(batch)
            tiles = batch.flatten(0, 1).to(device, memory_format=torch.channels_last, non_blocking=True)
            features = encoder(tiles).float().cpu().numpy().reshape(size, 10, feature_dim)
            if not np.isfinite(features).all():
                raise ValueError(f"{folder.name} 的图像特征包含 NaN 或无穷值。")
            for index, feature in zip(pending[offset:offset + size], features):
                path = paths[index]
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.save(stream, feature)
                tmp.replace(path)
            offset += size
    return clipped


def publish_prepared(staged, output_dir, previous, paths):
    saved = []
    published = []
    try:
        # Remove the old completion marker first and publish the new one last.
        for relative in paths:
            target = output_dir / relative
            if target.exists():
                backup = previous / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.replace(backup)
                saved.append(relative)
        for relative in reversed(paths):
            target = output_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / relative).replace(target)
            published.append(relative)
    except BaseException:
        for relative in reversed(published):
            (output_dir / relative).replace(staged / relative)
        for relative in reversed(saved):
            (previous / relative).replace(output_dir / relative)
        raise


def run_preprocessing(data_dir, output_dir, batch_size, encoder, config):
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(output_dir / ".preprocessing.lock"), timeout=0)
    try:
        with lock:
            if any((output_dir / name).exists() for name in ("run.json", "deepspot.ckpt")):
                raise ValueError(f"{output_dir} 是训练输出目录。请将预处理写入配置中的 prepared_dir。")
            if not (output_dir / "split.csv").exists() and not any(
                output_dir.glob(".preprocessing-*/previous/split.csv")
            ):
                prepare(data_dir, output_dir, batch_size, encoder, config=config)
                return

            work = Path(mkdtemp(prefix=".preprocessing-", dir=output_dir))
            staged = work / "prepared"
            previous = work / "previous"
            paths = ("split.csv", "genes.csv", "data/h5ad", "data/inputX", f"data/image_features/{encoder}")
            try:
                prepare(data_dir, staged, batch_size, encoder, config=config, existing_output=output_dir)
                publish_prepared(staged, output_dir, previous, paths)
            except BaseException:
                if any((previous / relative).exists() for relative in paths):
                    print(f"保留旧预处理备份：{previous}", flush=True)
                else:
                    shutil.rmtree(work)
                raise
            else:
                shutil.rmtree(work)
    except Timeout as exc:
        raise ValueError(f"已有预处理任务正在写入：{output_dir}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="训练数据和编码器配置文件")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--encoder", choices=ENCODERS, help="覆盖配置中的裁块图像编码器")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--feature-batch-size", type=int, help="覆盖配置中的每批 spot 数")
    args = parser.parse_args()
    config = cli_config(parser, args.config)
    encoder = args.encoder or config["encoder"]
    options = config["encoders"][encoder]
    batch_size = options["feature_batch_size"] if args.feature_batch_size is None else args.feature_batch_size
    if batch_size < 1:
        parser.error("特征提取批次大小必须大于零。")
    configured_data, configured_output, _ = dataset_paths(config, encoder)
    data_dir = (args.data_dir or configured_data).resolve()
    output_dir = (args.output_dir or configured_output).resolve()
    try:
        run_preprocessing(data_dir, output_dir, batch_size, encoder, config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"预处理完成：{output_dir}")


if __name__ == "__main__":
    main()
