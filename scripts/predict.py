"""从一张 H&E 切片图像生成 spot 级空间基因表达预测。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from _her2st_data import CONFIG_PATH, cli_config, dataset_paths, encoder_weights, load_config, load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="H&E 切片图像路径")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="训练数据和编码器配置文件")
    parser.add_argument("--model-dir", type=Path, help="覆盖配置中的训练产物目录")
    parser.add_argument("--output", type=Path, help=".h5ad 输出路径，默认保存在输入图像旁")
    parser.add_argument("--spot-diameter-px", type=int, help="图像裁块直径，默认使用训练切片的中位值")
    parser.add_argument("--spot-spacing-px", type=int, help="虚拟 spot 中心间距，默认取裁块直径的两倍")
    args = parser.parse_args()
    config = cli_config(parser, args.config)
    options = config["predict"]
    _, _, configured_output = dataset_paths(config, config["encoder"])
    model_dir = args.model_dir or configured_output
    diameter = options["spot_diameter_px"] if args.spot_diameter_px is None else args.spot_diameter_px
    spacing = options["spot_spacing_px"] if args.spot_spacing_px is None else args.spot_spacing_px

    image_path = args.image.resolve()
    output = (args.output or image_path.with_name(f"{image_path.stem}_predicted_st.h5ad")).resolve()
    if not image_path.is_file():
        parser.error(f"未找到 H&E 图像：{image_path}")
    if output.suffix.lower() != ".h5ad" or output.is_dir() or output == image_path:
        parser.error("请指定独立的 .h5ad 输出文件路径。")
    if diameter is not None and diameter < 3:
        parser.error("裁块直径至少为 3 像素，供 DeepSpot 划分 3×3 子图块。")
    if spacing is not None and spacing < 1:
        parser.error("spot 间距必须为正数。")
    try:
        predict_slide(image_path, model_dir.resolve(), output, diameter, spacing, config=config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def training_spot_diameter(model_dir):
    with (model_dir / "split.csv").open(encoding="utf-8", newline="") as stream:
        diameters = [int(row["crop_pixels"]) for row in csv.DictReader(stream)
                     if row["split"] == "train" and row.get("crop_pixels")]
    if not diameters:
        raise ValueError("训练划分缺少裁图尺寸，请用 --spot-diameter-px 指定图上裁块直径。")
    return round(median(diameters))


def tissue_spots(image, diameter, spacing):
    import numpy as np
    import pandas as pd

    if min(image.width, image.height) < diameter:
        raise ValueError("图像小于裁块直径，请使用原分辨率图像或指定较小的 --spot-diameter-px。")
    scale = min(1.0, 1536 / max(image.width, image.height))
    preview = image.resize(scale) if scale < 1.0 else image
    pixels = np.frombuffer(preview.write_to_memory(), dtype=np.uint8).reshape(preview.height, preview.width, preview.bands)
    rgb = pixels[:, :, :3]
    tissue = (rgb.min(axis=2) < 220) & (np.ptp(rgb, axis=2) >= 12)
    if preview.hasalpha():
        tissue &= pixels[:, :, -1] > 127
    area_sum = np.pad(tissue.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32), ((1, 0), (1, 0)))

    rows = np.arange((image.height - diameter) % spacing // 2, image.height - diameter + 1, spacing)
    cols = np.arange((image.width - diameter) % spacing // 2, image.width - diameter + 1, spacing)
    top = rows * preview.height // image.height
    left = cols * preview.width // image.width
    bottom = ((rows + diameter) * preview.height + image.height - 1) // image.height
    right = ((cols + diameter) * preview.width + image.width - 1) // image.width
    colored_pixels = (area_sum[np.ix_(bottom, right)] - area_sum[np.ix_(top, right)]
                      - area_sum[np.ix_(bottom, left)] + area_sum[np.ix_(top, left)])
    row_index, col_index = np.nonzero(colored_pixels >= 0.2 * np.outer(bottom - top, right - left))
    if not len(row_index):
        raise ValueError("没有找到足够覆盖组织的虚拟 spot，请检查图像是否包含可见的 H&E 染色组织。")

    barcodes = [f"spot_{row}x{col}" for row, col in zip(row_index, col_index)]
    spots = pd.DataFrame({"x_array": row_index, "y_array": col_index,
                          "x_pixel": rows[row_index] + diameter // 2, "y_pixel": cols[col_index] + diameter // 2,
                          "barcode": barcodes, "sampleID": "slide"}, index=barcodes)
    return spots, rgb, scale


def predict_slide(image_path, model_dir, output, diameter=None, spacing=None, *, config=None):
    checkpoint = model_dir / "deepspot.ckpt"
    if not checkpoint.is_file():
        raise ValueError(f"未找到 DeepSpot 检查点：{checkpoint}。可用 --model-dir 指定训练输出目录。")
    _, _, genes = load_manifest(model_dir)
    diameter = training_spot_diameter(model_dir) if diameter is None else diameter
    spacing = 2 * diameter if spacing is None else spacing
    run_path = model_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    encoder_name = run.get("encoder", "inception")
    config = load_config() if config is None else config
    weights = encoder_weights(encoder_name, config)
    batch_tiles = config["encoders"].get(encoder_name, {}).get("inference_batch_tiles")

    import anndata as ad
    import numpy as np
    import pandas as pd
    import pyvips
    import torch
    from deepspot.spot import DeepSpot
    from deepspot.utils.utils_image import (
        get_morphology_model_and_preprocess,
        predict_spot_spatial_transcriptomics_from_image_path,
    )

    try:
        image = pyvips.Image.new_from_file(str(image_path))
    except pyvips.Error as exc:
        raise ValueError(f"无法打开 H&E 图像：{image_path}") from exc
    if image.format != "uchar" or image.bands not in (3, 4) or image.interpretation == "cmyk":
        raise ValueError("请使用 8 位 RGB 或 RGBA 的 H&E 图像。")
    spots, thumbnail, scale = tissue_spots(image, diameter, spacing)
    print(f"检测到 {len(spots)} 个虚拟 spot，裁块直径 {diameter}px，中心间距 {spacing}px。", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepSpot.load_from_checkpoint(checkpoint, map_location=device, weights_only=False).to(device).eval()
    if model.hparams.output_size != len(genes):
        raise ValueError("检查点的输出维度与训练目录中的基因清单不一致。")
    encoder, preprocess, features = get_morphology_model_and_preprocess(encoder_name, device, model_path=weights)
    if model.hparams.input_size != features:
        raise ValueError("图像编码器的特征维度与检查点不一致。")
    encoder = encoder.to(device, memory_format=torch.channels_last).eval()
    coordinates = ad.AnnData(obs=spots)
    expression = predict_spot_spatial_transcriptomics_from_image_path(
        str(image_path), coordinates, diameter, 9, preprocess, encoder, model, device, neighbor_radius=1,
        batch_tiles=batch_tiles,
    )
    expression = np.asarray(expression, dtype=np.float32).reshape(len(spots), len(genes))

    result = ad.AnnData(expression, obs=spots.drop(columns="sampleID"), var=pd.DataFrame(index=genes))
    result.obsm["spatial"] = spots[["y_pixel", "x_pixel"]].to_numpy()
    result.uns["spatial"] = {"slide": {"images": {"hires": thumbnail}, "scalefactors": {
        "tissue_hires_scalef": scale, "spot_diameter_fullres": diameter,
    }}}
    result.uns["prediction"] = {"source_image": image_path.name, "checkpoint": str(checkpoint),
                                "encoder": encoder_name, "spot_grid": "virtual_square",
                                "spot_diameter_px": diameter, "spot_spacing_px": spacing,
                                "expression_scale": "log1p counts per 10000", "source": "model_prediction"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".slide-prediction-") as directory:
        staged = Path(directory) / output.name
        result.write_h5ad(staged, compression="gzip")
        staged.replace(output)
    print(f"已生成 {result.n_obs} 个 spot × {result.n_vars} 个基因的预测 ST：{output}")


if __name__ == "__main__":
    main()
