"""DeepSpot spot 级训练共用的路径、划分和数据加载配置。"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/her2st.json"
ENCODERS = ("inception", "uni")
DATASETS = ("her2st", "visium_breast_v1")
MODEL_OPTIONS = ("lr", "weight_decay", "loss_func", "p", "n_ensemble")


def load_config(path=CONFIG_PATH):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("配置文件必须包含一个 JSON 对象。")
    if path.resolve() != CONFIG_PATH and config.keys() <= {"epochs", "batch_size", "model"}:
        config = {**load_config(), "dataset": "her2st", **config}
    dataset = config.setdefault("dataset", "her2st")
    if dataset not in DATASETS:
        raise ValueError(f"dataset 必须是 {' 或 '.join(DATASETS)}。")
    if config["encoder"] not in ENCODERS:
        raise ValueError("encoder 必须是 inception 或 uni。")
    for key in ("epochs", "batch_size", "target_genes"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} 必须是正整数。")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed 必须是介于 0 和 2^32 - 1 之间的整数。")
    if type(config["evaluate_each_epoch"]) is not bool:
        raise ValueError("evaluate_each_epoch 必须是 true 或 false。")
    if not isinstance(config["model"], dict):
        raise ValueError("model 必须是 JSON 对象。")
    reserved = config["model"].keys() & {"input_size", "output_size", "scaler", "random_seed"}
    if reserved:
        raise ValueError(f"model 中的 {', '.join(sorted(reserved))} 由数据和 seed 决定。")
    for key in ("spot_diameter_px", "spot_spacing_px"):
        value = config["predict"][key]
        if value is not None and (type(value) is not int or value < (3 if key == "spot_diameter_px" else 1)):
            raise ValueError(f"predict.{key} 无效。")
    for encoder in ENCODERS:
        options = config["encoders"][encoder]
        count = options["feature_batch_size"]
        if type(count) is not int or count < 1:
            raise ValueError(f"encoders.{encoder}.feature_batch_size 必须是正整数。")
        count = options["inference_batch_tiles"]
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError(f"encoders.{encoder}.inference_batch_tiles 必须是正整数或 null。")
        for key in ("prepared_dir", "model_dir"):
            if not isinstance(options[key], str) or not options[key].strip():
                raise ValueError(f"encoders.{encoder}.{key} 必须是路径。")
            if dataset != "her2st":
                path_value = options[dataset][key]
                if not isinstance(path_value, str) or not path_value.strip():
                    raise ValueError(f"encoders.{encoder}.{dataset}.{key} 必须是路径。")
    for name, path_value in (("data_dir", config["data_dir"]),
                             ("encoders.uni.weights_path", config["encoders"]["uni"]["weights_path"])):
        if not isinstance(path_value, str) or not path_value.strip():
            raise ValueError(f"{name} 必须是路径。")
    if dataset != "her2st":
        options = config[dataset]
        if not isinstance(options["data_dir"], str) or not options["data_dir"].strip():
            raise ValueError(f"{dataset}.data_dir 必须是路径。")
        prefix = options["sample_prefix"]
        if not isinstance(prefix, str) or not prefix.replace("_", "").isalnum():
            raise ValueError(f"{dataset}.sample_prefix 必须是文件名前缀。")
        fraction = options["min_gene_detection_fraction"]
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError(f"{dataset}.min_gene_detection_fraction 必须大于 0 且不超过 1。")
        fraction = options.setdefault("test_fraction", 0.2)
        if type(fraction) not in (int, float) or not 0 <= fraction < 1:
            raise ValueError(f"{dataset}.test_fraction 必须大于或等于 0 且小于 1。")
    return config


def cli_config(parser, path):
    try:
        return load_config(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"无法读取配置 {path}：{exc}")


def dataset_paths(config, encoder):
    dataset = config.get("dataset", "her2st")
    paths = config["encoders"][encoder]
    if dataset == "her2st":
        data = config["data_dir"]
    else:
        data = config[dataset]["data_dir"]
        paths = paths[dataset]
    return ROOT / data, ROOT / paths["prepared_dir"], ROOT / paths["model_dir"]


def encoder_weights(encoder, config=None):
    if encoder != "uni":
        return None
    config = load_config() if config is None else config
    weights = (ROOT / config["encoders"][encoder]["weights_path"]).resolve()
    if weights.is_file():
        return weights
    legacy = ROOT / "weights/uni/pytorch_model.bin"
    if weights == ROOT / "model/weights/uni/pytorch_model.bin" and legacy.is_file():
        return legacy
    raise ValueError(f"未找到官方 UNI 权重：{weights}")


def load_manifest(directory, *, expected_dataset=None, expected_test_fraction=None):
    missing = [name for name in ("split.csv", "genes.csv") if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"{directory} 的预处理尚未完成，缺少 {', '.join(missing)}。"
                         "请先运行 preprocess.py，或用 --prepared-dir 指向已有的预处理目录。")
    with (directory / "split.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    datasets = {row.get("dataset", "her2st") for row in rows}
    if len(datasets) != 1:
        raise ValueError("划分表必须对应一个数据集。")
    dataset, = datasets
    if dataset not in DATASETS:
        raise ValueError(f"不支持的数据集：{dataset}")
    if expected_dataset is not None and dataset != expected_dataset:
        raise ValueError(f"预处理数据集为 {dataset}，训练配置为 {expected_dataset}。")
    train = {row["sample_id"]: int(row["spots"]) for row in rows if row["split"] == "train"}
    test = {row["sample_id"]: int(row["spots"]) for row in rows if row["split"] == "test"}
    with (directory / "genes.csv").open(encoding="utf-8", newline="") as stream:
        genes = [row["gene_name"] for row in csv.DictReader(stream)]
    if dataset == "her2st" and (len(rows) != 36 or len(train) != 32 or len(test) != 4 or train.keys() & test.keys()):
        raise ValueError("预处理目录必须包含互不重复的 32 张训练切片和 4 张测试切片。")
    if dataset == "visium_breast_v1":
        if len(train) != 1 or len(test) > 1 or len(rows) != len(train) + len(test) or train.keys() & test.keys():
            raise ValueError("Visium 乳腺癌划分表应包含 1 个训练区域和至多 1 个独立的测试区域。")
        if expected_test_fraction is not None:
            fractions = {float(row.get("test_fraction", 0)) for row in rows}
            if fractions != {expected_test_fraction} or bool(test) != (expected_test_fraction > 0):
                raise ValueError("Visium 预处理的测试划分与 test_fraction 配置不一致，请重新运行 preprocess.py。")
    if any(spots < 1 for spots in (*train.values(), *test.values())):
        raise ValueError("每张切片必须包含至少一个 spot。")
    if not genes or any(not gene for gene in genes) or len(set(genes)) != len(genes):
        raise ValueError("基因清单必须包含非空且不重复的基因。")
    return train, test, genes


def feature_dimension(directory, slides, encoder=None):
    import numpy as np

    encoder = load_config()["encoder"] if encoder is None else encoder
    first = None
    for sample, expected in slides.items():
        location = directory / "data/image_features" / encoder / sample
        features = list(location.glob("*.npy"))
        if len(features) != expected or not features:
            raise ValueError(f"{sample} 的 {encoder} 特征文件数量与划分表不符：{location}")
        if first is None:
            first = features[0]
    return np.load(first, mmap_mode="r").shape[-1]


def load_spots(directory, samples, normalize=None, encoder=None, n_genes=None):
    import numpy as np
    from deepspot.spot import DeepSpotDataLoader

    encoder = load_config()["encoder"] if encoder is None else encoder
    n_genes = len(load_manifest(directory)[2]) if n_genes is None else n_genes
    return DeepSpotDataLoader(
        out_folder=str(directory),
        samples=list(samples),
        genes_to_keep=np.arange(n_genes),
        morphology_model_name=encoder,
        spot_context="spot_subspot_neighbors",
        radius_neighbors=1,
        normalize=normalize,
    )
