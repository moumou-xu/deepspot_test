"""在配置的数据集上训练 DeepSpot 并保存检查点。"""

import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import lightning as L
import numpy as np
import torch

from _her2st_data import (
    CONFIG_PATH, ENCODERS, MODEL_OPTIONS, cli_config, dataset_paths, feature_dimension, load_config, load_manifest,
    load_spots,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=ENCODERS, help="覆盖配置中的图像特征编码器")
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="训练数据和编码器配置文件")
    parser.add_argument("--epochs", type=int, help="覆盖配置文件的训练轮次")
    parser.add_argument("--batch-size", type=int, help="覆盖配置文件的批次大小")
    parser.add_argument("--skip-evaluation", action="store_true", help="省略逐轮测试并保存最后权重")
    args = parser.parse_args()
    config = cli_config(parser, args.config)
    epochs = config["epochs"] if args.epochs is None else args.epochs
    batch_size = config["batch_size"] if args.batch_size is None else args.batch_size
    if min(epochs, batch_size) < 1:
        parser.error("轮次和批次大小必须为正整数。")
    encoder = args.encoder or config["encoder"]
    _, configured_prepared, configured_output = dataset_paths(config, encoder)
    prepared = (args.prepared_dir or configured_prepared).resolve()
    output = (args.output_dir or configured_output).resolve()
    if output.exists() and not output.is_dir():
        parser.error(f"训练输出路径必须是目录：{output}")

    train_model(prepared, output, epochs, batch_size, encoder=encoder, run_epoch_tests=not args.skip_evaluation,
                config=config)


def train_model(prepared, output, epochs, batch_size, *, encoder=None, model_options=None, run_epoch_tests=True,
                config=None):
    from deepspot.spot import DeepSpot

    config = load_config() if config is None else config
    encoder = config["encoder"] if encoder is None else encoder
    model_options = config["model"] if model_options is None else model_options
    seed = config["seed"]
    dataset = config.get("dataset", "her2st")
    test_fraction = config[dataset]["test_fraction"] if dataset == "visium_breast_v1" else None
    train, test, genes = load_manifest(prepared, expected_dataset=dataset, expected_test_fraction=test_fraction)
    run_epoch_tests = run_epoch_tests and config["evaluate_each_epoch"] and bool(test)
    if len(genes) != config["target_genes"]:
        raise ValueError(f"预处理结果有 {len(genes)} 个基因，配置要求 {config['target_genes']} 个。")
    input_size = feature_dimension(prepared, train, encoder)
    print(f"{dataset} | 图像编码器 {encoder}，特征维度 {input_size}", flush=True)
    if dataset == "visium_breast_v1" and test:
        print(f"Visium 1 张切片 | 训练 {sum(train.values()):,} 个 spot，"
              f"测试 {sum(test.values()):,} 个 spot，{len(genes)} 个基因", flush=True)
    elif not test:
        print(f"仅训练 | {len(train)} 张切片，{sum(train.values()):,} 个 spot，{len(genes)} 个基因", flush=True)
    L.seed_everything(seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    training = load_spots(prepared, train, normalize="standard", encoder=encoder, n_genes=len(genes))
    loader = torch.utils.data.DataLoader(range(len(training)), batch_size=batch_size, shuffle=True,
                                         collate_fn=training.collate_batch)
    model = DeepSpot(input_size=input_size, output_size=len(genes), scaler=training.scaler, random_seed=seed,
                     **model_options)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".training-") as directory:
        staged = Path(directory)
        checkpoint = staged / "deepspot.ckpt"
        epoch_test = None
        if run_epoch_tests:
            feature_dimension(prepared, test, encoder)
            epoch_test = EpochTest(prepared, test, batch_size, checkpoint, encoder, len(genes), seed)
        interrupt_checkpoint = SaveOnInterrupt(checkpoint)
        callbacks = [epoch_test if epoch_test is not None else interrupt_checkpoint]
        train_pcc = None
        if not test:
            train_pcc = EpochTrainPCC(training, batch_size, seed)
            callbacks.append(train_pcc)
        trainer = L.Trainer(max_epochs=epochs, logger=False, enable_checkpointing=False,
                            enable_progress_bar=epoch_test is None and train_pcc is None, callbacks=callbacks)
        interrupted = False
        try:
            trainer.fit(model, loader)
        except (KeyboardInterrupt, SystemExit) as exc:
            if isinstance(exc, SystemExit) and not trainer.interrupted:
                raise
            if epoch_test is not None and epoch_test.best is None:
                raise
            if epoch_test is None and interrupt_checkpoint.epoch is None:
                raise
            interrupted = True

        best = epoch_test.best if epoch_test is not None else None
        best_model = None
        if best is not None:
            checkpoint, best_model = best
            checkpoint_epoch = best_model["epoch"]
        elif interrupted:
            checkpoint_epoch = interrupt_checkpoint.epoch
        else:
            checkpoint_path = trainer.strategy.broadcast(checkpoint)
            trainer.save_checkpoint(checkpoint_path, weights_only=False)
            checkpoint_epoch = trainer.current_epoch
        if not trainer.is_global_zero:
            return

        model_settings = {key: model.hparams[key] for key in MODEL_OPTIONS
                          if key in model.hparams}
        model_settings["optimizer"] = type(trainer.optimizers[0]).__name__
        model_settings["trainable_params"] = sum(param.numel() for param in model.parameters() if param.requires_grad)
        for name in ("split.csv", "genes.csv"):
            shutil.copyfile(prepared / name, staged / name)
        with (staged / "training_loss.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("batch", "loss"))
            writer.writerows(enumerate(model.training_loss, start=1))
        (staged / "run.json").write_text(json.dumps({
            "dataset": dataset, "seed": seed, "epochs": epochs, "batch_size": batch_size, "encoder": encoder,
            "batches_per_epoch": int(trainer.num_training_batches), "model": model_settings,
            "epoch_train_metrics": train_pcc.history if train_pcc is not None else [],
            "epoch_test_metrics": epoch_test.history if epoch_test is not None else [],
            "best_model": best_model,
            "checkpoint_epoch": checkpoint_epoch,
            "interrupted": interrupted,
            "targets": len(genes), "prepared_dir": str(prepared), "resampling": False,
            "normalization": "log1p counts per 10,000; train-only target standardization",
        }, indent=2), encoding="utf-8")
        for name in ("split.csv", "genes.csv", "training_loss.csv", "run.json"):
            (staged / name).replace(output / name)
        checkpoint.replace(output / "deepspot.ckpt")
    if interrupted:
        print("训练已中断，已保留最佳检查点。" if best_model else "训练已中断，已保存当前检查点。", flush=True)
    print(f"模型已保存：{output / 'deepspot.ckpt'}", flush=True)
    if best_model is not None:
        pearson_text = metric_text(best_model["pearson"])
        print(f"最佳轮次：Epoch {best_model['epoch']} | Pearson={pearson_text}，MAE={best_model['mae']:.4f}", flush=True)


class SaveOnInterrupt(L.Callback):
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.epoch = None

    def on_exception(self, trainer, pl_module, exception):
        if isinstance(exception, KeyboardInterrupt) and trainer.global_step > 0:
            checkpoint = trainer.strategy.broadcast(self.checkpoint)
            trainer.save_checkpoint(checkpoint, weights_only=False)
            self.epoch = trainer.current_epoch + 1


class EpochTrainPCC(L.Callback):
    def __init__(self, training, batch_size, seed):
        generator = torch.Generator().manual_seed(seed)
        loader = torch.utils.data.DataLoader(range(len(training)), batch_size=batch_size,
                                             collate_fn=training.collate_batch, generator=generator)
        truth = training.scaler.inverse_transform(training.transcriptomics_df.to_numpy(dtype=np.float64))
        self.batches = [(loader, truth)]
        self.history = []

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        pearson = evaluate_spot_batches(pl_module, self.batches)["pearson"]
        self.history.append({"epoch": epoch, "pearson": pearson})
        loss = trainer.callback_metrics.get("train_epoch")
        loss_text = f"{loss:.4f}" if loss is not None else "N/A"
        print(f"Epoch {epoch}/{trainer.max_epochs} | 训练 loss={loss_text} | 训练 PCC={metric_text(pearson)}",
              flush=True)


class EpochTest(L.Callback):
    def __init__(self, prepared, samples, batch_size, checkpoint, encoder=None, n_genes=None, seed=None):
        self.checkpoint = checkpoint
        self.best = None
        self.test_data = spot_batches(prepared, samples, batch_size, encoder, n_genes, seed)
        self.history = []

    def on_train_epoch_end(self, trainer, pl_module):
        selection = None
        if trainer.is_global_zero:
            metrics = self.report_epoch(trainer, pl_module)
            if self.best is None or checkpoint_score(metrics) > checkpoint_score(self.best[1]):
                candidate = self.checkpoint.with_name(f"epoch-{metrics['epoch']}.ckpt")
                selection = (candidate, metrics)
        selection = trainer.strategy.broadcast(selection)
        if selection is not None:
            trainer.save_checkpoint(selection[0], weights_only=False)
            previous, self.best = self.best, selection
            if previous is not None and trainer.is_global_zero:
                previous[0].unlink(missing_ok=True)

    def report_epoch(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        metrics = {"epoch": epoch, **evaluate_spot_batches(pl_module, self.test_data)}
        self.history.append(metrics)
        pearson_text = metric_text(metrics["pearson"])
        loss = trainer.callback_metrics.get("train_epoch")
        loss_text = f"{loss:.4f}" if loss is not None else "N/A"
        print(f"Epoch {epoch}/{trainer.max_epochs} | 训练 loss={loss_text} | "
              f"测试 PCC={pearson_text}，MAE={metrics['mae']:.4f}", flush=True)
        return metrics


def spot_batches(prepared, samples, batch_size, encoder=None, n_genes=None, seed=None):
    batches = []
    generator = torch.Generator().manual_seed(load_config()["seed"] if seed is None else seed)
    for sample in samples:
        spots = load_spots(prepared, [sample], encoder=encoder, n_genes=n_genes)
        loader = torch.utils.data.DataLoader(range(len(spots)), batch_size=batch_size,
                                             collate_fn=spots.collate_batch, generator=generator)
        batches.append((loader, spots.transcriptomics_df.to_numpy(dtype=np.float64)))
    return batches


def evaluate_spot_batches(model, batches):
    scores = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for loader, truth in batches:
                predictions = []
                for inputs, _ in loader:
                    inputs = [part.to(model.device) for part in inputs]
                    predictions.append(model(inputs).cpu().numpy())
                observed_scale = model.inverse_transform(np.concatenate(predictions)).astype(np.float64)
                scores.append(spot_metrics(observed_scale, truth))
    finally:
        model.train(was_training)
    correlations = [pearson for pearson, _ in scores if pearson is not None]
    return {"pearson": mean(correlations) if correlations else None, "mae": mean(mae for _, mae in scores)}


def metric_text(value):
    return f"{value:.4f}" if value is not None else "N/A"


def checkpoint_score(metrics):
    pearson = metrics["pearson"]
    return (pearson if pearson is not None else -np.inf, -metrics["mae"])


def spot_metrics(prediction, truth):
    if prediction.shape != truth.shape:
        raise ValueError(f"预测和实测表达的形状不一致：{prediction.shape} / {truth.shape}")
    if not (np.isfinite(prediction).all() and np.isfinite(truth).all()):
        raise ValueError("预测或实测表达包含 NaN、无穷值。")

    valid = (np.ptp(prediction, axis=0) > 0) & (np.ptp(truth, axis=0) > 0)
    pearson = None
    if valid.any():
        predicted = prediction[:, valid] - prediction[:, valid].mean(axis=0)
        observed = truth[:, valid] - truth[:, valid].mean(axis=0)
        denominator = np.linalg.norm(predicted, axis=0) * np.linalg.norm(observed, axis=0)
        pearson = float(((predicted * observed).sum(axis=0) / denominator).mean())
    mae = float(np.abs(prediction - truth).mean())
    return pearson, mae


if __name__ == "__main__":
    main()
