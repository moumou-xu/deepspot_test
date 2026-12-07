"""汇总已训练 DeepSpot 模型的训练配置和损失记录。"""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

from _her2st_data import CONFIG_PATH, cli_config, dataset_paths, load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="训练数据和编码器配置文件")
    parser.add_argument("--model-dir", type=Path, help="覆盖配置中的训练产物目录")
    parser.add_argument("--output", type=Path, help="另存逐轮训练与测试指标的 CSV 路径")
    args = parser.parse_args()
    config = cli_config(parser, args.config)
    _, _, configured_output = dataset_paths(config, config["encoder"])
    model_dir = args.model_dir or configured_output
    try:
        evaluate_training_run(model_dir, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


def evaluate_training_run(model_dir, output=None):
    checkpoint = model_dir / "deepspot.ckpt"
    if not checkpoint.is_file():
        raise ValueError(f"未找到训练检查点：{checkpoint}。请用 --model-dir 指定训练输出目录。")

    run = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
    train, test, genes = load_manifest(model_dir)
    spots = sum(train.values())
    batch_size = run["batch_size"]
    if spots < 1 or batch_size < 1:
        raise ValueError("训练 spot 数和批次大小必须为正数。")
    batches_per_epoch = run.get("batches_per_epoch", (spots + batch_size - 1) // batch_size)
    if batches_per_epoch < 1:
        raise ValueError("每轮训练批次数必须为正数。")

    with (model_dir / "training_loss.csv").open(encoding="utf-8", newline="") as stream:
        losses = [float(row["loss"]) for row in csv.DictReader(stream)]
    if not losses or not all(isfinite(loss) for loss in losses):
        raise ValueError("训练损失记录为空或包含 NaN、无穷值。")

    test_metrics = {row["epoch"]: row for row in run.get("epoch_test_metrics", [])}
    rows = summarize_epochs(losses, batches_per_epoch, test_metrics)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(f"训练模型：{checkpoint.resolve()}")
    if best_model := run.get("best_model"):
        pearson = best_model["pearson"]
        pearson_text = f"{pearson:.4f}" if pearson is not None else "N/A"
        print(f"保存轮次：第 {best_model['epoch']} 轮，选模 Pearson={pearson_text}，MAE={best_model['mae']:.4f}")
    elif "checkpoint_epoch" in run:
        print(f"保存轮次：第 {run['checkpoint_epoch']} 轮")
    if run.get("dataset") == "visium_breast_v1" and test:
        summary = f"Visium 1 张切片，训练 {spots:,} 个 spot，测试 {sum(test.values()):,} 个 spot"
    else:
        summary = f"训练 {len(train)} 张切片、{spots:,} 个 spot"
        if test:
            summary += f"，测试 {len(test)} 张切片、{sum(test.values()):,} 个 spot"
    print(summary)
    print(f"目标基因 {len(genes)} 个，编码器 {run.get('encoder', '未记录')}，种子 {run.get('seed', '未记录')}")
    print(f"配置 {run['epochs']} 轮，batch size {batch_size}，每轮 {batches_per_epoch} 批，共记录 {len(losses):,} 批")
    if run.get("model"):
        settings = "，".join(f"{key}={value}" for key, value in run["model"].items())
        print(f"模型配置 {settings}")

    print_epoch_rows(rows, show_test=bool(test_metrics))
    print_loss_trend(rows)
    print(f"首批 loss={losses[0]:.6f}，末批 loss={losses[-1]:.6f}，最低批次 loss={min(losses):.6f}")
    if not test_metrics:
        print("该训练记录未保存逐轮测试指标。")
    if output is not None:
        print(f"训练损失汇总已保存：{output.resolve()}")


def summarize_epochs(losses, batches_per_epoch, test_metrics):
    rows = []
    previous_loss = None
    for epoch, start in enumerate(range(0, len(losses), batches_per_epoch), start=1):
        batch_losses = losses[start:start + batches_per_epoch]
        average_loss = mean(batch_losses)
        test = test_metrics.get(epoch, {})
        rows.append({
            "epoch": epoch, "logged_batches": len(batch_losses), "batches_per_epoch": batches_per_epoch,
            "mean_batch_loss": average_loss, "std_batch_loss": pstdev(batch_losses),
            "min_batch_loss": min(batch_losses), "max_batch_loss": max(batch_losses),
            "loss_change": average_loss - previous_loss if previous_loss is not None else None,
            "test_pearson": test.get("pearson"), "test_mae": test.get("mae"),
        })
        previous_loss = average_loss
    return rows


def print_epoch_rows(rows, show_test):
    header = f"{'Epoch':>5}  {'Batches':>9}  {'Mean loss':>10}  {'Std':>10}  {'Min':>10}  {'Max':>10}  {'Δ loss':>10}"
    if show_test:
        header += f"  {'Pearson':>8}  {'MAE':>8}"
    print(f"\n{header}")
    for row in rows:
        batches = f"{row['logged_batches']}/{row['batches_per_epoch']}"
        change = row["loss_change"]
        delta = f"{change:+.6f}" if change is not None else "-"
        line = (f"{row['epoch']:>5}  {batches:>9}  {row['mean_batch_loss']:>10.6f}  {row['std_batch_loss']:>10.6f}  "
                f"{row['min_batch_loss']:>10.6f}  {row['max_batch_loss']:>10.6f}  {delta:>10}")
        if show_test:
            pearson = row["test_pearson"]
            mae = row["test_mae"]
            pearson_text = f"{pearson:.4f}" if pearson is not None else "-"
            mae_text = f"{mae:.4f}" if mae is not None else "-"
            line += f"  {pearson_text:>8}  {mae_text:>8}"
        print(line)


def print_loss_trend(rows):
    complete = [row for row in rows if row["logged_batches"] == row["batches_per_epoch"]]
    print(f"\n完整记录 {len(complete)} 轮。")
    if not complete:
        return

    best = min(complete, key=lambda row: row["mean_batch_loss"])
    print(f"完整轮最低平均 loss={best['mean_batch_loss']:.6f}（第 {best['epoch']} 轮）")
    if len(complete) > 1:
        first = complete[0]["mean_batch_loss"]
        last = complete[-1]["mean_batch_loss"]
        change = last - first
        relative = f"（{change / first:+.2%}）" if first else ""
        last_change = last - complete[-2]["mean_batch_loss"]
        print(f"首末完整轮平均 loss：{first:.6f} → {last:.6f}，变化 {change:+.6f}{relative}")
        print(f"最近两个完整轮平均 loss 变化 {last_change:+.6f}")


if __name__ == "__main__":
    main()
