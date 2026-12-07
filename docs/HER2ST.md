# Spot 级 DeepSpot 实验脚本

在项目根目录使用 `deepspot` 环境运行脚本。四个入口都读取 [统一配置](../configs/her2st.json)。`dataset` 决定数据集，当前设为 `visium_breast_v1`。配置中的相对路径以项目根目录为基准。

## 训练 Visium v1 乳腺癌切片

将过滤后的表达 H5、全分辨率 H&E TIFF 和解压后的 `spatial/` 放到 `data/visium_breast_v1/`。在配置里选 `dataset: "visium_breast_v1"` 和 `encoder: "uni"`，先运行 `scripts/preprocess.py`，再运行 `scripts/train.py`。预处理按 spot 条码对齐表达和全分辨率像素坐标，从训练区域检出率至少 10% 的基因中选取对数归一化后方差最高的 785 个。

`visium_breast_v1.test_fraction` 默认是 `0.2`。脚本沿完整阵列行划分出 3,933 个训练 spot 和 965 个测试 spot，两组各自构建图像邻域。每轮输出训练 loss、测试 PCC 和 MAE，优先按测试 PCC 保存最佳检查点。这个分数衡量同一切片内留出区域的表现，也参与选模。将 `test_fraction` 设为 `0` 恢复全切片训练。更改比例后重新运行 `preprocess.py`。UNI 特征和模型分别在 `runs/visium_breast_v1_uni_prepared/` 和 `runs/visium_breast_v1_uni_train/`。

## HER2ST

将 `dataset` 改回 `"her2st"` 即可用下面的流程。HER2ST 原始数据位于 `data/her2st/`。

| 步骤 | 命令 | 产物 |
| --- | --- | --- |
| 预处理 | `python scripts/preprocess.py` | `runs/her2st_prepared/` 下的切片划分、基因清单、计数、坐标和 Inception 特征 |
| 训练 | `python scripts/train.py --epochs 1` | `runs/her2st_train/` 下的模型检查点、训练设置、划分与基因清单、逐批次损失 |
| 汇总已训练模型 | `python scripts/evaluate.py` | 打印训练与模型配置、逐轮损失统计、首末轮变化和已保存的测试指标 |
| 单张 H&E 切片推理 | `python scripts/predict.py /path/to/slide.tif` | 图像旁的 `slide_predicted_st.h5ad`，包含虚拟 spot 的预测表达、基因顺序、原图像素坐标和切片缩略图 |

默认训练轮次和 batch size 对应 `epochs` 和 `batch_size`。学习率 `lr`、权重衰减和 dropout `p` 在 `model` 段。命令行的 `--epochs` 和 `--batch-size` 可临时覆盖配置。`train.py` 默认每轮输出训练 loss 和 4 张切片的等权平均 Pearson、MAE，并将最佳检查点写入 `deepspot.ckpt`。选模优先比较 Pearson，再比较 MAE。已有一轮最佳检查点写完后，按 Ctrl+C 正常退出也会保留它。`run.json` 记录各轮指标、保存轮次及是否中断，`evaluate.py` 可直接汇总。把 `evaluate_each_epoch` 设为 `false` 或传入 `--skip-evaluation` 会保存最后权重。用 `--model-dir` 可指定其他训练目录，用 `--output` 可另存逐轮指标。

预处理完成后，可以直接从训练开始。再次运行预处理会重新生成特征，并在成功后覆盖同目录的旧预处理结果。首次预处理中断后，用相同参数重跑可复用已写完的特征。训练实际读取的计数和图像特征在 `runs/her2st_prepared/data/`，使用的训练切片可通过 `split.csv` 的 `train` 行确定。训练过程中的逐批次损失保存在 `runs/her2st_train/training_loss.csv`。使用同一输出目录重新训练时，新检查点、配置、划分清单和损失记录会覆盖同名文件。单独试跑 1 轮时，可指定训练输出目录：

```powershell
python scripts/train.py --epochs 1 --output-dir runs/her2st_smoke
```

默认种子为 42，逐轮评估及选模切片为 A2、B2、C6 和 F1，其余 32 张训练。按训练切片表头顺序取全部切片共有的前 785 个基因。改动 `seed` 或 `target_genes` 后，重新运行预处理。按每个 spot 的全部计数做文库大小归一化，仅用训练集拟合表达目标的标准化参数。评估时将预测还原到对数归一化表达尺度，Pearson 对可计算相关性的基因取平均，MAE 使用全部目标基因。损失汇总来自训练期间逐批记录的 loss，逐轮对实际记录的批次取平均。

单张切片推理使用 8 位 RGB 或 RGBA 图像和可信训练目录中的 `deepspot.ckpt`、`genes.csv` 与 `split.csv`。脚本在有染色组织的区域布置方形虚拟 spot 网格，用训练裁块直径的中位值作为默认直径，间距取直径的两倍。默认输入图像与训练图像的像素尺度相近。图像缩放过时，请按实际比例调整 `--spot-diameter-px` 和 `--spot-spacing-px`。`.h5ad` 的 `X` 保存预测表达量（`log1p` 归一化尺度），`obsm['spatial']` 保存原图的 `(x, y)` 像素坐标。

## 用 UNI 对照 HER2ST

将 [官方 UNI 权重](https://huggingface.co/MahmoodLab/UNI) 放在配置的 `encoders.uni.weights_path`，默认为 `model/weights/uni/pytorch_model.bin`。如果已经下载到旧路径 `weights/uni/pytorch_model.bin`，脚本也能读取。把配置顶层的 `encoder` 改为 `"uni"`，预处理、训练和评估就会使用 UNI 的路径。每个裁块生成 1,024 维特征，预处理默认每批提取 1 个 spot（完整裁块及其 9 个子裁块）。

```powershell
python scripts/preprocess.py
python scripts/train.py
python scripts/evaluate.py
```

UNI 的预处理结果在 `runs/her2st_uni_prepared`，训练产物在 `runs/her2st_uni_train`。评估时可以对照相同轮数的 Inception 训练。单张切片推理可用 `--model-dir runs/her2st_uni_train`，脚本会从训练记录读取编码器名称。

示例 Notebook、示例数据和示例权重已移到工作区的 `research/DeepSpot-examples/` 归档。
