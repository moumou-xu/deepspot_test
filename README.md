# DeepSpot · 空间基因表达训练

在本地用 H&E 图像训练 DeepSpot 的 spot 级空间基因表达模型。配置可以选择 HER2ST 或标准 Visium v1 乳腺癌切片。当前设为 Visium v1 + UNI，从单张切片的 4,898 个 spot 中划分训练集和测试集，模型预测 785 个目标基因。

| 类别 | 目录 | 内容 |
| --- | --- | --- |
| 配置文件 | `configs/` | `environment.yaml` 定义运行环境，[her2st.json](configs/her2st.json) 统一设置编码器、目录、特征提取、训练和预测参数 |
| 模型文件 | `model/` | `deepspot/` 放模型源码，`weights/uni/` 放 UNI 编码器权重 |
| 执行文件 | `scripts/` | `preprocess.py`、`train.py`、`evaluate.py`、`predict.py` |
| 输出文件 | `runs/` | 预处理特征、训练检查点、训练评估记录和 `diagnostics/` 下的 spot 对齐检查图 |

原始数据分别存放在 `data/her2st/` 和 `data/visium_breast_v1/`。现有 Windows 环境使用 `D:\Anaconda\envs\deepspot\python.exe`。在新环境中，从项目根目录运行 `conda env create -f configs/environment.yaml`，激活 `deepspot` 后运行 `python -m pip install -e .`。

## 运行

在项目根目录打开 PowerShell。所有入口默认读取 `configs/her2st.json`。

```powershell
$python = 'D:\Anaconda\envs\deepspot\python.exe'
& $python scripts/preprocess.py
& $python scripts/train.py
& $python scripts/evaluate.py
```

使用 UNI 时，把官方 `pytorch_model.bin` 放在 `model/weights/uni/`，将 `encoder` 设为 `"uni"`。Visium v1 的 UNI 预处理特征和模型分别输出到 `runs/visium_breast_v1_uni_prepared/` 和 `runs/visium_breast_v1_uni_train/`。该切片按空间位置留出约 20% 的 spot 用于测试，`evaluate.py` 可汇总已有训练日志。

更多参数、输出和单张 H&E 预测见 [HER2ST 运行说明](docs/HER2ST.md)。模型来自 [DeepSpot 原项目](https://github.com/ratschlab/DeepSpot)，引用信息见 [CITATION.cff](CITATION.cff)。
