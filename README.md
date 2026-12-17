# llm-lab

从零实现的小型语言模型实验项目：手写 LSTM 门控单元、字符级 char-rnn、byte-level BPE 分词器与 GPT 风格 Transformer。Python 版基于 PyTorch，另提供独立 CUDA C++ 实现，以及 PyQt6、Win32 和 .NET 11 WPF 图形界面。

## 项目结构

```
lstm/
├── .vscode/                     # 共享的 CUDA IntelliSense 与构建任务
├── data/                        # 语料与共享分词器资产
│   ├── tinyshakespeare.txt      # 1.1MB 英文语料
│   ├── nltk_words.txt           # NLTK 英文词表（235,886 词）
│   └── bpe_merges.json          # 随项目提供的初始 BPE 合并规则
├── src/llm_lab/                 # Python 包
│   ├── cli/main.py              # 统一命令行入口
│   ├── models/
│   │   ├── lstm.py              # 手写 LSTM 单元与多层堆叠
│   │   ├── char_lm.py           # 字符级 LSTM 语言模型
│   │   └── transformer.py       # GPT：因果自注意力 / Pre-LN / 权重共享
│   ├── config.py                # 路径、设备、cuDNN 开关
│   ├── data.py                  # 语料加载、字符词表、批采样
│   ├── tokenizer.py             # byte-level BPE 分词器
│   ├── train.py                 # 训练循环
│   ├── generate.py              # 自回归生成
│   ├── checkpoint.py            # 权重保存与加载
│   ├── intel_npu.py             # Intel NPU 推理（OpenVINO）
│   ├── demo.py                  # 正弦序列预测 demo
│   └── gui.py                   # PyQt6 桌面界面
├── cuda/                        # 独立 CUDA C++ 实现
│   ├── src/                     # 模型、算子、训练、分词、CLI 与 Win32 GUI
│   ├── build.bat                # nvcc / MSVC 构建入口
│   ├── build/                   # 本地可执行程序（git 忽略）
│   └── README.md                # CUDA 构建、参数与实现说明
├── dotnet/LlmLab.Gui/           # 统一 Python / CUDA 后端的 .NET 11 WPF 前端
│   ├── MainWindow.xaml[.cs]     # 主窗口与流程控制
│   ├── AdvancedOptions.*        # 完整高级参数窗口
│   ├── BackendServices.cs       # 后端进程、参数、输出与交互输入
│   └── LlmLab.Gui.csproj        # WPF 项目配置
├── tests/                       # pytest 单元测试
├── artifacts/                   # 所有默认训练产物（git 忽略）
│   ├── checkpoints/             # Python .pt 与 CUDA .cclm 权重
│   └── tokenizer/               # 重新训练得到的 BPE 缓存
├── run.py                       # 免安装 Python 命令行入口
├── run_gui.py                   # 免安装 PyQt6 图形界面入口
├── pyproject.toml               # Python 包与 pytest 配置
└── requirements.txt             # Python 运行依赖
```

源码、语料和共享编辑器配置纳入版本控制；`artifacts/`、`cuda/build/`、.NET 的 `bin/`、`obj/` 以及 Python 缓存均为本地生成物，不与源码混放。训练时优先读取 `artifacts/tokenizer/bpe_merges.json`，不存在时使用 `data/bpe_merges.json`；重新训练 BPE 只写入 `artifacts/`。

默认产物路径均为项目相对路径。即使从其他工作目录启动，Python 与 CUDA 也会基于项目根目录解析这些路径。

## 快速开始

无需安装，直接运行：

```powershell
python run.py verify                         # 手写 LSTM 与 nn.LSTM 数值对齐 + 正弦预测 demo
python run.py char-lstm --steps 2000         # 字符级 LSTM（内置古诗词语料）
python run.py char-lstm --scratch            # 用自己手写的 MyLSTM 训练（较慢，验证用）
python run.py transformer --steps 2000       # BPE + Transformer（TinyShakespeare）
```

用 NLTK 英文词库训练：

```powershell
python run.py char-lstm --corpus nltk-words                    # 词表作为字符级语料
python run.py transformer --corpus nltk-words --steps 2000     # 词表作为 Transformer 语料
python run.py transformer --retrain-bpe --bpe-extra nltk-words # 重建 BPE 时优先合并英文整词
```

自定义生成输入：

```powershell
python run.py char-lstm --prompt "床前明月光，" --max-new-tokens 60   # 自定义 prompt
python run.py char-lstm --interactive                                # 训练后逐行输入续写
python run.py transformer --prompt "ROMEO:" --prompt "JULIET:"       # 多个 prompt
python run.py transformer --interactive --temperature 0.8 --top-k 30 # 交互 + 采样参数
```

也可以安装为包，使用 `llm-lab` 命令：

```powershell
pip install -e ".[dev]"
llm-lab transformer --steps 2000
```

## 图形界面

Python 版提供独立的 PyQt6 桌面界面：

```powershell
python run_gui.py
```

界面支持 LSTM / Transformer 训练、加载已有权重、设置生成参数、查看实时日志与进度，
以及取消正在运行的任务。训练与生成仍由现有 `run.py` 命令行入口执行，不复制模型逻辑。
安装为包后也可以运行 `llm-lab-gui`。CUDA C++ 版另有独立 Win32 GUI，见 `cuda/README.md`。

Windows 上还可以使用统一的 .NET 11 WPF 前端（需要 .NET 11 SDK，无第三方 NuGet 依赖）：

```powershell
dotnet run --project dotnet/LlmLab.Gui/LlmLab.Gui.csproj
```

WPF 前端可在同一窗口选择 Python 或 CUDA 后端。主界面保留模型、语料、步数、提示词与权重等常用操作；
文件、设置、帮助菜单位于窗口顶部。“设置 → 高级参数”提供设备、采样、多提示词、交互模式、
自定义语料、BPE 与模型结构等完整 CLI 参数。交互模式启用后，可直接在日志下方持续输入提示词。
它只负责调用现有 CLI，不包含模型算法。

PyQt6 可勾选 Transformer“快速试跑”，WPF 可通过设置菜单填入相同预设：4 层、4 头、192 维、
上下文 128 和批大小 16。WPF 预设填入后仍可在高级参数中修改。已有权重可配合 0 步只生成：

```bash
python run.py transformer --steps 0 --load artifacts/checkpoints/transformer_demo.pt --prompt "ROMEO:"
```

## 设备选择（多厂商 NPU / CUDA / CPU）

`--device` 支持 `auto`（默认）与显式指定，可选值：`auto / cpu / cuda / npu / mlu / musa / dipu / xpu / mps`。

```powershell
python run.py transformer --device npu  --steps 2000   # 昇腾 Ascend NPU
python run.py transformer --device mlu  --steps 2000   # 寒武纪 Cambricon
python run.py transformer --device musa --steps 2000   # 摩尔线程 Moore Threads
python run.py transformer --device cuda               # NVIDIA GPU
python run.py char-lstm --device cpu --steps 200       # CPU 调试
```

`auto` 按以下优先级自动选择第一个可用设备（专用 NPU / 国产算力卡优先于通用 CUDA）：

| 优先级 | device | 厂商 / 设备 | 触发包 |
| --- | --- | --- | --- |
| 1 | `npu` | 昇腾 Ascend NPU | `torch_npu` |
| 2 | `mlu` | 寒武纪 Cambricon MLU | `torch_mlu` |
| 3 | `musa` | 摩尔线程 Moore Threads MUSA | `torch_musa` |
| 4 | `dipu` | DIPU 统一算力层（海光 DCU / 天数智芯 / 壁仞等） | `torch_dipu` |
| 5 | `xpu` | Intel XPU GPU | `intel_extension_for_pytorch` |
| 6 | `mps` | Apple Silicon MPS | PyTorch 内置 |
| 7 | `cuda` | NVIDIA CUDA | PyTorch 内置 |
| 8 | `cpu` | CPU（兜底） | — |

显式指定不可用的设备会直接退出并给出安装提示，例如未装 `torch_mlu` 时 `--device mlu` 提示 `需安装 torch-mlu`。各后端包需与本机 PyTorch 版本匹配，请到对应厂商官网获取：

```powershell
pip install torch-npu        # 昇腾
pip install torch-mlu        # 寒武纪
pip install torch-musa       # 摩尔线程
pip install torch-dipu       # 海光 / 天数智芯 / 壁仞（DIPU 统一层）
pip install intel-extension-for-pytorch   # Intel XPU GPU
```

> DIPU 默认把设备 mock 成 `cuda`（`DIPU_MOCK_CUDA`），开启时 `auto` 也会通过 `cuda` 路由到对应国产卡；未开启时取 `torch_dipu.dipu.device.__dipu__`。
>
> `--device npu` 专指昇腾（`torch_npu`）；没有 `torch_npu` 时会提示改用 Intel NPU 的 `--intel-npu`。

### Intel NPU（AI Boost）

Intel NPU 没有对应的 PyTorch 张量设备，只通过 OpenVINO 加速**生成阶段**；训练仍使用 `--device`（建议 CUDA）。

```powershell
python run.py transformer --steps 0 --load artifacts/checkpoints/transformer.pt --intel-npu
python run.py char-lstm  --steps 0 --load artifacts/checkpoints/char_lstm.pt  --intel-npu
python run.py transformer --steps 2000 --intel-npu   # 训练用 CUDA，生成用 NPU
```

实现方式：把模型前向固定为 `(1, block_size)` 静态形状，用 `ov.convert_model` 转换后编译到 `NPU`，生成时右侧 pad、取真实末位 logits。Transformer 的 NPU 导出副本使用显式因果注意力以兼容当前驱动，训练与原 PyTorch 模型仍使用 SDPA。需要安装 `openvino`（`npu_available()` 会检查 NPU 设备）。

## 预训练权重

训练结束会自动保存权重，默认 `artifacts/checkpoints/char_lstm.pt` 与 `artifacts/checkpoints/transformer.pt`，可用 `--checkpoint` 指定路径。

```powershell
python run.py transformer --steps 2000                                   # 训练并保存
python run.py transformer --steps 0 --load artifacts/checkpoints/transformer.pt    # 加载后只生成
python run.py transformer --steps 500 --load artifacts/checkpoints/transformer.pt  # 继续训练
```

Transformer 的权重内含 BPE merges 与模型配置，加载时无需再传 `--vocab-size` / `--n-layer` 等参数（57M 参数模型约 228MB）。字符级权重会校验字符词表，换语料时需保持 `--corpus` 一致。

## 三个命令

| 命令 | 语料 | 词表 | 主干 | 规模 |
| --- | --- | --- | --- | --- |
| `verify` | 正弦序列 | — | 手写 LSTM | 2 万参数 |
| `char-lstm` | 内置古诗词（约 1300 字符） | 字符级 | 2 层 LSTM | 0.62M 参数 |
| `transformer` | TinyShakespeare（1.1MB） | 16384 BPE | 12 层 GPT | 约 57M 参数 |

`transformer` 常用参数：

```powershell
python run.py transformer --data my.txt      # 换任意 UTF-8 语料（中文也可）
python run.py transformer --corpus nltk-words  # 用 NLTK 英文词表训练
python run.py transformer --retrain-bpe      # 重新训练分词器
python run.py transformer --prompt "ROMEO:" --interactive  # 自定义输入 + 交互续写
python run.py transformer --n-layer 6 --n-head 6 --n-embd 384 --steps 1000   # 小模型快速试跑
```

## NLTK 英文词库

`data/nltk_words.txt` 来自 `nltk.corpus.words`，共 235,886 个英文词，每行一个。

nltk_data 的语料 zip 存放在 Git LFS 上，官方 `nltk.download()` 在部分网络下会被 GitHub 连接重置；因此该词表通过 HuggingFace 镜像 `nltk-data-hub/words` 导出为纯文本。运行时只读取 txt，不依赖 nltk / pandas / pyarrow。

两种用法：

- 作为训练语料：`--corpus nltk-words`（`char-lstm` 与 `transformer` 均支持）
- 作为分词器词表：`--retrain-bpe --bpe-extra nltk-words`，重建 BPE 时先喂词表，让高频英文单词优先被合并成整词 token

## 训练与生成流程

字符级 LSTM：

1. 字符级分词并构建词表（`CharCorpus`）
2. 随机滑窗采样 `(x, y)`，`y` 是 `x` 右移一位
3. teacher forcing 交叉熵训练，梯度裁剪防梯度爆炸
4. 携带 `(h, c)` 状态逐字符 temperature / top-k 采样续写

Transformer：

1. byte-level BPE 分词（有缓存直接加载，否则现场训练）
2. 按 19:1 切分训练/验证集
3. 线性 warmup + 余弦退火，AdamW + 梯度裁剪
4. 截断到 `block_size` 的上下文自回归生成

## 测试

```powershell
pytest
```

测试覆盖：手写 LSTM 与 `nn.LSTM` 数值一致、字符词表编解码、BPE 编解码与持久化、Transformer 前向与生成、权重保存/加载、多厂商设备解析与探测、命令行输入。

## 说明

- `data/` 中的语料缺失时，`transformer` 会自动下载 TinyShakespeare；下载失败则回落到内置小语料。
- 训练使用 `tqdm` 进度条；未安装时自动回退到按间隔打印日志。
- 在上述环境验证通过：Python 3.14.3、torch 2.11.0（CUDA 可用）。
- 在 Windows + cuDNN 下，`nn.LSTM` 可能在进程退出时崩溃，`char-lstm` 命令会自动禁用 cuDNN 规避。
