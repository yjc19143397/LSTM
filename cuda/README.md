# CUDA C++ 版 llm-lab

这是 Python 教学项目（`src/llm_lab/`）的 **CUDA C++ 完整独立重写**：从 BPE 分词、语料加载、
模型定义、反向传播到训练与生成全部用 C++ / CUDA 实现，运行时**不依赖 PyTorch 或 Python**。

## 目录结构

```
cuda/
├─ build.bat            编译脚本（调用 MSVC 环境的 nvcc）
└─ src/
   ├─ common.h          CUDA 错误检查、设备信息、计时器
   ├─ device_buffer.h   DeviceBuffer / IntBuffer / ByteBuffer（RAII 显存管理）
   ├─ param.h           可训练参数（值 + 梯度）
   ├─ ops.h/.cu         基础算子：matmul/softmax/交叉熵/LayerNorm/GELU/Embedding/Adam/裁剪/dropout/采样
   ├─ corpus.h/.cpp     UTF-8 工具、字符级词表、内置古诗词与莎士比亚/NLTK 语料读取
   ├─ lstm.h/.cu        CharLSTM：Embedding → Dropout → 2 层手写 LSTM → Linear，含 BPTT
   ├─ gpt.h/.cu         GPT：词/位置嵌入 → N×Pre-LN Block（因果自注意力 + GELU MLP）→ 共享权重输出头
   ├─ trainer.h/.cu     Adam / AdamW + 梯度全局范数裁剪
   ├─ checkpoint.h/.cpp 自有二进制权重格式（替换 torch.save）
   ├─ bpe.h/.cpp        byte-level BPE 分词器 + GPT-2 风格预分词
   ├─ main.cpp          命令行入口与自检
   └─ gui.cpp           独立 Win32 图形界面（调用 CLI，不依赖 Qt）
```

## 编译

需要 CUDA Toolkit（已在 CUDA 13.0 + MSVC 14.50 上验证）与 NVIDIA 显卡。

```bat
cd cuda
build.bat
```

脚本会调用 `vcvars64.bat` 后再执行 `nvcc` 与 `cl`，产物为 `build\llm_cuda.exe` 和
`build\llm_cuda_gui.exe`。GUI 使用纯 Win32 API，不需要安装 Qt。
若你的 VS 版本与 CUDA 官方支持列表不一致，`-allow-unsupported-compiler` 就是为此准备的；
显式指定算力可以用 `-arch=sm_XX`（当前脚本写死 `sm_120`）。

## 用法

```bat
build\llm_cuda.exe verify
build\llm_cuda.exe char-lstm --steps 2000
build\llm_cuda.exe transformer --steps 2000
```

独立图形界面（无需 Python / Qt）：

```bat
build\llm_cuda_gui.exe
```

GUI 支持两种模型的训练与生成、权重路径选择、实时进度和日志，以及任务取消。
它通过 `CreateProcessW` 调用同目录的 `llm_cuda.exe`，因此需要先成功构建 CLI。

内置分级帮助，不需要查文档也能上手：

```bat
build\llm_cuda.exe --help              :: 子命令总览
build\llm_cuda.exe char-lstm --help    :: 该子命令的全部选项与默认值
build\llm_cuda.exe transformer --help
```

不带参数运行等价于 `--help`；子命令里传了不认识的选项会打印警告而不是静默忽略。

### `verify`：自检

- 15 项算子自检：matmul（含转置）、softmax、GELU、LayerNorm 前向 + 数值梯度、
  交叉熵 loss/dlogits、UTF-8 切分、字符词表、top-k 采样。
- 两个模型的**反向传播数值梯度检查**：对 LSTM 的 `emb / head / W_ih / W_hh / b_ih / b_hh`
  与 GPT 的 `tok_emb / pos_emb / LayerNorm / qkv / proj / fc / fc2` 等参数逐个做中心差分比对。

### `char-lstm`：字符级 LSTM

```
--steps N                 训练步数（默认 2000；0 表示只生成）
--corpus poetry|nltk-words  内置语料
--data PATH               自定义 UTF-8 语料
--prompt TEXT             生成用的 prompt（可重复）
--max-new-tokens N        生成字符数（默认 100）
--temperature F --top-k N 采样参数
--checkpoint PATH         权重保存路径（默认 artifacts/checkpoints/char_lstm.cclm）
--load PATH               加载权重
--interactive             交互式续写
```

结构与 Python 版 `CharLSTM(scratch=True)` 一致：`Embedding(vocab,64)` → `Dropout(0.1)` →
2 层 `MyLSTM`（门顺序 i/f/g/o，`W_ih`/`W_hh` 各带 bias）→ `Linear(192, vocab)`，
Adam（lr 3e-3）+ 梯度裁剪 1.0。

### `transformer`：BPE + GPT

```
--steps / --batch-size / --block-size
--n-layer / --n-head / --n-embd
--vocab-size / --bpe-chars / --retrain-bpe / --bpe-extra
--corpus shakespeare|nltk-words / --data PATH
--prompt / --max-new-tokens / --temperature / --top-k
--checkpoint PATH / --load PATH / --interactive
```

默认参数与 Python 版一致（12 层 / 12 头 / 576 维 / block 256 / batch 24，词表 16384）。
结构与 Python 版 `GPT` 一致：`tok_emb + pos_emb` → N×`Block(Pre-LN)` → `LN_f` →
与 `tok_emb` 共享权重的输出头；注意力为手写因果自注意力（含 dropout 掩码与完整反向），
优化器为 AdamW（lr 3e-4、wd 0.01、betas 0.9/0.95）+ 线性 warmup + 余弦退火 + 裁剪 1.0。

词表缓存优先读取项目内 `artifacts/tokenizer/bpe_merges.json`，不存在时复用随项目提供的
`data/bpe_merges.json`（Python / C++ JSON 格式互通）。重新训练 BPE 只写入 `artifacts/`，
不会覆盖初始资源；Python 与 CUDA 的默认权重统一保存到 `artifacts/checkpoints/`。

## 与 Python 版的对应关系

| Python | CUDA C++ |
| --- | --- |
| `models/lstm.py` `MyLSTMCell/MyLSTM` | `lstm.cu` 中的 `lstm_cell_forward/backward_kernel` + `CharLSTM` |
| `models/char_lm.py` `CharLSTM` | `lstm.h/.cu` `CharLSTM` |
| `models/transformer.py` `GPT/Block/MLP` | `gpt.h/.cu` `GPT/GPTBlock` |
| `F.scaled_dot_product_attention` | `attn_forward_kernel` 及 3 个反向 kernel |
| `tokenizer.py` `BPETokenizer` | `bpe.h/.cpp` `BPETokenizer` |
| `data.py` `PRETOKEN_RE` | `pretokenize()`（手写扫描器） |
| `train.py` | `main.cpp` 中的 `train_char_lm` / `train_gpt` |
| `checkpoint.py` `torch.save` | `checkpoint.h/.cpp` 自有二进制格式 |
| `nn.Embedding` / `nn.Linear` / `nn.LayerNorm` | `ops.cu` 中对应算子 |

数值对齐做法：布局统一为行主序 float32；LSTM 的中间状态按时间优先 `(T,B,·)` 存放，
GPT 按批优先 `(B*T,C)` 存放；交叉熵在 kernel 内先减最大值再取 log，与 PyTorch 一致。

分词器对齐已验证：用 `data/bpe_merges.json` 编码整个 `tinyshakespeare.txt`，
C++ 与 Python 都得到 **295757** 个 token。

## 训练进度条

`char-lstm` / `transformer` 训练时（以及 `transformer` 首次训练 BPE 分词器时）会显示单行进度条：

```
  [=========>              ]  41.2% 824/2000  loss 2.1340  val 2.3010  ppl   10.0  lr 2.40e-04  21.3 ms/step  ETA 00:41
```

- 终端里用 `\r` 原地刷新，内容包含进度、loss / val / ppl、学习率、每步耗时与剩余时间 ETA；
- 输出被重定向到文件或管道时自动退化为每 N 步一行日志，避免刷出一堆 `\r` 残影；
- 终端识别不准（例如某些 IDE 内置终端）时可用环境变量强制开关：`set LLM_PROGRESS=1` / `set LLM_PROGRESS=0`。

## 性能提示

- 主要瓶颈是朴素的分块 matmul（每线程 4×4 寄存器累加），未使用 Tensor Core 与半精度。
- 默认 GPT 配置训练一步约 2～3 秒（RTX 5070 Laptop），完整 2000 步需要较长时间；
  想快速试跑可以缩小规模：

  ```bat
  build\llm_cuda.exe transformer --n-layer 4 --n-head 4 --n-embd 192 ^
      --block-size 128 --batch-size 16 --steps 500
  ```

- 训练开始前会打印显存占用估算；默认配置约 3.9 GB。
- `char-lstm` 语料很小，`--steps 300` 就能收敛到 ppl ≈ 1.1。
