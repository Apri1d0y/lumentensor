<h1 align="center">
  <img src="resources/imgs/lumentensor-logo.png" alt="LumenTensor" width="420">
</h1>

<p align="center"><strong>面向单张 NVIDIA GPU 的 Qwen3 推理引擎</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch" alt="PyTorch 2.8">
  <img src="https://img.shields.io/badge/CUDA-12.9-76B900?logo=nvidia" alt="CUDA 12.9">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="#主要功能">主要功能</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#性能对比">性能对比</a> ·
  <a href="#复现实验">复现实验</a> ·
  <a href="bench/README.md">基准测试指南</a>
</p>

LumenTensor 是一个用 PyTorch 和 Triton 实现的单卡推理引擎，提供批量生成和流式输出的 Python 接口。引擎从本地加载模型权重，逐步调度请求并管理 KV 缓存。开发者可以分别开关预填充编译、CUDA Graph 和异步解码，测量各项优化对吞吐量和延迟的影响。

当前支持[稠密版 Qwen3](lumentensor/model/qwen3.py)，已在 **Qwen3-0.6B** 上验证。推理在 Python 进程内运行，尚未实现多卡并行或 HTTP 服务。

## 主要功能

| 模块 | 功能 |
| --- | --- |
| [生成接口](lumentensor/engine/llm_engine.py) | 接收文本或 token ID。支持单请求流式输出、批量生成，以及通过 `add_request()` 和 `step()` 逐步推进请求。 |
| [请求调度](lumentensor/engine/scheduler.py) | 支持连续批处理。长提示可分块预填充，与已有请求的解码共享单步 token 预算。缓存空间不足时可抢占请求并重新排队。 |
| [KV 缓存](lumentensor/engine/block_manager.py) | 启动时分配缓存池，按请求分配和回收缓存块。默认通过哈希索引复用完整的前缀块。 |
| [模型执行](lumentensor/engine/model_runner.py) | 可用 `torch.compile` 编译预填充阶段，用 CUDA Graph 重放解码步骤。贪心解码时，[异步调度（ZOS）](lumentensor/runtime/async_decode.py) 可提前提交下一步计算。 |
| [注意力与融合算子](lumentensor/layer/attention.py) | FlashAttention 访问分页 KV 缓存，FlashInfer 执行 RMSNorm 和 SiLU 等算子，[Triton 内核](lumentensor/ops/triton/qk_norm_rope.py) 融合 Q/K 归一化与旋转位置编码。 |
| [采样](lumentensor/utils/sampler.py) | 支持贪心解码、温度采样、Top-K、Top-P 和 Min-P。 |

## 快速开始

以下命令从仓库根目录执行。实测环境为 WSL 2、Ubuntu 22.04、Python 3.10、PyTorch 2.8.0+cu129 和 Triton 3.4.0。请先准备能使用 CUDA 的 PyTorch 环境。编译 GPU 扩展时需要 CUDA Toolkit 和 C++ 编译器。

```bash
python -m pip install ninja packaging psutil wheel numpy xxhash tqdm typing-extensions
python -m pip install transformers==4.56.2 tokenizers==0.22.2 safetensors flashinfer-python==0.7.6.post1
python -m pip install flash-attn==2.8.3.post1 --no-build-isolation
```

将 `MODEL` 指向本地模型目录，其中应包含 `config.json`、`generation_config.json`、分词器文件和 `.safetensors` 权重。模型加载器支持单文件和分片权重。

```bash
export MODEL="$HOME/huggingface/Qwen/Qwen3-0.6B"
```

### 批量生成

```python
import os

from lumentensor import Config, LLM, SamplingParams

config = Config(model_path=os.environ["MODEL"], max_num_seqs=2, num_kvcache_blocks=16)
llm = LLM(config)
try:
    questions = ["用一句话解释 KV 缓存。", "列出小于 20 的质数。"]
    prompts = [
        llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for question in questions
    ]
    params = SamplingParams(temperature=0.0, max_tokens=128)
    for question, answer in zip(questions, llm.generate_batch(prompts, params)):
        print(question, answer, sep="\n")
finally:
    llm.destroy()
```

如需流式输出，在上例的 `try` 块中用以下代码替换采样和批量生成部分。

```python
for text in llm.generate(prompts[0], max_new_tokens=128, temperature=0.0):
    print(text, end="", flush=True)
```

示例将 KV 缓存限制为 16 个块，每块默认容纳 256 个 token。省略 `num_kvcache_blocks` 时，引擎根据可用显存和 `gpu_memory_utilization` 估算块数。

默认使用 eager 模式。要启用下文性能对比中的三项执行优化，可在 [Config](lumentensor/config.py) 中设置 `enforce_eager=False`、`torch_compile=True` 和 `enable_zos=True`。采样参数见 [SamplingParams](lumentensor/utils/sampling_params.py)。

## 性能对比

在同一张 **NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB）** 上，分别运行 LumenTensor 和 **官方 vLLM 0.31.0**。两边使用相同的 Qwen3-0.6B FP16 权重、输入 token ID、生成长度和请求到达规则。每个场景预热 2 轮、测量 3 轮。

![四种请求场景下 LumenTensor 与官方 vLLM 的端到端输出吞吐量中位数](bench/comparison.svg)

### 输出吞吐量

单位为每秒输出的 token 数（tok/s）。每轮用全部请求的输出 token 总数除以该轮总耗时，再取 3 轮的中位数。计时包含请求入队、预填充、解码和结果回读，排除模型加载、预热、分词和文本还原。

| 场景 | 请求数与输入 → 输出长度 | LumenTensor | vLLM 0.31.0 | 相对 vLLM |
| --- | --- | ---: | ---: | ---: |
| `prompt32` | 1 条，32 → 16 | 251.1 | 204.2 | +22.9% |
| `decode1` | 1 条，128 → 128 | 282.4 | 232.1 | +21.7% |
| `decode8` | 8 条，128 → 128 | 1,882.1 | 1,569.7 | +19.9% |
| `mixed8` | 8 条短请求，随后加入 8 条长请求 | 1,180.2 | 991.4 | +19.0% |

`mixed8` 的首批请求与 `decode8` 相同。等每条请求都生成 4 个 token 后，再加入 8 条各输入 2,048 个 token、输出 64 个 token 的请求。表中的 `decode1` 和 `decode8` 也包含预填充。若只测首个 token 之后的解码速度，请使用 [`decode` 子命令](bench/README.md)。

### 请求延迟

首 token 延迟（TTFT）从提交请求算到 CPU 收到首个 token。后续 token 平均间隔（TPOT）用每条请求首尾 token 的时间差除以后续 token 数量。下表为所有测量轮次中各请求的中位数，单位为毫秒。

| 场景 | LumenTensor TTFT | vLLM TTFT | LumenTensor TPOT | vLLM TPOT |
| --- | ---: | ---: | ---: | ---: |
| `prompt32` | 5.05 | 14.54 | 3.91 | 4.31 |
| `decode1` | 6.28 | 13.52 | 3.52 | 4.23 |
| `decode8` | 18.87 | 47.14 | 4.07 | 4.75 |
| `mixed8` | 56.67 | 79.06 | 10.09 | 11.84 |

### 测试条件与限制

- **共同配置**　贪心采样，忽略 EOS，关闭前缀复用。上下文上限为 4,096 个 token，最大并发为 16，单步预算为 512 个 token，KV 缓存为 128 块，每块 256 个 token。
- **执行环境**　LumenTensor 启用 CUDA Graph、预填充编译和 ZOS，使用 PyTorch 2.8.0 与 CUDA 12.9。vLLM 启用 CUDA Graph、分块预填充和异步调度，使用 PyTorch 2.13.0 与 CUDA 13.0。
- **输出一致性**　两边在 `prompt32` 和 `decode1` 中的输出 token 哈希一致，在 `decode8` 和 `mixed8` 中不同。vLLM 的 `mixed8` 在 3 轮中产生了 2 个不同的输出哈希。两边都生成了预设数量的 token。

这 4 个场景中，LumenTensor 的吞吐量中位数比 vLLM 高 **19.0%～22.9%**。百分比使用未舍入的中位数计算。两套软件环境不同，每个场景只测了 3 轮，结果仅描述上述设备和负载，无法将差异全部归因于引擎实现。

## 复现实验

分别准备 LumenTensor 环境和安装了 `vllm==0.31.0` 的独立环境。激活 LumenTensor 环境，沿用前面设置的 `MODEL`，将 `VLLM_PYTHON` 改为另一环境的 Python 路径。在 Bash 中依次执行两套引擎，避免同时占用 GPU。

```bash
VLLM_PYTHON="$HOME/.venvs/vllm/bin/python"
args=(--model "$MODEL" --dtype float16 --cases prompt32 decode1 decode8 mixed8
      --max-seqs 16 --pages 128 --prefix none --temperature 0 --warmup 2 --repeats 3)

python bench/run.py compare --engine lumentensor --mode zos "${args[@]}"
"$VLLM_PYTHON" bench/run.py compare --engine vllm "${args[@]}"
python bench/plot_compare.py
```

结果写入 `bench/out/`。已有 `compare-lumentensor.json` 和 `compare-vllm.json` 时，只需执行最后一行即可生成折线图 `comparison.svg` 和交互图表 `comparison.html`。

更多实验见[基准测试指南](bench/README.md)，涵盖纯解码、混合负载、算子耗时、模型加载、Transformers 数值对照和 CPU/CUDA 时间线。

## 许可证

[Apache License 2.0](LICENSE)
