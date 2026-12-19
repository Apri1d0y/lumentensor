# LumenTensor 单卡性能测试

从项目根目录运行 `bench/run.py`。

## 实测示例 · LumenTensor 与官方 vLLM

![Qwen3-0.6B 在四种请求场景下的端到端输出吞吐量折线图](comparison.svg)

示例取自 RTX 5070 Ti Laptop 上已保存的 Qwen3-0.6B FP16 结果。每个场景预热 2 轮，测量 3 轮。下表为含预填充的端到端输出吞吐量中位数，差异以官方 vLLM 为基准。
vLLM版本为vLLM 0.31.0

| 请求场景 | LumenTensor (tok/s) | 官方 vLLM (tok/s) | 吞吐差异 |
| --- | ---: | ---: | ---: |
| `prompt32` | 251.1 | 204.2 | +22.9% |
| `decode1` | 282.4 | 232.1 | +21.7% |
| `decode8` | 1,882.1 | 1,569.7 | +19.9% |
| `mixed8` | 1,180.2 | 991.4 | +19.0% |

两套环境的 PyTorch 版本不同。官方 vLLM 的 `mixed8` 输出哈希在三轮中有变化。以上数字只反映这次运行。

### 从已有结果生成折线图

在项目根目录执行以下命令。脚本只用 Python 标准库读取 `bench/out/compare-lumentensor.json` 和 `bench/out/compare-vllm.json`，按场景名配对并检查配置，无需模型或 GPU。

```bash
python bench/plot_compare.py
```

打开 `bench/out/comparison.html` 可切换吞吐量、首 token 延迟和后续 token 平均间隔。静态折线图保存在 `bench/out/comparison.svg`。可用 `--dir` 指定存有两份 JSON 的其他目录，图表会写到该目录。

## 快速开始

在 WSL 中执行以下命令。第一条测试只跑 eager 和 CUDA Graph，便于先确认环境与显存占用。

```bash
cd ~/lumentensor
export MODEL="$HOME/huggingface/Qwen/Qwen3-0.6B"
python bench/run.py decode --batches 1 8 --prompt-lengths 128 --modes eager graph
```

所有实验都接受 `--model` 和 `--out`。模型依次取命令行路径、环境变量 `MODEL`、默认目录 `~/huggingface/Qwen/Qwen3-0.6B`。只使用本地模型。运行 `python bench/run.py --help` 或 `python bench/run.py mixed --help` 查看参数。

默认结果目录为 `bench/out/`，每个实验写一个同名 JSON，`compare` 按引擎区分文件名。同名文件在下一次运行时会被覆盖，要保留历史结果可指定 `--out bench/out/decode-run2.json`。

## 选择测试

| 子命令 | 测量内容 | 优先查看 |
| --- | --- | --- |
| `e2e` | 从加入请求到生成完成 | `output_token_s`、`request_s`、`ttft_ms`、`tpot_ms` |
| `decode` | 所有请求完成首 token 后的解码 | `decode_step_ms`、`decode_output_token_s` |
| `mixed` | 已有请求生成过程中加入等量长请求 | `groups.initial` 和 `groups.late` |
| `kernels` | 12 个算子或处理步骤 | `lumentensor_us`、`reference_us`、`speedup` |
| `loading` | 构造、加载权重、迁移到 GPU | `median_ms`、`peak_rss_kib`、`peak_allocated_bytes` |
| `compare` | LumenTensor 与官方 vLLM 在相同请求下的表现 | 吞吐、首 token 延迟、后续 token 间隔、输出哈希 |
| `reference` | 与 Transformers 对齐历史后比较 logits | `argmax_differences`、`rmse`、`cosine` |
| `profile` | CPU/CUDA 时间线与算子自耗时 | `operators`、`profile.trace.json` |

## 端到端、解码和混合负载

```bash
python bench/run.py e2e --batches 1 8 --prompt-lengths 128 512
python bench/run.py decode --batches 1 8 --prompt-lengths 128 --output-tokens 32
python bench/run.py mixed --batches 2 --prompt-lengths 32 --long-prompt 384 \
  --budget 128 --arrival-after 4 --output-tokens 12
```

| `--modes` | Decode CUDA Graph | Prefill torch.compile | 异步解码 ZOS |
| --- | --- | --- | --- |
| `eager` | 关 | 关 | 关 |
| `graph` | 开 | 关 | 关 |
| `compile` | 开 | 开 | 关 |
| `zos` | 开 | 开 | 开 |

默认跑四种模式。首次编译和切换输入形状可能耗时较长。默认使用 FP16、贪心采样、固定生成 32 个 token、忽略 EOS、关闭前缀复用。可以用 `--dtype bfloat16` 切换精度。每组配置独立建引擎，预热 2 轮，测量 5 轮。用 `--warmup` 和 `--repeats` 调整轮数。对比时尽量独占 GPU，并保持电源模式一致。

- 吞吐以全批输出 token 总数除以墙钟时间。输入 ID 在计时前构造，计时覆盖入队、调度、模型前向、采样和回读。分词、文本解码、加载和预热不计入。
- TTFT 从单条请求提交开始，到 CPU 首次看到输出为止。TPOT 为首尾 token 时间差除以后续 token 数量。只生成一个 token 时 TPOT 为 `null`。
- `decode` 在整批各生成一个 token 后同步设备并单独计时。每步耗时为后续时长除以 `output_tokens - 1`。该模式要求 `--budget` 至少达到最大 batch，生成长度至少为 2。
- `mixed` 等第一组每条请求都达到 `--arrival-after` 时加入第二组。第二组从各自入队时起算。追加 `--no-mix` 可以观察优先预填充的影响。
- `cases[].summary` 记录中位数 p50 和第 95 百分位数 p95。吞吐按轮次统计，延迟按请求统计。原始数据、峰值显存、ZOS 计数和 SHA-256 输出摘要在 `samples` 中。不同轮次或模式的贪心输出有差异时，先保存数据再报错，便于排查。

## 算子和模型加载

```bash
python bench/run.py kernels --tokens 1 8 32
python bench/run.py kernels --operations rmsnorm add_rmsnorm silu rope qk_norm_rope kv_write --tokens 1 32 512
python bench/run.py kernels --operations attention --tokens 1 8 --context-tokens 2048
python bench/run.py kernels --operations mlp lm_head sampler sampling inputs --tokens 1 8
python bench/run.py loading --repeats 5
```

算子使用相同输入和权重，先检查数值，再按基线、LumenTensor、LumenTensor、基线的顺序计时。每一侧各有两组 `--repeats` 个样本，单次样本取 `--iterations` 次调用的平均时间。速度比等于基线中位数除以 LumenTensor 中位数。设备算子用 CUDA Event 计量 Graph 重放时间，采样和输入准备使用墙钟计时。采样含回读，随机采样验证输出属于 top-k 20、top-p 0.95、温度 0.6 的候选集。输入准备比较 token、位置、槽位、长度和块表五组字段。Add+RMSNorm 的两侧都计入输入复位。

`loading` 在同一进程反复加载，磁盘文件可能命中操作系统页缓存。CPU RSS 是进程历史峰值。加载时间不包括 tokenizer、KV 池初始化和 Graph 捕获。

## 采集两套引擎的新数据

仅在需要新测量时执行。以下两条命令分别使用安装了对应引擎依赖的环境，依次运行可避免两套引擎争用 GPU。

```bash
cases=(--cases prompt32 decode1 decode8 mixed8 --max-seqs 16 --pages 128 --warmup 2 --repeats 3)
python bench/run.py compare --engine lumentensor "${cases[@]}"
../vllm_learn/.venv/bin/python bench/run.py compare --engine vllm "${cases[@]}"
```

两份结果分别保存为 `compare-lumentensor.json` 和 `compare-vllm.json`。对照使用相同的输入 ID、输出长度和到达规则。每个场景统计完整请求时间，包括 `decode1` 和 `decode8`。纯解码性能请用 `decode` 子命令。

为了适配 12 GB 显存，常规对照使用 128 个 KV 块，每块 256 个 token。默认上下文 4096，单步预算 512。LumenTensor 默认用 `zos`，也可以单独指定 `--mode graph`。官方 vLLM 使用自己的 Graph、编译和异步调度。

```bash
python bench/run.py compare --cases prefix128 --prefix hash --out bench/out/prefix.json
python bench/run.py compare --cases pressure --out bench/out/pressure.json
```

`prefix128` 在每轮计时之前先写入 1024 个前缀 token，再提交 1152 个 token 的请求。`pressure` 固定 40 个 KV 块以触发抢占。报告会记录可观测的前缀命中和抢占数据。

## 正确性和性能分析

```bash
python bench/run.py reference --dtypes float16 bfloat16 --tokens 16
python bench/run.py profile --workload decode --mode graph --batch 8 --prompt-length 128
```

`reference` 在相同历史下逐步比较 logits，再独立生成并保存两边文本。若两个候选分数接近，即使数值误差很小，贪心输出也可能不同，可查看每步的候选分差。该实验同时加载两份模型。

`profile` 只采集一次预热后的请求，包含预填充和解码。可用 Perfetto 打开 `bench/out/profile.trace.json`，查看 CPU 提交、显存拷贝和 GPU 算子。采集会引入额外开销，吞吐比较请使用前三个实验。
