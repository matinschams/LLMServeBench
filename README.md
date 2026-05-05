# LLMServeBench

End-to-end LLM inference benchmarking on consumer GPUs. Sweeps configurable scenarios (batch size, sequence length, quantization) and measures throughput, latency, and VRAM utilization.

## What it does

- Runs inference across a matrix of batch sizes, sequence lengths, and dtypes (fp16, fp32, int8)
- Measures tokens/sec, time to first token (TTFT), p50/p95/p99 latency, and peak VRAM
- Outputs a rich terminal table, timestamped JSON report, and Pareto frontier scatter plot
- GitHub Actions CI compares results against a committed baseline to catch code regressions

## Quickstart

```bash
pip install -r requirements.txt
python -m llm_bench run --config configs/default.yaml
```

## Configuration

Edit `configs/default.yaml` to change the model, iteration counts, and benchmark scenarios:

```yaml
model: "gpt2"
warmup_iterations: 3
benchmark_iterations: 10
max_new_tokens: 50
prompt: "The future of artificial intelligence is"
scenarios:
  - batch_size: 1
    seq_length: 128
    dtype: fp16
  - batch_size: 1
    seq_length: 128
    dtype: int8
```

Supported dtypes: `fp16`, `fp32`, `int8` (int8 requires CUDA and bitsandbytes).

## Output

```
llm-bench v0.1.0
Model: gpt2
Device: NVIDIA Tesla T4 (15.0 GB)
Running 4 scenarios...

[1/4] fp16 | batch=1 | seqlen=128 ... done (14.2s)
[2/4] fp16 | batch=4 | seqlen=128 ... done (11.8s)
[3/4] fp16 | batch=1 | seqlen=512 ... done (18.3s)
[4/4] int8 | batch=1 | seqlen=128 ... done (16.1s)

┌──────────┬───────┬─────────┬───────────┬───────────┬───────────┐
│ dtype    │ batch │ seqlen  │  tok/s    │ ttft(ms)  │ vram(mb)  │
├──────────┼───────┼─────────┼───────────┼───────────┼───────────┤
│ fp16     │ 1     │ 128     │  142.3    │  18.2     │  548      │
│ fp16     │ 4     │ 128     │  487.1    │  22.7     │  1204     │
│ fp16     │ 1     │ 512     │   98.6    │  31.4     │  892      │
│ int8     │ 1     │ 128     │  118.9    │  21.1     │  312      │
└──────────┴───────┴─────────┴───────────┴───────────┴───────────┘

Results saved to: results/benchmark_20260505_143022.json
Pareto plot saved to: results/pareto_20260505_143022.png
```

## CI note

The GitHub Actions workflow runs benchmarks in CPU mode against a committed baseline. This catches **code regressions** (bugs that alter benchmarking logic) — not GPU performance regressions, since CI has no GPU access.

## Requirements

- Python 3.10+
- CUDA-capable GPU recommended (T4 or better); CPU fallback supported
- torch, transformers, bitsandbytes, click, pyyaml, rich, matplotlib
