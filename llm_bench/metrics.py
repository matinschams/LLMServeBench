import time
import torch


class CPUTimer:
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self._end = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (self._end - self._start) * 1000


class GPUTimer:
    def __enter__(self):
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        self._start.record()
        return self

    def __exit__(self, *args):
        self._end.record()
        torch.cuda.synchronize()

    @property
    def elapsed_ms(self) -> float:
        return self._start.elapsed_time(self._end)


def reset_vram_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def compute_throughput(total_tokens: int, elapsed_times_ms: list) -> float:
    total_time_s = sum(elapsed_times_ms) / 1000
    if total_time_s == 0:
        return 0.0
    return total_tokens / total_time_s


def measure_ttft(model, inputs: dict, timer_cls) -> float:
    with timer_cls() as t:
        model.generate(**inputs, max_new_tokens=1, pad_token_id=model.config.eos_token_id)
    return t.elapsed_ms


def compute_percentiles(elapsed_times_ms: list) -> dict:
    sorted_times = sorted(elapsed_times_ms)
    n = len(sorted_times)

    def percentile(p):
        idx = int((p / 100) * n)
        idx = min(idx, n - 1)
        return sorted_times[idx]

    return {
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
        "mean_ms": sum(sorted_times) / n,
    }
