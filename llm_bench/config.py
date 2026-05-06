from dataclasses import dataclass
from typing import List
import yaml


VALID_DTYPES = {"fp16", "fp32", "int8"}


@dataclass
class ScenarioConfig:
    batch_size: int
    seq_length: int
    dtype: str


@dataclass
class BenchmarkConfig:
    model: str
    warmup_iterations: int
    benchmark_iterations: int
    max_new_tokens: int
    prompt: str
    scenarios: List[ScenarioConfig]


def load_config(path: str) -> BenchmarkConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    _validate(raw)

    scenarios = [
        ScenarioConfig(
            batch_size=s["batch_size"],
            seq_length=s["seq_length"],
            dtype=s["dtype"],
        )
        for s in raw["scenarios"]
    ]

    return BenchmarkConfig(
        model=raw["model"],
        warmup_iterations=raw["warmup_iterations"],
        benchmark_iterations=raw["benchmark_iterations"],
        max_new_tokens=raw["max_new_tokens"],
        prompt=raw["prompt"],
        scenarios=scenarios,
    )


def _validate(raw: dict) -> None:
    if not isinstance(raw.get("model"), str) or not raw["model"].strip():
        raise ValueError("config: 'model' must be a non-empty string")

    for key in ("warmup_iterations", "benchmark_iterations", "max_new_tokens"):
        val = raw.get(key)
        if not isinstance(val, int) or val < 1:
            raise ValueError(f"config: '{key}' must be a positive integer")

    if not isinstance(raw.get("prompt"), str):
        raise ValueError("config: 'prompt' must be a string")

    scenarios = raw.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) == 0:
        raise ValueError("config: 'scenarios' must be a non-empty list")

    for i, s in enumerate(scenarios):
        prefix = f"config: scenarios[{i}]"
        if not isinstance(s.get("batch_size"), int) or s["batch_size"] < 1:
            raise ValueError(f"{prefix} 'batch_size' must be a positive integer")
        if not isinstance(s.get("seq_length"), int) or s["seq_length"] < 1:
            raise ValueError(f"{prefix} 'seq_length' must be a positive integer")
        if s.get("dtype") not in VALID_DTYPES:
            raise ValueError(f"{prefix} 'dtype' must be one of {sorted(VALID_DTYPES)}")
