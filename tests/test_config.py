import pytest
import yaml
import tempfile
import os
from llm_bench.config import load_config, BenchmarkConfig, ScenarioConfig


def write_yaml(tmp_path, data):
    path = os.path.join(tmp_path, "config.yaml")
    with open(path, "w") as f:
        yaml.dump(data, f)
    return path


VALID = {
    "model": "gpt2",
    "warmup_iterations": 2,
    "benchmark_iterations": 5,
    "max_new_tokens": 20,
    "prompt": "Hello world",
    "scenarios": [
        {"batch_size": 1, "seq_length": 128, "dtype": "fp16"},
    ],
}


def test_valid_config_returns_dataclass(tmp_path):
    path = write_yaml(tmp_path, VALID)
    cfg = load_config(path)
    assert isinstance(cfg, BenchmarkConfig)
    assert cfg.model == "gpt2"
    assert cfg.warmup_iterations == 2
    assert cfg.benchmark_iterations == 5
    assert cfg.max_new_tokens == 20
    assert len(cfg.scenarios) == 1
    assert isinstance(cfg.scenarios[0], ScenarioConfig)
    assert cfg.scenarios[0].batch_size == 1
    assert cfg.scenarios[0].dtype == "fp16"


def test_multiple_scenarios(tmp_path):
    data = {**VALID, "scenarios": [
        {"batch_size": 1, "seq_length": 128, "dtype": "fp16"},
        {"batch_size": 4, "seq_length": 256, "dtype": "int8"},
    ]}
    cfg = load_config(write_yaml(tmp_path, data))
    assert len(cfg.scenarios) == 2
    assert cfg.scenarios[1].dtype == "int8"


def test_missing_model_raises(tmp_path):
    data = {k: v for k, v in VALID.items() if k != "model"}
    with pytest.raises(ValueError, match="model"):
        load_config(write_yaml(tmp_path, data))


def test_empty_model_raises(tmp_path):
    with pytest.raises(ValueError, match="model"):
        load_config(write_yaml(tmp_path, {**VALID, "model": "   "}))


def test_zero_warmup_iterations_raises(tmp_path):
    with pytest.raises(ValueError, match="warmup_iterations"):
        load_config(write_yaml(tmp_path, {**VALID, "warmup_iterations": 0}))


def test_zero_benchmark_iterations_raises(tmp_path):
    with pytest.raises(ValueError, match="benchmark_iterations"):
        load_config(write_yaml(tmp_path, {**VALID, "benchmark_iterations": 0}))


def test_zero_max_new_tokens_raises(tmp_path):
    with pytest.raises(ValueError, match="max_new_tokens"):
        load_config(write_yaml(tmp_path, {**VALID, "max_new_tokens": 0}))


def test_empty_scenarios_raises(tmp_path):
    with pytest.raises(ValueError, match="scenarios"):
        load_config(write_yaml(tmp_path, {**VALID, "scenarios": []}))


def test_invalid_dtype_raises(tmp_path):
    data = {**VALID, "scenarios": [{"batch_size": 1, "seq_length": 128, "dtype": "bf16"}]}
    with pytest.raises(ValueError, match="dtype"):
        load_config(write_yaml(tmp_path, data))


def test_invalid_batch_size_raises(tmp_path):
    data = {**VALID, "scenarios": [{"batch_size": 0, "seq_length": 128, "dtype": "fp16"}]}
    with pytest.raises(ValueError, match="batch_size"):
        load_config(write_yaml(tmp_path, data))


def test_invalid_seq_length_raises(tmp_path):
    data = {**VALID, "scenarios": [{"batch_size": 1, "seq_length": -1, "dtype": "fp16"}]}
    with pytest.raises(ValueError, match="seq_length"):
        load_config(write_yaml(tmp_path, data))
