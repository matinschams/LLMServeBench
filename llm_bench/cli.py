import click
from llm_bench import __version__
from llm_bench.config import load_config


@click.group()
@click.version_option(version=__version__, prog_name="llm-bench")
def cli():
    pass


@cli.command()
@click.option("--config", default="configs/default.yaml", show_default=True, help="Path to benchmark config YAML.")
def run(config):
    """Run LLM inference benchmarks."""
    click.echo(f"llm-bench v{__version__}")

    cfg = load_config(config)
    click.echo(f"Model:                {cfg.model}")
    click.echo(f"Warmup iterations:    {cfg.warmup_iterations}")
    click.echo(f"Benchmark iterations: {cfg.benchmark_iterations}")
    click.echo(f"Max new tokens:       {cfg.max_new_tokens}")
    click.echo(f"Scenarios:            {len(cfg.scenarios)}")
    for i, s in enumerate(cfg.scenarios):
        click.echo(f"  [{i+1}] dtype={s.dtype}  batch={s.batch_size}  seqlen={s.seq_length}")
