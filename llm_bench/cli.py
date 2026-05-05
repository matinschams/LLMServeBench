import click
from llm_bench import __version__


@click.group()
@click.version_option(version=__version__, prog_name="llm-bench")
def cli():
    pass


@cli.command()
@click.option("--config", default="configs/default.yaml", show_default=True, help="Path to benchmark config YAML.")
def run(config):
    """Run LLM inference benchmarks."""
    click.echo(f"llm-bench v{__version__}")
    click.echo(f"Config: {config}")
