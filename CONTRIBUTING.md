# Contributing to gmm2des

## Development setup

```bash
git clone https://github.com/MarklandGroup/gmm2des.git
cd gmm2des
uv sync --group dev
```

Or with pip:
```bash
pip install pytest ruff
```

## Code style

This project uses [ruff](https://github.com/astral-sh/ruff) for linting (configured in `pyproject.toml`). Before submitting a PR, run:

```bash
ruff check src/
ruff format src/
```

## Type checking

```bash
ty check src/
```

## Submitting changes

1. Fork the repository and create a feature branch.
2. Make your changes, ensuring `ruff check` and `ty check` pass.
3. Open a pull request with a clear description of what changed and why.

## Reporting issues

Please open a GitHub issue with a minimal reproducible example, including your Python version, OS, and relevant config/data details, including the `full_config.yaml`.
