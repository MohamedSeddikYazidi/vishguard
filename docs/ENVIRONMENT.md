# Reproducible Python environment

## Current choice

Use uv with `pyproject.toml`, `.python-version`, and `uv.lock`. `pyproject.toml` declares direct dependencies and groups; `uv.lock` resolves transitive packages. The existing `venv/` is not the project environment. uv creates `.venv/`, which is ignored by Git. Python 3.13.12 is pinned because both frozen split metadata files record that exact interpreter version. Changing it would change deterministic metadata and require a separately reviewed reproducibility decision.

The current implementation needs NumPy, SciPy, scikit-learn, and PyYAML directly; DVC with S3 support runs the data pipeline. The standard library runs the tests. The `dev` group supplies Ruff. The `eda` group supplies pandas, openpyxl, matplotlib, IPython, ipykernel, and Jinja2 (required by the existing pandas `.style` calls) for the two text notebooks. PyTorch, Transformers, audio-processing libraries, and GPU runtimes are not installed by this environment definition yet; add them only with a concrete model or audio implementation and verify the chosen cloud platform.

uv fits this Python-only repository because it handles interpreter selection, isolated environments, dependency groups, and a cross-platform lockfile in one workflow. pip-tools would require separate Python and environment management and platform-specific compiled requirements; Conda would add a separate environment specification without improving the current split pipeline. A future native audio or GPU stack may need platform-specific package sources or a separate image, but that is not required for today's code.

## Teammate setup

Install uv using its official instructions if it is not already available. From a clone containing `uv.lock`, on Windows PowerShell:

```powershell
uv --version
uv sync --locked
.\.venv\Scripts\Activate.ps1
python --version
python -m unittest discover -s tests -q
ruff check src tests
dvc status
python -m src.data.splits validate
python -m src.data.splits validate --params configs/splits/v1.yaml
```

For notebook work, use `uv sync --locked --group eda` before activating `.venv`. The text EDA runner is `python tests/run_notebook.py notebooks/01_vishguard_text_eda.ipynb` or `.../02_aslc448_text_eda.ipynb`; it reads the local DVC dataset and may produce descriptive output. The EDA group includes a Jupyter kernel for interactive use, but no notebook server is required by the repository.

On Linux or a cloud CPU machine, use `uv sync --locked --no-dev` for pipeline-only work, then `source .venv/bin/activate` and run the same Python/DVC commands. uv can install the pinned Python version if it is unavailable locally. Dataset retrieval requires a separately configured DVC remote; no AWS settings are part of this environment definition.

## Future dependencies and GPU work

Add a library only when code first requires it: `uv add <package>` for a core runtime import, `uv add --group dev <tool>` for development, or `uv add --group eda <package>` for notebook analysis. Review the updated `pyproject.toml` and `uv.lock`, run `uv sync --locked`, tests, Ruff, both frozen split validations, and DVC status. A changed split artifact or software-version field requires investigation and explicit review; do not silently regenerate approved outputs.

For PyTorch, Transformers, or audio work, first select the cloud OS, GPU model, driver/CUDA stack, and supported wheel index. Add only the dependencies needed by the chosen model; use a separate optional group or environment/image if CPU and CUDA wheels conflict. Verify the model environment can read the frozen v2 manifests. Do not assume that a lockfile alone makes CUDA kernels, drivers, BLAS behavior, or model training bitwise deterministic across machines.

The lockfile fixes Python package versions and platform-specific wheel hashes; it does not freeze the OS, CPU/GPU hardware, external drivers, or dataset bytes. `dvc.lock` and the split metadata/checksums cover the data and split artifacts. Keep those controls together for reproducible experiments.

## Local verification (2026-12-12)

The final lock recreated a second clean Windows virtual environment with Python 3.13.12 and 143 installed packages, without inheriting packages from the previous `venv/` or the first `.venv/`. Imports and 12 automated tests passed there; that temporary environment was removed after verification. The project `.venv` passed the same tests, Ruff, both v1/v2 split validations, both text EDA notebook runners, and DVC status. Forced DVC reproduction under the final lock preserved all ten v1/v2 manifest, metadata, and report SHA-256 hashes. The notebook runner uses a non-interactive plot backend, so plot-display warnings are expected. No Linux, cloud GPU, or cross-OS byte identity was tested.

Phase 1 uses the optional `multimodal` group with PyTorch 2.10.0+cu128. The installed Windows Python 3.13.12 environment passed synthetic GPU verification. To provision another environment on compatible hardware, run `uv sync --locked --group eda --group multimodal`. In the existing environment, verify with `uv run --no-sync python -m src.features.cli cuda-check`. See [MULTIMODAL_ARCHITECTURE.md](MULTIMODAL_ARCHITECTURE.md) for encoder and cache commands.
