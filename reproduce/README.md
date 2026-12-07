# Reproduce paper results

Install the locked reproduction environment from the repository root:

```bash
uv sync --locked
```

Use the project Python environment in Jupyter or your editor.

| Workflow | Guide | Run order |
| --- | --- | --- |
| Single-cell | [scrna_seq/README.md](scrna_seq/README.md) | Notebooks 01–06, including SCENIC in 06 |
| Simulation | [simulated/README.md](simulated/README.md) | Notebook 01: generate data → score → plot |

Set the notebook working directory to its workflow folder. Scripts create
output folders automatically.

The single-cell notebooks download missing H5AD datasets. Notebook 06 also
downloads the SCENIC reference files needed for inference.
Scores and results are generated locally from expression and bundled priors;
no precomputed score files are required. Large inputs and generated outputs
remain excluded from Git.
