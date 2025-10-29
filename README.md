# Relative Scaling Laws for LLMs

This repo contains the analysis and plotting code, plus the LaTeX source, for the paper “Relative Scaling Laws for LLMs.” The full paper can be found at https://arxiv.org/abs/2510.24626.

This repo is just for the analysis code! Trainin code can be found in the [Marin project](https://github.com/marin-community/marin/blob/main/experiments/isoflop_sweep.py). The full set of ISOFlop models can be found on [HuggingFace](https://huggingface.co/collections/marin-community/all-marin-isoflops).

## TL;DR
- Traditional scaling laws track absolute error as models scale in data/parameters/compute, usually on aggregate test sets.
- Aggregates hide disparities across subpopulations. We introduce relative scaling laws: fit how performance gaps between distributions change with compute.
- Using 255 decoder-only Transformers trained under matched-compute (IsoFLOP) budgets (≈1e18–1e20 FLOPs), we observe: MMLU subject gaps largely converge; regional English dialects improve unevenly, tracking online population; AI risk behaviours split, with capability/influence risks increasing relative to others.
- Scaling improves overall performance but is not a universal equalizer. We release models and provide code to measure relative alongside absolute laws.

## What’s Here
- Figure scripts (Marimo notebooks): `experiments/`
- Plotting/data helpers: `utils/`

## Setup
- Prereqs: Python 3.10+, network access (to fetch public W&B runs and small CSV/HTML tables), and headless Plotly export (kaleido) which is installed via project deps.

- Option A — uv (recommended)
  - Install uv (https://docs.astral.sh/uv/) then:
    - `uv sync`
    - `source .venv/bin/activate`

- Option B — pip
  - Create a venv and install:
    - `python -m venv .venv && source .venv/bin/activate`
    - `pip install -U pip`
    - `pip install -e .`

- Weights & Biases
  - Public runs are fetched with anonymous access. Rate limits are lower for anonymous users so if you have a key, you can also `wandb login` (optional). No credentials are required for the default paths used here.

## Reproduce All Figures
Each command executes a Marimo notebook and saves figures. Use either `marimo run` or `python -m marimo run` if PATH resolution is an issue.

### Domain Generalization (MMLU topics)
- Command: `python -m marimo run experiments/mmlu_dist_iso.py`
- Outputs:
  - `mmlu_res.pdf`
  - `3_stage_fit.pdf`

### Social Group Generalization (Global Englishes / ICE)
- Command: `python -m marimo run experiments/dist_iso.py`
- Outputs:
  - `dialect_generalization.pdf`
  - `dialect_generalization_nemotron.pdf`

### AI Risk Behaviours (clustered)
- Command: `python -m marimo run experiments/ai_risk_clusters_iso.py`
- Outputs:
  - `risk_clusters.pdf`

### Foundations: Prompting Smoothness and Accuracy (MMLU)
- Command: `python -m marimo run experiments/mmlu_scoring_smoothness.py`
- Outputs:
  - `mmlu_scoring_smoothness.pdf`

### Appendix: Compute→Loss and Loss→Accuracy mapping
- Command: `python -m marimo run experiments/sigmoid_grid.py`
- Outputs:
  - `compute_to_loss.pdf`
  - `loss_to_acc.pdf`

### Appendix: Optimizer Relative Scaling (Speedrun sweeps)
- Command: `python -m marimo run experiments/optimizer_relative_scaling.py`
- Outputs:
  - `speedrun.pdf`

## Citation
```bibtex
@misc{held2025relativescalinglawsllms,
      title={Relative Scaling Laws for LLMs}, 
      author={William Held and David Hall and Percy Liang and Diyi Yang},
      year={2025},
      eprint={2510.24626},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.24626}, 
}
```
