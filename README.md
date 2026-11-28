# Deep Hedging under Transaction Costs

## Project goal

Build a small, CPU-friendly course project exploring deep hedging under transaction costs, with reproducible simulations, benchmarks, and evaluation.

## Paper

Hans Buehler, Lukas Gonon, Josef Teichmann, and Ben Wood (2019), “Deep hedging,” *Quantitative Finance*, 19(8), 1271–1291. https://doi.org/10.1080/14697688.2019.1571683

## Setup

Create and activate a Python virtual environment, then install the project and its dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

For CPU-only PyTorch, select the CPU wheel for your platform using the official PyTorch installation selector if the default package index offers a CUDA-enabled build.

Run the smoke test with `pytest`.

## Repository layout

- `src/deephedge/`: package modules, organized by future project role
- `configs/`: YAML configuration, including `default.yaml`
- `tests/`: simulator, payoff, accounting, risk, strategy, and benchmark tests
- `scripts/`: numerical price and benchmark reports
- `results/`: generated outputs; ignored by Git except `.gitkeep`
- `checkpoints/`: model checkpoints; ignored by Git
- `notebooks/`: exploratory notebooks (currently empty)
- `docs/`: project conventions

## Status

Implemented: Black–Scholes and Heston path simulators, European call and call-spread payoffs, terminal P&L accounting, risk objectives, strategy networks, exact Heston call pricing, conventional delta utilities, and finite-sample training with checkpointing. Direct characteristic-function Heston Greeks are present, but accuracy validation currently fails at short maturities and low variances; no Heston hedge experiments are claimed. The Black–Scholes training script is an experiment harness, not a paper replication claim.
