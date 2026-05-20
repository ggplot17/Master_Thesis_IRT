# Scalable EM Algorithm for IRT Models using Coresets

## Motivation

**Item Response Theory (IRT)** is a statistical framework for modelling the relationship between a latent ability (e.g. a student's intelligence) and observable test responses (binary: correct/incorrect). Given a matrix of examinee responses, IRT estimates:

- **Item parameters** — discrimination `a_i` (how sharply the item separates ability levels) and difficulty `b_i` (the ability at which an examinee has a 50% chance of answering correctly).
- **Examinee latent ability** `θ_jk` — how able each examinee is.

The standard **2PL (two-parameter logistic)** EM algorithm for IRT is accurate but becomes extremely slow on large datasets (thousands of items, millions of examinees), and often converges to sub-optimal local minima.

This project introduces a **scalable EM algorithm** that addresses both issues by:
1. Adding a latent group-membership weight `γ_jk` to the likelihood, which prevents the algorithm from stopping at sub-optimal convergence points.
2. Running the EM steps on a small, weighted **coreset** built via **L2S (Leverage Score Sampling)**, which provably approximates the full dataset solution within a bounded error — giving speed without sacrificing accuracy.

---
## Codebase Structure

```
scripts/
  run_experiments.py      ← entry point (run this)
IRT/
  newloop.py              ← EM algorithm + experiment classes
  datasets.py             ← dataset loaders (Basic, Realistic, Realistic3PL)
  optimizer.py            ← L-BFGS-B optimizer for 2PL log-likelihood
  l2s_sampling.py         ← Leverage Score Sampling for coreset construction
  utils.py                ← run_experiments() orchestrator
  settings.py             ← path config (DATA_DIR, RESULTS_DIR)
data/                     ← input CSVs go here
experimental-results/     ← all output files written here
```

## Setup
```bash
pip install .

Requires Python 3.11+. Key dependencies: `numpy`, `scipy`, `pandas`, `scikit-learn`, `numba`, `joblib`.
```
---

## Running Experiments

The single entry point is `scripts/run_experiments.py`.

```bash

# Labeled Dataset loaded at /data (Answers to items by examinees : Normal sampling)
python scripts/run_experiments.py --dataset realistic

#  (Answers to items by examinees : Uniform sampling)
python scripts/run_experiments.py --dataset basic --n 1000 --m 50

# Labeled Dataset loaded at /data (Answers to items by examinees with additional guessing parameter: Normal sampling)
python scripts/run_experiments.py --dataset realistic3pl --num-runs 3 --sizes 0 500
```


### Input Data

For `--dataset realistic` or `realistic3pl`, place CSV file in:

```
data/Labels.csv          # 2PL
data/Labels_3PL.csv      # 3PL
```


---

## Output

### Alpha (`α_i`) — item parameters
Shape: `(num_items, 2)`. Each row is `[a_i, b_i]` for one item:
- `a_i` **(discrimination)** — how well the item separates examinees by ability. Higher = better discriminator.
- `b_i` **(difficulty)** — the ability level at which an examinee has a 50% chance of answering correctly.

### Beta (`θ_jk`) — examinee latent ability
Shape: `(num_examinees, 2)`. The first column is the estimated ability score for each examinee. Higher score = greater ability. Example: an examinee answering 90% of items correctly gets a high `θ`; one answering 25% correctly gets a low `θ`.

### Gamma (`γ_jk`) — group membership weights
Shape: `(num_examinees, num_groups)`. Each entry is the probability that examinee `j` belongs to latent group `k`. Used internally by the EM algorithm as weights — not a direct output of interest unless debugging convergence.

### All_Costs — convergence trace
 Each row tracks the cost reduction per EM iteration for one item. A flattening curve means the algorithm has converged; large remaining differences suggest more iterations may help.

---

## Conclusion

This project demonstrates that **coreset-accelerated EM** is a viable path to scalable IRT estimation:

| Property | Full Dataset EM | Coreset EM (L2S) |
|---|---|---|
| Dataset size processed | N (full) | s << N (coreset) |
| Parameter accuracy | Baseline | Within bounded error |
| Convergence traps | Susceptible | Mitigated via γ weights |
| Scalability | O(N) per step | O(s) per step |

**Key takeaways:**
- Leverage Score Sampling selects a small, weighted subset that provably preserves the full-data likelihood up to a controlled approximation error.
- The latent group-membership weight `γ_jk` regularises the EM landscape, reducing sensitivity to bad initialisations.
- Together, these two ingredients make it practical to fit 2PL IRT models on datasets that would be intractable with standard EM.

---
