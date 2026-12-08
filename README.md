# TACT: Trust-Aware Coordination for Federated Multi-Agent Learning

Reference implementation for **TACT**, a trust mechanism for federated
learning that formulates the problem as multi-agent coordination: each
participant maintains a dynamic, per-peer trust belief derived from
behavioral evidence (confident-but-wrong predictions on the judging
agent's own held-out data) and predictive uncertainty, and uses that
belief to accept, down-weight, or reject each peer's contribution every
round.

This repository contains the full experimental codebase accompanying the
TACT paper: the TACT mechanism itself, all baselines and attacks
evaluated against it, and the experiment drivers used to produce every
table and figure in the paper.

## Repository structure

```
agents/          Agent abstraction: local training, held-out evaluation
                 of a peer's broadcast model (accuracy, confident-wrong
                 rate, predictive entropy).
trust/           The core trust update (trust_estimator.py): maps one
                 round of behavioral evidence to a target trust value,
                 combining an uncertainty-aware forgiveness term with a
                 confident-wrong penalty, then smooths it with momentum.
collaboration/   The discrete collaboration policy (policy.py): maps a
                 trust value to accept / downweight / reject and the
                 corresponding aggregation weight.
attacks/         Model-poisoning attacks: update negation (plain and
                 norm-bounded), an ALIE-style ("a little is enough",
                 Baruch et al. 2019) attack parameterized by a magnitude
                 multiplier z, a backdoor (BadNets-style trigger) attack
                 (backdoor.py), and an adaptive attack that shrinks the
                 final layer toward zero to evade the uncertainty-aware
                 forgiveness term directly (uncertainty_attack.py).
baselines/       FLTrust, Krum, coordinate-wise median, and trimmed mean.
models/          Compact ResNet-9, used for both CIFAR-10 and
                 Tiny-ImageNet (resolution-agnostic pooling head).
data/            CIFAR-10 loading (auto-downloads via torchvision),
                 Tiny-ImageNet-200 loading (tinyimagenet.py; requires a
                 manual download, see below), and Dirichlet non-IID
                 partitioning across agents.
analysis/        Figure generation (plots.py) and paired-bootstrap
                 confidence intervals (bootstrap_ci.py) from experiment
                 output CSVs, plus 1-to-3-seed aggregation for the
                 Tiny-ImageNet comparison (tinyimagenet_3seed.py).
experiments/     Experiment drivers (see below).
```

## Setup

```
pip install -r requirements.txt
```

Requires PyTorch with CUDA for practical runtimes; CPU works but is slow
for the full 50-round, 10-agent experiments. CIFAR-10 downloads
automatically on first run via `torchvision`.

Tiny-ImageNet-200 (the dataset-generality check) does **not** auto-download:
fetch it separately from
[`http://cs231n.stanford.edu/tiny-imagenet-200.zip`](http://cs231n.stanford.edu/tiny-imagenet-200.zip),
extract it, and pass the extracted directory (containing `wnids.txt`) via
`--data_root`.

## Running an experiment

The core script is `experiments/tact_prototype.py`. It runs `n` fully
decentralized, personalized agents (no central server or global model)
for a fixed number of communication rounds, with a configurable fraction
of adversarial agents.

```
python experiments/tact_prototype.py \
    --num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50 \
    --seed 0 --trust_momentum 0.3 --out results/example.csv
```

Key flags:
- `--alpha`: Dirichlet concentration controlling non-IID heterogeneity
  (lower = more heterogeneous; the paper sweeps `{10, 1, 0.5, 0.1}`).
- `--trust_momentum`: the trust update's temporal-memory parameter `mu`.
  **The code default is 0.8 (the original/reference value); the paper's
  main evaluation uses `mu=0.3`, selected via the sensitivity sweep in
  the Results section and applied identically throughout.** Pass
  `--trust_momentum 0.3` explicitly to reproduce the headline numbers.
- `--attack_type {reversal,alie,uncertainty,backdoor}` and
  `--poison_bounded`: select the attack family. `reversal` (default) and
  `alie` (Baruch et al. 2019, magnitude set by `--alie_z`) manipulate the
  broadcast update directly; `uncertainty` additionally shrinks the final
  layer toward zero to evade the forgiveness term without changing
  accuracy (Section 6.8); `backdoor` trains malicious agents on a
  locally trigger-poisoned shard instead of manipulating the broadcast
  state (`--backdoor_target_label`, `--backdoor_poison_frac`,
  `--backdoor_trigger_size`, `--backdoor_trigger_value`; ignores
  `--poison_lambda`/`--poison_bounded`/`--attack_onset`).
- `--no_uncertainty`, `--no_accuracy`, `--no_conf_wrong`,
  `--no_adaptive_policy`, `--no_trust`: the component ablations reported
  in the paper (see each flag's `--help` text for exactly which trust
  term, or combination, each one isolates).
- `--trust_gamma`: the forgiveness coefficient swept in the backdoor
  case study (`--trust_gamma 0` is equivalent to `--no_uncertainty`).
- `--attack_onset`: delay poisoning onset to test detection of a
  behavior change rather than a persistently malicious agent (not
  supported with `--attack_type backdoor`, see above).
- `--collude`: malicious agents broadcast one shared, pooled state
  (element-wise mean of their individually poisoned states) instead of
  independently poisoned states.
- `--dataset {cifar10,tinyimagenet}`: CIFAR-10 (default) or the
  dataset-generality check on Tiny-ImageNet-200 (see Setup above for the
  manual download step).

`experiments/personalized_median.py`, `experiments/personalized_krum.py`,
and `experiments/personalized_trimmed_mean.py` run the personalized
(no-trust, coordinate-wise median / Krum / trimmed mean) controls, and
`experiments/baseline_run.py` runs the single-global-model baselines
(FedAvg, FedProx, Krum, Trimmed Mean, FLTrust), under the same CLI
conventions; `experiments/run_tier1_confonly_hetero.py` is a
self-contained, resumable driver for the confidence-only/pure-heterogeneity
check (no attacker).

## Reproducing the paper's tables

`experiments/all_configs.py` is the single source of truth mapping every
named configuration in the paper to its exact CLI invocation, and
`experiments/run_group.py --group <name>` runs a named subset
sequentially, skipping any output file that already has the expected
number of rows (safe to re-invoke or split across machines). It covers
the main comparison, ablations, and momentum sweep, as well as the
Tiny-ImageNet dataset-generality check, the backdoor forgiveness-coefficient
sweep, the adaptive attack on the forgiveness term, the 3-seed adaptive
attacker, the collusion experiment, and the personalized controls. The
other `experiments/run_*.py` scripts are drivers for specific standalone
follow-up experiments not folded into that registry.

`analysis/bootstrap_ci.py` computes the paired-bootstrap confidence
intervals reported alongside several tables, and
`analysis/tinyimagenet_3seed.py` aggregates the Tiny-ImageNet run into
the paper's 3-seed mean/std format.

Each run writes a single CSV with one row per communication round
(accuracy, honest/malicious trust, false isolation rate). `analysis/plots.py`
regenerates the paper's figures from these CSVs.

## Notes on scope

This repository contains code only. It does not include raw experiment
output, the paper source, or any machine-specific configuration —
only what is needed to run and inspect the method itself.
