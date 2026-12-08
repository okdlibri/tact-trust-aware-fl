"""Tier 1b journal-revision item: paired bootstrap confidence intervals for the paper's
headline 3-seed comparisons, replacing qualitative "noise around zero"-style judgments
with an actual interval. No new runs -- reads existing CSVs only.

With n=3 seeds the resampling is weak (statistically honest, not powerful); CIs are
reported as what they are, not oversold.

Writes bootstrap_ci_report.md next to this script.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
RESULTS_PULL = os.path.join(HERE, "..", "results_pull")
OUT_MD = os.path.join(HERE, "bootstrap_ci_report.md")

N_BOOT = 20000
ALPHA = 0.05
RNG = np.random.default_rng(0)

lines = []


def p(s=""):
    lines.append(s)


def steady_state(path, col, last_n):
    df = pd.read_csv(path)
    if col not in df.columns:
        return float("nan")
    tail = df[df["round"] > df["round"].max() - last_n]
    return tail[col].mean()


def ts_steady_state(path, last_n):
    df = pd.read_csv(path)
    tail = df[df["round"] > df["round"].max() - last_n]
    return (tail["trust_honest"] - tail["trust_malicious"]).mean()


def bootstrap_mean_ci(vals, n_boot=N_BOOT, alpha=ALPHA):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    boot = np.array([RNG.choice(vals, size=n, replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return vals.mean(), lo, hi


def bootstrap_paired_diff_ci(a, b, n_boot=N_BOOT, alpha=ALPHA):
    """a, b: per-seed steady-state values, paired by seed index (a - b)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_mean_ci(diff, n_boot, alpha)


def fmt_ci(mean, lo, hi):
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


p("# Paired bootstrap confidence intervals (n=3 seeds, 20000 resamples)\n")
p("Resampling the 3 paired per-seed differences with replacement is statistically weak at "
  "n=3 (27 possible distinct resamples), but is an honest, reproducible substitute for "
  "qualitative 'noise around zero'-style language. CIs that are wide or straddle zero are "
  "reported as such, not hidden.\n")

# ---------------------------------------------------------------------------
# 1. Component ablation grid (last 10 of 50 rounds, matches tab:ablation-extended)
# ---------------------------------------------------------------------------
p("## 1. Component ablation grid (last 10 of 50 rounds)\n")
AG = os.path.join(RESULTS, "ablation_grid")
SEEDS = [0, 1, 2]


def ag_paths(variant):
    return [os.path.join(AG, f"{variant}_seed{s}.csv") for s in SEEDS]


pairs = [("full", "confidence_only"), ("full", "no_uq"), ("full", "no_confidence"), ("full", "accuracy_only")]
p("| comparison (A - B) | honest acc diff | TS diff | false-isolation diff |")
p("|---|---|---|---|")
for a, b in pairs:
    acc_a = [steady_state(x, "mean_honest_test_acc", 10) for x in ag_paths(a)]
    acc_b = [steady_state(x, "mean_honest_test_acc", 10) for x in ag_paths(b)]
    ts_a = [ts_steady_state(x, 10) for x in ag_paths(a)]
    ts_b = [ts_steady_state(x, 10) for x in ag_paths(b)]
    fi_a = [steady_state(x, "false_isolation_rate", 10) for x in ag_paths(a)]
    fi_b = [steady_state(x, "false_isolation_rate", 10) for x in ag_paths(b)]
    acc_ci = bootstrap_paired_diff_ci(acc_a, acc_b)
    ts_ci = bootstrap_paired_diff_ci(ts_a, ts_b)
    fi_ci = bootstrap_paired_diff_ci(fi_a, fi_b)
    p(f"| {a} - {b} | {fmt_ci(*acc_ci)} | {fmt_ci(*ts_ci)} | {fmt_ci(*fi_ci)} |")

# ---------------------------------------------------------------------------
# 2. Backdoor gamma-sweep (last 5 of 50 rounds, per-gamma CI, not a paired diff)
# ---------------------------------------------------------------------------
p("\n## 2. Backdoor gamma-sweep (last 5 of 50 rounds; per-condition CI, not paired)\n")
GAMMAS = [
    ("backdoor_v3_evidence", "gamma=0.70 (default)"),
    ("backdoor_v3_evidence_g050", "gamma=0.50"),
    ("backdoor_v3_evidence_g025", "gamma=0.25"),
    ("backdoor_v3_evidence_nouq", "gamma=0.00 (no_uq)"),
]
p("| condition | ASR mean [95% CI] | TS mean [95% CI] | false-isolation mean [95% CI] |")
p("|---|---|---|---|")
for folder, label in GAMMAS:
    paths = [os.path.join(RESULTS_PULL, folder, f"tact_seed{s}.csv") for s in SEEDS]
    asr = [steady_state(x, "mean_honest_asr", 5) for x in paths]
    ts = [ts_steady_state(x, 5) for x in paths]
    fi = [steady_state(x, "false_isolation_rate", 5) for x in paths]
    p(f"| {label} | {fmt_ci(*bootstrap_mean_ci(asr))} | {fmt_ci(*bootstrap_mean_ci(ts))} | "
      f"{fmt_ci(*bootstrap_mean_ci(fi))} |")

# ---------------------------------------------------------------------------
# 3. Collusion vs. non-colluding (last 10 of 50 rounds)
# ---------------------------------------------------------------------------
p("\n## 3. Collusion vs. non-colluding counterpart (last 10 of 50 rounds, paired diff = colluding - non-colluding)\n")
COL = os.path.join(RESULTS, "collusion")

static_colluding = [os.path.join(COL, f"collude_static_seed{s}.csv") for s in SEEDS]
static_noncollude = ag_paths("full")  # identical base config minus --collude

adaptive_colluding = [os.path.join(COL, f"collude_adaptive_seed{s}.csv") for s in SEEDS]
adaptive_noncollude = [
    os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.3.csv"),
    os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.3_seed1.csv"),
    os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.3_seed2.csv"),
]

p("| condition | honest acc diff | TS diff | false-isolation diff |")
p("|---|---|---|---|")
for label, coll, noncoll, last_n in [
    ("static (alpha=0.5, attack from round 1)", static_colluding, static_noncollude, 10),
    ("adaptive-onset (alpha=0.1, onset=21)", adaptive_colluding, adaptive_noncollude, 10),
]:
    acc_c = [steady_state(x, "mean_honest_test_acc", last_n) for x in coll]
    acc_n = [steady_state(x, "mean_honest_test_acc", last_n) for x in noncoll]
    ts_c = [ts_steady_state(x, last_n) for x in coll]
    ts_n = [ts_steady_state(x, last_n) for x in noncoll]
    fi_c = [steady_state(x, "false_isolation_rate", last_n) for x in coll]
    fi_n = [steady_state(x, "false_isolation_rate", last_n) for x in noncoll]
    p(f"| {label} | {fmt_ci(*bootstrap_paired_diff_ci(acc_c, acc_n))} | "
      f"{fmt_ci(*bootstrap_paired_diff_ci(ts_c, ts_n))} | "
      f"{fmt_ci(*bootstrap_paired_diff_ci(fi_c, fi_n))} |")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"Wrote {OUT_MD}")
print("\n".join(lines))
