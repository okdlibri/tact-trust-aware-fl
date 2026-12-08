"""Tier 3 journal-revision item: aggregate Tiny-ImageNet TACT/FedAvg/TrimmedMean from
1 seed to 3 seeds (tab:tinyimagenet), matching the main table's 3-seed mean +- std rigor.

Reads results/tinyimagenet/{tact,fedavg,trimmedmean}_seed{0,1,2}.csv (final round only;
this is a single-point-in-time comparison the same way the existing single-seed table was,
just averaged over seeds instead of reported from one run). No new runs.

Run only after seed 1 and seed 2 finish (launch_tier3.sh on the remote box).

Writes tinyimagenet_3seed_report.md next to this script.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results", "tinyimagenet")
OUT_MD = os.path.join(HERE, "tinyimagenet_3seed_report.md")

SEEDS = [0, 1, 2]
ROUNDS = 50

lines = []


def p(s=""):
    lines.append(s)


def final_round(path, col):
    df = pd.read_csv(path)
    row = df[df["round"] == ROUNDS]
    if row.empty:
        return float("nan")
    return row[col].iloc[0]


def mean_std(vals):
    vals = np.asarray(vals, dtype=float)
    return vals.mean(), vals.std()


def fmt(mean, std):
    return f"{mean*100:.1f}\\% $\\pm$ {std*100:.1f}"


p("# Tiny-ImageNet 3-seed aggregation (round 50)\n")

tact_paths = [os.path.join(RESULTS, f"tact_seed{s}.csv") for s in SEEDS]
missing = [path for path in tact_paths if not os.path.exists(path)]
if missing:
    p(f"MISSING: {missing} -- seeds 1/2 not finished yet, re-run once they land.")
else:
    tact_acc = [final_round(p_, "mean_honest_test_acc") for p_ in tact_paths]
    tact_th = [final_round(p_, "trust_honest") for p_ in tact_paths]
    tact_tm = [final_round(p_, "trust_malicious") for p_ in tact_paths]
    tact_fi = [final_round(p_, "false_isolation_rate") for p_ in tact_paths]

    p("## TACT\n")
    p(f"- Accuracy: {fmt(*mean_std(tact_acc))} (per-seed: {[f'{x:.4f}' for x in tact_acc]})")
    p(f"- Trust (honest): {np.mean(tact_th):.3f} $\\pm$ {np.std(tact_th):.3f} "
      f"(per-seed: {[f'{x:.4f}' for x in tact_th]})")
    p(f"- Trust (malicious): {np.mean(tact_tm):.2e} $\\pm$ {np.std(tact_tm):.2e} "
      f"(per-seed: {[f'{x:.2e}' for x in tact_tm]})")
    p(f"- False isolation: {np.mean(tact_fi)*100:.1f}\\% $\\pm$ {np.std(tact_fi)*100:.1f} "
      f"(per-seed: {[f'{x:.4f}' for x in tact_fi]})")

    for method in ["fedavg", "trimmedmean"]:
        paths = [os.path.join(RESULTS, f"{method}_seed{s}.csv") for s in SEEDS]
        missing_m = [path for path in paths if not os.path.exists(path)]
        p(f"\n## {method}\n")
        if missing_m:
            p(f"MISSING: {missing_m}")
            continue
        acc = [final_round(p_, "test_acc") for p_ in paths]
        p(f"- Accuracy: {fmt(*mean_std(acc))} (per-seed: {[f'{x:.4f}' for x in acc]})")

    p("\n## Draft Table~\\ref{tab:tinyimagenet} row values (paste after computing)\n")
    p("```")
    p(f"TACT & {fmt(*mean_std(tact_acc))} & {np.mean(tact_th):.3f} $\\pm$ {np.std(tact_th):.3f}"
      f" & {np.mean(tact_tm):.1e} $\\pm$ {np.std(tact_tm):.1e} \\\\")
    p("```")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"Wrote {OUT_MD}")
print("\n".join(lines))
