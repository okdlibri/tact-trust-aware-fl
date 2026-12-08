"""Tier 1 journal-revision item: does `confidence_only` retain heterogeneity tolerance
under PURE heterogeneity with no attacker (alpha=0.1, num_malicious=0)?

This is the one cell the existing component-ablation grid and the alpha=0.1
false-isolation decomposition (TACT_Revision_Plan.md item 6) never ran: item 6 used the
`full` variant only. Closes the "division of labor" argument (confident-wrong detects
attackers; accuracy+entropy-forgiveness tolerates heterogeneity) by testing the
variant that LACKS the accuracy/entropy term directly in the regime where only that
term should matter.

Resumable: skips any seed whose output file already has the full round count.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RESULTS_DIR = os.path.join(HERE, "..", "results", "tier1_confonly_hetero")
ROUNDS = 50
SEEDS = [0, 1, 2]

BASE = (
    f"--num_agents 10 --num_malicious 0 --alpha 0.1 --rounds {ROUNDS} "
    "--trust_momentum 0.3 --no_accuracy"
)


def is_complete(path, rounds=ROUNDS):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return sum(1 for _ in f) >= rounds + 1


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for seed in SEEDS:
        name = f"confidence_only_seed{seed}"
        out = os.path.join(RESULTS_DIR, f"{name}.csv")
        detail = os.path.join(RESULTS_DIR, f"{name}_detail.csv")
        peragent = os.path.join(RESULTS_DIR, f"{name}_peragent.csv")
        if is_complete(out):
            print(f"SKIP {name} (already complete)")
            continue
        cmd = [PY, os.path.join(HERE, "tact_prototype.py")] + (
            f"{BASE} --seed {seed} --out {out} --log_detail {detail} --log_peragent {peragent}"
        ).split()
        print(f"RUN {name}: {' '.join(cmd)}")
        t0 = time.time()
        result = subprocess.run(cmd)
        print(f"{'DONE' if result.returncode == 0 else 'FAILED'} {name} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
