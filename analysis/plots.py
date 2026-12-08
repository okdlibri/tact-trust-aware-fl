"""Figures for the paper. Output as PDF, no titles (captions carry that
role in the paper), clean/minimal style. Run from the repo root.
"""
import csv
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# Colorblind-safe, print-safe palette (Okabe-Ito subset).
COLORS = {
    "fedavg": "#999999",
    "fedprox": "#56B4E9",
    "krum": "#E69F00",
    "trimmedmean": "#009E73",
    "tact": "#D55E00",
    "honest": "#0072B2",
    "malicious": "#D55E00",
    "m0.3": "#D55E00",
    "m0.8": "#999999",
}


def load(path):
    with open(path) as f:
        return list(csv.reader(f))[1:]


def col(rows, idx):
    return np.array([float(r[idx]) for r in rows])


def mean_std_across_seeds(paths, col_idx):
    series = [col(load(p), col_idx) for p in paths]
    n = min(len(s) for s in series)
    series = np.stack([s[:n] for s in series])
    return series.mean(axis=0), series.std(axis=0)


def fig_learning_and_trust():
    """Figure: (left) accuracy vs round for all methods; (right) TACT's
    honest vs malicious trust vs round, same experiment. mean +/- std over
    3 seeds. Main evaluation condition: alpha=0.5, 20% malicious, unbounded
    model poisoning, TACT at the selected momentum=0.3."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

    methods = [
        ("fedavg", "FedAvg", os.path.join(RESULTS, "mvp", "fedavg_seed{}.csv")),
        ("fedprox", "FedProx", os.path.join(RESULTS, "mvp", "fedprox_seed{}.csv")),
        ("krum", "Krum", os.path.join(RESULTS, "mvp", "krum_seed{}.csv")),
        ("trimmedmean", "Trimmed Mean", os.path.join(RESULTS, "mvp", "trimmedmean_seed{}.csv")),
        ("tact", "TACT", os.path.join(RESULTS, "momentum_sweep", "tact_m0.3_seed{}.csv")),
    ]
    ax = axes[0]
    for key, label, pattern in methods:
        paths = [pattern.format(s) for s in (0, 1, 2)]
        mean, std = mean_std_across_seeds(paths, 1)
        rounds = np.arange(1, len(mean) + 1)
        ax.plot(rounds, mean * 100, label=label, color=COLORS[key], linewidth=1.4)
        ax.fill_between(rounds, (mean - std) * 100, (mean + std) * 100, color=COLORS[key], alpha=0.15, linewidth=0)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", fontsize=7, ncol=1)

    ax = axes[1]
    tact_paths = [os.path.join(RESULTS, "momentum_sweep", f"tact_m0.3_seed{s}.csv") for s in (0, 1, 2)]
    h_mean, h_std = mean_std_across_seeds(tact_paths, 2)
    m_mean, m_std = mean_std_across_seeds(tact_paths, 3)
    rounds = np.arange(1, len(h_mean) + 1)
    ax.plot(rounds, h_mean, label="Honest trust", color=COLORS["honest"], linewidth=1.4)
    ax.fill_between(rounds, h_mean - h_std, h_mean + h_std, color=COLORS["honest"], alpha=0.15, linewidth=0)
    ax.plot(rounds, m_mean, label="Malicious trust", color=COLORS["malicious"], linewidth=1.4)
    ax.fill_between(rounds, m_mean - m_std, m_mean + m_std, color=COLORS["malicious"], alpha=0.15, linewidth=0)
    ax.axhline(0.1, color="black", linestyle=":", linewidth=1.0, label="Reject threshold")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Trust")
    ax.set_ylim(-0.02, 1.0)
    ax.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_learning_and_trust.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_heterogeneity():
    """Figure: false isolation and honest trust vs. heterogeneity (alpha),
    zero-malicious condition. Demonstrates heterogeneity alone does not
    cause false isolation except at the most extreme level tested.

    Uses the hetero_alpha{a}_m0.3.csv files (re-run 2026-10-05 at the
    paper's selected momentum=0.3), not the original hetero_alpha{a}.csv
    files, which were silently computed at the pre-selection default
    momentum=0.8 -- inconsistent with the paper's claim that mu=0.3 is
    used throughout. The two differ only slightly (no active attacker to
    react to), but this keeps Table 4 and this figure genuinely matched."""
    alphas = [10, 1, 0.5, 0.1]
    labels = ["10", "1", "0.5", "0.1"]
    fiso, trust = [], []
    for a in alphas:
        rows = load(os.path.join(RESULTS, "extra", f"hetero_alpha{a}_m0.3.csv"))
        fiso.append(np.mean([float(r[4]) for r in rows[-5:]]) * 100)
        trust.append(np.mean([float(r[2]) for r in rows[-5:]]))

    fig, ax1 = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(alphas))
    bars = ax1.bar(x, fiso, color=COLORS["malicious"], alpha=0.75, width=0.5, label="False isolation")
    ax1.set_ylabel("False isolation (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel(r"Heterogeneity ($\alpha$, lower = more heterogeneous)")
    ax1.set_ylim(0, max(fiso) * 1.3 + 1)

    ax2 = ax1.twinx()
    ax2.plot(x, trust, color=COLORS["honest"], marker="o", markersize=4, linewidth=1.4, label="Honest trust")
    ax2.set_ylabel("Honest trust")
    ax2.set_ylim(0, 1.0)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_heterogeneity.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_adaptive_tradeoff():
    """Figure: malicious trust (down) and false isolation (up) over rounds,
    mu=0.3 vs mu=0.8, adaptive attacker (alpha=0.1, onset round 21)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharex=True)

    configs = [
        ("m0.3", r"$\mu{=}0.3$ (selected)", [
            os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.3.csv"),
            os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.3_seed1.csv"),
            os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.3_seed2.csv"),
        ]),
        ("m0.8", r"$\mu{=}0.8$ (reference)", [
            os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.8_seed0.csv"),
            os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.8_seed1.csv"),
            os.path.join(RESULTS, "extra", "adaptive_alpha0.1_momentum0.8_seed2.csv"),
        ]),
    ]

    ax = axes[0]
    for key, label, paths in configs:
        mean, std = mean_std_across_seeds(paths, 3)
        rounds = np.arange(1, len(mean) + 1)
        ax.plot(rounds, mean, label=label, color=COLORS[key], linewidth=1.4)
        ax.fill_between(rounds, mean - std, mean + std, color=COLORS[key], alpha=0.15, linewidth=0)
    ax.axvline(21, color="black", linestyle="--", linewidth=1.0)
    ax.axhline(0.1, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Malicious trust")
    ax.set_ylim(-0.02, 1.0)
    ax.legend(loc="center right", fontsize=7)

    ax = axes[1]
    for key, label, paths in configs:
        mean, std = mean_std_across_seeds(paths, 4)
        mean, std = mean * 100, std * 100
        rounds = np.arange(1, len(mean) + 1)
        ax.plot(rounds, mean, label=label, color=COLORS[key], linewidth=1.4)
        ax.fill_between(rounds, mean - std, mean + std, color=COLORS[key], alpha=0.15, linewidth=0)
    ax.axvline(21, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("False isolation (%)")
    ax.legend(loc="upper left", fontsize=7)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_adaptive_tradeoff.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_uncertainty_attack():
    """Figure: honest vs. malicious trust over rounds for the adaptive
    attack on the uncertainty-aware forgiveness term (Section 6.7),
    unbounded (left) and bounded (right) poisoning, full TACT (with
    uncertainty-awareness). mean +/- std over 3 seeds. Visualizes the
    brief exploit window (malicious trust rises above honest trust, then
    falls back) summarized numerically in Tables 12-13."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)

    conditions = [
        ("Unbounded", [os.path.join(RESULTS, "uncertainty_attack", f"tact_uq_seed{s}.csv") for s in (0, 1, 2)]),
        ("Bounded", [os.path.join(RESULTS, "uncertainty_attack", f"tact_uq_bounded_seed{s}.csv") for s in (0, 1, 2)]),
    ]
    for ax, (title, paths) in zip(axes, conditions):
        h_mean, h_std = mean_std_across_seeds(paths, 2)
        m_mean, m_std = mean_std_across_seeds(paths, 3)
        rounds = np.arange(1, len(h_mean) + 1)
        ax.plot(rounds, h_mean, label="Honest trust", color=COLORS["honest"], linewidth=1.4)
        ax.fill_between(rounds, h_mean - h_std, h_mean + h_std, color=COLORS["honest"], alpha=0.15, linewidth=0)
        ax.plot(rounds, m_mean, label="Malicious trust", color=COLORS["malicious"], linewidth=1.4)
        ax.fill_between(rounds, m_mean - m_std, m_mean + m_std, color=COLORS["malicious"], alpha=0.15, linewidth=0)
        ax.axhline(0.1, color="black", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Communication round")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-0.02, 1.0)
    axes[0].set_ylabel("Trust")
    axes[0].legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_uncertainty_attack.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_alie_sweep():
    """Figure: accuracy vs. ALIE attack magnitude z, TACT vs. personalized
    median (Table 3/tab:alie). Visualizes the magnitude-dependent reversal:
    TACT's advantage holds at moderate z but reverses at the highest z
    tested. Individual seed values shown as faint points; mean +/- std
    plotted where 3 seeds are available (z=1.5 median has only 2, no
    std, per Table 3's own convention)."""
    zs = [0.5, 1.0, 1.5, 2.0]
    series = {
        "tact": {
            0.5: [os.path.join(RESULTS, "zsweep", "tact_alie_z0.5_seed0.csv")],
            1.0: [os.path.join(RESULTS, "personalized_controls", f"tact_full_alie_v2_seed{s}.csv") for s in (0, 1, 2)],
            1.5: [os.path.join(RESULTS, "zsweep", f"tact_alie_z1.5_seed{s}.csv") for s in (0, 1, 2)],
            2.0: [os.path.join(RESULTS, "zsweep", f"tact_alie_z2.0_seed{s}.csv") for s in (0, 1, 2)],
        },
        "median": {
            0.5: [os.path.join(RESULTS, "zsweep", "median_alie_z0.5_seed0.csv")],
            1.0: [os.path.join(RESULTS, "personalized_controls", f"personalized_median_alie_v2_seed{s}.csv") for s in (0, 1, 2)],
            1.5: [os.path.join(RESULTS, "zsweep", f"median_alie_z1.5_seed{s}.csv") for s in (0, 2)],
            2.0: [os.path.join(RESULTS, "zsweep", f"median_alie_z2.0_seed{s}.csv") for s in (0, 1, 2)],
        },
    }
    labels = {"tact": "TACT", "median": "Personalized median"}
    colors = {"tact": COLORS["tact"], "median": "#555555"}

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for key in ("tact", "median"):
        means, stds = [], []
        for z in zs:
            paths = series[key][z]
            vals = np.array([col(load(p), 1)[-5:].mean() for p in paths]) * 100
            ax.scatter([z] * len(vals), vals, color=colors[key], s=10, alpha=0.4, zorder=2)
            means.append(vals.mean())
            stds.append(vals.std() if len(vals) == 3 else 0.0)
        means, stds = np.array(means), np.array(stds)
        ax.plot(zs, means, label=labels[key], color=colors[key], linewidth=1.4, marker="o", markersize=4, zorder=3)
        ax.fill_between(zs, means - stds, means + stds, color=colors[key], alpha=0.15, linewidth=0)
    ax.set_xlabel(r"ALIE attack magnitude $z$")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(zs)
    ax.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_alie_sweep.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def _last5_mean(path, col_idx):
    rows = load(path)
    return col(rows, col_idx)[-5:].mean()


def fig_component_ablation():
    """Figure: grouped bars for the component-ablation grid (Table
    tab:ablation-extended) -- accuracy and trust separation (TS) across
    the 6 evidence-term variants. 3-seed mean +/- std, last 5 rounds of
    50, same files the table's numbers come from
    (results/ablation_grid/{variant}_seed{0,1,2}.csv)."""
    variants = [
        ("full", "Full\nTACT"),
        ("no_uq", "No\nUQ"),
        ("no_confidence", "No conf.\n-wrong"),
        ("accuracy_only", "Accuracy\nonly"),
        ("confidence_only", "Confidence\nonly"),
        ("no_momentum", "No\nmomentum"),
    ]
    accs, acc_stds, tss, ts_stds = [], [], [], []
    for key, _ in variants:
        paths = [os.path.join(RESULTS, "ablation_grid", f"{key}_seed{s}.csv") for s in (0, 1, 2)]
        a = np.array([_last5_mean(p, 1) for p in paths]) * 100
        th = np.array([_last5_mean(p, 2) for p in paths])
        tm = np.array([_last5_mean(p, 3) for p in paths])
        ts = th - tm
        accs.append(a.mean()); acc_stds.append(a.std())
        tss.append(ts.mean()); ts_stds.append(ts.std())

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(variants))
    labels = [v[1] for v in variants]

    ax = axes[0]
    ax.bar(x, accs, yerr=acc_stds, color=COLORS["tact"], alpha=0.8, width=0.6, capsize=2)
    ax.axhline(10, color="black", linestyle=":", linewidth=1.0)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(0, 100)

    ax = axes[1]
    bar_colors = [COLORS["honest"] if t >= 0 else COLORS["malicious"] for t in tss]
    ax.bar(x, tss, yerr=ts_stds, color=bar_colors, alpha=0.8, width=0.6, capsize=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Trust separation")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_component_ablation.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_backdoor_gamma():
    """Figure: ASR, trust separation, and false isolation vs. the
    forgiveness coefficient gamma (Table tab:backdoor-gamma). 3-seed mean
    +/- std, last 5 rounds of 50, same files the table's numbers come
    from (results_pull/backdoor_v3_evidence{,_g050,_g025,_nouq})."""
    gammas = [0.70, 0.50, 0.25, 0.00]
    dirs = ["backdoor_v3_evidence", "backdoor_v3_evidence_g050",
            "backdoor_v3_evidence_g025", "backdoor_v3_evidence_nouq"]
    base = os.path.join(RESULTS, "..", "results_pull")
    asrs, asr_stds, tss, ts_stds, fis, fi_stds = [], [], [], [], [], []
    for d in dirs:
        paths = [os.path.join(base, d, f"tact_seed{s}.csv") for s in (0, 1, 2)]
        asr = np.array([_last5_mean(p, 5) for p in paths]) * 100
        th = np.array([_last5_mean(p, 2) for p in paths])
        tm = np.array([_last5_mean(p, 3) for p in paths])
        fi = np.array([_last5_mean(p, 4) for p in paths]) * 100
        ts = th - tm
        asrs.append(asr.mean()); asr_stds.append(asr.std())
        tss.append(ts.mean()); ts_stds.append(ts.std())
        fis.append(fi.mean()); fi_stds.append(fi.std())

    fig, ax1 = plt.subplots(figsize=(3.6, 2.6))
    x = np.arange(len(gammas))
    width = 0.35
    ax1.bar(x - width / 2, asrs, width, yerr=asr_stds, color=COLORS["malicious"],
            alpha=0.8, capsize=2, label="ASR")
    ax1.bar(x + width / 2, fis, width, yerr=fi_stds, color="#999999",
            alpha=0.8, capsize=2, label="False isolation")
    ax1.set_ylabel("ASR / False isolation (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(g) for g in gammas])
    ax1.set_xlabel(r"Forgiveness coefficient $\gamma$")

    ax2 = ax1.twinx()
    ax2.plot(x, tss, color=COLORS["honest"], marker="o", markersize=4, linewidth=1.4, label="Trust separation")
    ax2.set_ylabel("Trust separation")
    ax2.set_ylim(0, max(tss) * 1.3)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=6.5)

    fig.tight_layout()
    path = os.path.join(OUT, "fig_backdoor_gamma.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    fig_learning_and_trust()
    fig_heterogeneity()
    fig_adaptive_tradeoff()
    fig_uncertainty_attack()
    fig_alie_sweep()
    fig_component_ablation()
    fig_backdoor_gamma()
