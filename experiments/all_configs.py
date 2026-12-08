"""Single source of truth for every run that needs (re-)doing after the
BatchNorm-running-stat poisoning bug fix (2026-10-02). Each entry maps a
unique name to a full CLI invocation of either tact_prototype.py or
baseline_run.py. Used by run_group.py to execute a named subset (so work can
be split across multiple machines/GPUs) with the same per-config isolation
and skip-if-complete behavior as the original sweep scripts.
"""
import os

RESULTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

MVP_COMMON = "--num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50"
ABLATION_COMMON = MVP_COMMON + " --seed 0"

CONFIGS = {}

# --- MVP go/no-go sweep: 5 methods x 3 seeds ---
for seed in [0, 1, 2]:
    for method in ["fedavg", "fedprox", "krum", "trimmedmean"]:
        name = f"mvp_{method}_seed{seed}"
        out = os.path.join(RESULTS_ROOT, "mvp", f"{method}_seed{seed}.csv")
        CONFIGS[name] = {
            "script": "baseline_run.py",
            "args": f"--method {method} {MVP_COMMON} --seed {seed} --out {out}",
            "out": out,
        }
    name = f"mvp_tact_seed{seed}"
    out = os.path.join(RESULTS_ROOT, "mvp", f"tact_seed{seed}.csv")
    CONFIGS[name] = {"script": "tact_prototype.py", "args": f"{MVP_COMMON} --seed {seed} --out {out}", "out": out}

# --- Adaptive attacker (Section 21 / 17): high heterogeneity, 20% malicious, onset round 21 ---
out = os.path.join(RESULTS_ROOT, "extra", "adaptive_alpha0.1_mal20pct_onset21.csv")
CONFIGS["adaptive_alpha0.1"] = {
    "script": "tact_prototype.py",
    "args": f"--num_agents 10 --num_malicious 2 --alpha 0.1 --rounds 50 --attack_onset 21 --seed 0 --out {out}",
    "out": out,
}

# --- Ablations: same config as MVP TACT ---
ABLATIONS = {
    "ablation_no_uq": "--no_uncertainty",
    "ablation_no_history": "--trust_momentum 0",
    "ablation_no_adaptation": "--no_adaptive_policy",
    "ablation_no_trust": "--no_trust",
}
for name, flag in ABLATIONS.items():
    out = os.path.join(RESULTS_ROOT, "extra", f"{name}.csv")
    CONFIGS[name] = {"script": "tact_prototype.py", "args": f"{ABLATION_COMMON} {flag} --out {out}", "out": out}

# --- Bounded (norm-capped) attack: TACT-full vs TACT-no-trust ---
BOUNDED_COMMON = "--num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50 --seed 0 --poison_bounded"
CONFIGS["bounded_tact_full"] = {
    "script": "tact_prototype.py",
    "args": f"{BOUNDED_COMMON} --out {os.path.join(RESULTS_ROOT, 'bounded', 'bounded_tact_full.csv')}",
    "out": os.path.join(RESULTS_ROOT, "bounded", "bounded_tact_full.csv"),
}
CONFIGS["bounded_tact_no_trust"] = {
    "script": "tact_prototype.py",
    "args": f"{BOUNDED_COMMON} --no_trust --out {os.path.join(RESULTS_ROOT, 'bounded', 'bounded_tact_no_trust.csv')}",
    "out": os.path.join(RESULTS_ROOT, "bounded", "bounded_tact_no_trust.csv"),
}

# --- Momentum retune (2026-10-02): ablation showed trust_momentum=0 scores 80.1%
# vs default 0.8's 53.9% under the (now realistic, escalating-magnitude) unbounded
# attack -- momentum smooths/delays the trust response, giving the attacker a
# window before being downweighted. Sweep a few values x 3 seeds to find a good
# setting, same MVP config otherwise. ---
MOMENTUM_VALUES = [0.0, 0.3, 0.5]
for momentum in MOMENTUM_VALUES:
    for seed in [0, 1, 2]:
        name = f"momentum_m{momentum}_seed{seed}"
        out = os.path.join(RESULTS_ROOT, "momentum_sweep", f"tact_m{momentum}_seed{seed}.csv")
        CONFIGS[name] = {
            "script": "tact_prototype.py",
            "args": f"{MVP_COMMON} --seed {seed} --trust_momentum {momentum} --out {out}",
            "out": out,
        }

# --- Tiny-ImageNet dataset-generality check (tab:tinyimagenet), 3 seeds:
# same configuration as Table~\ref{tab:main} (alpha=0.5, norm-bounded reversal
# attack from round 1, trust_momentum=0.3), just on the 200-class, 64x64
# dataset instead of CIFAR-10. Requires tiny-imagenet-200 downloaded separately
# (http://cs231n.stanford.edu/tiny-imagenet-200.zip) and passed via --data_root;
# it is not auto-downloaded like CIFAR-10 is. ---
TINYIMAGENET_COMMON = "--dataset tinyimagenet --num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50 --poison_bounded"
for seed in [0, 1, 2]:
    out = os.path.join(RESULTS_ROOT, "tinyimagenet", f"tact_seed{seed}.csv")
    CONFIGS[f"tinyimagenet_tact_seed{seed}"] = {
        "script": "tact_prototype.py",
        "args": f"{TINYIMAGENET_COMMON} --trust_momentum 0.3 --seed {seed} --out {out}",
        "out": out,
    }
    for method in ["fedavg", "trimmedmean"]:
        out = os.path.join(RESULTS_ROOT, "tinyimagenet", f"{method}_seed{seed}.csv")
        CONFIGS[f"tinyimagenet_{method}_seed{seed}"] = {
            "script": "baseline_run.py",
            "args": f"--method {method} {TINYIMAGENET_COMMON} --seed {seed} --out {out}",
            "out": out,
        }

# --- Backdoor case study, forgiveness-coefficient (gamma) sweep
# (tab:backdoor-gamma), 3 seeds: 2 of 10 agents poison toward a fixed target
# label via a fixed trigger pattern, alpha=0.5, 50 rounds. gamma=0 disables
# uncertainty-awareness (equivalent to the no-UQ ablation). Malicious-agent
# selection is controlled automatically by tact_prototype.py whenever
# --attack_type backdoor is set (see select_controlled_malicious_ids). ---
BACKDOOR_COMMON = "--attack_type backdoor --num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50 --trust_momentum 0.3"
for gamma, tag in [(0.70, "g070"), (0.50, "g050"), (0.25, "g025"), (0.00, "g000")]:
    for seed in [0, 1, 2]:
        out = os.path.join(RESULTS_ROOT, "backdoor", f"{tag}_seed{seed}.csv")
        CONFIGS[f"backdoor_{tag}_seed{seed}"] = {
            "script": "tact_prototype.py",
            "args": f"{BACKDOOR_COMMON} --trust_gamma {gamma} --seed {seed} --out {out}",
            "out": out,
        }

# --- Adaptive attack on the forgiveness term (tab:uncertainty-attack), 3
# seeds: --attack_type uncertainty shrinks the final layer toward zero so
# accuracy is unaffected but confidence-when-wrong and entropy are pushed
# toward values that read as honest uncertainty, targeting the forgiveness
# term directly rather than evading detection incidentally. TACT vs the
# no-UQ ablation, under both unbounded and norm-bounded poisoning. ---
UNCERTAINTY_ATTACK_COMMON = "--attack_type uncertainty --num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50 --trust_momentum 0.3"
for bounded, btag in [(False, "unbounded"), (True, "bounded")]:
    bflag = " --poison_bounded" if bounded else ""
    for variant, vflag in [("tact", ""), ("noUQ", " --no_uncertainty")]:
        for seed in [0, 1, 2]:
            out = os.path.join(RESULTS_ROOT, "uncertainty_attack", f"{variant}_{btag}_seed{seed}.csv")
            CONFIGS[f"uncertainty_attack_{variant}_{btag}_seed{seed}"] = {
                "script": "tact_prototype.py",
                "args": f"{UNCERTAINTY_ATTACK_COMMON}{bflag}{vflag} --seed {seed} --out {out}",
                "out": out,
            }

# --- Adaptive attacker (tab:adaptive), 3 seeds, onset round 21, alpha=0.1:
# mu=0.3 (selected configuration) vs mu=0.8 (reference). Supersedes the
# single-seed 'adaptive_alpha0.1' config above with the paper's 3-seed
# standard; the mu=0.3, seed-0 output path matches the filename
# analysis/bootstrap_ci.py already expects for the non-colluding side of the
# collusion comparison (tab:collusion) below -- do not rename it. ---
ADAPTIVE_COMMON = "--num_agents 10 --num_malicious 2 --alpha 0.1 --rounds 50 --attack_onset 21"
for momentum in [0.3, 0.8]:
    for seed in [0, 1, 2]:
        suffix = "" if seed == 0 else f"_seed{seed}"
        out = os.path.join(RESULTS_ROOT, "extra", f"adaptive_alpha0.1_momentum{momentum}{suffix}.csv")
        CONFIGS[f"adaptive_alpha0.1_m{momentum}_seed{seed}"] = {
            "script": "tact_prototype.py",
            "args": f"{ADAPTIVE_COMMON} --trust_momentum {momentum} --seed {seed} --out {out}",
            "out": out,
        }

# --- Collusion (tab:collusion), 3 seeds: malicious agents broadcast one
# shared, pooled (element-wise mean) state instead of independently-poisoned
# states (--collude). 'Static' reuses Table~\ref{tab:main}'s bounded
# configuration; 'adaptive' reuses the mu=0.3 adaptive-attacker configuration
# above. Non-colluding counterparts are the existing full/mu=0.3 runs
# elsewhere in this file -- these output paths match what
# analysis/bootstrap_ci.py already expects. ---
for seed in [0, 1, 2]:
    out = os.path.join(RESULTS_ROOT, "collusion", f"collude_static_seed{seed}.csv")
    CONFIGS[f"collude_static_seed{seed}"] = {
        "script": "tact_prototype.py",
        "args": (
            f"--num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50 "
            f"--trust_momentum 0.3 --poison_bounded --collude --seed {seed} --out {out}"
        ),
        "out": out,
    }
    out = os.path.join(RESULTS_ROOT, "collusion", f"collude_adaptive_seed{seed}.csv")
    CONFIGS[f"collude_adaptive_seed{seed}"] = {
        "script": "tact_prototype.py",
        "args": f"{ADAPTIVE_COMMON} --trust_momentum 0.3 --collude --seed {seed} --out {out}",
        "out": out,
    }

# --- Personalized controls (tab:personalized-controls), 3 seeds, unbounded
# and bounded attack: share TACT's exact decentralized, personalized
# training/broadcast path and differ only in the peer-weighting rule
# (uniform/no-trust, coordinate-wise median, Krum, or trimmed mean instead
# of trust). Isolates what the trust mechanism itself contributes, beyond
# decentralization and personalization alone. ---
PERSONALIZED_COMMON = "--num_agents 10 --num_malicious 2 --alpha 0.5 --rounds 50"
for bounded, btag in [(False, "unbounded"), (True, "bounded")]:
    bflag = " --poison_bounded" if bounded else ""
    for seed in [0, 1, 2]:
        out = os.path.join(RESULTS_ROOT, "personalized_controls", f"fedavg_{btag}_seed{seed}.csv")
        CONFIGS[f"personalized_fedavg_{btag}_seed{seed}"] = {
            "script": "tact_prototype.py",
            "args": f"{PERSONALIZED_COMMON}{bflag} --no_trust --seed {seed} --out {out}",
            "out": out,
        }
    for script, tag in [
        ("personalized_median.py", "median"),
        ("personalized_krum.py", "krum"),
        ("personalized_trimmed_mean.py", "trimmedmean"),
    ]:
        for seed in [0, 1, 2]:
            out = os.path.join(RESULTS_ROOT, "personalized_controls", f"{tag}_{btag}_seed{seed}.csv")
            CONFIGS[f"personalized_{tag}_{btag}_seed{seed}"] = {
                "script": script,
                "args": f"{PERSONALIZED_COMMON}{bflag} --seed {seed} --out {out}",
                "out": out,
            }

# --- Assignment across 3 workers, roughly proportional to measured speed
# (V100 ~2.5x the local Quadro P2200 per round; two V100s + one P2200). ---
GROUPS = {
    "v100_0": [
        "mvp_tact_seed0", "mvp_tact_seed1",
        "mvp_fedavg_seed0", "mvp_fedavg_seed1",
        "mvp_fedprox_seed0", "mvp_fedprox_seed1",
        "ablation_no_uq", "ablation_no_history",
        "bounded_tact_full",
    ],
    "v100_1": [
        "mvp_tact_seed2",
        "mvp_krum_seed0", "mvp_krum_seed1", "mvp_krum_seed2",
        "mvp_trimmedmean_seed0", "mvp_trimmedmean_seed1", "mvp_trimmedmean_seed2",
        "ablation_no_adaptation", "ablation_no_trust",
    ],
    "p2200": [
        "mvp_fedavg_seed2", "mvp_fedprox_seed2",
        "adaptive_alpha0.1",
        "bounded_tact_no_trust",
    ],
    "momentum_v100_0": [
        "momentum_m0.0_seed0", "momentum_m0.0_seed1",
        "momentum_m0.3_seed0", "momentum_m0.3_seed1",
    ],
    "momentum_v100_1": [
        "momentum_m0.0_seed2", "momentum_m0.3_seed2",
        "momentum_m0.5_seed0", "momentum_m0.5_seed1",
    ],
    "momentum_p2200": [
        "momentum_m0.5_seed2",
    ],
}

# --- Journal-revision additions (everything registered above the "Assignment
# across 3 workers" comment): grouped by experiment family rather than by
# machine, since these were not run on the original 3-worker setup. Built
# from CONFIGS keys directly so this stays correct as entries are added. ---
GROUPS["revision_tinyimagenet"] = sorted(k for k in CONFIGS if k.startswith("tinyimagenet_"))
GROUPS["revision_backdoor"] = sorted(k for k in CONFIGS if k.startswith("backdoor_"))
GROUPS["revision_uncertainty_attack"] = sorted(k for k in CONFIGS if k.startswith("uncertainty_attack_"))
GROUPS["revision_adaptive"] = sorted(k for k in CONFIGS if k.startswith("adaptive_alpha0.1_m"))
GROUPS["revision_collusion"] = sorted(k for k in CONFIGS if k.startswith("collude_"))
GROUPS["revision_personalized_controls"] = sorted(k for k in CONFIGS if k.startswith("personalized_"))

assert sorted(sum(GROUPS.values(), [])) == sorted(CONFIGS.keys()), "GROUPS must partition all CONFIGS exactly once"
