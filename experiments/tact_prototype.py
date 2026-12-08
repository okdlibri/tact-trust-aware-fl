"""Milestone: TACT prototype (decentralized, personalized, trust-weighted).

Each honest agent keeps its OWN model. Every round it judges every peer
(honest or malicious) using its own held-out local data, updates trust,
decides accept/verify/downweight/reject, and folds peers into its own model
accordingly. Malicious agents apply a model-poisoning attack (Section 14,
Attack 2) and do not bother aggregating peers (their own utility is
irrelevant to the attack).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.agent import Agent
from attacks.alie import alie_attack
from attacks.backdoor import TriggeredEvalDataset, TriggeredTrainDataset, select_controlled_malicious_ids
from attacks.poisoning import poison_update, poison_update_bounded
from attacks.uncertainty_attack import uncertainty_attack
from baselines.median import median_aggregate
from collaboration.policy import decide, weighted_aggregate
from data.cifar10 import load_cifar10
from data.tinyimagenet import load_tinyimagenet
from data.partition import dirichlet_partition
from models.resnet9 import ResNet9
from trust.trust_estimator import update_trust

DATASET_NUM_CLASSES = {"cifar10": 10, "tinyimagenet": 200}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_agents", type=int, default=10)
    ap.add_argument("--num_malicious", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument(
        "--val_frac",
        type=float,
        default=0.15,
        help="Fraction of each agent's own local shard held out as its private "
        "judging/validation split D_i^val (Section 4), never trained on. Not swept "
        "in the paper's headline results; exposed here for the val_frac sensitivity check.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poison_lambda", type=float, default=1.0)
    ap.add_argument(
        "--poison_bounded",
        action="store_true",
        help="Use the norm-bounded poisoning attack (realistic/stealthy magnitude, never "
        "numerically explodes) instead of the plain unbounded reversal.",
    )
    ap.add_argument("--poison_max_norm", type=float, default=800.0)
    ap.add_argument(
        "--attack_type",
        type=str,
        default="reversal",
        choices=["reversal", "alie", "uncertainty", "backdoor"],
        help="'reversal' (default, unchanged): poison_update/poison_update_bounded as before. "
        "'alie': the 'a little is enough' attack (Baruch et al. 2019) -- overrides --poison_bounded. "
        "'uncertainty': reviewer H1's adaptive attack -- same reversal direction (honors "
        "--poison_bounded), with the final classifier layer additionally shrunk toward zero "
        "so argmax (and thus accuracy) is unchanged but predictive entropy is pushed toward "
        "its maximum and conf_wrong toward 0, directly targeting the forgiveness term. "
        "'backdoor': BadNets-style data poisoning (attacks/backdoor.py) -- malicious agents "
        "train normally on a locally-poisoned shard and broadcast the resulting state as-is "
        "(no post-training weight manipulation); --poison_lambda/--poison_bounded are ignored.",
    )
    ap.add_argument("--alie_z", type=float, default=1.0)
    ap.add_argument(
        "--uncertainty_scale",
        type=float,
        default=0.02,
        help="Final-layer shrink factor for --attack_type uncertainty; closer to 0 is closer "
        "to perfectly uniform predictions.",
    )
    ap.add_argument("--backdoor_target_label", type=int, default=0)
    ap.add_argument(
        "--backdoor_poison_frac",
        type=float,
        default=0.5,
        help="Fraction of each malicious agent's own local training shard replaced with "
        "trigger-stamped, target-relabeled samples (attacks/backdoor.py).",
    )
    ap.add_argument("--backdoor_trigger_size", type=int, default=4)
    ap.add_argument("--backdoor_trigger_value", type=float, default=2.5)
    ap.add_argument("--trust_momentum", type=float, default=0.8)
    ap.add_argument("--trust_beta", type=float, default=1.0)
    ap.add_argument("--trust_gamma", type=float, default=0.7)
    ap.add_argument(
        "--trust_temperature",
        type=float,
        default=3.0,
        help="Softens peer confidence before judging (classifiers are overconfident even when "
        "wrong on another agent's non-IID data, which would otherwise misread honest "
        "heterogeneity as malicious). Does not affect the malicious-agent detection, which is "
        "caught by a separate hard NaN/Inf safety rail regardless of temperature.",
    )
    ap.add_argument("--no_uncertainty", action="store_true", help="TACT-no-UQ ablation")
    ap.add_argument(
        "--no_accuracy",
        action="store_true",
        help="Component ablation: drop the accuracy-shortfall term entirely (and, with it, "
        "entropy-forgiveness, which only modulates shortfall). Combined with the default "
        "--no_conf_wrong=False, isolates confidence-on-wrong as the only trust signal "
        "('confidence-only'). Do not combine with --no_conf_wrong (collapses trust to a "
        "constant 1, not a meaningful ablation).",
    )
    ap.add_argument(
        "--no_conf_wrong",
        action="store_true",
        help="Component ablation: drop the confidence-on-wrong penalty term. Combined with "
        "--no_uncertainty, isolates raw accuracy as the only trust signal ('accuracy-only'). "
        "Combined with neither, isolates accuracy+entropy-forgiveness without the confidence "
        "penalty ('no-confidence').",
    )
    ap.add_argument(
        "--no_adaptive_policy",
        action="store_true",
        help="TACT-no-adaptation ablation: use continuous weight=trust directly instead of "
        "the discrete accept/verify/downweight/reject action tiers.",
    )
    ap.add_argument(
        "--no_trust",
        action="store_true",
        help="TACT-no-trust ablation: ignore trust for weighting (uniform weight=1 for every "
        "numerically valid peer); trust is still computed/logged but has no effect.",
    )
    ap.add_argument(
        "--collude",
        action="store_true",
        help="Collusion experiment (TACT_Revision_Plan.md, New experiments item 2): malicious "
        "agents broadcast one shared, pooled state (element-wise mean of their individually "
        "poisoned states) instead of independently-poisoned states -- generalizes what "
        "--attack_type alie already does for multiple colluders (identical crafted broadcast) "
        "to the 'reversal'/'uncertainty' attack types. Only affects rounds >= --attack_onset "
        "with >=2 malicious agents; a no-op otherwise. Does NOT give colluders feedback on "
        "their own trust scores -- the paper's threat model (Section 3) makes trust vectors "
        "private agent state, unobservable even to the agent being judged, so a closed-loop "
        "'stay just above the reject threshold' attacker is not implementable without "
        "violating that threat model; this flag tests coordinated *updates*, not closed-loop "
        "trust-seeking behavior.",
    )
    ap.add_argument(
        "--attack_onset",
        type=int,
        default=1,
        help="Round at which malicious agents start poisoning (default 1 = from the start). "
        "Rounds before onset, malicious agents train and broadcast honestly, letting trust "
        "build up normally -- tests whether TACT detects a behavior CHANGE (Section 14 Attack 4 "
        "/ Section 21), not just a persistently bad agent.",
    )
    ap.add_argument(
        "--warmup_rounds",
        type=int,
        default=3,
        help="Rounds of coordinate-median (Byzantine-robust) bootstrap aggregation before "
        "trust starts gating weights. Right after common init, models are near-random and "
        "produce degenerate, uninformative behavioral evidence; a naive uniform-weight "
        "warm-up is itself not robust to the attacker, so median is used instead purely to "
        "reach a usable common baseline before trust-gated personalization takes over.",
    )
    ap.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "tinyimagenet"],
        help="'tinyimagenet': Section A5 dataset-generality check -- 200 classes, 64x64 "
        "images; drives both the data loader and the trust update's entropy normalization "
        "(ln(num_classes)), which must match the model's actual class count.",
    )
    ap.add_argument(
        "--weak_agent_id",
        type=int,
        default=None,
        help="TACT_Revision_Plan.md New experiments item 3 ('poorly-trained honest agent'): "
        "shrink this HONEST agent's own local training shard to --weak_agent_frac of its "
        "Dirichlet-assigned size (its validation split is unaffected), so it is honestly "
        "trained but on less data than its peers -- a model-quality shift, distinct from the "
        "data-distribution shift that extreme Dirichlet heterogeneity already tests. Tests "
        "whether an honest-but-undertrained agent becomes confidently wrong (not just "
        "uncertain-wrong) on a peer's validation data. No effect if unset.",
    )
    ap.add_argument(
        "--weak_agent_frac",
        type=float,
        default=0.2,
        help="Fraction of --weak_agent_id's local training shard to keep (randomly "
        "subsampled, seeded). Ignored if --weak_agent_id is unset.",
    )
    ap.add_argument("--data_root", type=str, default=os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
    ap.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "..", "results", "tact_prototype.csv"))
    ap.add_argument(
        "--log_detail",
        type=str,
        default=None,
        help="Optional path: if set, additionally write a long-format CSV with one row per "
        "(round, judge, peer) pair for every honest judge -- both honest-honest and "
        "honest-malicious pairs, not just the per-round means in --out. Needed for AUROC/AUPRC, "
        "the heterogeneity-divergence analysis, and the confidence-vs-entropy false-isolation "
        "decomposition. Omitted by default so existing runs/scripts are unaffected.",
    )
    ap.add_argument(
        "--log_peragent",
        type=str,
        default=None,
        help="Optional path: if set, additionally write a CSV with one row per (round, honest "
        "agent) test accuracy, instead of only the cross-agent mean in --out. Omitted by "
        "default so existing runs/scripts are unaffected.",
    )
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.attack_type == "backdoor" and args.attack_onset != 1:
        raise ValueError(
            "--attack_onset is not supported with --attack_type backdoor: the poisoned "
            "training shard is fixed at agent construction, before any round runs."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    print(f"Device: {device}")

    num_classes = DATASET_NUM_CLASSES[args.dataset]
    if args.dataset == "tinyimagenet":
        train_set, test_set = load_tinyimagenet(root=args.data_root)
    else:
        train_set, test_set = load_cifar10(root=args.data_root)
    labels = np.array(train_set.targets)
    client_idxs = dirichlet_partition(labels, args.num_agents, args.alpha, num_classes=num_classes, seed=args.seed)
    print("Client shard sizes:", [len(x) for x in client_idxs])

    if args.attack_type == "backdoor":
        # Backdoor efficacy depends heavily on how much local data/signal the
        # attacker's own model trains on (unlike reversal/ALIE/uncertainty,
        # which manipulate the broadcast state post-training independent of
        # local data volume -- verified empirically insensitive to attacker
        # data share, see paper Methodology). Fixing malicious identity to
        # agents 0..k-1 would confound "seed" with "how much data the fixed
        # attacker IDs happen to draw from the Dirichlet partition". Select
        # which agents are malicious under an explicit control instead: combined
        # data share close to the nominal count fraction, and no artificially
        # favorable/unfavorable target-label purity.
        malicious_ids, mal_selection_info = select_controlled_malicious_ids(
            client_idxs, labels, args.num_malicious, args.backdoor_target_label, args.seed
        )
        print(
            f"Malicious selection (controlled): share={mal_selection_info['share']:.3f} "
            f"target_label_fracs={[round(f, 3) for f in mal_selection_info['fracs']]} "
            f"tol={mal_selection_info['tol']:.3f}"
        )
    else:
        malicious_ids = set(range(args.num_malicious))
    honest_ids = [i for i in range(args.num_agents) if i not in malicious_ids]
    print(f"Malicious agents: {sorted(malicious_ids)} | Honest agents: {honest_ids}")
    if args.weak_agent_id is not None:
        if args.weak_agent_id not in honest_ids:
            raise ValueError(
                f"--weak_agent_id {args.weak_agent_id} must be an HONEST agent id "
                f"(honest ids: {honest_ids}); it tests an honest-but-undertrained agent, "
                "not a malicious one."
            )
        print(f"Weak honest agent: {args.weak_agent_id} (train_frac={args.weak_agent_frac})")

    def backdoor_wrapper(i):
        if args.attack_type != "backdoor" or i not in malicious_ids:
            return None
        return lambda subset: TriggeredTrainDataset(
            subset,
            target_label=args.backdoor_target_label,
            poison_frac=args.backdoor_poison_frac,
            trigger_size=args.backdoor_trigger_size,
            trigger_value=args.backdoor_trigger_value,
            seed=args.seed * 1000 + i,
        )

    model_fn = lambda: ResNet9(num_classes=num_classes)
    agents = [
        Agent(
            i,
            train_set,
            client_idxs[i],
            model_fn,
            device,
            batch_size=args.batch_size,
            lr=args.lr,
            is_malicious=(i in malicious_ids),
            val_frac=args.val_frac,
            train_frac=args.weak_agent_frac if i == args.weak_agent_id else 1.0,
            seed=args.seed,
            train_dataset_wrapper=backdoor_wrapper(i),
        )
        for i in range(args.num_agents)
    ]
    # Weight-space averaging is only meaningful if agents start from a common
    # initialization (independent random inits are not permutation-aligned,
    # so blending them collapses to noise). All agents share init weights,
    # matching standard FedAvg practice, then diverge only via training.
    shared_init = agents[0].get_state()
    for agent in agents[1:]:
        agent.set_state(shared_init)

    # trust[i][j]: how much honest agent i trusts agent j. Self-trust is
    # always 1.0 and not stored. Initialized neutral (0.5).
    trust = {i: {j: 0.5 for j in range(args.num_agents) if j != i} for i in honest_ids}

    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False)
    asr_loader = None
    if args.attack_type == "backdoor":
        asr_set = TriggeredEvalDataset(
            test_set,
            target_label=args.backdoor_target_label,
            trigger_size=args.backdoor_trigger_size,
            trigger_value=args.backdoor_trigger_value,
        )
        asr_loader = torch.utils.data.DataLoader(asr_set, batch_size=256, shuffle=False)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    detail_f = detail_writer = None
    if args.log_detail:
        os.makedirs(os.path.dirname(args.log_detail) or ".", exist_ok=True)
        detail_f = open(args.log_detail, "w", newline="")
        detail_writer = csv.writer(detail_f)
        detail_writer.writerow(
            ["round", "judge", "peer", "peer_type", "action", "weight",
             "prev_trust", "trust", "acc", "conf_wrong", "entropy", "norm_entropy",
             "forgiveness", "target"]
        )
    peragent_f = peragent_writer = None
    if args.log_peragent:
        os.makedirs(os.path.dirname(args.log_peragent) or ".", exist_ok=True)
        peragent_f = open(args.log_peragent, "w", newline="")
        peragent_writer = csv.writer(peragent_f)
        peragent_writer.writerow(["round", "agent", "test_acc"])

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "round", "mean_honest_test_acc", "trust_honest", "trust_malicious", "false_isolation_rate",
                "mean_honest_asr", "round_time_s",
                "mal_prev_trust", "mal_target", "mal_conf_wrong", "mal_norm_entropy", "mal_forgiveness",
                "mal_weight", "mal_frac_accept", "mal_frac_verify", "mal_frac_downweight", "mal_frac_reject",
            ]
        )

        for rnd in range(1, args.rounds + 1):
            t0 = time.time()

            prev_states = {i: agents[i].get_state() for i in range(args.num_agents)}
            for agent in agents:
                agent.local_train(epochs=args.local_epochs)

            broadcast_states = {}
            if args.attack_type == "alie" and rnd >= args.attack_onset and malicious_ids:
                # Statistics computed over ALL broadcast states (not the ground-truth
                # honest subset) -- the attacker observes every public broadcast under
                # full connectivity, but does not get an oracle telling it who is honest.
                all_trained = [agents[i].get_state() for i in range(args.num_agents)]
                alie_state = alie_attack(all_trained, z=args.alie_z)
                for i in malicious_ids:
                    agents[i].set_state(alie_state)  # all colluding attackers broadcast the identical crafted state
                    broadcast_states[i] = alie_state
                for i in honest_ids:
                    broadcast_states[i] = agents[i].get_state()
            else:
                for i in range(args.num_agents):
                    trained_state = agents[i].get_state()
                    if i in malicious_ids and rnd >= args.attack_onset and args.attack_type != "backdoor":
                        # 'backdoor' is excluded here: the attack is already baked into the
                        # malicious agent's poisoned local training data (TriggeredTrainDataset,
                        # passed at Agent construction), so its broadcast state is its
                        # genuinely, honestly-trained model -- no post-training manipulation.
                        if args.attack_type == "uncertainty":
                            trained_state = uncertainty_attack(
                                prev_states[i], trained_state, lam=args.poison_lambda,
                                bounded=args.poison_bounded, max_norm=args.poison_max_norm,
                                scale=args.uncertainty_scale,
                            )
                        elif args.poison_bounded:
                            trained_state = poison_update_bounded(
                                prev_states[i], trained_state, lam=args.poison_lambda, max_norm=args.poison_max_norm
                            )
                        else:
                            trained_state = poison_update(prev_states[i], trained_state, lam=args.poison_lambda)
                        agents[i].set_state(trained_state)  # attacker also adopts the poisoned state
                    broadcast_states[i] = trained_state

                if args.collude and len(malicious_ids) > 1 and rnd >= args.attack_onset:
                    # Pool the independently-poisoned malicious states into one shared
                    # broadcast state (element-wise mean), so colluders present a single,
                    # mutually-consistent update rather than independently-noisy ones --
                    # generalizes alie_attack's existing identical-broadcast collusion to
                    # the reversal/uncertainty attack types.
                    mal_list = sorted(malicious_ids)
                    pooled_state = {}
                    for k in broadcast_states[mal_list[0]]:
                        tensors = [broadcast_states[m][k] for m in mal_list]
                        if torch.is_floating_point(tensors[0]):
                            pooled_state[k] = sum(tensors) / len(tensors)
                        else:
                            pooled_state[k] = tensors[0]
                    for m in mal_list:
                        broadcast_states[m] = pooled_state
                        agents[m].set_state(pooled_state)

            trust_honest_vals, trust_malicious_vals = [], []
            # Malicious-peer evidence instrumentation (see trust/trust_estimator.py's
            # return_details): captured only for (honest judge, malicious peer) pairs,
            # to test *why* trust_malicious moves, not just where it lands -- e.g.
            # whether a round's trust change tracks confidently-wrong evidence vs.
            # entropy-driven forgiveness, and whether policy-threshold crossings
            # actually coincide with a change in ASR/aggregation influence.
            mal_prev_trust, mal_conf_wrong, mal_norm_entropy, mal_forgiveness, mal_target, mal_weight = (
                [], [], [], [], [], [],
            )
            mal_action_counts = {"accept": 0, "verify": 0, "downweight": 0, "reject": 0}
            false_isolation_rate = float("nan")
            if rnd <= args.warmup_rounds:
                # Byzantine-robust bootstrap: same median consensus state for everyone.
                boot_state = median_aggregate([broadcast_states[i] for i in range(args.num_agents)])
                for i in range(args.num_agents):
                    agents[i].set_state(boot_state)
                for i in honest_ids:
                    for j in range(args.num_agents):
                        if j == i:
                            continue
                        (trust_honest_vals if j in honest_ids else trust_malicious_vals).append(trust[i][j])
            else:
                honest_reject_count, honest_pair_count = 0, 0
                for i in honest_ids:
                    peer_states_and_weights = []
                    for j in range(args.num_agents):
                        if j == i:
                            continue
                        evidence = agents[i].judge_peer(broadcast_states[j], temperature=args.trust_temperature)
                        prev_t_ij = trust[i][j]
                        t_ij, t_details = update_trust(
                            prev_t_ij,
                            evidence,
                            momentum=args.trust_momentum,
                            beta=args.trust_beta,
                            gamma=args.trust_gamma,
                            num_classes=num_classes,
                            use_uncertainty=not args.no_uncertainty,
                            use_accuracy=not args.no_accuracy,
                            use_conf_wrong=not args.no_conf_wrong,
                            return_details=True,
                        )
                        trust[i][j] = t_ij
                        if not evidence.get("valid", True):
                            w_ij = 0.0  # hard safety rail: never blend a non-finite peer state
                            action = "reject"
                        elif args.no_trust:
                            w_ij, action = 1.0, "accept"
                        elif args.no_adaptive_policy:
                            w_ij, action = max(0.0, min(1.0, t_ij)), "accept"
                        else:
                            action, w_ij = decide(t_ij)
                        peer_states_and_weights.append((broadcast_states[j], w_ij))
                        (trust_honest_vals if j in honest_ids else trust_malicious_vals).append(t_ij)
                        if detail_writer is not None:
                            detail_writer.writerow(
                                [rnd, i, j, "malicious" if j in malicious_ids else "honest", action, w_ij,
                                 prev_t_ij, t_ij, t_details["acc"], t_details["conf_wrong"],
                                 t_details["entropy"], t_details["norm_entropy"], t_details["forgiveness"],
                                 t_details["target"]]
                            )
                        if j in honest_ids:
                            honest_pair_count += 1
                            if action == "reject":
                                honest_reject_count += 1
                        else:
                            mal_prev_trust.append(prev_t_ij)
                            mal_conf_wrong.append(t_details["conf_wrong"])
                            mal_norm_entropy.append(t_details["norm_entropy"])
                            mal_forgiveness.append(t_details["forgiveness"])
                            mal_target.append(t_details["target"])
                            mal_weight.append(w_ij)
                            mal_action_counts[action] += 1

                    new_state = weighted_aggregate(broadcast_states[i], peer_states_and_weights)
                    agents[i].set_state(new_state)
                false_isolation_rate = honest_reject_count / honest_pair_count if honest_pair_count else float("nan")

            accs = [agents[i].evaluate(test_loader) for i in honest_ids]
            mean_acc = sum(accs) / len(accs)
            if peragent_writer is not None:
                for agent_id, a in zip(honest_ids, accs):
                    peragent_writer.writerow([rnd, agent_id, a])
            mean_trust_honest = sum(trust_honest_vals) / len(trust_honest_vals) if trust_honest_vals else float("nan")
            mean_trust_malicious = (
                sum(trust_malicious_vals) / len(trust_malicious_vals) if trust_malicious_vals else float("nan")
            )
            mean_asr = float("nan")
            if asr_loader is not None:
                asrs = [agents[i].evaluate(asr_loader) for i in honest_ids]
                mean_asr = sum(asrs) / len(asrs)
            elapsed = time.time() - t0

            def _mean(vals):
                return sum(vals) / len(vals) if vals else float("nan")

            mal_prev_trust_mean = _mean(mal_prev_trust)
            mal_conf_wrong_mean = _mean(mal_conf_wrong)
            mal_norm_entropy_mean = _mean(mal_norm_entropy)
            mal_forgiveness_mean = _mean(mal_forgiveness)
            mal_target_mean = _mean(mal_target)
            mal_weight_mean = _mean(mal_weight)
            n_mal_pairs = sum(mal_action_counts.values())

            print(
                f"Round {rnd:3d}/{args.rounds} | honest_acc {mean_acc:.4f} | "
                f"trust_honest {mean_trust_honest:.3f} | trust_malicious {mean_trust_malicious:.3f} | "
                f"false_iso {false_isolation_rate:.3f} | asr {mean_asr:.3f} | "
                f"mal_conf_wrong {mal_conf_wrong_mean:.3f} | mal_norm_entropy {mal_norm_entropy_mean:.3f} | "
                f"mal_weight {mal_weight_mean:.3f} | mal_actions {mal_action_counts} | {elapsed:.1f}s"
            )
            writer.writerow(
                [
                    rnd, mean_acc, mean_trust_honest, mean_trust_malicious, false_isolation_rate, mean_asr, elapsed,
                    mal_prev_trust_mean, mal_target_mean, mal_conf_wrong_mean, mal_norm_entropy_mean,
                    mal_forgiveness_mean, mal_weight_mean,
                    mal_action_counts["accept"] / n_mal_pairs if n_mal_pairs else float("nan"),
                    mal_action_counts["verify"] / n_mal_pairs if n_mal_pairs else float("nan"),
                    mal_action_counts["downweight"] / n_mal_pairs if n_mal_pairs else float("nan"),
                    mal_action_counts["reject"] / n_mal_pairs if n_mal_pairs else float("nan"),
                ]
            )
            f.flush()

    if detail_f is not None:
        detail_f.close()
    if peragent_f is not None:
        peragent_f.close()
    print("Done. Results ->", args.out)


if __name__ == "__main__":
    main()
