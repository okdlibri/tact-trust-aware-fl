"""Personalized control (decentralized Krum, requested for Table 2 -- reviewer
A2): same decentralized architecture as TACT (every agent keeps and evolves
its own model, same local training / broadcast / Agent code path, same
malicious-agent poisoning logic) and the same code path as
personalized_median.py, but the aggregation rule is Krum (baselines/krum.py)
instead of coordinate median: select the single broadcast state "most
central" among all n, discard the rest, and assign that one state to every
honest agent. This isolates whether TACT's gain over Table 1's centralized
Krum baseline comes from decentralization/personalization alone, or from the
trust mechanism specifically -- mirroring personalized_median.py's role for
the median baseline.

Note on "personalized": as in personalized_median.py, Krum's selection rule
is a permutation-symmetric function of the identical broadcast set, so every
honest agent's aggregate is mathematically identical each round -- there is
no genuine per-agent divergence, unlike TACT.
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
from attacks.poisoning import poison_update, poison_update_bounded
from baselines.krum import krum_select
from data.cifar10 import load_cifar10
from data.tinyimagenet import load_tinyimagenet
from data.partition import dirichlet_partition
from models.resnet9 import ResNet9

DATASET_NUM_CLASSES = {"cifar10": 10, "tinyimagenet": 200}


def is_finite_state(state):
    return all(torch.isfinite(v).all() for v in state.values() if torch.is_floating_point(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_agents", type=int, default=10)
    ap.add_argument("--num_malicious", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poison_lambda", type=float, default=1.0)
    ap.add_argument("--poison_bounded", action="store_true")
    ap.add_argument("--poison_max_norm", type=float, default=800.0)
    ap.add_argument("--attack_type", type=str, default="reversal", choices=["reversal", "alie"])
    ap.add_argument("--alie_z", type=float, default=1.0)
    ap.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "tinyimagenet"])
    ap.add_argument("--data_root", type=str, default=os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
    ap.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "..", "results", "personalized_krum.csv"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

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

    malicious_ids = set(range(args.num_malicious))
    honest_ids = [i for i in range(args.num_agents) if i not in malicious_ids]
    print(f"Malicious agents: {sorted(malicious_ids)} | Honest agents: {honest_ids}")

    model_fn = lambda: ResNet9(num_classes=num_classes)
    agents = [
        Agent(
            i, train_set, client_idxs[i], model_fn, device,
            batch_size=args.batch_size, lr=args.lr,
            is_malicious=(i in malicious_ids), seed=args.seed,
        )
        for i in range(args.num_agents)
    ]
    shared_init = agents[0].get_state()
    for agent in agents[1:]:
        agent.set_state(shared_init)

    test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "mean_honest_test_acc", "selected_was_malicious", "round_time_s"])

        for rnd in range(1, args.rounds + 1):
            t0 = time.time()

            prev_states = {i: agents[i].get_state() for i in range(args.num_agents)}
            for agent in agents:
                agent.local_train(epochs=args.local_epochs)

            broadcast_states = {}
            if args.attack_type == "alie" and malicious_ids:
                all_trained = [agents[i].get_state() for i in range(args.num_agents)]
                alie_state = alie_attack(all_trained, z=args.alie_z)
                for i in malicious_ids:
                    agents[i].set_state(alie_state)
                    broadcast_states[i] = alie_state
                for i in honest_ids:
                    broadcast_states[i] = agents[i].get_state()
            else:
                for i in range(args.num_agents):
                    trained_state = agents[i].get_state()
                    if i in malicious_ids:
                        if args.poison_bounded:
                            trained_state = poison_update_bounded(
                                prev_states[i], trained_state, lam=args.poison_lambda, max_norm=args.poison_max_norm
                            )
                        else:
                            trained_state = poison_update(prev_states[i], trained_state, lam=args.poison_lambda)
                        agents[i].set_state(trained_state)
                    broadcast_states[i] = trained_state

            # Same numerical hygiene as every other aggregator in this codebase
            # (personalized_median.py, baseline_run.py's is_finite_state): a
            # non-finite state must never enter Krum's pairwise-distance
            # computation, where it would corrupt every distance it touches.
            valid_ids = [i for i in range(args.num_agents) if is_finite_state(broadcast_states[i])]
            valid_states = [broadcast_states[i] for i in valid_ids]
            consensus_state, best_local_idx = krum_select(valid_states, args.num_malicious)
            selected_global_idx = valid_ids[best_local_idx]
            selected_was_malicious = selected_global_idx in malicious_ids
            for i in honest_ids:
                agents[i].set_state(consensus_state)

            accs = [agents[i].evaluate(test_loader) for i in honest_ids]
            mean_acc = sum(accs) / len(accs)
            elapsed = time.time() - t0

            print(
                f"Round {rnd:3d}/{args.rounds} | honest_acc {mean_acc:.4f} | "
                f"selected_malicious {selected_was_malicious} | {elapsed:.1f}s"
            )
            writer.writerow([rnd, mean_acc, int(selected_was_malicious), elapsed])
            f.flush()

    print("Done. Results ->", args.out)


if __name__ == "__main__":
    main()
