"""One-off diagnostic: WHY does ALIE at z=1 sometimes make TACT trust the
malicious peer MORE than honest peers (Table 3/4's near-zero-to-negative TS)?
Reproduces tact_full_alie_v2_seed0's exact config (the run behind Table 3's
z=1 row) and, each round, prints the RAW evidence dict (acc, conf_wrong,
entropy) one honest judge computes for the malicious peer AND for every
honest peer it judges, so we can see which term is driving the malicious
peer's trust up (or the honest peers' trust down) rather than just the
EMA trust value the main run logs.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.agent import Agent
from attacks.alie import alie_attack
from baselines.median import median_aggregate
from data.cifar10 import load_cifar10
from data.partition import dirichlet_partition
from models.resnet9 import ResNet9
from trust.trust_estimator import update_trust

SEED = 0
NUM_AGENTS = 10
NUM_MALICIOUS = 2
ALPHA = 0.5
MOMENTUM = 0.3
WARMUP = 3
ALIE_Z = 1.0
ROUNDS_TO_CHECK = 15

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

train_set, test_set = load_cifar10(root=os.path.join(os.path.dirname(__file__), "..", "data", "raw"))
labels = np.array(train_set.targets)
client_idxs = dirichlet_partition(labels, NUM_AGENTS, ALPHA, seed=SEED)
malicious_ids = set(range(NUM_MALICIOUS))
honest_ids = [i for i in range(NUM_AGENTS) if i not in malicious_ids]
judge = honest_ids[0]
other_honest = honest_ids[1:4]  # a few honest peers to compare against

model_fn = lambda: ResNet9(num_classes=10)
agents = [
    Agent(i, train_set, client_idxs[i], model_fn, device, is_malicious=(i in malicious_ids), seed=SEED)
    for i in range(NUM_AGENTS)
]
shared_init = agents[0].get_state()
for a in agents[1:]:
    a.set_state(shared_init)

trust = {j: 0.5 for j in range(NUM_AGENTS) if j != judge}

for rnd in range(1, ROUNDS_TO_CHECK + 1):
    for a in agents:
        a.local_train(epochs=1)

    broadcast = {}
    if rnd <= WARMUP:
        broadcast = {i: agents[i].get_state() for i in range(NUM_AGENTS)}
        boot = median_aggregate([broadcast[i] for i in range(NUM_AGENTS)])
        for i in range(NUM_AGENTS):
            agents[i].set_state(boot)
        print(f"round {rnd}: warmup (median bootstrap), trust not yet evaluated")
        continue

    all_trained = [agents[i].get_state() for i in range(NUM_AGENTS)]
    alie_state = alie_attack(all_trained, z=ALIE_Z)
    for i in malicious_ids:
        agents[i].set_state(alie_state)
        broadcast[i] = alie_state
    for i in honest_ids:
        broadcast[i] = agents[i].get_state()

    peers_to_check = list(malicious_ids) + other_honest
    line = [f"round {rnd}:"]
    for peer in peers_to_check:
        evidence = agents[judge].judge_peer(broadcast[peer], temperature=3.0)
        trust[peer] = update_trust(trust[peer], evidence, momentum=MOMENTUM, beta=1.0, gamma=0.7, use_uncertainty=True)
        tag = "MAL" if peer in malicious_ids else "hon"
        line.append(
            f"[{tag} p{peer}] acc={evidence['acc']:.3f} conf_wrong={evidence['conf_wrong']:.3f} "
            f"entropy={evidence['entropy']:.3f} T={trust[peer]:.4f}"
        )
    print("  ".join(line))
