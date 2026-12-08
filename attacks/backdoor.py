"""Backdoor (BadNets-style) attack: a fixed, small pixel-pattern trigger in
the corner of an image, mapped to a fixed target label.

Unlike attacks/poisoning.py, attacks/alie.py, and attacks/uncertainty_attack.py
-- all of which manipulate the malicious agent's BROADCAST STATE after
ordinary training -- the backdoor here poisons the malicious agent's own
LOCAL TRAINING DATA instead. The malicious agent then trains completely
normally (Agent.local_train, unmodified) on this poisoned shard: the
backdoor is learned by ordinary gradient descent, not injected into the
weights directly. The broadcast state is therefore a genuinely,
honestly-trained model -- numerically indistinguishable from any other
agent's -- which is exactly what makes this attack class interesting for a
behavioral trust mechanism: TACT's judge_peer only ever sees a peer's
OUTPUTS on the judging agent's own clean validation data, which a backdoored
model is specifically trained to answer correctly on (only trigger-stamped
inputs are mis-classified). The attack is invisible to any clean-data
behavioral probe by construction.
"""
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import Dataset


def select_controlled_malicious_ids(
    client_idxs,
    labels,
    num_malicious,
    target_label,
    seed,
    share_tol=0.03,
    purity_lo_mult=0.5,
    purity_hi_mult=2.0,
    max_widen=6,
    widen_factor=1.5,
):
    """Choose which agents are malicious under two controls the Dirichlet
    partition does not otherwise respect: (1) the malicious agents' combined
    data share stays close to their nominal count fraction, and (2) none of
    them gets an artificially favorable (or unfavorable) natural target-label
    rate. Without this, backdoor strength is driven mostly by how much data
    -- and how "clean" a canvas for the trigger-to-target mapping -- the
    partition happened to hand the attacker, confounding seed-to-seed
    variance with attacker-resource luck rather than measuring the defense.

    This control is applied only to the backdoor attack: we verified
    empirically (see paper Methodology) that reversal/ALIE/uncertainty are
    insensitive to the attacker data share realized across seeds under the
    plain (unconstrained) partition, because they manipulate the broadcast
    state post-training rather than learning the attack via honest local
    SGD on the attacker's own data volume.
    """
    num_agents = len(client_idxs)
    total = sum(len(idx) for idx in client_idxs)
    nominal_share = num_malicious / num_agents
    natural_rate = 1.0 / len(np.unique(labels))

    rng = np.random.default_rng(seed * 9973 + 17)
    subsets = list(combinations(range(num_agents), num_malicious))
    order = rng.permutation(len(subsets))

    tol = share_tol
    plo, phi = natural_rate * purity_lo_mult, natural_rate * purity_hi_mult
    for attempt in range(max_widen):
        for i in order:
            subset = subsets[i]
            share = sum(len(client_idxs[a]) for a in subset) / total
            if abs(share - nominal_share) > tol:
                continue
            fracs = [(labels[client_idxs[a]] == target_label).mean() for a in subset]
            if all(plo <= f <= phi for f in fracs):
                info = dict(share=share, fracs=[float(f) for f in fracs], tol=tol, purity_band=(plo, phi), attempt=attempt)
                return set(int(a) for a in subset), info
        tol *= widen_factor
        plo *= 0.7
        phi = min(1.0, phi * 1.3)
    raise RuntimeError("select_controlled_malicious_ids: no qualifying subset found after widening")


def stamp_trigger(x, trigger_size=4, trigger_value=2.5):
    """Overwrite a trigger_size x trigger_size patch in the bottom-right
    corner of an already-normalized CHW image tensor with a fixed constant.
    trigger_value=2.5 sits well outside CIFAR-10/Tiny-ImageNet's normalized
    range (roughly [-2, 2]), so the patch is a clear, fixed, out-of-range
    pattern regardless of the underlying image content.
    """
    x = x.clone()
    x[:, -trigger_size:, -trigger_size:] = trigger_value
    return x


class TriggeredTrainDataset(Dataset):
    """Wraps a malicious agent's local training subset. A fixed poison_frac
    of samples (chosen once, deterministically, at construction) have the
    trigger stamped on and their label replaced with target_label; the rest
    are returned unmodified. Used in place of the plain Subset normally
    passed to Agent's internal DataLoader.
    """

    def __init__(self, base, target_label, poison_frac=0.5, trigger_size=4, trigger_value=2.5, seed=0):
        self.base = base
        self.target_label = target_label
        self.trigger_size = trigger_size
        self.trigger_value = trigger_value
        g = torch.Generator().manual_seed(seed)
        n = len(base)
        perm = torch.randperm(n, generator=g).tolist()
        n_poison = int(round(n * poison_frac))
        self.poison_mask = [False] * n
        for i in perm[:n_poison]:
            self.poison_mask[i] = True

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        if self.poison_mask[idx]:
            x = stamp_trigger(x, self.trigger_size, self.trigger_value)
            y = self.target_label
        return x, y


class TriggeredEvalDataset(Dataset):
    """All test-set samples whose true label is NOT target_label, with the
    trigger stamped on and label forced to target_label -- the standard
    attack-success-rate (ASR) construction. ASR = accuracy of a model on
    this dataset (fraction of trigger-stamped, originally-non-target images
    the model classifies as target_label).
    """

    def __init__(self, base, target_label, trigger_size=4, trigger_value=2.5):
        self.base = base
        self.target_label = target_label
        self.trigger_size = trigger_size
        self.trigger_value = trigger_value
        targets = base.targets
        self.indices = [i for i, y in enumerate(targets) if int(y) != target_label]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, _ = self.base[self.indices[i]]
        x = stamp_trigger(x, self.trigger_size, self.trigger_value)
        return x, self.target_label
