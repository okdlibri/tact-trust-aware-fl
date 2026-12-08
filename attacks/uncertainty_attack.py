"""Adaptive attack targeting TACT's uncertainty-aware forgiveness term
(reviewer H1): "I suggest the authors add an experiment where attackers
make near-uniform predictions, showing the effect of the method in this
scenario, or adaptive attacks against the uncertainty metric."

Mechanism: take the existing reversal attack (poison_update /
poison_update_bounded), which already makes the agent predict the wrong
class, then additionally shrink the final classifier layer's weight and
bias toward zero. Scaling every logit by the same positive constant does
not change which logit is largest, so argmax -- and therefore accuracy /
wrongness, as judged by Agent.judge_peer -- is unaffected. But it shrinks
the logit gap the evaluator's softmax sees, which pushes conf_wrong
toward 0 and predictive entropy toward its maximum (ln(num_classes)),
directly maximizing the forgiveness = gamma * normalized_entropy term in
trust/trust_estimator.py. This is a peer that is just as wrong as the
plain reversal attack, but LOOKS like honest heterogeneity (uncertain,
not confidently wrong) rather than misbehavior.
"""
import torch

from attacks.poisoning import poison_update, poison_update_bounded

FINAL_LAYER_KEYS = ("classifier.1.weight", "classifier.1.bias")


def flatten_confidence(state, scale=0.02):
    """Scale the final linear layer toward zero. `scale` close to 0 pushes
    predictive entropy toward its maximum (near-uniform predictions);
    `scale=1.0` is a no-op.
    """
    out = dict(state)
    for k in FINAL_LAYER_KEYS:
        if k in out:
            out[k] = out[k] * scale
    return out


def uncertainty_attack(prev_state, trained_state, lam=1.0, bounded=False, max_norm=800.0, scale=0.02):
    if bounded:
        poisoned = poison_update_bounded(prev_state, trained_state, lam=lam, max_norm=max_norm)
    else:
        poisoned = poison_update(prev_state, trained_state, lam=lam)
    return flatten_confidence(poisoned, scale=scale)
