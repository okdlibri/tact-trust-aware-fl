"""Behavioral, uncertainty-aware trust update (plan Sections 9.1 / 9.2).

Deliberately simple for the first implementation (per the plan's own advice),
but with uncertainty (UQ) as a real, ablatable term (needed for the
TACT-no-UQ ablation in Section 24), not just a logged-but-unused statistic.

Core idea (Section 38's example, made concrete):
  - A peer that is WRONG but UNCERTAIN (high entropy) on my local data is
    plausibly just honestly heterogeneous -> its accuracy shortfall is
    forgiven.
  - A peer that is WRONG and CONFIDENT (low entropy / high conf_wrong) is
    anomalous -> its accuracy shortfall counts in full, plus an extra
    penalty proportional to how confident it was while wrong.
"""
import math

DEFAULT_NUM_CLASSES = 10


def evidence_to_target_trust(
    evidence, beta=1.0, gamma=0.7, num_classes=DEFAULT_NUM_CLASSES, use_uncertainty=True,
    use_accuracy=True, use_conf_wrong=True, return_details=False,
):
    """Map one round of behavioral evidence (from Agent.judge_peer) to a
    target trust value in [0, 1].

    shortfall          = 1 - acc
    forgiveness        = gamma * normalized_entropy   (0 if use_uncertainty=False; this is the UQ ablation switch)
    adjusted_shortfall = shortfall * (1 - forgiveness)              (0 if use_accuracy=False)
    target             = clip(1 - adjusted_shortfall - beta * conf_wrong, 0, 1)   (conf_wrong term 0 if use_conf_wrong=False)

    use_accuracy=False and use_conf_wrong=False together collapse to a
    constant target of 1 (no evidence term left at all) and are not a
    meaningful ablation on their own -- callers should not combine them.
    use_uncertainty only has an effect when use_accuracy=True, since
    forgiveness exists only to modulate the accuracy shortfall; it has no
    independent effect on trust (entropy is not an additive term in this
    formula), which is why there is no standalone "entropy-only" variant.

    return_details=True additionally returns the intermediate terms (for
    investigating *why* trust moved, not just where it landed -- e.g.
    distinguishing a peer forgiven via high entropy from one penalized via
    confident-wrong evidence).
    """
    acc = evidence["acc"]
    conf_wrong = evidence["conf_wrong"]
    entropy = evidence.get("entropy", 0.0)

    max_entropy = math.log(num_classes)
    norm_entropy = max(0.0, min(1.0, entropy / max_entropy)) if max_entropy > 0 else 0.0

    forgiveness = gamma * norm_entropy if use_uncertainty else 0.0
    shortfall = 1.0 - acc
    adjusted_shortfall = (shortfall * (1.0 - forgiveness)) if use_accuracy else 0.0
    conf_wrong_term = (beta * conf_wrong) if use_conf_wrong else 0.0

    raw_target = 1.0 - adjusted_shortfall - conf_wrong_term
    if not math.isfinite(raw_target):
        # NaN/Inf evidence must never silently clamp to "fully trustworthy"
        # (Python's min/max with NaN is order-dependent and can do exactly
        # that) -- treat it as the worst possible target instead.
        target = 0.0
    else:
        target = max(0.0, min(1.0, raw_target))

    if not return_details:
        return target
    details = dict(
        acc=acc,
        conf_wrong=conf_wrong,
        entropy=entropy,
        norm_entropy=norm_entropy,
        forgiveness=forgiveness,
        shortfall=shortfall,
        adjusted_shortfall=adjusted_shortfall,
        target=target,
    )
    return target, details


def update_trust(
    prev_trust,
    evidence,
    momentum=0.8,
    beta=1.0,
    gamma=0.7,
    num_classes=DEFAULT_NUM_CLASSES,
    use_uncertainty=True,
    use_accuracy=True,
    use_conf_wrong=True,
    return_details=False,
):
    """T_ij^{t+1} = momentum * T_ij^t + (1 - momentum) * target(evidence).

    momentum encodes historical reliability H_ij: higher momentum means trust
    changes more slowly and is harder to swing with a single round of evidence
    (the TACT-no-history ablation sets momentum=0, i.e. no memory).

    return_details=True additionally returns the evidence_to_target_trust
    breakdown plus prev_trust/new_trust, so a caller can log pre- and
    post-update trust alongside the raw terms that drove the change.
    """
    result = evidence_to_target_trust(
        evidence, beta=beta, gamma=gamma, num_classes=num_classes, use_uncertainty=use_uncertainty,
        use_accuracy=use_accuracy, use_conf_wrong=use_conf_wrong, return_details=return_details,
    )
    if not return_details:
        target = result
        return momentum * prev_trust + (1 - momentum) * target
    target, details = result
    new_trust = momentum * prev_trust + (1 - momentum) * target
    details = dict(details, prev_trust=prev_trust, new_trust=new_trust, momentum=momentum)
    return new_trust, details
