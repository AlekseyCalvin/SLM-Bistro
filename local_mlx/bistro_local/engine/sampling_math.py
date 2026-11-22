"""Tensor transforms shared by MLX and Torch, with no framework imports."""

from math import log


def extra_filter(name, x, settings, ops):
    """Apply one filter to a batch of logits. Existing hard masks stay masked."""
    where, exp, logsumexp = ops.where, ops.exp, ops.logsumexp
    argsort, gather, cumsum, maximum = ops.argsort, ops.gather, ops.cumsum, ops.maximum
    if name == "smoothing":
        factor, curve = settings.smoothing_factor, settings.smoothing_curve
        delta = x - ops.amax(x)
        delta = where(delta > -float("inf"), delta, 0.)
        change = factor * delta**2 * ((curve - 1) * delta - (3 - curve)) / 2
        return ops.amax(x) + where(x > -float("inf"), change, -float("inf"))
    if name == "temperature" and not settings.dynatemp_range:
        return x / settings.temperature

    lp = x - logsumexp(x)
    p = exp(lp)
    if name in ("temperature", "eta"):
        entropy = -(p * where(p > 0, lp, 0.)).sum(-1, True)
        if name == "temperature":
            width = (x > -float("inf")).sum(-1, True)
            # The entropy of a one-candidate distribution is zero.
            log_width = maximum(ops.log(width), log(2))
            lo = max(.000001, settings.temperature - settings.dynatemp_range)
            hi = settings.temperature + settings.dynatemp_range
            return x / (lo + (hi - lo) * (entropy / log_width)**settings.dynatemp_exponent)
        threshold = -maximum(-settings.eta_cutoff**.5 * exp(-entropy), -settings.eta_cutoff)
        return where(p >= threshold, x, -float("inf"))
    if name == "epsilon":
        return where(p >= settings.epsilon_cutoff, x, -float("inf"))
    if name == "top_a":
        return where(p >= settings.top_a * ops.amax(p)**2, x, -float("inf"))
    if x.shape[-1] < 3:
        return x
    ranks = argsort(-x)
    ordered = gather(p, ranks)
    curvature = abs(ordered[..., :-2] - 2 * ordered[..., 1:-1] + ordered[..., 2:])
    total = curvature.sum(-1, True)
    cdf = cumsum(curvature) / maximum(total, 1e-30)
    mask = ops.concat((ordered[..., :1] < 0, cdf > settings.tfs, total > 1e-30))
    return where(gather(mask, argsort(ranks)), -float("inf"), x)


def keep_floor(before, after, n, ops):
    if n >= before.shape[-1]:
        return before
    if n == 1:
        best = ops.amax(before)
        # Only intervene when the cutoff removed every candidate.
        return ops.where(ops.amax(after) > -float("inf"), after,
                         ops.where(before == best, before, after))
    threshold = ops.sort(-before)[..., n - 1:n]
    need = (after > -float("inf")).sum(-1, True) < n
    return ops.where(need & (-before <= threshold), before, after)
