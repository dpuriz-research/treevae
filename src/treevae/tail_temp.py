"""Tail-only temperature calibration of a composition.

    w_k = p_k                     if p_k >= c
    w_k = c * (p_k / c)^(1/T)     if p_k <  c
    p'  = w / sum_j w_j

For T < 1 this suppresses low-abundance probabilities before renormalisation
while preserving the RATIOS among taxa above the cutoff ``c``.  It is a proper
composition, so observed zeros still arise from count sampling rather than from
a hard binary mask -- which is what separates it from the zero-inflation gate.

WHY IT EXISTS.  LTN and the other Gaussian-composition families put a tiny but
NONZERO probability on most taxa, and at cMD's real read depths
(``E[R | p, N] = sum_k {1 - (1 - p_k)^N}``, N up to ~5e8) a probability of 1e-9
is still detected.  That is why unmodified LTN generates ~146 taxa against a
real 57 on combined4 while its dominant abundances reconstruct well: the deficit
is excess low-abundance SUPPORT, not a wrong dominant composition.  Global
sharpening (a leaf or node temperature) also fixes richness but distorts the
dominant composition badly; the tail control targets only the part at fault.

T = 1.0 is EXACTLY the identity (asserted in tests/test_tail_temp.py), so a run
that does not set it is bit-identical to one from before this module existed.

T = 0 is the limit T -> 0: a HARD detection threshold, w_k = 0 for p_k < c.
With c = t / N it removes every taxon expected to draw fewer than t of N reads
(the cMD high-depth sweep, experiments/gen_cmd_depth_hi.py). Unlike T > 0 it
is a binary mask, applied to generated compositions only.

Implemented in LOG space and shared by every caller -- the training-time knob
(``tail_temp``/``tail_cutoff`` on the model) and the post-hoc scorer flag
(``evaluate_paper_metrics.py --tail-temp``) call THIS function, so the two can
never drift apart.  Formula and log-space form follow
``experiments/ltn_temperature_investigation.py``'s ``transform(..., 'tail')``,
which is what the 2026-09-08 calibration results were produced with.
"""
from __future__ import annotations

import math

import torch

#: T within this of 1.0 is treated as "off" -- exact identity, no work done.
TEMP_OFF_TOL = 1e-12


def is_off(temp: float | None) -> bool:
    """True when this temperature setting is the identity transform."""
    return temp is None or abs(float(temp) - 1.0) <= TEMP_OFF_TOL


def tail_log_props(log_props: torch.Tensor, temp: float,
                   cutoff: float) -> torch.Tensor:
    """Apply the tail temperature to NORMALISED log-probabilities.

    ``log_props`` must already be normalised (``logsumexp(-1) == 0``); the
    return value is renormalised, so it is again a proper log-composition.
    """
    if is_off(temp):
        return log_props
    if not (temp >= 0.0):
        raise ValueError(f"tail_temp must be >= 0, got {temp}")
    if not (0.0 < cutoff < 1.0):
        raise ValueError(f"tail_cutoff must be in (0, 1), got {cutoff}")
    lc = math.log(cutoff)
    if temp == 0.0:
        # The T -> 0 limit: a hard detection threshold. Every probability below
        # c becomes exactly 0 and the rest keep their ratios. With c = t / N
        # this zeroes each taxon expected to get fewer than t of N reads. A row
        # with nothing at or above c keeps its largest entry.
        top = log_props == log_props.max(-1, keepdim=True).values
        lp = log_props.masked_fill((log_props < lc) & ~top, float("-inf"))
    else:
        lp = torch.where(log_props < lc, lc + (log_props - lc) / temp, log_props)
    return lp - torch.logsumexp(lp, -1, keepdim=True)


def tail_props(props: torch.Tensor, temp: float, cutoff: float) -> torch.Tensor:
    """``tail_log_props`` for callers holding probabilities rather than logs."""
    if is_off(temp):
        return props
    lp = torch.log(props.clamp_min(1e-30))
    lp = lp - torch.logsumexp(lp, -1, keepdim=True)
    return tail_log_props(lp, temp, cutoff).exp()
