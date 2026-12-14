"""Deciding pass or fail when the result is uncertain (ILAC-G8, ISO 14253-1,
JCGM 106).

Three rules:

- ``"simple"``: pass when the value is within the limits; the uncertainty
  is only reported. (ILAC-G8 simple acceptance. The risk of a wrong pass is
  up to 50 % at a limit, so it suits uncertainties small next to the
  tolerance.)
- ``"guarded"``: pass only when the value is inside the limits by at least
  the guard band -- the expanded uncertainty unless ``guard`` says
  otherwise -- and fail otherwise. A pass then means at least about
  ``(1 + p) / 2`` (97.7 % for k = 2) confidence of conformance.
- ``"non-binary"``: pass or fail when the interval is wholly inside or
  outside the limits, otherwise *conditional* pass or fail by which side the
  value is on (ILAC-G8:2009).

Every decision carries the probability of conformance, from a normal (or
scaled t) distribution about the value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import stats

from .budget import COVERAGE, coverage_factor

RULES = ("simple", "guarded", "non-binary")


@dataclass(frozen=True)
class Decision:
    outcome: str
    """``pass``, ``fail``, ``conditional pass`` or ``conditional fail``."""
    rule: str
    value: float
    standard: float
    expanded: float
    minimum: float | None
    maximum: float | None
    probability: float
    """Probability the true value is within the limits."""

    @property
    def passed(self):
        """True for a pass (a conditional pass is not a pass)."""
        return self.outcome == "pass"

    def __str__(self):
        limits = " to ".join(f"{x:g}" if x is not None else "…"
                             for x in (self.minimum, self.maximum))
        return (f"{self.outcome}: {self.value:.6g} ± {self.expanded:.3g} against "
                f"{limits} ({self.rule} rule; probability of conformance "
                f"{100 * self.probability:.1f} %)")


def probability_of_conformance(value, standard, *, minimum=None, maximum=None,
                               dof=math.inf):
    """The probability the true value is within the limits, for a normal
    distribution about ``value`` (Student's t with finite ``dof``)."""
    if standard <= 0:
        inside = ((minimum is None or value >= minimum)
                  and (maximum is None or value <= maximum))
        return 1.0 if inside else 0.0
    distribution = stats.norm if math.isinf(dof) else stats.t(dof)
    upper = 1.0 if maximum is None else distribution.cdf((maximum - value) / standard)
    lower = 0.0 if minimum is None else distribution.cdf((minimum - value) / standard)
    return float(max(upper - lower, 0.0))


def conformity(value, standard, *, minimum=None, maximum=None, rule="simple",
               coverage=COVERAGE, dof=math.inf, guard=None):
    """Decide whether ``value``, with standard uncertainty ``standard``,
    meets ``minimum`` and/or ``maximum`` by ``rule`` (see the module).
    ``guard`` replaces the expanded uncertainty as the guarded rule's
    guard band."""
    if rule not in RULES:
        raise ValueError(f"rule is one of {', '.join(RULES)}")
    if minimum is None and maximum is None:
        raise ValueError("give a minimum, a maximum or both")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("the minimum is above the maximum")
    if standard < 0:
        raise ValueError("a standard uncertainty can't be negative")
    value, standard = float(value), float(standard)
    expanded = float(coverage_factor(dof, coverage)) * standard
    band = expanded if guard is None else float(guard)

    def within(margin):
        return ((minimum is None or value >= minimum + margin)
                and (maximum is None or value <= maximum - margin))

    if rule == "simple":
        outcome = "pass" if within(0.0) else "fail"
    elif rule == "guarded":
        outcome = "pass" if within(band) else "fail"
    else:
        if within(expanded):
            outcome = "pass"
        elif within(-expanded):
            outcome = "conditional pass" if within(0.0) else "conditional fail"
        else:
            outcome = "fail"
    return Decision(outcome, rule, value, standard, expanded, minimum, maximum,
                    probability_of_conformance(value, standard, minimum=minimum,
                                               maximum=maximum, dof=dof))
