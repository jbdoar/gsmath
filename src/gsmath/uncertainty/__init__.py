"""Measurement uncertainty: budgets, the GUM, Monte Carlo and decisions.

- :class:`Component`: one source of uncertainty, quoted as a certificate or
  spreadsheet quotes it (expanded with ``k``, or a half-width), with its
  sensitivity and, for spectra, its correlation across wavelength.
- :class:`Budget`: the components of one result -- a number or a spectrum --
  combined by the GUM, with effective degrees of freedom, expanded
  uncertainty, the covariance across wavelength, and the spreadsheet view
  (:meth:`Budget.table`, :meth:`Budget.report`). Budgets are plain data
  (``to_dict``, ``read`` from TOML or JSON).
- :func:`propagate` and :func:`monte_carlo`: carry budgets through any
  calculation -- chromaticity from a spectrum, a ratio of two spectra --
  by the GUM's linearisation or by Monte Carlo (GUM Supplement 1).
- :func:`conformity`: pass or fail against limits, given the uncertainty.

References: JCGM 100:2008 (GUM), JCGM 101:2008 (Supplement 1, Monte Carlo),
JCGM 106:2012 and ILAC-G8:09/2019 (decision rules).
"""

from .budget import COVERAGE, Budget, coverage_factor
from .component import DIVISORS, Component
from .decision import Decision, conformity, probability_of_conformance
from .propagation import Estimate, Propagation, monte_carlo, propagate

__all__ = [
    "COVERAGE",
    "DIVISORS",
    "Budget",
    "Component",
    "Decision",
    "Estimate",
    "Propagation",
    "conformity",
    "coverage_factor",
    "monte_carlo",
    "probability_of_conformance",
    "propagate",
]
