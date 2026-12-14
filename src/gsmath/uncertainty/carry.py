"""Carrying a budget through calibration steps.

:meth:`Calibration.process <gsmath.Calibration.process>` starts from the
measurement's budget (its raw data's components) and asks each step to carry
it: :meth:`Step.propagate <gsmath.Step.propagate>` gives the budget of the
step's output from its input's. The helpers here do the work for the kinds of
step there are:

- :func:`elementwise`: a step that is linear at each wavelength
  (``y = g x + b``) -- dark subtraction, dividing by the exposure, a
  responsivity. Its gain ``g`` is found by applying the step itself, so units
  and conversions are the step's own. Absolute contributions scale by ``g``;
  relative ones stay relative if the step only scales (``b = 0``) and are
  made absolute otherwise.
- :func:`matrix`: a linear step mixing wavelengths (stray light). Fully
  correlated contributions go through the matrix exactly; for the others
  the variance does, and the correlation they gain is neglected -- small
  for a matrix close to the identity, as a stray-light correction is.
- :func:`unchanged`: the contributions stay with their pixels (a new
  wavelength axis; despiking).

Contributions that have been through a matrix are stored resolved: one
standard uncertainty per wavelength, with the source's name, distribution
and degrees of freedom kept.

The result's budget goes into its metadata, keyed to its values
(:func:`attach`), and :func:`attached` reads it back -- refusing if the
values have changed since, as any later arithmetic or resampling would leave
it wrong.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .budget import Budget
from .component import Component

KEY = "uncertainty"
"""Where a spectrum's metadata holds its budget."""


def as_budget(uncertainty):
    """A Budget from a Budget, a Component or a list of components (or None)."""
    if uncertainty is None or isinstance(uncertainty, Budget):
        return uncertainty
    if isinstance(uncertainty, Component):
        return Budget([uncertainty])
    return Budget(list(uncertainty))


def _values(data):
    return np.asarray(data.values, dtype=float)


def on_grid(budget):
    """The budget's components with arrays on its own grid (none on a grid
    of their own), so a step can change them wavelength by wavelength."""
    components = []
    for component in budget.components:
        if component.wavelength is None:
            components.append(component)
            continue
        changes = {"wavelength": None}
        for what in ("value", "sensitivity"):
            array = np.asarray(getattr(component, what))
            if array.ndim:
                changes[what] = np.interp(budget.wavelength, component.wavelength, array)
        components.append(component.replaced(**changes))
    return components


def _absolute(component, value):
    """A relative component made absolute at ``value``."""
    if not component.relative:
        return component
    return component.replaced(sensitivity=np.asarray(component.sensitivity) * value,
                              relative=False)


def resolved(component, contribution):
    """``component`` with ``contribution`` (absolute, one per wavelength) as
    its effect: its standard uncertainty stored per wavelength, its sign in
    the sensitivity."""
    contribution = np.asarray(contribution, dtype=float)
    sign = np.where(contribution < 0, -1.0, 1.0)
    metadata = dict(component.metadata)
    metadata.setdefault("quoted", {k: v for k, v in component.to_dict().items()
                                   if k in ("value", "k", "unit", "distribution")
                                   and np.ndim(v) == 0})
    return component.replaced(value=np.abs(contribution) * component.divisor,
                              sensitivity=sign if np.any(sign < 0) else 1.0,
                              unit=None, relative=False, wavelength=None, metadata=metadata)


def _extra(budget):
    """An added budget's components for a spectral result: on its grid, and
    a single number's error (an exposure time's, say) the same at every
    wavelength."""
    components = on_grid(budget) if budget.wavelength is not None else list(budget.components)
    return [c.replaced(correlation="full") if c.correlation is None and not c.spectral else c
            for c in components]


def _budget(components, after, budget, added=()):
    correlations = dict(budget.correlations)
    for extra in added:
        correlations.update(extra.correlations)
    return Budget(components, value=after, name=budget.name, correlations=correlations,
                  metadata=budget.metadata)


def gain(step, before, measurement):
    """``(g, multiplicative)`` of an elementwise linear step: its output's
    change per unit change of its input, and whether it only scales."""
    x = _values(before)
    h = max(float(np.max(np.abs(x))) if x.size else 0.0, 1.0)
    y = _values(step.apply(before, measurement))
    moved = _values(step.apply(before.copy(values=x + h), measurement))
    g = (moved - y) / h
    offset = y - g * x
    scale = float(np.max(np.abs(y))) if y.size else 0.0
    return g, bool(np.all(np.abs(offset) <= 1e-9 * max(scale, 1e-300)))


def elementwise(step, budget, before, after, measurement, *, added=()):
    """The budget through a step linear at each wavelength, plus ``added``
    budgets (already in terms of the output: relative to it, or absolute in
    its unit)."""
    g, multiplicative = gain(step, before, measurement)
    x = _values(before)
    components = []
    for component in on_grid(budget):
        if component.relative and multiplicative:
            components.append(component)
            continue
        component = _absolute(component, x)
        components.append(component.replaced(sensitivity=np.asarray(component.sensitivity) * g))
    for extra in added:
        components.extend(_extra(extra))
    return _budget(components, after, budget, added)


def matrix(budget, before, after, m, *, added=()):
    """The budget through ``y = m x``."""
    x = _values(before)
    m = np.asarray(m, dtype=float)
    contributions = budget.contributions(relative=False) if budget.value is not None else {}
    components = []
    for component in budget.components:
        c = np.broadcast_to(contributions[component.name], x.shape)
        if component.structure(budget.points) == "full":
            through = m @ c
        else:
            through = np.sqrt((m ** 2) @ (c ** 2))
        components.append(resolved(component, through))
    for extra in added:
        components.extend(_extra(extra))
    return _budget(components, after, budget, added)


def unchanged(budget, after):
    """The budget with its contributions kept pixel by pixel, on the
    output's wavelengths."""
    return _budget(on_grid(budget), after, budget)


def subtracted(budget, data, gain_of_data):
    """Components of data that is subtracted (a dark): absolute, times
    ``gain_of_data`` (-1 for a plain subtraction)."""
    if budget is None:
        return None
    budget = budget.with_value(data)
    x = _values(data)
    components = []
    for component in on_grid(budget):
        component = _absolute(component, x)
        components.append(component.replaced(
            sensitivity=np.asarray(component.sensitivity) * gain_of_data))
    return Budget(components, value=data, correlations=budget.correlations)


def factor(budget, value):
    """Components of a factor's budget (a responsivity's) as relative
    contributions to a product: a factor's relative uncertainty is the
    product's."""
    if budget is None:
        return None
    budget = budget.with_value(value) if budget.value is None else budget
    values = np.asarray(budget.value, dtype=float)
    components = []
    for component in on_grid(budget):
        if not component.relative:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(values != 0, 1.0 / values, 0.0)
            component = component.replaced(
                sensitivity=np.asarray(component.sensitivity) * ratio, relative=True)
        components.append(component)
    components = [c.replaced(correlation="full") if c.correlation is None and not c.spectral
                  else c for c in components]
    return Budget(components, wavelength=budget.wavelength, correlations=budget.correlations)


# the result's budget, kept with it
def values_key(values):
    """A content key of a spectrum's values (shape, and a hash of them)."""
    array = np.ascontiguousarray(np.asarray(values, dtype=float))
    digest = hashlib.blake2b(array.tobytes(), digest_size=12).hexdigest()
    return f"{array.size}:{digest}"


def attach(metadata, budget, values):
    """Put ``budget`` in ``metadata``, keyed to ``values``."""
    metadata[KEY] = {"budget": budget.to_dict(include_value=False),
                     "values": values_key(values)}
    return metadata


def attached(spectrum):
    """The budget a spectrum carries, for its values -- or None if it has
    none. Raises if the spectrum's values have changed since."""
    found = (getattr(spectrum, "metadata", None) or {}).get(KEY)
    if not found:
        return None
    if found.get("values") != values_key(spectrum.values):
        raise ValueError("this spectrum's values changed after its budget was made "
                         "(arithmetic, trimming, resampling): its budget no longer applies")
    return Budget.from_dict(found["budget"], value=spectrum)
