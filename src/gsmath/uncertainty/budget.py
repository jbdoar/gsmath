"""An uncertainty budget: the components of one result's uncertainty.

A :class:`Budget` is the table a lab keeps -- components, how each is quoted,
its sensitivity and contribution -- made computable::

    budget = Budget([
        Component("lamp certificate", 1.2, k=2, unit="%", relative=True,
                  correlation="full", source="cert 12345"),
        Component("distance", 0.5, distribution="rectangular", unit="mm",
                  sensitivity=2 / 500, relative=True, correlation="full"),
        Component.type_a("repeatability", readings, relative=True),
    ], value=spectrum)

    budget.standard()          # combined standard uncertainty, per wavelength
    budget.expanded()          # k from the effective degrees of freedom
    budget.at(550).table()     # the spreadsheet view at one wavelength

The result's ``value`` (a number, an array or a spectrum) is needed to turn
relative contributions into absolute ones and back; a budget of only relative
components works without it, in relative terms.

Correlations between components (two readings against one reference, say)
are given by name: ``correlations={("a", "b"): 0.5}``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from ._sources import Sources
from .component import Component

COVERAGE = 0.9545
"""Default coverage probability: k = 2 for a normal distribution."""


def coverage_factor(dof=math.inf, coverage=COVERAGE):
    """``k`` for a coverage probability, from Student's t with ``dof``
    degrees of freedom (the normal distribution when infinite)."""
    dof = np.asarray(dof, dtype=float)
    if not 0 < coverage < 1:
        raise ValueError("coverage is a probability between 0 and 1")
    q = (1 + coverage) / 2
    k = np.where(np.isfinite(dof), stats.t.ppf(q, np.where(np.isfinite(dof), dof, 1.0)),
                 stats.norm.ppf(q))
    return float(k) if k.ndim == 0 else k


def _pairs(correlations):
    """Correlations given as ``{(a, b): r}`` or ``[{"between": [a, b], "r": r}]``."""
    if not correlations:
        return {}
    if isinstance(correlations, dict):
        items = correlations.items()
    else:
        items = []
        for entry in correlations:
            between = entry.get("between", ())
            if len(between) != 2 or "r" not in entry:
                raise ValueError("a correlation is {between = [a, b], r = ...}")
            items.append((tuple(between), entry["r"]))
    pairs = {}
    for (a, b), r in items:
        r = float(r)
        if a == b:
            raise ValueError(f"{a} is correlated with itself by definition")
        if not -1 <= r <= 1:
            raise ValueError(f"correlation of {a} and {b} must be between -1 and 1")
        key = tuple(sorted((a, b)))
        if key in pairs and pairs[key] != r:
            raise ValueError(f"{a} and {b} are given two different correlations")
        pairs[key] = r
    return pairs


class Budget:
    """The components of one result's uncertainty."""

    def __init__(self, components, *, value=None, wavelength=None, unit=None, name="",
                 correlations=None, metadata=None):
        self.components = tuple(components)
        names = [c.name for c in self.components]
        repeated = {n for n in names if names.count(n) > 1}
        if repeated:
            raise ValueError(f"components need different names: {', '.join(sorted(repeated))}")
        self.spectrum = None
        if value is not None and hasattr(value, "wavelength") and hasattr(value, "values"):
            self.spectrum = value
            if wavelength is None:
                wavelength = value.wavelength
            if unit is None and getattr(value, "value_unit", None) is not None:
                unit = f"{value.value_unit:~}"
            if not name:
                name = getattr(value, "label", "") or ""
            value = value.values
        if value is not None:
            value = np.asarray(value, dtype=float)
            if value.ndim > 1:
                raise ValueError("a budget is for one number or one per wavelength")
        if wavelength is None and value is None:
            grids = [c.wavelength for c in self.components if c.wavelength is not None]
            if grids and all(g.shape == grids[0].shape and np.allclose(g, grids[0])
                             for g in grids):
                wavelength = grids[0]  # until a value puts it on the data's own
        if wavelength is not None:
            wavelength = np.asarray(wavelength, dtype=float)
            if wavelength.ndim != 1 or np.any(np.diff(wavelength) <= 0):
                raise ValueError("wavelengths must be increasing")
        self.value = value
        self.wavelength = wavelength
        self.unit = unit
        self.name = name
        self.metadata = dict(metadata or {})
        self.correlations = _pairs(correlations)
        for a, b in self.correlations:
            for n in (a, b):
                if n not in names:
                    raise ValueError(f"a correlation names {n}, which isn't a component")
        self.points = self._points()
        if value is not None and value.size != self.points and value.ndim:
            raise ValueError(f"{value.size} values for {self.points} points")
        for component in self.components:
            component.structure(self.points)  # spectral budgets: correlation given
            component.on(self.wavelength, self.points)  # sizes and ranges fit
        self._sources = None

    def _points(self):
        if self.wavelength is not None:
            return self.wavelength.size
        if self.value is not None and self.value.ndim:
            return self.value.size
        sizes = {np.size(c.contribution) for c in self.components
                 if np.ndim(c.contribution) and c.wavelength is None}
        if len(sizes) > 1:
            raise ValueError("components have different numbers of points")
        if any(c.wavelength is not None for c in self.components) and not sizes:
            raise ValueError("components given on their own wavelengths need the "
                             "budget's wavelengths (or a spectrum as its value)")
        return sizes.pop() if sizes else 1

    @property
    def scalar(self):
        """True for a budget of one number (not per wavelength)."""
        return (self.points == 1 and self.wavelength is None
                and (self.value is None or self.value.ndim == 0))

    def __repr__(self):
        where = f", {self.points} wavelengths" if not self.scalar else ""
        return (f"Budget({self.name!r}, {len(self.components)} components{where})")

    def __len__(self):
        return len(self.components)

    def __iter__(self):
        return iter(self.components)

    def __getitem__(self, name):
        for component in self.components:
            if component.name == name:
                return component
        raise KeyError(name)

    # contributions
    def _relative_default(self, relative):
        """Absolute when the value is known or nothing is relative."""
        if relative is None:
            return self.value is None and any(c.relative for c in self.components)
        return bool(relative)

    def _need_value(self, why):
        if self.value is None:
            raise ValueError(f"{why} needs the result's value: Budget(..., value=...)")
        return np.broadcast_to(self.value, (self.points,))

    def contributions(self, relative=None):
        """Each component's contribution (``sensitivity * u``) at every
        point: ``{name: array}``, signed. Absolute (in the result's unit) if
        the budget knows its value, relative otherwise, or as asked."""
        relative = self._relative_default(relative)
        result = {}
        for component in self.components:
            loading = component.on(self.wavelength, self.points)
            if component.relative and not relative:
                loading = loading * self._need_value(f"{component.name}, being relative,")
            elif not component.relative and relative:
                value = self._need_value(f"{component.name}, being absolute,")
                with np.errstate(divide="ignore", invalid="ignore"):
                    loading = np.where(value != 0, loading / np.abs(value), np.nan)
            result[component.name] = loading
        return result

    def _pair_r(self, a, b):
        return self.correlations.get(tuple(sorted((a, b))), 0.0)

    def variance(self, relative=None):
        """The combined variance at every point (correlations included)."""
        loadings = self.contributions(relative)
        names = list(loadings)
        total = np.zeros(self.points)
        for i, a in enumerate(names):
            total += loadings[a] ** 2
            for b in names[i + 1:]:
                r = self._pair_r(a, b)
                if r:
                    total += 2 * r * loadings[a] * loadings[b]
        return np.clip(total, 0.0, None)

    def standard(self, relative=None):
        """The combined standard uncertainty: one number, or one per
        wavelength."""
        return self._out(np.sqrt(self.variance(relative)))

    def dof(self):
        """Effective degrees of freedom (Welch-Satterthwaite), per point.
        (With correlated components this is the usual approximation.)"""
        relative = self._relative_default(None)
        loadings = self.contributions(relative)
        total = self.variance(relative)
        denominator = np.zeros(self.points)
        for component in self.components:
            if math.isfinite(component.dof):
                denominator += loadings[component.name] ** 4 / component.dof
        with np.errstate(divide="ignore", invalid="ignore"):
            dof = np.where(denominator > 0, total ** 2 / denominator, np.inf)
        return self._out(dof)

    def coverage_factor(self, coverage=COVERAGE):
        """``k`` for the coverage probability, from the effective degrees of
        freedom."""
        return coverage_factor(self.dof(), coverage)

    def expanded(self, coverage=COVERAGE, relative=None):
        """The expanded uncertainty ``U = k u`` for the coverage probability."""
        return self._out(np.asarray(self.coverage_factor(coverage))
                         * np.asarray(self.standard(relative)))

    def shares(self, relative=None):
        """Each component's share of the combined variance (``(c u)^2 /
        u_c^2``) and, under ``"correlations"``, what the correlations between
        components add (or take away)."""
        loadings = self.contributions(relative)
        total = self.variance(relative)
        with np.errstate(divide="ignore", invalid="ignore"):
            shares = {name: self._out(np.where(total > 0, loading ** 2 / total, 0.0))
                      for name, loading in loadings.items()}
            if self.correlations:
                rest = total - sum(loading ** 2 for loading in loadings.values())
                shares["correlations"] = self._out(np.where(total > 0, rest / total, 0.0))
        return shares

    def _out(self, array):
        array = np.asarray(array, dtype=float)
        return float(array.reshape(-1)[0]) if self.scalar else array

    # across wavelength
    def sources(self, relative=False):
        """The budget's sources (for propagation)."""
        loadings = self.contributions(relative)
        return Sources([(self.components, loadings, self.points, self.wavelength)],
                       self.correlations)

    def covariance(self, relative=None):
        """The covariance between every pair of wavelengths: what the
        components' correlation across wavelength amounts to."""
        relative = self._relative_default(relative)
        sources = self.sources(relative)
        covariance, _ = sources.covariance_through([np.eye(self.points)])
        return covariance

    def correlation(self):
        """The correlation between every pair of wavelengths."""
        covariance = self.covariance()
        sd = np.sqrt(np.diag(covariance))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.outer(sd, sd) > 0, covariance / np.outer(sd, sd), 0.0)

    def at(self, wavelength):
        """The budget at one wavelength: a budget of one number, for the
        spreadsheet view."""
        if self.wavelength is None:
            raise ValueError("this budget has no wavelengths")
        wavelength = float(wavelength)
        low, high = self.wavelength[0], self.wavelength[-1]
        if not low <= wavelength <= high:
            raise ValueError(f"{wavelength:g} is outside {low:g} to {high:g}")
        components = []
        for component in self.components:
            grid = component.wavelength if component.wavelength is not None else self.wavelength
            changes = {"wavelength": None, "correlation": None}
            for what in ("value", "sensitivity"):
                array = np.asarray(getattr(component, what))
                if array.ndim:
                    changes[what] = float(np.interp(wavelength, grid, array))
            components.append(component.replaced(**changes))
        value = None
        if self.value is not None:
            value = float(np.interp(wavelength, self.wavelength,
                                    np.broadcast_to(self.value, (self.points,))))
        name = f"{self.name} at {wavelength:g}" if self.name else f"at {wavelength:g}"
        return Budget(components, value=value, unit=self.unit, name=name,
                      correlations=self.correlations, metadata=self.metadata)

    # combining
    def __add__(self, other):
        """Both budgets' components, for one result (a calibration's budget
        and a measurement's, say)."""
        if not isinstance(other, Budget):
            return NotImplemented
        if self.points != other.points or (
                self.wavelength is not None and other.wavelength is not None
                and not np.allclose(self.wavelength, other.wavelength)):
            raise ValueError("budgets for different wavelengths: put one on the "
                             "other's wavelengths first")
        if self.value is not None and other.value is not None and not np.allclose(
                self.value, other.value):
            raise ValueError("budgets for different values: which is the result?")
        correlations = dict(self.correlations)
        correlations.update(other.correlations)
        source = self if self.value is not None else other
        return Budget(self.components + other.components,
                      value=source.spectrum if source.spectrum is not None else source.value,
                      wavelength=self.wavelength if self.wavelength is not None
                      else other.wavelength, unit=self.unit or other.unit,
                      name=self.name or other.name, correlations=correlations,
                      metadata={**other.metadata, **self.metadata})

    def with_value(self, value):
        """The same components for another result's value (a spectrum, an
        array or a number)."""
        return Budget(self.components, value=value,
                      wavelength=None if hasattr(value, "wavelength") else self.wavelength,
                      unit=self.unit, name=self.name, correlations=self.correlations,
                      metadata=self.metadata)

    def without(self, *names):
        """The budget without some components (to see what they cost)."""
        missing = set(names) - {c.name for c in self.components}
        if missing:
            raise KeyError(", ".join(sorted(missing)))
        keep = [c for c in self.components if c.name not in names]
        correlations = {pair: r for pair, r in self.correlations.items()
                        if not set(pair) & set(names)}
        return Budget(keep, value=self.spectrum if self.spectrum is not None else self.value,
                      wavelength=self.wavelength, unit=self.unit, name=self.name,
                      correlations=correlations, metadata=self.metadata)

    # Monte Carlo
    def samples(self, trials=10_000, *, seed=None):
        """Draws of the result from its components: ``(trials,)`` for one
        number, ``(trials, wavelengths)`` otherwise."""
        value = self._need_value("drawing samples")
        rng = np.random.default_rng(seed)
        (samples,) = self.sources(False).sample([value], trials, rng)
        return samples[:, 0] if self.scalar else samples

    # the spreadsheet view
    def table(self):
        """The budget as a table (a pandas DataFrame), one row per component,
        as a lab spreadsheet lays it out. For a spectral budget, take one
        wavelength first: ``budget.at(550).table()``."""
        import pandas as pd

        if not self.scalar:
            raise ValueError("a spectral budget has a table at each wavelength: "
                             "budget.at(wavelength).table()")
        relative = self._relative_default(None)
        contributions = self.contributions(relative)
        shares = self.shares(relative)
        rows = []
        for component in self.components:
            rows.append({
                "component": component.name,
                "type": component.type,
                "quoted": float(component.value),
                "unit": component.unit or "",
                "distribution": component.distribution,
                "divisor": component.divisor,
                "standard uncertainty": float(component.standard),
                "sensitivity": float(component.sensitivity),
                "relative": component.relative,
                "contribution": float(contributions[component.name][0]),
                "dof": component.dof,
                "share": shares[component.name],
                "source": component.source,
            })
        return pd.DataFrame(rows)

    def report(self, coverage=COVERAGE):
        """The table and its totals as text."""
        if not self.scalar:
            raise ValueError("a spectral budget has a report at each wavelength: "
                             "budget.at(wavelength).report()")
        relative = self._relative_default(None)
        unit = "(relative)" if relative else (self.unit or "")
        lines = [self.name or "Uncertainty budget", ""]
        header = f"{'component':<28}{'type':>5}{'distribution':>14}{'u':>12}" \
                 f"{'c':>12}{'c u':>13}{'dof':>7}{'share':>8}"
        lines += [header, "-" * len(header)]
        contributions = self.contributions(relative)
        shares = self.shares(relative)
        for c in self.components:
            u = float(c.value) * c.scale / c.divisor
            dof = "inf" if math.isinf(c.dof) else f"{c.dof:g}"
            lines.append(f"{c.name[:27]:<28}{c.type:>5}{c.distribution:>14}{u:>12.4g}"
                         f"{float(c.sensitivity):>12.4g}"
                         f"{float(contributions[c.name][0]):>13.4g}{dof:>7}"
                         f"{100 * shares[c.name]:>7.1f}%")
        if "correlations" in shares:
            lines.append(f"{'(correlations)':<28}{'':>63}{100 * shares['correlations']:>7.1f}%")
        lines.append("")
        dof = self.dof()
        lines.append(f"combined standard uncertainty  {self.standard():.4g} {unit}".rstrip())
        lines.append("effective degrees of freedom   "
                     + ("inf" if math.isinf(dof) else f"{dof:.1f}"))
        lines.append(f"coverage factor (p = {coverage:g})  {self.coverage_factor(coverage):.3f}")
        lines.append(f"expanded uncertainty           {self.expanded(coverage):.4g} {unit}".rstrip())
        if self.value is not None:
            lines.append(f"relative expanded uncertainty  "
                         f"{100 * self.expanded(coverage, relative=True):.3g} %")
        return "\n".join(lines)

    # files
    def to_dict(self, *, include_value=True):
        """The budget as plain data (TOML- and JSON-friendly)."""
        data = {}
        if self.name:
            data["name"] = self.name
        if self.unit:
            data["unit"] = self.unit
        if self.wavelength is not None:
            data["wavelength"] = self.wavelength.tolist()
        if include_value and self.value is not None:
            data["value"] = self.value.tolist()
        data["components"] = [c.to_dict() for c in self.components]
        if self.correlations:
            data["correlations"] = [{"between": list(pair), "r": r}
                                    for pair, r in self.correlations.items()]
        if self.metadata:
            data["metadata"] = dict(self.metadata)
        return data

    @classmethod
    def from_dict(cls, data, *, value=None):
        """A budget from plain data (:meth:`to_dict`'s, or a file's), for
        ``value`` if given (a spectrum, say)."""
        data = dict(data)
        known = {"name", "unit", "wavelength", "value", "components", "correlations",
                 "metadata"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"a budget doesn't have {', '.join(sorted(unknown))}")
        components = [Component.from_dict(c) for c in data.get("components", [])]
        if value is None:
            value = data.get("value")
        wavelength = data.get("wavelength")
        if value is not None and hasattr(value, "wavelength"):
            wavelength = None
        return cls(components, value=value, wavelength=wavelength, unit=data.get("unit"),
                   name=data.get("name", ""), correlations=data.get("correlations"),
                   metadata=data.get("metadata"))

    @classmethod
    def of(cls, spectrum):
        """The budget a processed spectrum carries, or None (see
        :meth:`gsmath.Spectrum.uncertainty`)."""
        from .carry import attached
        return attached(spectrum)

    @classmethod
    def read(cls, path, *, value=None):
        """A budget from a ``.toml`` or ``.json`` file."""
        path = Path(path)
        if path.suffix.lower() == ".toml":
            try:
                import tomllib
            except ModuleNotFoundError:  # Python 3.10
                raise RuntimeError("reading TOML needs Python 3.11 or later") from None
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("name", path.stem)
        return cls.from_dict(data, value=value)

    def write(self, path, *, include_value=True, indent=2):
        """Write the budget as JSON."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(include_value=include_value), indent=indent),
                        encoding="utf-8")
        return path
