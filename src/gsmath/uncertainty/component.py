"""One line of an uncertainty budget: a source of uncertainty, how it is
quoted, and what it does to the result.

A :class:`Component` is quoted the way a certificate or a spreadsheet quotes
it -- an expanded uncertainty with its coverage factor, or the half-width of
a rectangular, triangular or U-shaped distribution -- and turns that into a
standard uncertainty ``u``. Its *contribution* to the result is
``sensitivity * u``: in the result's unit, or, for a ``relative`` component,
as a fraction of the result's value.

For spectral results the quoted value and the sensitivity may be arrays, one
per wavelength (on the component's own ``wavelength`` grid, if it has one,
otherwise on the budget's), and ``correlation`` says how the component's
errors at different wavelengths relate:

- ``"full"``: one error moves every wavelength together (a lamp's
  calibration, a distance, a wavelength shift);
- ``"none"``: independent at every wavelength (detector noise);
- a number ``L``: correlated over about ``L`` (in the wavelength unit),
  as ``exp(-|λ1 - λ2| / L)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

DIVISORS = {
    "normal": 1.0,
    "rectangular": math.sqrt(3.0),
    "triangular": math.sqrt(6.0),
    "u-shaped": math.sqrt(2.0),
}
"""Half-width (or, for ``normal``, expanded uncertainty over ``k``) per
standard uncertainty, for each distribution."""

ALIASES = {
    "gaussian": "normal",
    "uniform": "rectangular",
    "arcsine": "u-shaped",
    "u": "u-shaped",
}

SCALES = {"%": 1e-2, "ppm": 1e-6}
"""Units that scale the quoted value: ``"%"`` and ``"ppm"``."""

CORRELATIONS = ("full", "none")


def distribution_name(name):
    """The canonical name of a distribution, accepting common aliases."""
    key = str(name).strip().lower()
    key = ALIASES.get(key, key)
    if key not in DIVISORS:
        raise ValueError(f"unknown distribution {name!r}: use one of "
                         f"{', '.join(DIVISORS)}")
    return key


def _array_or_float(value, what):
    array = np.asarray(value, dtype=float)
    if array.ndim > 1:
        raise ValueError(f"{what} is one number or one per wavelength")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what} must be finite")
    return float(array) if array.ndim == 0 else array


@dataclass(frozen=True, eq=False)
class Component:
    """A source of uncertainty, quoted as found, with its effect on the
    result."""

    name: str
    value: object
    """The quoted figure: an expanded uncertainty (``normal``, with ``k``)
    or a half-width (the other distributions). One number, or one per
    wavelength."""
    distribution: str = "normal"
    """``normal``, ``rectangular``, ``triangular`` or ``u-shaped``."""
    k: float = 1.0
    """Coverage factor of a quoted ``normal`` value: 2 for a certificate's
    ``U (k=2)``."""
    sensitivity: object = 1.0
    """What one unit of this quantity does to the result: a number, or one
    per wavelength (signed: the sign matters when errors are correlated)."""
    relative: bool = False
    """True if ``sensitivity * u`` is a fraction of the result's value
    rather than in the result's unit."""
    unit: str | None = None
    """Unit of the quoted value, for the record. ``"%"`` and ``"ppm"`` also
    scale it (0.5 with ``"%"`` is 0.005)."""
    correlation: object = None
    """Across wavelength: ``"full"``, ``"none"`` or a correlation length.
    Spectral budgets require it; for a single value it doesn't matter."""
    dof: float = math.inf
    """Degrees of freedom of ``u`` (infinite: known exactly, as for most
    type B estimates)."""
    type: str = "B"
    """``"A"`` (evaluated statistically, from repeats) or ``"B"`` (any
    other way)."""
    wavelength: object = None
    """The wavelength grid of array ``value``/``sensitivity``, if not the
    budget's own; values are interpolated onto the budget's grid."""
    source: str = ""
    """Where the figure comes from: a certificate, a datasheet, a study."""
    note: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not str(self.name).strip():
            raise ValueError("a component needs a name")
        object.__setattr__(self, "distribution", distribution_name(self.distribution))
        object.__setattr__(self, "value", _array_or_float(self.value, f"{self.name}'s value"))
        object.__setattr__(self, "sensitivity",
                           _array_or_float(self.sensitivity, f"{self.name}'s sensitivity"))
        if np.any(np.asarray(self.value) < 0):
            raise ValueError(f"{self.name}: an uncertainty can't be negative "
                             "(put a sign in the sensitivity)")
        if not (self.k > 0 and math.isfinite(self.k)):
            raise ValueError(f"{self.name}: k must be a positive number")
        if self.k != 1.0 and self.distribution != "normal":
            raise ValueError(f"{self.name}: k applies to a normal distribution; "
                             f"a {self.distribution} one is quoted by its half-width")
        if not (self.dof > 0):
            raise ValueError(f"{self.name}: degrees of freedom must be positive")
        if self.type not in ("A", "B"):
            raise ValueError(f"{self.name}: type is 'A' or 'B'")
        correlation = self.correlation
        if correlation is not None and not isinstance(correlation, str):
            correlation = float(correlation)
            if not (correlation > 0 and math.isfinite(correlation)):
                raise ValueError(f"{self.name}: a correlation length must be positive")
        elif correlation is not None and correlation not in CORRELATIONS:
            raise ValueError(f"{self.name}: correlation is 'full', 'none' or a "
                             "correlation length")
        object.__setattr__(self, "correlation", correlation)
        if self.wavelength is not None:
            grid = np.asarray(self.wavelength, dtype=float)
            if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
                raise ValueError(f"{self.name}: wavelength must be increasing, "
                                 "at least two points")
            for what in ("value", "sensitivity"):
                array = np.asarray(getattr(self, what))
                if array.ndim and array.size != grid.size:
                    raise ValueError(f"{self.name}: {array.size} {what}s for "
                                     f"{grid.size} wavelengths")
            object.__setattr__(self, "wavelength", grid)

    # what it amounts to
    @property
    def divisor(self):
        """What the quoted value is divided by to give ``u``."""
        return self.k if self.distribution == "normal" else DIVISORS[self.distribution]

    @property
    def scale(self):
        """1, or what ``"%"`` and ``"ppm"`` multiply the quoted value by."""
        return SCALES.get(self.unit, 1.0)

    @property
    def standard(self):
        """The standard uncertainty ``u`` (in the quoted unit, scaled by
        ``%`` or ``ppm``)."""
        return np.asarray(self.value) * self.scale / self.divisor

    @property
    def contribution(self):
        """``sensitivity * u``: in the result's unit, or as a fraction of
        its value if ``relative``."""
        return np.asarray(self.sensitivity) * self.standard

    @property
    def spectral(self):
        """True if the value or the sensitivity varies with wavelength."""
        return np.ndim(self.value) > 0 or np.ndim(self.sensitivity) > 0

    def on(self, wavelength, n):
        """The contribution on a budget's grid (``n`` points, at
        ``wavelength`` if known)."""
        contribution = self.contribution
        if contribution.ndim == 0:
            return np.full(n, float(contribution))
        if self.wavelength is not None:
            if wavelength is None:
                raise ValueError(f"{self.name} is given on its own wavelengths: the "
                                 "budget needs wavelengths to put it on")
            wavelength = np.asarray(wavelength, dtype=float)
            low, high = self.wavelength[0], self.wavelength[-1]
            tolerance = 1e-9 * max(abs(low), abs(high), 1.0)
            if wavelength[0] < low - tolerance or wavelength[-1] > high + tolerance:
                raise ValueError(f"{self.name} is known from {low:g} to {high:g}, not "
                                 f"over {wavelength[0]:g} to {wavelength[-1]:g}")
            return np.interp(wavelength, self.wavelength, contribution)
        if contribution.size != n:
            raise ValueError(f"{self.name}: {contribution.size} values for {n} points")
        return contribution.astype(float)

    def structure(self, n):
        """How the component's errors relate across ``n`` points: ``"full"``,
        ``"none"`` or a correlation length."""
        if n == 1:
            return "full"
        if self.correlation is None:
            raise ValueError(f"say how {self.name} is correlated across wavelength: "
                             "correlation='full', 'none' or a correlation length")
        return self.correlation

    # making them
    @classmethod
    def type_a(cls, name, readings, *, relative=False, of_mean=True, **kwargs):
        """A type A component from repeated readings: one number per reading,
        or one spectrum (or array) per reading.

        ``u`` is the standard deviation of the mean (``of_mean``), or of a
        single reading, with ``n - 1`` degrees of freedom. ``relative``
        divides it by the mean. Errors are independent across wavelength
        unless ``correlation`` says otherwise."""
        wavelength = kwargs.pop("wavelength", None)
        items = list(readings) if not isinstance(readings, np.ndarray) else readings
        if len(items) and hasattr(items[0], "values") and hasattr(items[0], "wavelength"):
            if wavelength is None:
                wavelength = items[0].wavelength
            items = [np.asarray(item.values, dtype=float) for item in items]
        data = np.asarray(items, dtype=float)
        if data.ndim not in (1, 2) or data.shape[0] < 2:
            raise ValueError("a type A evaluation needs at least two readings")
        n = data.shape[0]
        spread = data.std(axis=0, ddof=1)
        if of_mean:
            spread = spread / math.sqrt(n)
        if relative:
            mean = data.mean(axis=0)
            if np.any(mean == 0):
                raise ValueError(f"{name}: a relative evaluation needs nonzero readings")
            spread = spread / np.abs(mean)
        kwargs.setdefault("correlation", "none")
        kwargs.setdefault("note", f"{n} readings" + (", standard deviation of the mean"
                                                     if of_mean else ""))
        return cls(name, spread, distribution="normal", relative=relative, dof=n - 1,
                   type="A", wavelength=wavelength, **kwargs)

    @classmethod
    def wavelength_shift(cls, spectrum, uncertainty, *, name="wavelength scale",
                         distribution="normal", k=1.0, correlation="full", **kwargs):
        """The effect of an uncertain wavelength scale on a spectrum: the
        quoted ``uncertainty`` (in the spectrum's wavelength unit) with the
        spectrum's slope as sensitivity. A steep spectrum is affected more,
        and at its flanks most."""
        wavelength = np.asarray(spectrum.wavelength, dtype=float)
        slope = np.gradient(np.asarray(spectrum.values, dtype=float), wavelength)
        unit = getattr(spectrum, "wavelength_unit", None)
        kwargs.setdefault("unit", f"{unit:~}" if unit is not None else None)
        return cls(name, uncertainty, distribution=distribution, k=k, sensitivity=slope,
                   correlation=correlation, wavelength=wavelength, **kwargs)

    # files
    def to_dict(self):
        """The component as plain data (TOML- and JSON-friendly; defaults
        left out)."""
        data = {"name": self.name}
        defaults = {f.name: f.default for f in fields(self) if f.name != "metadata"}
        for f in fields(self):
            if f.name == "name":
                continue
            value = getattr(self, f.name)
            if f.name == "metadata":
                if value:
                    data["metadata"] = dict(value)
                continue
            if isinstance(value, np.ndarray):
                data[f.name] = value.tolist()
                continue
            if f.name == "dof" and math.isinf(value):
                continue
            if value is None or (not isinstance(value, np.ndarray) and value == defaults[f.name]):
                continue
            data[f.name] = value
        return data

    @classmethod
    def from_dict(cls, data):
        """A component from :meth:`to_dict`'s data (or a budget file's)."""
        data = dict(data)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{data.get('name', 'a component')}: unknown "
                             f"{', '.join(sorted(unknown))}")
        if "value" not in data:
            raise ValueError(f"{data.get('name', 'a component')} needs a value")
        return cls(**data)

    def replaced(self, **changes):
        """A copy with some fields changed."""
        return replace(self, **changes)
