"""Declarative measurement equations: a Calibration is an ordered list of Steps.

Like a :class:`~gsmath.Profile` describes what to extract from data, a
:class:`Calibration` describes how raw instrument data becomes physical data,
and :meth:`Measurement.process <gsmath.Measurement.process>` walks it. Most
steps are plain unit-aware arithmetic on the data object, so they work for
any data type that supports it; a few are specific to one (StrayLight works
on spectra)::

    radiance = Calibration("spectral radiance", [
        SubtractDark(),
        StrayLight(correction),
        PerExposure(),
        Responsivity(responsivity),   # e.g. µW/cm²/sr/nm per (count/ms)
    ])
    spectrum = measurement.process(radiance)

A calibration saves with :meth:`Calibration.write` (steps and all their
data) and is identified by its content :attr:`~Calibration.fingerprint`, so a
measurement can refer to the calibration it was recorded under.

A step whose input a measurement lacks (SubtractDark without a dark) raises,
unless it is ``optional``, when it is skipped. The processed data's metadata
records the calibration's name and fingerprint and which steps were applied
and skipped, so partly processed data can't pass for fully calibrated data.

Uncertainty budgets (:mod:`gsmath.uncertainty`) go through too. A
measurement's ``uncertainty`` holds its raw spectrum's components (noise, say)
and ``dark_uncertainty`` its dark's. A step may bring its own: a
Responsivity the calibration file's budget, PerExposure the exposure time's
error, StrayLight the correction's. Each step carries the budget on
(:meth:`Step.propagate`), and the processed spectrum keeps it --
``spectrum.uncertainty()`` -- with every component still separate, so its
correlation across wavelength is known to whatever is computed from it.
"""

from __future__ import annotations

import hashlib
import json
import numbers

import numpy as np

from . import units


STEP_TYPES: dict[str, type] = {}
"""Step classes by name, for reading calibrations back; every subclass of
Step registers itself (when its module is imported -- see step_type)."""


def step_type(name):
    """The Step class called ``name``.

    gsmath loads feature modules on first use, so a step's class registers
    only once its module is imported; a calibration read in a fresh process
    may name a step (Despike, AdaptiveSmooth, ...) nothing has loaded yet.
    Every public step is a gsmath export, so asking gsmath for it loads it.
    Raises KeyError for a name no step has.
    """
    if name not in STEP_TYPES:
        import gsmath
        if name in getattr(gsmath, "__all__", ()):
            getattr(gsmath, name)
    return STEP_TYPES[name]


class Step:
    """One stage of a measurement equation."""

    removes_dark = False
    """True for a step that subtracts the dark (or background) signal --
    whatever it is called, so code that needs "after the dark" finds it."""

    per_scan = False
    """True for a step that needs each scan's own counts: in an
    ExposureSeries, done before the exposures are combined if it is the dark
    subtraction or follows it with only such steps between."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        STEP_TYPES[cls.__name__] = cls

    def __init__(self, *, optional: bool = False):
        self.optional = optional

    @property
    def name(self) -> str:
        return type(self).__name__

    def missing(self, measurement) -> str | None:
        """What this step needs that `measurement` lacks, or None."""
        return None

    def apply(self, data, measurement):
        raise NotImplementedError

    approximate = False
    """True if :meth:`propagate` carries the budget approximately (a step
    that isn't linear: despiking, smoothing), as the result's processing
    record then says."""

    def propagate(self, budget, before, after, measurement):
        """The budget of this step's output (``after``), from its input's
        (``before``'s): see :mod:`gsmath.uncertainty.carry`. None, the
        default, means the step can't carry one, and the result has no
        budget."""
        return None

    def _own_budget(self):
        own = getattr(self, "uncertainty", None)
        return [] if own is None else [own]

    def parameters(self) -> dict:
        """What determines this step's effect, for the calibration's
        fingerprint: by default its :meth:`arguments`, each fingerprinted.
        (Steps whose fingerprints predate this default keep their own, so
        saved calibrations still load.)"""
        return {name: fingerprint_value(value) for name, value in self.arguments().items()}

    def arguments(self) -> dict:
        """The constructor arguments besides ``optional``, for saving the step."""
        return {}

    def __repr__(self) -> str:
        return f"{self.name}({'optional' if self.optional else ''})"


class SubtractDark(Step):
    """Subtract the measurement's dark (or background) data."""

    removes_dark = True
    per_scan = True

    def missing(self, measurement):
        return None if measurement.dark is not None else "a dark"

    def apply(self, data, measurement):
        return data - measurement.dark

    def propagate(self, budget, before, after, measurement):
        from .uncertainty import carry
        dark = carry.subtracted(measurement.dark_uncertainty, measurement.dark, -1.0)
        return carry.elementwise(self, budget, before, after, measurement,
                                 added=[] if dark is None else [dark])


class PerExposure(Step):
    """Divide by the measurement's exposure (integration) time. ``uncertainty``
    is the time's own error (a Component or Budget, relative to the result:
    the exposure's relative error is the result's)."""

    def __init__(self, *, uncertainty=None, optional: bool = False):
        super().__init__(optional=optional)
        self.uncertainty = _budget(uncertainty)

    def missing(self, measurement):
        return None if measurement.exposure is not None else "an exposure time"

    def apply(self, data, measurement):
        exposure = measurement.exposure
        if np.ndim(exposure.magnitude) == 1:  # one per channel
            channels = getattr(data, "n_channels", None)
            if channels is None or np.ndim(data.values) != 3 or channels != exposure.magnitude.size:
                raise ValueError(f"{exposure.magnitude.size} exposures need data with as many "
                                 "channels")
        return data / exposure

    def propagate(self, budget, before, after, measurement):
        from .uncertainty import carry
        return carry.elementwise(self, budget, before, after, measurement,
                                 added=self._own_budget())

    def arguments(self):
        return {} if self.uncertainty is None else {"uncertainty": self.uncertainty}


class Responsivity(Step):
    """Multiply by a responsivity: a number or quantity, or data on the same
    grid (a Spectrum for spectra; per-pixel data for images). ``uncertainty``
    is the responsivity's own budget -- its calibration's components, relative
    or in the responsivity's unit."""

    def __init__(self, responsivity, *, uncertainty=None, optional: bool = False):
        super().__init__(optional=optional)
        self.responsivity = responsivity
        self.uncertainty = _budget(uncertainty)

    def apply(self, data, measurement):
        return data * self.responsivity

    def propagate(self, budget, before, after, measurement):
        from .uncertainty import carry
        own = None
        if self.uncertainty is not None:
            value = self.responsivity
            if units.is_quantity(value):
                value = value.magnitude
            own = carry.factor(self.uncertainty, value)
        return carry.elementwise(self, budget, before, after, measurement,
                                 added=[] if own is None else [own])

    def arguments(self):
        arguments = {"responsivity": self.responsivity}
        if self.uncertainty is not None:
            arguments["uncertainty"] = self.uncertainty
        return arguments


class FlatField(Step):
    """Divide by a flat field: the response to uniform light, normalised
    per channel to its mean (or used as given with ``normalize=False``) so
    the correction evens out the response without changing the units. An
    image of the measurement's shape; a single-channel flat applies to
    every channel. On a raw colour-filter mosaic, each colour's sites are
    normalised to their own mean, so the flat source's colour doesn't
    change the data's colour balance."""

    def __init__(self, flat, *, normalize: bool = True, optional: bool = False):
        super().__init__(optional=optional)
        self.flat = flat
        self.normalize = bool(normalize)

    def apply(self, data, measurement):
        from .mosaic import mosaic_of

        flat = np.asarray(self.flat.values, dtype=float)
        if flat.shape[:2] != data.values.shape[:2]:
            raise ValueError(f"the flat field's shape {flat.shape[:2]} doesn't match "
                             f"the data {data.values.shape[:2]}")
        mosaic = mosaic_of(data)
        if self.normalize and mosaic is not None and flat.ndim == 2:
            flat = flat.copy()
            for mask in mosaic.masks(flat.shape).values():
                flat[mask] /= np.nanmean(flat[mask])
        elif self.normalize:
            flat = flat / np.nanmean(flat, axis=(0, 1))
        if flat.ndim == 2 and data.values.ndim == 3:
            flat = flat[:, :, None]
        return data.copy(values=np.asarray(data.values, dtype=float) / flat)

    def arguments(self):
        return {"flat": self.flat, "normalize": self.normalize}


class ColorMatrix(Step):
    """Mix an image's channels by a matrix (``(outputs, inputs)``): camera
    R, G, B to X, Y, Z, say, after demosaicing. ``unit`` is the matrix's own
    unit, e.g. ``"cd/m^2 / (count/ms)"`` for a matrix fitted against a
    spectroradiometer (see :func:`gsmath.fit_color_matrix`)."""

    def __init__(self, matrix, *, channels=("X", "Y", "Z"), unit=None, optional: bool = False):
        super().__init__(optional=optional)
        self.matrix = np.asarray(matrix, dtype=float)
        self.channels = tuple(channels)
        self.unit = units.parse(unit)
        if self.matrix.ndim != 2 or self.matrix.shape[0] != len(self.channels):
            raise ValueError("matrix must be (outputs, inputs), one row per output channel")

    def apply(self, data, measurement):
        from .image_transforms import apply_matrix
        return apply_matrix(data, self.matrix, channels=self.channels, unit=self.unit)

    def arguments(self):
        arguments = {"matrix": self.matrix, "channels": list(self.channels)}
        if self.unit is not None:
            arguments["unit"] = units.format_unit(self.unit)
        return arguments


class StrayLight(Step):
    """Apply a stray-light correction matrix to a spectrum. ``uncertainty``
    is the correction's own (what's left of the stray light after it, say),
    relative to the result or in its unit."""

    def __init__(self, correction, *, uncertainty=None, optional: bool = False):
        super().__init__(optional=optional)
        self.correction = correction
        self.uncertainty = _budget(uncertainty)

    def apply(self, data, measurement):
        if not np.array_equal(data.wavelength, self.correction.wavelength):
            raise ValueError("the spectrum's wavelength grid doesn't match the stray-light matrix")
        return data.copy(values=self.correction.apply_matrix(np.asarray(data.values, dtype=float)))

    def propagate(self, budget, before, after, measurement):
        from .uncertainty import carry
        return carry.matrix(budget, before, after, self.correction.values,
                            added=self._own_budget())

    def parameters(self):  # predates the default: kept for saved fingerprints
        parameters = {"wavelength": fingerprint_value(self.correction.wavelength),
                      "matrix": fingerprint_value(self.correction.values)}
        if self.uncertainty is not None:
            parameters["uncertainty"] = fingerprint_value(self.uncertainty)
        return parameters

    def arguments(self):
        arguments = {"correction": self.correction}
        if self.uncertainty is not None:
            arguments["uncertainty"] = self.uncertainty
        return arguments


class WavelengthAxis(Step):
    """Apply an identified lamp solution to the same detector sample layout.

    Place after dark subtraction and any corrections tied to the original
    grid, and before wavelength-based analysis or resampling. Responsivity
    spectra used afterward must be on the calibrated grid.
    """

    def __init__(self, solution, *, optional=False):
        from .wavelength import WavelengthCalibration
        if not isinstance(solution, WavelengthCalibration):
            raise TypeError("solution must be a WavelengthCalibration")
        super().__init__(optional=optional)
        self.solution = solution

    def apply(self, data, measurement):
        result = self.solution.apply(data)
        metadata = dict(result.metadata)
        metadata["step_report"] = self.solution.report
        return result.copy(metadata=metadata)

    def propagate(self, budget, before, after, measurement):
        from .uncertainty import carry
        return carry.unchanged(budget, after)

    def parameters(self):  # predates the default: kept for saved fingerprints
        return self.solution.report

    def arguments(self):
        return {"solution": self.solution}


class Calibration:
    """A named, ordered list of steps from raw data to physical data."""

    def __init__(self, name: str, steps, *, metadata: dict | None = None):
        self.name = name
        self.steps = list(steps)
        self.metadata = dict(metadata or {})

    def __repr__(self) -> str:
        return f"Calibration({self.name!r}, {self.steps!r})"

    @property
    def reference(self) -> dict:
        """How a measurement or result refers to this calibration."""
        return {"name": self.name, "fingerprint": self.fingerprint}

    def write(self, path, *, indent=2):
        """Save to the native ``.gsmath`` format (steps and their data),
        e.g. once per run as ``calibrations/<fingerprint>.gsmath``."""
        from .io.native import write_calibration
        return write_calibration(self, path, indent=indent)

    @classmethod
    def read(cls, path):
        """Load a saved calibration; raises if its contents no longer match
        the fingerprint it was saved with."""
        from .io.native import read_calibration
        return read_calibration(path)

    @property
    def fingerprint(self) -> str:
        """A hash of the steps and everything that determines their effect."""
        description = [[step.name, step.optional, step.parameters()] for step in self.steps]
        text = json.dumps([self.name, description], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def with_steps(self, steps, *, after: str | None = None, name: str | None = None):
        """This calibration with `steps` inserted after the step named
        `after` (at the start if None): e.g. cleaning raw data right after
        the dark is subtracted. A new calibration, with its own fingerprint."""
        steps = list(steps)
        names = [step.name for step in self.steps]
        if after is not None and after not in names:
            raise ValueError(f"{self.name!r} has no step {after!r}")
        at = 0 if after is None else names.index(after) + 1
        added = "+".join(step.name for step in steps)
        return Calibration(name or f"{self.name} + {added}",
                           [*self.steps[:at], *steps, *self.steps[at:]],
                           metadata=dict(self.metadata))

    def process(self, measurement, *, until: str | None = None, after: str | None = None):
        """Apply the steps to `measurement`'s raw data, stopping after the
        step named `until` if given. With `after`, start after the step of
        that name instead, as on data that has been through the steps before
        it (e.g. exposures combined after SubtractDark); the result is then
        not marked complete, as those steps were not applied here."""
        names = [step.name for step in self.steps]
        for name in (until, after):
            if name is not None and name not in names:
                raise ValueError(f"{self.name!r} has no step {name!r}")
        steps = self.steps if after is None else self.steps[names.index(after) + 1:]
        if until is not None and until not in {step.name for step in steps}:
            raise ValueError(f"{self.name!r}: step {until!r} does not come after {after!r}")
        data, applied, skipped, reports = measurement.raw, [], [], {}
        budget, carried = self._starting_budget(measurement, steps, after), {}
        for step in steps:
            need = step.missing(measurement)
            if need is not None:
                if not step.optional:
                    raise ValueError(f"{self.name!r}: {step.name} needs {need}")
                skipped.append(step.name)
            else:
                before = data
                data = step.apply(data, measurement)
                applied.append(step.name)
                if budget is not None:
                    budget = step.propagate(budget, before, data, measurement)
                    if budget is None:
                        carried["stopped at"] = step.name
                    elif step.approximate:
                        carried.setdefault("approximate", []).append(step.name)
                found = getattr(data, "metadata", None) or {}
                if "step_report" in found:  # what the step did (Despike: the spikes)
                    found = dict(found)
                    reports[step.name] = found.pop("step_report")
                    data = data.copy(metadata=found)
            if step.name == until:
                break
        metadata = dict(getattr(measurement.raw, "metadata", {}) or {})
        metadata["processing"] = {
            "calibration": self.name,
            "fingerprint": self.fingerprint,
            "applied": applied,
            "skipped": skipped,
            "complete": until is None and after is None and not skipped,
        }
        if after is not None:
            metadata["processing"]["after"] = after
        if reports:
            metadata["processing"]["reports"] = reports
        if budget is not None:
            from .uncertainty import carry
            carry.attach(metadata, budget, data.values)
            metadata["processing"]["uncertainty"] = {"components": len(budget), **carried}
        elif carried:
            metadata.pop("uncertainty", None)
            metadata["processing"]["uncertainty"] = carried
        label = measurement.label or getattr(measurement.raw, "label", "")
        return data.copy(label=label, metadata=metadata)

    def _starting_budget(self, measurement, steps, after):
        """The raw data's budget, if there's any uncertainty to carry: the
        measurement's, a dark's, or a step's own. Spectra only (for now)."""
        given = (getattr(measurement, "uncertainty", None),
                 getattr(measurement, "dark_uncertainty", None),
                 *(getattr(step, "uncertainty", None) for step in steps))
        if all(item is None for item in given) or after is not None:
            return None
        raw = measurement.raw
        if not (hasattr(raw, "wavelength") and np.ndim(raw.values) == 1):
            raise ValueError("uncertainty budgets are carried for spectra (not yet images)")
        from .uncertainty import Budget
        own = getattr(measurement, "uncertainty", None)
        return Budget([], value=raw) if own is None else own.with_value(raw)


def fingerprint_value(value):
    """A JSON-able stand-in for a step argument, determined by its content:
    None, flags and text as themselves, numbers as floats, lists item by
    item, quantities as magnitude and unit, spectra and images by their data
    and units, arrays by a hash of their bytes."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Real):
        return float(value)
    if units.is_quantity(value):
        return [float(value.magnitude), units.format_unit(value.units)]
    if isinstance(value, (list, tuple)):
        return [fingerprint_value(item) for item in value]
    if _is_budget(value):
        text = json.dumps(value.to_dict(include_value=False), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]
    if hasattr(value, "values") and hasattr(value, "wavelength"):  # a Spectrum
        return [fingerprint_value(value.wavelength), fingerprint_value(value.values),
                units.format_unit(value.value_unit)]
    if hasattr(value, "values") and hasattr(value, "pixel_map"):  # an Image
        pixel_map = value.pixel_map
        found = [fingerprint_value(value.values), units.format_unit(value.value_unit),
                 value.channels and list(value.channels),
                 pixel_map and [fingerprint_value(pixel_map.x), fingerprint_value(pixel_map.y),
                                units.format_unit(pixel_map.unit)]]
        if getattr(value, "mosaic", None) is not None:
            found.append(value.mosaic.to_dict())
        return found
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes() + str(array.dtype).encode()).hexdigest()[:16]


def _is_budget(value):
    """True for an uncertainty Budget (without importing the module when
    nothing has made one)."""
    import sys
    module = sys.modules.get("gsmath.uncertainty.budget")
    return module is not None and isinstance(value, module.Budget)


def _budget(uncertainty):
    """A step's ``uncertainty`` argument as a Budget (or None)."""
    if uncertainty is None:
        return None
    from .uncertainty.carry import as_budget
    return as_budget(uncertainty)
