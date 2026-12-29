"""The noise floor of a raw spectrum: found, taken off, and nothing kept below it.

A responsivity multiplies whatever counts are there: where an instrument
barely responds, a few counts of noise become a large "signal". Two
calibration steps, for counts after the dark is subtracted and before
anything scales them:

- :class:`RemoveBaseline` takes off the offset common to the whole detector
  (it moves by some counts between a scan and its dark), read from the pixels
  that get no light.
- :class:`SignalOnly` zeroes everything not distinguishable from noise. Zero
  there means "below what could be seen", not "no light": the step reports
  the ranges kept and the noise, so a floor can be given at every wavelength.

A :class:`~gsmath.Linearize` step belongs between them.

Which pixels are dark isn't told, but found (:func:`find_signal`): signal is
a run of pixels whose running mean stays above ``threshold`` x its noise and
reaches twice that somewhere; dark is what is left ``gap`` pixels away from
any signal. Runs, not single pixels: keeping each pixel that happens to be
high and zeroing the low ones would bias the tails upward. Several separate
lines each keep their run. A source that fills the detector leaves no dark
pixels: nothing is taken off it, and its noise is estimated from how much
neighbouring pixels differ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Step


_FLAT = 5.0
"""Dark pixels' running mean scatters by no more than this x their noise
(from neighbours' differences: low by a few x in data already smoothed)."""


@dataclass(frozen=True)
class SignalFound:
    baseline: float
    """Mean of the dark pixels (0 if there are too few)."""
    noise: float
    """One pixel's standard deviation."""
    floor: float
    """The running mean's threshold above the baseline: what can be seen."""
    signal: np.ndarray
    """Per pixel: part of a signal run."""
    dark_pixels: int
    """How many the baseline and noise came from (0: too few to use)."""

    @property
    def runs(self) -> list[tuple[int, int]]:
        """(first, last) pixel of each run of signal."""
        return _runs(self.signal)


def find_signal(values, *, threshold: float = 3.0, smooth: int = 7, gap: int = 25,
                min_dark: int = 40) -> SignalFound:
    """Where `values` (dark-subtracted counts) hold signal -- see the module."""
    v = np.asarray(values, dtype=float)
    smoothed = _running_mean(v, smooth)
    # Start from the lowest third of the running mean. Were all of it noise, that
    # third would average 1.09 sigma low and scatter by only 0.53 sigma: put back.
    # (With signal over the rest it starts too high, and comes down below.)
    dark = smoothed <= np.quantile(smoothed, 1 / 3)
    scatter = float(np.std(smoothed[dark])) / 0.529
    baseline = float(np.mean(smoothed[dark])) + 1.091 * scatter
    noise = _pixel_noise(v[dark])
    signal = np.zeros(v.shape, dtype=bool)
    for _ in range(20):
        signal = _signal(smoothed, baseline, threshold * scatter)
        found = ~_dilated(signal, gap)
        # Too few, or not flat: the dim part of a source that fills the detector.
        if found.sum() < min_dark or (_level(smoothed[found])[1]
                                      > _FLAT * max(_pixel_noise(v[found]), 1e-9)):
            noise = _pixel_noise(v)
            floor = threshold * noise / smooth ** 0.5
            return SignalFound(0.0, noise, floor, _signal(smoothed, 0.0, floor), 0)
        done = np.array_equal(found, dark)
        dark = found
        baseline, noise = _level(v[dark])
        # The running mean's own scatter: more than noise / sqrt(smooth) if
        # neighbours aren't independent (smoothed already, a fixed pattern).
        scatter = max(noise / smooth ** 0.5, _level(smoothed[dark])[1])
        if done:
            break
    return SignalFound(baseline, noise, threshold * scatter, signal, int(dark.sum()))


class _FindsSignal(Step):
    def __init__(self, threshold: float = 3.0, smooth: int = 7, gap: int = 25,
                 min_dark: int = 40, *, optional: bool = False):
        super().__init__(optional=optional)
        self.threshold, self.smooth = float(threshold), int(smooth)
        self.gap, self.min_dark = int(gap), int(min_dark)

    def arguments(self):
        return {"threshold": self.threshold, "smooth": self.smooth, "gap": self.gap,
                "min_dark": self.min_dark}

    parameters = arguments

    def find(self, data) -> SignalFound:
        return find_signal(data.values, **self.arguments())


class RemoveBaseline(_FindsSignal):
    """Subtract the mean of the pixels that get no light."""

    per_scan = True

    def apply(self, data, measurement):
        found = self.find(data)
        return _reported(data, np.asarray(data.values, dtype=float) - found.baseline,
                         {"baseline": found.baseline, "noise": found.noise,
                          "dark_pixels": found.dark_pixels})


class SignalOnly(_FindsSignal):
    """Zero every pixel outside the runs of signal."""

    def apply(self, data, measurement):
        found = self.find(data)
        wavelength = np.asarray(data.wavelength, dtype=float)
        return _reported(data, np.where(found.signal, np.asarray(data.values, dtype=float), 0.0),
                         {"noise": found.noise, "floor": found.floor,
                          "dark_pixels": found.dark_pixels,
                          "runs": [[i, j] for i, j in found.runs],
                          "ranges": [[float(wavelength[i]), float(wavelength[j])]
                                     for i, j in found.runs]})


def _reported(data, values, report):
    metadata = dict(getattr(data, "metadata", {}) or {})
    metadata["step_report"] = report
    return data.copy(values=values, metadata=metadata)


def _running_mean(v, window):
    kernel = np.ones(min(window, v.size))
    return np.convolve(v, kernel, "same") / np.convolve(np.ones(v.size), kernel, "same")


def _pixel_noise(v) -> float:
    """From the differences of neighbours, which a smooth spectrum barely adds to."""
    if v.size < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(np.diff(v))) / 2 ** 0.5)


def _level(v) -> tuple[float, float]:
    """(mean, standard deviation) without outliers past 4 robust sigmas."""
    middle = np.median(v)
    spread = 1.4826 * np.median(np.abs(v - middle))
    kept = v[np.abs(v - middle) <= 4 * spread] if spread > 0 else v
    return float(kept.mean()), float(kept.std())


def _signal(smoothed, baseline, floor):
    above = smoothed > baseline + floor
    out = np.zeros_like(above)
    for i, j in _runs(above):
        if smoothed[i:j + 1].max() > baseline + 2 * floor:
            out[i:j + 1] = True
    return out


def _runs(mask) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(int(i), int(j) - 1) for i, j in zip(edges[::2], edges[1::2])]


def _dilated(mask, pixels):
    kernel = np.ones(2 * pixels + 1)
    return np.convolve(mask.astype(float), kernel)[pixels:pixels + mask.size] > 0.5
