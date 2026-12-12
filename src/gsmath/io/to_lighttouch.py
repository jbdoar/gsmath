"""Writer for Gamma Scientific LightTouch amplitude-calibration files."""

from pathlib import Path

import numpy as np


def to_lighttouch(
    spectrum,
    path,
    *,
    integration_time_ms=0.0,
    name="LightTouch Amplitude Cal (1500 nm,0 ms,0 ms)",
    quantity="radiance",
):
    """Write a wavelength/value spectrum as a LightTouch amplitude ``.cal``.

    LightTouch amplitude calibration files store calibration factors as the
    two spectral columns. Units are identified by the file header rather than
    by per-column unit metadata in this legacy format: ``quantity`` is
    ``'radiance'`` (µW/cm²/sr, the default) or ``'irradiance'`` (µW/cm²).

    The file is written as LightTouch itself writes it: Windows-1252 text
    (so the header's ``µ`` and ``²`` are single bytes) with CRLF line endings.
    """
    headers = {"radiance": "Radiance (µW/cm²/sr)", "irradiance": "Irradiance (µW/cm²)"}
    if quantity not in headers:
        raise ValueError("quantity must be 'radiance' or 'irradiance'")
    path = Path(path)
    wavelength = np.asarray(spectrum.wavelength, dtype=float)
    values = np.asarray(spectrum.values, dtype=float)
    if (wavelength.ndim != 1 or values.shape != wavelength.shape or
            len(wavelength) < 2 or not np.all(np.isfinite(wavelength)) or
            not np.all(np.diff(wavelength) > 0)):
        raise ValueError("LightTouch output requires matching, finite, increasing spectral arrays")
    if not np.isfinite(integration_time_ms) or integration_time_ms < 0:
        raise ValueError("integration_time_ms must be finite and nonnegative")
    if not np.all(np.isfinite(values)):
        raise ValueError("LightTouch amplitude calibration values must be finite")

    first, last = _grid_bounds(spectrum, wavelength)

    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\r\n" turns every "\n" written below into CRLF.
    with path.open("w", encoding="cp1252", newline="\r\n") as stream:
        stream.write("2.0 [Gamma Scientific Spectral File]\n")
        stream.write(f"{name}\n")
        stream.write(f"{headers[quantity]}  \n")
        # LightTouch's reader locates data after 4 + this count + 3 lines.
        stream.write("1\n")
        stream.write(f"{integration_time_ms:.8g} [Integration Time ms]\n")
        stream.write(f"{first}\n")
        stream.write(f"{len(wavelength)}\n")
        stream.write(f"{last}\n")
        for wl, value in zip(wavelength, values):
            stream.write(f"{wl:.6f}, {value:.8e}\n")
    return path


def _grid_bounds(spectrum, wavelength):
    """First/last wavelength header lines.

    LightTouch writes these with more digits than the data column holds. When
    the spectrum was read from a LightTouch file on this same grid, reuse its
    header lines so a read -> write round trip keeps them exactly.
    """
    header = (spectrum.metadata or {}).get("header") or []
    if len(header) >= 3:
        first, count, last = (line.strip() for line in header[-3:])
        try:
            same_grid = (int(count) == len(wavelength)
                         and abs(float(first) - wavelength[0]) < 5e-7
                         and abs(float(last) - wavelength[-1]) < 5e-7)
        except ValueError:
            same_grid = False
        if same_grid:
            return first, last
    return f"{wavelength[0]:.8f}", f"{wavelength[-1]:.8f}"
