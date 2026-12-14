"""Budgets carried through calibration steps."""
import numpy as np
import pytest

from gsmath import (Calibration, Despike, Image, Measurement, PerExposure, Responsivity,
                    Spectrum, StrayLight, SubtractDark, units)
from gsmath.calibration import Step
from gsmath.straylight import StrayLightCorrection
from gsmath.uncertainty import Budget, Component, propagate

WAVELENGTH = np.arange(380.0, 781.0, 10.0)
N = WAVELENGTH.size
EXPOSURE_MS = 100.0


def spectrum(values, unit="count"):
    return Spectrum(WAVELENGTH, values, value_unit=unit)


def raw_values():
    return 1000 + 20000 * np.exp(-((WAVELENGTH - 550) / 60) ** 2)


DARK = np.full(N, 1000.0)
RESPONSIVITY = np.linspace(1e-3, 3e-3, N)


def raw_budget():
    return Budget([Component("raw noise", np.full(N, 10.0), correlation="none", dof=9,
                             type="A"),
                   Component("gain drift", 0.2, unit="%", relative=True, correlation="full")])


def dark_budget():
    return Budget([Component("dark noise", 5.0, correlation="none")])


def responsivity_budget():
    return Budget([Component("lamp", [1.0, 0.8, 1.2], k=2, unit="%", relative=True,
                             correlation=50.0, wavelength=[350, 550, 800]),
                   Component("transfer", 2e-6, correlation="none")],
                  wavelength=WAVELENGTH)


def measurement(**changes):
    arguments = dict(raw=spectrum(raw_values()), dark=spectrum(DARK),
                     exposure=units.Q_(EXPOSURE_MS, "ms"), uncertainty=raw_budget(),
                     dark_uncertainty=dark_budget())
    arguments.update(changes)
    return Measurement(**arguments)


def calibration(**changes):
    responsivity = spectrum(RESPONSIVITY, "W/m^2/nm/(count/ms)")
    exposure = changes.pop("exposure", Component("exposure", 0.1, unit="%", relative=True))
    return Calibration("radiance", [
        SubtractDark(),
        PerExposure(uncertainty=exposure),
        Responsivity(responsivity, uncertainty=responsivity_budget()),
    ])


def test_the_result_carries_every_component():
    result = measurement().process(calibration())
    budget = result.uncertainty()
    assert [c.name for c in budget] == ["raw noise", "gain drift", "dark noise", "exposure",
                                        "lamp", "transfer"]
    assert result.metadata["processing"]["uncertainty"] == {"components": 6}
    contributions = budget.contributions(relative=False)
    gain = RESPONSIVITY / EXPOSURE_MS
    assert np.allclose(contributions["raw noise"], 10 * gain)
    assert np.allclose(contributions["dark noise"], -5 * gain)
    assert np.allclose(contributions["gain drift"], 0.002 * raw_values() * gain)
    assert np.allclose(budget.contributions(relative=True)["exposure"], 0.001)
    assert np.allclose(contributions["transfer"], 2e-6 * (raw_values() - DARK) / EXPOSURE_MS)


def test_it_agrees_with_the_gum_through_the_whole_equation():
    """The carried budget equals propagating the raw data's, the dark's, the
    exposure's and the responsivity's budgets through y = (raw - dark) / t * R."""
    result = measurement().process(calibration())
    carried = result.uncertainty()

    raw = raw_budget().with_value(spectrum(raw_values()))
    dark = dark_budget().with_value(spectrum(DARK))
    exposure = Budget([Component("exposure", 0.1, unit="%", relative=True)],
                      value=EXPOSURE_MS)
    responsivity = responsivity_budget().with_value(spectrum(RESPONSIVITY))

    def equation(r, d, t, k):
        return (r - d) / t[:, None] * k

    gum = propagate(equation, raw, dark, exposure, responsivity, vectorized=True)
    assert np.allclose(carried.standard(), gum.standard, rtol=1e-6)
    assert np.allclose(carried.covariance(), gum.covariance, rtol=1e-6,
                       atol=1e-12 * gum.covariance.max())


def test_a_stray_light_matrix_carries_the_variance():
    rng = np.random.default_rng(0)
    matrix = np.eye(N) + rng.uniform(0, 0.002, (N, N))
    correction = StrayLightCorrection(WAVELENGTH, matrix)
    m = measurement(dark=None, dark_uncertainty=None)
    result = m.process(Calibration("stray", [StrayLight(correction)]))
    carried = result.uncertainty().contributions(relative=False)
    noise = np.full(N, 10.0)
    drift = 0.002 * raw_values()
    assert np.allclose(carried["raw noise"], np.sqrt(matrix ** 2 @ noise ** 2))
    assert np.allclose(carried["gain drift"], matrix @ drift)
    gum = propagate(lambda r: matrix @ r.values, raw_budget().with_value(spectrum(raw_values())))
    assert np.allclose(result.uncertainty().standard(), gum.standard, rtol=1e-9)


def test_chromaticity_straight_from_a_processed_spectrum():
    result = measurement().process(calibration())
    xy = propagate(lambda s: dict(zip("xy", s.color().xy)), result.uncertainty())
    assert 0 < xy["x"].standard < 0.01


def test_without_budgets_nothing_changes():
    m = measurement(uncertainty=None, dark_uncertainty=None)
    plain = Calibration("radiance", [SubtractDark(), PerExposure(),
                                     Responsivity(spectrum(RESPONSIVITY))])
    result = m.process(plain)
    assert "uncertainty" not in result.metadata
    assert "uncertainty" not in result.metadata["processing"]
    assert result.uncertainty() is None
    assert plain.steps[1].arguments() == {} and set(plain.steps[2].arguments()) == {
        "responsivity"}


def test_a_step_that_cant_carry_a_budget_ends_it():
    class Square(Step):
        def apply(self, data, measurement):
            return data * data

    result = measurement().process(Calibration("odd", [SubtractDark(), Square()]))
    assert result.uncertainty() is None
    assert result.metadata["processing"]["uncertainty"] == {"stopped at": "Square"}


def test_despiking_carries_it_approximately():
    result = measurement().process(Calibration("clean", [SubtractDark(), Despike()]))
    assert result.metadata["processing"]["uncertainty"]["approximate"] == ["Despike"]
    assert result.uncertainty() is not None


def test_a_changed_spectrum_refuses_its_old_budget():
    result = measurement().process(calibration())
    with pytest.raises(ValueError, match="changed after its budget"):
        (result * 2).uncertainty()
    with pytest.raises(ValueError, match="changed after its budget"):
        Budget.of(result.trim(400, 700))


def test_components_named_alike_are_refused():
    m = measurement(dark_uncertainty=Budget([Component("raw noise", 5.0,
                                                       correlation="none")]))
    with pytest.raises(ValueError, match="different names: raw noise"):
        m.process(calibration())


def test_images_are_not_carried_yet():
    image = Image(np.ones((4, 5)))
    m = Measurement(image, uncertainty=[Component("noise", 0.1)])
    with pytest.raises(ValueError, match="spectra"):
        m.process(Calibration("x", [Responsivity(2.0)]))


def test_budgets_are_saved_with_measurements_calibrations_and_results(tmp_path):
    m = measurement()
    m.write(tmp_path / "m.gsmath")
    again = Measurement.read(tmp_path / "m.gsmath")
    assert [c.name for c in again.uncertainty] == ["raw noise", "gain drift"]
    assert again.dark_uncertainty["dark noise"].value == 5.0

    cal = calibration()
    cal.write(tmp_path / "c.gsmath")
    cal_again = Calibration.read(tmp_path / "c.gsmath")
    assert cal_again.fingerprint == cal.fingerprint
    assert cal_again.steps[2].uncertainty["lamp"].k == 2

    result = again.process(cal_again)
    result.write(tmp_path / "r.gsmath")
    stored = Spectrum.read(tmp_path / "r.gsmath")
    assert np.allclose(stored.uncertainty().standard(),
                       m.process(cal).uncertainty().standard())


def test_a_budget_changes_the_calibrations_fingerprint():
    with_budget = calibration()
    other = calibration(exposure=Component("exposure", 0.2, unit="%", relative=True))
    assert with_budget.fingerprint != other.fingerprint
