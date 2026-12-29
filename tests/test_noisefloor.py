import numpy as np
import pytest

from gsmath import (Calibration, ExposureSeries, Linearize, Measurement, PerExposure, RemoveBaseline,
                    Responsivity, SignalOnly, Spectrum, SubtractDark, find_signal)
from gsmath.units import Q_

W = np.linspace(900.0, 1720.0, 512)
RNG = np.random.default_rng(3)


def line(centre, height=20000.0, width=40.0):
    return height * np.exp(-0.5 * ((W - centre) / width) ** 2)


def noise(offset=0.0, sigma=15.0):
    return offset + RNG.normal(0, sigma, W.size)


def test_the_offset_and_noise_come_from_the_pixels_without_light():
    for offset in (-30.0, 0.0, 40.0):
        found = find_signal(line(1450) + noise(offset))
        assert found.baseline == pytest.approx(offset, abs=4)
        assert found.noise == pytest.approx(15, rel=0.2)
        (i, j), = found.runs  # one run, about where the line sinks into the noise
        assert 1290 < W[i] < 1350 and 1550 < W[j] < 1610


def test_two_lines_keep_a_run_each():
    assert len(find_signal(line(1050, width=20) + line(1550, 500) + noise()).runs) == 2


def test_noise_alone_has_no_signal():
    for _ in range(50):
        assert not find_signal(noise(12)).signal.any()


def test_a_source_filling_the_detector_has_nothing_taken_off():
    for source in (20000 + 5000 * np.sin(W / 200), np.linspace(1000, 40000, W.size), line(1300, width=400)):
        found = find_signal(source + noise())
        assert found.baseline == 0 and found.dark_pixels == 0 and found.signal.all()


def test_the_calibration_cannot_amplify_noise_into_signal(tmp_path):
    factor = 1 + 450 * np.exp(-(W - 900) / 15)  # hardly responds at the short end
    calibration = Calibration("test", [RemoveBaseline(), SignalOnly(),
                                       Responsivity(Spectrum(W, factor))])
    truth = line(1450)
    out = Measurement(raw=Spectrum(W, truth + noise(25))).process(calibration)
    v = np.asarray(out.values)
    assert np.all(v[W < 1200] == 0)
    assert np.trapezoid(v, W) == pytest.approx(np.trapezoid(truth * factor, W), rel=0.003)
    report = out.metadata["processing"]["reports"]
    assert report["RemoveBaseline"]["baseline"] == pytest.approx(25, abs=4)
    (low, high), = report["SignalOnly"]["ranges"]
    assert 1290 < low < 1350 and 1550 < high < 1610

    calibration.write(tmp_path / "c.gsmath")
    assert Calibration.read(tmp_path / "c.gsmath").fingerprint == calibration.fingerprint


def test_linearity_undoes_a_detector_reading_low_at_low_counts(tmp_path):
    counts, percent = [1000, 3000, 10000, 30000], [-2.0, -1.9, -0.5, 0.0]
    step = Linearize.from_deviation(counts, percent)
    raw = np.concatenate([[-10.0], np.geomspace(5, 65000, 400)])
    out = Measurement(raw=Spectrum(np.arange(1.0, 402.0), raw)).process(Calibration("c", [step]))
    expected = raw / (1 + np.interp(np.log(np.clip(raw, 1000, 30000)), np.log(counts), percent) / 100)
    assert np.asarray(out.values) == pytest.approx(expected, rel=1e-5)
    path = tmp_path / "c.gsmath"
    Calibration("c", [step]).write(path)
    assert Calibration.read(path).fingerprint == Calibration("c", [step]).fingerprint
    with pytest.raises(ValueError, match="ascending"):
        Linearize.from_deviation([10, 5], [0, 0])


def test_an_exposure_series_takes_each_scans_own_offset_off_and_sees_deeper():
    """The longer, clipped scan extends the tails; its offset isn't the short one's."""
    def scan(ms, offset):
        raw = np.minimum(800 + line(1450, 50000) * ms / 1000 + noise(offset), 65535)
        return Measurement(raw=Spectrum(W, raw), dark=Spectrum(W, np.full(W.size, 800.0)),
                           exposure=Q_(ms, "ms"))
    calibration = Calibration("c", [SubtractDark(), RemoveBaseline(), SignalOnly(), PerExposure()])
    short, long = scan(1000, -10), scan(8000, 35)
    one = short.process(calibration)
    both = ExposureSeries([short, long], saturation=59000, guard=3).process(calibration)
    assert np.asarray(both.values).max() == pytest.approx(50, rel=0.005)
    width = [np.ptp(W[np.asarray(s.values) > 0]) for s in (one, both)]
    assert width[1] > width[0] + 25
    assert both.metadata["processing"]["combined_after"] == "RemoveBaseline"
    assert np.trapezoid(both.values, W) == pytest.approx(np.trapezoid(line(1450, 50), W), rel=0.003)


def test_noise_already_smoothed_is_still_noise():
    from scipy.signal import savgol_filter
    found = [find_signal(savgol_filter(noise(), 11, 3)).signal.any() for _ in range(50)]
    assert sum(found) <= 1
