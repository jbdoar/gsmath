import json
import math
import sys

import numpy as np
import pytest

from gsmath import Spectrum
from gsmath.uncertainty import (Budget, Component, conformity, coverage_factor,
                                monte_carlo, probability_of_conformance, propagate)

WAVELENGTH = np.arange(380.0, 781.0, 5.0)


def planck(wavelength, temperature=2856.0):
    values = 1 / (wavelength ** 5 * (np.exp(1.4388e7 / (wavelength * temperature)) - 1))
    return values / values.max()


def illuminant_a():
    return Spectrum(WAVELENGTH, planck(WAVELENGTH), label="A", value_unit="W/m^2/nm")


# components
def test_a_quoted_figure_becomes_a_standard_uncertainty():
    assert Component("cert", 2.0, k=2).standard == pytest.approx(1.0)
    assert Component("res", math.sqrt(3), distribution="rectangular").standard == pytest.approx(1)
    assert Component("tri", math.sqrt(6), distribution="triangular").standard == pytest.approx(1)
    assert Component("cos", math.sqrt(2), distribution="arcsine").standard == pytest.approx(1)
    assert Component("pct", 0.5, unit="%").standard == pytest.approx(0.005)
    assert Component("ppm", 20, unit="ppm", sensitivity=3).contribution == pytest.approx(6e-5)


def test_a_component_refuses_what_makes_no_sense():
    with pytest.raises(ValueError, match="negative"):
        Component("x", -1)
    with pytest.raises(ValueError, match="half-width"):
        Component("x", 1, distribution="rectangular", k=2)
    with pytest.raises(ValueError, match="unknown distribution"):
        Component("x", 1, distribution="lognormal")
    with pytest.raises(ValueError, match="correlation"):
        Component("x", 1, correlation="some")


def test_type_a_from_readings():
    readings = [10.1, 9.9, 10.0, 10.2, 9.8]
    component = Component.type_a("repeatability", readings)
    assert component.type == "A" and component.dof == 4
    assert component.standard == pytest.approx(np.std(readings, ddof=1) / math.sqrt(5))
    relative = Component.type_a("repeatability", readings, relative=True)
    assert relative.standard == pytest.approx(component.standard / 10.0)


def test_type_a_from_spectra_is_per_wavelength_and_independent():
    rng = np.random.default_rng(3)
    spectra = [illuminant_a().copy(values=planck(WAVELENGTH) + rng.normal(0, 0.01,
                                                                          WAVELENGTH.size))
               for _ in range(8)]
    component = Component.type_a("noise", spectra)
    assert component.correlation == "none"
    assert component.standard.shape == WAVELENGTH.shape
    assert np.median(component.standard) == pytest.approx(0.01 / math.sqrt(8), rel=0.3)


# budgets
def scalar_budget():
    return Budget([
        Component("reference", 1.0, k=2, unit="%", relative=True),
        Component("resolution", 0.05, distribution="rectangular"),
        Component.type_a("repeatability", [100.2, 99.9, 100.1, 99.8, 100.0]),
    ], value=100.0, unit="cd/m^2", name="Luminance")


def test_a_budget_combines_by_root_sum_of_squares():
    budget = scalar_budget()
    expected = math.sqrt(0.5 ** 2 + (0.05 / math.sqrt(3)) ** 2
                         + (np.std([100.2, 99.9, 100.1, 99.8, 100.0], ddof=1)
                            / math.sqrt(5)) ** 2)
    assert budget.standard() == pytest.approx(expected)
    assert budget.standard(relative=True) == pytest.approx(expected / 100)
    assert sum(budget.shares().values()) == pytest.approx(1.0)


def test_welch_satterthwaite():
    budget = Budget([Component("a", 1.0, dof=4), Component("b", 1.0)])
    assert budget.dof() == pytest.approx(16.0)  # 2^2 / (1/4)
    assert budget.coverage_factor() == pytest.approx(2.1683, abs=1e-3)
    assert budget.expanded() == pytest.approx(2.1683 * math.sqrt(2), abs=1e-3)
    assert coverage_factor() == pytest.approx(2.0, abs=1e-3)


def test_correlations_between_components():
    a, b = Component("a", 1.0), Component("b", 1.0)
    assert Budget([a, b]).standard() == pytest.approx(math.sqrt(2))
    assert Budget([a, b], correlations={("a", "b"): 1}).standard() == pytest.approx(2)
    assert Budget([a, b], correlations={("a", "b"): -1}).standard() == pytest.approx(0)
    shares = Budget([a, b], correlations={("a", "b"): 0.5}).shares()
    assert shares["correlations"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="isn't a component"):
        Budget([a], correlations={("a", "c"): 0.5})


def test_relative_budgets_work_without_a_value_absolute_ones_too():
    relative = Budget([Component("a", 3, unit="%", relative=True),
                       Component("b", 4, unit="%", relative=True)])
    assert relative.standard() == pytest.approx(0.05)
    absolute = Budget([Component("a", 3), Component("b", 4)])
    assert absolute.standard() == pytest.approx(5)
    mixed = Budget([Component("a", 3, unit="%", relative=True), Component("b", 4)])
    with pytest.raises(ValueError, match="needs the result's value"):
        mixed.standard()
    assert mixed.with_value(100).standard() == pytest.approx(5)


def test_the_spreadsheet_view():
    budget = scalar_budget()
    table = budget.table()
    assert list(table["component"]) == ["reference", "resolution", "repeatability"]
    assert table.loc[1, "divisor"] == pytest.approx(math.sqrt(3))
    assert table.loc[0, "contribution"] == pytest.approx(0.5)
    report = budget.report()
    assert "combined standard uncertainty" in report and "cd/m^2" in report
    assert "rectangular" in report


# spectral budgets
def test_a_spectral_budget_needs_correlations_said():
    with pytest.raises(ValueError, match="correlated across wavelength"):
        Budget([Component("lamp", 1, unit="%", relative=True)], value=illuminant_a())


def test_correlation_across_wavelength_decides_a_sums_uncertainty():
    n = WAVELENGTH.size
    full = Budget([Component("offset", 0.01, correlation="full")], value=illuminant_a())
    none = Budget([Component("offset", 0.01, correlation="none")], value=illuminant_a())
    total = np.ones(n)
    for budget, expected in ((full, 0.01 * n), (none, 0.01 * math.sqrt(n))):
        assert np.allclose(budget.standard(), 0.01)
        assert math.sqrt(total @ budget.covariance() @ total) == pytest.approx(expected)
        result = propagate(lambda s: float(np.sum(s.values)), budget)
        assert result.standard == pytest.approx(expected)
        assert result.single and len(result) == 1


def test_a_correlation_length_is_in_between():
    budget = Budget([Component("drift", 0.01, correlation=50.0)], value=illuminant_a())
    correlation = budget.correlation()
    assert correlation[0, 0] == pytest.approx(1)
    assert correlation[0, 10] == pytest.approx(math.exp(-50 / 50))
    assert np.linalg.eigvalsh(budget.covariance()).min() > -1e-15


def test_a_component_on_its_own_wavelengths_is_interpolated():
    certificate = Component("lamp", [1.0, 0.6, 0.8], k=2, unit="%", relative=True,
                            correlation="full", wavelength=[350, 550, 800])
    budget = Budget([certificate], value=illuminant_a())
    assert budget.contributions(relative=True)["lamp"][WAVELENGTH == 550][0] == pytest.approx(
        0.003)
    narrow = Component("lamp", [1.0, 0.6], k=2, correlation="full", wavelength=[400, 700])
    with pytest.raises(ValueError, match="known from 400 to 700"):
        Budget([narrow], value=illuminant_a())


def test_at_one_wavelength():
    budget = Budget([Component("lamp", 1.0, k=2, unit="%", relative=True, correlation="full"),
                     Component("noise", np.linspace(0.001, 0.002, WAVELENGTH.size),
                               correlation="none")],
                    value=illuminant_a())
    one = budget.at(555)
    assert one.scalar
    assert one.standard() == pytest.approx(budget.standard()[WAVELENGTH == 555][0])
    assert "lamp" in one.report()


def test_a_wavelength_shift_matters_where_the_spectrum_is_steep():
    peak = Spectrum(WAVELENGTH, np.exp(-0.5 * ((WAVELENGTH - 550) / 10) ** 2))
    budget = Budget([Component.wavelength_shift(peak, 0.5)], value=peak)
    u = budget.standard()
    assert u[WAVELENGTH == 550][0] == pytest.approx(0, abs=1e-6)
    assert u[WAVELENGTH == 540][0] > 0.02


def test_budgets_add_and_drop_components():
    calibration = Budget([Component("lamp", 1, unit="%", relative=True)])
    measurement = Budget([Component("noise", 0.5)], value=100.0)
    both = calibration + measurement
    assert [c.name for c in both] == ["lamp", "noise"]
    assert both.standard() == pytest.approx(math.sqrt(1 + 0.25))
    assert both.without("lamp").standard() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="different names"):
        both + measurement


def test_budgets_are_plain_data(tmp_path):
    budget = Budget([Component("lamp", [1.0, 0.8], k=2, unit="%", relative=True,
                               correlation=40.0, wavelength=[380, 780], source="cert 1"),
                     Component("noise", 0.002, correlation="none", dof=9, type="A")],
                    value=illuminant_a(), correlations={("lamp", "noise"): 0.0})
    data = budget.to_dict(include_value=False)
    json.dumps(data)
    again = Budget.from_dict(data, value=illuminant_a())
    assert np.allclose(again.standard(), budget.standard())
    path = budget.write(tmp_path / "budget.json")
    assert np.allclose(Budget.read(path).standard(), budget.standard())


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib")
def test_a_budget_from_toml(tmp_path):
    path = tmp_path / "luminance.toml"
    path.write_text("""
unit = "cd/m^2"

[[components]]
name = "reference"
value = 1.0
k = 2
unit = "%"
relative = true
source = "certificate 2026-123"

[[components]]
name = "resolution"
value = 0.05
distribution = "rectangular"

[[correlations]]
between = ["reference", "resolution"]
r = 0.0
""", encoding="utf-8")
    budget = Budget.read(path, value=100.0)
    assert budget.name == "luminance"
    assert budget.standard() == pytest.approx(math.sqrt(0.25 + 0.05 ** 2 / 3))
    assert budget["reference"].source == "certificate 2026-123"


# propagation
def test_a_linear_function_propagates_exactly():
    x = Budget([Component("ux", 0.1)], value=1.0)
    y = Budget([Component("uy", 0.2)], value=2.0)
    result = propagate(lambda a, b: 2 * a + 3 * b, x, y)
    assert result.value == pytest.approx(8.0)
    assert result.standard == pytest.approx(math.hypot(0.2, 0.6))
    table = result.table()
    assert table.loc[0, "source"] == "uy" and table["share"].sum() == pytest.approx(1.0)


def test_a_shared_source_cancels_in_a_ratio():
    lamp = Component("lamp", 1, unit="%", relative=True, correlation="full")
    measured = Budget([lamp, Component("noise m", 0.001, correlation="none")],
                      value=illuminant_a())
    reference = Budget([lamp, Component("noise r", 0.001, correlation="none")],
                       value=illuminant_a())

    def ratio(m, r):
        return float(np.sum(m.values) / np.sum(r.values))

    gum = propagate(ratio, measured, reference)
    assert gum.contributions["lamp"][0] == pytest.approx(0, abs=1e-14)
    mc = monte_carlo(ratio, measured, reference, trials=2000, seed=1)
    assert mc.standard == pytest.approx(gum.standard, rel=0.1)
    alone = propagate(lambda m: float(np.sum(m.values)), measured)
    assert alone.contributions["lamp"][0] > 0


def test_chromaticity_feels_spectral_noise_but_not_a_flat_scale():
    scale = Budget([Component("scale", 2, unit="%", relative=True, correlation="full")],
                   value=illuminant_a())
    noise = Budget([Component("noise", 2, unit="%", relative=True, correlation="none")],
                   value=illuminant_a())

    def xy(s):
        return dict(zip("xy", s.color().xy))

    assert propagate(xy, scale)["x"].standard == pytest.approx(0, abs=1e-9)
    gum = propagate(xy, noise)
    mc = monte_carlo(xy, noise, trials=1500, seed=2)
    assert gum.outputs == ("x", "y") == mc.outputs
    assert gum["x"].standard > 1e-4
    assert mc["x"].standard == pytest.approx(gum["x"].standard, rel=0.1)
    assert gum["x"].value == pytest.approx(0.4476, abs=5e-4)


def test_a_vectorized_function_gives_the_same_answer():
    budget = Budget([Component("noise", 0.01, correlation="none")], value=illuminant_a())
    one = propagate(lambda s: float(np.sum(s.values ** 2)), budget)
    many = propagate(lambda v: np.sum(v ** 2, axis=1), budget, vectorized=True)
    assert many.standard == pytest.approx(one.standard, rel=1e-6)


def test_monte_carlo_sees_what_linearisation_misses():
    # y = x^2, x ~ N(1, 0.1): mean 1.01, u = sqrt(4 * 0.01 + 2 * 1e-4) = 0.2005
    x = Budget([Component("ux", 0.1)], value=1.0)
    gum = propagate(lambda a: a ** 2, x)
    mc = monte_carlo(lambda a: a ** 2, x, trials=200_000, seed=4, vectorized=True)
    assert gum.standard == pytest.approx(0.2, rel=1e-6)
    assert mc.value == pytest.approx(1.01, abs=2e-3)
    assert mc.standard == pytest.approx(0.2005, rel=0.01)
    low, high = mc.interval(0.95, shortest=True)
    assert high - low < (lambda i: i[1] - i[0])(mc.interval(0.95)) + 1e-9


@pytest.mark.parametrize("distribution, half_width, bound", [
    ("normal", 1.0, 3.92),  # JCGM 101 9.2.2: [-3.92, 3.92]
    ("rectangular", math.sqrt(3), 3.88),  # JCGM 101 9.2.3: [-3.88, 3.88]
])
def test_jcgm_101_additive_model(distribution, half_width, bound):
    budgets = [Budget([Component(f"x{i}", half_width, distribution=distribution)], value=0.0)
               for i in range(4)]
    result = monte_carlo(lambda *x: sum(x), *budgets, trials=200_000, seed=5,
                         vectorized=True)
    assert result.standard == pytest.approx(2.0, rel=0.01)
    low, high = result.interval(0.95)
    assert -low == pytest.approx(bound, abs=0.03) and high == pytest.approx(bound, abs=0.03)
    gum = propagate(lambda *x: sum(x), *budgets)
    assert gum.interval(0.95)[1] == pytest.approx(3.92, abs=0.005)


def test_drawn_samples_keep_their_distribution_and_correlation():
    budget = Budget([Component("a", 1.0, distribution="rectangular"),
                     Component("b", 1.0, distribution="rectangular")], value=0.0,
                    correlations={("a", "b"): 0.5})
    samples = budget.samples(100_000, seed=6)
    assert np.abs(samples).max() <= 2.0
    assert samples.std() == pytest.approx(budget.standard(), rel=0.02)
    spectral = Budget([Component("drift", 0.01, correlation=50.0)], value=illuminant_a())
    draws = spectral.samples(20_000, seed=7) - illuminant_a().values
    measured = np.corrcoef(draws[:, 0], draws[:, 10])[0, 1]
    assert measured == pytest.approx(math.exp(-1), abs=0.03)


def test_monte_carlo_is_repeatable_with_a_seed():
    budget = Budget([Component("a", 1.0)], value=0.0)
    first = monte_carlo(lambda a: a, budget, trials=1000, seed=9)
    again = monte_carlo(lambda a: a, budget, trials=1000, seed=9)
    assert first.value == again.value
    summary = monte_carlo(lambda a: a, budget, trials=1000, seed=9, keep_samples=False)
    assert summary.samples is None and summary.interval() == first.interval()
    assert json.dumps(first.to_dict())


# decisions
def test_decision_rules():
    # u = 0.1, U = 0.2; limits 0 to 10
    assert conformity(9.9, 0.1, maximum=10).outcome == "pass"
    assert conformity(9.9, 0.1, maximum=10, rule="guarded").outcome == "fail"
    assert conformity(9.7, 0.1, maximum=10, rule="guarded").outcome == "pass"
    assert conformity(9.9, 0.1, maximum=10, rule="non-binary").outcome == "conditional pass"
    assert conformity(10.1, 0.1, maximum=10, rule="non-binary").outcome == "conditional fail"
    assert conformity(10.3, 0.1, maximum=10, rule="non-binary").outcome == "fail"
    assert conformity(5, 0.1, minimum=0, maximum=10, rule="non-binary").passed
    assert conformity(9.9, 0.1, maximum=10, rule="guarded", guard=0.05).outcome == "pass"
    with pytest.raises(ValueError, match="minimum, a maximum"):
        conformity(1, 0.1)


def test_probability_of_conformance():
    assert probability_of_conformance(10, 0.1, maximum=10) == pytest.approx(0.5)
    assert probability_of_conformance(9.8, 0.1, maximum=10) == pytest.approx(0.97725, abs=1e-4)
    assert probability_of_conformance(5, 0, minimum=0, maximum=10) == 1.0
    decision = conformity(9.8, 0.1, maximum=10)
    assert "97.7 %" in str(decision)


def test_an_estimate_decides_with_its_own_degrees_of_freedom():
    budget = Budget([Component.type_a("repeat", [1.0, 1.2, 0.9, 1.1])], value=1.05)
    result = propagate(lambda x: x, budget)
    estimate = result[0]
    assert estimate.dof == pytest.approx(3)
    decision = estimate.conformity(maximum=1.2, rule="guarded")
    assert decision.expanded == pytest.approx(coverage_factor(3) * estimate.standard)
