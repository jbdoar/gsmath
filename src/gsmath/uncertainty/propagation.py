"""Propagating budgets through a calculation: the GUM's law of propagation
of uncertainty, and Monte Carlo (GUM Supplement 1).

Both take a function and one budget per argument (each budget with its
value -- a number, an array or a spectrum), and return a
:class:`Propagation`::

    budget = Budget([...], value=spectrum)
    gum = propagate(lambda s: s.color().xy, budget)
    mc = monte_carlo(lambda s: s.color().xy, budget, trials=20_000, seed=1)
    gum[0].standard, mc[0].interval()

The function gets what the budget's value was -- a spectrum gets a spectrum
-- and returns a number, a sequence of numbers or a mapping of named
numbers (quantities are taken in their own units).

Components with the same name in several budgets are one source: one draw
per trial, fully correlated in the GUM. That is how a standard lamp behind
both a measurement and its reference cancels in their ratio.

The GUM linearises the function at the values (its Jacobian is taken
numerically, with steps a small fraction of each input's uncertainty). Monte
Carlo makes no such approximation, and shows when the GUM's is poor: for a
strongly nonlinear result (CCT, a ratio of small numbers), or where
non-normal components dominate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Mapping

import numpy as np

from ._sources import Sources
from .budget import COVERAGE, Budget, coverage_factor


# inputs and outputs
def _check(budgets):
    if not budgets:
        raise ValueError("give a budget for each of the function's arguments")
    for budget in budgets:
        if not isinstance(budget, Budget):
            raise TypeError("each argument's uncertainty is a Budget")
        if budget.value is None:
            raise ValueError(f"{budget.name or 'a budget'} needs its value: "
                             "Budget(..., value=...)")


def _correlations(budgets):
    merged = {}
    for budget in budgets:
        for pair, r in budget.correlations.items():
            if pair in merged and merged[pair] != r:
                raise ValueError(f"{pair[0]} and {pair[1]} are given two different "
                                 "correlations")
            merged[pair] = r
    return merged


def _sources(budgets):
    return Sources([(b.components, b.contributions(False), b.points, b.wavelength)
                    for b in budgets], _correlations(budgets))


def _nominal(budget):
    return np.array(np.broadcast_to(budget.value, (budget.points,)), dtype=float)


def _argument(budget, array):
    """What the function gets: a spectrum for a spectrum, and so on."""
    if budget.spectrum is not None:
        return budget.spectrum.copy(values=np.array(array, dtype=float))
    if budget.scalar:
        return float(array[0])
    return np.array(array, dtype=float)


def _number(value):
    return float(getattr(value, "magnitude", value))


def _flatten(result):
    """``(names, values, single)`` from what the function returned."""
    if isinstance(result, Mapping):
        names = tuple(result)
        return names, np.array([_number(result[n]) for n in names]), False
    magnitude = getattr(result, "magnitude", result)
    values = np.asarray(magnitude, dtype=float)
    if values.ndim == 0:
        return (0,), values.reshape(1), True
    values = values.ravel()
    return tuple(range(values.size)), values, False


def _flatten_many(result, trials):
    """Like :func:`_flatten`, for a vectorized function's ``trials`` results."""
    if isinstance(result, Mapping):
        names = tuple(result)
        columns = [np.broadcast_to(np.asarray(getattr(result[n], "magnitude", result[n]),
                                              dtype=float), (trials,)) for n in names]
        return names, np.stack(columns, axis=1), False
    values = np.asarray(getattr(result, "magnitude", result), dtype=float)
    if values.ndim == 1 and values.shape[0] == trials:
        return (0,), values[:, None], True
    if values.ndim == 2 and values.shape[0] == trials:
        return tuple(range(values.shape[1])), values, False
    raise ValueError("a vectorized function returns one value per trial, (trials, outputs) "
                     "or a mapping of those")


def _vector_arguments(budgets, arrays):
    """A vectorized function's arguments: ``(trials,)`` for a number,
    ``(trials, points)`` otherwise."""
    return [array[:, 0] if budget.scalar else array for budget, array in zip(budgets, arrays)]


def _at_values(function, budgets, nominal, vectorized):
    """``(names, values, single)`` of the function at the budgets' values."""
    if not vectorized:
        return _flatten(function(*[_argument(b, x) for b, x in zip(budgets, nominal)]))
    arrays = [x[None, :] for x in nominal]
    names, values, single = _flatten_many(function(*_vector_arguments(budgets, arrays)), 1)
    return names, values[0], single


# GUM
def propagate(function, *budgets, vectorized=False, step=1e-3):
    """The GUM's law of propagation of uncertainty: the function's
    Jacobian at the budgets' values, with every source's contribution and
    the correlations, across wavelength too.

    ``vectorized`` functions take arrays with a leading trial axis (numbers
    as ``(trials,)``, spectra as ``(trials, wavelengths)``) and return one
    result per trial; the Jacobian then takes one call per input. ``step``
    is the derivative's step, as a fraction of each value's standard
    uncertainty.
    """
    _check(budgets)
    nominal = [_nominal(b) for b in budgets]
    names, estimate, single = _at_values(function, budgets, nominal, vectorized)
    jacobians = []
    for index, budget in enumerate(budgets):
        u = np.broadcast_to(np.asarray(budget.standard(False), dtype=float), (budget.points,))
        h = step * u
        columns = np.flatnonzero(h > 0)
        jacobian = np.zeros((estimate.size, budget.points))
        if columns.size:
            if vectorized:
                count = 2 * columns.size
                arrays = [np.repeat(x[None, :], count, axis=0) for x in nominal]
                rows = np.arange(columns.size)
                arrays[index][rows, columns] += h[columns]
                arrays[index][rows + columns.size, columns] -= h[columns]
                result = function(*_vector_arguments(budgets, arrays))
                got, values, _ = _flatten_many(result, count)
                if got != names:
                    raise ValueError("the function's outputs changed between calls")
                jacobian[:, columns] = ((values[:columns.size] - values[columns.size:])
                                        / (2 * h[columns])[:, None]).T
            else:
                for column in columns:
                    values = []
                    for sign in (1, -1):
                        arrays = list(nominal)
                        moved = nominal[index].copy()
                        moved[column] += sign * h[column]
                        arrays[index] = moved
                        got, value, _ = _flatten(function(*[_argument(b, x) for b, x
                                                            in zip(budgets, arrays)]))
                        if got != names:
                            raise ValueError("the function's outputs changed between calls")
                        values.append(value)
                    jacobian[:, column] = (values[0] - values[1]) / (2 * h[column])
        jacobians.append(jacobian)
    sources = _sources(budgets)
    covariance, variances = sources.covariance_through(jacobians)
    dof = sources.dof(variances, np.diag(covariance))
    return Propagation(names, estimate, covariance, dof, "GUM", single,
                       contributions=variances, nominal=estimate)


# Monte Carlo
def monte_carlo(function, *budgets, trials=10_000, seed=None, vectorized=False,
                chunk=2_000, keep_samples=True):
    """Monte Carlo propagation (GUM Supplement 1): draw every source --
    in its own distribution, with its correlations across wavelength and
    with other sources -- evaluate the function on each draw, and summarise.

    ``trials``: more for steadier intervals (GUM S1 suggests 10^6 for two
    significant digits of a 95 % interval; 10^4 is plenty for a standard
    uncertainty). ``seed`` makes a run repeatable. ``vectorized`` as for
    :func:`propagate`: much faster when the function allows it.
    """
    _check(budgets)
    if trials < 2:
        raise ValueError("Monte Carlo needs at least two trials")
    rng = np.random.default_rng(seed)
    sources = _sources(budgets)
    nominal = [_nominal(b) for b in budgets]
    names, at_values, single = _at_values(function, budgets, nominal, vectorized)
    results = np.empty((trials, at_values.size))
    done = 0
    while done < trials:
        size = min(chunk, trials - done)
        arrays = sources.sample(nominal, size, rng)
        if vectorized:
            got, values, _ = _flatten_many(function(*_vector_arguments(budgets, arrays)), size)
            if got != names:
                raise ValueError("the function's outputs changed between calls")
            results[done:done + size] = values
        else:
            for i in range(size):
                got, values, _ = _flatten(function(*[_argument(b, a[i])
                                                     for b, a in zip(budgets, arrays)]))
                if got != names:
                    raise ValueError("the function's outputs changed between calls")
                results[done + i] = values
        done += size
    estimate = results.mean(axis=0)
    covariance = np.atleast_2d(np.cov(results, rowvar=False))
    return Propagation(names, estimate, covariance, np.full(estimate.size, np.inf),
                       "Monte Carlo", single, samples=results if keep_samples else None,
                       nominal=at_values, trials=trials,
                       stored_intervals=None if keep_samples else _intervals(results))


def _intervals(samples, coverage=COVERAGE):
    low, high = np.percentile(samples, [50 * (1 - coverage), 50 * (1 + coverage)], axis=0)
    return {coverage: (low, high)}


def _shortest(samples, coverage):
    ordered = np.sort(samples, axis=0)
    n = ordered.shape[0]
    width = max(1, int(math.ceil(coverage * n)))
    spans = ordered[width - 1:] - ordered[:n - width + 1]
    start = np.argmin(spans, axis=0)
    columns = np.arange(ordered.shape[1])
    return ordered[start, columns], ordered[start + width - 1, columns]


# results
@dataclass(frozen=True)
class Estimate:
    """One output's estimate and uncertainty."""
    name: object
    value: float
    standard: float
    dof: float
    low: float
    high: float
    coverage: float
    method: str

    @property
    def expanded(self):
        """Half the coverage interval's width (``k u`` for the GUM)."""
        return (self.high - self.low) / 2

    def conformity(self, *, minimum=None, maximum=None, rule="simple"):
        """Whether the estimate meets limits, given its uncertainty; see
        :func:`gsmath.uncertainty.conformity`."""
        from .decision import conformity
        return conformity(self.value, self.standard, minimum=minimum, maximum=maximum,
                          rule=rule, coverage=self.coverage, dof=self.dof)

    def __str__(self):
        return (f"{self.name}: {self.value:.6g} ± {self.expanded:.3g} "
                f"(u = {self.standard:.3g}, p = {self.coverage:g}, {self.method})")


@dataclass(frozen=True, eq=False)
class Propagation:
    """A propagated result: estimates, standard uncertainties and covariance
    of every output, by the GUM or Monte Carlo."""
    outputs: tuple
    """Output names: the mapping's keys, or positions."""
    estimates: np.ndarray
    covariance: np.ndarray
    dof: np.ndarray
    method: str
    single: bool
    """True if the function returned one number."""
    contributions: dict = field(default_factory=dict)
    """GUM: each source's variance contribution to every output."""
    samples: np.ndarray | None = None
    """Monte Carlo: every trial's outputs, ``(trials, outputs)``."""
    nominal: np.ndarray | None = None
    """The function at the values themselves."""
    trials: int | None = None
    stored_intervals: dict | None = None

    @property
    def standard(self):
        """Standard uncertainties (one number if the function returned one)."""
        standard = np.sqrt(np.clip(np.diag(self.covariance), 0, None))
        return float(standard[0]) if self.single else standard

    @property
    def value(self):
        """The estimates (one number if the function returned one). Monte
        Carlo's is the mean of the trials."""
        return float(self.estimates[0]) if self.single else self.estimates

    def correlation(self):
        """The correlation between the outputs (of x and y, say)."""
        sd = np.sqrt(np.clip(np.diag(self.covariance), 0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.outer(sd, sd) > 0, self.covariance / np.outer(sd, sd), 0.0)

    def interval(self, coverage=COVERAGE, *, shortest=False):
        """The coverage interval ``(low, high)``: ``y ± k u`` (k from the
        effective degrees of freedom) for the GUM; the trials' central
        percentiles -- or the ``shortest`` interval -- for Monte Carlo."""
        if self.method == "GUM":
            half = np.asarray(coverage_factor(self.dof, coverage)) * np.sqrt(
                np.clip(np.diag(self.covariance), 0, None))
            low, high = self.estimates - half, self.estimates + half
        elif self.samples is not None:
            if shortest:
                low, high = _shortest(self.samples, coverage)
            else:
                low, high = np.percentile(self.samples, [50 * (1 - coverage),
                                                         50 * (1 + coverage)], axis=0)
        elif self.stored_intervals and coverage in self.stored_intervals and not shortest:
            low, high = self.stored_intervals[coverage]
        else:
            raise ValueError("this Monte Carlo result kept no samples: run it with "
                             "keep_samples=True for other intervals")
        if self.single:
            return float(low[0]), float(high[0])
        return low, high

    def expanded(self, coverage=COVERAGE):
        """Half the coverage interval's width."""
        low, high = self.interval(coverage)
        return (np.asarray(high) - np.asarray(low)) / 2 if not self.single else (high - low) / 2

    def __len__(self):
        return len(self.outputs)

    def __getitem__(self, key):
        index = self._index(key)
        sd = math.sqrt(max(self.covariance[index, index], 0.0))
        low, high = self.interval()
        low = low if self.single else low[index]
        high = high if self.single else high[index]
        return Estimate(self.outputs[index], float(self.estimates[index]), sd,
                        float(self.dof[index]), float(low), float(high), COVERAGE, self.method)

    def _index(self, key):
        if key in self.outputs:
            return self.outputs.index(key)
        if isinstance(key, int) and -len(self.outputs) <= key < len(self.outputs):
            return key % len(self.outputs)
        raise KeyError(key)

    def __iter__(self):
        return (self[i] for i in range(len(self.outputs)))

    def table(self, output=0):
        """For the GUM: each source's contribution to one output (standard
        uncertainty and share of the variance), largest first."""
        import pandas as pd

        if self.method != "GUM":
            raise ValueError("contributions come from the GUM: propagate(...).table()")
        index = self._index(output)
        total = self.covariance[index, index]
        rows = [{"source": name, "contribution": math.sqrt(max(v[index], 0.0)),
                 "share": v[index] / total if total > 0 else 0.0}
                for name, v in self.contributions.items()]
        listed = sum(v[index] for v in self.contributions.values())
        if total > 0 and abs(total - listed) > 1e-12 * total:
            rows.append({"source": "(correlations)", "contribution": float("nan"),
                         "share": (total - listed) / total})
        frame = pd.DataFrame(rows)
        return frame.sort_values("share", ascending=False, ignore_index=True)

    def report(self, coverage=COVERAGE):
        """Every output's estimate and interval, as text."""
        trials = f", {self.trials} trials" if self.trials else ""
        lines = [f"{self.method}{trials}"]
        low, high = self.interval(coverage)
        low, high = np.atleast_1d(low), np.atleast_1d(high)
        for i, name in enumerate(self.outputs):
            sd = math.sqrt(max(self.covariance[i, i], 0.0))
            lines.append(f"  {name}: {self.estimates[i]:.6g}  u = {sd:.3g}  "
                         f"[{low[i]:.6g}, {high[i]:.6g}] (p = {coverage:g})")
        return "\n".join(lines)

    def to_dict(self, coverage=COVERAGE):
        """Estimates, uncertainties and intervals as plain data."""
        low, high = self.interval(coverage)
        low, high = np.atleast_1d(low), np.atleast_1d(high)
        data = {"method": self.method, "coverage": coverage, "outputs": []}
        if self.trials:
            data["trials"] = self.trials
        for i, name in enumerate(self.outputs):
            dof = float(self.dof[i])
            data["outputs"].append({
                "name": name, "value": float(self.estimates[i]),
                "standard": math.sqrt(max(self.covariance[i, i], 0.0)),
                "dof": None if math.isinf(dof) else dof,
                "low": float(low[i]), "high": float(high[i])})
        data["correlation"] = self.correlation().tolist()
        return data
