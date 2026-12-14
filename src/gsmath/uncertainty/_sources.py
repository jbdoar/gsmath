"""The sources of uncertainty behind one or more budgets: which components
are the same source, how sources correlate, drawing them for Monte Carlo
and carrying them through a Jacobian for the GUM.

A component's name is its source. Components with the same name in
different budgets -- the same standard lamp behind a measurement and its
reference, say -- are one source: one draw in Monte Carlo, fully correlated
in the GUM, so its effect cancels where it should.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass
class Term:
    """One component as it acts on one input."""
    block: int
    name: str
    component: object
    loading: np.ndarray
    """Its contribution at each point, in the input's unit (or relative)."""
    structure: object
    wavelength: object


@dataclass
class Group:
    """Sources linked by correlations: drawn together."""
    names: list
    structure: object
    points: int
    """1 for fully correlated sources, else the number of wavelengths."""
    factor: np.ndarray | None
    """Square root of the sources' correlation matrix (None: one source)."""
    kernel: np.ndarray | None
    """The correlation across wavelength (None: full or none)."""
    kernel_factor: np.ndarray | None


def _root(matrix, what):
    """A square root ``F`` of a correlation matrix, ``F @ F.T == matrix``,
    for semidefinite ones too (correlations of exactly 1)."""
    values, vectors = np.linalg.eigh(matrix)
    if values.min() < -1e-9 * max(1.0, values.max()):
        raise ValueError(f"{what} aren't consistent: no set of quantities could "
                         "have them (the matrix isn't positive semidefinite)")
    return vectors * np.sqrt(np.clip(values, 0.0, None))


def kernel(wavelength, length):
    """``exp(-|λ1 - λ2| / length)`` between every pair of wavelengths."""
    wavelength = np.asarray(wavelength, dtype=float)
    return np.exp(-np.abs(wavelength[:, None] - wavelength[None, :]) / length)


def standardize(z, distribution):
    """Standard normal draws as draws of ``distribution`` with unit
    variance (keeping their order, so correlated draws stay correlated)."""
    if distribution == "normal":
        return z
    p = ndtr(z)
    if distribution == "rectangular":
        return math.sqrt(3.0) * (2.0 * p - 1.0)
    if distribution == "triangular":
        a = math.sqrt(6.0)
        return np.where(p < 0.5, -a + a * np.sqrt(2.0 * p), a - a * np.sqrt(2.0 * (1.0 - p)))
    if distribution == "u-shaped":
        return math.sqrt(2.0) * np.sin(np.pi * (p - 0.5))
    raise ValueError(f"unknown distribution {distribution!r}")


class Sources:
    """The sources behind some inputs. ``inputs`` is a list of
    ``(components, loadings, n, wavelength)``: each input's components, their
    contributions on its grid, its number of points and its wavelengths.
    ``correlations`` maps pairs of names to correlation coefficients."""

    def __init__(self, inputs, correlations):
        self.terms = []
        self.by_name = {}
        for block, (components, loadings, n, wavelength) in enumerate(inputs):
            for component in components:
                term = Term(block, component.name, component, loadings[component.name],
                            component.structure(n), wavelength)
                self.terms.append(term)
                self.by_name.setdefault(component.name, []).append(term)
        for name, terms in self.by_name.items():
            first = terms[0]
            for other in terms[1:]:
                self._check_same(name, first, other)
        self.correlations = {}
        for (a, b), r in correlations.items():
            if a not in self.by_name or b not in self.by_name:
                continue
            self.correlations[(a, b)] = self.correlations[(b, a)] = float(r)
        self.groups = self._groups()

    @staticmethod
    def _check_same(name, first, other):
        a, b = first.component, other.component
        if a.distribution != b.distribution or a.dof != b.dof:
            raise ValueError(f"{name} appears twice with different distributions or "
                             "degrees of freedom: is it the same source?")
        if first.structure != other.structure:
            raise ValueError(f"{name} appears twice, correlated differently across "
                             "wavelength")
        if first.structure != "full":
            if (first.loading.size != other.loading.size
                    or not _same_grid(first.wavelength, other.wavelength)):
                raise ValueError(f"{name} appears in inputs with different wavelengths: "
                                 "only a fully correlated source can be shared so")

    def _groups(self):
        parent = {name: name for name in self.by_name}

        def find(name):
            while parent[name] != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        for (a, b), r in self.correlations.items():
            if r != 0:
                parent[find(a)] = find(b)
        members = {}
        for name in self.by_name:
            members.setdefault(find(name), []).append(name)
        kernels = {}
        groups = []
        for names in members.values():
            terms = [self.by_name[name][0] for name in names]
            structure = terms[0].structure
            for term in terms[1:]:
                if term.structure != structure or (
                        structure != "full" and not _same_grid(term.wavelength,
                                                               terms[0].wavelength)):
                    raise ValueError(f"{names[0]} and {term.name} are correlated with each "
                                     "other, so they must be correlated alike across "
                                     "wavelength, on the same wavelengths")
            points = 1 if structure == "full" else terms[0].loading.size
            factor = None
            if len(names) > 1:
                matrix = np.eye(len(names))
                for i, a in enumerate(names):
                    for j, b in enumerate(names):
                        if i != j:
                            matrix[i, j] = self.correlations.get((a, b), 0.0)
                factor = _root(matrix, "the correlations between " + ", ".join(names))
            spectral = kernel_factor = None
            if not isinstance(structure, str):
                wavelength = terms[0].wavelength
                if wavelength is None:
                    raise ValueError(f"{names[0]} has a correlation length: the budget "
                                     "needs wavelengths")
                key = (structure, id(wavelength))
                if key not in kernels:
                    spectral = kernel(wavelength, structure)
                    kernels[key] = (spectral, _root(spectral, "the correlation across "
                                                              "wavelength"))
                spectral, kernel_factor = kernels[key]
            groups.append(Group(names, structure, points, factor, spectral, kernel_factor))
        return groups

    # Monte Carlo
    def draw(self, trials, rng):
        """Unit-variance draws of every source: ``{name: (trials, points)}``."""
        draws = {}
        for group in self.groups:
            z = rng.standard_normal((trials, group.points, len(group.names)))
            if group.factor is not None:
                z = z @ group.factor.T
            if group.kernel_factor is not None:
                z = np.einsum("ij,tjk->tik", group.kernel_factor, z)
            for i, name in enumerate(group.names):
                distribution = self.by_name[name][0].component.distribution
                draws[name] = standardize(z[:, :, i], distribution)
        return draws

    def sample(self, nominal, trials, rng):
        """Draws of every input: ``nominal`` (one array per input) plus each
        source's draw times its loading."""
        draws = self.draw(trials, rng)
        samples = [np.repeat(np.asarray(value, dtype=float)[None, :], trials, axis=0)
                   for value in nominal]
        for term in self.terms:
            samples[term.block] += draws[term.name] * term.loading
        return samples

    # GUM
    def loadings_through(self, jacobians):
        """Each source's effect on the outputs: ``{name: (m, points)}``, given
        one Jacobian ``(m, n)`` per input."""
        effects = {}
        for name, terms in self.by_name.items():
            total = None
            for term in terms:
                effect = jacobians[term.block] * term.loading[None, :]
                if term.structure == "full":
                    effect = effect.sum(axis=1, keepdims=True)
                total = effect if total is None else total + effect
            effects[name] = total
        return effects

    def covariance_through(self, jacobians):
        """``(covariance of the outputs, {name: variance it contributes})``."""
        effects = self.loadings_through(jacobians)
        m = next(iter(jacobians)).shape[0] if jacobians else 0
        covariance = np.zeros((m, m))
        variances = {}
        for group in self.groups:
            for a in group.names:
                for b in group.names:
                    r = 1.0 if a == b else self.correlations.get((a, b), 0.0)
                    if r == 0:
                        continue
                    left, right = effects[a], effects[b]
                    if group.kernel is not None:
                        right = right @ group.kernel
                    block = r * (left @ right.T)
                    covariance += block
                    if a == b:
                        variances[a] = np.diag(block).copy()
        return covariance, variances

    def dof(self, variances, total):
        """Welch-Satterthwaite effective degrees of freedom of each output,
        from the variances the sources contribute."""
        denominator = np.zeros_like(total)
        for name, variance in variances.items():
            dof = self.by_name[name][0].component.dof
            if math.isfinite(dof):
                denominator = denominator + variance ** 2 / dof
        with np.errstate(divide="ignore", invalid="ignore"):
            dof = np.where(denominator > 0, total ** 2 / denominator, np.inf)
        return dof


def _same_grid(a, b):
    if a is None or b is None:
        return a is None and b is None
    return np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0, atol=1e-12)
