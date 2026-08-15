"""Thermal expansion from a chained temperature series. Weighted fits with
honest uncertainties; non-linearity flagged, not silently fitted through."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..guards import GuardConfig
from ..relax import relax
from ..results import RunFailure, Trajectory

_AXES = ("a", "b", "c")


def fit_alpha(temperatures, means, errors) -> tuple[float, float, float]:
    T = np.asarray(temperatures, float)
    y = np.asarray(means, float)
    w = 1.0 / np.asarray(errors, float)
    coeffs, cov = np.polyfit(T, y, 1, w=w, cov="unscaled")
    slope, slope_err = coeffs[0], float(np.sqrt(cov[0, 0]))
    ref = float(np.polyval(coeffs, T[len(T) // 2]))
    resid = (np.polyval(coeffs, T) - y) * w
    chi2_red = float((resid ** 2).sum() / max(len(T) - 2, 1))
    return slope / ref, slope_err / ref, chi2_red


@dataclass
class ExpansionResult:
    temperatures: tuple
    stats: dict = field(default_factory=dict)       # T -> cellpar stats dict
    alphas: dict = field(default_factory=dict)      # axis -> (alpha, err)
    alpha_volumetric: tuple | None = None
    failure: RunFailure | None = None
    run_dirs: list = field(default_factory=list)
    nonlinear: dict = field(default_factory=dict)   # axis -> bool


def thermal_expansion(x, model: str,
                      temperatures=(100.0, 200.0, 300.0, 400.0, 500.0),
                      md_kwargs: dict | None = None,
                      relax_kwargs: dict | None = None) -> ExpansionResult:
    from ..dynamics import md   # late import: avoids circulars
    md_kwargs = dict(md_kwargs or {})
    result = ExpansionResult(temperatures=tuple(temperatures))

    r = relax(x, model, **(relax_kwargs or {}))
    if not r.ok:
        result.failure = r
        return result
    current = r

    vols = {}
    for T in temperatures:
        out = md(current, model, T=float(T), **md_kwargs)
        if not out.ok:
            result.failure = out
            break
        result.run_dirs.append(out.run_dir.path)
        result.stats[float(T)] = out.lattice_parameters()
        vols[float(T)] = out.volume()
        current = out.last_atoms()

    good_T = sorted(result.stats)
    if len(good_T) >= 3:
        for axis in _AXES:
            means = [result.stats[T][axis][0] for T in good_T]
            errs = [max(result.stats[T][axis][1], 1e-12) for T in good_T]
            alpha, err, chi2 = fit_alpha(good_T, means, errs)
            result.alphas[axis] = (alpha, err)
            result.nonlinear[axis] = chi2 > 4.0
        vmeans = [vols[T][0] for T in good_T]
        verrs = [max(vols[T][1], 1e-12) for T in good_T]
        av, averr, _ = fit_alpha(good_T, vmeans, verrs)
        result.alpha_volumetric = (av, averr)
    return result
