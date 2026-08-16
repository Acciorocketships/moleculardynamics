"""Thermal expansion from a chained temperature series. Weighted fits with
honest uncertainties; non-linearity flagged, not silently fitted through."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..relax import relax
from ..results import RunFailure

_AXES = ("a", "b", "c")


def fit_alpha(temperatures, means, errors) -> tuple[float, float, float]:
    """Weighted linear fit of a lattice-parameter (or volume) time series
    across temperature, returning a RELATIVE expansion coefficient: the
    fitted slope divided by the fit's value AT THE REFERENCE TEMPERATURE --
    the middle element of `temperatures` by position, `T[len(T) // 2]`, not
    by value (callers are expected to pass `temperatures` already sorted,
    as thermal_expansion() does) -- because thermal expansion is
    conventionally reported as a fractional change per kelvin, not an
    absolute one.

    Raises ValueError, naming the problem, for any input that would
    otherwise reach numpy's polyfit/SVD in a state it cannot handle:
    fewer than 3 points (the fit is underdetermined for a weighted line +
    its covariance), or any non-finite (NaN/inf) mean or error. This is a
    boundary check on fit_alpha's own contract -- a caller (thermal_
    expansion() or anyone else) is expected to have already dropped
    unreliable points (e.g. wherever block_average's <8-sample fallback
    reported a NaN error) before calling this; a bad call here should fail
    with a comprehensible message, not a numpy.linalg.LinAlgError several
    stack frames deep (LinAlgError is itself a ValueError subclass, so a
    NaN weight silently "satisfies" a bare `except ValueError` even though
    the resulting fit -- or crash -- was never actually validated).

    Returns (alpha, alpha_err, chi2_red):
      alpha      -- relative expansion coefficient, 1/K
      alpha_err  -- its propagated uncertainty, 1/K
      chi2_red   -- reduced chi-squared of the fit (dof = N - 2), flagging
                    non-linearity rather than silently fitting through it
    """
    T = np.asarray(temperatures, float)
    y = np.asarray(means, float)
    e = np.asarray(errors, float)
    if T.size < 3:
        raise ValueError(f"fit_alpha needs at least 3 points, got {T.size}")
    if not np.all(np.isfinite(y)):
        raise ValueError("fit_alpha received a non-finite mean")
    if not np.all(np.isfinite(e)):
        raise ValueError("fit_alpha received a non-finite error")
    w = 1.0 / e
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
    excluded: dict = field(default_factory=dict)    # axis/"volume" -> [T, ...] dropped (non-finite stat)


def _finite_series(good_T, stat_at):
    """Keep only the (T, mean, error) triples with a FINITE mean AND
    error -- block_average() (xtal/analysis/lattice.py) returns (mean,
    nan) whenever fewer than 8 samples survive the equilibration cut, and
    that NaN must never reach fit_alpha's weight (1/error) silently. A
    genuinely zero (not NaN) error is real -- e.g. an exactly-unchanging
    NVT cell -- and is floored to 1e-12 here, same as before; only actual
    non-finite values are dropped.

    Returns (kept_T, means, errs, dropped_T).
    """
    kept_T, means, errs, dropped_T = [], [], [], []
    for T in good_T:
        m, e = stat_at(T)
        if np.isfinite(m) and np.isfinite(e):
            kept_T.append(T)
            means.append(m)
            errs.append(max(e, 1e-12))
        else:
            dropped_T.append(T)
    return kept_T, means, errs, dropped_T


def thermal_expansion(x, model: str,
                      temperatures=(100.0, 200.0, 300.0, 400.0, 500.0),
                      md_kwargs: dict | None = None,
                      relax_kwargs: dict | None = None) -> ExpansionResult:
    """Relax once, then run MD at each temperature in turn, each starting
    from the previous temperature's final frame (spec section 7.3 -- it
    cuts equilibration substantially). Returns per-T cell statistics and
    weighted-fit expansion coefficients.

    KNOWN LIMITATION -- THE QUOTED ALPHA UNCERTAINTIES ARE UNDERSTATED,
    BY ROUGHLY A FACTOR OF 3. Do not quote `alphas[axis][1]` or
    `alpha_volumetric[1]` as a defensible error bar without widening it.

    Evidence: for a cubic crystal alpha_a = alpha_b = alpha_c exactly, by
    symmetry. Three of four test runs violated that at reduced chi-squared
    ~9-13 across the three axes -- i.e. the three fitted values disagree
    with each other far beyond their stated uncertainties, which for
    quantities that are equal by symmetry can only mean the uncertainties
    are too small, by about sqrt(9..13) ~ 3x.

    Where it enters: NOT in block_average, which is well calibrated
    per-run (see xtal/analysis/lattice.py). The most likely cause is this
    function's own chaining: because each temperature starts from the
    previous one's final frame, the per-T mean cell parameters are
    serially correlated, while fit_alpha's weighted least squares assumes
    independent points and therefore under-propagates into the slope. A
    proper diagnosis and fix (correlated-error propagation, or
    independent runs per temperature at much greater cost) is its own
    piece of work and has not been done.

    `nonlinear[axis]` (chi2_red > 4) is affected by the same issue: it
    will over-report non-linearity, since inflated chi-squared is exactly
    the symptom above.
    """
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
    # Filtered independently per axis (and for volume): a point unreliable
    # on one quantity is not necessarily unreliable on another, so each fit
    # only ever sees the points that are actually usable for IT, and
    # `excluded` records exactly what each fit dropped and why -- a 5-point
    # series silently fitted on 3 points is exactly the failure mode this
    # is here to prevent.
    for axis in _AXES:
        kept_T, means, errs, dropped_T = _finite_series(
            good_T, lambda T, axis=axis: result.stats[T][axis])
        if dropped_T:
            result.excluded[axis] = dropped_T
        if len(kept_T) >= 3:
            alpha, err, chi2 = fit_alpha(kept_T, means, errs)
            result.alphas[axis] = (alpha, err)
            result.nonlinear[axis] = chi2 > 4.0

    kept_T, vmeans, verrs, dropped_T = _finite_series(good_T, lambda T: vols[T])
    if dropped_T:
        result.excluded["volume"] = dropped_T
    if len(kept_T) >= 3:
        av, averr, _ = fit_alpha(kept_T, vmeans, verrs)
        result.alpha_volumetric = (av, averr)
    return result
