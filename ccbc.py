"""Control-Region Background Constraint (CCBC) covariance and diagnostics.

CCBC uses correlated universe histograms from the sideband (control region) to
constrain background uncertainty in the signal region. The workflow is:

  1. Call ``get_total_cov`` four times — once each for the background-only sample
     (Bs), the full signal-region sample (ns), the signal-only sample (Ps), and
     the control-region sample (nc).
  2. Pass those four outputs to ``get_ccbc_cov`` to obtain all block covariance
     matrices and the constraint-reduced versions.
  3. Use ``plot_ccbc_constraint`` and ``plot_ccbc_blocks`` for diagnostics.
"""
from __future__ import annotations

import warnings
from dataclasses import replace as _dc_replace
import numpy as np
import pandas as pd
from collections.abc import Sequence
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
import seaborn as sns

from .classes import SystematicsOutput, VariableConfig
from .funcs import get_corr_from_cov, get_fractional_covariance, chi_squared
from .plotting import _draw_step_band
from .syst import key_in_allowed

__all__ = [
    "cross_cov",
    "get_ccbc_cov",
    "ccbc_cov_from_universes",
    "ccbc_cov_from_outputs",
    "get_constrained_background",
    "collapse_to_1bin",
    "plot_ccbc_summary",
    "plot_ccbc_fd_comparison",
    "plot_ccbc_constraint",
    "plot_ccbc_blocks",
    "plot_ccbc_key_correlations",
]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _warn_key_mismatch(ref_keys: set, other_keys: set, ref_name: str, other_name: str) -> None:
    only_ref   = ref_keys - other_keys
    only_other = other_keys - ref_keys
    if only_ref or only_other:
        msg = f"Systematic universe key mismatch between {ref_name} and {other_name}."
        if only_ref:
            msg += f"\n  Only in {ref_name}: {sorted(only_ref)}"
        if only_other:
            msg += f"\n  Only in {other_name}: {sorted(only_other)}"
        warnings.warn(msg, stacklevel=3)

def _prepend_first(arr: np.ndarray) -> np.ndarray:
    """Prepend arr[0] so fill_between(..., step='pre') covers the leftmost bin edge."""
    return np.append(arr[0], arr)


def _construct_full_cov(
    left: np.ndarray,
    right: np.ndarray,
    lr: np.ndarray,
) -> np.ndarray:
    """Assemble a symmetric block covariance from two auto-cov blocks and one cross block."""
    return np.block([[left, lr], [lr.T, right]])


def _iter_shared_keys(nc_dict, Bs_dict, allowed_keys, extra_dict=None):
    """Yield keys present in nc_dict and Bs_dict that pass key_in_allowed.

    When extra_dict is provided, also requires key in extra_dict.
    """
    for key in nc_dict:
        if not key_in_allowed(key, allowed_keys):
            continue
        if key not in Bs_dict:
            continue
        if extra_dict is not None and key not in extra_dict:
            continue
        yield key


def _rescale_detvar(h, cv, output, key):
    """Rescale DetVar hists from events/sample_pot to events at mcbnb_pot."""
    if key_in_allowed(key, ("DetVar",)):
        return h * output.mcbnb_pot, cv * output.mcbnb_pot
    return h, cv


def _sum_cov_only(syst_dict: dict, nbins: int) -> np.ndarray:
    """Sum covariance matrices for entries that have 'cov' but no 'hists'.

    These are uncertainties (e.g. OffbeamStat) that cannot be propagated via
    universe histograms. Their cross-covariance with any other region is zero
    by construction, so they must be added directly to the appropriate block
    rather than going through the cross_cov accumulation loop.
    """
    total = np.zeros((nbins, nbins))
    for val in syst_dict.values():
        if "hists" not in val and "cov" in val:
            total = total + np.asarray(val["cov"], dtype=float)
    return total


def _norm_pct(cov: np.ndarray, hist: np.ndarray) -> float:
    """Fractional normalization uncertainty in percent: sqrt(sum(cov)) / sum(hist) * 100."""
    return float(np.sqrt(np.sum(cov)) / np.sum(hist) * 100)


def _chisq_str(chisq: float, sub: str, ndof: int) -> str:
    """Format χ²/dof legend label with subscript notation and p-value when scipy is available."""
    base = rf"$\chi^2_{{\rm {sub}}}$/dof = {chisq:.1f}/{ndof}"
    try:
        from scipy.stats import chi2 as _chi2
        p = 1.0 - _chi2.cdf(chisq, df=ndof)
        return base + rf", $p$ = {p:.2g}"
    except Exception:
        return base


def _annotate_block_axes(axes, nbins: int, var: str) -> None:
    """Draw the B_S / n_C dividing line and region labels on block-matrix heatmap axes."""
    for ax in axes:
        ax.plot([nbins, nbins], [0, 2 * nbins], "w-", lw=2)
        ax.plot([0, 2 * nbins], [nbins, nbins], "w-", lw=2)
        ax.invert_yaxis()
        tick_labels = list(range(nbins)) * 2
        ax.set_xticklabels(tick_labels, size=8)
        ax.set_yticklabels(tick_labels, size=8)
        # Pixel offsets below were tuned for a 12×4 figure with nbins≈6 and fontsize=10.
        for offset, label in [
            (-60, f"$B_S$ {var} bins"),
            (60,  f"$n_C$ {var} bins"),
        ]:
            ax.annotate(
                label, xy=(0.25, 0.5),
                xytext=(-ax.yaxis.labelpad + 2, offset),
                xycoords=ax.yaxis.label, textcoords="offset points",
                size=10, ha="right", va="center", rotation=90,
            )
        for offset, label in [
            (-20, f"$B_S$ {var} bins"),
            (95,  f"$n_C$ {var} bins"),
        ]:
            ax.annotate(
                label, xy=(0.25, 0.5),
                xytext=(-ax.xaxis.labelpad + offset, -5),
                xycoords=ax.xaxis.label, textcoords="offset points",
                size=10, ha="right", va="center",
            )


def _apply_ccbc_constraint(
    cov_Ps_Ps: np.ndarray,
    cov_Bs_Bs: np.ndarray,
    cov_Ps_Bs: np.ndarray,
    cov_Ps_nc: np.ndarray,
    cov_Bs_nc: np.ndarray,
    cov_nc_nc: np.ndarray,
    *,
    data_stat_nc: np.ndarray | None,
    data_stat_ns: np.ndarray | None,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the CCBC linear constraint to accumulated covariance blocks.

    Returns
    -------
    tuple of (cov_Bs_Bs_constr, cov_Ps_Bs_constr, cov_ms_ms, cov_ns_ns, pinv_nc).
    """
    cov_nc_nc_sym        = (cov_nc_nc + cov_nc_nc.T) / 2
    # Data stats on n_C soften the constraint: a noisier sideband
    # measurement should be trusted less when correcting B_S.
    cov_nc_nc_pinv_input = cov_nc_nc_sym + (data_stat_nc if data_stat_nc is not None else 0.0)
    pinv_nc              = np.linalg.pinv(cov_nc_nc_pinv_input, rcond=rcond)
    cov_Bs_Bs_constr     = cov_Bs_Bs - cov_Bs_nc @ pinv_nc @ cov_Bs_nc.T
    cov_Ps_Bs_constr     = cov_Ps_Bs - cov_Ps_nc @ pinv_nc @ cov_Bs_nc.T
    cov_ms_ms            = cov_Ps_Ps + cov_Ps_Bs_constr + cov_Ps_Bs_constr.T + cov_Bs_Bs_constr
    cov_ns_ns            = cov_Ps_Ps + cov_Ps_Bs        + cov_Ps_Bs.T        + cov_Bs_Bs
    if data_stat_ns is not None:
        cov_ms_ms = cov_ms_ms + data_stat_ns
        cov_ns_ns = cov_ns_ns + data_stat_ns
    return cov_Bs_Bs_constr, cov_Ps_Bs_constr, cov_ms_ms, cov_ns_ns, pinv_nc


def _draw_constraint_main_row(
    ax: plt.Axes,
    hist: np.ndarray,
    pre_cov: np.ndarray,
    post_cov: np.ndarray,
    stat_cov: np.ndarray,
    bins: np.ndarray,
    centers: np.ndarray,
    color: str,
    label_cv: str,
    label_pre: str,
    label_post: str,
    xlabel: str,
    bin_labels,
    title: str | None = None,
) -> None:
    """Draw one main-panel row (histogram + pre/post errorbars + stat hatch) for plot_ccbc_constraint."""
    ax.stairs(hist, bins, color="black", label=label_cv)
    ax.errorbar(centers, hist, yerr=np.sqrt(np.diag(pre_cov)),
                fmt=".", capsize=3, color="black", label=label_pre)
    ax.errorbar(centers, hist, yerr=np.sqrt(np.diag(post_cov)),
                fmt=".", capsize=3, color=color, label=label_post)
    ax.fill_between(
        x=bins,
        y1=_prepend_first(hist - np.sqrt(np.diag(stat_cov))),
        y2=_prepend_first(hist + np.sqrt(np.diag(stat_cov))),
        step="pre", facecolor="none",
        edgecolor=mpl.colors.to_rgba("gray", 0.5), lw=0, hatch="////",
        label="MC stat only",
    )
    if title is not None:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_xticks(bins)
    ax.set_xticklabels(bin_labels, fontsize=8)


def _draw_constraint_ratio_row(
    ax: plt.Axes,
    pre_ratio: np.ndarray,
    post_ratio: np.ndarray,
    stat_ratio: np.ndarray,
    bins: np.ndarray,
    bin_labels,
    color: str,
    xlabel: str | None = None,
) -> None:
    """Draw one ratio-panel row (fractional uncertainty bands) for plot_ccbc_constraint."""
    _draw_step_band(ax, bins, pre_ratio, color="gray", alpha=0.3)
    _draw_step_band(ax, bins, post_ratio, color=color, alpha=0.5)
    _draw_step_band(ax, bins, stat_ratio,
                    facecolor="none", edgecolor="gray", hatch="//", label="MC stat only")
    ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.7)
    ax.set_xticks(bins)
    ax.set_xticklabels(bin_labels, fontsize=8)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


# ---------------------------------------------------------------------------
# Core covariance functions
# ---------------------------------------------------------------------------


def cross_cov(
    left_univ: np.ndarray,
    left_cv: np.ndarray,
    right_univ: np.ndarray,
    right_cv: np.ndarray,
    ddof: int = 0,
) -> np.ndarray:
    """Cross-covariance between two sets of universe histograms.

    Computes ``(left_diff @ right_diff.T) / (N_univ - ddof)`` where
    ``left_diff[i, u] = left_univ[i, u] - left_cv[i]``.  The result is an
    ``(nbins_left, nbins_right)`` matrix that is not generally symmetric, which
    is why a standard ``np.cov`` call cannot be used here.

    Parameters
    ----------
    left_univ : shape (nbins_left, nuniv)
    left_cv   : shape (nbins_left,)
    right_univ: shape (nbins_right, nuniv)
    right_cv  : shape (nbins_right,)
    ddof      : delta degrees of freedom; 0 (default) gives the MLE estimator.

    Returns
    -------
    np.ndarray, shape (nbins_left, nbins_right)
    """
    left_univ  = np.asarray(left_univ)
    right_univ = np.asarray(right_univ)
    left_cv    = np.asarray(left_cv)
    right_cv   = np.asarray(right_cv)

    if left_univ.ndim != 2 or right_univ.ndim != 2:
        raise ValueError("Universe arrays must be 2-D with shape (nbins, nuniv)")
    if left_univ.shape[1] != right_univ.shape[1]:
        raise ValueError("left_univ and right_univ must have the same nuniv")
    if left_univ.shape[0] != left_cv.shape[0]:
        raise ValueError("left_cv length must match left_univ nbins")
    if right_univ.shape[0] != right_cv.shape[0]:
        raise ValueError("right_cv length must match right_univ nbins")

    nuniv = left_univ.shape[1]
    norm  = nuniv - ddof
    if norm <= 0:
        raise ValueError(f"Invalid normalization: nuniv={nuniv}, ddof={ddof}")

    left_diff  = left_univ  - left_cv[:, None]
    right_diff = right_univ - right_cv[:, None]
    return (left_diff @ right_diff.T) / norm


def get_ccbc_cov(
    Bs_output: SystematicsOutput,
    Ps_output: SystematicsOutput,
    nc_output: SystematicsOutput,
    ns_output: SystematicsOutput | None = None,
    allowed_keys: Sequence[str] = ("GENIE", "Flux", "Geant4", "MCstat"),
    rcond: float = 1e-10,
    data_stat_nc: np.ndarray | None = None,
    data_stat_ns: np.ndarray | None = None,
    pot_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Assemble CCBC block covariance matrices and apply the sideband constraint.

    The constraint formula is:

    .. math::

        C_{B_S B_S}^{\\rm constr} = C_{B_S B_S}
            - C_{B_S n_C}\\, C_{n_C n_C}^{+}\\, C_{B_S n_C}^T

        C_{m_S m_S} = C_{P_S P_S}
            + C_{P_S B_S}^{\\rm constr}
            + (C_{P_S B_S}^{\\rm constr})^T
            + C_{B_S B_S}^{\\rm constr}

    P_S uses ``xsec_syst_dict`` (response-matrix universe histograms); B_S and
    n_C use ``rate_syst_dict``.  DetVar entries are rescaled from events/sample_pot
    to events at mcbnb_pot before covariance accumulation.

    Covariance-only entries (syst_dict entries with ``cov`` but no ``hists``, such
    as ``OffbeamStat``) are collected automatically from each region's syst_dict and
    handled according to their correct physics treatment:

    * **B_S cov-only** → added to ``cov_Bs_Bs`` before the constraint. Because the
      cross-covariance with n_C is zero, the CCBC constraint cannot reduce these terms;
      they pass through to ``cov_Bs_Bs_constr`` and ``cov_ms_ms`` unchanged.
    * **n_C cov-only** → added to ``cov_nc_nc`` before the pseudoinverse, softening
      the constraint (a noisier sideband provides less leverage on B_S).
    * **P_S cov-only** → added to ``cov_Ps_Ps`` before the constraint.

    Parameters
    ----------
    Bs_output : SystematicsOutput
        Background-only signal-region sample (``event_type='background'``).
    Ps_output : SystematicsOutput
        Signal-only signal-region sample (``xsec_syst_dict`` must be populated).
    nc_output : SystematicsOutput
        Control-region sample (``select_region='control'``).
    ns_output : SystematicsOutput, optional
        Total signal-region sample used to cross-check cov_ns_ns consistency.
        A warning is raised when the relative element-wise difference exceeds 1e-6.
    allowed_keys : sequence of str
        Keys included when any element appears as a substring. Default: GENIE, Flux,
        Geant4, MCstat.
    rcond : float
        Regularisation cut-off for ``np.linalg.pinv(cov_nc_nc)``. Default 1e-10.
    data_stat_nc : np.ndarray, shape (nbins, nbins), optional
        Poisson data-statistical covariance on n_C (from real data events in the
        sideband), added to cov_nc_nc before the pseudoinverse to soften the constraint.
        Must be in the same event-count² units as the output covariance matrices
        (scaled by pot_scale² if pot_scale != 1).
    data_stat_ns : np.ndarray, shape (nbins, nbins), optional
        Poisson data-statistical covariance on n_S, added to cov_ns_ns and cov_ms_ms.
        Must be in the same units as data_stat_nc.
    pot_scale : float, optional
        Scale factor applied to all output covariance matrices (multiplied by
        pot_scale²) and stored in the returned dict for use by downstream functions.
        Default 1.0 (mcbnb_pot units, matching SystematicsOutput).

    Returns
    -------
    dict
        ``cov_Bs_Bs``, ``cov_Bs_Bs_constr``, ``cov_ns_ns``, ``cov_ms_ms``,
        ``cov_Ps_Ps``, ``cov_Ps_Bs``, ``cov_Ps_Bs_constr``, ``cov_Bs_nc``,
        ``cov_Ps_nc``, ``cov_nc_nc`` — covariance blocks in event-count² units.
        ``norm_cov_Bs_Bs``, ``norm_cov_Bs_Bs_constr``, ``norm_cov_ns_ns``,
        ``norm_cov_ms_ms`` — scalar variable-independent normalization variances.
        ``pinv_nc_nc`` — pseudoinverse of symmetrised cov_nc_nc (stat-augmented if given).
        ``Bs_output``, ``ns_output``, ``nc_output`` — pass-throughs for downstream functions.
    """
    nc_keys = set(nc_output.rate_syst_dict)
    _warn_key_mismatch(nc_keys, set(Bs_output.rate_syst_dict), "nc_output", "Bs_output")
    if Ps_output.xsec_syst_dict is not None:
        _warn_key_mismatch(nc_keys, set(Ps_output.xsec_syst_dict), "nc_output", "Ps_output.xsec_syst_dict")
    if ns_output is not None and ns_output.xsec_syst_dict is not None:
        _warn_key_mismatch(nc_keys, set(ns_output.xsec_syst_dict), "nc_output", "ns_output.xsec_syst_dict")

    nbins  = len(nc_output.rate_hist_cv)
    cov_Bs_nc = np.zeros((nbins, nbins))
    cov_nc_nc = np.zeros((nbins, nbins))
    cov_Ps_nc = np.zeros((nbins, nbins))
    cov_Ps_Bs = np.zeros((nbins, nbins))
    cov_Bs_Bs = np.zeros((nbins, nbins))
    cov_Ps_Ps = np.zeros((nbins, nbins))

    # Scalar (1-bin) rate-only accumulators for variable-independent norm percentages.
    norm_Ps_Ps = 0.0;  norm_Ps_Bs = 0.0;  norm_Ps_nc = 0.0

    Ps_xsec = Ps_output.xsec_syst_dict if Ps_output.xsec_syst_dict is not None else {}
    for key in _iter_shared_keys(nc_output.rate_syst_dict, Bs_output.rate_syst_dict,
                                  allowed_keys, extra_dict=Ps_xsec):
        Bs_h  = Bs_output.rate_syst_dict[key]["hists"]
        nc_h  = nc_output.rate_syst_dict[key]["hists"]
        Ps_h  = Ps_xsec[key]["hists"]

        # DetVar keys store their own CV to capture only the detector variation
        # effect; GENIE/Flux/MCstat fall back to rate_hist_cv.
        Bs_cv = np.asarray(Bs_output.rate_syst_dict[key].get("hist_cv", Bs_output.rate_hist_cv))
        nc_cv = np.asarray(nc_output.rate_syst_dict[key].get("hist_cv", nc_output.rate_hist_cv))
        Ps_cv = np.asarray(Ps_xsec[key].get("hist_cv", Ps_output.rate_hist_cv))

        Bs_h, Bs_cv = _rescale_detvar(Bs_h, Bs_cv, Bs_output, key)
        nc_h, nc_cv = _rescale_detvar(nc_h, nc_cv, nc_output, key)
        Ps_h, Ps_cv = _rescale_detvar(Ps_h, Ps_cv, Ps_output, key)

        cov_Bs_nc += cross_cov(Bs_h, Bs_cv, nc_h, nc_cv)
        cov_Ps_nc += cross_cov(Ps_h, Ps_cv, nc_h, nc_cv)
        cov_Ps_Bs += cross_cov(Ps_h, Ps_cv, Bs_h, Bs_cv)
        cov_nc_nc += cross_cov(nc_h, nc_cv, nc_h, nc_cv)
        cov_Bs_Bs += cross_cov(Bs_h, Bs_cv, Bs_h, Bs_cv)
        cov_Ps_Ps += cross_cov(Ps_h, Ps_cv, Ps_h, Ps_cv)

        # Scalar (1-bin) accumulators for variable-independent normalization percentages.
        # Ps uses xsec_syst_dict universe histograms (response-matrix-weighted) so that
        # norm_cov_ns_ns / norm_cov_ms_ms reflect the cross-section-level uncertainty,
        # not just the raw rate uncertainty.  The CV denominator is always rate_hist_cv
        # (not xsec_hist_cv, which is background-subtracted) so the fraction is relative
        # to the total observed rate.  Bs and nc use rate_syst_dict histograms throughout.
        _nuniv = np.asarray(Ps_h).shape[1]
        Ps_d = np.asarray(Ps_h).sum(axis=0) - float(np.asarray(Ps_cv).sum())
        Bs_d = np.asarray(Bs_h).sum(axis=0) - float(np.asarray(Bs_cv).sum())
        nc_d = np.asarray(nc_h).sum(axis=0) - float(np.asarray(nc_cv).sum())
        norm_Ps_Ps += float(np.dot(Ps_d, Ps_d)) / _nuniv
        norm_Ps_Bs += float(np.dot(Ps_d, Bs_d)) / _nuniv
        norm_Ps_nc += float(np.dot(Ps_d, nc_d)) / _nuniv

    if pot_scale != 1.0:
        s2 = pot_scale ** 2
        cov_Bs_Bs *= s2;  cov_Bs_nc *= s2;  cov_Ps_Ps *= s2
        cov_Ps_Bs *= s2;  cov_Ps_nc *= s2;  cov_nc_nc *= s2
        norm_Ps_Ps *= s2; norm_Ps_Bs *= s2; norm_Ps_nc *= s2

    # Collect covariance-only entries (no 'hists') from each region and add them
    # directly to the appropriate block before the constraint is applied.
    # B_S and P_S cov-only terms have zero cross-covariance with n_C, so the
    # constraint cannot reduce them — they pass through to cov_ms_ms unchanged.
    # n_C cov-only terms are added to cov_nc_nc to soften the pseudoinverse.
    cov_Bs_only = _sum_cov_only(Bs_output.rate_syst_dict, nbins) * pot_scale ** 2
    cov_nc_only = _sum_cov_only(nc_output.rate_syst_dict, nbins) * pot_scale ** 2
    cov_Ps_only = _sum_cov_only(Ps_xsec, nbins)                  * pot_scale ** 2
    cov_Bs_Bs += cov_Bs_only
    cov_nc_nc += cov_nc_only
    cov_Ps_Ps += cov_Ps_only

    (cov_Bs_Bs_constr, cov_Ps_Bs_constr,
     cov_ms_ms, cov_ns_ns, pinv_nc) = _apply_ccbc_constraint(
        cov_Ps_Ps, cov_Bs_Bs, cov_Ps_Bs, cov_Ps_nc, cov_Bs_nc, cov_nc_nc,
        data_stat_nc=data_stat_nc, data_stat_ns=data_stat_ns, rcond=rcond,
    )

    # Scalar (1-bin) CCBC constraint — variable-independent normalization percentages.
    # Bs and nc blocks: summing a rate covariance matrix = scalar rate variance.
    norm_Bs_Bs = float(np.sum(cov_Bs_Bs))
    norm_Bs_nc = float(np.sum(cov_Bs_nc))
    norm_nc_nc = float(np.sum(cov_nc_nc))
    if norm_nc_nc > 0:
        norm_Bs_Bs_constr = norm_Bs_Bs - norm_Bs_nc ** 2 / norm_nc_nc
        norm_Ps_Bs_constr = norm_Ps_Bs - norm_Ps_nc * norm_Bs_nc / norm_nc_nc
    else:
        norm_Bs_Bs_constr = norm_Bs_Bs
        norm_Ps_Bs_constr = norm_Ps_Bs
    norm_ms_ms = norm_Ps_Ps + 2.0 * norm_Ps_Bs_constr + norm_Bs_Bs_constr
    norm_ns_ns = norm_Ps_Ps + 2.0 * norm_Ps_Bs        + norm_Bs_Bs

    # Cross-check cov_ns_ns against ns_output.xsec_syst_dict if provided.
    # The identity holds when ns_h_xsec = Ps_h_xsec + Bs_h_rate for each key,
    # which is guaranteed when the background component of ns_output.xsec_syst_dict
    # (a plain bincount over background events) equals Bs_output.rate_syst_dict.
    # The CV used on both sides is rate_hist_cv so the algebraic identity
    # cov(Ps_diff + Bs_diff) = cov_Ps_Ps + cross_terms + cov_Bs_Bs holds exactly.
    if ns_output is not None:
        if ns_output.xsec_syst_dict is None:
            warnings.warn(
                "ns_output provided but xsec_syst_dict is None; "
                "skipping cov_ns_ns cross-check.",
                stacklevel=2,
            )
        else:
            cov_ns_ns_direct = np.zeros((nbins, nbins))
            _per_key_direct = {}
            for key in _iter_shared_keys(nc_output.rate_syst_dict, Bs_output.rate_syst_dict,
                                          allowed_keys, extra_dict=ns_output.xsec_syst_dict):
                ns_h      = ns_output.xsec_syst_dict[key]["hists"]
                ns_cv_key = np.asarray(ns_output.xsec_syst_dict[key].get("hist_cv", ns_output.rate_hist_cv))
                ns_h, ns_cv_key = _rescale_detvar(ns_h, ns_cv_key, ns_output, key)
                _c = cross_cov(ns_h, ns_cv_key, ns_h, ns_cv_key)
                _per_key_direct[key] = float(np.sum(_c))
                cov_ns_ns_direct += _c

            # Compare universe-histogram-only contributions; subtract terms added
            # outside the cross_cov loop (data_stat_ns and cov-only entries).
            # cov_ns_ns was scaled by pot_scale² in the main loop; cov_ns_ns_direct
            # is built from raw (unscaled) ns_output histograms.  Apply pot_scale²
            # here so both sides are in the same units before comparing.
            cov_ns_ns_syst = (cov_ns_ns
                              - (data_stat_ns if data_stat_ns is not None else 0.0)
                              - cov_Bs_only - cov_Ps_only)
            cov_ns_ns_direct_scaled = cov_ns_ns_direct * pot_scale ** 2
            scale    = np.max(np.abs(cov_ns_ns_syst))
            rel_diff = np.max(np.abs(cov_ns_ns_syst - cov_ns_ns_direct_scaled)) / scale if scale > 0 else 0.0
            if rel_diff > 1e-6:
                warnings.warn(
                    f"cov_ns_ns cross-check failed (max relative diff = {rel_diff:.2e}). "
                    "The on-the-fly combination of Ps_xsec and Bs_rate universe histograms "
                    "differs from ns_output.xsec_syst_dict. "
                    "Verify that ns_output uses the same events as Ps_output + Bs_output.",
                    stacklevel=2,
                )

    return {
        "cov_Bs_Bs":             cov_Bs_Bs,
        "cov_Bs_Bs_constr":      cov_Bs_Bs_constr,
        "cov_ns_ns":             cov_ns_ns,
        "cov_ms_ms":             cov_ms_ms,
        "cov_Ps_Ps":             cov_Ps_Ps,
        "cov_Ps_Bs":             cov_Ps_Bs,
        "cov_Ps_Bs_constr":      cov_Ps_Bs_constr,
        "cov_Bs_nc":             cov_Bs_nc,
        "cov_Ps_nc":             cov_Ps_nc,
        "cov_nc_nc":             cov_nc_nc,
        # Scalar (1-bin) rate-only variances — variable-independent norm percentages.
        "norm_cov_Bs_Bs":        norm_Bs_Bs,
        "norm_cov_Bs_Bs_constr": norm_Bs_Bs_constr,
        "norm_cov_ns_ns":        norm_ns_ns,
        "norm_cov_ms_ms":        norm_ms_ms,
        # Pass inputs through so downstream functions can access them without
        # the caller having to re-supply them.
        "Bs_output":             Bs_output,
        "ns_output":             ns_output,
        "nc_output":             nc_output,
        "pinv_nc_nc":            pinv_nc,
        "pot_scale":             pot_scale,
        # Stored so plot_ccbc_fd_comparison can separate data stat from syst band.
        "data_stat_ns":          data_stat_ns,
        "data_stat_nc":          data_stat_nc,
    }


# ---------------------------------------------------------------------------
# Lightweight rate-only constraint (systs=True path)
# ---------------------------------------------------------------------------


def ccbc_cov_from_universes(
    syst_ps: dict,
    cv_ps: np.ndarray,
    syst_bs: dict,
    cv_bs: np.ndarray,
    syst_nc: dict,
    cv_nc: np.ndarray,
    allowed_keys: Sequence[str] = ("GENIE", "Flux", "Geant4", "MCstat"),
    rcond: float = 1e-10,
    data_stat_nc: np.ndarray | None = None,
    data_stat_ns: np.ndarray | None = None,
    scale: float = 1.0,
) -> dict:
    """Build CCBC covariance blocks from raw universe-histogram dicts (systs=True path).

    A rate-only sibling of :func:`get_ccbc_cov` for use when universe columns
    are already present in the DataFrames (``systs=True``) and calling
    ``get_total_cov`` is not necessary.  All inputs must be in the same
    event-count units (``weights_mc``-weighted, at the same POT).

    Parameters
    ----------
    syst_ps : dict
        Output of :func:`~nueana.syst.get_syst` on the signal-only subset of
        the signal-region DataFrame. Each entry must contain ``'hists'`` with
        shape ``(nbins, nuniv)``.
    cv_ps : np.ndarray, shape (nbins,)
        CV histogram for the signal-only events.
    syst_bs : dict
        Output of :func:`~nueana.syst.get_syst` on the background-only subset.
    cv_bs : np.ndarray, shape (nbins,)
        CV histogram for background-only events.
    syst_nc : dict
        Output of :func:`~nueana.syst.get_syst` on the sideband DataFrame.
    cv_nc : np.ndarray, shape (nbins,)
        CV histogram for sideband events.
    allowed_keys : sequence of str
        Systematic category names to include. Default: GENIE, Flux, Geant4, MCstat.
    rcond : float
        Regularisation cut-off for ``np.linalg.pinv(cov_nc_nc)``. Default 1e-10.
    data_stat_nc : np.ndarray, shape (nbins, nbins), optional
        Poisson data-statistical covariance on n_C; added to ``cov_nc_nc``
        before the pseudoinverse to soften the constraint.
    data_stat_ns : np.ndarray, shape (nbins, nbins), optional
        Poisson data-statistical covariance on n_S; added to ``cov_ms_ms``.
    scale : float, optional
        POT scale factor (``data_pot / mcbnb_pot``).  All covariance blocks and
        ``cv_bs`` / ``cv_nc`` in the returned dict are multiplied by ``scale²`` /
        ``scale`` so that the result is in data-POT² units.  ``data_stat_nc`` and
        ``data_stat_ns`` must already be in data-POT² units when ``scale != 1``.
        Default 1.0 (mcbnb_pot units, matching the input histograms).

    Returns
    -------
    dict
        ``cov_Bs_Bs``, ``cov_Bs_Bs_constr``, ``cov_Ps_Ps``, ``cov_Ps_Bs``,
        ``cov_Ps_Bs_constr``, ``cov_Bs_nc``, ``cov_nc_nc``, ``cov_ns_ns``,
        ``cov_ms_ms`` — covariance blocks in ``scale``² × event-count² units.
        ``pinv_nc_nc`` — pseudoinverse of symmetrised ``cov_nc_nc``.
        ``cv_bs``, ``cv_nc`` — CV arrays scaled by ``scale``, for use by
        :func:`get_constrained_background`.
    """
    cv_ps = np.asarray(cv_ps, dtype=float)
    cv_bs = np.asarray(cv_bs, dtype=float)
    cv_nc = np.asarray(cv_nc, dtype=float)
    nbins = len(cv_nc)

    cov_Ps_Ps = np.zeros((nbins, nbins))
    cov_Bs_Bs = np.zeros((nbins, nbins))
    cov_nc_nc = np.zeros((nbins, nbins))
    cov_Ps_Bs = np.zeros((nbins, nbins))
    cov_Ps_nc = np.zeros((nbins, nbins))
    cov_Bs_nc = np.zeros((nbins, nbins))

    for key in syst_nc:
        if not key_in_allowed(key, allowed_keys):
            continue
        if key not in syst_bs or key not in syst_ps:
            continue
        ps_h = np.asarray(syst_ps[key]["hists"])
        bs_h = np.asarray(syst_bs[key]["hists"])
        nc_h = np.asarray(syst_nc[key]["hists"])
        cov_Ps_Ps += cross_cov(ps_h, cv_ps, ps_h, cv_ps)
        cov_Bs_Bs += cross_cov(bs_h, cv_bs, bs_h, cv_bs)
        cov_nc_nc += cross_cov(nc_h, cv_nc, nc_h, cv_nc)
        cov_Ps_Bs += cross_cov(ps_h, cv_ps, bs_h, cv_bs)
        cov_Ps_nc += cross_cov(ps_h, cv_ps, nc_h, cv_nc)
        cov_Bs_nc += cross_cov(bs_h, cv_bs, nc_h, cv_nc)

    if scale != 1.0:
        s2 = scale ** 2
        cov_Ps_Ps *= s2;  cov_Bs_Bs *= s2;  cov_nc_nc *= s2
        cov_Ps_Bs *= s2;  cov_Ps_nc *= s2;  cov_Bs_nc *= s2
        cv_bs = cv_bs * scale;  cv_nc = cv_nc * scale

    (cov_Bs_Bs_constr, cov_Ps_Bs_constr,
     cov_ms_ms, cov_ns_ns, pinv_nc) = _apply_ccbc_constraint(
        cov_Ps_Ps, cov_Bs_Bs, cov_Ps_Bs, cov_Ps_nc, cov_Bs_nc, cov_nc_nc,
        data_stat_nc=data_stat_nc, data_stat_ns=data_stat_ns, rcond=rcond,
    )

    return {
        "cov_Ps_Ps":        cov_Ps_Ps,
        "cov_Bs_Bs":        cov_Bs_Bs,
        "cov_Bs_Bs_constr": cov_Bs_Bs_constr,
        "cov_Ps_Bs":        cov_Ps_Bs,
        "cov_Ps_Bs_constr": cov_Ps_Bs_constr,
        "cov_Bs_nc":        cov_Bs_nc,
        "cov_nc_nc":        cov_nc_nc,
        "cov_ns_ns":        cov_ns_ns,
        "cov_ms_ms":        cov_ms_ms,
        "pinv_nc_nc":       pinv_nc,
        "cv_bs":            cv_bs,
        "cv_nc":            cv_nc,
    }


def ccbc_cov_from_outputs(
    Ps_output: SystematicsOutput,
    Bs_output: SystematicsOutput,
    nc_output: SystematicsOutput,
    allowed_keys: Sequence[str] = ("GENIE", "Flux", "Geant4", "MCstat"),
    rcond: float = 1e-10,
    data_stat_nc: np.ndarray | None = None,
    data_stat_ns: np.ndarray | None = None,
    scale: float = 1.0,
) -> dict:
    """Build CCBC covariance blocks from SystematicsOutput objects (rate-level).

    A rate-level alternative to :func:`ccbc_cov_from_universes` for use when
    full :class:`~nueana.classes.SystematicsOutput` objects (from
    :func:`~nueana.funcs.get_total_cov`) are available for the three regions.
    Unlike :func:`get_ccbc_cov`, which uses ``xsec_syst_dict`` for the signal
    component (Ps), this function uses ``rate_syst_dict`` for all three — making
    it appropriate for rate-level plots such as :func:`~nueana.plotting.plot_mc_data_ccbc`.

    DetVar entries are rescaled from ``events/sample_pot`` to events at
    ``mcbnb_pot`` before covariance accumulation (same as in :func:`get_ccbc_cov`).
    All three outputs must have been computed for the same variable and bins.

    Parameters
    ----------
    Ps_output : SystematicsOutput
        Full systematics for signal-only events in the signal region
        (``event_type='signal'`` or ``mc_df[signal==0]``).
        ``rate_syst_dict`` must contain universe histograms.
    Bs_output : SystematicsOutput
        Full systematics for background-only events in the signal region
        (``event_type='background'`` or ``mc_df[signal!=0]``).
    nc_output : SystematicsOutput
        Full systematics for the sideband (control-region) sample
        (``select_region='control'``).
    allowed_keys : sequence of str
        Systematic category names to include. Default: GENIE, Flux, Geant4, MCstat.
    rcond : float
        Regularisation cut-off for ``np.linalg.pinv(cov_nc_nc)``. Default 1e-10.
    data_stat_nc : np.ndarray, shape (nbins, nbins), optional
        Poisson data-statistical covariance on n_C; added to ``cov_nc_nc``
        before the pseudoinverse to soften the constraint.
    data_stat_ns : np.ndarray, shape (nbins, nbins), optional
        Poisson data-statistical covariance on n_S; added to ``cov_ms_ms``.

    Returns
    -------
    dict
        Same keys as :func:`ccbc_cov_from_universes`: ``cov_Ps_Ps``,
        ``cov_Bs_Bs``, ``cov_Bs_Bs_constr``, ``cov_Ps_Bs``,
        ``cov_Ps_Bs_constr``, ``cov_Bs_nc``, ``cov_nc_nc``, ``cov_ns_ns``,
        ``cov_ms_ms``, ``pinv_nc_nc``, ``cv_bs``, ``cv_nc``.
        All covariances are in ``scale``² × event-count² units; ``cv_bs``
        and ``cv_nc`` are scaled by ``scale``.  Pass ``data_stat_nc`` /
        ``data_stat_ns`` in the same (data-POT²) units when ``scale != 1``.
    """
    _warn_key_mismatch(set(nc_output.rate_syst_dict), set(Bs_output.rate_syst_dict),
                       "nc_output", "Bs_output")
    _warn_key_mismatch(set(nc_output.rate_syst_dict), set(Ps_output.rate_syst_dict),
                       "nc_output", "Ps_output")

    cv_ps = np.asarray(Ps_output.rate_hist_cv, dtype=float)
    cv_bs = np.asarray(Bs_output.rate_hist_cv, dtype=float)
    cv_nc = np.asarray(nc_output.rate_hist_cv, dtype=float)
    nbins = len(cv_nc)

    cov_Ps_Ps = np.zeros((nbins, nbins))
    cov_Bs_Bs = np.zeros((nbins, nbins))
    cov_nc_nc = np.zeros((nbins, nbins))
    cov_Ps_Bs = np.zeros((nbins, nbins))
    cov_Ps_nc = np.zeros((nbins, nbins))
    cov_Bs_nc = np.zeros((nbins, nbins))

    for key in _iter_shared_keys(nc_output.rate_syst_dict, Bs_output.rate_syst_dict,
                                  allowed_keys, extra_dict=Ps_output.rate_syst_dict):
        ps_h  = np.asarray(Ps_output.rate_syst_dict[key]["hists"])
        bs_h  = np.asarray(Bs_output.rate_syst_dict[key]["hists"])
        nc_h  = np.asarray(nc_output.rate_syst_dict[key]["hists"])
        ps_cv = np.asarray(Ps_output.rate_syst_dict[key].get("hist_cv", cv_ps))
        bs_cv = np.asarray(Bs_output.rate_syst_dict[key].get("hist_cv", cv_bs))
        nc_cv = np.asarray(nc_output.rate_syst_dict[key].get("hist_cv", cv_nc))

        ps_h, ps_cv = _rescale_detvar(ps_h, ps_cv, Ps_output, key)
        bs_h, bs_cv = _rescale_detvar(bs_h, bs_cv, Bs_output, key)
        nc_h, nc_cv = _rescale_detvar(nc_h, nc_cv, nc_output, key)

        cov_Ps_Ps += cross_cov(ps_h, ps_cv, ps_h, ps_cv)
        cov_Bs_Bs += cross_cov(bs_h, bs_cv, bs_h, bs_cv)
        cov_nc_nc += cross_cov(nc_h, nc_cv, nc_h, nc_cv)
        cov_Ps_Bs += cross_cov(ps_h, ps_cv, bs_h, bs_cv)
        cov_Ps_nc += cross_cov(ps_h, ps_cv, nc_h, nc_cv)
        cov_Bs_nc += cross_cov(bs_h, bs_cv, nc_h, nc_cv)

    cov_Bs_Bs += _sum_cov_only(Bs_output.rate_syst_dict, nbins)
    cov_nc_nc += _sum_cov_only(nc_output.rate_syst_dict, nbins)
    cov_Ps_Ps += _sum_cov_only(Ps_output.rate_syst_dict, nbins)

    if scale != 1.0:
        s2 = scale ** 2
        cov_Ps_Ps *= s2;  cov_Bs_Bs *= s2;  cov_nc_nc *= s2
        cov_Ps_Bs *= s2;  cov_Ps_nc *= s2;  cov_Bs_nc *= s2
        cv_bs = cv_bs * scale;  cv_nc = cv_nc * scale

    (cov_Bs_Bs_constr, cov_Ps_Bs_constr,
     cov_ms_ms, cov_ns_ns, pinv_nc) = _apply_ccbc_constraint(
        cov_Ps_Ps, cov_Bs_Bs, cov_Ps_Bs, cov_Ps_nc, cov_Bs_nc, cov_nc_nc,
        data_stat_nc=data_stat_nc, data_stat_ns=data_stat_ns, rcond=rcond,
    )

    return {
        "cov_Ps_Ps":        cov_Ps_Ps,
        "cov_Bs_Bs":        cov_Bs_Bs,
        "cov_Bs_Bs_constr": cov_Bs_Bs_constr,
        "cov_Ps_Bs":        cov_Ps_Bs,
        "cov_Ps_Bs_constr": cov_Ps_Bs_constr,
        "cov_Bs_nc":        cov_Bs_nc,
        "cov_nc_nc":        cov_nc_nc,
        "cov_ns_ns":        cov_ns_ns,
        "cov_ms_ms":        cov_ms_ms,
        "pinv_nc_nc":       pinv_nc,
        "cv_bs":            cv_bs,
        "cv_nc":            cv_nc,
    }


# ---------------------------------------------------------------------------
# Constrained background prediction
# ---------------------------------------------------------------------------


def get_constrained_background(
    ccbc_cov: dict,
    fd_nc_hist: np.ndarray,
) -> np.ndarray:
    """Shift the CV background prediction using the CCBC linear predictor.

    Applies the standard CCBC constraint update:

    .. math::

        \\hat{B}_S = B_S^{\\rm CV}
            + C_{B_S n_C}\\, C_{n_C n_C}^{+}\\, (n_C^{\\rm FD} - n_C^{\\rm CV})

    Works with dicts from both :func:`get_ccbc_cov` (passes ``Bs_output`` and
    ``nc_output`` SystematicsOutput objects) and :func:`ccbc_cov_from_universes`
    (passes ``cv_bs`` and ``cv_nc`` arrays directly).

    Parameters
    ----------
    ccbc_cov : dict
        Output of :func:`get_ccbc_cov` or :func:`ccbc_cov_from_universes`.
    fd_nc_hist : np.ndarray, shape (nbins,)
        Sideband data histogram in the same event-count units as the CV arrays.

    Returns
    -------
    np.ndarray, shape (nbins,)
        Constrained background prediction.  May be negative in extreme
        fake-data scenarios; clamp or inspect as needed.
    """
    if "cv_bs" in ccbc_cov:
        cv_Bs = np.asarray(ccbc_cov["cv_bs"])
        cv_nc = np.asarray(ccbc_cov["cv_nc"])
    else:
        pot_scale = float(ccbc_cov.get("pot_scale", 1.0))
        cv_Bs = np.asarray(ccbc_cov["Bs_output"].rate_hist_cv) * pot_scale
        cv_nc = np.asarray(ccbc_cov["nc_output"].rate_hist_cv) * pot_scale
    shift = ccbc_cov["cov_Bs_nc"] @ ccbc_cov["pinv_nc_nc"] @ (np.asarray(fd_nc_hist) - cv_nc)
    return cv_Bs + shift


def collapse_to_1bin(output: SystematicsOutput) -> SystematicsOutput:
    """Collapse a multi-bin SystematicsOutput to a single reco bin.

    Entries with ``single_bin_hists`` (xsec response, universe hists, or a
    physically-meaningful synthetic +1σ from :func:`nueana.funcs.add_uncertainty`)
    are promoted to ``hists`` in the collapsed entry. Cov-only entries with no
    ``single_bin_hists`` (e.g. ``OffbeamStat``, a per-bin data-statistical error
    with no meaningful single-universe representation) are kept as cov-only and
    picked up by :func:`_sum_cov_only` inside :func:`get_ccbc_cov` — no fake
    cross-region correlation is introduced.

    Parameters
    ----------
    output : SystematicsOutput
        Multi-bin systematics result to collapse.

    Returns
    -------
    SystematicsOutput
        A new object where ``rate_hist_cv``, ``rate_cov``, ``rate_syst_dict``,
        and (when present) ``xsec_syst_dict`` are collapsed to one bin. Other
        fields (``mcbnb_pot``, ``data_pot``, etc.) pass through unchanged.
    """
    def _collapse_syst_dict(syst_dict):
        result = {}
        for key, val in syst_dict.items():
            if "single_bin_hists" in val:
                sb = np.asarray(val["single_bin_hists"]).reshape(1, -1)
                entry = {"hists": sb}
            elif "cov" in val:
                entry = {"cov": np.array([[float(np.sum(val["cov"]))]])}
            else:
                continue
            if "hist_cv" in val:
                entry["hist_cv"] = np.array([np.sum(val["hist_cv"])])
            result[key] = entry
        return result

    new_xsec_syst_dict = (
        _collapse_syst_dict(output.xsec_syst_dict)
        if output.xsec_syst_dict is not None else None
    )
    return _dc_replace(
        output,
        rate_hist_cv=np.array([np.sum(output.rate_hist_cv)]),
        rate_cov=np.array([[np.sum(output.rate_cov)]]),
        rate_syst_dict=_collapse_syst_dict(output.rate_syst_dict),
        xsec_syst_dict=new_xsec_syst_dict,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_ccbc_constraint(
    cov_list: list[dict],
    cov_stat: dict,
    Bs_hist: np.ndarray,
    ns_hist: np.ndarray,
    var_config: VariableConfig,
    list_keys: list[str],
    category_dict_Bs: dict | None = None,
    category_dict_ns: dict | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Four-row panel comparing pre/post-constraint uncertainty for each systematic group.

    Rows from top to bottom:
        1. B_S event rate with pre- and post-constraint error bars
        2. B_S fractional uncertainty ratio bands
        3. n_S (total) event rate with pre- and post-constraint error bars
        4. n_S fractional uncertainty ratio bands

    A hatched band showing the MC-stat-only uncertainty from ``cov_stat`` is
    overlaid on rows 2 and 4 for reference.

    All histogram and covariance inputs must be in the same event-count units
    (i.e. already scaled by the appropriate flux × POT factor).

    Parameters
    ----------
    cov_list         : list of dicts returned by :func:`get_ccbc_cov`, one per column.
                       Each dict must contain ``cov_Bs_Bs``, ``cov_Bs_Bs_constr``,
                       ``cov_ns_ns``, ``cov_ms_ms`` (in event-count^2 units).
    cov_stat         : single :func:`get_ccbc_cov` dict computed with MCstat only,
                       used for the stat-only hatch overlay.
    Bs_hist          : CV background histogram in event-count units.
    ns_hist          : CV total event-rate histogram in event-count units.
    var_config       : VariableConfig for bin edges and axis labels.
    list_keys        : column titles, one per entry in ``cov_list``.  Each key is
                       looked up in the two category dicts to obtain post-constraint
                       highlight colours.
    category_dict_Bs : category style dict used to colour the B_S rows.  Keys are
                       systematic group names; each value must have a ``'color'`` entry.
                       Defaults to ``analysis.category_dict_control``.
    category_dict_ns : category style dict used to colour the n_S rows.
                       Defaults to ``analysis.category_dict_signal``.

    Returns
    -------
    fig, axes  where axes has shape (4, ncols).
    """
    if category_dict_Bs is None or category_dict_ns is None:
        from .analysis import category_dict_control, category_dict_signal
        if category_dict_Bs is None:
            category_dict_Bs = category_dict_control
        if category_dict_ns is None:
            category_dict_ns = category_dict_signal

    ncols      = len(cov_list)
    bins       = var_config.bins
    centers    = var_config.bin_centers
    colors_Bs  = [category_dict_Bs.get(k, {}).get("color", "C0") for k in list_keys]
    colors_ns  = [category_dict_ns.get(k, {}).get("color", "C0") for k in list_keys]

    stat_ratio_Bs = np.sqrt(np.diag(cov_stat["cov_Bs_Bs"])) / Bs_hist
    stat_ratio_ns = np.sqrt(np.diag(cov_stat["cov_ns_ns"])) / ns_hist

    fig = plt.figure(figsize=(4 * ncols, 8))
    gs  = GridSpec(4, ncols, height_ratios=[4, 1, 4, 1], hspace=0.4)

    axes_Bs_main  = [fig.add_subplot(gs[0, i]) for i in range(ncols)]
    axes_Bs_ratio = [fig.add_subplot(gs[1, i]) for i in range(ncols)]
    axes_ns_main  = [fig.add_subplot(gs[2, i]) for i in range(ncols)]
    axes_ns_ratio = [fig.add_subplot(gs[3, i]) for i in range(ncols)]

    for i, (cov, color_Bs, color_ns, key) in enumerate(zip(cov_list, colors_Bs, colors_ns, list_keys)):
        pre_cov_Bs  = cov["cov_Bs_Bs"]
        post_cov_Bs = cov["cov_Bs_Bs_constr"]
        pre_cov_ns  = cov["cov_ns_ns"]
        post_cov_ns = cov["cov_ms_ms"]

        pre_ratio_Bs  = np.sqrt(np.diag(pre_cov_Bs))  / Bs_hist
        post_ratio_Bs = np.sqrt(np.diag(post_cov_Bs)) / Bs_hist
        pre_ratio_ns  = np.sqrt(np.diag(pre_cov_ns))  / ns_hist
        post_ratio_ns = np.sqrt(np.diag(post_cov_ns)) / ns_hist

        label_pre_Bs  = f"Pre-constraint ({_norm_pct(pre_cov_Bs,  Bs_hist):.1f}%)"
        label_post_Bs = f"Post-constraint ({_norm_pct(post_cov_Bs, Bs_hist):.1f}%)"
        label_pre_ns  = f"Pre-constraint ({_norm_pct(pre_cov_ns,  ns_hist):.1f}%)"
        label_post_ns = f"Post-constraint ({_norm_pct(post_cov_ns, ns_hist):.1f}%)"

        _draw_constraint_main_row(
            axes_Bs_main[i], Bs_hist, pre_cov_Bs, post_cov_Bs, cov_stat["cov_Bs_Bs"],
            bins, centers, color_Bs, r"$B_S^{CV}$", label_pre_Bs, label_post_Bs,
            var_config.var_labels[1], var_config.bin_labels, title=key,
        )
        _draw_constraint_ratio_row(
            axes_Bs_ratio[i], pre_ratio_Bs, post_ratio_Bs, stat_ratio_Bs,
            bins, var_config.bin_labels, color_Bs,
        )
        _draw_constraint_main_row(
            axes_ns_main[i], ns_hist, pre_cov_ns, post_cov_ns, cov_stat["cov_ns_ns"],
            bins, centers, color_ns, r"$m_S^{CV}$", label_pre_ns, label_post_ns,
            var_config.var_labels[1], var_config.bin_labels,
        )
        _draw_constraint_ratio_row(
            axes_ns_ratio[i], pre_ratio_ns, post_ratio_ns, stat_ratio_ns,
            bins, var_config.bin_labels, color_ns, xlabel=var_config.var_labels[1],
        )

        axes_Bs_main[i].legend(fontsize=9.5)
        axes_ns_main[i].legend(fontsize=9.5)
        for ax in [axes_Bs_main[i], axes_Bs_ratio[i],
                   axes_ns_main[i], axes_ns_ratio[i]]:
            ax.tick_params(axis="y", labelsize=8)

    axes_Bs_main[0].set_ylabel(r"$B_S$ events")
    axes_Bs_ratio[0].set_ylabel("Ratio")
    axes_ns_main[0].set_ylabel(r"$m_S$ events")
    axes_ns_ratio[0].set_ylabel("Ratio")

    all_axes = np.array([axes_Bs_main, axes_Bs_ratio,
                         axes_ns_main, axes_ns_ratio])
    return fig, all_axes


def plot_ccbc_summary(
    ccbc_cov: dict,
    cov_stat: dict,
    Bs_hist: np.ndarray,
    ns_hist: np.ndarray,
    var_config: VariableConfig,
    color_Bs: str = "C1",
    color_ns: str = "C0",
    figsize: tuple[float, float] = (10, 5),
    axes: np.ndarray | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Two-panel summary of total pre/post-constraint uncertainty reduction.

    Shows the total (all-group summed) pre- and post-constraint uncertainties
    for the background-only (B_S) and total signal-region (n_S) samples.  A
    2 × 2 GridSpec places B_S on the left and n_S on the right, with the main
    histogram row on top and a fractional-uncertainty ratio panel below.

    Complementary to :func:`plot_ccbc_constraint`, which shows per-systematic-
    group breakdowns.  All histogram and covariance inputs must be in the same
    event-count units (i.e. already scaled by the appropriate flux × POT factor).

    The pre-constraint covariances are taken from ``ccbc_cov["cov_Bs_Bs"]`` and
    ``ccbc_cov["cov_ns_ns"]`` — the universe-systematic-only blocks accumulated by
    :func:`get_ccbc_cov` (GENIE, Flux, Geant4, MCstat by default).  These exclude
    det vars and normalization uncertainties.

    Parameters
    ----------
    ccbc_cov : dict returned by :func:`get_ccbc_cov`
        Must contain ``cov_Bs_Bs_constr``, ``cov_ms_ms``, ``Bs_output``, and
        optionally ``ns_output``.
    cov_stat : dict
        Same structure as ``ccbc_cov`` but computed with MC-stat only, for
        the stat-only hatch overlay.
    Bs_hist : np.ndarray, shape (nbins,)
        CV background histogram in event-count units.
    ns_hist : np.ndarray, shape (nbins,)
        CV total event-rate histogram in event-count units.
    var_config : VariableConfig
        Bin edges and axis labels.
    color_Bs : str, default ``"C1"``
        Post-constraint colour for the background-only (B_S) panels.
    color_ns : str, default ``"C0"``
        Post-constraint colour for the signal+background (n_S) panels.
    axes : (2, 2) array-like of Axes, optional
        Pre-existing axes in row-major order
        ``[[bs_main, ns_main], [bs_ratio, ns_ratio]]``.
        A new figure is created if not provided.

    Returns
    -------
    fig : plt.Figure
    axes : np.ndarray, shape (2, 2)
        ``axes[0, 0]`` — B_S main panel
        ``axes[0, 1]`` — n_S main panel
        ``axes[1, 0]`` — B_S ratio panel
        ``axes[1, 1]`` — n_S ratio panel
    """
    bins    = var_config.bins
    centers = var_config.bin_centers

    pre_cov_Bs  = ccbc_cov["cov_Bs_Bs"]
    post_cov_Bs = ccbc_cov["cov_Bs_Bs_constr"]
    pre_cov_ns  = ccbc_cov["cov_ns_ns"]
    post_cov_ns = ccbc_cov["cov_ms_ms"]

    pre_err_Bs  = np.sqrt(np.diag(pre_cov_Bs))
    post_err_Bs = np.sqrt(np.diag(post_cov_Bs))
    pre_err_ns  = np.sqrt(np.diag(pre_cov_ns))
    post_err_ns = np.sqrt(np.diag(post_cov_ns))

    stat_err_Bs = np.sqrt(np.diag(cov_stat["cov_Bs_Bs"]))
    stat_err_ns = np.sqrt(np.diag(cov_stat["cov_ns_ns"]))

    pre_ratio_Bs  = pre_err_Bs  / Bs_hist
    post_ratio_Bs = post_err_Bs / Bs_hist
    pre_ratio_ns  = pre_err_ns  / ns_hist
    post_ratio_ns = post_err_ns / ns_hist
    stat_ratio_Bs = stat_err_Bs / Bs_hist
    stat_ratio_ns = stat_err_ns / ns_hist

    label_pre_Bs  = f"Pre-constraint ({_norm_pct(pre_cov_Bs,  Bs_hist):.1f}%)"
    label_post_Bs = f"Post-constraint ({_norm_pct(post_cov_Bs, Bs_hist):.1f}%)"
    label_pre_ns  = f"Pre-constraint ({_norm_pct(pre_cov_ns,  ns_hist):.1f}%)"
    label_post_ns = f"Post-constraint ({_norm_pct(post_cov_ns, ns_hist):.1f}%)"

    if axes is None:
        fig = plt.figure(figsize=figsize)
        gs  = GridSpec(2, 2, height_ratios=[4, 1], hspace=0.2, wspace=0.25)
        ax_bs_main  = fig.add_subplot(gs[0, 0])
        ax_ns_main  = fig.add_subplot(gs[0, 1])
        ax_bs_ratio = fig.add_subplot(gs[1, 0])
        ax_ns_ratio = fig.add_subplot(gs[1, 1])
        axes = np.array([[ax_bs_main, ax_ns_main], [ax_bs_ratio, ax_ns_ratio]])
    else:
        axes = np.asarray(axes)
        fig  = axes[0, 0].get_figure()
        ax_bs_main,  ax_ns_main  = axes[0, 0], axes[0, 1]
        ax_bs_ratio, ax_ns_ratio = axes[1, 0], axes[1, 1]

    # B_S main panel
    ax_bs_main.stairs(Bs_hist, bins, color="black", label=r"$B_S^{CV}$")
    ax_bs_main.errorbar(centers, Bs_hist, yerr=pre_err_Bs,
                        fmt=".", capsize=3, color="black", label=label_pre_Bs)
    ax_bs_main.errorbar(centers, Bs_hist, yerr=post_err_Bs,
                        fmt=".", capsize=3, color=color_Bs, label=label_post_Bs)
    ax_bs_main.fill_between(
        x=bins,
        y1=_prepend_first(Bs_hist - stat_err_Bs),
        y2=_prepend_first(Bs_hist + stat_err_Bs),
        step="pre", facecolor="none",
        edgecolor=mpl.colors.to_rgba("gray", 0.5), lw=0, hatch="////",
        label="MC stat only",
    )
    # ax_bs_main.set_title("Background only")
    ax_bs_main.set_ylabel("Events")
    ax_bs_main.legend(fontsize=9)
    ax_bs_main.set_xticks(bins)
    ax_bs_main.set_xticklabels(var_config.bin_labels, fontsize=8)

    # n_S main panel
    ax_ns_main.stairs(ns_hist, bins, color="black", label=r"$m_S^{CV}$")
    ax_ns_main.errorbar(centers, ns_hist, yerr=pre_err_ns,
                        fmt=".", capsize=3, color="black", label=label_pre_ns)
    ax_ns_main.errorbar(centers, ns_hist, yerr=post_err_ns,
                        fmt=".", capsize=3, color=color_ns, label=label_post_ns)
    ax_ns_main.fill_between(
        x=bins,
        y1=_prepend_first(ns_hist - stat_err_ns),
        y2=_prepend_first(ns_hist + stat_err_ns),
        step="pre", facecolor="none",
        edgecolor=mpl.colors.to_rgba("gray", 0.5), lw=0, hatch="////",
        label="MC stat only",
    )
    # ax_ns_main.set_title("Signal + Background")
    ax_ns_main.set_ylabel("Events")
    ax_ns_main.legend(fontsize=9)
    ax_ns_main.set_xticks(bins)
    ax_ns_main.set_xticklabels(var_config.bin_labels, fontsize=8)

    # B_S ratio panel
    _draw_step_band(ax_bs_ratio, bins, pre_ratio_Bs, color="gray", alpha=0.3)
    _draw_step_band(ax_bs_ratio, bins, post_ratio_Bs, color=color_Bs, alpha=0.5)
    _draw_step_band(ax_bs_ratio, bins, stat_ratio_Bs, facecolor="none", edgecolor="gray", hatch="//")
    ax_bs_ratio.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.7)
    ax_bs_ratio.set_ylabel("Ratio")
    ax_bs_ratio.set_xlabel(var_config.var_labels[1])
    ax_bs_ratio.set_xticks(bins)
    ax_bs_ratio.set_xticklabels(var_config.bin_labels, fontsize=8)

    # n_S ratio panel
    _draw_step_band(ax_ns_ratio, bins, pre_ratio_ns, color="gray", alpha=0.3)
    _draw_step_band(ax_ns_ratio, bins, post_ratio_ns, color=color_ns, alpha=0.5)
    _draw_step_band(ax_ns_ratio, bins, stat_ratio_ns, facecolor="none", edgecolor="gray", hatch="//")
    ax_ns_ratio.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.7)
    ax_ns_ratio.set_ylabel("Ratio")
    ax_ns_ratio.set_xlabel(var_config.var_labels[1])
    ax_ns_ratio.set_xticks(bins)
    ax_ns_ratio.set_xticklabels(var_config.bin_labels, fontsize=8)

    # Shared y-limits across the two columns
    y0 = min(ax_bs_main.get_ylim()[0],  ax_ns_main.get_ylim()[0])
    y1 = max(ax_bs_main.get_ylim()[1],  ax_ns_main.get_ylim()[1])
    ax_bs_main.set_ylim(y0, y1)
    ax_ns_main.set_ylim(y0, y1)

    r0 = min(ax_bs_ratio.get_ylim()[0], ax_ns_ratio.get_ylim()[0])
    r1 = max(ax_bs_ratio.get_ylim()[1], ax_ns_ratio.get_ylim()[1])
    ax_bs_ratio.set_ylim(r0, r1)
    ax_ns_ratio.set_ylim(r0, r1)

    for ax in axes.flat:
        ax.tick_params(axis="y", labelsize=8)

    return fig, axes


def plot_ccbc_fd_comparison(
    ccbc_cov: dict,
    fd_nc_hist: np.ndarray,
    fd_ns_hist: np.ndarray,
    fd_Bs_hist: np.ndarray,
    ns_hist: np.ndarray,
    var_config: VariableConfig,
    axes: np.ndarray | None = None,
    color_pre: str = "C3",
    color_post: str = "C0",
) -> tuple[plt.Figure, np.ndarray, dict]:
    """Two-panel comparison of unconstrained and constrained predictions vs fake data.

    Left panel shows the unconstrained total signal-region prediction
    (labelled :math:`n_S`); right panel shows the CCBC-constrained prediction
    (labelled :math:`m_S`).  Each panel contains:

    * A filled ±1σ systematic uncertainty band around the prediction.
    * A dash-dot line for the background prediction (B_S^CV on the left;
      B̂_S on the right).
    * A dashed gray line for the true reweighted background (``fd_Bs_hist``).
    * Errorbar points for the fake-data total (``fd_ns_hist``), labelled :math:`D_S`.
    * A chi-squared text annotation placed outside the legend.

    All inputs must be in **absolute event-count units at mcbnb_pot**
    (``weights_mc`` summed, no flux division), consistent with
    :class:`~nueana.classes.SystematicsOutput` and the outputs of
    :func:`~nueana.fdt.make_fake_data_hists`.

    Parameters
    ----------
    ccbc_cov : dict
        Output of :func:`get_ccbc_cov`.  Must contain ``Bs_output``,
        ``cov_Bs_nc``, ``pinv_nc_nc``, ``cov_ns_ns``, and ``cov_ms_ms``.
    fd_nc_hist : np.ndarray, shape (nbins,)
        Fake-data control-region histogram in absolute event-count units at mcbnb_pot.
        Passed to :func:`get_constrained_background` to derive B̂_S.
        Use ``fd_nc`` from :func:`~nueana.fdt.make_fake_data_hists`.
    fd_ns_hist : np.ndarray, shape (nbins,)
        Fake-data total signal-region histogram in absolute event-count units at mcbnb_pot
        (before background subtraction).  Plotted as :math:`D_S`.
        Use ``fd_ns`` from :func:`~nueana.fdt.make_fake_data_hists`.
    fd_Bs_hist : np.ndarray, shape (nbins,)
        True reweighted background histogram in absolute event-count units at mcbnb_pot.
        Plotted as the "true background" reference line.
        Use ``fd_Bs`` from :func:`~nueana.fdt.make_fake_data_hists`.
    ns_hist : np.ndarray, shape (nbins,)
        CV total signal-region prediction (P_S + B_S) in absolute event-count units at
        mcbnb_pot (e.g. ``ns_output.rate_hist_cv``).
    var_config : VariableConfig
        Bin edges and axis labels.
    axes : array-like of two Axes, optional
        Pre-existing (2,) axes array.  A new figure with ``sharey=True`` is
        created if not provided.
    color_pre : str, default ``"C3"``
        Colour for the unconstrained prediction and its band.
    color_post : str, default ``"C0"``
        Colour for the constrained prediction and its band.

    Returns
    -------
    fig : plt.Figure
    axes : np.ndarray, shape (2,)
        ``axes[0]`` — unconstrained (:math:`n_S`) panel
        ``axes[1]`` — constrained (:math:`m_S`) panel
    result : dict
        ``chisq_pre``      — χ² of the unconstrained prediction vs ``fd_ns_hist``
        ``chisq_post``     — χ² of the constrained prediction vs ``fd_ns_hist``
        ``ndof``           — number of bins used as the χ² degrees of freedom
        ``constrained_ns`` — constrained total prediction in absolute event-count units
        ``constrained_Bs`` — constrained background prediction in absolute event-count units
    """
    if "cv_bs" in ccbc_cov:
        Bs_cv = np.asarray(ccbc_cov["cv_bs"])
    else:
        Bs_cv = np.asarray(ccbc_cov["Bs_output"].rate_hist_cv) * float(ccbc_cov.get("pot_scale", 1.0))
    constrained_Bs = get_constrained_background(ccbc_cov, fd_nc_hist)
    constrained_ns = ns_hist + (constrained_Bs - Bs_cv)

    cov_pre  = np.asarray(ccbc_cov["cov_ns_ns"])
    cov_post = np.asarray(ccbc_cov["cov_ms_ms"])

    # If data_stat_ns was passed to get_ccbc_cov it is baked into cov_ns_ns /
    # cov_ms_ms.  Strip it out so the band shows MC syst only and the data
    # points carry the Poisson error bars instead.
    _data_stat = ccbc_cov.get("data_stat_ns")
    if _data_stat is not None:
        _data_stat = np.asarray(_data_stat)
        cov_pre_syst  = cov_pre  - _data_stat
        cov_post_syst = cov_post - _data_stat
        data_err = np.sqrt(np.diag(_data_stat))
    else:
        cov_pre_syst  = cov_pre
        cov_post_syst = cov_post
        data_err = None

    err_pre  = np.sqrt(np.diag(cov_pre_syst))
    err_post = np.sqrt(np.diag(cov_post_syst))

    chisq_pre  = chi_squared(fd_ns_hist - ns_hist,        cov_pre)
    chisq_post = chi_squared(fd_ns_hist - constrained_ns, cov_post)
    ndof = len(ns_hist)

    bins    = var_config.bins
    centers = var_config.bin_centers

    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    else:
        axes = np.asarray(axes)
        fig  = axes[0].get_figure()

    panels = [
        dict(ax=axes[0], pred=ns_hist,        err=err_pre,  Bs_pred=Bs_cv,
             Bs_label=r"$B_S^{\rm CV}$",      chisq=chisq_pre,  color=color_pre,
             title="unconstrained", label=r"$n_S = \phi_S^{\rm CV} + B_S^{\rm CV}$",    sub="pre"),
        dict(ax=axes[1], pred=constrained_ns, err=err_post, Bs_pred=constrained_Bs,
             Bs_label=r"$B_S^{\rm constr}$",  chisq=chisq_post, color=color_post,
             title="constrained",   label=r"$m_S = \phi_S^{\rm CV} + B_S^{\rm constr}$", sub="post"),
    ]
    for p in panels:
        p["ax"].set_title(p["title"], fontsize=12)
        p["ax"].stairs(p["pred"], bins, color=p["color"], lw=1.5, label=p["label"])
        p["ax"].fill_between(
            bins, _prepend_first(p["pred"] - p["err"]), _prepend_first(p["pred"] + p["err"]),
            step="pre", color=p["color"], alpha=0.25,
            label=r"MC stat.+syst.",
        )
        p["ax"].stairs(p["Bs_pred"], bins, color=p["color"],  lw=1.2, ls="-.", label=p["Bs_label"])
        p["ax"].stairs(fd_Bs_hist,   bins, color="gray",      lw=1.2, ls="--", label=r"true $B_S$")
        p["ax"].errorbar(centers, fd_ns_hist, yerr=data_err, fmt="ko", ms=5, label=r"$D_S$")
        p["ax"].set_xlabel(var_config.var_labels[1])
        p["ax"].set_xticks(bins)
        p["ax"].set_xticklabels(var_config.bin_labels)
        p["ax"].tick_params(axis="y", labelsize=8)
        p["ax"].legend(fontsize=9)

    axes[0].set_ylabel("Events")
    axes[1].tick_params(axis="y", labelleft=True)

    # Anchor chi-squared annotations just below each legend using the rendered
    # bounding box — mirrors the plot_mc_data pattern in plotting.py.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for p in panels:
        ax = p["ax"]
        leg = ax.get_legend()
        if leg is not None:
            bb           = leg.get_window_extent(renderer).transformed(ax.transAxes.inverted())
            anchor_right = bb.x0 > 0.5
            ann_x        = bb.x1 if anchor_right else bb.x0
            ann_y        = bb.y0
            ann_ha       = "right" if anchor_right else "left"
        else:
            ann_x, ann_y, ann_ha = 0.97, 0.55, "right"
        ax.annotate(
            _chisq_str(p["chisq"], p["sub"], ndof),
            xy=(ann_x, ann_y),
            xycoords=ax.transAxes,
            xytext=(0, -4),
            textcoords="offset points",
            ha=ann_ha, va="top", 
        )

    return fig, axes, {
        "chisq_pre":      chisq_pre,
        "chisq_post":     chisq_post,
        "ndof":           ndof,
        "constrained_ns": constrained_ns,
        "constrained_Bs": constrained_Bs,
    }


def plot_ccbc_blocks(
    Bs_output: SystematicsOutput,
    nc_output: SystematicsOutput,
    allowed_keys: Sequence[str],
    var: str = "",
    axes: np.ndarray | None = None,
    ccbc_cov: dict | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Heatmaps of the (B_S, n_C) block covariance and correlation matrices.

    Assembles the 2-block covariance matrix from the B_S × B_S, n_C × n_C,
    and B_S × n_C cross-covariance blocks, then renders side-by-side seaborn
    heatmaps of the fractional covariance and the linear correlation matrix.

    Parameters
    ----------
    Bs_output   : SystematicsOutput for the signal-region background sample.
    nc_output   : SystematicsOutput for the control-region sample.
    allowed_keys: systematic key substrings to include (e.g. ``["GENIE"]``).
                  Ignored when ``ccbc_cov`` is provided.
    var         : short label appended to axis annotations, e.g. ``"energy"``.
    axes        : optional (2,) array of pre-created Axes; a new figure is
                  created if not provided.
    ccbc_cov    : optional output of :func:`get_ccbc_cov`.  When provided the
                  precomputed ``cov_Bs_Bs``, ``cov_nc_nc``, and ``cov_Bs_nc``
                  blocks are used directly, skipping the accumulation loop.

    Returns
    -------
    fig, axes   where axes has shape (2,).
    """
    nbins = len(Bs_output.rate_hist_cv)

    if ccbc_cov is not None:
        cov_Bs_Bs = ccbc_cov["cov_Bs_Bs"]
        cov_nc_nc = ccbc_cov["cov_nc_nc"]
        cov_Bs_nc = ccbc_cov["cov_Bs_nc"]
    else:
        _warn_key_mismatch(set(nc_output.rate_syst_dict), set(Bs_output.rate_syst_dict), "nc_output", "Bs_output")
        cov_Bs_nc = np.zeros((nbins, nbins))
        cov_nc_nc = np.zeros((nbins, nbins))
        cov_Bs_Bs = np.zeros((nbins, nbins))
        for key in _iter_shared_keys(nc_output.rate_syst_dict, Bs_output.rate_syst_dict, allowed_keys):
            Bs_h  = Bs_output.rate_syst_dict[key]["hists"]
            nc_h  = nc_output.rate_syst_dict[key]["hists"]
            Bs_cv = np.asarray(Bs_output.rate_syst_dict[key].get("hist_cv", Bs_output.rate_hist_cv))
            nc_cv = np.asarray(nc_output.rate_syst_dict[key].get("hist_cv", nc_output.rate_hist_cv))
            Bs_h, Bs_cv = _rescale_detvar(Bs_h, Bs_cv, Bs_output, key)
            nc_h, nc_cv = _rescale_detvar(nc_h, nc_cv, nc_output, key)
            cov_Bs_nc += cross_cov(Bs_h, Bs_cv, nc_h, nc_cv)
            cov_Bs_Bs += cross_cov(Bs_h, Bs_cv, Bs_h, Bs_cv)
            cov_nc_nc += cross_cov(nc_h, nc_cv, nc_h, nc_cv)
        cov_Bs_Bs += _sum_cov_only(Bs_output.rate_syst_dict, nbins)
        cov_nc_nc += _sum_cov_only(nc_output.rate_syst_dict, nbins)

    combined_hist     = np.concatenate((Bs_output.rate_hist_cv, nc_output.rate_hist_cv))
    combined_cov      = _construct_full_cov(cov_Bs_Bs, cov_nc_nc, cov_Bs_nc)
    combined_frac_cov = get_fractional_covariance(combined_cov, combined_hist)
    combined_corr     = get_corr_from_cov(combined_cov)

    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        plt.subplots_adjust(wspace=0.3)
    else:
        fig = axes[0].get_figure()

    sns.heatmap(combined_frac_cov, cmap="crest", ax=axes[0],
                annot=True, fmt=".2f", annot_kws={"fontsize": 8},
                cbar_kws={"label": "Fractional Covariance"})
    sns.heatmap(combined_corr, cmap="Spectral", ax=axes[1],
                annot=True, fmt=".2f", annot_kws={"fontsize": 8},
                cbar_kws={"label": "Correlation"}, vmin=-1, vmax=1)

    _annotate_block_axes(axes, nbins=nbins, var=var)
    return fig, axes


def plot_ccbc_key_correlations(
    Bs_output: SystematicsOutput,
    nc_output: SystematicsOutput,
    allowed_keys: Sequence[str] = ("GENIE",),
    sort_by: str = "correlation",
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes, object]:
    """Per-key normalization-level correlation between signal-region background and sideband.

    For each systematic key that matches ``allowed_keys`` and is present in both
    outputs, sums universe histogram fluctuations across bins to obtain a scalar
    per universe, then computes the Pearson correlation between B_S and n_C
    across universes.  A correlation near +1 means the knob shifts both regions
    together (CCBC can constrain it); near 0 means the two regions respond
    independently (CCBC provides no constraint).

    Parameters
    ----------
    Bs_output : SystematicsOutput
        Signal-region background-only systematics output.
    nc_output : SystematicsOutput
        Sideband (control-region) systematics output.
    allowed_keys : sequence of str, default ``("GENIE",)``
        Key substrings to include — passed to :func:`~nueana.syst.key_in_allowed`.
    sort_by : ``"correlation"`` or ``"unc_norm_Bs"``
        Bar ordering. ``"correlation"`` (default) puts the least-correlated
        keys first, making it easy to spot knobs that won't be constrained.
        ``"unc_norm_Bs"`` orders by the B_S normalization uncertainty, putting
        the most impactful knobs first.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into. A new figure is created if not provided.

    Returns
    -------
    fig : plt.Figure
    ax  : plt.Axes
    df  : pd.DataFrame
        Per-key table with columns ``key``, ``correlation``, ``unc_norm_Bs``,
        ``unc_norm_nc``.  Useful for further inspection.
    """
    N_Bs = float(np.sum(Bs_output.rate_hist_cv))
    N_nc = float(np.sum(nc_output.rate_hist_cv))

    records = []
    for key in _iter_shared_keys(nc_output.rate_syst_dict, Bs_output.rate_syst_dict, allowed_keys):
        Bs_h  = np.asarray(Bs_output.rate_syst_dict[key]["hists"])  # (nbins, nuniv)
        nc_h  = np.asarray(nc_output.rate_syst_dict[key]["hists"])
        Bs_cv = np.asarray(Bs_output.rate_syst_dict[key].get("hist_cv", Bs_output.rate_hist_cv))
        nc_cv = np.asarray(nc_output.rate_syst_dict[key].get("hist_cv", nc_output.rate_hist_cv))
        # Correlation is scale-invariant; rescaling is needed only so unc_norm_Bs is dimensionless.
        Bs_h, Bs_cv = _rescale_detvar(Bs_h, Bs_cv, Bs_output, key)
        nc_h, nc_cv = _rescale_detvar(nc_h, nc_cv, nc_output, key)

        # scalar fluctuation per universe: sum bins, subtract CV total
        delta_Bs = Bs_h.sum(axis=0) - Bs_cv.sum()   # shape (nuniv,)
        delta_nc = nc_h.sum(axis=0) - nc_cv.sum()

        corr = float(np.corrcoef(delta_Bs, delta_nc)[0, 1]) if delta_Bs.std() > 0 and delta_nc.std() > 0 else 0.0

        cov_Bs = cross_cov(Bs_h, Bs_cv, Bs_h, Bs_cv)
        cov_nc = cross_cov(nc_h, nc_cv, nc_h, nc_cv)
        unc_norm_Bs = float(np.sqrt(max(np.sum(cov_Bs), 0.0))) / N_Bs if N_Bs > 0 else 0.0
        unc_norm_nc = float(np.sqrt(max(np.sum(cov_nc), 0.0))) / N_nc if N_nc > 0 else 0.0

        records.append({"key": key, "correlation": corr,
                        "unc_norm_Bs": unc_norm_Bs, "unc_norm_nc": unc_norm_nc})

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No keys matched allowed_keys in both Bs_output and nc_output.")

    ascending = sort_by == "correlation"
    df = df.sort_values(sort_by, ascending=ascending).reset_index(drop=True)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(df))))
    else:
        fig = ax.get_figure()

    colors = [plt.cm.RdYlGn(0.1 + 0.8 * (c + 1) / 2) for c in df["correlation"]]
    bars = ax.barh(df["key"], df["correlation"], color=colors, edgecolor="none")

    # annotate each bar with unc_norm_Bs
    for bar, unc in zip(bars, df["unc_norm_Bs"]):
        x = bar.get_width()
        ax.text(
            x + 0.01 if x >= 0 else x - 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{unc:.1%}",
            va="center", ha="left" if x >= 0 else "right", fontsize=7, color="dimgray",
        )

    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlim(-1.1, 1.3)
    ax.set_xlabel(r"Pearson $\rho$  (B$_S$ vs $n_C$, normalization)")
    ax.set_title(f"Per-key B$_S$–$n_C$ correlation  [{', '.join(allowed_keys)}]")
    ax.tick_params(axis="y", labelsize=8)

    sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=mpl.colors.Normalize(-1, 1))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label=r"$\rho$", fraction=0.03, pad=0.02)

    return fig, ax, df
