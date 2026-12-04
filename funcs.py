from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field, replace

from .utils import ensure_lexsorted, apply_event_mask
from .io import load_dfs
from .selection import select
from .selection import select_sideband
from .utils import get_hist1d
from .syst import calc_matrices, get_syst, get_syst_df, get_detvar_systs
from .syst import _classify_category, _KEY_EXTRACTORS
from .detvar import load_detvar_dict
from .classes import SystematicsOutput, SystematicsInput, XSecInputs
from .analysis import signal_dict, POT_NORM_UNC, NTARGETS_UNC
from .preprocess import preprocess_mc, add_pi0
from . import config

__all__ = [
    'get_corr_from_cov',
    'get_fractional_covariance',
    'chi_squared',
    'format_chisq_label',
    'add_uncertainty',
    'add_fractional_uncertainty',
    'add_beam_exposure_unc',
    'add_ntargets_unc',
    'add_offbeam_stat_unc',
    'add_cosmic_unc',
    'drop_uncertainty',
    'drop_uncertainties',
    'get_intime_cov',
    'get_total_cov',
    'load_detvar_dicts',
    'get_data_mc_ratio'
]


def get_corr_from_cov(cov):
    sigma = np.sqrt(np.diag(cov))
    denom = np.outer(sigma, sigma)

    corr = np.divide(
        cov,
        denom,
        out=np.zeros_like(cov, dtype=float),
        where=denom > 0
    )

    # where=denom>0 leaves diagonal at 0 when a bin has zero variance; force to 1.
    np.fill_diagonal(corr, 1.0)
    return corr

def get_fractional_covariance(cov, rate_hist_cv):
    rate_hist_cv = np.asarray(rate_hist_cv)
    denom = np.outer(rate_hist_cv, rate_hist_cv)

    frac_cov = np.divide(
        cov,
        denom,
        out=np.zeros_like(cov, dtype=float),
        where=denom > 0
    )
    return frac_cov


def chi_squared(diff: np.ndarray, cov: np.ndarray) -> float:
    """Chi-squared statistic from a residual vector and covariance matrix.

    Parameters
    ----------
    diff : np.ndarray, shape (n,)
        Residual vector (e.g. smeared_prediction − unfolded, or cv − data).
    cov : np.ndarray, shape (n, n)
        Full covariance matrix. Must be invertible; raises LinAlgError otherwise.

    Returns
    -------
    float
        chi^2 = diff^T @ inv(cov) @ diff
    """
    return float(diff @ np.linalg.inv(cov) @ diff)


def format_chisq_label(
    label: str,
    chisq: float,
    ndof: int,
    prefix: str = "",
    sep: str = "\n",
) -> str:
    """Legend label with χ²/dof and p-value when scipy is available.

    ``sep`` separates the label from the χ² text; pass e.g. ``sep="  "`` for a
    single-line label (``functools.partial(format_chisq_label, sep="  ")``
    works as a ``chisq_label_fmt`` callback).
    """
    base = prefix + label + sep + rf"$\chi^2$/dof={chisq:.1f}/{ndof}"
    try:
        from scipy.stats import chi2 as _chi2
        pval = 1.0 - _chi2.cdf(chisq, df=ndof)
        return base + f", $p$={pval:.2g}"
    except Exception:
        return base


def _sum_covs(syst_dict, n_bins):
    return sum((e["cov"] for e in syst_dict.values()),
               start=np.zeros((n_bins, n_bins)))


@dataclass
class _Acc:
    """Per-target accumulator: syst dict, running covariance, and frame list."""
    n_bins: int
    syst_dict: dict = field(default_factory=dict)
    frames: list = field(default_factory=list)
    total_cov: np.ndarray = field(init=False)

    def __post_init__(self):
        self.total_cov = np.zeros((self.n_bins, self.n_bins))

    def absorb(self, syst_dict, cov, df):
        self.syst_dict.update(syst_dict)
        self.total_cov += cov
        self.frames.append(df)

    def syst_df(self, empty_template):
        return pd.concat(self.frames, ignore_index=True) if self.frames else empty_template.copy()


def _collect_systs(indf, reco_var, bins, mcbnb_pot, hist_cv, xsec_inputs=None):
    syst_dict = get_syst(reco_df=indf, reco_var=reco_var, bins=bins,
                         mcbnb_pot=mcbnb_pot, xsec_inputs=xsec_inputs)
    return syst_dict, _sum_covs(syst_dict, hist_cv.size), get_syst_df([syst_dict], hist_cv)


def _collect_detvar_systs(detvar_dict, reco_var, bins, event_type, cuts, select_kwargs,
                          rate_hist_cv, xsec_hist_cv=None, mcbnb_pot=1.0):
    # 'cov' rescaled to events² at mcbnb_pot; 'hists'/'hist_cv' left raw
    # (ccbc.py:_rescale_detvar applies mcbnb_pot at cross_cov time).
    # 'single_bin_unc' is a sigma (units of events), so scales linearly.
    # 'single_bin_hists' is a rate (events), also scales linearly, but its
    # companion 'hist_cv' is left raw so the scaled hists must be paired with
    # a scaled cv when consumed; here we leave it raw for parity with 'hists'.
    raw_dict = get_detvar_systs(detvar_dict, reco_var, bins,
                                event_type=event_type, cuts=cuts, **select_kwargs)
    syst_dict = {
        k: {**v,
            'cov': v['cov'] * mcbnb_pot ** 2,
            'single_bin_unc': v.get('single_bin_unc', 0.0) * mcbnb_pot}
        for k, v in raw_dict.items()
    }
    rate_df = get_syst_df([syst_dict], rate_hist_cv)
    xsec_df = get_syst_df([syst_dict], xsec_hist_cv) if xsec_hist_cv is not None else None
    return syst_dict, _sum_covs(syst_dict, rate_hist_cv.size), rate_df, xsec_df


def load_detvar_dicts(detvar_files=None):
    """Load and combine detector variation dictionaries from HDF5 files.

    Load this once per session and pass the result directly to
    :func:`get_total_cov` via its ``detvar_dict`` parameter to avoid
    re-loading on every call (which can take minutes).

    Parameters
    ----------
    detvar_files : list of str, optional
        Paths to detvar HDF5 files. Defaults to ``config.DETVAR_DICT_FILES``.

    Returns
    -------
    dict
        Combined detector variation dictionary.
    """
    if detvar_files is None:
        detvar_files = config.DETVAR_DICT_FILES

    combined_dict = {}
    for detvar_file in detvar_files:
        combined_dict.update(load_detvar_dict(detvar_file))

    return combined_dict


def add_uncertainty(
    result: SystematicsOutput,
    cov: np.ndarray,
    key: str,
    category: str | None = None,
    subcategory: str | None = None,
    target: str = "both",
    unc: np.ndarray | None = None,
    hists: np.ndarray | None = None,
    sum_value: float | None = None,
    sum_value_xsec: float | None = None,
):
    """
    Add a user-defined covariance contribution to a SystematicsOutput.

    The same absolute covariance ``cov`` is recorded under both the rate and
    xsec syst dicts (when ``target="both"``). The reported per-bin fractional
    uncertainties (``unc_diag``) and normalization fractions (``unc_norm``)
    are computed against the appropriate denominator:
    ``rate_hist_cv`` for the rate row and ``xsec_hist_cv`` for the xsec row.

    Parameters
    ----------
    result
        Existing systematics result object.
    cov
        Covariance matrix contribution to add. Must match (nbins, nbins).
    key
        Dictionary/dataframe key label for the new source.
    category
        Category label for the dataframe entry. Defaults to `key`.
    target
        Where to apply this uncertainty: "rate", "xsec", or "both".
    unc
        Optional per-bin fractional uncertainty array for the RATE row
        (``unc_diag`` column). Defaults to sqrt(diag(cov))/rate_hist_cv.
    sum_value
        Optional normalization fraction for the RATE row (``unc_norm`` column).
        Defaults to sqrt(sum_ij cov[i,j]) / sum(rate_hist_cv).
    sum_value_xsec
        Optional normalization fraction for the XSEC row.
        Defaults to sqrt(sum_ij cov[i,j]) / sum(xsec_hist_cv).
    subcategory
        Subcategory label for the dataframe entry. Defaults to ``category``.
        Use to distinguish entries within the same category (e.g. key="OffbeamStat"
        with category="MCstat", subcategory="OffbeamStat").
    hists
        Optional universe histogram array stored in the systematic dictionary
        under the ``hists`` key (same array in both rate and xsec entries).
        Shape must be (nbins, nuniverses) or (nbins,).
        Each syst dict entry also always receives a ``hist_cv`` key containing
        the per-target central-value histogram (``rate_hist_cv`` or ``xsec_hist_cv``).
    """
    if not key:
        raise ValueError("key must be a non-empty string")
    if target not in {"rate", "xsec", "both"}:
        raise ValueError("target must be one of: 'rate', 'xsec', 'both'")
    if category is None:
        category = key
    if subcategory is None:
        subcategory = category

    rate_hist_cv = np.asarray(result.rate_hist_cv, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (rate_hist_cv.size, rate_hist_cv.size):
        raise ValueError(
            f"cov shape {cov.shape} does not match expected {(rate_hist_cv.size, rate_hist_cv.size)}"
        )

    if target in {"xsec", "both"} and not result.has_xsec:
        raise ValueError("xsec covariance is not available in this SystematicsOutput")

    if hists is not None:
        hists = np.asarray(hists, dtype=float)
        if hists.ndim == 1:
            hists = hists.reshape(-1, 1)
        if hists.ndim != 2 or hists.shape[0] != rate_hist_cv.size:
            raise ValueError(
                f"hists must have shape (nbins, nuniverses); got {hists.shape} for nbins={rate_hist_cv.size}"
            )

    def _default_unc(cv):
        return np.divide(np.sqrt(np.diag(cov)), cv,
                         out=np.zeros_like(cv, dtype=float), where=cv > 0)

    def _default_sum_value(cv):
        cov_sum = max(0.0, float(np.sum(cov)))
        n_tot = float(np.sum(cv))
        return float(np.sqrt(cov_sum) / n_tot) if n_tot > 0 else 0.0

    def _make_row(unc_arr, sum_val):
        return pd.DataFrame({
            "key": [key],
            "category": [category],
            "subcategory": [subcategory],
            "unc_diag": [unc_arr],
            "unc_diag_avg": [float(np.mean(unc_arr))],
            "unc_norm": [sum_val],
            "top5": [False],
        })

    def _make_entry(cv, single_bin_unc_override=None):
        sbu = (single_bin_unc_override
               if single_bin_unc_override is not None
               else float(np.sqrt(max(0.0, float(cov.sum())))))
        entry = {
            "cov": cov,
            "cov_frac": get_fractional_covariance(cov, cv),
            "corr": get_corr_from_cov(cov),
            "hist_cv": cv,
            "single_bin_unc": sbu,
        }
        if hists is not None:
            entry["hists"] = hists
            # Synthesize a single +1σ universe consistent with this entry's own
            # hist_cv and single_bin_unc. Guarantees
            # Var(single_bin_hists - hist_cv.sum()) == single_bin_unc² regardless
            # of whether 'hists' was provided in rate- or xsec-scale (Cosmic passes
            # rate-scale intime_hists but is stored in both rate and xsec dicts).
            # Only added when 'hists' was provided: cov-only entries (data-stat
            # uncertainties like OffbeamStat) intentionally have no
            # 'single_bin_hists', so downstream code treats them via cov summation
            # and does not fake correlations across CCBC regions.
            entry["single_bin_hists"] = np.array([[float(cv.sum()) + sbu]])
        return entry

    def _apply_target(self_cov, self_df, self_dict, cv, unc_arg, sum_arg, name):
        cv = np.asarray(cv, dtype=float)
        if unc_arg is None:
            u = _default_unc(cv)
        else:
            u = np.asarray(unc_arg, dtype=float)
            if u.shape != cv.shape:
                raise ValueError(f"{name} unc shape {u.shape} != cv shape {cv.shape}")
        s = _default_sum_value(cv) if sum_arg is None else float(sum_arg)
        # When sum_arg is explicit (e.g. cosmics use intime_sigma_norm), store the
        # matching absolute sigma in single_bin_unc so the dict and df stay consistent.
        sbu = float(s * float(cv.sum())) if sum_arg is not None else None
        return {
            f"{name}_cov": self_cov + cov,
            f"{name}_syst_df": pd.concat([self_df, _make_row(u, s)], ignore_index=True),
            f"{name}_syst_dict": {**self_dict, key: _make_entry(cv, sbu)},
        }

    updates = {}
    if target in {"rate", "both"}:
        updates.update(_apply_target(result.rate_cov, result.rate_syst_df,
                                     result.rate_syst_dict, rate_hist_cv,
                                     unc, sum_value, "rate"))
    if target in {"xsec", "both"}:
        updates.update(_apply_target(result.xsec_cov, result.xsec_syst_df,
                                     result.xsec_syst_dict, result.xsec_hist_cv,
                                     None, sum_value_xsec, "xsec"))

    return replace(result, **updates)


def add_fractional_uncertainty(
    result: SystematicsOutput,
    frac_unc: float | np.ndarray,
    key: str,
    category: str | None = None,
    correlation: str = "fully_correlated",
):
    """
    Add a per-bin fractional uncertainty with configurable correlation.

    ``frac_unc`` is interpreted as a fraction of the total event rate. The
    absolute covariance is built from ``frac_unc * rate_hist_cv`` and the same
    absolute covariance is recorded under both the rate and xsec dicts when
    xsec is present. The reported xsec ``unc_diag`` is recomputed against
    ``xsec_hist_cv``, so it will exceed ``frac_unc`` whenever the
    background-subtracted (signal-only) rate is smaller than the total rate.

    Parameters
    ----------
    result
        Existing systematics result object.
    frac_unc
        Fractional uncertainty (on the total rate): either a scalar (applied
        uniformly to all bins) or a per-bin array (e.g. [0.05, 0.2, 0.2, 0.2]).
    key
        Dictionary/dataframe key label for the new source.
    category
        Category label for the dataframe entry. Defaults to `key`.
    correlation
        Correlation model for bin-to-bin structure:
        - "fully_correlated": 100% correlated across bins (default).
        - "diagonal": uncorrelated between bins.
    """
    if category is None:
        category = key

    rate_hist_cv = np.asarray(result.rate_hist_cv, dtype=float)
    frac_unc = np.asarray(frac_unc, dtype=float)
    if frac_unc.ndim == 0:
        frac_unc = np.broadcast_to(frac_unc, rate_hist_cv.shape).copy()
    if frac_unc.shape != rate_hist_cv.shape:
        raise ValueError(
            f"frac_unc shape {frac_unc.shape} does not match hist_cv shape {rate_hist_cv.shape}"
        )
    if np.any(frac_unc < 0):
        raise ValueError("frac_unc entries must be non-negative")
    if correlation not in {"diagonal", "fully_correlated"}:
        raise ValueError("correlation must be one of: 'diagonal', 'fully_correlated'")

    sigma_rate = frac_unc * rate_hist_cv
    cov = np.diag(sigma_rate ** 2) if correlation == "diagonal" else np.outer(sigma_rate, sigma_rate)
    # For fully_correlated, a single +1σ universe recovers the covariance exactly
    # via calc_matrices (cov = outer(delta, delta) / 1). No consistent single-universe
    # representation exists for diagonal, so hists is left None in that case.
    hists = (rate_hist_cv * (1 + frac_unc))[:, np.newaxis] if correlation == "fully_correlated" else None
    # The xsec single_bin_hists must represent the variation on the *total*
    # signal-region rate (signal + background), not just the background-subtracted
    # signal, so that the CCBC cov_ns_ns cross-check identity
    # ns_diff = Ps_diff + Bs_diff holds after collapse_to_1bin.
    # sum_value_xsec = frac_unc * rate_total / xsec_total gives
    # sbu = frac_unc * rate_total in _apply_target.
    rate_total = float(result.rate_hist_cv.sum())
    xsec_total = float(result.xsec_hist_cv.sum()) if result.has_xsec else None
    sum_value_xsec = (
        float(np.mean(frac_unc)) * rate_total / xsec_total
        if xsec_total and xsec_total > 0 else None
    )
    return add_uncertainty(
        result=result, cov=cov, key=key, category=category,
        target="both" if result.has_xsec else "rate",
        unc=frac_unc, sum_value=float(np.mean(frac_unc)),
        sum_value_xsec=sum_value_xsec,
        hists=hists,
    )

def add_beam_exposure_unc(
    result: SystematicsOutput,
    frac_unc: float = POT_NORM_UNC,
) -> SystematicsOutput:
    """Add a flat beam exposure (POT counting) normalization uncertainty.

    Fully correlated across bins. Applied to both rate and xsec when xsec
    is present. Defaults to :data:`~nueana.analysis.POT_NORM_UNC`.
    """
    return add_fractional_uncertainty(result=result, frac_unc=frac_unc,
                                      key="BeamExposure", category="BeamExposure")


def add_ntargets_unc(
    result: SystematicsOutput,
    frac_unc: float = NTARGETS_UNC,
) -> SystematicsOutput:
    """Add a flat number-of-argon-targets normalization uncertainty.

    Fully correlated across bins. Applied to both rate and xsec when xsec
    is present. Defaults to :data:`~nueana.analysis.NTARGETS_UNC`.
    """
    return add_fractional_uncertainty(result=result, frac_unc=frac_unc,
                                      key="NTargets", category="NTargets")


def add_offbeam_stat_unc(
    result: SystematicsOutput,
    mc_df: pd.DataFrame,
    weights: np.ndarray,
    reco_var,
    bins,
) -> SystematicsOutput:
    """Add offbeam-data statistical uncertainty as a diagonal covariance.

    The per-bin variance is the sum of squared weights over offbeam-tagged
    events (``signal == signal_dict['offbeam']``). Recorded under
    ``category="MCstat"``, ``subcategory="OffbeamStat"``. When no offbeam
    events are present a zero row is still added for column completeness.
    """
    offbeam_mask = mc_df.signal.values == signal_dict['offbeam']
    if offbeam_mask.any():
        var_per_bin = get_hist1d(
            data=mc_df[offbeam_mask][reco_var],
            weights=weights[offbeam_mask] ** 2,
            bins=bins,
        )
    else:
        var_per_bin = np.zeros(result.rate_hist_cv.size, dtype=float)
    return add_uncertainty(
        result=result,
        cov=np.diag(var_per_bin),
        key="OffbeamStat",
        category="MCstat",
        subcategory="OffbeamStat",
        target="both" if result.has_xsec else "rate",
    )


def add_cosmic_unc(
    result: SystematicsOutput,
    intime_cov: np.ndarray,
    intime_hists: np.ndarray,
    intime_sigma_norm: float,
) -> SystematicsOutput:
    """Add the in-time cosmic-ray uncertainty from :func:`get_intime_cov`.

    ``intime_cov`` is applied to both rate and xsec (when present). The
    ``unc_norm`` row entry uses ``intime_sigma_norm`` divided by the
    per-target central-value sum, not the diagonal of ``intime_cov``.
    """
    def _safe_norm(sigma, cv_sum):
        return float(sigma / cv_sum) if cv_sum and cv_sum > 0 else 0.0

    cv_rate = float(result.rate_hist_cv.sum())
    cv_xsec = float(result.xsec_hist_cv.sum()) if result.has_xsec else None
    return add_uncertainty(
        result=result,
        cov=np.asarray(intime_cov, dtype=float),
        key="Cosmic",
        category="Cosmic",
        target="both" if result.has_xsec else "rate",
        hists=intime_hists[:, np.newaxis],
        sum_value=_safe_norm(intime_sigma_norm, cv_rate),
        sum_value_xsec=_safe_norm(intime_sigma_norm, cv_xsec) if result.has_xsec else None,
    )


def _syst_df_key(key: str) -> tuple[str | None, str]:
    """Return the (category, key) pair that ``syst.get_syst_df`` records for a dict key."""
    category = _classify_category(key)
    extractor = _KEY_EXTRACTORS.get(category)
    return category, (extractor(key) if extractor is not None else key)


def drop_uncertainty(
    result: SystematicsOutput,
    key: str,
    df_key: str | None = None,
) -> SystematicsOutput:
    """Return a copy of ``result`` with one uncertainty entry removed.

    Inverse of :func:`add_uncertainty`: the entry's covariance is subtracted
    from ``rate_cov`` (and ``xsec_cov`` when present), and its row is removed
    from the syst dicts and syst DataFrames.

    Parameters
    ----------
    result : SystematicsOutput
        Output of :func:`get_total_cov` (or a previous add/drop call).
    key : str
        Key in ``rate_syst_dict`` / ``xsec_syst_dict``, e.g. ``'DetVar_0xsce_0'``.
    df_key : str, optional
        Value of the ``key`` column to drop from the syst DataFrames. By
        default it is derived the same way ``syst.get_syst_df`` builds it
        (e.g. ``'DetVar_0xsce_0'`` → ``'0xsce_0'``) and matched together with
        the category; when given, rows are matched on ``key`` alone.

    Raises
    ------
    KeyError
        If ``key`` is in neither the rate nor the xsec syst dict.
    """
    in_rate = key in result.rate_syst_dict
    in_xsec = result.has_xsec and key in (result.xsec_syst_dict or {})
    if not (in_rate or in_xsec):
        raise KeyError(f"uncertainty {key!r} not found in rate_syst_dict or xsec_syst_dict")

    if df_key is None:
        category, df_key = _syst_df_key(key)
    else:
        category = None

    def _drop_rows(df):
        hit = df['key'] == df_key
        if category is not None:
            hit &= df['category'] == category
        return df[~hit].reset_index(drop=True)

    changes = {}
    if in_rate:
        changes.update(
            rate_cov=result.rate_cov - result.rate_syst_dict[key]['cov'],
            rate_syst_dict={k: v for k, v in result.rate_syst_dict.items() if k != key},
            rate_syst_df=_drop_rows(result.rate_syst_df),
        )
    if in_xsec:
        changes.update(
            xsec_cov=result.xsec_cov - result.xsec_syst_dict[key]['cov'],
            xsec_syst_dict={k: v for k, v in result.xsec_syst_dict.items() if k != key},
            xsec_syst_df=_drop_rows(result.xsec_syst_df),
        )
    return replace(result, **changes)


def drop_uncertainties(result: SystematicsOutput, keys) -> SystematicsOutput:
    """Apply :func:`drop_uncertainty` for each key in ``keys``."""
    for key in keys:
        result = drop_uncertainty(result, key)
    return result


def get_intime_cov(selected_df, var, bins,
                   mcbnb_ngen,
                   mcbnb_pot,
                   threshold=0.05,
                   event_type: str | None = "all",
                   select_region: str = "signal",
                   cuts=None,
                   **select_kwargs):
    selected_df = apply_event_mask(ensure_lexsorted(selected_df, axis=1), event_type)
    selected_fpw = selected_df.weights_mc.values
    rate_hist_cv = get_hist1d(data=selected_df[var], bins=bins, weights=selected_fpw)

    # In-time cosmics are background events. When only signal events are counted
    # they contribute nothing, so the covariance is zero and dv_hist == rate_hist_cv.
    if event_type == "signal":
        return np.zeros((rate_hist_cv.size, rate_hist_cv.size)), rate_hist_cv, 0.0

    mcint_dfs = load_dfs(config.INTIME_FILE, ['histgenevtdf', 'nuecc'])
    scale = mcbnb_ngen / mcint_dfs['histgenevtdf'].TotalGenEvents.sum()
    mcint_df = mcint_dfs['nuecc']
    mcint_df = preprocess_mc(mcint_df)
    mcint_df = add_pi0(mcint_df)

    if select_region not in {"signal", "control"}:
        raise ValueError(f"select_region must be 'signal' or 'control', got '{select_region}'")
    selector = select_sideband if select_region == "control" else select
    mcint_df = selector(mcint_df, savedict=False, cuts=cuts, **select_kwargs)

    mcint_df = apply_event_mask(ensure_lexsorted(mcint_df, axis=1))
    mcint_fpw = np.full(len(mcint_df), scale)

    offbeam_mask = selected_df.signal.values != signal_dict['offbeam']
    selected_no_offbeam_df = selected_df[offbeam_mask]
    rate_hist_cv_removed = get_hist1d(
        data=selected_no_offbeam_df[var],
        bins=bins,
        weights=selected_fpw[offbeam_mask],
    )

    int_hist = get_hist1d(data=mcint_df[var], bins=bins, weights=mcint_fpw)
    dv_hist = rate_hist_cv_removed + int_hist

    matrices = calc_matrices(dv_hist.reshape(len(bins) - 1, -1), rate_hist_cv)
    cov = matrices[0]
    unc = np.divide(
        np.sqrt(np.diag(cov)),
        rate_hist_cv,
        out=np.zeros_like(rate_hist_cv, dtype=float),
        where=rate_hist_cv > 0,
    )

    # bins above threshold keep their own uncertainty; others get a uniform floor
    large_unc = unc > threshold
    uniform_unc_val = np.max(unc[~large_unc]) if np.any(~large_unc) else np.max(unc)
    unc_final = np.where(large_unc, unc, uniform_unc_val)

    cov_final = np.outer(unc_final * rate_hist_cv, unc_final * rate_hist_cv)
    dv_hist_conservative = rate_hist_cv * (1 + unc_final)

    # Normalization sigma: compare total intime MC vs total offbeam events (both
    # at mcbnb_pot units). This is variable-independent — the per-bin flooring
    # used to build cov_final should not inflate the integrated normalization.
    offbeam_total = float(np.sum(selected_fpw[~offbeam_mask]))
    intime_total  = float(np.sum(mcint_fpw))
    sigma_norm    = abs(intime_total - offbeam_total)

    return cov_final, dv_hist_conservative, sigma_norm
    
def get_total_cov(reco_df, reco_var, bins, mcbnb_pot,
                  cuts=None, projected_pot=1e20,
                  mcbnb_ngen: float | None = None,
                  intime_threshold: float = 0.05,
                  event_type: str | None = "all",
                  select_region: str = "signal",
                  uncertainty_keys: list[str] | tuple[str, ...] | set[str] | None = None,
                  xsec_inputs: XSecInputs | None = None,
                  detvar_dict: dict | None = None,
                  pot_norm_unc: float = POT_NORM_UNC,
                  ntargets_unc: float = NTARGETS_UNC,
                  data_df: pd.DataFrame | None = None,
                  data_pot: float | None = None,
                  **select_kwargs):
    """
    Get the total event-rate covariance matrix and systematic dataframe for a
    given variable. Optionally also compute the xsec covariance matrix and
    systematic dataframe when xsec_inputs are provided.

    The data statistical uncertainty is added as a separate "Datastat" entry in
    the returned event-rate dataframe ONLY, and in the xsec dataframe when requested.

    Parameters
    ----------
    reco_df : pd.DataFrame
        Reconstructed event data
    reco_var : str or tuple
        Variable to histogram
    bins : np.ndarray
        Bin edges
    mcbnb_pot : float
        Monte Carlo BNB POT (or the main sample to normalize to)
    cuts : list of CutSpec, optional
        Custom cut sequence forwarded to detector-variation selection.
        Defaults to ``DEFAULT_CUTS`` when None. Build with
        :func:`modify_cut`, :func:`drop_cuts`, or :class:`CutSpec`.
    **select_kwargs
        Additional keyword arguments forwarded to :func:`~nueana.selection.select`
        for detector-variation and in-time cosmic selection
        (e.g. ``stage``, ``spring``, ``shower_scale``).
    projected_pot : float, optional
        Projected POT for data statistics calculation
    mcbnb_ngen : float, optional
        Number of generated events for in-time calculation
    intime_threshold : float, optional
        Threshold for in-time uncertainty handling, default is 0.05 (5%)
    event_type : str or None, optional
        Event mask ('all', 'signal', 'background'), default is 'all'
    select_region : str, optional
        Which detector variation dictionary to use: 'signal' (default), 'control', or 'all'.
    uncertainty_keys : list[str] or tuple[str, ...] or set[str] or None, optional
        Which uncertainty blocks to include. Allowed keys are:
        'rate', 'xsec', 'detv', 'norm', 'cosmic'.
        If None, defaults to {'rate', 'detv', 'norm', 'cosmic'} and adds
        'xsec' only when xsec_inputs is provided.
    xsec_inputs : XSecInputs, optional
        Cross-section calculation inputs.
    detvar_dict : dict, optional
        Pre-loaded detector variation dictionary (from :func:`load_detvar_dicts`).
        Pass this when calling ``get_total_cov`` multiple times in a session to
        avoid reloading the pickle files on each call. If None and ``'detv'`` is
        in ``uncertainty_keys``, the dict is loaded automatically.
    pot_norm_unc : float, optional
        Fractional uncertainty on beam exposure (POT counting).
        Defaults to ``analysis.POT_NORM_UNC`` (2%).
    ntargets_unc : float, optional
        Fractional uncertainty on the number of Ar targets.
        Defaults to ``analysis.NTARGETS_UNC`` (1%).
    data_df : pd.DataFrame, optional
        Real data DataFrame with the same column structure as ``reco_df``. When
        provided, the Datastat row uses ``sqrt(N_data)`` per bin. When None,
        falls back to the projected MC estimate at ``projected_pot``.
    data_pot : float, optional
        Actual data POT. Required when ``data_df`` is provided; used to scale
        the MC CV when computing the fractional Datastat uncertainty.

    Returns
    -------
    SystematicsOutput
        Systematic uncertainties with rate (and optionally cross-section) covariances.

    Notes
    -----
    The combination order is:
    1) rate systematics
    2) xsec systematics (optional)
    3) detector-variation systematics
    4) data statistical uncertainty (Datastat row only, not added to cov)
    5) offbeam data statistical uncertainty (added to cov when offbeam events present)
    6) flat normalization uncertainties
    7) in-time cosmic uncertainty (optional)
    """
    allowed_uncertainty_keys = {"rate", "xsec", "detv", "norm", "cosmic"}
    if uncertainty_keys is None:
        selected_uncertainty_keys = {"rate", "detv", "norm", "cosmic"}
        if xsec_inputs is not None:
            selected_uncertainty_keys.add("xsec")
    else:
        selected_uncertainty_keys = set(uncertainty_keys)
    invalid_keys = selected_uncertainty_keys - allowed_uncertainty_keys
    if invalid_keys:
        raise ValueError(
            f"uncertainty_keys contains invalid entries: {sorted(invalid_keys)}. "
            f"Allowed keys are: {sorted(allowed_uncertainty_keys)}"
        )

    include_rate = "rate" in selected_uncertainty_keys
    include_xsec = "xsec" in selected_uncertainty_keys
    include_detv = "detv" in selected_uncertainty_keys
    include_norm = "norm" in selected_uncertainty_keys
    include_cosmic = "cosmic" in selected_uncertainty_keys

    if include_xsec and xsec_inputs is None:
        raise ValueError("'xsec' requested in uncertainty_keys, but xsec_inputs is None")

    # Load detvar dict if needed
    select_region_map = {
        "signal": config.DETVAR_DICT_SIGNAL,
        "control": config.DETVAR_DICT_CONTROL,
        "all": config.DETVAR_DICT_FILES,
    }
    if select_region not in select_region_map:
        raise ValueError(f"select_region must be one of {list(select_region_map.keys())}, got '{select_region}'")
    if include_detv and detvar_dict is None:
        detvar_path = select_region_map[select_region]
        print(f"Loading detvar dictionary for region: {select_region}, located at: {detvar_path}")
        detvar_dict = load_detvar_dicts(detvar_path) if select_region == "all" else load_detvar_dict(detvar_path)
        print(f"  Loaded {len(detvar_dict)} detector variation entries")

    # CV histograms
    sorted_df = apply_event_mask(ensure_lexsorted(reco_df, axis=1), event_type)
    _fpw = sorted_df.weights_mc.values
    rate_hist_cv = get_hist1d(data=sorted_df[reco_var], weights=_fpw, bins=bins)
    signal_mask = sorted_df.signal == 0
    # backgr-subtracted xsec histogram (signal only) for xsec systematics
    xsec_hist_cv = get_hist1d(data=sorted_df[signal_mask][reco_var], weights=_fpw[signal_mask], bins=bins)

    empty_syst_df = pd.DataFrame(columns=["key", "category", "subcategory", "unc_diag", "unc_diag_avg", "unc_norm", "top5"])
    rate = _Acc(rate_hist_cv.size)
    xsec = _Acc(rate_hist_cv.size)

    if include_rate:
        rate.absorb(*_collect_systs(sorted_df, reco_var, bins, mcbnb_pot, rate_hist_cv))

    if include_xsec:
        xsec.absorb(*_collect_systs(sorted_df, reco_var, bins, mcbnb_pot, xsec_hist_cv, xsec_inputs))

    if include_detv:
        d, c, rate_df, xsec_df = _collect_detvar_systs(
            detvar_dict, reco_var, bins, event_type, cuts, select_kwargs, rate_hist_cv,
            xsec_hist_cv=xsec_hist_cv if include_xsec else None,
            mcbnb_pot=mcbnb_pot,
        )
        rate.absorb(d, c, rate_df)
        if include_xsec:
            xsec.absorb(d, c, xsec_df)

    if include_rate or include_xsec:
        if data_df is not None:
            if data_pot is None:
                raise ValueError("data_pot must be provided when data_df is given")
            data_hist = get_hist1d(data=ensure_lexsorted(data_df, axis=1)[reco_var], bins=bins)
            data_err  = np.sqrt(data_hist)
            pot_scale = data_pot / mcbnb_pot
        else:
            data_err = np.sqrt(
                get_hist1d(data=sorted_df[reco_var], weights=sorted_df.weights_mc, bins=bins)
                * (projected_pot / mcbnb_pot)
            )
            pot_scale = projected_pot / mcbnb_pot
        data_err_norm = float(np.sqrt(np.sum(data_err**2)))

        def _data_stat_row(cv):
            unc = np.divide(data_err, pot_scale * cv,
                            out=np.zeros_like(data_err, dtype=float), where=cv > 0)
            cv_sum = float(np.sum(cv))
            unc_norm = data_err_norm / (pot_scale * cv_sum) if cv_sum > 0 else 0.0
            return pd.DataFrame(
                {'key': ['Datastat'], 'category': ['Datastat'], 'subcategory': ['Datastat'],
                 'unc_diag': [unc], 'unc_diag_avg': [float(np.mean(unc))],
                 'unc_norm': [unc_norm], 'top5': [False]}
            )

        if include_rate:
            rate.frames.append(_data_stat_row(rate_hist_cv))
        if include_xsec:
            xsec.frames.append(_data_stat_row(xsec_hist_cv))

    intime_cov = None
    intime_hists = None
    intime_sigma_norm = None
    if include_cosmic and mcbnb_ngen is not None:
        intime_cov, intime_hists, intime_sigma_norm = get_intime_cov(
            selected_df=sorted_df, var=reco_var, bins=bins,
            mcbnb_ngen=mcbnb_ngen, mcbnb_pot=mcbnb_pot, threshold=intime_threshold,
            event_type=event_type, select_region=select_region, cuts=cuts, **select_kwargs,
        )

    result = SystematicsOutput(
        rate_hist_cv=rate_hist_cv,
        rate_cov=rate.total_cov,
        rate_syst_df=rate.syst_df(empty_syst_df),
        rate_syst_dict=rate.syst_dict,
        mcbnb_pot=mcbnb_pot,
        data_pot=data_pot,
        xsec_hist_cv=xsec_hist_cv if include_xsec else None,
        xsec_cov=xsec.total_cov if include_xsec else None,
        xsec_syst_df=xsec.syst_df(empty_syst_df) if include_xsec else None,
        xsec_syst_dict=xsec.syst_dict if include_xsec else None,
    )

    result = add_offbeam_stat_unc(result, sorted_df, _fpw, reco_var, bins)

    if include_norm:
        result = add_beam_exposure_unc(result, pot_norm_unc)
        result = add_ntargets_unc(result, ntargets_unc)

    if include_cosmic and intime_cov is not None:
        result = add_cosmic_unc(result, intime_cov, intime_hists, intime_sigma_norm)

    return result


def get_data_mc_ratio(
    mc_df: pd.DataFrame,
    data_df: pd.DataFrame,
    systs: SystematicsInput | bool | None = None,
    scale: float = 1.0,
) -> dict:
    """Integrated Data/MC ratio with stat and syst errors.

    Computes one integrated number per dataframe pair. To get per-TPC (or any
    other split) numbers, filter ``mc_df`` and ``data_df`` outside and call
    this once per slice.

    Data total is ``len(data_df)``; MC total is the sum of ``weights_mc`` (or
    ``len(mc_df)`` if no weight column). MC stat variance is
    ``sum(weights_mc**2)``. Systematics are computed internally via a
    single-bin histogram on the ``signal`` column (always present after
    :func:`~nueana.analysis.define_signal`).

    Parameters
    ----------
    mc_df, data_df : pd.DataFrame
    systs : SystematicsInput, True, or None
        Mirrors :func:`~nueana.plotting.plot_var`:

        - :class:`SystematicsInput` → calls :func:`get_total_cov` with a
          single bin; gives the full uncertainty (GENIE+Flux+G4+DetVar+norm).
        - ``True`` → reads universe columns from ``mc_df`` via
          :func:`~nueana.syst.get_syst`; reweight-only (GENIE+Flux+G4).
        - ``None`` → MC stat error only.
    scale : float, default 1.0
        Multiplicative factor applied to MC counts (and ``scale**2`` to MC
        variances). Use to bring MC to the data POT. For the
        :class:`SystematicsInput` path this is applied on top of the
        POT/flux scale derived from ``systs.mcbnb_pot``.

    Returns
    -------
    dict with keys
        ``data``, ``mc``, ``ratio``, ``stat_err``, ``syst_err``, ``total_err``.
        Errors are absolute on the ratio. ``stat_err`` combines data Poisson
        and MC stat in quadrature.
    """
    weight_col = next(
        (c for c in mc_df.columns
         if (c[0] if isinstance(c, tuple) else c) == 'weights_mc'),
        None,
    )
    weights = mc_df[weight_col] if weight_col is not None else None
    if weights is not None:
        mc_total_raw    = float(weights.sum())
        mc_stat_var_raw = float(np.sum(np.square(weights)))
    else:
        mc_total_raw    = float(len(mc_df))
        mc_stat_var_raw = float(len(mc_df))  # Poisson on unweighted counts

    data_total = float(len(data_df))

    # Single-bin histogram inputs for the systematics path. The 'signal' column
    # is always present after define_signal(); the wide range guarantees every
    # row falls in the one bin.
    _var = 'signal'
    _bins = np.array([-1e9, 1e9])

    mc_total = mc_total_raw * scale
    mc_stat_var_final = mc_stat_var_raw * scale**2
    syst_only_var = 0.0

    if isinstance(systs, SystematicsInput):
        out = get_total_cov(reco_df=mc_df, reco_var=_var, bins=_bins, **systs.to_kwargs())
        hist_scale = scale
        mc_total    = mc_total_raw * hist_scale
        rate_cov    = np.asarray(out.rate_cov) * hist_scale**2
        total_var   = float(rate_cov.sum())
        mcstat_key  = next((k for k in out.rate_syst_dict if str(k).lower() == 'mcstat'), None)
        if mcstat_key is not None:
            mcstat_var_scaled = float(np.asarray(out.rate_syst_dict[mcstat_key]['cov']).sum() * hist_scale**2)
        else:
            mcstat_var_scaled = mc_stat_var_raw * hist_scale**2
            total_var += mcstat_var_scaled
        syst_only_var = max(0.0, total_var - mcstat_var_scaled)
        mc_stat_var_final = mcstat_var_scaled
    elif systs is True:
        found = any('univ_' in '_'.join(list(col)) for col in mc_df.columns if isinstance(col, tuple))
        if not found:
            print("systs=True but no universe columns found; computing stat error only")
        else:
            syst_dict = get_syst(reco_df=mc_df, reco_var=_var, bins=_bins, scale=False)
            syst_only_var = float(sum(np.asarray(syst_dict[k]['cov']).sum() for k in syst_dict)) * scale**2

    if mc_total > 0:
        ratio          = data_total / mc_total
        data_err_r     = np.sqrt(data_total)      * (1.0   / mc_total)
        mcstat_err_r   = np.sqrt(mc_stat_var_final) * (ratio / mc_total)
        stat_err       = float(np.sqrt(data_err_r**2 + mcstat_err_r**2))
        syst_err       = float(np.sqrt(syst_only_var) * (ratio / mc_total))
        total_err      = float(np.sqrt(stat_err**2 + syst_err**2))
    else:
        ratio = stat_err = syst_err = total_err = np.nan

    print(f"Data/MC = {ratio:.2f} ± {stat_err:.2f} (stat.) ± {syst_err:.2f} (syst.)")

    return {
        'data': data_total,
        'mc': mc_total,
        'ratio': ratio,
        'stat_err': stat_err,
        'syst_err': syst_err,
        'total_err': total_err,
    }