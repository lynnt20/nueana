"""Plotting helpers for nueana: stacked MC, PDG/mode breakdowns, and data overlays.

Functions
---------
plot_var : unified stacked histogram — signal types, PDG, interaction mode, or generic.
data_plot_overlay : data points with Poisson errors for overlaying on MC stacks.
plot_mc_data : combined MC+data figure with ratio subplot and chi-sq annotation.

All functions accept plain and MultiIndex DataFrames. Style and display options can
be bundled into a :class:`~nueana.classes.PlottingConfig` instance and passed as
``config``; keyword arguments take priority over the config.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import blended_transform_factory
import pandas as pd
import warnings
from dataclasses import fields as _dc_fields
try:
    from scipy.stats import chi2 as chi2_dist
except Exception:
    chi2_dist = None

__all__ = [
    'format_sci',
    'annotate_sbnd',
    'annotate_sbnd_exposure',
    'annotate_chisq',
    'make_ratio_grid',
    'plot_annotated_matrix',
    'register_category_type',
    'plot_var',
    'plot_var_pdg',
    'data_plot_overlay',
    'plot_mc_data',
    'plot_mc_data_ccbc',
    'plot_detvar',
    'plot_syst_category_breakdown',
    'plot_syst_breakdown',
    'plot_syst_summary',
]

from .analysis import (signal_dict, signal_categories, signal_categories_external,
                       generic_dict, generic_categories,
                       pdg_categories,
                       mode_dict, mode_categories,
                       detvar_subcat_dict,
                       fill_signal_category_hists, fill_mode_category_hists,
                       fill_pdg_category_hists)
from .utils import ensure_lexsorted
from .syst import get_syst
from .utils import get_hist1d, _data_first
from .classes import PlottingConfig, VariableConfig, SystematicsInput, SystematicsOutput

# Kept above any per-plot zorder used for stairs, error bands, cut lines, and data
# markers so legends and annotations always sit on top of cut_val dashed lines.
_TEXT_ZORDER = 10_000


def _blend_on_white(rgba):
    """Return opaque RGB equivalent of ``rgba`` composited over a white background.

    Used so hatched patches can carry an opaque fill — the PDF backend's /CA
    group applied to translucent patches otherwise attenuates hatch strokes
    to the point of invisibility on both the main artist and the legend swatch.
    """
    r, g, b, a = rgba
    return (a * r + (1 - a), a * g + (1 - a), a * b + (1 - a), 1.0)


def _get_weight_column(df: pd.DataFrame):
    """Return the weights_mc column key in df (flat or MultiIndex), or None."""
    for col in df.columns:
        if isinstance(col, tuple):
            if col[0] == 'weights_mc':
                return col
        elif col == 'weights_mc':
            return col
    return None


def _clipped_minor_locator(xmin, xmax):
    """AutoMinorLocator whose ticks are clipped to [xmin, xmax].

    Keeps the visual axis margin intact while preventing minor ticks
    from appearing in the margin area outside the data range.
    """
    class _L(mpl.ticker.AutoMinorLocator):
        def __call__(self):
            locs = super().__call__()
            return locs[(locs >= xmin) & (locs <= xmax)]
    return _L()


def format_sci(val: float, decimals: int = 2) -> str:
    """Render a scalar in ``mantissa × 10^exp`` form as a LaTeX math string."""
    if val == 0:
        return "0"
    mantissa, exp = f"{val:.{decimals}e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exp)}}}$"


def _syst_legend_title(show_norm_pct: bool) -> str:
    """Legend title shared by the systematic-breakdown plots."""
    return "Uncertainty Sources\n(Normalization %)" if show_norm_pct else "Uncertainty Sources"


def _annotate_below_legend(
    fig: plt.Figure,
    ax: plt.Axes,
    text: str,
    legend_loc: str = "",
) -> None:
    """Place text just below the legend bounding box, anchored to its left or right edge.

    Renders the canvas to obtain the legend extent. ``legend_loc`` should be the
    lower-cased ``'loc'`` string from the legend kwargs so the anchor side can be
    inferred without reading the bounding box.
    """
    fig.canvas.draw()
    leg = ax.get_legend()
    if leg is not None:
        renderer     = fig.canvas.get_renderer()
        legend_box   = leg.get_window_extent(renderer).transformed(ax.transAxes.inverted())
        ann_fontsize = leg.get_texts()[0].get_fontsize() if leg.get_texts() else 'small'
    else:
        legend_box, ann_fontsize = None, 'small'

    if 'right' in legend_loc:
        anchor_right = True
    elif 'left' in legend_loc or 'center' in legend_loc:
        anchor_right = False
    else:
        anchor_right = legend_box is not None and legend_box.x0 > 0.5

    if legend_box is not None:
        ann_x = legend_box.x1 if anchor_right else legend_box.x0
        ann_y = legend_box.y0
    else:
        ann_x, ann_y = (0.98, 0.98) if anchor_right else (0.02, 0.98)
    ann_ha = 'right' if anchor_right else 'left'

    ax.annotate(
        text,
        xy=(ann_x, ann_y),
        xycoords=ax.transAxes,
        xytext=(0, -2),
        textcoords='offset points',
        ha=ann_ha, va='top', fontsize=ann_fontsize,
        zorder=_TEXT_ZORDER,
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.0),
    )


def _reorder_legend_data_first(ax: plt.Axes, leg_kw: dict) -> None:
    """Move the 'data' legend entry to the front without changing other order."""
    handles, labels = ax.get_legend_handles_labels()
    new_h, new_l = _data_first(handles, labels)
    if new_l != labels:
        ax.legend(new_h, new_l, **leg_kw).set_zorder(_TEXT_ZORDER)


def _legend_by_columns(
    ax: plt.Axes,
    leg_kw: dict,
    columns: list[list[int]],
    data_first: bool = True,
) -> None:
    """Draw the legend with explicit per-column contents.

    ``columns`` is a list of columns, each a list of indices (top to bottom)
    into the axes' legend entries — after the 'data' entry has been moved to
    index 0 when ``data_first`` is True. Shorter columns are padded at the
    bottom with invisible blank entries, since matplotlib fills legends
    column-major and offers no direct per-column control.
    """
    handles, labels = ax.get_legend_handles_labels()
    if data_first:
        handles, labels = _data_first(handles, labels)
    nrows = max(len(c) for c in columns)
    blank = mpl.patches.Rectangle((0, 0), 1, 1, fill=False, edgecolor='none', visible=False)
    new_h, new_l = [], []
    for col in columns:
        for i in col:
            new_h.append(handles[i])
            new_l.append(labels[i])
        pad = nrows - len(col)
        new_h.extend([blank] * pad)
        new_l.extend([""] * pad)
    ax.legend(new_h, new_l, **{**leg_kw, 'ncols': len(columns)}).set_zorder(_TEXT_ZORDER)


def _draw_step_band(
    ax: plt.Axes,
    bins: np.ndarray,
    frac_err: np.ndarray,
    *,
    center: float = 1.0,
    label: str | None = None,
    **kwargs,
) -> None:
    """Fill a symmetric ±frac_err band around center with step="pre" rendering.

    Prepends frac_err[0] so the band aligns with the leftmost bin edge. center
    may be a scalar (e.g. 1.0 for ratio panels) or an array of length len(bins)
    (e.g. steps[-1] for absolute error bands in main panels). All kwargs are
    forwarded to ax.fill_between.
    """
    err = np.append(frac_err[0], frac_err)
    kwargs.setdefault("step", "pre")
    ax.fill_between(bins, center - err, center + err, label=label, **kwargs)


def _draw_ratio_panel(
    ax_sub: plt.Axes,
    bins: np.ndarray,
    data_hist: np.ndarray,
    data_err: np.ndarray,
    mc_tot: np.ndarray,
    mc_total_err: np.ndarray,
    ratio_min: float,
    ratio_max: float,
    xlim: tuple[float, float] | None = None,
) -> None:
    """Draw the shared data/MC ratio panel: errorbars, MC-error band, y=1 line.

    Zero-MC bins map to NaN for ratio/ratio_err (errorbar skips them) and 0.0
    for the band width — NaN in the band would offset ``fill_between(step="pre")``
    by one bin for all subsequent bins.
    """
    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in divide")
        ratio      = np.where(mc_tot > 0, data_hist    / mc_tot, np.nan)
        ratio_err  = np.where(mc_tot > 0, data_err     / mc_tot, np.nan)
        mc_contrib = np.where(mc_tot > 0, mc_total_err / mc_tot, 0.0)

    ax_sub.errorbar(bin_centers, ratio, yerr=ratio_err, lw=1.0,
                    capsize=2, elinewidth=1,
                    fmt='s', markersize=2, color='black', zorder=1e3)
    _draw_step_band(ax_sub, bins, mc_contrib,
                    color=mpl.colors.to_rgba("gray", 0.25), lw=0.0)
    ax_sub.axhline(1, color='red', linestyle='--', linewidth=1, zorder=0)
    ax_sub.set_ylim(ratio_min, ratio_max)
    ax_sub.set_ylabel("Data/Pred.")
    ax_sub.grid(True, which='major', linewidth=0.8, alpha=0.75, linestyle='--')
    ax_sub.grid(True, which='minor', linewidth=0.8, alpha=0.5, linestyle=':')
    if xlim is not None:
        ax_sub.set_xlim(*xlim)


def _ratio_annotation_lines(
    data_hist: np.ndarray,
    data_err: np.ndarray,
    mc_tot: np.ndarray,
    mc_cov: np.ndarray,
    mc_stat_err_bin: np.ndarray,
) -> list[str]:
    """Build the shared "ΣData/Pred. ± stat ± syst" and "χ²/ndf" annotation lines.

    ``mc_cov`` must be the full scaled MC covariance, with the MC-stat term
    already on the diagonal (``mc_stat_err_bin`` supplies the per-bin scaled
    stat error, used to split stat from syst). This matches the invariant in
    both call sites: ``plot_mc_data`` gets ``__total_cov__`` from ``plot_var``
    (stat folded in), and ``plot_mc_data_ccbc`` passes ``total_cov`` (either
    cov_ms_ms directly for the outputs path, or cov_ms_ms + diag(stat) for
    the universe path).
    """
    nbins      = len(data_hist)
    total_data = float(np.sum(data_hist))
    total_mc   = float(np.sum(mc_tot))

    lines: list[str] = []
    if total_mc > 0:
        total_ratio = total_data / total_mc
        prop        = total_ratio / total_mc
        data_stat   = np.sqrt(total_data) / total_mc
        mc_stat     = np.sqrt(np.sum(mc_stat_err_bin ** 2)) * prop
        stat_err    = np.sqrt(data_stat ** 2 + mc_stat ** 2)
        syst_var    = max(0.0, float(np.sum(mc_cov)) - float(np.sum(mc_stat_err_bin ** 2)))
        syst_err    = np.sqrt(syst_var) * prop
        lines.append(
            rf"$\Sigma$ Data/Pred. = {total_ratio:.2f}"
            rf" $\pm$ {stat_err:.2f} (stat.)"
            rf" $\pm$ {syst_err:.2f} (syst.)"
        )

    counts_cov = np.diag(np.square(data_err)) + mc_cov
    valid = np.isfinite(data_hist) & np.isfinite(mc_tot)
    chi2  = np.nan
    if np.count_nonzero(valid) > 0:
        delta   = data_hist[valid] - mc_tot[valid]
        cov_sel = counts_cov[np.ix_(valid, valid)]
        try:
            chi2 = float(delta @ np.linalg.pinv(cov_sel) @ delta)
        except np.linalg.LinAlgError:
            chi2 = np.nan
    if np.isfinite(chi2):
        p_str = f"{chi2_dist.sf(chi2, nbins):.3g}" if chi2_dist is not None else "N/A"
        lines.append(rf"$\chi^2$/ndf = {chi2:.2f}/{nbins}, $p$ = {p_str}")
    return lines


def annotate_sbnd(ax, internal=True):
    """Stamp a status label in the upper-left and the tune label in the upper-right of *ax*.

    Parameters
    ----------
    internal : bool, default True
        If True, stamp "SBND Internal". If False, stamp "SBND Analysis In Progress".
    """
    label = "SBND Internal" if internal else "SBND Analysis In Progress"
    ax.annotate(label, xy=(0.0, 1.02), xycoords='axes fraction', ha='left',
                color='gray', fontweight='bold', zorder=_TEXT_ZORDER)
    # ax.annotate("GENIE v3.40 AR23_00i_00_000", xy=(1.0, 1.02), xycoords='axes fraction', ha='right', color='gray')


def annotate_sbnd_exposure(
    ax: plt.Axes,
    pot: float | None = None,
    label_x: float = 0.73,
    pot_fontsize: float = 8,
) -> None:
    """Stamp a bold "SBND" label and, optionally, the data exposure above *ax*.

    Publication-style counterpart to :func:`annotate_sbnd`: "SBND" is
    right-aligned at ``label_x`` (axes fraction) and ``"<pot> POT"`` (via
    :func:`format_sci`) is right-aligned at the right edge, both just above
    the axes.
    """
    ax.annotate(r'$\mathbf{SBND}$', xycoords='axes fraction', xy=(label_x, 1.02),
                ha='right', color='black')
    if pot is not None:
        ax.annotate(format_sci(pot, decimals=2) + " POT", xycoords='axes fraction',
                    xy=(1.0, 1.02), ha='right', color='black', fontsize=pot_fontsize)


def make_ratio_grid(
    ncols: int = 2,
    figsize: tuple[float, float] = (6.75 * 1.5, 3 * 1.5),
    height_ratios: tuple[float, float] = (4, 1),
    hspace: float = 0.075,
    wspace: float = 0.25,
    dpi: float | None = None,
) -> tuple[plt.Figure, list[plt.Axes], list[plt.Axes]]:
    """Create ``ncols`` side-by-side (main, ratio) axis pairs.

    Each ratio axis shares its x-axis with the main axis above it. The axes
    can be passed straight to ``plot_mc_data(fig=, ax_main=, ax_sub=)``,
    ``plot_mc_data_ccbc`` or ``plot_unfolded_result(ax=, ax_ratio=)``.

    Returns
    -------
    fig, axes_main, axes_sub
        The figure and lists of main / ratio axes, left to right.
    """
    fig = plt.figure(figsize=figsize, dpi=dpi)
    gs = GridSpec(2, ncols, height_ratios=list(height_ratios), hspace=hspace, wspace=wspace)
    axes_main = [fig.add_subplot(gs[0, i]) for i in range(ncols)]
    axes_sub  = [fig.add_subplot(gs[1, i], sharex=axes_main[i]) for i in range(ncols)]
    return fig, axes_main, axes_sub


def plot_annotated_matrix(
    ax: plt.Axes,
    data: np.ndarray,
    xedges: np.ndarray,
    yedges: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = 'crest',
    fmt: str = ".2f",
    xticklabels: list | None = None,
    yticklabels: list | None = None,
    square: bool = True,
):
    """Draw ``data`` as a pcolormesh with each cell's value printed on it.

    ``data[j, i]`` is drawn in the cell spanning ``xedges[i:i+2]`` ×
    ``yedges[j:j+2]`` (pcolormesh convention). Text is white on dark cells
    and black on light ones. When tick labels are given, ticks are placed at
    the edges with those labels (e.g. ``var.bin_labels``).

    Returns
    -------
    QuadMesh
        The mesh, for use with ``fig.colorbar``.
    """
    mesh = ax.pcolormesh(xedges, yedges, data, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_axisbelow(False)
    ax.grid(color='black', linewidth=0.5)
    cmap_obj = plt.get_cmap(cmap)
    norm = mesh.norm
    xcen = 0.5 * (np.asarray(xedges)[:-1] + np.asarray(xedges)[1:])
    ycen = 0.5 * (np.asarray(yedges)[:-1] + np.asarray(yedges)[1:])
    for j, yc in enumerate(ycen):
        for i, xc in enumerate(xcen):
            val = data[j, i]
            r, g, b, _ = cmap_obj(norm(val))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(xc, yc, format(val, fmt), ha='center', va='center', fontsize='small',
                    color='white' if lum < 0.5 else 'black')
    if xticklabels is not None:
        ax.set_xticks(xedges, labels=xticklabels)
    if yticklabels is not None:
        ax.set_yticks(yedges, labels=yticklabels)
    if square:
        ax.set_box_aspect(1)
    return mesh


def annotate_chisq(
    ax,
    chisq: float,
    ndof: int,
    xy: tuple = (0.98, 0.02),
    xycoords='axes fraction',
    ha: str = 'right',
    va: str = 'top',
    **kwargs,
) -> None:
    """Annotate an axes with a chi^2/ndof and p-value label.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    chisq : float
        Chi-squared value. Non-finite values are silently skipped.
    ndof : int
        Number of degrees of freedom.
    xy : tuple, optional
        Annotation anchor in the coordinate system given by xycoords.
    xycoords : optional
        Coordinate system for xy (default 'axes fraction').
    ha, va : str, optional
        Horizontal and vertical alignment.
    **kwargs
        Passed to ax.annotate (e.g. fontsize, xytext, textcoords).
    """
    if not np.isfinite(chisq):
        return
    p_str = f"{chi2_dist.sf(chisq, ndof):.3g}" if chi2_dist is not None else "N/A"
    kwargs.setdefault('zorder', _TEXT_ZORDER)
    kwargs.setdefault('bbox', dict(boxstyle='round,pad=0.1', facecolor='white', edgecolor='none', alpha=0.5))
    ax.annotate(
        rf"$\chi^2$/ndf = {chisq:.2f}/{ndof}, $p$ = {p_str}",
        xy=xy,
        xycoords=xycoords,
        ha=ha,
        va=va,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Category fill dispatch registry
#
# Maps a string key to a fill function with signature:
#   fn(indf, categories, var, bins, overflow, weight_col, filter_col) -> np.ndarray
#
# Built-in types ("signal", "mode", "pdg") are registered at module load.
# Users can add custom types with register_category_type().
# ---------------------------------------------------------------------------

_CATEGORY_DISPATCH: dict = {}


def register_category_type(key: str, fn) -> None:
    """Register a custom category fill function under *key*.

    The function must have the signature::

        fn(indf, categories, var, bins, overflow, weight_col, filter_col) -> np.ndarray

    where ``filter_col`` is the DataFrame column used for filtering (e.g., PDG
    or interaction-mode column); it is ignored by the built-in ``"signal"`` type.

    Parameters
    ----------
    key : str
        Identifier used as ``category_type`` in :func:`plot_var`.
    fn : callable
        Fill function; see signature above.
    """
    _CATEGORY_DISPATCH[key] = fn


register_category_type("signal", fill_signal_category_hists)
register_category_type("mode",   fill_mode_category_hists)
register_category_type("pdg",    fill_pdg_category_hists)


def _fill_category_hists(
    indf: pd.DataFrame,
    var: tuple | str,
    bins: np.ndarray,
    overflow: bool,
    weight_col,
    categories: dict,
    category_type: str = "signal",
    filter_col=None,
) -> np.ndarray:
    """Fill per-category histograms for ``plot_var`` via the dispatch registry.

    Returns
    -------
    np.ndarray, shape (n_categories, n_bins - 1)
        Raw (un-scaled) weighted counts per category per bin.
    """
    fn = _CATEGORY_DISPATCH.get(category_type)
    if fn is None:
        raise ValueError(
            f"Unknown category_type {category_type!r}. "
            f"Available: {list(_CATEGORY_DISPATCH)}. "
            "Register new types with register_category_type()."
        )
    return fn(indf, categories, var, bins, overflow, weight_col, filter_col)


def plot_var(indf: pd.DataFrame,
             var: tuple | str,
             bins: np.ndarray,
             ax = None,
             config: PlottingConfig | None = None,
             **kwargs,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Plot a variable as stacked histograms, selectable by category type.

    Category mode is controlled by ``generic``, ``pdg``, and ``mode`` (checked in
    that priority order):

    - default: stack by interaction type (``signal_categories``).
    - ``categories=<dict>``: use any custom category dict, including ``generic_categories``,
      ``signal_categories_external``, or a user-defined scheme. Entries may carry either
      ``"value"`` (int) or ``"values"`` (list of ints) for multi-signal-type merging,
      plus an optional ``"mask"`` callable (``indf -> bool Series``) that further
      restricts the entry, e.g. ``analysis.truth_nuebar_mask`` to split nueCC for display.
    - ``pdg=True``: stack by leading-particle PDG code (``pdg_categories``).
    - ``mode=True``: stack by GENIE interaction mode (``mode_categories``).

    Parameters
    ----------
    indf : pandas.DataFrame
        Input dataframe.
    var : tuple | str
        Column name (or multi-index tuple) to histogram.
    bins : np.ndarray
        Bin edges for the histogram.
    ax : matplotlib.axes.Axes, optional
        Axis to draw on. If None the current axis is used.
    config : PlottingConfig, optional
        Style/display options bundled into a dataclass. Keyword arguments take
        priority over any field set in ``config``.
    xlabel : str, optional
        X axis label. Defaults to the variable name when empty.
    ylabel : str, optional
        Y axis label. Defaults to 'Counts' when empty.
    title : str, optional
        Plot title. Defaults to the variable name when empty.
    counts : bool, default False
        If True, append event counts to legend labels.
    percents : bool, default False
        If True, append percentage-of-total to legend labels.
    scale : float, default 1.0
        Scale factor applied to all histogram bins (and error arrays). When
        ``systs`` is a ``SystematicsInput``/``SystematicsOutput``, ``indf``'s
        raw POT is assumed to equal ``systs.mcbnb_pot``; pass
        ``target_pot / mcbnb_pot`` to move the plot onto ``target_pot``.
    normalize : bool, default False
        If True, normalize histograms so the integral equals 1 (uses bin widths).
    cut_val : list of float, optional
        x-values at which to draw vertical dashed cut lines.
    plot_err : bool, default True
        If True, draw MC error bands (stat and/or syst).
    systs : True | SystematicsInput | SystematicsOutput | None, default None
        Controls how uncertainties are computed and displayed:

        - ``True``: read universe columns from ``df`` via :func:`~nueana.syst.get_syst`.
          If an MCstat universe is present the combined stat+syst band is drawn; otherwise
          stat and syst bands are drawn separately.
        - :class:`~nueana.classes.SystematicsInput`: call :func:`~nueana.funcs.get_total_cov`
          on-the-fly with the bundled parameters and use the resulting ``rate_cov``.
        - :class:`~nueana.classes.SystematicsOutput`: use a pre-computed result from
          :func:`~nueana.funcs.get_total_cov`. ``rate_cov`` is assumed to be in
          events² at ``systs.mcbnb_pot``; the caller's ``scale`` moves it onto
          the target POT together with the plotted histograms.
        - ``None`` (default): MC stat error only (diagonal, sum-of-weights-squared).
    pdg : bool, default False
        Stack by PDG code rather than signal type.
    pdg_col : tuple | str, default 'pfp_shw_truth_p_pdg'
        Column containing the PDG code per particle (used when ``pdg=True``).
    mode : bool, default False
        Stack by GENIE interaction mode.
    mode_col : tuple | str, default ('slc', 'truth', 'genie_mode')
        Column containing the GENIE interaction mode values (used when
        ``mode=True``).
    hatch : list of str, optional
        Hatch pattern per category (must match number of categories).
    bin_labels : list of str, optional
        Custom tick labels placed at each bin edge.
    categories : dict, optional
        Custom category dict passed directly; takes priority over all flags.
        Use ``generic_categories`` here for the broad CC/NC/non-FV/dirt/cosmic view.
    overflow : bool, default True
        If True, fold values above ``bins[-1]`` into the last bin.
    legend_kwargs : dict, optional
        Forwarded to ``ax.legend()``, overriding the defaults
        ``{ncols: 2, loc: 'upper right'}``.

    Returns
    -------
    bins : np.ndarray
        The input bin edges (unchanged).
    steps : np.ndarray, shape (n_categories, len(bins))
        Cumulative step values per category used for the filled polygons.
    total_err : np.ndarray, shape (n_bins,)
        Per-bin total uncertainty (sqrt of diagonal of ``total_cov``).
    syst_dict : dict
        Per-systematic covariance matrices keyed by systematic name, plus
        ``'__total_cov__'`` holding the full ``(n_bins, n_bins)`` combined
        covariance (stat + syst, scaled).
    """
    _p = {f.name: getattr(config, f.name) for f in _dc_fields(config)} if config is not None else {}
    _p.update(kwargs)
    xlabel          = _p.get('xlabel', '')
    ylabel          = _p.get('ylabel', '')
    title           = _p.get('title', '')
    counts          = _p.get('counts', False)
    percents        = _p.get('percents', False)
    scale           = _p.get('scale', 1.0)
    normalize       = _p.get('normalize', False)
    cut_val         = _p.get('cut_val', None)
    plot_err        = _p.get('plot_err', True)
    systs           = _p.get('systs', None)
    pdg             = _p.get('pdg', False)
    pdg_col         = _p.get('pdg_col', 'pfp_shw_truth_p_pdg')
    mode            = _p.get('mode', False)
    mode_col        = _p.get('mode_col', ('slc', 'truth', 'genie_mode'))
    hatch           = _p.get('hatch', None)
    bin_labels      = _p.get('bin_labels', None)
    overflow        = _p.get('overflow', True)
    legend_kwargs   = _p.get('legend_kwargs', None)
    internal        = _p.get('internal', True)
    categories_kwarg = _p.get('categories', None)
    err_band_label  = _p.get('err_band_label', None)
    if isinstance(indf, pd.DataFrame):
        indf = ensure_lexsorted(indf, axis=0)
        indf = ensure_lexsorted(indf, axis=1)

    _weight_col = _get_weight_column(indf)

    if ax is None: ax = plt.gca()
    if pdg:        categories = pdg_categories
    elif mode:     categories = mode_categories
    elif categories_kwarg is not None: categories = categories_kwarg
    else:          categories = signal_categories
    ncategories = len(categories)
    if hatch is None: hatch = [""]*ncategories
    alpha = 0.25 if pdg else 0.4
    
    hists       = np.zeros((ncategories,len(bins)-1)) # this is for storing the histograms
    steps       = np.zeros((ncategories,len(bins))) # this is for plotting
    bin_widths  = np.diff(bins)
    
    stats       = np.zeros(len(bins)-1)
    stats_err   = np.zeros(len(bins)-1)
    systs_err   = np.zeros(len(bins)-1)
    total_cov   = np.zeros((len(bins)-1, len(bins)-1))

    if pdg:
        _category_type = "pdg"
        _filter_col    = pdg_col
    elif mode:
        _category_type = "mode"
        _filter_col    = mode_col
    else:
        _category_type = "signal"
        _filter_col    = None
    hists[:] = _fill_category_hists(
        indf, var, bins, overflow, _weight_col,
        categories, _category_type, _filter_col,
    )
    
    # Verify every row in df contributed to exactly one category bin.
    # Mismatched filter keys, unhandled signal values, or accidental row drops
    # will show up here before they silently skew the ratio or chi-sq.
    _expected_total = get_hist1d(data=indf[var],
                                 weights=indf[_weight_col] if _weight_col is not None else None,
                                 bins=bins, overflow=overflow)
    _actual_total = np.sum(hists, axis=0)
    if np.sum(_expected_total) > 0 and not np.isclose(
        np.sum(_actual_total), np.sum(_expected_total), rtol=1e-5
    ):
        _missing_frac = 1.0 - np.sum(_actual_total) / np.sum(_expected_total)
        warnings.warn(
            f"plot_var: {abs(_missing_frac):.1%} of weighted events are unaccounted for "
            f"({'over' if _missing_frac < 0 else 'under'}-counted). "
            "Check that all category filter keys and signal values cover the full DataFrame.",
            stacklevel=2,
        )

    hists *= scale

    # storing the sum of each category in case we want to display it
    hist_counts = np.sum(hists,axis=1)

    # --- Systematics ---
    # Four cases, resolved before the plot loop:
    #   SystematicsInput  → call get_total_cov on-the-fly; MCstat folded in.
    #   SystematicsOutput → use pre-computed get_total_cov result; MCstat folded in.
    #   True              → read universe columns from df; MCstat separate if no MCstat universe.
    #   None/else         → MC stat error only.
    _mcstat_err_annot = None
    _syst_source = 'none'  # 'none' | 'reweight_only' | 'full' — tags scope of the syst band

    def _apply_syst_output(output):
        """Shared logic for SystematicsInput and SystematicsOutput paths.

        Assumes ``output.rate_cov`` is in events² at ``output.mcbnb_pot`` (the
        invariant enforced by ``get_total_cov``). The caller's ``scale`` then
        moves both hists and cov onto the target POT together.
        """
        _total_cov = np.array(output.rate_cov, dtype=float, copy=True)
        _systs_arr = np.sqrt(np.clip(np.diag(_total_cov), a_min=0.0, a_max=None))
        _syst_dict = dict(output.rate_syst_dict)
        _mcstat_key = next((k for k in _syst_dict if str(k).lower() == 'mcstat'), None)
        _calc_sep   = _mcstat_key is None
        _mcstat_ann = (
            np.sqrt(np.diag(_syst_dict[_mcstat_key]['cov'])) * scale
            if _mcstat_key is not None else None
        )
        return _total_cov, _systs_arr, _syst_dict, _calc_sep, _mcstat_ann

    if isinstance(systs, SystematicsInput) or type(systs).__name__ == 'SystematicsInput':
        # Case 1: call get_total_cov on-the-fly with the bundled parameters.
        from .funcs import get_total_cov
        _output = get_total_cov(reco_df=indf, reco_var=var, bins=bins, **systs.to_kwargs())
        total_cov, systs_arr, syst_dict, calc_separate_mcstat, _mcstat_err_annot = _apply_syst_output(_output)
        _syst_source = 'full'

    elif isinstance(systs, SystematicsOutput) or type(systs).__name__ == 'SystematicsOutput':
        # Case 2: caller already ran get_total_cov and passes the result directly.
        if systs.mcbnb_pot is None:
            raise ValueError("SystematicsOutput.mcbnb_pot is not set; use get_total_cov to produce it")
        total_cov, systs_arr, syst_dict, calc_separate_mcstat, _mcstat_err_annot = _apply_syst_output(systs)
        _syst_source = 'full'

    elif systs is True:
        # Case 3: inherit systematics from universe columns in the dataframe.
        found_systs = any(
            isinstance(col, tuple) and any("univ_" in str(c) for c in col)
            for col in indf.columns
        )
        if not found_systs:
            print("systs=True but no universe columns found; computing stat error only")
            syst_dict = {}
            systs_arr = np.zeros(len(bins)-1)
            calc_separate_mcstat = True
        else:
            syst_dict = get_syst(reco_df=indf, reco_var=var, bins=bins)
            has_mcstat = any(str(k).lower() == 'mcstat' for k in syst_dict)
            for key in syst_dict:
                total_cov += syst_dict[key]['cov']
            systs_arr = np.sqrt(np.clip(np.diag(total_cov), a_min=0.0, a_max=None))
            calc_separate_mcstat = not has_mcstat
            _syst_source = 'reweight_only'

    else:
        # Case 4: systs=None — no systematics; only MC stat error is shown.
        syst_dict = {}
        systs_arr = np.zeros(len(bins)-1)
        calc_separate_mcstat = True

    # MC stat variance — added when not already folded into the syst covariance.
    # For weighted MC the per-bin variance is sum(w^2); unweighted reduces to Poisson N.
    if calc_separate_mcstat:
        stats_var = get_hist1d(data=indf[var],
                               weights=np.square(indf[_weight_col]) if _weight_col is not None else None,
                               bins=bins, overflow=overflow)
        stats_err = np.sqrt(stats_var) * scale
        total_cov += np.diag(stats_var)
    else:
        stats_err = np.zeros(len(bins)-1)

    systs_err = systs_arr * scale
    total_cov = total_cov * (scale ** 2)
    if normalize:
        total_integral = np.sum(hists * bin_widths)
        hists = hists / total_integral
        if calc_separate_mcstat:
            stats_err = stats_err / total_integral
        systs_err = systs_err / total_integral
        total_cov = total_cov / (total_integral ** 2)
        
    for i, (key, entry) in enumerate(categories.items()):
        color      = entry["color"]
        plot_label = entry.get("label", key)
        if counts: plot_label += f" ({int(hist_counts[i]):,})" if hist_counts[i] < 1e6 else f"({hist_counts[i]:.2e})"
        if percents: plot_label += f" ({hist_counts[i]/np.sum(hist_counts)*100:.1f}%)"
        bottom=steps[i-1] if i>0 else 0
        # steps needs the first entry to be repeated!
        steps[i] = np.insert(hists[i], obj=0, values=hists[i][0]) + bottom
        # Use an opaque, pre-blended facecolor so hatches render correctly in
        # the PDF backend (the /CA group applied to translucent faces otherwise
        # attenuates hatch strokes to the point of invisibility). Visually the
        # blended opaque color is indistinguishable from the translucent one
        # on a white axes background. Legend handles then auto-render correctly
        # from these labeled patches — no proxy needed.
        ax.fill_between(bins, bottom, steps[i], step="pre",
                         facecolor=_blend_on_white(mpl.colors.to_rgba(color, alpha)),
                         edgecolor=mpl.colors.to_rgba(color, 0.99),
                         lw=1, hatch=hatch[i],
                         zorder=(ncategories - i), label=plot_label)
    
    if plot_err:
        systs_options = {"step": "pre", "color": _blend_on_white(mpl.colors.to_rgba("gray", alpha=0.75)),
                         "lw": 0.0, "facecolor": "none", "hatch": "//////",
                         "zorder": ncategories + 1}
        stats_options = {"step": "pre", "color": _blend_on_white(mpl.colors.to_rgba("gray", alpha=0.9)),
                         "lw": 0.0, "facecolor": "none", "hatch": "....",
                         "zorder": ncategories + 1}

        has_systs = np.any(systs_arr > 0)

        if has_systs:
            # Always combine stat and syst in quadrature into a single band.
            # When MCstat is folded into the covariance (SystematicsInput/Output),
            # stats_err is zero so combined reduces to systs_err unchanged.
            combined_err = np.sqrt(systs_err**2 + stats_err**2)
            _band_label = err_band_label or (
                "MC stat.+syst.\n(GENIE+Flux+G4)"
                if _syst_source == 'reweight_only' else "MC+Cosmic\nTotal Uncertainty"
            )
            _draw_step_band(ax, bins, combined_err, center=steps[-1],
                            label=_band_label, **systs_options)
        else:
            # systs=None — stat error only.
            _draw_step_band(ax, bins, stats_err, center=steps[-1],
                            label=err_band_label or "MC stat.", **stats_options)

    cut_line_zorder = ncategories + 2
    if cut_val is not None:
        for i in range(len(cut_val)):
            ax.axvline(cut_val[i],lw=1,color="gray",linestyle="--",alpha=0.25,zorder=cut_line_zorder)
    
    total_err = np.sqrt(np.clip(np.diag(total_cov), a_min=0.0, a_max=None))
    syst_dict['__total_cov__']        = total_cov
    syst_dict['__stats_err__']        = stats_err
    syst_dict['__systs_err__']        = systs_err
    syst_dict['__separate_errors__']  = calc_separate_mcstat
    syst_dict['__syst_source__']      = _syst_source
    # MCstat for annotation: from the SystematicsInput path if available, else stats_err.
    syst_dict['__mcstat_err__']       = _mcstat_err_annot if _mcstat_err_annot is not None else stats_err

    _var_str = var if isinstance(var, str) else '_'.join(var)
    ax.set_xlabel(_var_str) if xlabel == "" else ax.set_xlabel(xlabel)
    ax.set_ylabel("Counts") if ylabel == "" else ax.set_ylabel(ylabel)
    ax.set_title (_var_str) if title  == "" else ax.set_title (title)

    if bin_labels is not None:
        ax.set_xticks(bins)
        ax.set_xticklabels(bin_labels)
    else:
        ax.xaxis.set_minor_locator(_clipped_minor_locator(bins[0], bins[-1]))

    # Apply legend with custom kwargs. Since stacks now use opaque pre-blended
    # facecolors, the auto-registered handles carry both fill and hatch and
    # render correctly in both the Agg (screen/PNG) and PDF backends.
    default_legend_kwargs = {'ncols': 2, 'loc': 'upper right'}
    if legend_kwargs:
        default_legend_kwargs.update(legend_kwargs)
    legend = ax.legend(**default_legend_kwargs)
    legend.set_zorder(_TEXT_ZORDER)

    return bins, steps, total_err, syst_dict

def plot_var_pdg(**args):
    """Backward-compatible wrapper: calls :func:`plot_var` with ``pdg=True``.

    All keyword arguments are forwarded unchanged. See :func:`plot_var` for the
    full parameter list and the 4-tuple return value.
    """
    return plot_var(pdg=True,**args)

def data_plot_overlay(indf: pd.DataFrame,
                      var: str | tuple,
                      bins: list[float] | np.ndarray,
                      ax = None,
                      normalize: bool = False,
                      overflow: bool = True) -> tuple[np.ndarray, np.ndarray, object]:
    """Overlay data as points with Poisson errors on an axis.

    Parameters
    ----------
    indf : pandas.DataFrame
        Dataframe containing the data to plot.
    var : str | tuple
        Column name (or multi-index tuple) to histogram.
    bins : array-like
        Bin edges for the histogram.
    ax : matplotlib.axes.Axes, optional
        Axis to draw on. If None the current axis is used.
    normalize : bool, default False
        If True, normalize the histogram by its integral (uses bin widths).
    overflow : bool, default True
        If True, fold values above ``bins[-1]`` into the last bin.

    Returns
    -------
    hist : np.ndarray
        Per-bin counts (or normalized values).
    errors : np.ndarray
        Per-bin Poisson errors (sqrt of raw counts, then rescaled if normalized).
    plot : matplotlib.Artist
        The object returned by ``ax.errorbar``.
    """
    if ax is None:
        ax = plt.gca()

    df = indf
    if isinstance(df, pd.DataFrame):
        df = ensure_lexsorted(df, axis=0)
        df = ensure_lexsorted(df, axis=1)

    hist = get_hist1d(data=df[var], bins=bins, overflow=overflow)
    errors = np.sqrt(hist)
    bin_widths = np.diff(bins)

    label = "Data" 
    label += f" ({np.sum(hist,dtype=int):,})" if np.sum(hist) < 1e6 else f"({np.sum(hist):.2e})"
    
    if normalize:
        total_integral = np.sum(hist * bin_widths)
        hist = hist / total_integral
        errors = errors / total_integral
    
    bin_centers = 0.5*(bins[1:] + bins[:-1])
    plot = ax.errorbar(
        bin_centers, hist, yerr=errors,
        capsize=2, elinewidth=1,
        fmt='.', markersize=5, color='black',zorder=1e3,label=label)
    return hist, errors, plot

def plot_mc_data(mc_df: pd.DataFrame,
                 data_df: pd.DataFrame,
                 var: str | tuple,
                 bins: list[float] | np.ndarray,
                 bin_labels: list[str] | None = None,
                 figsize: tuple[int, int] = (7, 6),
                 fig: plt.Figure | None = None,
                 ax_main: plt.Axes | None = None,
                 ax_sub: plt.Axes | None = None,
                 ratio_min: float = 0.0,
                 ratio_max: float = 2.0,
                 annot: bool = True,
                 data_first: bool = True,
                 savefig: str = "",
                 config: PlottingConfig | None = None,
                 **kwargs) -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """Create a combined MC stack + data overlay plot with a data/MC ratio subplot.

    Calls :func:`plot_var` for the MC stack and :func:`data_plot_overlay` for the
    data points, then draws a ratio panel and annotates with the integrated Data/MC
    ratio and a chi-squared goodness-of-fit test.

    Parameters
    ----------
    mc_df : pandas.DataFrame
        MC dataframe passed to :func:`plot_var`.
    data_df : pandas.DataFrame
        Observed-data dataframe passed to :func:`data_plot_overlay`.
    var : str | tuple
        Column (or multi-index tuple) to histogram.
    bins : array-like
        Bin edges for the histograms.
    bin_labels : list of str, optional
        Custom tick labels placed at each bin edge on both axes.
    figsize : tuple, default (7, 6)
        Figure size passed to ``plt.figure``. Ignored when ``fig`` is provided.
    fig : matplotlib.figure.Figure, optional
        Pre-created figure. Must be supplied together with ``ax_main`` and
        ``ax_sub`` to embed this plot in an existing layout. When any of the
        three is None a new figure is created.
    ax_main : matplotlib.axes.Axes, optional
        Pre-created upper axes. The caller is responsible for having set
        ``sharex=ax_main`` on ``ax_sub`` when constructing the axes.
    ax_sub : matplotlib.axes.Axes, optional
        Pre-created lower (ratio) axes.
    ratio_min, ratio_max : float, default (0.0, 2.0)
        y-axis limits for the ratio subplot.
    ylim_scale : float, default 1.5
        Multiply the auto upper y-limit of the main panel by this factor.
        Set to 1.0 to leave the y-axis unchanged.
    annot : bool, default True
        If True, annotate the main axis with the integrated Data/MC ratio and
        the chi-squared / p-value.
    savefig : str, optional
        If non-empty, save the figure to this path with ``bbox_inches='tight'``.
    config : PlottingConfig, optional
        Style/display options. Keyword arguments take priority.
    **kwargs
        Forwarded to :func:`plot_var` (e.g. ``scale``, ``pdg``, ``xlabel``,
        ``systs``, ``hatch``, ``normalize``, ``legend_kwargs``).

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax_main : matplotlib.axes.Axes
        The upper (MC stack + data) axis.
    ax_sub : matplotlib.axes.Axes
        The lower (data/MC ratio) axis.
    mc_dict : dict
        The syst dict returned by :func:`plot_var`, including ``'__total_cov__'``.
    """
    _p = {f.name: getattr(config, f.name) for f in _dc_fields(config)} if config is not None else {}
    _p.update(kwargs)
    ratio_min  = _p.get('ratio_min', ratio_min)
    ratio_max  = _p.get('ratio_max', ratio_max)
    ylim_scale = _p.get('ylim_scale', 1.5)
    data_first = _p.get('data_first', data_first)
    if fig is None or ax_main is None or ax_sub is None:
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(2, 1, height_ratios=[6, 1], hspace=0.05)
        ax_main = fig.add_subplot(gs[0])
        ax_sub = fig.add_subplot(gs[1], sharex=ax_main)

    normalize = _p.get('normalize', False)
    overflow  = _p.get('overflow', True)

    # Data is always plotted as raw counts; when normalize=True, MC is scaled so
    # its area matches the data area rather than dividing data by its own integral.
    data_args = dict(indf=data_df, var=var, bins=bins, ax=ax_main, normalize=False, overflow=overflow)
    data_hist, data_err, data_plot = data_plot_overlay(**data_args)

    mc_kwargs = dict(kwargs)
    _systs_kwarg = _p.get('systs', None)
    if (isinstance(_systs_kwarg, SystematicsOutput) or
            type(_systs_kwarg).__name__ == 'SystematicsOutput'):
        mc_kwargs.setdefault('err_band_label', "MC+Cosmic\nTotal Uncertainty")
    if normalize:
        _mc_wt  = _get_weight_column(mc_df)
        _mc_raw = get_hist1d(
            data=mc_df[var],
            weights=mc_df[_mc_wt] if _mc_wt is not None else None,
            bins=np.asarray(bins), overflow=overflow,
        )
        _bw       = np.diff(np.asarray(bins))
        _mc_area  = float(np.sum(_mc_raw * _bw))
        _dat_area = float(np.sum(data_hist * _bw))
        if _mc_area > 0:
            mc_kwargs['scale'] = _dat_area / _mc_area
        mc_kwargs['normalize'] = False
    mc_args = dict(indf=mc_df, var=var, bins=bins, ax=ax_main, config=config, **mc_kwargs)

    mc_bins, mc_steps, mc_err, mc_dict = plot_var(**mc_args)

    xmin, xmax = ax_main.get_xlim()
    nbins      = len(bins) - 1
    mc_tot     = mc_steps[-1][1:]  # last step contains the total MC counts

    # MC covariance matrix — full 2D when cases 1/2 were used in plot_var,
    # diagonal stat-only for case 3.
    mc_total_cov = mc_dict.get('__total_cov__') if isinstance(mc_dict, dict) else None
    has_full_cov = isinstance(mc_total_cov, np.ndarray) and mc_total_cov.shape == (nbins, nbins)
    mc_cov       = mc_total_cov if has_full_cov else np.diag(np.square(mc_err))
    # __mcstat_err__ always holds the per-bin MC stat regardless of how systematics were computed.
    _mc_st       = mc_dict.get('__mcstat_err__', mc_err) if isinstance(mc_dict, dict) else mc_err

    _draw_ratio_panel(ax_sub, mc_bins, data_hist, data_err, mc_tot, mc_err,
                      ratio_min, ratio_max, xlim=(xmin, xmax))

    # Move xlabel to ratio panel and suppress top-panel x-axis tick labels.
    ax_sub.set_xlabel(ax_main.get_xlabel())
    ax_main.set_xlabel("")
    plt.setp(ax_main.get_xticklabels(), visible=False)
    ax_main.tick_params(axis='x', which='both', bottom=True, top=False)

    cut_val = _p.get('cut_val', None)
    if cut_val is not None:
        for cut in cut_val:
            ax_sub.axvline(cut, color='black', linestyle='--', linewidth=1.0, alpha=0.25, zorder=1e2)

    if annot:
        ann_lines = _ratio_annotation_lines(data_hist, data_err, mc_tot, mc_cov, _mc_st)
        if ann_lines:
            _legend_loc = str((_p.get('legend_kwargs') or {}).get('loc', '')).lower()
            _annotate_below_legend(fig, ax_main, "\n".join(ann_lines), legend_loc=_legend_loc)

    if bin_labels is not None:
        ax_main.set_xticks(bins)
        plt.setp(ax_main.get_xticklabels(), visible=False)
        ax_main.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax_sub.set_xticks(bins)
        ax_sub.set_xticklabels(bin_labels)
    else:
        ax_sub.xaxis.set_minor_locator(_clipped_minor_locator(mc_bins[0], mc_bins[-1]))
    ax_sub.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())


    if ylim_scale != 1.0:
        ax_main.set_ylim(top=ax_main.get_ylim()[1] * ylim_scale)

    if data_first:
        _leg_kw = {'ncols': 2, 'loc': 'upper right'}
        _leg_kw.update(_p.get('legend_kwargs') or {})
        _reorder_legend_data_first(ax_main, _leg_kw)

    if savefig!="":
        plt.savefig(savefig,bbox_inches='tight')

    return fig, ax_main, ax_sub, mc_dict


def plot_mc_data_ccbc(
    mc_df: pd.DataFrame,
    data_df: pd.DataFrame,
    side_mc_df: pd.DataFrame,
    side_data_df: pd.DataFrame,
    var: str | tuple,
    bins: np.ndarray,
    side_var: str | tuple,
    scale: float,
    ccbc_cov: dict | None = None,
    allowed_keys: tuple = ("GENIE", "Flux", "Geant4", "MCstat"),
    Ps_output: SystematicsOutput | None = None,
    Bs_output: SystematicsOutput | None = None,
    nc_output: SystematicsOutput | None = None,
    overflow: bool = True,
    figsize: tuple[int, int] = (7, 6),
    fig: plt.Figure | None = None,
    ax_main: plt.Axes | None = None,
    ax_sub: plt.Axes | None = None,
    ratio_min: float = 0.0,
    ratio_max: float = 2.0,
    ylim_scale: float = 1.5,
    xlabel: str = "",
    ylabel: str = "Events",
    title: str = "",
    signal_label: str = "Signal",
    bkg_label: str = "Background (w/ CCBC)",
    signal_color: str = "C0",
    bkg_color: str = "C1",
    signal_split: dict | None = None,
    counts: bool = False,
    percents: bool = False,
    data_first: bool = True,
    cut_val: list | None = None,
    bin_labels: list | None = None,
    legend_kwargs: dict | None = None,
    legend_columns: list[list[int]] | None = None,
    annot: bool = True,
    internal: bool = True,
    savefig: str = "",
) -> tuple[plt.Figure, plt.Axes, plt.Axes, dict]:
    """MC+data plot with CCBC-constrained background (systs=True path).

    Stacks signal (``signal == 0``) and CCBC-constrained background
    (``signal != 0``) using universe columns already present in the DataFrames,
    draws a ``cov_ms_ms`` syst band, data overlay, ratio panel, and chi-sq
    annotation — mirroring :func:`plot_mc_data`.

    Parameters
    ----------
    mc_df : pd.DataFrame
        Signal-region MC DataFrame (must have a ``signal`` column and universe
        weight columns so ``systs=True`` works).
    data_df : pd.DataFrame
        Signal-region data DataFrame.
    side_mc_df : pd.DataFrame
        Sideband MC DataFrame (universe columns required).
    side_data_df : pd.DataFrame
        Sideband data DataFrame.
    var : str or tuple
        Variable to plot in the signal region (and used as the sideband
        variable after ``side_var`` is applied).
    bins : np.ndarray
        Shared bin edges for both the signal region and sideband.
    side_var : str or tuple
        Variable to histogram in the sideband DataFrames.
    scale : float
        POT normalization factor applied to all MC histograms and covariances
        so they are in the same units as the data (``data_pot / mcbnb_pot``).
        Required — there is no safe default since omitting it would silently
        compare MC in mcbnb-POT units against data in data-POT units.
    ccbc_cov : dict, optional
        Pre-computed output of :func:`~nueana.ccbc.ccbc_cov_from_universes` or
        :func:`~nueana.ccbc.ccbc_cov_from_outputs`. When supplied, no CCBC
        recomputation is done regardless of whether ``Ps/Bs/nc_output`` are also
        given — pass this when looping over many signal-region variables so the
        sideband work is done once.
    allowed_keys : tuple of str
        Systematic categories forwarded to the CCBC covariance function.
    Ps_output : SystematicsOutput, optional
        Full systematics for signal-only events in the signal region from
        :func:`~nueana.funcs.get_total_cov` (e.g. ``event_type='signal'``).
        When all three of ``Ps_output``, ``Bs_output``, and ``nc_output`` are
        provided and ``ccbc_cov`` is None, :func:`~nueana.ccbc.ccbc_cov_from_outputs`
        is called instead of the universe-histogram path — enabling detector
        variations and normalisation uncertainties to enter the CCBC constraint.
        The ``rate_hist_cv`` on each output is also used as the CV histogram,
        overriding the computation from ``mc_df`` / ``side_mc_df``.
    Bs_output : SystematicsOutput, optional
        Full systematics for background-only events in the signal region
        (e.g. ``event_type='background'``).
    nc_output : SystematicsOutput, optional
        Full systematics for the sideband (control-region) sample
        (e.g. ``select_region='control'``).
    overflow : bool, default True
        Fold out-of-range values into edge bins.
    fig : matplotlib.figure.Figure, optional
        Pre-created figure. Must be supplied together with ``ax_main`` and
        ``ax_sub`` to embed this plot in an existing layout (e.g. a side-by-side
        multi-panel figure). When any of the three is None a new figure is created.
    ax_main : matplotlib.axes.Axes, optional
        Pre-created upper axes. The caller is responsible for having set
        ``sharex=ax_main`` on ``ax_sub`` when constructing the axes.
    ax_sub : matplotlib.axes.Axes, optional
        Pre-created lower (ratio) axes.
    signal_label, bkg_label : str
        Legend labels for the two stack categories.
    signal_color, bkg_color : str
        Fill colours for the two stack categories.
    signal_split : dict, optional
        Carve the signal stack into two sub-stacks for display. Dict with keys
        ``mask`` (callable returning a boolean Series/array), ``label``,
        ``color``, and optionally ``hatch`` (default ``"\\\\"``). The mask
        receives ``mc_df`` and is combined with the signal selection, e.g.
        ``analysis.truth_nuebar_mask``. Use direct column keys in masks, not
        chained access like ``df.slc.truth.pdg`` (very slow on wide frames).
        The per-bin sub-signal fraction from ``mc_df`` is applied to the
        signal stack, so the split never exceeds the signal stack. The CCBC covariance and total-error band
        are unchanged — this is a visual split only.
    counts : bool, default False
        If True, append scaled event counts to each category's legend label.
    percents : bool, default False
        If True, append each category's percentage of the total MC to its
        legend label.
    cut_val : list of float, optional
        x-values for vertical dashed cut lines.
    legend_kwargs : dict, optional
        Forwarded to ``ax_main.legend()``, overriding ``ncols=2, loc='upper right'``.
    legend_columns : list of list of int, optional
        Explicit legend layout: one inner list per column, giving entry indices
        top to bottom. Entry order is Data (when ``data_first``), Background,
        [split sub-signal], Signal, Uncertainty band. Shorter columns are padded
        with blank entries and ``ncols`` is set to ``len(legend_columns)``.
        E.g. ``[[0, 1], [2, 3, 4]]`` puts 2 entries left and 3 right.
    annot : bool, default True
        Annotate with integrated Data/Pred. ratio and chi-sq / p-value.
    savefig : str, optional
        Path to save the figure; skipped when empty.

    Returns
    -------
    fig, ax_main, ax_sub, out_dict
        ``out_dict`` contains ``ccbc_cov``, ``constrained_bkg``,
        ``cov_ms_ms``, and ``total_cov`` for downstream reuse.
    """
    from .ccbc import ccbc_cov_from_universes, ccbc_cov_from_outputs, get_constrained_background

    mc_df      = ensure_lexsorted(mc_df,      axis=1)
    side_mc_df = ensure_lexsorted(side_mc_df, axis=1)

    sig_mask = mc_df.signal == 0
    bkg_mask = ~sig_mask

    _weight_col = _get_weight_column(mc_df)
    _side_weight_col = _get_weight_column(side_mc_df)

    # Columns first, then rows: mc_df[mask] would copy every universe column.
    _mc_x = mc_df[var]
    _mc_w = mc_df[_weight_col] if _weight_col else None
    cv_ps = get_hist1d(
        data=_mc_x[sig_mask],
        weights=_mc_w[sig_mask] if _mc_w is not None else None,
        bins=bins, overflow=overflow,
    )
    cv_bs = get_hist1d(
        data=_mc_x[bkg_mask],
        weights=_mc_w[bkg_mask] if _mc_w is not None else None,
        bins=bins, overflow=overflow,
    )

    # Override CV histograms from output objects when provided.
    _use_outputs = (Ps_output is not None and Bs_output is not None and nc_output is not None)
    if _use_outputs:
        cv_ps = np.asarray(Ps_output.rate_hist_cv, dtype=float)
        cv_bs = np.asarray(Bs_output.rate_hist_cv, dtype=float)

    # Build CCBC covariance — reuse cached dict if supplied; otherwise compute from
    # outputs (full syst) or universe columns in mc_df (GENIE+Flux+G4+MCstat only).
    # ccbc_cov functions scale the covariances to data_pot² units internally.
    _data_nc_raw = get_hist1d(data=side_data_df[side_var], bins=bins, overflow=overflow)
    data_stat_nc = np.diag(_data_nc_raw)
    if ccbc_cov is None:
        if _use_outputs:
            ccbc_cov = ccbc_cov_from_outputs(
                Ps_output, Bs_output, nc_output,
                allowed_keys=allowed_keys,
                data_stat_nc=data_stat_nc,
                scale=scale,
            )
        else:
            from .syst import get_syst_hists
            syst_ps_h, _ = get_syst_hists(mc_df[sig_mask],  var,      bins)
            syst_bs_h, _ = get_syst_hists(mc_df[bkg_mask],  var,      bins)
            syst_nc_h, _ = get_syst_hists(side_mc_df,       side_var, bins)
            cv_nc = get_hist1d(
                data=side_mc_df[side_var],
                weights=side_mc_df[_side_weight_col] if _side_weight_col else None,
                bins=bins, overflow=overflow,
            )
            ccbc_cov = ccbc_cov_from_universes(
                syst_ps_h, cv_ps,
                syst_bs_h, cv_bs,
                syst_nc_h, cv_nc,
                allowed_keys=allowed_keys,
                data_stat_nc=data_stat_nc,
                scale=scale,
            )

    # cv_bs/cv_nc in ccbc_cov are already in data_pot units; pass raw data counts
    # directly so (data_nc - cv_nc) is a meaningful residual.  The returned
    # constrained_bkg is in data_pot units — no further * scale needed.
    constrained_bkg = get_constrained_background(ccbc_cov, _data_nc_raw)
    print(f"Constrained background integral: {np.sum(constrained_bkg):.2f} events")

    # MC stat variance (sum of w^2 per bin) for the combined stack.
    mc_stat_var = get_hist1d(
        data=mc_df[var],
        weights=np.square(mc_df[_weight_col]) if _weight_col else None,
        bins=bins, overflow=overflow,
    )

    # cov_ms_ms is already in data_pot² units.  For the outputs path, MCstat is
    # incorporated via rate_syst_dict; for the universe path add it separately
    # (mc_stat_var is in mcbnb_pot² → multiply by scale²).
    cov_ms_ms = np.asarray(ccbc_cov["cov_ms_ms"])
    if _use_outputs:
        total_cov = cov_ms_ms
    else:
        total_cov = cov_ms_ms + np.diag(mc_stat_var) * scale ** 2
    total_err = np.sqrt(np.clip(np.diag(total_cov), 0.0, None))

    # --- Draw ---
    if fig is None or ax_main is None or ax_sub is None:
        fig = plt.figure(figsize=figsize)
        gs      = GridSpec(2, 1, height_ratios=[6, 1], hspace=0.05)
        ax_main = fig.add_subplot(gs[0])
        ax_sub  = fig.add_subplot(gs[1], sharex=ax_main)

    alpha  = 0.4
    nbins  = len(bins) - 1

    sig_hist = cv_ps * scale
    bkg_hist = constrained_bkg

    def _fmt_count(n):
        return f" ({int(n):,})" if n < 1e6 else f" ({n:.2e})"

    # Optional sub-signal partition (display only). The per-bin sub-signal
    # fraction is taken from mc_df[sig_mask] and applied to sig_hist, so the
    # split stays within [0, sig_hist] even when sig_hist comes from Ps_output
    # rather than from mc_df.
    if signal_split is not None:
        # Columns first, then rows: mc_df[sig_mask] would copy every universe column.
        sub_mask = sig_mask & np.asarray(signal_split["mask"](mc_df), dtype=bool)
        _x       = mc_df[var]
        _w       = mc_df[_weight_col] if _weight_col else None
        _df_sig  = get_hist1d(data=_x[sig_mask], weights=_w[sig_mask] if _w is not None else None,
                              bins=bins, overflow=overflow)
        _df_sub  = get_hist1d(data=_x[sub_mask], weights=_w[sub_mask] if _w is not None else None,
                              bins=bins, overflow=overflow)
        sub_frac  = np.divide(_df_sub, _df_sig, out=np.zeros_like(_df_sig, dtype=float),
                              where=_df_sig > 0)
        sub_hist  = sig_hist * sub_frac
        main_hist = sig_hist - sub_hist
        sub_label = signal_split["label"]
        sub_color = signal_split["color"]
        sub_hatch = signal_split.get("hatch", "\\\\")
    else:
        main_hist = sig_hist
        sub_hist  = None

    if counts:
        signal_label = signal_label + _fmt_count(np.sum(main_hist))
        bkg_label    = bkg_label    + _fmt_count(np.sum(bkg_hist))
        if signal_split is not None:
            sub_label = sub_label + _fmt_count(np.sum(sub_hist))
    if percents:
        _total = np.sum(sig_hist) + np.sum(bkg_hist)
        if _total > 0:
            signal_label = signal_label + f" ({np.sum(main_hist) / _total * 100:.1f}%)"
            bkg_label    = bkg_label    + f" ({np.sum(bkg_hist)  / _total * 100:.1f}%)"
            if signal_split is not None:
                sub_label = sub_label + f" ({np.sum(sub_hist) / _total * 100:.1f}%)"

    # Stacked fill: background first (bottom), signal on top.
    # zorder mirrors plot_var: bottom-of-stack sits on top in draw order so its
    # edge is visible above the stacks above it; error band sits above all stacks.
    bkg_step = np.insert(bkg_hist, 0, bkg_hist[0])
    tot_step = np.insert(sig_hist + bkg_hist, 0, (sig_hist + bkg_hist)[0])
    ncat     = 3 if signal_split is not None else 2

    # Opaque pre-blended facecolors so any hatch strokes survive the PDF
    # backend's /CA group (mirrors plot_var's treatment). Visually identical
    # to the translucent colors on a white axes background.
    ax_main.fill_between(bins, 0,        bkg_step, step="pre",
                         facecolor=_blend_on_white(mpl.colors.to_rgba(bkg_color, alpha)),
                         edgecolor=mpl.colors.to_rgba(bkg_color, 0.99),
                         lw=1, label=bkg_label, zorder=ncat)
    if signal_split is not None:
        # Sub-signal stacked directly above background; main signal on top.
        sub_step = np.insert(bkg_hist + sub_hist, 0, (bkg_hist + sub_hist)[0])
        ax_main.fill_between(bins, bkg_step, sub_step, step="pre",
                             facecolor=_blend_on_white(mpl.colors.to_rgba(sub_color, alpha)),
                             edgecolor=mpl.colors.to_rgba(sub_color, 0.99),
                             hatch=sub_hatch,
                             lw=1, label=sub_label, zorder=ncat - 1)
        ax_main.fill_between(bins, sub_step, tot_step, step="pre",
                             facecolor=_blend_on_white(mpl.colors.to_rgba(signal_color, alpha)),
                             edgecolor=mpl.colors.to_rgba(signal_color, 0.99),
                             lw=1, label=signal_label, zorder=ncat - 2)
    else:
        ax_main.fill_between(bins, bkg_step, tot_step, step="pre",
                             facecolor=_blend_on_white(mpl.colors.to_rgba(signal_color, alpha)),
                             edgecolor=mpl.colors.to_rgba(signal_color, 0.99),
                             lw=1, label=signal_label, zorder=ncat - 1)

    _err_label = ("MC+Cosmic\nTotal Uncertainty" if _use_outputs
                  else "MC stat.+syst.\n(GENIE+Flux+G4)")
    _draw_step_band(ax_main, bins, total_err, center=tot_step,
                    color=_blend_on_white(mpl.colors.to_rgba("gray", 0.75)),
                    lw=0.0, facecolor="none", hatch="//////",
                    label=_err_label, zorder=ncat + 1)

    # Data overlay.
    data_hist   = get_hist1d(data=data_df[var], bins=bins, overflow=overflow)
    data_err    = np.sqrt(data_hist)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    data_count_label = (f" ({int(np.sum(data_hist)):,})" if np.sum(data_hist) < 1e6
                        else f" ({np.sum(data_hist):.2e})")
    ax_main.errorbar(bin_centers, data_hist, yerr=data_err,
                     fmt='.', color='black', zorder=1e3,
                     markersize=5, capsize=2, elinewidth=1,
                     label="Data" + data_count_label)

    # Ratio panel.
    mc_tot     = sig_hist + bkg_hist
    xmin, xmax = ax_main.get_xlim()
    _draw_ratio_panel(ax_sub, bins, data_hist, data_err, mc_tot, total_err,
                      ratio_min, ratio_max, xlim=(xmin, xmax))

    if cut_val is not None:
        for cut in cut_val:
            ax_main.axvline(cut, lw=2, color="gray", linestyle="--", zorder=nbins + 2)
            ax_sub.axvline (cut, lw=2, color="black", linestyle="--", alpha=0.5, zorder=1e2)

    # Compute annotation values before drawing legend (no canvas ops yet).
    # total_cov already includes the MC stat term on the diagonal (added
    # explicitly on the universe path, folded in via rate_syst_dict on the
    # outputs path), so _ratio_annotation_lines can split stat vs syst
    # uniformly using the scaled per-bin stat error.
    ann_lines: list[str] = []
    if annot:
        mc_stat_err_bin = np.sqrt(mc_stat_var) * scale
        ann_lines = _ratio_annotation_lines(
            data_hist, data_err, mc_tot, total_cov, mc_stat_err_bin,
        )

    _var_str = var if isinstance(var, str) else '_'.join(str(v) for v in var)
    ax_sub.set_xlabel(_var_str if xlabel == "" else xlabel,)# fontsize=12)
    ax_main.set_xlabel("")
    ax_main.set_ylabel("Events" if ylabel == "" else ylabel,)# fontsize=12)
    ax_main.set_title(_var_str if title == "" else title)
    plt.setp(ax_main.get_xticklabels(), visible=False)
    ax_main.tick_params(axis='x', which='both', bottom=True, top=False)

    if bin_labels is not None:
        ax_main.set_xticks(bins)
        plt.setp(ax_main.get_xticklabels(), visible=False)
        ax_main.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax_sub.set_xticks(bins)
        ax_sub.set_xticklabels(bin_labels)
    else:
        ax_sub.xaxis.set_minor_locator(_clipped_minor_locator(bins[0], bins[-1]))
    ax_sub.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())

    if ylim_scale != 1.0:
        ax_main.set_ylim(bottom=0, top=ax_main.get_ylim()[1] * ylim_scale)

    _leg_kw = {'ncols': 2, 'loc': 'upper right'}
    if legend_kwargs:
        _leg_kw.update(legend_kwargs)
    if legend_columns is not None:
        _legend_by_columns(ax_main, _leg_kw, legend_columns, data_first=data_first)
    else:
        ax_main.legend(**_leg_kw).set_zorder(_TEXT_ZORDER)
        if data_first:
            _reorder_legend_data_first(ax_main, _leg_kw)

    if annot and ann_lines:
        _annotate_below_legend(fig, ax_main, "\n".join(ann_lines),
                               legend_loc=str(_leg_kw.get('loc', '')).lower())

    if savefig:
        plt.savefig(savefig, bbox_inches='tight')

    out_dict = {
        "ccbc_cov":        ccbc_cov,
        "constrained_bkg": constrained_bkg,
        "cov_ms_ms":       cov_ms_ms,
        "total_cov":       total_cov,
    }
    return fig, ax_main, ax_sub, out_dict


def plot_detvar(
    detvar_dict: dict,
    key: str,
    var: str | tuple,
    bins: np.ndarray,
    figsize: tuple[int, int] = (5, 5),
    xlabel: str = "",
    ylabel: str = "Events",
    ratio_min: float = 0.5,
    ratio_max: float = 1.5,
    internal: bool = True,
    bin_labels: list[str] | None = None,
) -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """Compare DV and CV histograms for one detector variation entry.

    Parameters
    ----------
    detvar_dict : dict
        Detector variation dictionary as returned by
        :func:`~nueana.detvar.store.load_detvar_dict`.
    key : str
        Group name to plot (a key in ``detvar_dict``).
    var : str or tuple
        Column to histogram.
    bins : np.ndarray
        Bin edges.
    figsize : tuple, default (5, 5)
    xlabel : str, optional
        x-axis label placed on the ratio panel.
    ylabel : str, default "Events"
    ratio_min, ratio_max : float, default (0.5, 1.5)
        y-axis limits for the DV/CV ratio subplot.
    bin_labels : list of str, optional
        Custom tick labels placed at each bin edge on the ratio panel.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax_main : matplotlib.axes.Axes
        Upper panel with CV and DV histograms.
    ax_ratio : matplotlib.axes.Axes
        Lower panel with DV/CV ratio.
    """
    entry  = detvar_dict[key]
    cv_df  = ensure_lexsorted(entry['cv_df'], axis=1)

    cv_hist = get_hist1d(data=cv_df[var], bins=bins)

    dv_entry = entry['dv_df']
    dv_dfs   = dv_entry if isinstance(dv_entry, list) else [dv_entry]
    dv_hists = [
        get_hist1d(data=ensure_lexsorted(dv, axis=1)[var], bins=bins)
        for dv in dv_dfs
    ]

    fig = plt.figure(figsize=figsize)
    gs       = GridSpec(2, 1, height_ratios=[4, 1], hspace=0.15)
    ax_main  = fig.add_subplot(gs[0])
    ax_ratio = fig.add_subplot(gs[1])

    ax_main.stairs(cv_hist, bins, color='black', lw=1.5, label='CV')
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    norm_lines = []
    cv_total = np.sum(cv_hist)
    for i, dv_hist in enumerate(dv_hists):
        label = f'DV {i}' if len(dv_hists) > 1 else 'DV'
        color = colors[i % len(colors)]
        ax_main.stairs(dv_hist, bins, color=color, lw=1.5, linestyle='--', label=label)
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.where(cv_hist > 0, dv_hist / cv_hist, np.nan)
        ax_ratio.stairs(ratio, bins, color=color, lw=1.5, linestyle='--')
        if cv_total > 0:
            norm_ratio = np.sum(dv_hist) / cv_total
            prefix = f'DV {i}/CV' if len(dv_hists) > 1 else 'DV/CV'
            norm_lines.append(f"{prefix}: {norm_ratio:.4f}")

    ax_ratio.axhline(1.0, color='black', lw=1)
    ax_ratio.set_ylim(ratio_min, ratio_max)
    ax_ratio.set_ylabel("DV / CV")
    if xlabel:
        ax_ratio.set_xlabel(xlabel)

    xmin, xmax = ax_main.get_xlim()
    ax_ratio.set_xlim(xmin, xmax)

    ax_main.set_ylabel(ylabel)
    ax_main.set_title(key)
    ax_main.legend()
    if norm_lines:
        _annotate_below_legend(fig, ax_main, "\n".join(norm_lines))

    if bin_labels is not None:
        ax_main.set_xticks(bins)
        ax_main.set_xticklabels(bin_labels)
        ax_main.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax_ratio.set_xticks(bins)
        ax_ratio.set_xticklabels(bin_labels)
    else:
        ax_main.xaxis.set_minor_locator(_clipped_minor_locator(bins[0], bins[-1]))
        ax_ratio.xaxis.set_minor_locator(_clipped_minor_locator(bins[0], bins[-1]))

    return fig, ax_main, ax_ratio


def _combine_syst_uncertainties(syst_df: pd.DataFrame) -> np.ndarray:
    """Combine per-row uncertainty arrays into a single per-bin band."""
    if hasattr(syst_df, 'empty') and syst_df.empty:
        return np.array([])

    if isinstance(syst_df, pd.Series):
        unc_values = np.stack(syst_df.to_numpy())
    else:
        unc_values = np.stack(syst_df['unc_diag'].to_numpy())
    return np.sqrt(np.sum(np.square(unc_values), axis=0))


# ---------------------------------------------------------------------------
# Shared scaffolding helpers for plot_syst_category_breakdown / _breakdown / _summary
# ---------------------------------------------------------------------------

def _make_syst_axes(
    n: int,
    figsize: tuple[int, int] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Create a 1×n grid of syst-plot axes (dpi=300, wspace=0.3)."""
    if figsize is None:
        figsize = (5 * n, 4)
    fig, axes = plt.subplots(1, n, figsize=figsize, dpi=300)
    if n == 1:
        axes = np.array([axes])
    plt.subplots_adjust(wspace=0.3)
    return fig, axes


def _unpack_syst_item(
    item: tuple,
) -> tuple:
    """Unpack a 3- or 4-tuple ``(syst_output, bins, xlabel[, bin_labels])``."""
    syst_output = item[0]
    bins        = item[1]
    xlabel      = item[2]
    bin_labels  = item[3] if len(item) > 3 else None
    return syst_output, bins, xlabel, bin_labels


def _select_syst_df(
    syst_output,
    xsec: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return ``(syst_df, cv_hist)`` from a SystematicsOutput, choosing rate vs xsec."""
    if xsec:
        if not syst_output.has_xsec:
            raise ValueError(
                "SystematicsOutput does not contain xsec results; "
                "recompute with xsec_inputs set."
            )
        return syst_output.xsec_syst_df, np.asarray(syst_output.xsec_hist_cv)
    return syst_output.rate_syst_df, np.asarray(syst_output.rate_hist_cv)


def _finalize_syst_axis(
    ax: plt.Axes,
    bins: np.ndarray,
    xlabel: str,
    xsec: bool,
    bin_labels: list[str] | None,
    region_label: str | None,
) -> None:
    """Apply shared axis decorations for the syst-plot family."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(
        "Uncertainty on the Cross Section [%]"
        if xsec else "Uncertainty on the Event Rate [%]"
    )
    ax.set_ylim(0, 35)
    ax.set_xticks(bins)
    if bin_labels is not None:
        ax.set_xticklabels(bin_labels)
    if region_label is not None:
        ax.annotate(
            text=region_label, xy=(0.02, 0.925), xycoords='axes fraction',
            fontweight='bold', alpha=0.5,
        )


def plot_syst_category_breakdown(
    syst_vars: list[tuple],
    category_dict: dict,
    region_label: str = "Signal Region",
    figsize: tuple[int, int] | None = None,
    xsec: bool = False,
    show_cv: bool = False,
    projected_pot: float = 1e20,
    group_by: str = 'category',
    show_norm_pct: bool = True,
) -> tuple[plt.Figure, np.ndarray, list, list]:
    """Plot the category-level systematics summary for any number of variables.

    Parameters
    ----------
    syst_vars : list of tuple
        One entry per variable, each a 3- or 4-tuple:
        ``(SystematicsOutput, bins, xlabel)`` or
        ``(SystematicsOutput, bins, xlabel, bin_labels)``.
    category_dict : dict
        Mapping of category name → style dict (``color``, ``label``, ``line``).
        When ``group_by='subcategory'``, keys are subcategory names (e.g.
        ``'PMT'``, ``'WireMod'``, ``'SCE'``, ``'calorimetry'``).
    region_label : str, default "Signal Region"
        Text stamped in the corner of each subplot.
    figsize : tuple, optional
        Figure size. Defaults to ``(5 * n_vars, 4)``.
    xsec : bool, default False
        If True, plot uncertainties on the cross section (``xsec_syst_df``)
        instead of the event rate (``rate_syst_df``).
    show_cv : bool, default True
        If True, overlay the predicted event-rate histogram on a twin y-axis
        (right) as a semi-transparent filled band.
    projected_pot : float, default 1e20
        POT used to scale the CV histogram to predicted event counts.
    group_by : str, default 'category'
        Column to group by: ``'category'`` (GENIE, Flux, MCstat, DetVar, …) or
        ``'subcategory'`` (PMT, WireMod, SCE, calorimetry, other for DetVar rows).
    show_norm_pct : bool, default True
        If True, append the normalisation percentage to each legend label.
        Set to False to produce cleaner labels when percentages are not needed.

    Returns
    -------
    fig, axes, cats_per_var, cat_sums_per_var
        ``cats_per_var`` and ``cat_sums_per_var`` are lists (one per variable)
        of grouped uncertainty arrays and normalisation sums.
    """
    fig, axes = _make_syst_axes(len(syst_vars), figsize)

    cats_per_var     = []
    cat_sums_per_var = []

    for ax, item in zip(axes, syst_vars):
        syst_output, bins, xlabel, bin_labels = _unpack_syst_item(item)
        syst_df, cv_hist = _select_syst_df(syst_output, xsec)

        _display_pot = getattr(syst_output, 'data_pot', None) or projected_pot
        pot_scale    = _display_pot / syst_output.mcbnb_pot

        if show_cv:
            plt.subplots_adjust(wspace=0.5)
            cv_counts = cv_hist * pot_scale
            ax_cv = ax.twinx()
            ax_cv.stairs(cv_counts, bins, fill=True, alpha=0.25, color='steelblue', lw=0)
            ax_cv.set_ylim(bottom=0, top=np.max(cv_counts) * 1.25)
            ax_cv.set_ylabel(f"Predicted Events ({format_sci(_display_pot)} POT)", color='steelblue', alpha=0.7)
            ax_cv.tick_params(axis='y', labelcolor='steelblue')
            ax_cv.set_zorder(ax.get_zorder() - 1)
            ax.set_facecolor('none')

        cat  = syst_df.sort_values('unc_norm').groupby(group_by)['unc_diag'].apply(_combine_syst_uncertainties)
        sums = syst_df.groupby(group_by)['unc_norm'].apply(lambda s: float(np.sqrt(np.sum(s**2))))
        cats_per_var.append(cat)
        cat_sums_per_var.append(sums)

        for category in category_dict.keys():
            if category not in cat.index:
                continue
            style  = category_dict[category]
            _label = (f"Data statistics\n[{format_sci(_display_pot)} POT]"
                      if category == 'Datastat' else style['label'])
            _pct = f" ({sums.get(category, 0.):.1%})" if show_norm_pct else ""
            ax.stairs(
                cat[category] * 100, bins,
                lw=1.8, linestyle=style['line'],
                label=f"{_label}{_pct}",
                color=style['color'], alpha=0.8,
            )

        tot = _combine_syst_uncertainties(syst_df)
        total_sum = float(np.sqrt(np.sum(syst_df['unc_norm'] ** 2)))
        if tot.size:
            _pct = f" ({total_sum:.1%})" if show_norm_pct else ""
            ax.stairs(tot * 100, bins, lw=2, color='black', label=f'Total{_pct}')

        _finalize_syst_axis(ax, bins, xlabel, xsec, bin_labels, region_label)

    handles, labels = axes[0].get_legend_handles_labels()
    _trans = blended_transform_factory(fig.transFigure, axes[0].transAxes)
    fig.legend(
        handles, labels,
        title=_syst_legend_title(show_norm_pct),
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        bbox_transform=_trans,
        ncols=3,
    )

    return fig, axes, cats_per_var, cat_sums_per_var


def plot_syst_breakdown(
    syst_vars: list[tuple],
    category: str,
    category_dict: dict,
    region_label: str | None = None,
    figsize: tuple[int, int] | None = None,
    xsec: bool = False,
    subcategory: str | None = None,
    show_subcategories: bool = False,
    show_norm_pct: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot the per-source systematics breakdown for one category.

    Parameters
    ----------
    syst_vars : list of tuple
        One entry per variable, each a 3- or 4-tuple:
        ``(SystematicsOutput, bins, xlabel)`` or
        ``(SystematicsOutput, bins, xlabel, bin_labels)``.
    category : str
        Category key from ``category_dict`` to plot (e.g. ``'GENIE'``,
        ``'DetVar'``). Ignored for filtering when ``subcategory`` is set, but
        still used to look up style in ``category_dict`` unless ``subcategory``
        is also a key there.
    category_dict : dict
        Mapping of category (or subcategory) name → style dict
        (``color``, ``label``, ``line``).
    region_label : str, optional
        Text stamped in the corner of each subplot.
    figsize : tuple, optional
        Figure size. Defaults to ``(5 * n_vars, 4)``.
    xsec : bool, default False
        If True, plot uncertainties on the cross section (``xsec_syst_df``)
        instead of the event rate (``rate_syst_df``).
    subcategory : str, optional
        When set, filter rows by ``syst_df.subcategory == subcategory`` instead
        of ``syst_df.category == category``. Use this to drill into DetVar
        subcategories (``'PMT'``, ``'WireMod'``, ``'SCE'``, ``'calorimetry'``).
        The style is looked up as ``category_dict[subcategory]`` if that key
        exists, otherwise falls back to ``category_dict[category]``.
    show_subcategories : bool, default False
        If True, overlay one combined line per subcategory on top of the
        individual contributions. Each subcategory line is the quadrature sum
        of all rows in that subcategory, styled via ``category_dict``. Useful
        for DetVar to see PMT, WireMod, SCE, etc. at a glance alongside the
        individual sources.
    show_norm_pct : bool, default True
        If True, append the normalisation percentage to each legend label.

    Returns
    -------
    fig, axes
    """
    _style_key = subcategory if (subcategory is not None and subcategory in category_dict) else category
    this_color = category_dict[_style_key]['color']
    this_label = category_dict[_style_key]['label']

    fig, axes = _make_syst_axes(len(syst_vars), figsize)

    for ax, item in zip(axes, syst_vars):
        syst_output, bins, xlabel, bin_labels = _unpack_syst_item(item)
        syst_df, _ = _select_syst_df(syst_output, xsec)

        if subcategory is not None:
            this_df = syst_df[syst_df.subcategory == subcategory].sort_values('unc_norm', ascending=False)
        else:
            this_df = syst_df[syst_df.category == category].sort_values('unc_norm', ascending=False)

        if show_subcategories:
            subcat_order = (
                this_df.groupby('subcategory')['unc_norm']
                .apply(lambda s: float(np.sqrt(np.sum(s**2))))
                .sort_values(ascending=False)
                .index
            )
            for subcat in subcat_order:
                group    = this_df[this_df['subcategory'] == subcat]
                style    = category_dict.get(subcat, category_dict.get(category, {}))
                unc_sum  = float(np.sqrt(np.sum(group['unc_norm'] ** 2)))
                combined = _combine_syst_uncertainties(group)
                if combined.size:
                    _pct = f" ({unc_sum:.1%})" if show_norm_pct else ""
                    ax.stairs(
                        combined * 100, bins,
                        lw=2.0, linestyle=style.get('line', '--'),
                        color=style.get('color', None),
                        label=f"{style.get('label', subcat)}{_pct}",
                    )
        else:
            for _, row in this_df.iterrows():
                ax.stairs(
                    row.unc_diag * 100, bins,
                    lw=1.5, alpha=0.5,
                    label=(row.key + (f" ({row['unc_norm']:.1%})" if show_norm_pct else "")) if row.top5 else "",
                )

        tot     = _combine_syst_uncertainties(this_df)
        tot_sum = float(np.sqrt(np.sum(this_df['unc_norm'] ** 2)))
        if tot.size:
            _pct = f" ({tot_sum:.1%})" if show_norm_pct else ""
            ax.stairs(tot * 100, bins, lw=2, color=this_color,
                      label=f'Total {this_label}{_pct}')

        _finalize_syst_axis(ax, bins, xlabel, xsec, bin_labels, region_label)
        ax.legend(title='top 5 sources')

    return fig, axes


def plot_syst_summary(
    syst_vars: list[tuple],
    category_dict: dict,
    datastat_key: str = 'Datastat',
    region_label: str | None = None,
    figsize: tuple[int, int] | None = None,
    xsec: bool = False,
    show_categories: bool = False,
    projected_pot: float = 1e20,
    ccbc_constrained: list[np.ndarray | None] | None = None,
    ccbc_norm: list[float | None] | None = None,
    ccbc_label: str = "Total (constr.)",
    show_norm_pct: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot total syst, data stat, and combined total uncertainty for any number of variables.

    Produces one panel per variable with three summary lines:

    - **Total systematics** — quadrature sum of all rows except ``datastat_key``.
    - **Data statistics** — quadrature sum of the ``datastat_key`` rows only.
    - **Total** — quadrature sum of all rows (stat + syst).

    Parameters
    ----------
    syst_vars : list of tuple
        One entry per variable, each a 3- or 4-tuple:
        ``(SystematicsOutput, bins, xlabel)`` or
        ``(SystematicsOutput, bins, xlabel, bin_labels)``.
    category_dict : dict
        Mapping of category name → style dict (``color``, ``label``, ``line``).
        Used to style the ``datastat_key`` line and, when ``show_categories=True``,
        the per-category overlay lines.
    datastat_key : str, default ``'Datastat'``
        The ``category`` value in ``syst_df`` that represents data statistics.
    region_label : str, optional
        Text stamped in the corner of each subplot.
    figsize : tuple, optional
        Figure size. Defaults to ``(5 * n_vars, 4)``.
    xsec : bool, default False
        If True, use ``xsec_syst_df`` instead of ``rate_syst_df``.
    show_categories : bool, default False
        If True, overlay a thin line per category (excluding ``datastat_key``,
        which is always drawn as the dedicated data-stat line) underneath the
        three summary lines, using styles from ``category_dict``.
    projected_pot : float, default 1e20
        POT displayed in the data-stat legend label when ``SystematicsOutput``
        has no ``data_pot`` set (i.e. when a projected estimate was used).
        When ``data_pot`` is set on the output the real data POT is used instead.
    show_norm_pct : bool, default True
        If True, append the normalisation percentage to each legend label.
    ccbc_constrained : list of ndarray or None, optional
        Per-variable fractional uncertainty arrays (values in [0, 1]) from a
        CCBC constraint. Must have the same length as ``syst_vars``; use ``None``
        entries to skip a panel. Each array must have ``len(bins) - 1`` elements.
    ccbc_norm : list of float or None, optional
        Per-variable scalar norm uncertainties (values in [0, 1]) appended to
        the legend label as a percentage, e.g. ``0.052`` → ``(5.2%)``. Use
        ``None`` entries to omit the percentage for that panel.
    ccbc_label : str, default ``"Total (constr.)"``
        Legend label for the CCBC constrained line.

    Returns
    -------
    fig, axes
    """
    fig, axes = _make_syst_axes(len(syst_vars), figsize)

    for i, (ax, item) in enumerate(zip(axes, syst_vars)):
        syst_output, bins, xlabel, bin_labels = _unpack_syst_item(item)
        syst_df, _ = _select_syst_df(syst_output, xsec)

        # POT for the data-stat label: real data POT if available, otherwise projected.
        _display_pot  = syst_output.data_pot or projected_pot
        syst_mask     = syst_df['category'] != datastat_key
        syst_rows     = syst_df[syst_mask]
        datastat_rows = syst_df[~syst_mask]

        # Optional per-category overlay (thin, behind summary lines).
        # datastat_key is excluded here — it is always drawn as the dedicated line below.
        if show_categories:
            for cat_name, group in syst_rows.groupby('category'):
                if cat_name not in category_dict:
                    continue
                style    = category_dict[cat_name]
                unc_sum  = float(np.sqrt(np.sum(group['unc_norm'] ** 2)))
                combined = _combine_syst_uncertainties(group)
                if combined.size:
                    _pct = f" ({unc_sum:.1%})" if show_norm_pct else ""
                    ax.stairs(
                        combined * 100, bins,
                        lw=1.2, linestyle=style.get('line', '-'),
                        color=style.get('color', None), alpha=0.5,
                        label=f"{style['label']}{_pct}",
                    )

        # Total systematics line (all but data stat).
        if not syst_rows.empty:
            tot_syst     = _combine_syst_uncertainties(syst_rows)
            tot_syst_sum = float(np.sqrt(np.sum(syst_rows['unc_norm'] ** 2)))
            _pct = f" ({tot_syst_sum:.1%})" if show_norm_pct else ""
            ax.stairs(
                tot_syst * 100, bins,
                lw=2.0, linestyle='-.', color='steelblue',
                label=f"Total syst.{_pct}",
            )

        # Data statistics line.
        # Label is built from _display_pot (not from category_dict['label'], which may have
        # a hardcoded POT string baked in) — same convention as plot_syst_category_breakdown.
        if not datastat_rows.empty:
            _ds_style  = category_dict.get(datastat_key, {})
            ds_unc     = _combine_syst_uncertainties(datastat_rows)
            ds_unc_sum = float(np.sqrt(np.sum(datastat_rows['unc_norm'] ** 2)))
            _pct = f" ({ds_unc_sum:.1%})" if show_norm_pct else ""
            ax.stairs(
                ds_unc * 100, bins,
                lw=2.0, linestyle=_ds_style.get('line', ':'), color=_ds_style.get('color', 'C3'),
                label=f"Data statistics\n[{format_sci(_display_pot)} POT]{_pct}",
            )

        # Total (stat + syst) line.
        tot_all     = _combine_syst_uncertainties(syst_df)
        tot_all_sum = float(np.sqrt(np.sum(syst_df['unc_norm'] ** 2)))
        if tot_all.size:
            _total_color = 'dimgray' if ccbc_constrained is not None else 'black'
            _pct = f" ({tot_all_sum:.1%})" if show_norm_pct else ""
            ax.stairs(
                tot_all * 100, bins,
                lw=2.5, linestyle='-', color=_total_color,
                label=f"Total{_pct}",
            )

        # Optional CCBC constrained total syst overlay.
        if ccbc_constrained is not None:
            _ccbc_arr = ccbc_constrained[i]
            if _ccbc_arr is not None:
                _norm = ccbc_norm[i] if ccbc_norm is not None else None
                _lbl  = f"{ccbc_label} ({_norm:.1%})" if (_norm is not None and show_norm_pct) else ccbc_label
                ax.stairs(np.asarray(_ccbc_arr) * 100, bins, lw=2.5, color='black', label=_lbl)

        _finalize_syst_axis(ax, bins, xlabel, xsec, bin_labels, region_label)
        ax.legend(title=_syst_legend_title(show_norm_pct))

    return fig, axes
