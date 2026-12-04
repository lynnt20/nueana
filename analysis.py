"""nue CC analysis configuration — the single file to edit for a new analysis.

To adapt this package to a different analysis, change this file:

- **Signal/background categories** — ``signal_categories``, ``generic_categories``,
  ``pdg_categories``, ``mode_categories``
- **Flux and normalisation constants** — ``integrated_flux``, ``POT_NORM_UNC``,
  ``NTARGETS_UNC``
- **Cut sequences** — ``DEFAULT_CUTS``, ``SIDEBAND_CUTS``
- **Signal categorisation** — ``define_signal``, ``define_generic``

Everything downstream (``select``, ``plotting``, ``syst``) reads from here.

**Customise the default cuts**::

    from nueana import DEFAULT_CUTS, modify_cut, select

    cuts = modify_cut(DEFAULT_CUTS, "dedx", min=1.5, max=3.0)
    df_sel = select(df, cuts=cuts)

**Drop a cut**::

    cuts = drop_cuts(DEFAULT_CUTS, "muon_rejection")
    cuts = drop_cuts(DEFAULT_CUTS, "direction", "shower_length")

**Add a custom cut**::

    from nueana import CutSpec
    cuts = DEFAULT_CUTS + [CutSpec("my_cut", fn=lambda df: df.x > 10)]

**Adjust a parameter of an fn-based cut** (combine with ``functools.partial``)::

    from functools import partial
    cuts = modify_cut(DEFAULT_CUTS, "muon_rejection",
                      fn=partial(cut_muon_rejection, max_track_length=100))
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
import uproot
from functools import partial

from . import config
from .classes import CutSpec, VariableConfig
from .selection import modify_cut, drop_cuts, select
from .utils import ensure_lexsorted, get_hist1d, _col
from makedf.util import *
from pyanalib.pandas_helpers import *


__all__ = [
    # physical constants
    'RHO', 'N_A', 'M_AR', 'V_SBND', 'NTARGETS',
    # categories
    'signal_categories', 'signal_categories_external', 'signal_dict',
    'generic_categories', 'generic_dict',
    'pdg_categories', 'pdg_dict',
    'mode_categories', 'mode_dict',
    'category_dict_signal', 'category_dict_control', 'detvar_subcat_dict',
    # paper presentation and uncertainty choices
    'signal_categories_paper', 'signal_hatch_paper',
    'sideband_categories_paper', 'sideband_hatch_paper',
    'truth_nuebar_mask', 'generator_colors', 'generator_linestyles',
    'ALL_UNCERTAINTY_KEYS', 'DETVAR_KEYS_EXCLUDED',
    # flux and normalisation
    'nue_flux', 'flux_vals', 'integrated_flux',
    'POT_NORM_UNC', 'NTARGETS_UNC',
    # cut helpers
    'cut_muon_rejection', 'InFiducial', 'InSpill', 'InScore',
    # cut sequences
    'DEFAULT_CUTS', 'SIDEBAND_CUTS',
    # truth categorisation
    'define_signal', 'define_generic',
    # category histogram fill functions (for plotting dispatch)
    'fill_signal_category_hists', 'fill_mode_category_hists', 'fill_pdg_category_hists',
    # analysis variables
    'electron_energy', 'electron_direction',
]


# ---------------------------------------------------------------------------
# Physical and detector constants
# ---------------------------------------------------------------------------

RHO = 1.38434        # g/cm3, liquid Ar density
N_A = 6.02214076e23 # Avogadro's number
M_AR = 40           # g, molar mass of argon
# FV_split_truncY_eastonly: 5 < |x| < 190, |y| < 190, 10 < z < 250 (both TPCs)
# + East (x<0): -190 < y < 100, 250 < z < 450
# + West (x>0):  |y| < 190,     250 < z < 450
V_SBND = (2 * 185 * 380 * 240   # both TPCs, low z
         + 185 * 290 * 200       # East TPC, high z, truncated y
         + 185 * 380 * 200)      # West TPC, high z, full y
NTARGETS = RHO * V_SBND * N_A                   # number of nucleons (nucleon molar mass ≈ 1 g/mol)


# ---------------------------------------------------------------------------
# Signal/background category definitions
# ---------------------------------------------------------------------------

# Signal == 0 is assumed to be the desired topology.
# Note: nonFV uses "C6" and dirt uses "C5" — intentionally non-sequential.
signal_categories = {
    "nueCC":       {"value": 0, "label": r"CC $\nu_e$",         "color": "C0"},
    "numuCCpi0":   {"value": 1, "label": r"CC $\nu_\mu\pi^0$",  "color": "C1"},
    "NCpi0":       {"value": 2, "label": r"NC $\nu$$\pi^0$",    "color": "C2"},
    "othernumuCC": {"value": 3, "label": r"other CC $\nu_\mu$", "color": "C3"},
    "othernueCC":  {"value": 4, "label": r"other CC $\nu_e$",   "color": "darkslateblue"},
    "otherNC":     {"value": 5, "label": r"other NC $\nu$",     "color": "C4"},
    "nonFV":       {"value": 6, "label": r"Non-FV $\nu$",       "color": "C6"},
    "dirt":        {"value": 7, "label": r"Dirt $\nu$",         "color": "C5"},
    "cosmic":      {"value": 8, "label": "cosmic",              "color": "darkgray"},
    "offbeam":     {"value": 9, "label": "offbeam",             "color": "lightgray"},
}
signal_dict = {k: v["value"] for k, v in signal_categories.items()}

# Simplified category scheme for external plots.  Each entry carries "values" (a list of
# signal_dict integers) rather than a single "value", so multiple internal categories are
# folded into one stack without modifying the signal column on the dataframe. An optional
# "mask" callable (indf -> bool Series) further restricts an entry; see
# fill_signal_category_hists.
signal_categories_external = {
    "nueCC":        {"values": [0],    "label": r"$\nu_e$ CC",           "color": "C0"},
    "numuCCpi0":    {"values": [1],    "label": r"$\nu_\mu$ CC $\pi^0$", "color": "C1"},
    "NCpi0":        {"values": [2],    "label": r"$\nu$ NC $\pi^0$",     "color": "C2"},
    "other_nu":     {"values": [3,4,5],"label": r"Other $\nu$",          "color": "C3"},
    "nonFV_dirt":   {"values": [6,7],  "label": r"Non-FV $\nu$",         "color": "C5"},
    "cosmic_bkg":   {"values": [8,9],  "label": "Cosmic",                "color": "darkgray"},
}

generic_categories = {
    "CCnu":   {"value": 0, "label": r"CC $\nu$",     "color": "C3"},
    "NCnu":   {"value": 1, "label": r"NC $\nu$",     "color": "darkslateblue"},
    "nonFV":  {"value": 2, "label": r"Non-FV $\nu$", "color": "C5"},
    "dirt":   {"value": 3, "label": r"Dirt $\nu$",   "color": "C6"},
    "cosmic": {"value": 4, "label": "cosmic",        "color": "C7"},
}
generic_dict = {k: v["value"] for k, v in generic_categories.items()}

# PDG categories for plotting. The 5 named entries use pdg-code filtering; the 4
# extras (pdg=None) use filter-based population selection. Insertion order matters:
# named entries must precede extras so that "other_nu" is built from the remainder.
pdg_categories = {
    r"$e$":            {"pdg": 11,   "color": "C0"},
    r"$\mu$":          {"pdg": 13,   "color": "C1"},
    r"$\gamma$":       {"pdg": 22,   "color": "C2"},
    r"$p$":            {"pdg": 2212, "color": "C3"},
    r"$\pi^{+/-}$":    {"pdg": 211,  "color": "darkslateblue"},
    r"non-$\nu$ $e$":  {"pdg": None, "color": "C4",       "filter": "notprim"},
    "cosmic":          {"pdg": None, "color": "darkgray",  "filter": "cosmic"},
    "offbeam":         {"pdg": None, "color": "lightgray", "filter": "offbeam"},
    "other":           {"pdg": None, "color": "sienna",    "filter": "other_nu"},
}
pdg_dict = pdg_categories

_mode_palette = sns.color_palette("Dark2", n_colors=7)
mode_categories = {
    "QE":            {"value": 0,    "color": _mode_palette[0]},
    "RES":           {"value": 1,    "color": _mode_palette[1]},
    "DIS":           {"value": 2,    "color": _mode_palette[2]},
    "COH":           {"value": 3,    "color": _mode_palette[3]},
    "MEC":           {"value": 10,   "color": _mode_palette[4]},
    r"other $\nu$":  {"value": None, "color": _mode_palette[5], "filter": "other_nu"},
    r"non $\nu$":    {"value": None, "color": "darkgray",       "filter": "non_nu"},
}
mode_dict = {k: v["value"] for k, v in mode_categories.items() if v["value"] is not None}

# ---------------------------------------------------------------------------
# Category histogram fill functions
#
# These live here (alongside the category dicts) so all category-related logic
# is co-located.  ``plotting.py`` imports them and registers them in its
# dispatch registry under the "signal", "mode", and "pdg" keys.
#
# Shared signature:
#   fill_*(indf, categories, var, bins, overflow, weight_col, filter_col) -> np.ndarray
#
# ``filter_col`` is the DataFrame column used for filtering (pdg / mode).
# It is ignored by ``fill_signal_category_hists``.
# ---------------------------------------------------------------------------

def fill_signal_category_hists(
    indf: pd.DataFrame,
    categories: dict,
    var,
    bins: np.ndarray,
    overflow: bool,
    weight_col,
    filter_col=None,
) -> np.ndarray:
    """Fill per-category histograms by integer ``signal`` column value.

    Each entry selects rows with ``signal`` in ``"values"`` (or equal to
    ``"value"``). An optional ``"mask"`` callable, receiving ``indf`` and
    returning a boolean Series/array, further restricts that selection — e.g.
    to split one signal value into display sub-stacks without relabeling the
    ``signal`` column. Masks on entries sharing a value are not checked for
    completeness or overlap.
    """
    out = np.zeros((len(categories), len(bins) - 1))
    # Select columns before rows: indf[mask] would copy every column (including
    # all universe weights) just to read one variable.
    data    = indf[var]
    weights = indf[weight_col] if weight_col is not None else None
    signal  = indf.signal
    for i, entry in enumerate(categories.values()):
        vals = entry["values"] if "values" in entry else [entry["value"]]
        mask = signal.isin(vals)
        if "mask" in entry:
            mask = mask & np.asarray(entry["mask"](indf), dtype=bool)
        out[i] = get_hist1d(
            data=data[mask],
            weights=weights[mask] if weights is not None else None,
            bins=bins, overflow=overflow,
        )
    return out


def fill_mode_category_hists(
    indf: pd.DataFrame,
    categories: dict,
    var,
    bins: np.ndarray,
    overflow: bool,
    weight_col,
    filter_col,
) -> np.ndarray:
    """Fill per-category histograms by GENIE interaction mode column."""
    out = np.zeros((len(categories), len(bins) - 1))
    this_nu    = indf[indf[filter_col] == indf[filter_col]]   # non-NaN rows
    this_other = indf[indf[filter_col] != indf[filter_col]]   # NaN rows
    for i, (_, entry) in enumerate(categories.items()):
        if entry["value"] is not None:
            this_cat = entry["value"]
            subset = indf[indf[filter_col] == this_cat]
            out[i] = get_hist1d(
                data=subset[var],
                weights=subset[weight_col] if weight_col is not None else None,
                bins=bins, overflow=overflow,
            )
            this_nu = this_nu[this_nu[filter_col] != this_cat]
        elif entry["filter"] == "other_nu":
            out[i] = get_hist1d(
                data=this_nu[var],
                weights=this_nu[weight_col] if weight_col is not None else None,
                bins=bins, overflow=overflow,
            )
        elif entry["filter"] == "non_nu":
            out[i] = get_hist1d(
                data=this_other[var],
                weights=this_other[weight_col] if weight_col is not None else None,
                bins=bins, overflow=overflow,
            )
    return out


def fill_pdg_category_hists(
    indf: pd.DataFrame,
    categories: dict,
    var,
    bins: np.ndarray,
    overflow: bool,
    weight_col,
    filter_col,
) -> np.ndarray:
    """Fill per-category histograms by leading-particle PDG code column."""
    out = np.zeros((len(categories), len(bins) - 1))
    process_col     = tuple(list(filter_col)[:-1] + ['start_process'])
    this_nu_df      = indf[indf.signal <  signal_dict['cosmic']]
    this_cosmic_df  = indf[indf.signal == signal_dict['cosmic']]
    this_offbeam_df = indf[indf.signal == signal_dict['offbeam']]
    if process_col in indf.columns:
        where_notprim = (
            (abs(this_nu_df[filter_col]) == 11)
            & (this_nu_df[process_col] != 0)
        )
    else:
        where_notprim = pd.Series(False, index=this_nu_df.index)
    this_notprim_df = this_nu_df[where_notprim]
    this_nu_df      = this_nu_df[~where_notprim]
    this_other      = this_nu_df.copy()
    _pdg_populations = {
        "notprim": this_notprim_df,
        "cosmic":  this_cosmic_df,
        "offbeam": this_offbeam_df,
    }
    for i, (_, entry) in enumerate(categories.items()):
        if entry["pdg"] is not None:
            pdg_value = entry["pdg"]
            pdg_df = this_nu_df[abs(this_nu_df[filter_col]) == pdg_value].sort_index()
            out[i] = get_hist1d(
                data=pdg_df[var],
                weights=pdg_df[weight_col] if weight_col is not None else None,
                bins=bins, overflow=overflow,
            )
            this_other = this_other[abs(this_other[filter_col]) != pdg_value]
        else:
            filt = entry["filter"]
            pop = _pdg_populations.get(filt, this_other if filt == "other_nu" else None)
            if pop is not None and len(pop) != 0:
                out[i] = get_hist1d(
                    data=pop[var],
                    weights=pop[weight_col] if weight_col is not None else None,
                    bins=bins, overflow=overflow,
                )
    return out


category_dict_signal = {
    'GENIE':        {'color': 'C0',        'label': 'Cross section', 'line': '-'},
    'Flux':         {'color': 'seagreen',  'label': 'Flux', 'line': '-'},
    'DetVar':       {'color': 'orange',    'label': 'Detector variations', 'line': '-'},
    'Geant4':       {'color': 'red',       'label': 'Particle re-interactions', 'line': '-'},
    'BeamExposure': {'color': 'deeppink',  'label': 'Beam exposure', 'line': '-'},
    'NTargets':     {'color': 'purple',    'label': 'Number of targets', 'line': '-'},
    'Cosmic':       {'color': 'sienna',    'label': 'Cosmic', 'line': '-'},
    'MCstat':       {'color': 'slategray', 'label': 'MC statistics', 'line': '-'},
    'Datastat':     {'color': 'gray',      'label': 'Data statistics', 'line': '--'},
}

category_dict_control = {
    'GENIE':        {'color': 'navy',            'label': 'Cross section', 'line': '-'},
    'Flux':         {'color': 'darkgreen',       'label': 'Flux', 'line': '-'},
    'DetVar':       {'color': 'darkorange',      'label': 'Detector variations', 'line': '-'},
    'Geant4':       {'color': 'firebrick',       'label': 'Particle re-interactions', 'line': '-'},
    'BeamExposure': {'color': 'mediumvioletred', 'label': 'Beam exposure', 'line': '-'},
    'NTargets':     {'color': 'rebeccapurple',   'label': 'Number of targets', 'line': '-'},
    'Cosmic':       {'color': 'saddlebrown',     'label': 'Cosmic', 'line': '-'},
    'MCstat':       {'color': 'slategray',       'label': 'MC statistics', 'line': '-'},
    'Datastat':     {'color': 'gray',            'label': 'Data statistics', 'line': '--'},
}

# Subcategory breakdown dict for DetVar — use with plot_syst_breakdown(..., show_subcategories=True).
# Keys match the subcategory labels assigned by syst._classify_detvar_subcategory.
# The 'DetVar' entry styles the combined total line; subcategory entries use dashed lines.
detvar_subcat_dict = {
    'PMT':         {'color': 'goldenrod',     'label': 'PMT',         'line': '--'},
    'SCE':         {'color': 'tomato',        'label': 'SCE',         'line': '--'},
    'WireMod':     {'color': 'cornflowerblue','label': 'WireMod',     'line': '--'},
    'calorimetry': {'color': 'darkred',       'label': 'calorimetry', 'line': '--'},
    'DetVar':      {'color': 'orange',        'label': 'DetVar',      'line': '-'},
}


# ---------------------------------------------------------------------------
# Paper presentation and uncertainty choices
#
# Category dicts, hatches, and generator styles used for the published nueCC
# inclusive figures, plus the uncertainty-key choices applied to every result.
# Hatch lists are ordered to match their category dict.
# ---------------------------------------------------------------------------

def truth_nuebar_mask(indf: pd.DataFrame) -> pd.Series:
    """Boolean mask of rows whose true neutrino is a nuebar (``slc.truth.pdg == -12``).

    Uses a direct column key rather than ``indf.slc.truth.pdg``, which is very
    slow on frames carrying universe-weight columns under ``slc.truth``. Suitable
    as a category ``"mask"`` or a ``plot_mc_data_ccbc(signal_split=)`` mask.
    """
    return indf[_col(indf, 'slc', 'truth', 'pdg')] == -12


# Signal region: nueCC split into nue / nuebar sub-stacks for display via "mask";
# the signal column itself is untouched (both entries select signal == 0).
signal_categories_paper = {
    "numuCCpi0":  {"values": [1],          "label": r"$\nu_\mu$ CC $\pi^0$", "color": "C1"},
    "NCpi0":      {"values": [2],          "label": r"$\nu$ NC $\pi^0$",     "color": "C2"},
    "other_numu": {"values": [3],          "label": r"Other $\nu_\mu$ CC",   "color": "C3"},
    "other_nu":   {"values": [4, 5, 6, 7], "label": r"Other $\nu$",          "color": "C4"},
    "cosmic_bkg": {"values": [8, 9],       "label": "Cosmic",                "color": "darkgray"},
    "nuebarCC":   {"values": [0],          "label": r"$\bar{\nu}_e$ CC",     "color": "#22577A",
                   "mask": truth_nuebar_mask},
    "nueCC":      {"values": [0],          "label": r"$\nu_e$ CC",           "color": "C0",
                   "mask": lambda df: ~truth_nuebar_mask(df)},
}
signal_hatch_paper = ["//", "", "..", "", "||", "\\\\", ""]

# Sideband (control) region: nueCC is folded into "Other nu".
sideband_categories_paper = {
    "numuCCpi0":  {"values": [1],             "label": r"$\nu_\mu$ CC $\pi^0$", "color": "C1"},
    "NCpi0":      {"values": [2],             "label": r"$\nu$ NC $\pi^0$",     "color": "C2"},
    "other_numu": {"values": [3],             "label": r"Other $\nu_\mu$ CC",   "color": "C3"},
    "other_nu":   {"values": [0, 4, 5, 6, 7], "label": r"Other $\nu$",          "color": "C4"},
    "cosmic_bkg": {"values": [8, 9],          "label": "Cosmic",                "color": "darkgray"},
}
sideband_hatch_paper = ["//", "", "..", "", "||"]

# Generator-prediction styles for plot_unfolded_result(truth_colors=, truth_linestyles=).
generator_colors = {
    "NuWro":      "C3",
    "GENIE Ar23": "C0",
    "NEUT":       "C4",
    "GiBUU":      "yellowgreen",
}
generator_linestyles = {
    "NuWro":      (0, (3, 1, 1, 1)),
    "GENIE Ar23": "-",
    "NEUT":       (0, (1, 1)),
    "GiBUU":      (0, (5, 1)),
}

# Every uncertainty category included in the CCBC constraint and total covariance.
ALL_UNCERTAINTY_KEYS = (
    "GENIE", "Flux", "Geant4", "MCstat", "DetVar",
    "BeamExposure", "Cosmic", "NTargets", "OffbeamStat",
)

# Detector variations excluded from the final result (remove with
# funcs.drop_uncertainties).
DETVAR_KEYS_EXCLUDED = (
    "DetVar_0xsce_0",
    "DetVar_2xsce_0",
)


# ---------------------------------------------------------------------------
# Flux and normalisation constants
# ---------------------------------------------------------------------------

# flux file, units: cm^-2 POT^-1 per 50 MeV bin (volume-averaged, FV_split_truncY_eastonly)
with uproot.open(config.FLUX_FILE_NEW) as f:
    nue_flux  = f["flux_sbnd_nue"].to_numpy()
    anue_flux = f["flux_sbnd_anue"].to_numpy()

flux_vals = nue_flux[0] + anue_flux[0]             # nue + nuebar
integrated_flux = flux_vals.sum()                  # cm^-2 POT^-1

POT_NORM_UNC  = 0.02  # fractional uncertainty on beam exposure (POT counting)
NTARGETS_UNC  = 0.01  # fractional uncertainty on number of Ar targets


# ---------------------------------------------------------------------------
# Cut helper functions
# ---------------------------------------------------------------------------

FV_DET    = "SBND_nu26"
FV_INZBACK = 0


def InFiducial(position):
    """Fiducial volume cut applied uniformly across selection and signal definition."""
    return InFV(position, det=FV_DET, inzback=FV_INZBACK)


def cut_muon_rejection(df, max_track_length=200):
    return np.isnan(df.primtrk.trk.len) | (df.primtrk.trk.len < max_track_length)


def InSpill(df, spill_start=0.335, spill_end=0.335 + 1.6):
    return (
        (df.slc.barycenterFM.flashTime > spill_start)
        & (df.slc.barycenterFM.flashTime < spill_end)
    )


def InScore(df, score_cut=0.02):
    return df.slc.barycenterFM.score > score_cut


# ---------------------------------------------------------------------------
# Default cut sequence
# ---------------------------------------------------------------------------

DEFAULT_CUTS = [
    CutSpec("flash_pe",        variable=("slc", "barycenterFM", "flashPEs"),  min=2e3,              label="flash PE > 2000"),
    CutSpec("flash_time",      variable=("slc", "barycenterFM", "flashTime"), min=0.335, max=1.935, label="flash time [0.335, 1.935] µs"),
    CutSpec("flash_score",     variable=("slc", "barycenterFM", "score"),     min=0.02,             label="flash score > 0.02"),
    CutSpec("clear_cosmic",    fn=lambda df: df.slc.is_clear_cosmic == 0,                           label="not clear cosmic"),
    CutSpec("nu_score",        variable=("slc", "nu_score"),                  min=0.5,              label="nu score > 0.5"),
    CutSpec("fiducial_volume", fn=lambda df: InFiducial(df.slc.vertex),                             label="fiducial volume"),
    CutSpec("contained",       fn=lambda df: df.slc.contained.margin_5.tot==True,                   label="contained (5cm margin)"),
    CutSpec("nohighyz",        fn=lambda df: df.slc.pfp_notinhigh==True,                            label="highyz activity veto"),
    CutSpec("shower_energy",   variable=("primshw", "shw", "reco_energy"),    min=0.5,              label="shower energy > 0.5 GeV"),
    CutSpec("muon_rejection",  fn=cut_muon_rejection,                                               label="track length < 200 cm"),
    CutSpec("conversion_gap",  variable=("primshw", "shw", "conversion_gap"), min=0.001, max=2,     label="conversion gap [0.001, 2] cm"),
    CutSpec("dedx",            variable=("primshw", "shw", "bestplane_dEdx"), min=1.25,  max=2.5,   label="dE/dx [1.25, 2.5] MeV/cm"),
    CutSpec("opening_angle",   variable=("primshw", "shw", "open_angle"),     min=0.03,  max=0.15,  label="opening angle [0.03, 0.15] rad"),
    CutSpec("shower_length",   variable=("primshw", "shw", "len"),            min=10,    max=200,   label="shower length [10, 200] cm"),
]

# Sideband: built from DEFAULT_CUTS by overriding the cuts that differ.
SIDEBAND_CUTS = DEFAULT_CUTS.copy()
SIDEBAND_CUTS = drop_cuts(SIDEBAND_CUTS, "muon_rejection")
SIDEBAND_CUTS = drop_cuts(SIDEBAND_CUTS, "shower_length")
SIDEBAND_CUTS = modify_cut(SIDEBAND_CUTS, "conversion_gap", min=2,   max=np.inf, label="conversion gap > 2 cm")
SIDEBAND_CUTS = modify_cut(SIDEBAND_CUTS, "dedx",           min=3,   max=6,      label="dE/dx [3, 6] MeV/cm")
SIDEBAND_CUTS = modify_cut(SIDEBAND_CUTS, "opening_angle",  min=0,   max=1.0,    label="opening angle [0, 1.0] rad")


# ---------------------------------------------------------------------------
# Truth categorisation
# ---------------------------------------------------------------------------

def define_signal(indf: pd.DataFrame, prefix=None):
    """Define signal/background categories for neutrino interactions.

    Categorizes events into signal (CC nue) and background categories
    based on truth information and fiducial volume.

    Parameters
    ----------
    indf : pandas.DataFrame
        Input DataFrame with MultiIndex columns containing truth information.
    prefix : str or tuple, optional
        Column prefix to access truth information. If None, uses top-level columns.

    Returns
    -------
    pandas.DataFrame
        DataFrame with added ``signal`` column (values from ``signal_dict``).
    """
    nudf = ensure_lexsorted(indf, 0)
    nudf = ensure_lexsorted(nudf.copy(), 1)

    mcdf = nudf[prefix] if prefix is not None else nudf

    whereFV = InFiducial(mcdf.position)
    whereAV = InAV(df=mcdf.position)
    whereCCnue = (
        (mcdf.iscc == 1)
        & (abs(mcdf.pdg) == 12)
        & (abs(mcdf.e.pdg) == 11)
        & (mcdf.e.genE > 0.5)
    )

    if "signal" in nudf.columns:
        signal = nudf["signal"].to_numpy(copy=True)
    else:
        signal = np.full(len(nudf), -1, dtype=np.int16)

    signal[whereFV & (mcdf.iscc == 1) & (abs(mcdf.pdg) == 14) & (mcdf.npi0 > 0)]   = signal_dict["numuCCpi0"]
    signal[whereFV & (mcdf.iscc == 0) & (mcdf.npi0 > 0)]                           = signal_dict["NCpi0"]
    signal[whereFV & (mcdf.iscc == 1) & (abs(mcdf.pdg) == 12)]                     = signal_dict["othernueCC"]
    signal[whereFV & (mcdf.iscc == 1) & (abs(mcdf.pdg) == 14) & (mcdf.npi0 == 0)]  = signal_dict["othernumuCC"]
    signal[whereFV & (mcdf.iscc == 0) & (mcdf.npi0 == 0)]                          = signal_dict["otherNC"]
    signal[whereAV & (signal < 0)]                                                 = signal_dict["nonFV"]
    signal[whereAV == False]                                                       = signal_dict["dirt"]
    signal[np.isnan(mcdf.E)]                                                       = signal_dict['cosmic']
    signal[whereFV & whereCCnue]                                                   = signal_dict["nueCC"]

    nudf["signal"] = signal
    if ((nudf.signal < 0) | (nudf.signal >= len(signal_dict))).any():
        print("Warning: unidentified signal/background channels present.")
    return nudf


def define_generic(indf: pd.DataFrame, prefix=None):
    """Define broad signal/background categories (CC nu, NC nu, non-FV, dirt, cosmic).

    Parameters
    ----------
    indf : pandas.DataFrame
        Input DataFrame with MultiIndex columns containing truth information.
    prefix : str or tuple, optional
        Column prefix to access truth information. If None, uses top-level columns.

    Returns
    -------
    pandas.DataFrame
        DataFrame with added ``signal`` column (values from ``generic_dict``).
    """
    indf = ensure_lexsorted(indf, 0)
    nudf = ensure_lexsorted(indf.copy(), 1)

    mcdf = nudf[prefix] if prefix is not None else nudf

    whereFV = InFV(df=mcdf.position, inzback=0, det="SBND")
    whereAV = InAV(df=mcdf.position)

    if "signal" not in nudf.columns:
        nudf["signal"] = -1

    nudf["signal"] = np.where(whereAV == False,           generic_dict["dirt"],   nudf["signal"])
    nudf["signal"] = np.where(whereAV,                    generic_dict["nonFV"],  nudf["signal"])
    nudf["signal"] = np.where(whereFV & (mcdf.iscc == 0), generic_dict["NCnu"],   nudf["signal"])
    nudf["signal"] = np.where(whereFV & (mcdf.iscc == 1), generic_dict["CCnu"],   nudf["signal"])
    nudf["signal"] = np.where(np.isnan(mcdf.E),           generic_dict["cosmic"], nudf["signal"])

    if ((nudf.signal < 0) | (nudf.signal >= len(generic_dict))).any():
        print("Warning: unidentified signal/background channels present.")
    return nudf


# ---------------------------------------------------------------------------
# Analysis variables
# ---------------------------------------------------------------------------

def electron_energy() -> VariableConfig:
    """VariableConfig for primary electron energy (GeV)."""
    return VariableConfig(
        var_save_name="energy",
        var_plot_name="$E_{e}$",
        var_unit="GeV",
        bins=np.array([0.5, 0.7, 0.95, 1.25, 1.7, 2.5]),
        bin_labels=np.array([0.5, 0.7, 0.95, 1.25, 1.7, 2.5]),
        var_evt_reco_col=('primshw', 'shw', 'reco_energy'),
        var_evt_truth_col=('slc', 'truth', 'e', 'genE'),
        var_nu_col=('e', 'genE'),
    )


def electron_direction() -> VariableConfig:
    """VariableConfig for primary electron direction (cos theta)."""
    return VariableConfig(
        var_save_name="direction",
        var_plot_name="$\\cos\\theta_{e}$",
        var_unit="",
        bins=np.array([0.5, 0.6, 0.75, 0.85, 0.925, 1.0]),
        bin_labels=np.array([-1.0, 0.6, 0.75, 0.85, 0.925, 1.0]),
        var_evt_reco_col=('primshw', 'shw', 'dir', 'z'),
        var_evt_truth_col=('slc', 'truth', 'e', 'dir', 'z'),
        var_nu_col=('e', 'dir', 'z'),
    )
