#!/usr/bin/env python
"""Build detector variation HDF5 stores with preprocessing and optional selection.

Loads all ``detvar_<name>_<idx>.df`` files in the input directory.  Files
whose base name is ``cv`` are treated as CV samples; all others are DV
samples.  Files sharing the same base name are grouped into a list (multisim
pairs when two universes exist).  The CV mapping is derived automatically:
every DV maps to the CV key specified by ``--cv-key`` (default: the first CV
found in the directory).

Recombination detector variations are built from the reference CV and added
to the DV set automatically.

Selection types
---------------
preprocess  Preprocessing only (no cut-based selection); output: detvars.h5
signal      Full signal selection via select(); output: detvars_signal.h5
sideband    Sideband selection via select_sideband(); output: detvars_sideband.h5
preselect   Signal selection stopped at shower_energy stage; output: detvars_preselect.h5
all         All four of the above.

Examples
--------
    # signal + sideband stores only (default)
    python process_detvars.py -i /path/to/dfs/ -o /path/to/output/

    # write everything
    python process_detvars.py -i /path/to/dfs/ -o /path/to/output/ -s all

    # use a specific CV as the reference
    python process_detvars.py -i /path/to/dfs/ -o /path/to/output/ --cv-key cv_1
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.append("/exp/sbnd/data/users/lynnt/xsection/")
import nueana as nue

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SELECTION_FN = {
    "preprocess": (None,                {}),
    "signal":     (nue.select,          {}),
    "sideband":   (nue.select_sideband, {}),
    "preselect":  (nue.select,          {"stage": "shower_energy"}),
}

_OUTPUT_FILE = {
    "preprocess": "detvars.h5",
    "signal":     "detvars_signal.h5",
    "sideband":   "detvars_sideband.h5",
    "preselect":  "detvars_preselect.h5",
}

_ALL_SELECTIONS = ["preprocess", "signal", "sideband", "preselect"]

_DETVAR_RE   = re.compile(r'^detvar_(.+)_(\d+)\.df$')
_BASE_IDX_RE = re.compile(r'^(.+)_(\d+)$')


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _parse_detvar_files(input_dir: str) -> tuple[dict, dict]:
    """Scan input_dir and split detvar_<name>_<idx>.df files into CV and DV groups.

    Each DV file is stored as its own entry keyed by ``<name>_<idx>`` so the
    index can be used to look up the matching CV.  Files whose base name is
    ``cv`` are treated as CV samples.

    Returns
    -------
    cv_files : dict[str, str]
        {cv_key: filepath}  e.g. {'cv_0': '/path/detvar_cv_0.df'}
    dv_files : dict[str, tuple[str, int]]
        {dv_key: (filepath, idx)}  e.g. {'wiremodxw_1': ('/path/...', 1)}
    """
    cv_files: dict[str, str]          = {}
    dv_files: dict[str, tuple]        = {}

    for fname in sorted(os.listdir(input_dir)):
        m = _DETVAR_RE.match(fname)
        if not m:
            continue
        base, idx = m.group(1), int(m.group(2))
        fpath = os.path.join(input_dir, fname)
        if base == "cv":
            cv_files[f"cv_{idx}"] = fpath
        else:
            dv_files[f"{base}_{idx}"] = (fpath, idx)

    return cv_files, dv_files


# ---------------------------------------------------------------------------
# Dict builders
# ---------------------------------------------------------------------------

def build_dicts(input_dir: str, cv_key: str | None = None):
    """Load all CV and DV files; attach recombination detvars.

    Parameters
    ----------
    input_dir : str
        Directory containing detvar_<name>_<idx>.df files.
    cv_key : str, optional
        Key of the CV used as the reference for DV matching and recombination
        variations.  Defaults to the lexicographically first CV key found.

    Returns
    -------
    cv_dict, dv_dict, cv_map
    """
    cv_files, dv_files = _parse_detvar_files(input_dir)

    if not cv_files:
        sys.exit("ERROR: no CV files found (expected detvar_cv_<idx>.df)")
    if not dv_files:
        print("WARNING: no DV files found.")

    # resolve reference CV key
    available_cv_keys = sorted(cv_files.keys())
    if cv_key is None:
        cv_key = available_cv_keys[0]
    elif cv_key not in cv_files:
        sys.exit(
            f"ERROR: CV key '{cv_key}' not found. "
            f"Available: {available_cv_keys}"
        )

    def _load_preprocessed(path):
        dvf = nue.prepare_detvar_df(path)
        return dvf._replace(slc_df=nue.preprocess_mc(dvf.slc_df))

    # load CVs
    cv_dict: dict = {}
    for key, path in sorted(cv_files.items()):
        print(f"Loading CV '{key}': {path}")
        cv_dict[key] = _load_preprocessed(path)

    # load DVs; each file maps to the CV with the matching index
    dv_dict: dict = {}
    cv_map:  dict = {}
    for key, (path, idx) in sorted(dv_files.items()):
        mapped_cv = f"cv_{idx}"
        if mapped_cv not in cv_dict:
            sys.exit(
                f"ERROR: DV '{key}' expects CV '{mapped_cv}' but it was not found. "
                f"Available CVs: {sorted(cv_dict.keys())}"
            )
        print(f"  Loading DV '{key}' → CV '{mapped_cv}'")
        dv_dict[key] = _load_preprocessed(path)
        cv_map[key]  = mapped_cv

    # recombination detvars from reference CV (already preprocessed)
    ref_cv = cv_dict[cv_key]
    print(f"\nBuilding recombination detvars from '{cv_key}'...")
    recomb_dfs = nue.make_recomb_detvars(ref_cv.slc_df)
    recomb = {
        name: [ref_cv._replace(slc_df=df) for df in dfs]
        for name, dfs in recomb_dfs.items()
    }
    dv_dict.update(recomb)
    cv_map.update({name: cv_key for name in recomb})
    print(f"  Recomb variations: {list(recomb.keys())}")

    return cv_dict, dv_dict, cv_map


# ---------------------------------------------------------------------------
# Multi-index group merging (post-write combination)
# ---------------------------------------------------------------------------

def _identify_merge_groups(dv_dict: dict, cv_map: dict) -> dict:
    """Return DV bases that span multiple production-run indices.

    Two entries like ``dent_0`` and ``dent_2`` share the base name ``dent``
    and (by construction in build_dicts) map to different CVs — meaning they
    come from different production campaigns.  They need to be combined into a
    single ``dent_02`` group AFTER each pair has been independently matched to
    its own CV, to avoid RSE key collisions across campaigns.

    Groups that map to the same CV (same production run, different universe)
    are intentional multisim pairs and are excluded here.

    Returns
    -------
    dict
        ``{base: [sorted_dv_keys]}`` for bases that appear under more than one
        index AND map to at least two distinct CV keys.
    """
    by_base: dict = defaultdict(list)
    for key in dv_dict:
        m = _BASE_IDX_RE.match(key)
        if m:
            by_base[m.group(1)].append(key)

    result = {}
    for base, keys in by_base.items():
        if len(keys) > 1:
            cv_keys = {cv_map[k] for k in keys}
            if len(cv_keys) > 1:
                result[base] = sorted(keys)
    return result


def _merge_store_groups(h5file: str, merge_groups: dict, cv_map: dict) -> None:
    """Combine per-index groups into merged groups inside an HDF5 store.

    Each ``(dv_key, cv_key)`` pair was already matched independently during
    ``write_detvar_store``, so this step only concatenates the already-matched
    DataFrames — no re-matching is done and RSE collisions across production
    runs are not a concern.

    The combined group is stored with an identity iloc array (all rows of the
    combined CV are "selected"), which is the correct representation when the
    stored CV is itself the matched subset rather than the full universe.

    Individual sub-groups (e.g. ``dent_0``, ``dent_2``) are removed from the
    store after the combined group (e.g. ``dent_02``) is written.  CVs that
    are no longer referenced by any group are cleaned up as well.

    Parameters
    ----------
    h5file : str
        Path to an HDF5 store written by ``write_detvar_store``.
    merge_groups : dict
        ``{base: [src_dv_key, ...]}`` from ``_identify_merge_groups``.
    cv_map : dict
        Maps each src_dv_key to its cv_key (to look up the stored CV).
    """
    if not merge_groups:
        return

    kw = dict(format='fixed')

    # --- Pass 1: collect matched DataFrames for every merge group ---
    with warnings.catch_warnings(), pd.HDFStore(h5file, mode='r') as store:
        warnings.filterwarnings('ignore', '.*not a valid Python identifier.*')
        warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

        meta = store['meta'].copy()
        groups_data: dict = {}

        for base, src_keys in merge_groups.items():
            idxs            = [_BASE_IDX_RE.match(k).group(2) for k in src_keys]
            combined_dv_key = f"{base}_{''.join(idxs)}"
            # Per-group CV name avoids collisions when different merged groups
            # pull different matched subsets from files with the same cv_key.
            combined_cv_key = f"{combined_dv_key}_cv"

            cv_dfs: list = []
            dv_dfs: list = []
            total_pot = 0.0

            for src_key in src_keys:
                src_cv_key = cv_map[src_key]
                n_dv = int(meta.loc[src_key, 'n_dv'])
                if n_dv > 1:
                    raise NotImplementedError(
                        f"Multisim group '{src_key}' (n_dv={n_dv}) in merge group "
                        f"'{base}' — merged multisim groups are not yet supported."
                    )
                cv_full = store[f'cv/{src_cv_key}']
                cv_iloc = store[f'cv_iloc/{src_key}'].values
                cv_dfs.append(cv_full.iloc[cv_iloc])
                dv_dfs.append(store[f'dv/{src_key}/v0'])
                total_pot += float(meta.loc[src_key, 'pot'])

            groups_data[base] = dict(
                combined_dv_key=combined_dv_key,
                combined_cv_key=combined_cv_key,
                src_keys=src_keys,
                combined_cv=pd.concat(cv_dfs),
                combined_dv=pd.concat(dv_dfs),
                total_pot=total_pot,
            )

    # --- Pass 2: write combined groups, clean up individual groups, update meta ---
    all_src_keys = [k for d in groups_data.values() for k in d['src_keys']]
    meta = meta.drop(index=all_src_keys, errors='ignore')
    new_rows = [
        {
            'group':  d['combined_dv_key'],
            'cv_key': d['combined_cv_key'],
            'n_dv':   1,
            'pot':    d['total_pot'],
        }
        for d in groups_data.values()
    ]
    meta = pd.concat([meta, pd.DataFrame(new_rows).set_index('group')])

    with warnings.catch_warnings(), pd.HDFStore(h5file, mode='a') as store:
        warnings.filterwarnings('ignore', '.*not a valid Python identifier.*')
        warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

        # Remove stale per-index keys
        for src_key in all_src_keys:
            for hdf_key in [f'cv_iloc/{src_key}', f'dv/{src_key}/v0']:
                if hdf_key in store:
                    store.remove(hdf_key)

        # Write merged groups
        for base, d in groups_data.items():
            cdv = d['combined_dv_key']
            ccv = d['combined_cv_key']
            print(f"  Merging {d['src_keys']} → '{cdv}'")
            store.put(f'cv/{ccv}', d['combined_cv'], **kw)
            store.put(
                f'cv_iloc/{cdv}',
                pd.Series(np.arange(len(d['combined_cv']), dtype=np.int64)),
                **kw,
            )
            store.put(f'dv/{cdv}/v0', d['combined_dv'], **kw)

        store.remove('meta')
        store.put('meta', meta, **kw)

    # --- Pass 3: remove CVs no longer referenced by any group ---
    with pd.HDFStore(h5file, mode='r') as store:
        referenced_cvs  = set(store['meta']['cv_key'])
        all_stored_cvs  = {
            k[4:]   # strip leading '/cv/'
            for k in store.keys()
            if k.startswith('/cv/')
        }

    unreferenced = all_stored_cvs - referenced_cvs
    if unreferenced:
        with pd.HDFStore(h5file, mode='a') as store:
            for cv_key in unreferenced:
                store.remove(f'cv/{cv_key}')
        print(f"  Removed unreferenced CVs: {sorted(unreferenced)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-i", "--input-dir",
        required=True,
        dest="input_dir",
        help="Directory containing detvar_<name>_<idx>.df files.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        required=True,
        dest="output_dir",
        help="Directory to write output .h5 stores.",
    )
    parser.add_argument(
        "--selections", "-s",
        nargs="+",
        choices=_ALL_SELECTIONS + ["all"],
        default=["signal", "sideband"],
        metavar="SELECTION",
        help=(
            "Which stores to write. Choices: "
            + ", ".join(_ALL_SELECTIONS)
            + ", all (shorthand for all four). Default: signal sideband."
        ),
    )
    parser.add_argument(
        "--cv-key",
        default=None,
        help=(
            "CV key to use as the reference for DV matching and recombination "
            "variations (e.g. 'cv_0'). Defaults to the first CV key found."
        ),
    )
    parser.add_argument(
        "--groups", "-g",
        nargs="+",
        default=None,
        metavar="GROUP",
        help=(
            "Subset of DV group names to (re)compute. When omitted, all groups are "
            "built. When specified, only the listed groups are written; if the output "
            "file already exists the other groups are left untouched (append mode). "
            "Example: -g recomb_lo recomb_hi wiremodxw_0"
        ),
    )
    args = parser.parse_args()

    selections = _ALL_SELECTIONS if "all" in args.selections else args.selections

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- discover and load ----
    cv_dict, dv_dict, cv_map = build_dicts(args.input_dir, cv_key=args.cv_key)
    print(f"\nCV keys : {list(cv_dict.keys())}")
    print(f"DV keys : {list(dv_dict.keys())}")
    print(f"CV map  : {cv_map}")

    merge_groups = _identify_merge_groups(dv_dict, cv_map)
    if merge_groups:
        print(f"\nMulti-index DV groups detected (will be post-match combined):")
        for base, src_keys in merge_groups.items():
            idxs = [_BASE_IDX_RE.match(k).group(2) for k in src_keys]
            print(f"  {src_keys} → '{base}_{''.join(idxs)}'")

    # ---- filter to requested groups (--groups) ----
    write_mode = 'w'
    if args.groups is not None:
        # Expand any CV key names (e.g. 'cv_0') to all DV groups mapped to that CV
        expanded: set[str] = set()
        for name in args.groups:
            if name in cv_dict:
                matched = {g for g, ck in cv_map.items() if ck == name}
                print(f"  '{name}' → {sorted(matched)}")
                expanded |= matched
            else:
                expanded.add(name)
        unknown = expanded - set(dv_dict)
        if unknown:
            print(f"\nWARNING: requested groups not found: {sorted(unknown)}")
        keep = expanded & set(dv_dict)
        dv_dict = {k: v for k, v in dv_dict.items() if k in keep}
        cv_map  = {k: v for k, v in cv_map.items()  if k in keep}
        needed_cvs = set(cv_map.values())
        cv_dict = {k: v for k, v in cv_dict.items() if k in needed_cvs}
        write_mode = 'a'
        print(f"\nFiltered to groups : {sorted(dv_dict.keys())}")
        print(f"Write mode         : append (patch existing store)")

    # ---- write each requested store ----
    for sel_name in selections:
        out_path = os.path.join(args.output_dir, _OUTPUT_FILE[sel_name])
        print(f"\n[{sel_name}] → {out_path}")
        fn, kwargs = _SELECTION_FN[sel_name]
        if fn is None:
            nue.write_detvar_store(out_path, cv_dict, dv_dict, cv_map, mode=write_mode)
        else:
            cv_sel = nue.apply_selection(cv_dict, fn, **kwargs)
            dv_sel = nue.apply_selection(dv_dict, fn, **kwargs)
            nue.write_detvar_store(out_path, cv_sel, dv_sel, cv_map, mode=write_mode)

        if merge_groups:
            _merge_store_groups(out_path, merge_groups, cv_map)

    print("\nDone.")


if __name__ == "__main__":
    main()
