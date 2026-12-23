"""Event mapping utilities for translating BIDS events.

Handles conversion between semantic event names (trial_type) and
numeric event codes (value) from BIDS events.tsv files.
"""

from pathlib import Path
from typing import Dict, Union, Optional
import numpy as np
import pandas as pd


def _format_event_code(value) -> str:
    """Format a numeric/string trigger value to match MNE annotation strings."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return str(int(f)) if f.is_integer() else str(f)
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return str(int(s[:-2]))
    return s


def load_event_mapping_from_bids(
    events_file: Path,
    on_conflict: str = "raise",
) -> Dict[str, str]:
    """Load mapping from trial_type to value/trigger_code from BIDS events.tsv.

    Uses the 'value' column when present and yielding usable codes, otherwise falls
    back to 'trigger_code' (PONT BIDS sidecars use 'trigger_code' rather than 'value',
    and some BIDS files carry an all-'n/a' 'value' column). Missing codes ('n/a', NaN)
    are skipped before any conversion.

    Parameters
    ----------
    events_file : Path
        Path to BIDS events.tsv file
    on_conflict : {"raise", "first"}
        What to do when the same `trial_type` maps to two different codes: raise
        ``ValueError`` (default, fail loud — a 1:1 dict cannot represent both) or
        keep the first value. Consistent duplicate rows always deduplicate.

    Returns
    -------
    dict
        Mapping from trial_type (str) to code string, e.g. {'target_left': '8'}
    """
    events_file = Path(events_file)
    if on_conflict not in ("raise", "first"):
        raise ValueError(f"Invalid on_conflict {on_conflict!r}; expected 'raise' or 'first'")
    if not events_file.is_file():
        return {}

    df = pd.read_csv(events_file, sep='\t')

    if 'trial_type' not in df.columns:
        return {}
    val_cols = [c for c in ('value', 'trigger_code') if c in df.columns]
    if not val_cols:
        return {}

    # Prefer 'value'; only when 'value' yields no usable mappings (e.g. all 'n/a')
    # fall back to 'trigger_code' (a conflict within the first non-empty column raises).
    for val_col in val_cols:
        mapping: Dict[str, str] = {}
        for _, row in df.iterrows():
            trial_type = row['trial_type']
            raw_val = row[val_col]
            if pd.isna(trial_type) or pd.isna(raw_val):
                continue
            tt = str(trial_type)
            val = _format_event_code(raw_val)
            if val.lower() in ("n/a", "nan", ""):
                continue
            if tt in mapping:
                if mapping[tt] == val or on_conflict == "first":
                    continue
                raise ValueError(
                    f"Conflicting values for trial_type {tt!r} in {events_file} "
                    f"(column {val_col!r}): {mapping[tt]!r} vs {val!r}; a 1:1 dict "
                    f"cannot represent both (filter rows or pass on_conflict='first')."
                )
            mapping[tt] = val
        if mapping:
            return mapping

    return {}


def translate_event_codes(
    event_codes: list,
    mapping: Dict[str, Union[int, str]]
) -> list:
    """Translate semantic event codes to numeric codes using mapping.

    Parameters
    ----------
    event_codes : list
        List of event codes (can be semantic names or numeric codes)
    mapping : dict
        Mapping from semantic names to numeric codes

    Returns
    -------
    list
        Translated event codes (semantic names replaced with numeric codes)
    """
    translated = []
    for code in event_codes:
        # If code is a semantic name and exists in mapping, translate it
        if isinstance(code, str) and code in mapping:
            translated.append(mapping[code])
        else:
            # Already numeric or not in mapping, keep as-is
            translated.append(str(code) if not isinstance(code, str) else code)

    return translated


def load_events_from_bids_tsv(
    events_tsv_path: Path,
    sfreq: float,
    trial_type_col: str = "trial_type",
    filter_col: Optional[str] = None,
    filter_val: Optional[str] = None,
    max_time: Optional[float] = None,
    return_metadata: bool = False,
) -> tuple:
    """Load MNE-compatible events from a BIDS events.tsv file.

    Creates an events array and event_id dict from onset/trial_type columns,
    useful when the preprocessed FIF has no embedded annotations.

    Parameters
    ----------
    events_tsv_path : Path
        Path to BIDS events.tsv file.
    sfreq : float
        Sampling frequency (Hz) for converting onset seconds to samples.
    trial_type_col : str
        Column name for trial type/condition labels (default: 'trial_type').
    filter_col : str, optional
        Column to filter on (e.g., 'phase' to select 'main' trials only).
    filter_val : str, optional
        Value to match in filter_col (e.g., 'main').
    max_time : float, optional
        Maximum onset time in seconds; events beyond this are excluded.
    return_metadata : bool
        When True, also return the filtered events DataFrame. The DataFrame
        has exactly one row per returned event, in the same order, so it can
        be passed to ``mne.Epochs(..., metadata=df)`` / module ``process()``.

    Returns
    -------
    tuple
        ``(events, event_id)`` by default, or ``(events, event_id, df_valid)``
        when ``return_metadata=True``. On failure (missing file, missing
        columns, or no rows left after filtering) all entries are ``None``:
        ``(None, None)`` / ``(None, None, None)``.

        events: shape (n_events, 3), compatible with mne.Epochs
        event_id: dict mapping trial_type to integer code
        df_valid: pandas.DataFrame with one row per event (same order)
    """
    events_tsv_path = Path(events_tsv_path)
    if not events_tsv_path.is_file():
        return (None, None, None) if return_metadata else (None, None)

    df = pd.read_csv(events_tsv_path, sep='\t')

    if 'onset' not in df.columns or trial_type_col not in df.columns:
        return (None, None, None) if return_metadata else (None, None)

    # Apply optional filter (e.g., phase == "main")
    if filter_col and filter_val and filter_col in df.columns:
        df = df[df[filter_col] == filter_val]

    # Coerce non-numeric onset strings to NaN and exclude them along with missing
    # onsets/trial_type and events beyond max_time (no float('...') crash).
    onset_num = pd.to_numeric(df['onset'], errors='coerce')
    valid = onset_num.notna() & df[trial_type_col].notna()
    if max_time is not None:
        valid = valid & (onset_num <= float(max_time))
    df_valid = df[valid]

    if len(df_valid) == 0:
        return (None, None, None) if return_metadata else (None, None)

    unique_types = sorted(df_valid[trial_type_col].unique())
    event_id = {tt: i + 1 for i, tt in enumerate(unique_types)}
    valid_onsets = onset_num[valid].to_numpy(dtype=float)

    # round() avoids IEEE754 truncation (e.g. int(1.005*1000) == 1004 instead of 1005)
    events = np.array([
        [int(round(float(onset) * float(sfreq))), 0, event_id[trial_type]]
        for onset, trial_type in zip(valid_onsets, df_valid[trial_type_col])
    ], dtype=int)

    if return_metadata:
        return events, event_id, df_valid

    return events, event_id


def find_events_tsv(
    bids_root: Path,
    subject: str,
    session: str,
    task: str,
    run: Optional[str] = None,
) -> Path:
    """Find the events.tsv for a BIDS run, trying both with and without run number.

    Parameters
    ----------
    bids_root : Path
        BIDS dataset root directory.
    subject : str
        Subject ID (without 'sub-' prefix).
    session : str
        Session ID (without 'ses-' prefix).
    task : str
        Task name (without 'task-' prefix).
    run : str, optional
        Run number (without 'run-' prefix).

    Returns
    -------
    Path to existing events.tsv, or empty Path if not found.
    """
    eeg_dir = bids_root / f"sub-{subject}" / f"ses-{session}" / "eeg"

    # Try with run number first (exact, then zero-padded two-digit form for BIDS run-01)
    if run is not None and str(run) != "":
        run_str = str(run)
        run_candidates = [run_str]
        if run_str.isdigit():
            padded = f"{int(run_str):02d}"
            unpadded = str(int(run_str))
            for r in (padded, unpadded):
                if r not in run_candidates:
                    run_candidates.append(r)
        for r in run_candidates:
            candidate = eeg_dir / f"sub-{subject}_ses-{session}_task-{task}_run-{r}_events.tsv"
            if candidate.is_file():
                return candidate

    # Fall back to without run number
    candidate = eeg_dir / f"sub-{subject}_ses-{session}_task-{task}_events.tsv"
    if candidate.is_file():
        return candidate

    return Path()


def get_event_mapping_for_run(
    bids_root: Path,
    subject: str,
    session: str,
    task: str,
    run: str
) -> Dict[str, str]:
    """Get event mapping for a specific BIDS run.

    Parameters
    ----------
    bids_root : Path
        BIDS dataset root directory
    subject : str
        Subject ID (without 'sub-' prefix)
    session : str
        Session ID (without 'ses-' prefix)
    task : str
        Task name (without 'task-' prefix)
    run : str
        Run ID (without 'run-' prefix)

    Returns
    -------
    dict
        Event mapping for this run
    """
    events_file = find_events_tsv(
        Path(bids_root), subject=subject, session=session, task=task, run=run
    )
    if not events_file.is_file():
        return {}
    return load_event_mapping_from_bids(events_file)
