"""Per-run event extraction and BIDS ``events.tsv`` metadata alignment.

Designed for multi-run tasks (and datasets like PONT) where:
- One shared numeric trigger code marks all stimuli of a run (e.g. ``81``) and
  experimental conditions live in a separate ``condition`` column.
- ``events.tsv`` contains both stimulus rows and response/outcome rows (plus
  ``task_start``/``task_end`` markers); reaction times and accuracy are recorded
  on outcome rows for the same ``trial_num``.
- Each run must resolve its OWN ``events.tsv`` and sample coordinates; sample
  indices of events in a run come from that run's raw markers/annotations (exact
  EEG positions, respecting resampling and ``first_samp``), cross-checked against
  ``events.tsv`` onsets within a bounded time tolerance so a wrong-run TSV or
  clock offset can never be attached silently.

All misalignment conditions raise ``ValueError``/``FileNotFoundError`` loudly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mne
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from eegcpm.data.event_mapping import (
    load_events_from_bids_tsv,
    translate_event_codes,
)

logger = logging.getLogger(__name__)


class DuplicateEventSamplesError(ValueError):
    """Raised when matched EEG event sample positions are not unique.

    Distinct from 1 ms rounding: duplicate samples here mean either collapsed
    marker timestamps (many events at the same sample) or timestamps too close
    to resolve at the current sampling rate. Refusing silently to merge/drop
    events prevents fabricating trials; callers may exclude the run explicitly.
    """


@dataclass
class RunEventBundle:
    """Events and aligned metadata for a single run, in ``raw`` sample coordinates.

    ``events[:, 2]`` uses integer codes defined by ``event_id`` (local to this
    bundle until :func:`combine_run_bundles` canonicalizes codes across runs).
    When ``metadata`` is not None, it has exactly ``len(events)`` rows aligned 1:1.
    """

    events: np.ndarray
    event_id: Dict[str, int]
    metadata: Optional[pd.DataFrame]
    source_tsv: Optional[str]
    source: str


def extract_numeric_trigger_code(description: Any) -> Optional[int]:
    """Extract an integer trigger code from MNE/BrainVision annotation text.

    Handles ``'Stimulus/81'``, ``'Stimulus/S  81'``, ``'S 81'``, ``'S81'`` and
    ``'81'``. Non-numeric descriptions (e.g. ``'BAD_blink'``, ``'New Segment'``)
    return ``None``.
    """
    if description is None:
        return None
    s = str(description).strip()
    if not s:
        return None
    tail = s.split("/")[-1].strip()
    import re

    if re.fullmatch(r"-?\d+", tail):
        return int(tail)
    m = re.fullmatch(r"[Ss]\s*(\d+)", tail)
    if m:
        return int(m.group(1))
    return None


def _clean_categorical(value: Any) -> Any:
    """Normalize categorical values, mapping missing/'n/a' to np.nan."""
    if value is None or pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value) if float(value).is_integer() else float(value)
    s = str(value).strip()
    if s.lower() in ("", "n/a", "nan", "none"):
        return np.nan
    return s


def _get_marker_events(
    raw: mne.io.BaseRaw,
) -> Tuple[np.ndarray, List[Optional[int]], str, Optional[Dict[str, int]]]:
    """Return ``(events, numeric_codes, source, event_dict)`` for a single run.

    Tries ``events_from_annotations`` then ``find_events``; both ``ValueError``
    paths (no annotations, no stim channel) are logged and fall through safely.
    """
    try:
        ann_events, ann_eid = mne.events_from_annotations(raw, verbose=False)
    except (ValueError, RuntimeError) as exc:
        logger.info("No events from annotations on %s: %s", getattr(raw, "filenames", ""), exc)
        ann_events, ann_eid = np.empty((0, 3), dtype=np.int64), {}

    if len(ann_events) > 0:
        code_to_desc = {int(v): str(k) for k, v in ann_eid.items()}
        codes: List[Optional[int]] = [
            extract_numeric_trigger_code(code_to_desc.get(int(c), ""))
            for c in ann_events[:, 2]
        ]
        return (
            np.asarray(ann_events, dtype=np.int64),
            codes,
            "annotations",
            {str(k): int(v) for k, v in ann_eid.items()},
        )

    try:
        stim_events = mne.find_events(raw, verbose=False)
    except (ValueError, RuntimeError) as exc:
        logger.info("No events from stim channel on %s: %s", getattr(raw, "filenames", ""), exc)
        stim_events = np.empty((0, 3), dtype=np.int64)

    if len(stim_events) > 0:
        codes = [int(c) for c in stim_events[:, 2]]
        return np.asarray(stim_events, dtype=np.int64), codes, "stim_channel", None

    return np.empty((0, 3), dtype=np.int64), [], "none", None


_CORRECT_OUTCOMES = {
    "response_correct", "go_correct", "correct_rejection", "response_hit", "stop_success",
}
_INCORRECT_OUTCOMES = {
    "response_incorrect", "go_incorrect", "false_alarm", "response_miss", "stop_failed",
}


def _label_str(value: Any) -> str:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    return str(value).strip()


def _enrich_with_outcomes(
    md: pd.DataFrame,
    df_all: pd.DataFrame,
    stim_mask: pd.Series,
    stim_onsets_s: np.ndarray,
    outcome_label_col: str,
    outcome_event_types: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Attach nearest post-stimulus outcome fields onto stimulus rows by trial_num.

    Outcome candidates are rows whose ``outcome_label_col`` is in
    ``outcome_event_types`` when given (e.g. excluding ITI ``premature_response``
    taps), otherwise all non-stimulus rows. Adds ``outcome_type``,
    ``outcome_onset_s``, fills missing ``response_time`` (s), adds ``rt_ms``
    (ms), fills ``accuracy``, and derives numeric ``is_correct`` (1.0/0.0/NaN).
    Never drops or reorders stimulus rows.
    """
    if "trial_num" not in md.columns or "trial_num" not in df_all.columns:
        return md

    if outcome_event_types is not None:
        col_for_types = (
            outcome_label_col if outcome_label_col in df_all.columns else "trial_type"
        )
        cand_mask = df_all[col_for_types].isin(list(outcome_event_types))
    else:
        cand_mask = ~stim_mask
    df_out = df_all[cand_mask]

    label_col = outcome_label_col if outcome_label_col in df_out.columns else (
        "trial_type" if "trial_type" in df_out.columns else None
    )
    ns_num = pd.to_numeric(df_out["trial_num"], errors="coerce").to_numpy(dtype=float)
    ns_onset = pd.to_numeric(df_out["onset"], errors="coerce").to_numpy(dtype=float)
    ns_labels = (
        df_out[label_col].astype(object).to_numpy()
        if label_col is not None
        else np.array([np.nan] * len(df_out), dtype=object)
    )
    ns_rt = (
        pd.to_numeric(df_out["response_time"], errors="coerce").to_numpy(dtype=float)
        if "response_time" in df_out.columns
        else np.full(len(df_out), np.nan, dtype=float)
    )
    ns_acc = (
        df_out["accuracy"].map(_clean_categorical).to_numpy(dtype=object)
        if "accuracy" in df_out.columns
        else np.array([np.nan] * len(df_out), dtype=object)
    )

    valid = np.isfinite(ns_num) & np.isfinite(ns_onset)
    by_trial: Dict[float, List[int]] = {}
    for idx in np.flatnonzero(valid):
        by_trial.setdefault(float(ns_num[idx]), []).append(int(idx))
    for t in by_trial:
        by_trial[t].sort(key=lambda i: ns_onset[i])

    st_num = pd.to_numeric(md["trial_num"], errors="coerce").to_numpy(dtype=float)
    out_types: List[Any] = []
    out_onsets = np.full(len(md), np.nan, dtype=float)
    out_rts = np.full(len(md), np.nan, dtype=float)
    out_accs: List[Any] = [np.nan] * len(md)
    for j in range(len(md)):
        matched_pos: Optional[int] = None
        if np.isfinite(st_num[j]) and np.isfinite(stim_onsets_s[j]):
            for cand in by_trial.get(float(st_num[j]), []):
                if ns_onset[cand] >= stim_onsets_s[j] - 1e-6:
                    matched_pos = cand
                    break
        if matched_pos is not None:
            out_types.append(str(ns_labels[matched_pos]))
            out_onsets[j] = ns_onset[matched_pos]
            out_rts[j] = ns_rt[matched_pos]
            out_accs[j] = ns_acc[matched_pos]
        else:
            out_types.append(np.nan)

    for reserved in ("outcome_type", "outcome_onset_s", "rt_ms", "is_correct"):
        if reserved in md.columns:
            raise ValueError(f"events.tsv already contains reserved metadata column {reserved!r}")

    md = md.copy()
    md["outcome_type"] = out_types
    md["outcome_onset_s"] = out_onsets

    rt_base = (
        pd.to_numeric(md["response_time"], errors="coerce").to_numpy(dtype=float, copy=True)
        if "response_time" in md.columns
        else np.full(len(md), np.nan, dtype=float)
    )
    fill_rt = np.isnan(rt_base)
    rt_base[fill_rt] = out_rts[fill_rt]
    md["response_time"] = rt_base
    md["rt_ms"] = md["response_time"].astype(float) * 1000.0

    acc_base = (
        md["accuracy"].map(_clean_categorical).to_numpy(dtype=object, copy=True)
        if "accuracy" in md.columns
        else np.array([np.nan] * len(md), dtype=object)
    )
    is_correct = np.full(len(md), np.nan, dtype=float)
    for j in range(len(md)):
        if pd.isna(acc_base[j]):
            acc_base[j] = out_accs[j]
        ot = out_types[j]
        if isinstance(ot, str) and ot in _CORRECT_OUTCOMES:
            is_correct[j] = 1.0
        elif isinstance(ot, str) and ot in _INCORRECT_OUTCOMES:
            is_correct[j] = 0.0
        elif acc_base[j] == "correct":
            is_correct[j] = 1.0
        elif acc_base[j] == "incorrect":
            is_correct[j] = 0.0
    md["accuracy"] = acc_base
    md["is_correct"] = is_correct
    return md


def _match_tsv_rows_to_nearest_markers(
    tsv_samples: np.ndarray,
    tsv_codes: List[int],
    marker_samples: np.ndarray,
    marker_codes: List[Optional[int]],
    *,
    tol_samples: int,
    tolerance_s: float,
    context: str,
    strict_marker_bijection: bool = False,
) -> np.ndarray:
    """Pair each TSV row to a unique same-code marker via minimum-cost assignment.

    Order-independent: handles non-monotonic `.vmrk` / `events.tsv` arrival order
    and (when ``strict_marker_bijection`` is False) TSV subsets of same-code
    markers (`tsv_filter_col`). Within each trigger code, solves exact minimum-cost
    bipartite assignment (`scipy.optimize.linear_sum_assignment`) minimizing
    squared distance ``sum (marker_sample - tsv_sample)**2`` (plus a tiny
    lower-order rank tie-break). Because squared distance is a strictly convex
    (Monge) cost on 1D sorted points, its minimum-cost assignment is guaranteed
    non-crossing (chronology-preserving) in both strict 1:1 and leftover-marker
    subset modes. Out-of-tolerance pairs get a prohibitive cost that is explicitly
    verified after assignment, and a post-solve monotonicity check asserts that
    matched marker samples never decrease along sorted TSV sample positions.

    Because ``out_samples[j]`` is indexed by TSV row ``j`` and metadata is indexed
    by the same TSV row, samples and metadata are always permuted together by the
    caller. Raises ValueError on unmatched rows, insufficient markers, or (when
    ``strict_marker_bijection=True``) extra raw markers of a selected code.
    """
    tsv_samp_arr = np.asarray(tsv_samples, dtype=np.int64)
    if len(tsv_samp_arr) != len(np.unique(tsv_samp_arr)):
        raise DuplicateEventSamplesError(
            f"Duplicate TSV stimulus onset samples in {context} "
            f"({len(tsv_samp_arr) - len(np.unique(tsv_samp_arr))} duplicate rows at sampling rate): "
            "two selected stimulus rows map to the same EEG sample — refusing to fabricate epochs."
        )
    out_samples = np.full(len(tsv_samples), -1, dtype=np.int64)
    unique_codes = sorted(set(int(c) for c in tsv_codes))

    for code in unique_codes:
        t_idx = [j for j, c in enumerate(tsv_codes) if int(c) == code]
        m_idx = [
            k for k, mc in enumerate(marker_codes)
            if mc is not None and int(mc) == code
        ]
        # Sort by sample position so ranks i and k follow chronological order
        t_idx.sort(key=lambda j: int(tsv_samples[j]))
        m_idx.sort(key=lambda k: int(marker_samples[k]))

        n_t, n_m = len(t_idx), len(m_idx)
        if n_m < n_t or (strict_marker_bijection and n_m != n_t):
            raise ValueError(
                f"Marker/TSV sample count mismatch for {context} (trigger_code={code}): "
                f"{n_t} TSV stimulus rows vs {n_m} raw markers"
                + (" (strict 1:1 required when tsv_filter_col is None)" if strict_marker_bijection else "")
                + " — refusing to misalign or silently drop stimulus markers."
            )
        if n_m > n_t:
            logger.info(
                "%s: trigger_code=%s has %d raw markers and %d selected TSV rows "
                "(tsv_filter_col subset); %d unmatched raw markers left un-epoched.",
                context, code, n_m, n_t, n_m - n_t,
            )

        t_samp = np.asarray([int(tsv_samples[j]) for j in t_idx], dtype=np.int64)
        m_samp = np.asarray([int(marker_samples[k]) for k in m_idx], dtype=np.int64)
        diff = np.abs(t_samp[:, None] - m_samp[None, :])
        ranks_t = np.arange(n_t, dtype=np.int64)[:, None]
        ranks_m = np.arange(n_m, dtype=np.int64)[None, :]
        rank_mat = np.abs(ranks_t - ranks_m)
        # Squared distance is Monge (strictly convex in 1D) so its minimum-cost
        # assignment is non-crossing. Feasible distances are <= tol_samples, so
        # squared distances are small integers and all costs fit exactly in int64.
        # Weight w_sq exceeds the maximum possible total rank tie-break term.
        max_rank_sum = int(rank_mat.max()) * n_t + 1
        w_sq = max(1, 4 * max_rank_sum)
        cost_py = [
            [
                (int(diff[a, b]) ** 2) * w_sq + int(rank_mat[a, b])
                if int(diff[a, b]) <= int(tol_samples) else None
                for b in range(n_m)
            ]
            for a in range(n_t)
        ]
        feas_vals = [c for row in cost_py for c in row if c is not None]
        max_feasible = max(feas_vals) if feas_vals else 0
        # One forbidden edge must cost strictly more than ANY complete all-feasible
        # assignment (whose total cost is <= n_t * max_feasible), so a perfect
        # feasible matching is always preferred whenever one exists.
        big_forbid = n_t * max_feasible + max_rank_sum + 10
        if big_forbid >= (1 << 62):
            raise ValueError(f"Marker matching cost scale overflow for {context}")
        cost_arr = np.array(
            [[c if c is not None else big_forbid for c in row] for row in cost_py],
            dtype=np.int64,
        )

        row_ind, col_ind = linear_sum_assignment(cost_arr)
        assigned = np.full(n_t, -1, dtype=np.int64)
        assigned[row_ind] = col_ind
        bad_local = [
            a for a in range(n_t)
            if assigned[a] < 0 or diff[a, assigned[a]] > int(tol_samples)
        ]
        if bad_local:
            unmatched_global = [t_idx[a] for a in bad_local][:10]
            n_ok = n_t - len(bad_local)
            raise ValueError(
                f"Marker/TSV sample tolerance/offset mismatch for {context} "
                f"(trigger_code={code}): matched {n_ok}/{n_t} TSV stimulus rows to "
                f"unique raw markers within tolerance {tolerance_s}s ({tol_samples} samples). "
                f"First unmatched TSV row indices: {unmatched_global} "
                "(check run pairing / clock offset / tsv_filter_col)."
            )
        for a in range(n_t):
            out_samples[t_idx[a]] = int(m_samp[assigned[a]])

    if len(out_samples) >= 2:
        ord_t = np.argsort(tsv_samp_arr, kind="stable")
        if bool(np.any(np.diff(out_samples[ord_t]) < 0)):
            raise ValueError(
                f"Non-monotonic matched marker assignment for {context}: matched marker samples "
                "cross chronologically — refusing to attach swapped metadata."
            )
        if len(np.unique(out_samples)) != len(out_samples):
            raise DuplicateEventSamplesError(
                f"Duplicate matched EEG event sample positions for {context}: two TSV rows "
                "matched markers at the same EEG sample — refusing to fabricate epochs."
            )
    return out_samples


def build_run_events_and_metadata(
    raw: mne.io.BaseRaw,
    *,
    events_tsv: Optional[Union[str, Path]],
    event_codes_to_epoch: Optional[Sequence[Union[int, str]]] = None,
    event_mapping: Optional[Dict[str, Any]] = None,
    condition_column: Optional[str] = None,
    stimulus_event_types: Optional[Sequence[str]] = None,
    stimulus_event_col: str = "trial_type",
    outcome_event_types: Optional[Sequence[str]] = None,
    condition_value_map: Optional[Dict[str, str]] = None,
    tsv_filter_col: Optional[str] = None,
    tsv_filter_val: Optional[Any] = None,
    tolerance_s: float = 0.02,
    enrich_outcomes: bool = True,
) -> RunEventBundle:
    """Build sample-accurate events and aligned trial metadata for ONE run.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Preprocessed raw for THIS run only (not concatenated).
    events_tsv : Path, optional
        Path to THIS run's BIDS ``events.tsv``.
    event_codes_to_epoch : sequence, optional
        Event codes/names to epoch. In metadata-condition mode, used to select
        stimuli only when ``stimulus_event_types`` is None.
    condition_column : str, optional
        Column holding condition labels (e.g. ``'condition'``). Setting this
        enables metadata-condition mode: events are stimulus rows only, and
        ``event_id`` keys are condition label strings.
    stimulus_event_types : sequence of str, optional
        Values of ``stimulus_event_col`` marking epochable stimulus rows.
    stimulus_event_col : str
        Column matched against ``stimulus_event_types`` (default ``'trial_type'``).
    tsv_filter_col, tsv_filter_val : optional
        Explicit row filter on ``events.tsv`` (no hidden ``phase=='main'`` filter).
        If ``tsv_filter_col`` is set but absent from the TSV, raises ValueError.
    tolerance_s : float
        Maximum allowed absolute difference (seconds) between a marker's EEG
        sample and its TSV ``onset * sfreq`` (default 0.02 s = 20 ms; PONT clean
        runs measure <= 2 ms from marker/ms rounding).
    enrich_outcomes : bool
        Attach ``outcome_type``, ``response_time``, ``rt_ms``, ``accuracy`` from
        same-``trial_num`` post-stimulus outcome rows (metadata mode).
    """
    sfreq = float(raw.info["sfreq"])
    tol_samples = max(1, int(np.ceil(float(tolerance_s) * sfreq)))
    tsv_path = Path(events_tsv) if events_tsv else None

    # ------------------------------------------------------------------
    # Metadata-condition mode (PONT and other condition-column paradigms)
    # ------------------------------------------------------------------
    if condition_column is not None or stimulus_event_types is not None:
        if tsv_path is None or not tsv_path.is_file():
            raise FileNotFoundError(
                f"Metadata-condition epoching (condition_column={condition_column!r}, "
                f"stimulus_event_types={list(stimulus_event_types) if stimulus_event_types else None}) "
                f"requires an existing per-run events.tsv, got: {events_tsv}"
            )
        df = pd.read_csv(tsv_path, sep="\t")
        if tsv_filter_col is not None:
            if tsv_filter_col not in df.columns:
                raise ValueError(
                    f"tsv_filter_col {tsv_filter_col!r} not found in {tsv_path}. "
                    f"Available columns: {list(df.columns)}"
                )
            df = df[df[tsv_filter_col] == tsv_filter_val]

        if condition_column is None:
            raise ValueError("stimulus_event_types was given without condition_column")

        if stimulus_event_types is not None:
            if stimulus_event_col not in df.columns:
                raise ValueError(
                    f"stimulus_event_col {stimulus_event_col!r} not found in {tsv_path}. "
                    f"Available columns: {list(df.columns)}"
                )
            stim_mask = df[stimulus_event_col].isin(list(stimulus_event_types))
        else:
            codes_req = list(event_codes_to_epoch or [])
            num_codes = [int(c) for c in codes_req if str(c).lstrip("-").isdigit()]
            if num_codes and "trigger_code" in df.columns:
                stim_mask = pd.to_numeric(df["trigger_code"], errors="coerce").isin(num_codes)
            else:
                stim_mask = df["trial_type"].isin(codes_req)

        sel = df[stim_mask]
        if len(sel) == 0:
            raise ValueError(
                f"No stimulus rows selected from {tsv_path} "
                f"(stimulus_event_types={stimulus_event_types}, condition_column={condition_column!r})"
            )

        onset_num = pd.to_numeric(sel["onset"], errors="coerce")
        if bool(onset_num.isna().any()):
            raise ValueError(
                f"{int(onset_num.isna().sum())} selected stimulus rows in {tsv_path} have "
                "missing or non-numeric 'onset' values"
            )

        md = sel.reset_index(drop=True).copy()
        if enrich_outcomes:
            md = _enrich_with_outcomes(
                md, df, stim_mask, onset_num.to_numpy(dtype=float),
                stimulus_event_col, outcome_event_types=outcome_event_types,
            )

        if condition_column not in md.columns:
            raise ValueError(
                f"condition_column {condition_column!r} not found in selected event metadata "
                f"(from {tsv_path}). Available columns: {list(md.columns)}"
            )
        if bool(md[condition_column].isna().any()):
            raise ValueError(
                f"{int(md[condition_column].isna().sum())} selected stimulus rows in {tsv_path} "
                f"have missing {condition_column!r} condition values"
            )

        raw_cond_vals = [_label_str(v) for v in md[condition_column].tolist()]
        vmap = {str(k): str(v) for k, v in (condition_value_map or {}).items()}
        cond_labels = [vmap.get(v, v) for v in raw_cond_vals]
        unique_conds = sorted(set(cond_labels))
        event_id = {name: i + 1 for i, name in enumerate(unique_conds)}
        event_codes = np.array([event_id[c] for c in cond_labels], dtype=np.int64)
        tsv_local_samples = np.rint(onset_num.to_numpy(dtype=float) * sfreq).astype(np.int64)

        marker_events, marker_codes, msource, _ = _get_marker_events(raw)
        can_align_markers = (
            len(marker_events) > 0
            and all(c is not None for c in marker_codes)
            and "trigger_code" in sel.columns
            and bool(sel["trigger_code"].notna().all())
        )
        if can_align_markers:
            tsv_codes = [int(round(float(v))) for v in sel["trigger_code"].to_numpy(dtype=float)]
            tsv_abs_samples = int(raw.first_samp) + tsv_local_samples
            ev_samples = _match_tsv_rows_to_nearest_markers(
                tsv_samples=tsv_abs_samples,
                tsv_codes=tsv_codes,
                marker_samples=marker_events[:, 0].astype(np.int64),
                marker_codes=marker_codes,
                tol_samples=tol_samples,
                tolerance_s=float(tolerance_s),
                context=str(tsv_path),
                strict_marker_bijection=(tsv_filter_col is None),
            )
            source = f"{msource}+tsv_metadata_orderless_match"
        else:
            ev_samples = int(raw.first_samp) + tsv_local_samples
            source = "tsv_metadata_no_usable_markers"

        if "condition_label" in md.columns and md["condition_label"].astype(str).tolist() != cond_labels:
            raise ValueError("events.tsv contains conflicting 'condition_label' column")
        md["condition_label"] = cond_labels

        ev_samples = np.asarray(ev_samples, dtype=np.int64)
        if len(ev_samples) != len(np.unique(ev_samples)):
            n_dup = int(len(ev_samples) - len(np.unique(ev_samples)))
            raise DuplicateEventSamplesError(
                f"Duplicate EEG event sample positions ({n_dup} duplicate rows) for {tsv_path}; "
                "timestamps collapsed or unresolvable at current sampling rate — refusing to fabricate epochs"
            )

        order = np.argsort(ev_samples, kind="stable")
        events = np.column_stack([
            ev_samples[order],
            np.zeros(len(order), dtype=np.int64),
            event_codes[order],
        ]).astype(np.int64)
        md = md.iloc[order].reset_index(drop=True)
        return RunEventBundle(
            events=events, event_id=event_id, metadata=md,
            source_tsv=str(tsv_path), source=source,
        )

    # ------------------------------------------------------------------
    # Legacy mode (conditions by event code / trial_type)
    # ------------------------------------------------------------------
    marker_events, marker_codes, msource, ann_event_id = _get_marker_events(raw)
    codes_req = list(event_codes_to_epoch or [])
    semantic_codes = [c for c in codes_req if isinstance(c, str) and not c.isdigit()]
    annotations_match = bool(ann_event_id) and any(c in (ann_event_id or {}) for c in semantic_codes)

    use_tsv_fallback = len(marker_events) == 0 or (bool(semantic_codes) and not annotations_match and msource != "stim_channel")
    if len(marker_events) == 0 or use_tsv_fallback:
        if tsv_path is not None and tsv_path.is_file():
            max_time = (raw.n_times - 1) / sfreq
            tsv_events, tsv_eid, tsv_md = load_events_from_bids_tsv(
                tsv_path,
                sfreq=sfreq,
                filter_col=tsv_filter_col,
                filter_val=tsv_filter_val,
                max_time=max_time,
                return_metadata=True,
            )
            if tsv_events is not None and tsv_eid:
                ev = np.asarray(tsv_events, dtype=np.int64).copy()
                ev[:, 0] += int(raw.first_samp)
                if codes_req:
                    wanted_str = {str(c) for c in codes_req}
                    filtered_eid = {
                        str(name): int(code) for name, code in tsv_eid.items()
                        if str(name) in wanted_str
                    }
                else:
                    filtered_eid = {str(name): int(code) for name, code in tsv_eid.items()}
                keep = np.isin(ev[:, 2], list(filtered_eid.values()))
                ev = ev[keep]
                md = tsv_md.iloc[np.flatnonzero(keep)].reset_index(drop=True).copy()
                if len(ev) == 0:
                    raise ValueError(
                        f"TSV fallback produced 0 events matching {codes_req} in {tsv_path} "
                        f"(available trial_type keys: {list(tsv_eid.keys())})"
                    )
                filtered_eid = {
                    k: v for k, v in filtered_eid.items() if v in set(ev[:, 2].tolist())
                }
                order = np.argsort(ev[:, 0], kind="stable")
                return RunEventBundle(
                    events=ev[order], event_id=filtered_eid, metadata=md,
                    source_tsv=str(tsv_path), source="tsv_fallback",
                )
        if len(marker_events) == 0:
            raise ValueError(
                f"No events found from annotations, stim channel, or BIDS events.tsv "
                f"(events_tsv={tsv_path}) for run raw"
            )

    # Use raw markers (translate semantic names -> numeric annotation codes here only)
    ev = np.asarray(marker_events, dtype=np.int64).copy()
    codes_for_markers = (
        list(translate_event_codes(codes_req, event_mapping))
        if (event_mapping and codes_req)
        else codes_req
    )
    filtered_eid = {}
    if codes_for_markers:
        wanted_str = {str(c) for c in codes_for_markers} | {str(c) for c in codes_req}
        num_wanted = {
            int(c) for c in list(codes_for_markers) + list(codes_req)
            if str(c).lstrip("-").isdigit()
        }
        if msource == "annotations" and ann_event_id:
            filtered_eid = {
                name: code for name, code in ann_event_id.items()
                if name in wanted_str or (extract_numeric_trigger_code(name) in num_wanted)
            }
        elif msource == "stim_channel":
            keep_codes = sorted({c for c in marker_codes if c in num_wanted})
            filtered_eid = {str(c): int(c) for c in keep_codes}
        if filtered_eid:
            keep = np.isin(ev[:, 2], list(filtered_eid.values()))
            ev = ev[keep]
            present = set(ev[:, 2].tolist())
            filtered_eid = {k: v for k, v in filtered_eid.items() if v in present}
            if len(ev) == 0:
                raise ValueError(
                    f"No marker events remained after filtering to requested codes "
                    f"{codes_req} from source {msource} (event_id={filtered_eid})"
                )
        elif codes_for_markers:
            avail_desc = list(ann_event_id.keys())[:30] if ann_event_id else sorted(set(marker_codes))[:30]
            raise ValueError(
                f"No events matched requested event codes {codes_req} in {msource} markers. "
                f"Available annotation descriptions / trigger codes: {avail_desc}. "
                f"Hint: run 'eegcpm discover-events --preprocessing <variant> --task <task>' "
                f"to see available codes and update the task config event_codes."
            )

    order = np.argsort(ev[:, 0], kind="stable")
    return RunEventBundle(
        events=ev[order], event_id=filtered_eid if codes_req else {
            str(int(c)): int(c) for c in sorted(set(ev[:, 2].tolist()))
        },
        metadata=None,
        source_tsv=None,
        source=msource,
    )


def combine_run_bundles(
    bundles: Sequence[RunEventBundle],
) -> Tuple[List[np.ndarray], Dict[str, int], Optional[pd.DataFrame]]:
    """Canonicalize ``event_id`` codes across runs and concatenate metadata.

    Returns ``(events_list, merged_event_id, metadata_combined)`` where each entry
    of ``events_list`` is that run's ``events`` matrix with ``[:, 2]`` remapped to
    the canonical ``merged_event_id`` codes (sample column unchanged, still in
    that run's local coordinates, ready for ``mne.concatenate_raws(...,
    events_list=events_list)``).

    Raises ``ValueError`` if only SOME runs carry metadata (concatenating partial
    metadata would silently misalign trial rows).
    """
    if not bundles:
        raise ValueError("combine_run_bundles requires at least one RunEventBundle")

    n_with_md = sum(b.metadata is not None for b in bundles)
    if 0 < n_with_md < len(bundles):
        raise ValueError(
            f"Cannot combine {len(bundles)} runs where only {n_with_md} have metadata; "
            "partial metadata would misalign trial rows. Ensure every combined run has "
            "events.tsv metadata or disable metadata."
        )

    all_names = sorted({str(name) for b in bundles for name in b.event_id})
    merged_event_id = {name: i + 1 for i, name in enumerate(all_names)}

    events_list: List[np.ndarray] = []
    for b in bundles:
        ev = np.asarray(b.events, dtype=np.int64).copy()
        if len(ev) > 0 and not b.event_id:
            raise ValueError(
                f"Bundle has {len(ev)} events but an empty event_id mapping (source={b.source}); "
                "refusing to concatenate unlabelled events"
            )
        if len(ev) > 0:
            local_codes = np.array(list(b.event_id.values()), dtype=np.int64)
            local_names = list(b.event_id.keys())
            order = np.argsort(local_codes)
            local_codes_sorted = local_codes[order]
            target_codes_sorted = np.array(
                [merged_event_id[str(local_names[i])] for i in order], dtype=np.int64
            )
            pos = np.searchsorted(local_codes_sorted, ev[:, 2])
            if np.any(pos >= len(local_codes_sorted)) or np.any(
                local_codes_sorted[np.minimum(pos, len(local_codes_sorted) - 1)] != ev[:, 2]
            ):
                raise ValueError("Bundle events contain event codes absent from its event_id")
            ev[:, 2] = target_codes_sorted[pos]
        events_list.append(ev)

    md_combined = (
        pd.concat([b.metadata for b in bundles], ignore_index=True)
        if n_with_md == len(bundles)
        else None
    )
    return events_list, merged_event_id, md_combined
