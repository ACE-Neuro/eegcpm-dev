"""Tests for order-independent TSV-to-marker matching and duplicate-sample detection.

Real PONT data found `.vmrk` arrival order with non-monotonic timestamps (e.g.
positions 94,591 then 92,998 ms) while MNE `events_from_annotations` sorts events
by sample chronologically — so positional pairing swaps metadata between rows.
"""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest

from eegcpm.data.run_events import (
    DuplicateEventSamplesError,
    build_run_events_and_metadata,
)


def _write_tsv(path, rows):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_nonmonotonic_arrival_keeps_condition_metadata_glued_to_matched_marker_sample(tmp_path):
    sfreq = 250.0
    # True EEG markers at sample 900 (3.6s, trial A) and sample 2000 (8.0s, trial B)
    # Annotations set in file arrival order [8.0s, 3.6s] (non-monotonic) — events_from_annotations sorts to [900, 2000]
    info = mne.create_info(["Fz", "Cz"], sfreq, ["eeg", "eeg"])
    data = np.zeros((2, int(sfreq * 20)))
    data[:, 900] = 50e-6  # bump at 3.6s marker (belongs to condA)
    data[:, 2000] = -50e-6  # negative bump at 8.0s marker (belongs to condB)
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(
        mne.Annotations([8.0, 3.6, 9.0], [0.01, 0.01, 0.01], ["Stimulus/81", "Stimulus/81", "Stimulus/82"]),
        verbose=False,
    )

    # TSV file order has onset=8.0 ('condB') FIRST, onset=3.6 ('condA') SECOND (arrival order like EP168)
    rows = [
        {"onset": 8.0, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "condB", "trial_num": 1},
        {"onset": 3.6, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "condA", "trial_num": 2},
        {"onset": 8.5, "trial_type": "response_correct", "trigger_code": 82, "condition": "condB", "trial_num": 1, "response_time": 0.5},
        {"onset": 4.1, "trial_type": "response_correct", "trigger_code": 82, "condition": "condA", "trial_num": 2, "response_time": 0.5},
    ]
    tsv = tmp_path / "e.tsv"
    _write_tsv(tsv, rows)

    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="condition",
        stimulus_event_types=["stimulus_onset"],
    )
    # Events sorted chronologically [900, 2000], and metadata must be sorted WITH them
    assert b.events[:, 0].tolist() == [900, 2000]
    assert b.metadata["condition_label"].tolist() == ["condA", "condB"]
    assert b.metadata["condition"].tolist() == ["condA", "condB"]

    # Signal-level proof: epoch around sample 900 has +50 uV peak at t=0 (condA), epoch around 2000 has -50 uV (condB)
    ep = mne.Epochs(raw, b.events, event_id=b.event_id, tmin=-0.04, tmax=0.04, baseline=None, preload=True, verbose=False)
    zero_idx = int(np.argmin(np.abs(ep.times - 0.0)))
    e_condA = ep["condA"].get_data(picks=["Fz"])[0, 0, zero_idx] * 1e6
    e_condB = ep["condB"].get_data(picks=["Fz"])[0, 0, zero_idx] * 1e6
    assert e_condA == pytest.approx(50.0, abs=2.0)
    assert e_condB == pytest.approx(-50.0, abs=2.0)


def test_tsv_filter_subset_of_same_code_markers_matches_correct_markers(tmp_path):
    sfreq = 200.0
    info = mne.create_info(["Fz"], sfreq, ["eeg"])
    raw = mne.io.RawArray(np.zeros((1, 30000)), info, verbose=False)
    # 5 code-81 markers at samples 2000, 4000, 6000, 8000, 10000 -> onsets 10, 20, 30, 40, 50 s
    onsets = [10.0, 20.0, 30.0, 40.0, 50.0]
    raw.set_annotations(mne.Annotations(onsets, [0.01] * 5, ["Stimulus/81"] * 5), verbose=False)

    rows = [
        {"onset": o, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "c", "phase": ph}
        for o, ph in zip(onsets, ["practice", "main", "practice", "main", "main"])
    ]
    tsv = tmp_path / "e.tsv"
    _write_tsv(tsv, rows)

    # Only 3 'main' TSV rows selected out of 5 same-code markers in raw
    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="condition",
        stimulus_event_types=["stimulus_onset"],
        tsv_filter_col="phase", tsv_filter_val="main",
    )
    assert b.events[:, 0].tolist() == [4000, 8000, 10000]
    assert b.metadata["phase"].tolist() == ["main", "main", "main"]


def test_duplicate_or_collapsed_marker_samples_raise_typed_error(tmp_path):
    sfreq = 1000.0
    info = mne.create_info(["Fz"], sfreq, ["eeg"])
    raw = mne.io.RawArray(np.zeros((1, 50000)), info, verbose=False)
    # Two stimulus markers at SAME sample position 10000 (collapsed timestamps)
    raw.set_annotations(mne.Annotations([10.0, 10.0], [0.001, 0.001], ["Stimulus/81", "Stimulus/81"]), verbose=False)
    rows = [
        {"onset": 0.0, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "a"},
        {"onset": 0.0, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "b"},
    ]
    # TSV onsets 0.0 map to sample 0, markers at sample 0 -> both map to sample 0
    raw2 = mne.io.RawArray(np.zeros((1, 50000)), info, verbose=False)
    raw2.set_annotations(mne.Annotations([0.0, 0.0], [0.001, 0.001], ["Stimulus/81", "Stimulus/81"]), verbose=False)
    tsv = tmp_path / "collapsed.tsv"
    _write_tsv(tsv, rows)

    with pytest.raises(DuplicateEventSamplesError):
        build_run_events_and_metadata(
            raw2, events_tsv=tsv, condition_column="condition",
            stimulus_event_types=["stimulus_onset"],
        )
    assert issubclass(DuplicateEventSamplesError, ValueError)


def test_extra_unfiltered_raw_markers_raise_loudly_when_no_tsv_filter(tmp_path):
    """Reviewer finding 1: when tsv_filter_col is None, 2 extra same-code raw markers must fail loudly."""
    sfreq = 200.0
    info = mne.create_info(["Fz"], sfreq, ["eeg"])
    raw = mne.io.RawArray(np.zeros((1, 30000)), info, verbose=False)
    # 7 markers of code 81 at 10..70 s; TSV has only 5 stimulus rows (no filter_col given)
    onsets = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    raw.set_annotations(mne.Annotations(onsets, [0.01] * 7, ["Stimulus/81"] * 7), verbose=False)
    rows = [{"onset": o, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "c"} for o in onsets[:5]]
    tsv = tmp_path / "extra.tsv"
    _write_tsv(tsv, rows)
    with pytest.raises(ValueError, match="mismatch"):
        build_run_events_and_metadata(
            raw, events_tsv=tsv, condition_column="condition",
            stimulus_event_types=["stimulus_onset"],
            tsv_filter_col=None,
        )


def test_greedy_false_rejection_counterexample_succeeds_via_exact_matching(tmp_path):
    """Reviewer counterexample: A=100000, B=100015, markers M1=100008, M2=100022 (tol=20 samples)."""
    sfreq = 1000.0
    info = mne.create_info(["Fz"], sfreq, ["eeg"])
    raw = mne.io.RawArray(np.zeros((1, 200000)), info, verbose=False)
    raw.set_annotations(mne.Annotations([100.008, 100.022], [0.001, 0.001], ["Stimulus/81", "Stimulus/81"]), verbose=False)
    rows = [
        {"onset": 100.000, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "condA"},
        {"onset": 100.015, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "condB"},
    ]
    tsv = tmp_path / "fr.tsv"
    _write_tsv(tsv, rows)
    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="condition", stimulus_event_types=["stimulus_onset"],
    )
    assert b.events[:, 0].tolist() == [100008, 100022]
    assert b.metadata["condition_label"].tolist() == ["condA", "condB"]


def test_greedy_silent_crossing_counterexample_produces_non_crossing_match(tmp_path):
    """Reviewer counterexample: rows A=50000, B=50010; markers M1=50011, M2=50012 (tol=20).

    Greedy takes B->M1 (d=1) then A->M2 (d=12), silently swapping A and B conditions.
    Monge minimum-cost non-crossing assignment pairs A->M1 (50011) and B->M2 (50012).
    """
    sfreq = 1000.0
    info = mne.create_info(["Fz"], sfreq, ["eeg"])
    raw = mne.io.RawArray(np.zeros((1, 200000)), info, verbose=False)
    raw.set_annotations(mne.Annotations([50.011, 50.012], [0.001, 0.001], ["Stimulus/81", "Stimulus/81"]), verbose=False)
    rows = [
        {"onset": 50.000, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "condA"},
        {"onset": 50.010, "trial_type": "stimulus_onset", "trigger_code": 81, "condition": "condB"},
    ]
    tsv = tmp_path / "cross.tsv"
    _write_tsv(tsv, rows)
    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="condition", stimulus_event_types=["stimulus_onset"],
    )
    assert b.events[:, 0].tolist() == [50011, 50012]
    assert b.metadata["condition_label"].tolist() == ["condA", "condB"]


def test_subset_mode_leftover_markers_counterexamples_never_cross():
    """Reviewer subset counterexamples: rows [12,24,28] vs markers [-45,2,6,8,24] and rows [4,5,8]."""
    from eegcpm.data.run_events import _match_tsv_rows_to_nearest_markers

    s1 = _match_tsv_rows_to_nearest_markers(
        tsv_samples=np.array([12, 24, 28]), tsv_codes=[81, 81, 81],
        marker_samples=np.array([-45, 2, 6, 8, 24]), marker_codes=[81] * 5,
        tol_samples=20, tolerance_s=0.02, context="sub1", strict_marker_bijection=False,
    )
    assert np.all(np.diff(s1) >= 0), f"crossed assignment: {s1}"

    s2 = _match_tsv_rows_to_nearest_markers(
        tsv_samples=np.array([4, 5, 8]), tsv_codes=[81, 81, 81],
        marker_samples=np.array([-54, -34, -22, -8, -2, 4]), marker_codes=[81] * 6,
        tol_samples=20, tolerance_s=0.02, context="sub2", strict_marker_bijection=False,
    )
    assert np.all(np.diff(s2) >= 0), f"crossed assignment: {s2}"
