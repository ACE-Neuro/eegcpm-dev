"""Tests for opt-in per-epoch EEG QC metrics in EpochExtractionModule metadata."""

from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd

from eegcpm.modules.epochs import EpochExtractionModule


def _raw_with_annot_and_artifact():
    rng = np.random.default_rng(11)
    sfreq = 500.0
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz", "VEOG"], sfreq, ["eeg", "eeg", "eeg", "eeg", "eog"])
    data = rng.standard_normal((5, 12000)) * 5e-6
    # Clean continuous data; inject a controlled artifact in one event window (event 2 at sample 3000)
    data[:, 3000:3100] += 250e-6
    raw = mne.io.RawArray(data, info, verbose=False)
    ann = mne.Annotations(
        onset=[6.0, 12.0],  # seconds: 6.0 s = sample 3000 (event 2 onset!), 12.0 s = sample 6000
        duration=[0.4, 0.2],
        description=["BAD_blink", "BAD_movement"],
        orig_time=None,
    )
    raw.set_annotations(ann, verbose=False)
    # Events at samples 1500, 2500, 3000, 4500, 6000, 9000 (spacing >=1.2 s for tmin=-0.2,tmax=0.8 window)
    events = np.array([
        [1500, 0, 1],
        [2500, 0, 1],
        [3000, 0, 1],
        [4500, 0, 2],
        [6000, 0, 2],
        [9000, 0, 1],
    ], dtype=int)
    return raw, events


def test_disabled_by_default_keeps_metadata_none(tmp_path):
    raw, events = _raw_with_annot_and_artifact()
    m = EpochExtractionModule({"tmin": -0.2, "tmax": 0.8, "baseline": (-0.2, 0), "reject": None}, tmp_path)
    r = m.process(raw, subject=SimpleNamespace(id="subX", session="01"), events=events, event_id={"a": 1, "b": 2})
    assert r.success, r.errors
    assert r.outputs["epochs"].metadata is None


def test_metrics_computed_and_aligned_after_threshold_rejection(tmp_path):
    raw, events = _raw_with_annot_and_artifact()
    cfg = {
        "tmin": -0.2, "tmax": 0.8, "baseline": (-0.2, 0),
        "reject": {"eeg": 100e-6},  # rejects event overlapping 250 µV artifact
        "compute_eeg_metrics": True,
    }
    m = EpochExtractionModule(cfg, tmp_path)
    md_in = pd.DataFrame({"event_row": np.arange(len(events)), "cond_label": ["x"] * len(events)})
    r = m.process(raw, subject=SimpleNamespace(id="subA", session="01"), events=events, event_id={"a": 1, "b": 2}, metadata=md_in)
    assert r.success, r.errors
    ep = r.outputs["epochs"]
    assert len(ep) < len(events)  # threshold rejection occurred
    assert ep.metadata is not None and len(ep.metadata) == len(ep)

    # Independent ptp recomputation (volts -> µV) over surviving epochs matches column
    data_uv = ep.get_data(picks=["Fz", "Cz", "Pz", "Oz"]) * 1e6
    expected_max = np.ptp(data_uv, axis=-1).max(axis=1)
    assert np.allclose(ep.metadata["ptp_max_uv"].to_numpy(), expected_max, atol=1e-9)
    assert np.allclose(ep.metadata["ptp_uv__Fz"].to_numpy(), np.ptp(data_uv[:, 0], axis=-1), atol=1e-9)

    # Behavioural metadata columns still present and aligned via metadata survival
    assert "event_row" in ep.metadata.columns and "cond_label" in ep.metadata.columns
    # Saved CSV contains metric columns and matching values
    csv = pd.read_csv(tmp_path / "subA_epochs_metadata.csv")
    assert "ptp_max_uv" in csv.columns and len(csv) == len(ep)
    assert np.allclose(csv["ptp_max_uv"].to_numpy(), ep.metadata["ptp_max_uv"].to_numpy(), atol=1e-6)


def test_cache_mode_reject_none_preserves_trials_and_flags_bad_annotations(tmp_path):
    raw, events = _raw_with_annot_and_artifact()
    cfg = {
        "tmin": -0.2, "tmax": 0.8, "baseline": (-0.2, 0),
        "rejection": {"strategy": "none", "reject": None, "reject_by_annotation": False},
        "compute_eeg_metrics": True,
    }
    m = EpochExtractionModule(cfg, tmp_path)
    md_in = pd.DataFrame({"orig_idx": np.arange(len(events)), "rt_ms": np.linspace(300, 800, len(events))})
    r = m.process(raw, subject=SimpleNamespace(id="cache1", session="01"), events=events, event_id={"a": 1, "b": 2}, metadata=md_in)
    assert r.success, r.errors
    ep = r.outputs["epochs"]
    # All 6 input events fit within epoch bounds -> all 6 kept in cache (none dropped by threshold or BAD annot)
    assert len(ep) == len(events)
    assert ep.metadata["orig_idx"].tolist() == list(range(len(events)))

    # Ground truth: which of these exact events does MNE drop with reject_by_annotation=True?
    ref_drop = mne.Epochs(
        raw, events=events, event_id={"a": 1, "b": 2}, tmin=-0.2, tmax=0.8,
        baseline=(-0.2, 0), preload=False, reject=None, reject_by_annotation=True, verbose=False,
    )
    ref_drop.drop_bad()
    kept_samples = set(ref_drop.events[:, 0].tolist())
    dropped_samples = set(events[:, 0].tolist()) - kept_samples
    expected_overlap = [ev_s in dropped_samples for ev_s in ep.events[:, 0]]
    assert ep.metadata["bad_annot_overlap"].tolist() == expected_overlap
    assert any(expected_overlap)  # non-vacuous: at least one epoch overlaps a BAD annotation

    # Post-hoc EEG threshold exclusion directly from metadata without re-epoching
    keep_mask = (ep.metadata["ptp_max_uv"] < 100.0).to_numpy() & (~ep.metadata["bad_annot_overlap"].to_numpy())
    ep_subset = ep[keep_mask]
    assert 0 < len(ep_subset) < len(ep)


def test_metadata_column_collision_fails_loud(tmp_path):
    raw, events = _raw_with_annot_and_artifact()
    m = EpochExtractionModule({"tmin": -0.2, "tmax": 0.5, "compute_eeg_metrics": True}, tmp_path)
    md_in = pd.DataFrame({"ptp_max_uv": np.zeros(len(events))})
    r = m.process(raw, subject=SimpleNamespace(id="col", session="01"), events=events, metadata=md_in)
    assert not r.success
    assert any("collision" in e.lower() or "ptp_max_uv" in e for e in r.errors)


def test_bad_channel_excluded_from_ptp_max_but_kept_in_per_channel_column(tmp_path):
    raw, events = _raw_with_annot_and_artifact()
    # Put massive noise on Cz and mark it bad
    raw._data[1] += 1e-3 * np.sin(np.arange(raw.n_times) * 0.5)
    raw.info["bads"] = ["Cz"]
    m = EpochExtractionModule({"tmin": -0.2, "tmax": 0.6, "reject": None, "compute_eeg_metrics": True}, tmp_path)
    r = m.process(raw, subject=SimpleNamespace(id="badc", session="01"), events=events, event_id={"a": 1, "b": 2})
    assert r.success, r.errors
    ep = r.outputs["epochs"]
    md = ep.metadata
    assert "ptp_uv__Cz" in md.columns
    # ptp_max_uv (good channels only) should be far below Cz's huge ptp on median epoch
    assert float(md["ptp_max_uv"].median()) < 100.0
    assert float(md["ptp_uv__Cz"].median()) > 100.0
    assert int(md["n_bad_eeg_channels"].iloc[0]) == 1


def test_bad_annot_overlap_respects_reject_tmin_tmax_window(tmp_path):
    """MNE bounds annotation rejection by [reject_tmin, reject_tmax], not full epoch.

    Event A at 4.0s has BAD_x at 4.6s (inside tmin/tmax=-0.2/0.8 but outside
    reject_tmin/reject_tmax=0/0.2 window [4.0,4.2]) -> must NOT be flagged.
    Event B at 12.0s has BAD_y at 12.1s (inside [12.0,12.2]) -> must be flagged.
    """
    rng = np.random.default_rng(5)
    info = mne.create_info(["Fz", "Cz"], 500.0, ["eeg", "eeg"])
    raw = mne.io.RawArray(rng.standard_normal((2, 10000)) * 5e-6, info, verbose=False)
    raw.set_annotations(
        mne.Annotations([4.6, 12.1], [0.1, 0.1], ["BAD_x", "BAD_y"]), verbose=False
    )
    events = np.array([[2000, 0, 1], [6000, 0, 1]], dtype=int)

    # Ground truth MNE reject_by_annotation=True with same reject window:
    # Event A (BAD at 4.6 outside [4.0,4.2]) kept -> sample 2000 survives;
    # Event B (BAD at 12.1 inside [12.0,12.2]) dropped -> sample 6000 removed.
    gt = mne.Epochs(
        raw, events, event_id={"ev": 1}, tmin=-0.2, tmax=0.8,
        reject_tmin=0.0, reject_tmax=0.2, reject_by_annotation=True,
        preload=True, reject=None, verbose=False,
    )
    assert gt.events[:, 0].tolist() == [2000]

    m = EpochExtractionModule(
        {
            "tmin": -0.2, "tmax": 0.8, "baseline": (-0.2, 0),
            "rejection": {
                "strategy": "none", "reject_by_annotation": False,
                "reject_tmin": 0.0, "reject_tmax": 0.2,
            },
            "compute_eeg_metrics": True,
        },
        tmp_path,
    )
    r = m.process(raw, subject=SimpleNamespace(id="rtwin", session="01"), events=events, event_id={"ev": 1})
    assert r.success, r.errors
    ep = r.outputs["epochs"]
    assert ep.events[:, 0].tolist() == [2000, 6000]  # cache mode keeps both
    assert ep.metadata["bad_annot_overlap"].tolist() == [False, True]

