"""Tests for per-trial provenance keys in trial-level source time courses.

Enables post-hoc grouping / RT / EEG trial filtering over cached trial-level ROI
waveforms (``*_roi_tc_trials.npz``) without re-running source inversion, by mapping
every row back to ``input_epochs.metadata.iloc[trial_indices]``.
"""

from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest

import eegcpm.modules.source as source_module
from eegcpm.modules.features.source_erp_features import SourceERPFeatureModule
from eegcpm.modules.qc.source_qc import SourceQC
from eegcpm.modules.source import SourceReconstructionModule


def _epochs_with_drops_and_metadata(n_events=14, seed=0):
    rng = np.random.default_rng(seed)
    sfreq = 250.0
    # Raw long enough for all events; make events 0 and 4 exceed peak-to-peak reject
    raw = mne.io.RawArray(rng.standard_normal((4, 20000)) * 1e-6, mne.create_info(
        [f"EEG{i}" for i in range(4)], sfreq, "eeg"
    ), verbose=False)
    events = np.column_stack([
        300 + np.arange(n_events) * 1000,
        np.zeros(n_events, dtype=int),
        np.array([1, 2, 1, 1, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1]),
    ])
    raw.set_annotations(mne.Annotations([], [], []), verbose=False)
    raw._data[0, 300:310] = 500e-6   # huge peak-to-peak -> rejected by threshold
    raw._data[0, 4300:4310] = 500e-6  # event index 4 (300 + 4*1000 = 4300) -> rejected

    metadata = pd.DataFrame({
        "uid": [f"TRIAL-UID-{i:03d}" for i in range(n_events)],
        "trial_num": np.arange(n_events),
        "rt_ms": np.linspace(250.0, 1100.0, n_events),
    })
    epochs = mne.Epochs(
        raw, events=events, event_id={"cond_a": 1, "cond_b": 2},
        tmin=-0.2, tmax=0.6, baseline=(-0.2, 0.0),
        reject={"eeg": 100e-6}, preload=True, metadata=metadata, verbose=False,
    )
    assert len(epochs) > 4
    # Selection indices in original events are NOT contiguous positions
    assert not np.array_equal(epochs.selection, np.arange(len(epochs)))
    return epochs


def _label_info(n_rois=2):
    return {
        "roi_names": ["ROI.A", "ROI.B"],
        "roi_coords_mni": [[0, 0, 0], [1, 0, 0]][:n_rois],
        "roi_radius_mm": [10.0] * n_rois,
        "roi_vertex_counts": [5] * n_rois,
        "roi_hemi": ["L", "R"][:n_rois],
        "excluded_rois": [],
    }


@pytest.fixture
def fake_inverse(monkeypatch):
    """Deterministic fake inversion that tags each output trial with its event sample."""
    def fake_apply_inverse_epochs(epochs, *args, **kwargs):
        for i in range(len(epochs)):
            yield SimpleNamespace(marker_sample=float(epochs.events[i, 0]), times=epochs.times)

    def fake_extract(stcs, labels, src, mode="mean_flip", allow_empty=False,
                     return_generator=False, verbose=False):
        assert mode == "mean_flip"
        rows = []
        for s in stcs:
            arr = np.zeros((2, len(s.times)), dtype=float)
            arr[:, :] = s.marker_sample
            rows.append(arr)
        return np.stack(rows)

    monkeypatch.setattr(source_module, "apply_inverse_epochs", fake_apply_inverse_epochs)
    monkeypatch.setattr(source_module.mne, "extract_label_time_course", fake_extract)


def _run_module_trials(module, epochs, monkeypatch_sel=None):
    selected, selection = module._select_condition_epochs(epochs)
    out = module._process_trial_level(
        selected, {"src": "dummy-src"}, lambda2=0.25,
        labels=[], label_info=_label_info(), nave=selection["nave"], method_params=None,
        input_epochs=epochs, row_indices=selection.get("row_indices"),
    )
    return out, selection


def test_trial_provenance_keys_align_with_metadata_positions(fake_inverse, tmp_path):
    epochs = _epochs_with_drops_and_metadata()
    module = SourceReconstructionModule(
        {"method": "dSPM", "mode": "trials", "min_trials": 1,
         "output": {"generate_qc": False, "save_stc": False}},
        tmp_path,
    )
    out, _ = _run_module_trials(module, epochs)

    for cond in ("cond_a", "cond_b"):
        tkey = f"provenance__{cond}__trial_indices"
        skey = f"provenance__{cond}__event_samples"
        ckey = f"provenance__{cond}__event_codes"
        assert tkey in out, f"Missing provenance key {tkey}"
        idx = out[tkey]
        assert idx.dtype.kind == "i"
        # Positions index input epochs rows (0..len-1), compatible with metadata.iloc
        assert idx.min() >= 0 and idx.max() < len(epochs)
        # Marker values from fake inversion match input_epochs.events[idx]
        assert np.array_equal(out[cond][:, 0, 0], epochs.events[idx, 0])
        assert np.array_equal(out[skey], epochs.events[idx, 0])
        assert np.array_equal(out[ckey], epochs.events[idx, 2])
        # Metadata lookup gives exactly the surviving trials for that condition
        md_rows = epochs.metadata.iloc[idx]
        assert len(md_rows) == out[cond].shape[0] == out[f"{cond}_nave"]
        assert all(md_rows["uid"].str.startswith("TRIAL-UID-"))


def test_trial_provenance_npz_roundtrip_pickle_free_and_qc_unpolluted(fake_inverse, tmp_path):
    epochs = _epochs_with_drops_and_metadata()
    module = SourceReconstructionModule(
        {"method": "dSPM", "mode": "trials", "min_trials": 1,
         "output": {"generate_qc": False, "save_stc": False}},
        tmp_path,
    )
    out, _ = _run_module_trials(module, epochs)

    npz_path = tmp_path / "sub_roi_tc_trials.npz"
    np.savez_compressed(npz_path, **out)
    with np.load(npz_path, allow_pickle=False) as loaded:
        mapping = {k: loaded[k] for k in loaded.files}
    idx_a = mapping["provenance__cond_a__trial_indices"]
    assert np.array_equal(mapping["cond_a"][:, 0, 0], epochs.events[idx_a, 0])
    # SourceERPFeatureModule condition discovery ignores provenance keys
    assert SourceERPFeatureModule._condition_names(mapping) == ["cond_a", "cond_b"] or set(
        SourceERPFeatureModule._condition_names(mapping)
    ) == {"cond_a", "cond_b"}
    # SourceQC _parse_roi_data ignores 1-D provenance keys when listing conditions
    qc = SourceQC(tmp_path)
    parsed = qc._parse_roi_data(mapping)
    assert set(parsed["conditions"]) == {"cond_a", "cond_b"}


def test_equalize_trials_provenance_tracks_exact_subsampled_rows(fake_inverse, tmp_path):
    epochs = _epochs_with_drops_and_metadata(n_events=14)
    module = SourceReconstructionModule(
        {"method": "dSPM", "mode": "trials", "min_trials": 1, "equalize_trials": 3,
         "random_seed": 7, "output": {"generate_qc": False, "save_stc": False}},
        tmp_path,
    )
    out, _ = _run_module_trials(module, epochs)
    for cond in ("cond_a", "cond_b"):
        assert out[cond].shape[0] == 3
        idx = out[f"provenance__{cond}__trial_indices"]
        assert len(idx) == 3
        assert np.array_equal(out[cond][:, 0, 0], epochs.events[idx, 0])
        # Condition labels match selected condition mask
        expected_codes = epochs.event_id[cond]
        assert np.all(epochs.events[idx, 2] == expected_codes)


def test_mismatched_row_indices_fail_loud(fake_inverse, tmp_path):
    epochs = _epochs_with_drops_and_metadata()
    module = SourceReconstructionModule(
        {"method": "dSPM", "mode": "trials", "min_trials": 1,
         "output": {"generate_qc": False, "save_stc": False}},
        tmp_path,
    )
    selected, selection = module._select_condition_epochs(epochs)
    # Corrupt indices deliberately to point to wrong rows
    bad_indices = dict(selection["row_indices"])
    k = next(iter(bad_indices))
    bad_indices[k] = (bad_indices[k] + 1) % len(epochs)
    with pytest.raises(ValueError, match="mismatch|trial_indices"):
        module._process_trial_level(
            selected, {"src": "dummy-src"}, lambda2=0.25,
            labels=[], label_info=_label_info(), nave=selection["nave"], method_params=None,
            input_epochs=epochs, row_indices=bad_indices,
        )


def test_reserved_provenance_prefix_condition_rejected(tmp_path):
    module = SourceReconstructionModule(
        {"method": "dSPM", "output": {"generate_qc": False}}, tmp_path
    )
    with pytest.raises(ValueError, match="reserved"):
        module._validate_condition_names(["provenance__cond__trial_indices"])


def test_full_process_trials_mode_with_qc_writes_provenance_and_passes_qc(tmp_path, fsaverage_subjects_dir):
    """End-to-end process() in mode='trials' with default generate_qc=True.

    Locks that SourceQC.compute + HTML report generation accept trial archives
    containing provenance__* keys and that written npz reloads with allow_pickle=False.
    """
    montage = mne.channels.make_standard_montage("GSN-HydroCel-129")
    info = mne.create_info(montage.ch_names, 250.0, "eeg")
    info.set_montage(montage, verbose=False)
    rng = np.random.default_rng(3)
    n_epochs, n_times = 12, 151
    data = rng.standard_normal((n_epochs, len(info["chs"]), n_times)) * 1e-5
    events = np.column_stack([
        np.arange(n_epochs) * 1000, np.zeros(n_epochs, dtype=int),
        np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]),
    ])
    md = pd.DataFrame({"trial_uid": [f"EP-{i:03d}" for i in range(n_epochs)]})
    epochs = mne.EpochsArray(data, info, events=events, tmin=-0.2, baseline=(None, 0), event_id={"a": 1, "b": 2}, metadata=md, verbose=False)
    epochs.set_eeg_reference(projection=True, verbose=False)

    module = SourceReconstructionModule(
        {"method": "dSPM", "mode": "trials", "min_trials": 2, "subjects_dir": str(fsaverage_subjects_dir),
         "output": {"generate_qc": True, "save_stc": False}},
        tmp_path,
    )
    # Provide template forward built through module (cached) to avoid rebuilding twice
    fwd, _w, _m = module._get_template_forward(epochs.info)
    res = module.process(epochs, subject=SimpleNamespace(id="subInt", session="01"), forward=fwd)
    assert res.success, res.errors
    npz = np.load(tmp_path / "subInt_roi_tc_trials.npz", allow_pickle=False)
    try:
        assert "provenance__a__trial_indices" in npz.files
        assert npz["a"].shape[0] == int(npz["a_nave"])
        assert len(npz["provenance__a__trial_indices"]) == npz["a"].shape[0]
    finally:
        npz.close()
    # HTML QC report generated without failure
    assert list(tmp_path.glob("*source_qc.html"))


def test_direct_call_without_input_epochs_still_works(fake_inverse, tmp_path):
    epochs = _epochs_with_drops_and_metadata()
    module = SourceReconstructionModule(
        {"method": "dSPM", "mode": "trials", "min_trials": 1,
         "output": {"generate_qc": False, "save_stc": False}},
        tmp_path,
    )
    selected, selection = module._select_condition_epochs(epochs)
    out = module._process_trial_level(
        selected, {"src": "dummy-src"}, lambda2=0.25,
        labels=[], label_info=_label_info(), nave=selection["nave"], method_params=None,
    )
    assert out["cond_a"].ndim == 3
