"""Tests for ICA auto-exclusion controls and catastrophic signal-collapse guard.

Bug context (found on real PONT runs): `find_bads_ecg` flagged ALL 31 components on
some runs due to a noisy auxiliary EKG channel, and ICAStep excluded every
component and reported `ok` while returning mathematically all-zero EEG data.
"""

from __future__ import annotations

import mne
import numpy as np
import pytest

from eegcpm.modules.preprocessing import PreprocessingPipeline
from eegcpm.modules.preprocessing.steps import ICAStep
from eegcpm.modules.preprocessing.steps.base import RecordingExcluded


def _raw_with_eog_ecg(n_eeg: int = 12, sfreq: float = 250.0, seconds: float = 40.0, seed: int = 0) -> mne.io.BaseRaw:
    rng = np.random.default_rng(seed)
    names = ["Fp1", "Fp2", "Fz", "F3", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "Oz"][:n_eeg] + ["VEOG", "EKG"]
    types = ["eeg"] * n_eeg + ["eog", "ecg"]
    info = mne.create_info(names, sfreq, types)
    data = rng.standard_normal((len(names), int(sfreq * seconds))) * 10e-6
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage("colin27_1020", on_missing="ignore", verbose=False)
    return raw


def _patch_find_bads(monkeypatch, eog_idxs, ecg_idxs):
    n_fit = 6

    def fake_eog(self, raw, **kwargs):
        return np.asarray(eog_idxs, dtype=int), np.zeros(n_fit)

    def fake_ecg(self, raw, **kwargs):
        return np.asarray(ecg_idxs, dtype=int), np.zeros(n_fit)

    monkeypatch.setattr(mne.preprocessing.ICA, "find_bads_eog", fake_eog)
    monkeypatch.setattr(mne.preprocessing.ICA, "find_bads_ecg", fake_ecg)


def test_default_ica_all_ecg_components_excluded_raises_recording_excluded(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[0], ecg_idxs=list(range(6)))
    step = ICAStep(method="fastica", n_components=6, auto_detect_artifacts=True, random_state=1, max_iter=200)
    raw = _raw_with_eog_ecg()
    with pytest.raises(RecordingExcluded):
        step.process(raw, {})


def test_pipeline_ica_overexclusion_marks_excluded_and_saves_nothing(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[0], ecg_idxs=list(range(6)))
    pipe = PreprocessingPipeline(
        [{"name": "ica", "required": True, "params": {"method": "fastica", "n_components": 6, "random_state": 1}}],
        output_dir=None,
    )
    res = pipe.process(_raw_with_eog_ecg(), subject_id="overexcl")
    assert res.success is False
    assert res.outputs.get("data") is None
    assert res.metadata.get("excluded"), res.metadata
    assert res.metadata["step_status"]["ica"] == "excluded"


def test_exclude_ecg_false_keeps_only_eog_exclusions(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[0, 2], ecg_idxs=list(range(6)))
    step = ICAStep(
        method="fastica", n_components=6, auto_detect_artifacts=True,
        exclude_ecg=False, exclude_eog=True, random_state=1, max_iter=200,
    )
    raw = _raw_with_eog_ecg()
    pre_std = float(np.median(np.std(raw.get_data(picks="eeg"), axis=1)))
    out, meta = step.process(raw, {})
    assert meta["n_excluded"] == 2 and set(meta["excluded_indices"]) == {0, 2}
    assert meta["auto_detected"]["ecg"] == []
    post_std = float(np.median(np.std(out.get_data(picks="eeg"), axis=1)))
    assert post_std > 0.2 * pre_std


def test_exclude_eog_false_keeps_only_ecg_exclusions(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[0, 2], ecg_idxs=[4])
    step = ICAStep(
        method="fastica", n_components=6, auto_detect_artifacts=True,
        exclude_ecg=True, exclude_eog=False, random_state=1, max_iter=200,
    )
    _, meta = step.process(_raw_with_eog_ecg(), {})
    assert meta["n_excluded"] == 1 and meta["excluded_indices"] == [4]
    assert meta["auto_detected"]["eog"] == []
    assert meta["auto_detected"]["ecg"] == [4]


def test_max_exclude_fraction_cap_and_validation(monkeypatch):
    with pytest.raises(ValueError):
        ICAStep(max_exclude_fraction=0.0)
    with pytest.raises(ValueError):
        ICAStep(max_exclude_fraction=1.5)

    _patch_find_bads(monkeypatch, eog_idxs=[0, 1], ecg_idxs=[3])  # 3/6 = 0.5
    strict = ICAStep(method="fastica", n_components=6, max_exclude_fraction=0.25, random_state=1)
    with pytest.raises(RecordingExcluded):
        strict.process(_raw_with_eog_ecg(), {})

    ok = ICAStep(method="fastica", n_components=6, max_exclude_fraction=0.5, random_state=1)
    out, meta = ok.process(_raw_with_eog_ecg(), {})
    assert meta["n_excluded"] == 3
    assert np.isfinite(out.get_data()).all()


def test_post_ica_signal_collapse_guard_catches_zero_output_even_with_few_exclusions(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[], ecg_idxs=[])

    def fake_apply(self, raw, **kwargs):
        z = raw.copy()
        eeg_p = mne.pick_types(z.info, eeg=True)
        z._data[eeg_p, :] = 0.0
        return z

    monkeypatch.setattr(mne.preprocessing.ICA, "apply", fake_apply)
    step = ICAStep(method="fastica", n_components=6, auto_detect_artifacts=False)
    with pytest.raises(RecordingExcluded):
        step.process(_raw_with_eog_ecg(), {})


def test_defaults_backwards_compatible_for_normal_exclusions(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[1], ecg_idxs=[])
    step = ICAStep(method="fastica", n_components=6, auto_detect_artifacts=True, random_state=1)
    out, meta = step.process(_raw_with_eog_ecg(), {})
    assert meta["n_excluded"] == 1 and meta["excluded_indices"] == [1]
    assert meta["auto_detected"]["eog"] == [1] and meta["auto_detected"]["ecg"] == []


def test_post_ica_nan_output_triggers_nonfinite_guard_and_sidecar_evidence(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[], ecg_idxs=[])

    def fake_apply_nan(self, raw, **kwargs):
        z = raw.copy()
        eeg_p = mne.pick_types(z.info, eeg=True)
        z._data[eeg_p, :] = np.nan
        return z

    monkeypatch.setattr(mne.preprocessing.ICA, "apply", fake_apply_nan)
    pipe = PreprocessingPipeline(
        [{"name": "ica", "required": True, "params": {"method": "fastica", "n_components": 6}}],
        output_dir=None,
    )
    res = pipe.process(_raw_with_eog_ecg(), subject_id="nanica")
    assert res.success is False and res.outputs.get("data") is None
    assert res.metadata["excluded"]["reason"] == "ica_signal_collapse"
    assert "auto_detected" in res.metadata["excluded"]
    assert "manual_exclude" in res.metadata["excluded"]


def test_overexclude_pipeline_sidecar_includes_detector_evidence(monkeypatch):
    _patch_find_bads(monkeypatch, eog_idxs=[1], ecg_idxs=list(range(6)))
    pipe = PreprocessingPipeline(
        [{"name": "ica", "required": True, "params": {"method": "fastica", "n_components": 6}}],
        output_dir=None,
    )
    res = pipe.process(_raw_with_eog_ecg(), subject_id="evid")
    assert res.success is False
    ex = res.metadata["excluded"]
    assert ex["reason"] == "ica_all_components_excluded"
    assert ex["auto_detected"]["ecg"] == list(range(6)) or sorted(int(i) for i in ex["auto_detected"]["ecg"]) == list(range(6))
