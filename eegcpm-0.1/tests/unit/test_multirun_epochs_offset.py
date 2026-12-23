"""Tests for per-run BIDS events/metadata alignment and multi-run epoch concatenation.

Covers:
- PONT-style events.tsv where conditions live in `condition` (not trigger_code,
  which is shared by all stimuli), RT/accuracy live on later outcome rows, and
  response markers must not be epoched as stimuli.
- Exact EEG sample positions taken from raw markers/annotations (not float TSV
  rounding) and verified against TSV onsets within a bounded tolerance.
- Multi-run `epochs_command` never mapping run-01's TSV onto concatenated raws,
  keeping skipped preprocessed runs out of both data and TSV lookup, loading
  metadata even when FIF annotations match, and passing compute_eeg_metrics.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from eegcpm.data.run_events import (
    build_run_events_and_metadata,
    combine_run_bundles,
    extract_numeric_trigger_code,
)


def _make_raw(
    sfreq: float,
    n_samples: int,
    marker_samples: list[int],
    marker_codes: list[int],
    seed: int = 0,
    n_ch: int = 3,
) -> mne.io.BaseRaw:
    rng = np.random.default_rng(seed)
    names = ["Fz", "Cz", "Pz"][:n_ch]
    info = mne.create_info(names, sfreq, ["eeg"] * n_ch)
    data = rng.standard_normal((n_ch, n_samples)) * 2e-6
    raw = mne.io.RawArray(data, info, verbose=False)
    if marker_samples:
        descs = [f"Stimulus/{c}" for c in marker_codes]
        onsets = np.asarray(marker_samples, dtype=float) / sfreq
        raw.set_annotations(
            mne.Annotations(onsets, [0.002] * len(onsets), descs), verbose=False
        )
    return raw


def _pont_like_tsv(
    sfreq: float,
    stim_samples: list[int],
    conditions: list[str],
    sample_offset: int = -1,
    rts_s: list[float | None] | None = None,
) -> pd.DataFrame:
    rows = [
        {
            "onset": 0.0, "duration": 0.0, "trial_type": "task_start",
            "response_time": np.nan, "accuracy": np.nan, "trial_num": np.nan,
            "condition": np.nan, "stimulus": np.nan, "trigger_code": 80,
            "event_type": "task_start",
        }
    ]
    for i, (s, cond) in enumerate(zip(stim_samples, conditions)):
        rt = (rts_s[i] if rts_s is not None else 0.5 + 0.05 * i)
        rows.append({
            "onset": (s + sample_offset) / sfreq, "duration": 0.0,
            "trial_type": "stimulus_onset", "response_time": np.nan,
            "accuracy": np.nan, "trial_num": i + 1, "condition": cond,
            "stimulus": f"stim_{cond}", "trigger_code": 81,
            "event_type": "stimulus_onset",
        })
        outcome_type = "response_correct" if rt is not None else "response_incorrect"
        outcome_code = 82 if rt is not None else 83
        rows.append({
            "onset": (s + 60) / sfreq, "duration": 0.0,
            "trial_type": outcome_type,
            "response_time": rt if rt is not None else np.nan,
            "accuracy": "correct" if rt is not None else "incorrect",
            "trial_num": i + 1, "condition": cond,
            "stimulus": f"stim_{cond}", "trigger_code": outcome_code,
            "event_type": outcome_type,
        })
    rows.append({
        "onset": (max(stim_samples) + 100) / sfreq, "duration": 0.0,
        "trial_type": "task_end", "response_time": np.nan, "accuracy": np.nan,
        "trial_num": np.nan, "condition": np.nan, "stimulus": np.nan,
        "trigger_code": 0, "event_type": "task_end",
    })
    return pd.DataFrame(rows)


def test_extract_numeric_trigger_code_formats():
    assert extract_numeric_trigger_code("Stimulus/81") == 81
    assert extract_numeric_trigger_code("Stimulus/S  81") == 81
    assert extract_numeric_trigger_code("S 81") == 81
    assert extract_numeric_trigger_code("81") == 81
    assert extract_numeric_trigger_code("Stimulus/17") == 17
    assert extract_numeric_trigger_code("BAD_blink") is None
    assert extract_numeric_trigger_code("") is None


def test_condition_column_stimuli_only_exact_marker_samples_and_outcome_enrichment(tmp_path):
    sfreq = 200.0
    stim_s = [2000, 4000, 7000, 10000]
    marker_s = [100, 500] + list(
        s for pair in zip(stim_s, [s + 60 for s in stim_s]) for s in pair
    ) + [11000]
    marker_c = [80, 17] + [x for pair in zip([81] * 4, [82, 83, 82, 82]) for x in pair] + [0]
    raw = _make_raw(sfreq, 30000, marker_s, marker_c)

    # TSV onset sample is 1 sample earlier than true marker sample (rounding difference)
    df = _pont_like_tsv(sfreq, stim_s, ["congruent", "incongruent", "congruent", "incongruent"],
                        sample_offset=-1, rts_s=[0.45, 0.60, None, 0.55])
    tsv = tmp_path / "sub-X_ses-01_task-flanker_run-01_events.tsv"
    df.to_csv(tsv, sep="\t", index=False)

    b = build_run_events_and_metadata(
        raw,
        events_tsv=tsv,
        condition_column="condition",
        stimulus_event_types=["stimulus_onset"],
    )
    # 4 stimulus events ONLY (no task_start, responses, task_end)
    assert len(b.events) == 4
    assert b.events[:, 0].tolist() == stim_s  # exact EEG marker samples, not TSV rounded samples
    assert set(b.event_id.keys()) == {"congruent", "incongruent"}
    assert b.metadata is not None and len(b.metadata) == 4
    assert b.metadata["condition"].tolist() == ["congruent", "incongruent", "congruent", "incongruent"]
    assert b.metadata["condition_label"].tolist() == ["congruent", "incongruent", "congruent", "incongruent"]
    assert b.metadata["outcome_type"].tolist() == [
        "response_correct", "response_correct", "response_incorrect", "response_correct"
    ]
    assert b.metadata["accuracy"].tolist() == ["correct", "correct", "incorrect", "correct"]
    assert b.metadata["rt_ms"].iloc[0] == pytest.approx(450.0)
    assert b.metadata["rt_ms"].iloc[1] == pytest.approx(600.0)
    assert np.isnan(b.metadata["rt_ms"].iloc[2])
    assert np.isnan(b.metadata["response_time"].iloc[2])
    assert b.metadata["response_time"].iloc[3] == pytest.approx(0.55)
    # Condition -> MNE event code mapping is consistent with events[:, 2]
    for cond, code in b.event_id.items():
        rows = b.metadata.index[b.metadata["condition_label"] == cond].tolist()
        assert b.events[rows, 2].tolist() == [code] * len(rows)


def test_condition_column_without_annotations_uses_tsv_plus_first_samp_and_signal_alignment(tmp_path):
    sfreq = 200.0
    # Raw with nonzero first_samp and NO annotations
    sf = sfreq
    n_samp = 4000
    info = mne.create_info(["Fz", "Cz"], sf, ["eeg", "eeg"])
    data = np.zeros((2, n_samp))
    raw = mne.io.RawArray(data, info, first_samp=5000, verbose=False)
    # Plant peaks in DATA array indices (data index = event_sample - first_samp)
    data_indices = [1000, 2000, 3000]
    for di in data_indices:
        raw._data[:, di] = 80e-6
    tsv_df = pd.DataFrame({
        "onset": [d / sf for d in data_indices],
        "trial_type": ["stimulus_onset"] * 3,
        "condition": ["a", "b", "a"],
        "trigger_code": [51, 51, 51],
    })
    tsv = tmp_path / "events.tsv"
    tsv_df.to_csv(tsv, sep="\t", index=False)

    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="condition",
        stimulus_event_types=["stimulus_onset"],
    )
    assert b.events[:, 0].tolist() == [raw.first_samp + d for d in data_indices]
    ep = mne.Epochs(raw, b.events, event_id=b.event_id, tmin=-0.05, tmax=0.05,
                    baseline=None, preload=True, reject=None, verbose=False)
    assert len(ep) == 3
    zero_idx = int(np.argmin(np.abs(ep.times - 0.0)))
    assert np.all(ep.get_data()[:, :, zero_idx] > 50e-6)


def test_alignment_mismatch_marker_sequence_and_drift_raise_loudly(tmp_path):
    sfreq = 200.0
    stim_s = [2000, 4000, 7000]
    df = _pont_like_tsv(sfreq, stim_s, ["a", "b", "a"])
    tsv = tmp_path / "events.tsv"
    df.to_csv(tsv, sep="\t", index=False)

    # Missing one stimulus marker in raw annotations -> marker code sequence != TSV stimulus codes
    raw_missing = _make_raw(sfreq, 30000, [100, 2000, 2060, 7000, 7060], [80, 81, 82, 81, 82])
    with pytest.raises(ValueError, match="sequence|mismatch"):
        build_run_events_and_metadata(
            raw_missing, events_tsv=tsv, condition_column="condition",
            stimulus_event_types=["stimulus_onset"],
        )

    # All 3 stimulus markers present, but 2nd shifted by 160 samples (0.8s) -> outside tolerance
    raw_shifted = _make_raw(
        sfreq, 30000,
        [100, 2000, 2060, 4160, 4220, 7000, 7060, 11000],
        [80, 81, 82, 81, 82, 81, 82, 0],
    )
    with pytest.raises(ValueError, match="tolerance|offset"):
        build_run_events_and_metadata(
            raw_shifted, events_tsv=tsv, condition_column="condition",
            stimulus_event_types=["stimulus_onset"],
        )

    # NaN condition on a stimulus row -> loud error, never silent drop
    df_nan = df.copy()
    df_nan.loc[df_nan["trial_type"] == "stimulus_onset", "condition"] = ["a", np.nan, "a"]
    tsv_nan = tmp_path / "events_nan.tsv"
    df_nan.to_csv(tsv_nan, sep="\t", index=False)
    raw_ok = _make_raw(sfreq, 30000, [2000, 4000, 7000], [81, 81, 81])
    with pytest.raises(ValueError, match="condition"):
        build_run_events_and_metadata(
            raw_ok, events_tsv=tsv_nan, condition_column="condition",
            stimulus_event_types=["stimulus_onset"],
        )


def test_condition_column_missing_tsv_or_missing_filter_column_raises(tmp_path):
    raw = _make_raw(200.0, 4000, [2000], [81])
    with pytest.raises(FileNotFoundError):
        build_run_events_and_metadata(
            raw, events_tsv=tmp_path / "does_not_exist.tsv",
            condition_column="condition", stimulus_event_types=["stimulus_onset"],
        )
    tsv = tmp_path / "e.tsv"
    _pont_like_tsv(200.0, [2000], ["a"]).to_csv(tsv, sep="\t", index=False)
    with pytest.raises(ValueError, match="tsv_filter_col"):
        build_run_events_and_metadata(
            raw, events_tsv=tsv, condition_column="condition",
            stimulus_event_types=["stimulus_onset"],
            tsv_filter_col="nonexistent_phase_col", tsv_filter_val="main",
        )


def test_combine_run_bundles_canonicalizes_event_ids_and_concatenates_metadata(tmp_path):
    sfreq = 200.0
    df1 = _pont_like_tsv(sfreq, [2000, 4000], ["congruent", "incongruent"])
    df2 = _pont_like_tsv(sfreq, [2000, 4000], ["incongruent", "congruent"])
    p1, p2 = tmp_path / "r1.tsv", tmp_path / "r2.tsv"
    df1.to_csv(p1, sep="\t", index=False)
    df2.to_csv(p2, sep="\t", index=False)
    r1 = _make_raw(sfreq, 20000, [2000, 2060, 4000, 4060], [81, 82, 81, 82])
    r2 = _make_raw(sfreq, 20000, [2000, 2060, 4000, 4060], [81, 82, 81, 82])
    b1 = build_run_events_and_metadata(r1, events_tsv=p1, condition_column="condition",
                                       stimulus_event_types=["stimulus_onset"])
    b2 = build_run_events_and_metadata(r2, events_tsv=p2, condition_column="condition",
                                       stimulus_event_types=["stimulus_onset"])
    events_lists, merged_eid, m_md = combine_run_bundles([b1, b2])
    assert set(merged_eid.keys()) == {"congruent", "incongruent"}
    assert len(events_lists) == 2 and all(len(e) == 2 for e in events_lists)
    assert m_md is not None and len(m_md) == 4
    # Codes in each run's remapped events[:,2] must match merged_event_id for its metadata rows
    for ev_l, start in zip(events_lists, [0, 2]):
        for row_off in range(2):
            cond = m_md.iloc[start + row_off]["condition_label"]
            assert ev_l[row_off, 2] == merged_eid[cond]

    # Mixed metadata presence across runs must fail loudly rather than misalign rows
    with pytest.raises(ValueError, match="metadata"):
        combine_run_bundles([b1, b1.__class__(**{**b1.__dict__, "metadata": None})])


# ---------------------------------------------------------------------------
# Integration tests for epochs_command (cli/epochs.py)
# ---------------------------------------------------------------------------

def _plant_bump(raw: mne.io.BaseRaw, data_sample: int, amp_uv: float, width: int = 3):
    sf = raw.info["sfreq"]
    half = int(width * sf / 100.0) + 2
    idx = np.arange(data_sample - half, data_sample + half + 1)
    profile = np.exp(-0.5 * ((idx - data_sample) / (width * sf / 100.0 / 2.0)) ** 2)
    for ch in range(min(3, raw._data.shape[0])):
        raw._data[ch, idx] += (amp_uv * 1e-6) * profile


def _write_run_fixture(
    project: Path,
    subject: str,
    session: str,
    task_label: str,
    run_dir_name: str,
    sfreq: float,
    n_seconds: float,
    stim_samples: list[int],
    conditions: list[str],
    bump_uv: float,
    with_fif: bool = True,
    add_stim_annotations: bool = True,
    bad_annot_sample: int | None = None,
    bids_root: Path | None = None,
    seed: int = 0,
):
    project = Path(project)
    run_num = run_dir_name.replace("run-", "")
    pre_dir = project / "derivatives" / "preprocessing" / "p1" / f"sub-{subject}" / f"ses-{session}" / f"task-{task_label}" / run_dir_name
    pre_dir.mkdir(parents=True, exist_ok=True)
    n_samples = int(n_seconds * sfreq)
    marker_s = [100] + stim_samples + [int(n_samples - 100)]
    marker_c = [80] + [81] * len(stim_samples) + [0]
    raw = _make_raw(sfreq, n_samples, marker_s if add_stim_annotations else [], marker_c if add_stim_annotations else [], seed=seed, n_ch=3)
    for s in stim_samples:
        if 0 <= s < n_samples:
            _plant_bump(raw, s, bump_uv)
    if bad_annot_sample is not None:
        raw.set_annotations(
            mne.Annotations([bad_annot_sample / sfreq], [0.4], ["BAD_blink"]), verbose=False
        )
    if with_fif:
        raw.save(pre_dir / f"sub-{subject}_ses-{session}_task-{task_label}_run-{run_num}_preprocessed_raw.fif", overwrite=True, verbose=False)

    br = bids_root if bids_root is not None else (project / "bids")
    eeg_dir = br / f"sub-{subject}" / f"ses-{session}" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    df = _pont_like_tsv(sfreq, stim_samples, conditions)
    df.to_csv(eeg_dir / f"sub-{subject}_ses-{session}_task-{task_label}_run-{run_num}_events.tsv", sep="\t", index=False)
    # Shift task_end onset within run duration so TSV looks realistic
    return raw


def _write_configs(tmp_path, task_overrides=None, epochs_overrides=None, task_name="flanker"):
    task_cfg = {
        "task_name": task_name,
        "description": "PONT-like test task",
        "task_type": "event-related",
        "tmin": -0.1,
        "tmax": 0.3,
        "baseline": [-0.1, 0.0],
        "condition_column": "condition",
        "stimulus_event_types": ["stimulus_onset"],
        "conditions": [
            {"name": "congruent", "event_codes": ["congruent"]},
            {"name": "incongruent", "event_codes": ["incongruent"]},
            {"name": "neutral", "event_codes": ["neutral"]},
        ],
        "reject": None,
    }
    if task_overrides:
        task_cfg.update(task_overrides)
    task_path = tmp_path / f"task_{task_name}_custom.yaml"
    task_path.write_text(yaml.safe_dump(task_cfg), encoding="utf-8")

    epochs_cfg = {
        "stage": "epochs",
        "variant": "test",
        "depends_on": {"preprocessing": "p1", "task": task_name},
        "tmin": -0.1,
        "tmax": 0.3,
        "baseline": [-0.1, 0.0],
        "rejection": {"strategy": "none", "reject": None, "reject_by_annotation": False},
    }
    if epochs_overrides:
        epochs_cfg.update(epochs_overrides)
    epochs_path = tmp_path / f"epochs_{task_name}.yaml"
    epochs_path.write_text(yaml.safe_dump(epochs_cfg), encoding="utf-8")
    return task_path, epochs_path


def _args(project, config, task_cfg, **kw):
    d = dict(
        project=project, config=config, preprocessing=None, task=None,
        subjects=["S01"], sessions=["01"], runs=None,
        task_config=task_cfg, bids_root=None,
    )
    d.update(kw)
    return SimpleNamespace(**d)


def test_epochs_cli_multirun_offsets_skipped_run_and_metadata_even_when_annotations_match(tmp_path):
    from eegcpm.cli.epochs import epochs_command

    sfreq = 200.0
    # run-01 present (3 stimuli, positive bumps); run-02 dir exists WITHOUT preprocessed FIF
    # (and has a TSV with completely different onsets that must NEVER be used);
    # run-03 present (4 stimuli, negative bumps).
    _write_run_fixture(tmp_path, "S01", "01", "flanker", "run-01", sfreq, 60.0,
                       [2000, 5000, 8000], ["congruent", "incongruent", "congruent"],
                       bump_uv=100.0, seed=1)
    _write_run_fixture(tmp_path, "S01", "01", "flanker", "run-02", sfreq, 50.0,
                       [1500, 6000], ["neutral", "neutral"],
                       bump_uv=-200.0, with_fif=False, seed=2)
    _write_run_fixture(tmp_path, "S01", "01", "flanker", "run-03", sfreq, 80.0,
                       [3000, 6000, 9000, 12000], ["neutral", "incongruent", "neutral", "incongruent"],
                       bump_uv=-100.0, seed=3)
    task_cfg, ep_cfg = _write_configs(tmp_path)
    rc = epochs_command(_args(tmp_path, ep_cfg, task_cfg))
    assert rc == 0

    epo_dir = tmp_path / "derivatives" / "epochs" / "p1" / "flanker" / "sub-S01" / "ses-01"
    ep = mne.read_epochs(epo_dir / "S01_epo.fif", preload=True, verbose=False)
    assert len(ep) == 7
    assert ep.metadata is not None
    # Runs included in sorted numeric order: run-01 then run-03 (skipped run-02 absent)
    assert ep.metadata["source_run"].tolist() == ["run-01"] * 3 + ["run-03"] * 4
    assert ep.metadata["condition"].tolist() == (
        ["congruent", "incongruent", "congruent"]
        + ["neutral", "incongruent", "neutral", "incongruent"]
    )
    # Peaks at t=0 must match run-01 (+100 uV) vs run-03 (-100 uV) bumps exactly:
    # proves run-03 events were shifted by run-01's sample length (not 0, not run-02's length).
    zero_idx = int(np.argmin(np.abs(ep.times - 0.0)))
    # Compare each epoch's value nearest t=0 against mean baseline amplitude
    center_vals = ep.get_data(picks=["Fz", "Cz"])[:, :, zero_idx]
    assert np.all(center_vals[:3] > 50e-6), f"run-01 epochs misaligned: {center_vals[:3]}"
    assert np.all(center_vals[3:] < -50e-6), f"run-03 epochs misaligned: {center_vals[3:]}"

    # Metadata CSV on disk has same row count as saved epochs
    md_csv = pd.read_csv(epo_dir / "S01_epochs_metadata.csv")
    assert len(md_csv) == len(ep)
    assert "rt_ms" in md_csv.columns and "outcome_type" in md_csv.columns
    assert np.allclose(md_csv["rt_ms"].to_numpy(), md_csv["response_time"].to_numpy() * 1000.0)


def test_epochs_cli_runs_filter_normalizes_zero_padding(tmp_path):
    from eegcpm.cli.epochs import epochs_command

    sfreq = 200.0
    for r in ("01", "02", "03"):
        _write_run_fixture(tmp_path, "S01", "01", "flanker", f"run-{r}", sfreq, 40.0,
                           [4000, 6000], ["congruent", "incongruent"], bump_uv=80.0, seed=int(r))
    task_cfg, ep_cfg = _write_configs(tmp_path)
    for sel in (["3"], ["03"]):
        rc = epochs_command(_args(tmp_path, ep_cfg, task_cfg, runs=sel))
        assert rc == 0
        ep = mne.read_epochs(tmp_path / "derivatives/epochs/p1/flanker/sub-S01/ses-01/S01_epo.fif", preload=False, verbose=False)
        assert ep.metadata["source_run"].tolist() == ["run-03", "run-03"]


def test_epochs_cli_cache_mode_attaches_eeg_metrics_and_bad_annot_overlap(tmp_path):
    from eegcpm.cli.epochs import epochs_command

    sfreq = 200.0
    # Single run with BAD_blink annotation overlapping 2nd stimulus (sample 5000, duration 0.4s -> 5.0-5.4s)
    _write_run_fixture(tmp_path, "S01", "01", "flanker", "run-01", sfreq, 40.0,
                       [2000, 5000, 7000], ["congruent", "incongruent", "congruent"],
                       bump_uv=100.0, bad_annot_sample=5050, seed=5)
    task_cfg, ep_cfg = _write_configs(
        tmp_path,
        epochs_overrides={"compute_eeg_metrics": True},
    )
    rc = epochs_command(_args(tmp_path, ep_cfg, task_cfg))
    assert rc == 0
    ep = mne.read_epochs(tmp_path / "derivatives/epochs/p1/flanker/sub-S01/ses-01/S01_epo.fif", preload=True, verbose=False)
    # reject_by_annotation=False in cache mode keeps all 3 epochs including BAD-overlapping one
    assert len(ep) == 3
    assert "ptp_max_uv" in ep.metadata.columns
    assert "bad_annot_overlap" in ep.metadata.columns
    assert ep.metadata["bad_annot_overlap"].tolist() == [False, True, False]


def test_epochs_cli_legacy_no_annotations_no_stim_falls_back_to_tsv_and_no_hidden_phase_filter(tmp_path):
    from eegcpm.cli.epochs import epochs_command

    sfreq = 200.0
    # Build legacy run without annotations and without stim channel
    pre_dir = tmp_path / "derivatives/preprocessing/p1/sub-S01/ses-01/task-legacytask/run-01"
    pre_dir.mkdir(parents=True)
    raw = _make_raw(sfreq, 12000, [], [], seed=9)
    for s in [2000, 4000, 8000]:
        _plant_bump(raw, s, 100.0)
    raw.save(pre_dir / "sub-S01_ses-01_task-legacytask_run-01_preprocessed_raw.fif", overwrite=True, verbose=False)

    eeg_dir = tmp_path / "bids/sub-S01/ses-01/eeg"
    eeg_dir.mkdir(parents=True)
    df = pd.DataFrame({
        "onset": [10.0, 20.0, 40.0],
        "trial_type": ["stimulus_onset", "stimulus_onset", "stimulus_onset"],
        "phase": ["main", "practice", "main"],  # 'practice' must NOT be silently dropped
        "value": [5, 5, 5],
    })
    df.to_csv(eeg_dir / "sub-S01_ses-01_task-legacytask_run-01_events.tsv", sep="\t", index=False)

    task_cfg, ep_cfg = _write_configs(
        tmp_path,
        task_overrides={
            "task_name": "legacytask",
            "condition_column": None,
            "stimulus_event_types": None,
            "conditions": [{"name": "stimulus_onset", "event_codes": ["stimulus_onset"]}],
        },
        task_name="legacytask",
    )
    rc = epochs_command(_args(tmp_path, ep_cfg, task_cfg, preprocessing="p1", task="legacytask"))
    assert rc == 0
    ep = mne.read_epochs(tmp_path / "derivatives/epochs/p1/legacytask/sub-S01/ses-01/S01_epo.fif", preload=True, verbose=False)
    assert len(ep) == 3  # all 3 kept -> hardcoded phase=='main' filter removed
    assert ep.metadata is not None and list(ep.metadata["phase"]) == ["main", "practice", "main"]
    zero_idx = int(np.argmin(np.abs(ep.times - 0.0)))
    assert np.all(ep.get_data(picks=["Fz"])[:, 0, zero_idx] > 50e-6)


def test_epochs_cli_explicit_bids_root_and_yaml_task_config_path(tmp_path):
    from eegcpm.cli.epochs import epochs_command

    external_bids = tmp_path / "external_bids"
    # Preprocessed FIF under project tmp_path/proj; BIDS under external_bids
    project = tmp_path / "proj"
    _write_run_fixture(project, "S01", "01", "flanker", "run-01", 200.0, 40.0,
                       [3000, 6000], ["congruent", "incongruent"], bump_uv=80.0,
                       bids_root=external_bids, seed=11)
    task_cfg, ep_cfg = _write_configs(tmp_path)
    cfg_dict = yaml.safe_load(ep_cfg.read_text())
    cfg_dict["task_config"] = str(task_cfg)
    cfg_dict["bids_root"] = str(external_bids)
    ep_cfg.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    rc = epochs_command(_args(project, ep_cfg, None, bids_root=None))
    assert rc == 0
    ep = mne.read_epochs(project / "derivatives/epochs/p1/flanker/sub-S01/ses-01/S01_epo.fif", preload=False, verbose=False)
    assert len(ep) == 2 and ep.metadata is not None



def test_outcome_event_types_excludes_premature_iti_taps(tmp_path):
    """gemCpt: premature_response ITI taps share trial_num with stimuli and must
    never be picked as the trial outcome when outcome_event_types is explicit."""
    sfreq = 200.0
    # Trial 1: premature tap at +0.15s after stim, real response_hit at +0.50s.
    # Trial 2: premature tap at +0.12s after nogo stim, correct_rejection later (no RT).
    markers_s = [100, 2000, 2030, 2100, 6000, 6024, 6100]
    markers_c = [18, 51, 57, 53, 52, 57, 55]
    raw = _make_raw(sfreq, 40000, markers_s, markers_c)
    rows = [
        {"onset": 100 / sfreq, "trial_type": "task_start", "trigger_code": 18, "condition": np.nan, "trial_num": np.nan, "response_time": np.nan, "accuracy": np.nan},
        {"onset": 2000 / sfreq, "trial_type": "stimulus_onset_go", "trigger_code": 51, "condition": "go", "trial_num": 1, "response_time": np.nan, "accuracy": np.nan},
        {"onset": 2030 / sfreq, "trial_type": "premature_response", "trigger_code": 57, "condition": "go", "trial_num": 1, "response_time": 0.15, "accuracy": "incorrect"},
        {"onset": 2100 / sfreq, "trial_type": "response_hit", "trigger_code": 53, "condition": "go", "trial_num": 1, "response_time": 0.5, "accuracy": "correct"},
        {"onset": 6000 / sfreq, "trial_type": "stimulus_onset_nogo", "trigger_code": 52, "condition": "nogo", "trial_num": 2, "response_time": np.nan, "accuracy": np.nan},
        {"onset": 6024 / sfreq, "trial_type": "premature_response", "trigger_code": 57, "condition": "nogo", "trial_num": 2, "response_time": 0.12, "accuracy": "incorrect"},
        {"onset": 6100 / sfreq, "trial_type": "correct_rejection", "trigger_code": 55, "condition": "nogo", "trial_num": 2, "response_time": np.nan, "accuracy": np.nan},
    ]
    tsv = tmp_path / "gem.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)

    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="condition",
        stimulus_event_types=["stimulus_onset_go", "stimulus_onset_nogo"],
        outcome_event_types=["response_hit", "response_miss", "correct_rejection", "false_alarm"],
    )
    assert b.metadata["outcome_type"].tolist() == ["response_hit", "correct_rejection"]
    assert b.metadata["rt_ms"].iloc[0] == pytest.approx(500.0)
    assert np.isnan(b.metadata["rt_ms"].iloc[1])
    assert b.metadata["is_correct"].tolist() == [1.0, 1.0]


def test_sst_stop_signal_locked_condition_from_outcome_type(tmp_path):
    """SST: lock to stop_signal_onset (code 52) and label conditions by trial outcome
    ('stop_success' vs 'stop_failed') via condition_column='outcome_type'."""
    sfreq = 200.0
    # Two stop trials: arrow at 4000 (code 51), stop signal at 4043 (code 52), outcome later
    m_s = [100, 4000, 4043, 4400, 8000, 8080, 8300, 12000]
    m_c = [50, 51, 52, 56, 51, 52, 57, 58]
    raw = _make_raw(sfreq, 40000, m_s, m_c)
    rows = [
        {"onset": 0.5, "trial_type": "task_start", "trigger_code": 50, "condition": np.nan, "trial_num": np.nan, "response_time": np.nan},
        {"onset": 20.0, "trial_type": "stimulus_onset", "trigger_code": 51, "condition": "stop", "trial_num": 4, "response_time": np.nan},
        {"onset": 20.215, "trial_type": "stop_signal_onset", "trigger_code": 52, "condition": "stop", "trial_num": 4, "response_time": np.nan},
        {"onset": 22.0, "trial_type": "stop_success", "trigger_code": 56, "condition": "stop", "trial_num": 4, "response_time": np.nan},
        {"onset": 40.0, "trial_type": "stimulus_onset", "trigger_code": 51, "condition": "stop", "trial_num": 5, "response_time": np.nan},
        {"onset": 40.4, "trial_type": "stop_signal_onset", "trigger_code": 52, "condition": "stop", "trial_num": 5, "response_time": np.nan},
        {"onset": 41.5, "trial_type": "stop_failed", "trigger_code": 57, "condition": "stop", "trial_num": 5, "response_time": 0.43},
        {"onset": 60.0, "trial_type": "task_end", "trigger_code": 58, "condition": np.nan, "trial_num": np.nan, "response_time": np.nan},
    ]
    tsv = tmp_path / "sst.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)

    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="outcome_type",
        stimulus_event_types=["stop_signal_onset"],
        outcome_event_types=["stop_success", "stop_failed"],
    )
    assert b.events[:, 0].tolist() == [4043, 8080]  # exact stop-signal marker samples
    assert b.metadata["condition_label"].tolist() == ["stop_success", "stop_failed"]
    assert set(b.event_id.keys()) == {"stop_success", "stop_failed"}
    assert b.metadata["is_correct"].tolist() == [1.0, 0.0]


def test_condition_value_map_for_swm_trigger_codes(tmp_path):
    sfreq = 200.0
    m_s = [100, 2000, 4000, 7000, 11000]
    m_c = [130, 135, 136, 137, 131]
    raw = _make_raw(sfreq, 30000, m_s, m_c)
    rows = [
        {"onset": 0.5, "trial_type": "task_start", "trigger_code": 130, "condition": np.nan, "trial_num": np.nan},
        {"onset": 10.0, "trial_type": "door_tap", "trigger_code": 135, "condition": np.nan, "trial_num": 1},
        {"onset": 20.0, "trial_type": "door_tap", "trigger_code": 136, "condition": np.nan, "trial_num": 1},
        {"onset": 35.0, "trial_type": "door_tap", "trigger_code": 137, "condition": np.nan, "trial_num": 1},
        {"onset": 55.0, "trial_type": "task_end", "trigger_code": 131, "condition": np.nan, "trial_num": np.nan},
    ]
    tsv = tmp_path / "swm.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)

    b = build_run_events_and_metadata(
        raw, events_tsv=tsv, condition_column="trigger_code",
        stimulus_event_types=["door_tap"],
        condition_value_map={"135": "empty_open", "136": "star_found", "137": "between_search_error"},
    )
    assert b.metadata["condition_label"].tolist() == ["empty_open", "star_found", "between_search_error"]
    assert set(b.event_id.keys()) == {"empty_open", "star_found", "between_search_error"}


def test_legacy_marker_path_annotations_semantic_and_numeric_codes(tmp_path):
    """Reviewer major coverage gap: legacy annotation marker path (no TSV needed)."""
    sfreq = 200.0
    # Annotations with semantic descriptions 'target' and 'distractor' (plus '/' style codes)
    raw = _make_raw(sfreq, 30000, [1000, 2000, 3000, 4000, 5000], [11, 22, 11, 22, 11])
    raw.set_annotations(
        mne.Annotations(
            np.array([1000, 2000, 3000, 4000, 5000]) / sfreq, [0.002]*5,
            ["target", "distractor", "target", "distractor", "target"],
        ), verbose=False,
    )
    b = build_run_events_and_metadata(
        raw, events_tsv=None, event_codes_to_epoch=["target"],
        condition_column=None, stimulus_event_types=None,
    )
    assert b.metadata is None and b.source == "annotations"
    assert len(b.events) == 3 and b.events[:, 0].tolist() == [1000, 3000, 5000]
    assert list(b.event_id.keys()) == ["target"]
    assert set(b.events[:, 2].tolist()) == {b.event_id["target"]}
    assert b.source_tsv is None

    # Numeric code request matches 'Stimulus/81' via extract_numeric_trigger_code
    raw2 = _make_raw(sfreq, 30000, [2000, 4000, 6000], [81, 82, 81])
    b2 = build_run_events_and_metadata(
        raw2, events_tsv=None, event_codes_to_epoch=[81],
        condition_column=None, stimulus_event_types=None,
    )
    assert b2.events[:, 0].tolist() == [2000, 6000]
    assert len(b2.event_id) == 1

    # Requested codes absent -> clear ValueError naming requested & available codes
    with pytest.raises(ValueError, match="No events matched.*discover-events"):
        build_run_events_and_metadata(
            raw2, events_tsv=None, event_codes_to_epoch=["nonexistent_semantic"],
            condition_column=None, stimulus_event_types=None,
        )


def test_legacy_marker_path_stim_channel_numeric_codes(tmp_path):
    """Reviewer major coverage gap: legacy stim-channel marker path."""
    sfreq = 200.0
    n = 30000
    data = np.zeros((3, n), dtype=float)
    stim_data = np.zeros(n, dtype=float)
    # Pulses of code 1 at samples 2000, 6000 and code 2 at 4000, 8000 (onset transitions)
    for s in (2000, 6000):
        stim_data[s:s + 5] = 1.0
    for s in (4000, 8000):
        stim_data[s:s + 5] = 2.0
    info = mne.create_info(["Fz", "Cz", "STI014"], sfreq, ["eeg", "eeg", "stim"])
    raw = mne.io.RawArray(np.vstack([data[:2], stim_data[None, :]]), info, verbose=False)
    ev_expected = mne.find_events(raw, verbose=False)

    b = build_run_events_and_metadata(
        raw, events_tsv=None, event_codes_to_epoch=[2],
        condition_column=None, stimulus_event_types=None,
    )
    assert b.metadata is None and b.source == "stim_channel"
    assert set(b.events[:, 2].tolist()) == {2}
    assert len(b.events) == 2
    assert b.event_id == {"2": 2}
    # Exact sample positions match mne.find_events code-2 rows
    expected_samp = ev_expected[ev_expected[:, 2] == 2, 0].tolist()
    assert b.events[:, 0].tolist() == expected_samp


def test_epochs_cli_nonexistent_absolute_bids_root_raises(tmp_path):
    from eegcpm.cli.epochs import epochs_command

    sfreq = 200.0
    _write_run_fixture(tmp_path, "S01", "01", "flanker", "run-01", sfreq, 40.0,
                       [3000, 6000], ["congruent", "incongruent"], bump_uv=80.0, seed=21)
    task_cfg, ep_cfg = _write_configs(tmp_path)
    with pytest.raises(FileNotFoundError, match="BIDS root directory does not exist"):
        epochs_command(_args(tmp_path, ep_cfg, task_cfg, bids_root=tmp_path / "does_not_exist_bids"))
