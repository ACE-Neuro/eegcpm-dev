"""Regression tests for BIDS run discovery and event-mapping defects.

Covers PONT / multi-session BIDS failures that were previously masked by fallback
branches or untested helper paths.
"""

from pathlib import Path

import mne
import pytest

from eegcpm.data.bids_utils import find_eeg_run_files, find_subject_runs
from eegcpm.data.event_mapping import (
    find_events_tsv,
    get_event_mapping_for_run,
    load_event_mapping_from_bids,
    load_events_from_bids_tsv,
)
from eegcpm.data.loaders import load_raw


class TestFindEegRunFilesPrefixes:
    def test_no_double_ses_prefix_globbed(self, tmp_path, monkeypatch):
        subj_dir = tmp_path / "sub-001"
        (subj_dir / "ses-01" / "eeg").mkdir(parents=True)
        (subj_dir / "ses-02" / "eeg").mkdir(parents=True)
        f1 = subj_dir / "ses-01" / "eeg" / "sub-001_ses-01_task-rest_eeg.vhdr"
        f2 = subj_dir / "ses-02" / "eeg" / "sub-001_ses-02_task-rest_run-01_eeg.vhdr"
        f1.touch()
        f2.touch()

        seen_patterns = []
        orig_glob = Path.glob

        def spy_glob(self, pattern, *args, **kwargs):
            seen_patterns.append(pattern)
            return orig_glob(self, pattern, *args, **kwargs)

        monkeypatch.setattr(Path, "glob", spy_glob)
        res = find_eeg_run_files(subj_dir, "001", "rest")
        assert res is not None
        assert set(res["files"]) == {f1, f2}
        assert not any("ses-ses-" in p for p in seen_patterns), (
            f"Double ses- prefix in glob patterns: {[p for p in seen_patterns if 'ses-ses-' in p]}"
        )

    def test_run_files_preferred_over_runless_in_session_and_sessionless(self, tmp_path):
        # Session directory with both run-less single file and run-* files -> runs win
        ses_eeg = tmp_path / "s1" / "sub-001" / "ses-01" / "eeg"
        ses_eeg.mkdir(parents=True)
        (ses_eeg / "sub-001_ses-01_task-rest_eeg.vhdr").touch()
        r1 = ses_eeg / "sub-001_ses-01_task-rest_run-01_eeg.vhdr"
        r2 = ses_eeg / "sub-001_ses-01_task-rest_run-02_eeg.vhdr"
        r1.touch()
        r2.touch()
        res_s = find_eeg_run_files(tmp_path / "s1" / "sub-001", "001", "rest")
        assert res_s is not None and res_s["files"] == [r1, r2]

        # Sessionless directory with both -> runs win as well
        no_ses_eeg = tmp_path / "s2" / "sub-001" / "eeg"
        no_ses_eeg.mkdir(parents=True)
        (no_ses_eeg / "sub-001_task-rest_eeg.vhdr").touch()
        nr1 = no_ses_eeg / "sub-001_task-rest_run-01_eeg.vhdr"
        nr2 = no_ses_eeg / "sub-001_task-rest_run-02_eeg.vhdr"
        nr1.touch()
        nr2.touch()
        res_n = find_eeg_run_files(tmp_path / "s2" / "sub-001", "001", "rest")
        assert res_n is not None and res_n["files"] == [nr1, nr2]


class TestFindSubjectRuns:
    def test_missing_files_returns_empty_list_not_attributeerror(self, tmp_path):
        subj_dir = tmp_path / "sub-001"
        subj_dir.mkdir()
        out = find_subject_runs(tmp_path, "001", "rest")
        assert out == []

    def test_session_filter_and_sub_prefix_subject_id(self, tmp_path):
        for ses in ("01", "02"):
            eeg_dir = tmp_path / "sub-001" / f"ses-{ses}" / "eeg"
            eeg_dir.mkdir(parents=True)
            (eeg_dir / f"sub-001_ses-{ses}_task-rest_run-01_eeg.fif").touch()
            (eeg_dir / f"sub-001_ses-{ses}_task-rest_run-02_eeg.fif").touch()

        out = find_subject_runs(tmp_path, "sub-001", "rest", session="02")
        assert len(out) == 2
        assert all(r.session == "02" for r in out)
        assert {r.run for r in out} == {"01", "02"}
        assert all(r.path.parent.parent.name == "ses-02" for r in out)

    def test_sessionless_files_kept_when_default_session_01_passed(self, tmp_path):
        # Session-less BIDS layout (used by RunProcessor which passes session='01' default)
        eeg_dir = tmp_path / "sub-001" / "eeg"
        eeg_dir.mkdir(parents=True)
        (eeg_dir / "sub-001_task-rest_run-01_eeg.fif").touch()
        (eeg_dir / "sub-001_task-rest_run-02_eeg.fif").touch()

        out = find_subject_runs(tmp_path, "001", "rest", session="01")
        assert len(out) == 2
        assert all(r.path.parent.name == "eeg" and "ses-" not in r.path.parent.parent.name for r in out)


class TestLoadRawFormats:
    def test_cdt_uses_read_raw_curry(self, tmp_path, monkeypatch):
        cdt = tmp_path / "recording.cdt"
        cdt.touch()
        sentinel = object()
        calls = []

        def fake_curry(path, preload=True, verbose=False, **kw):
            calls.append((Path(path), preload, verbose))
            return sentinel

        monkeypatch.setattr(mne.io, "read_raw_curry", fake_curry, raising=True)
        out = load_raw(cdt, preload=False, verbose=False)
        assert out is sentinel
        assert len(calls) == 1
        assert calls[0][1] is False

    def test_cdt_uppercase_suffix(self, tmp_path, monkeypatch):
        cdt = tmp_path / "recording.CDT"
        cdt.touch()
        sentinel = object()
        monkeypatch.setattr(mne.io, "read_raw_curry", lambda *a, **k: sentinel, raising=True)
        assert load_raw(cdt) is sentinel


class TestLoadEventMapping:
    def test_trigger_code_fallback_without_value_column(self, tmp_path):
        tsv = tmp_path / "events.tsv"
        tsv.write_text(
            "onset\tduration\ttrial_type\ttrigger_code\tcondition\n"
            "1.0\t0.0\tstimulus_onset\t81\tcongruent\n"
            "1.5\t0.0\tstimulus_onset\t81\tincongruent\n"
            "2.0\t0.0\tresponse_correct\t82\tcongruent\n"
            "3.0\t0.0\ttask_start\tn/a\tn/a\n",
            encoding="utf-8",
        )
        mapping = load_event_mapping_from_bids(tsv)
        # Consistent duplicates for stimulus_onset deduplicate; n/a skipped safely
        assert mapping == {"stimulus_onset": "81", "response_correct": "82"}

    def test_value_column_with_nan_and_non_integer_values(self, tmp_path):
        tsv = tmp_path / "events.tsv"
        tsv.write_text(
            "onset\tduration\ttrial_type\tvalue\n"
            "1.0\t0.0\ttarget\t1.0\n"
            "2.0\t0.0\tnontarget\tn/a\n"
            "3.0\t0.0\tgo_cond\tgo\n",
            encoding="utf-8",
        )
        mapping = load_event_mapping_from_bids(tsv)
        assert mapping == {"target": "1", "go_cond": "go"}

    def test_conflicting_duplicate_trial_type_fails_loud_or_first(self, tmp_path):
        tsv = tmp_path / "events.tsv"
        tsv.write_text(
            "onset\tduration\ttrial_type\tvalue\n"
            "1.0\t0.0\ttarget\t1\n"
            "2.0\t0.0\ttarget\t2\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="target"):
            load_event_mapping_from_bids(tsv)
        # Optional explicit policy for callers that accept first-match
        assert load_event_mapping_from_bids(tsv, on_conflict="first") == {"target": "1"}
        with pytest.raises(ValueError, match="on_conflict"):
            load_event_mapping_from_bids(tsv, on_conflict="bogus")

    def test_all_na_value_column_falls_back_to_trigger_code(self, tmp_path):
        tsv = tmp_path / "events.tsv"
        tsv.write_text(
            "onset\ttrial_type\tvalue\ttrigger_code\n"
            "1.0\tstimulus_onset\tn/a\t81\n"
            "2.0\tresponse_correct\tn/a\t82\n",
            encoding="utf-8",
        )
        assert load_event_mapping_from_bids(tsv) == {
            "stimulus_onset": "81", "response_correct": "82"
        }


class TestLoadEventsFromBidsTsv:
    def test_float_onset_rounded_not_truncated(self, tmp_path):
        # 1.005 * 1000 is 1004.9999999999999 in IEEE754 -> int() gives 1004 (1 sample short)
        tsv = tmp_path / "events.tsv"
        tsv.write_text("onset\tduration\ttrial_type\n1.005\t0.0\ttarget\n", encoding="utf-8")
        events, _ = load_events_from_bids_tsv(tsv, sfreq=1000.0)
        assert events is not None
        assert events[0, 0] == 1005

    def test_directory_path_returns_none_not_isadirectoryerror(self, tmp_path):
        assert load_events_from_bids_tsv(tmp_path, sfreq=500.0) == (None, None)
        assert load_events_from_bids_tsv(Path("."), sfreq=500.0, return_metadata=True) == (None, None, None)

    def test_non_numeric_onset_strings_excluded_cleanly(self, tmp_path):
        tsv = tmp_path / "events.tsv"
        tsv.write_text(
            "onset\tduration\ttrial_type\n"
            "bad_str\t0.0\ttarget\n"
            "1.0\t0.0\ttarget\n"
            "2.0\t0.0\tnontarget\n",
            encoding="utf-8",
        )
        events, event_id = load_events_from_bids_tsv(tsv, sfreq=100.0, max_time=5.0)
        assert events is not None and events.shape == (2, 3)
        assert events[:, 0].tolist() == [100, 200]
        assert load_events_from_bids_tsv(tsv, sfreq=100.0, max_time=0.5) == (None, None)


class TestFindEventsTsvRunPadding:
    def test_run_1_finds_run_01_before_runless_fallback(self, tmp_path):
        eeg_dir = tmp_path / "sub-001" / "ses-01" / "eeg"
        eeg_dir.mkdir(parents=True)
        runless = eeg_dir / "sub-001_ses-01_task-flanker_events.tsv"
        run01 = eeg_dir / "sub-001_ses-01_task-flanker_run-01_events.tsv"
        runless.touch()
        run01.touch()

        assert find_events_tsv(tmp_path, "001", "01", "flanker", run="1") == run01
        assert find_events_tsv(tmp_path, "001", "01", "flanker", run="01") == run01
        assert find_events_tsv(tmp_path, "001", "01", "flanker", run="3") == runless

    def test_get_event_mapping_for_run_uses_padding_and_trigger_code(self, tmp_path):
        eeg_dir = tmp_path / "sub-001" / "ses-01" / "eeg"
        eeg_dir.mkdir(parents=True)
        tsv = eeg_dir / "sub-001_ses-01_task-flanker_run-01_events.tsv"
        tsv.write_text(
            "onset\ttrial_type\ttrigger_code\n1.0\tstimulus_onset\t81\n",
            encoding="utf-8",
        )
        mapping = get_event_mapping_for_run(tmp_path, "001", "01", "flanker", "1")
        assert mapping == {"stimulus_onset": "81"}

    def test_get_event_mapping_for_missing_returns_empty_dict(self, tmp_path):
        assert get_event_mapping_for_run(tmp_path, "001", "01", "flanker", "1") == {}
