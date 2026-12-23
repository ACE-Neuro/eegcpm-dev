"""Regression tests for `cli.preprocess._find_input_files` discovery paths.

HARNESS defect #5: hardcoded `ses-01` gate and debug prints.
"""

from pathlib import Path

from eegcpm.cli.preprocess import _find_input_files


def _touch_vhdr(d: Path, name: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.touch()
    return p


class TestPreprocessInputDiscovery:
    def test_ses02_only_subject_direct_bids_root(self, tmp_path):
        subj = tmp_path / "sub-001"
        f = _touch_vhdr(subj / "ses-02" / "eeg", "sub-001_ses-02_task-flanker_run-01_eeg.vhdr")
        # project_root IS the BIDS root; ses-01 does not exist
        res = _find_input_files(tmp_path, "001", "flanker")
        assert res["file_type"] == "BrainVision"
        assert res["files"] == [f]

    def test_ses02_only_subject_under_project_bids_subdir(self, tmp_path):
        subj = tmp_path / "bids" / "sub-001"
        f = _touch_vhdr(subj / "ses-02" / "eeg", "sub-001_ses-02_task-flanker_eeg.vhdr")
        res = _find_input_files(tmp_path, "001", "flanker")
        assert res["file_type"] == "BrainVision"
        assert res["files"] == [f]

    def test_explicit_bids_root_kwarg_multi_session(self, tmp_path):
        custom_bids = tmp_path / "custom_overlay"
        subj = custom_bids / "sub-EP016"
        f3 = _touch_vhdr(subj / "ses-03" / "eeg", "sub-EP016_ses-03_task-sst_run-01_eeg.vhdr")
        res = _find_input_files(tmp_path, "EP016", "sst", bids_root=custom_bids)
        assert res["file_type"] == "BrainVision"
        assert res["files"] == [f3]

    def test_multiple_sessions_collected_when_no_run_filter(self, tmp_path):
        subj = tmp_path / "bids" / "sub-002"
        f1 = _touch_vhdr(subj / "ses-01" / "eeg", "sub-002_ses-01_task-rest_run-01_eeg.vhdr")
        f2 = _touch_vhdr(subj / "ses-02" / "eeg", "sub-002_ses-02_task-rest_run-01_eeg.vhdr")
        res = _find_input_files(tmp_path, "002", "rest")
        assert set(res["files"]) == {f1, f2}

    def test_no_debug_stdout_printed(self, tmp_path, capsys):
        subj = tmp_path / "sub-001" / "ses-01" / "eeg"
        _touch_vhdr(subj, "sub-001_ses-01_task-rest_eeg.vhdr")
        capsys.readouterr()
        res = _find_input_files(tmp_path, "001", "rest")
        captured = capsys.readouterr()
        assert res["file_type"] == "BrainVision"
        assert captured.out == "", f"Unexpected debug stdout: {captured.out!r}"

    def test_sub_prefixed_subject_id_accepted(self, tmp_path):
        f = _touch_vhdr(tmp_path / "sub-001" / "ses-01" / "eeg", "sub-001_ses-01_task-rest_eeg.vhdr")
        res = _find_input_files(tmp_path, "sub-001", "rest")
        assert res["file_type"] == "BrainVision"
        assert res["files"] == [f]

    def test_fallthrough_when_bids_dir_has_no_matching_files(self, tmp_path):
        # project_root/bids/sub-001 exists (different task) but project_root/sub-001 has flanker
        _touch_vhdr(tmp_path / "bids" / "sub-001" / "ses-01" / "eeg", "sub-001_ses-01_task-rest_eeg.vhdr")
        f = _touch_vhdr(tmp_path / "sub-001" / "ses-01" / "eeg", "sub-001_ses-01_task-flanker_eeg.vhdr")
        res = _find_input_files(tmp_path, "001", "flanker")
        assert res["files"] == [f]

    def test_bids_subdir_wins_over_project_root_when_both_match(self, tmp_path):
        fb = _touch_vhdr(tmp_path / "bids" / "sub-001" / "ses-01" / "eeg", "sub-001_ses-01_task-rest_eeg.vhdr")
        _touch_vhdr(tmp_path / "sub-001" / "ses-01" / "eeg", "sub-001_ses-01_task-rest_eeg.vhdr")
        res = _find_input_files(tmp_path, "001", "rest")
        assert res["files"] == [fb]
