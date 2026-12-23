"""Tests for TrialSorter / trial_filter with condition columns and string accuracy.

Covers PONT-style metadata where:
- `trial_type` is the event kind (e.g. 'stimulus_onset') while `condition` holds
  condition labels ('congruent', 'go', etc.);
- `accuracy` is categorical ('correct'/'incorrect' or NaN on stop_success);
- RT lives in `rt_ms` (milliseconds) and `response_time` (seconds);
- intentional non-responses (`stop_success`, `correct_rejection`) must be exempt
  from missing-RT drops.
"""

from __future__ import annotations

import argparse

import mne
import numpy as np
import pandas as pd
import pytest

from eegcpm.core.task_config import TaskConfig, TrialSorter
from eegcpm.modules.epochs.trial_filter import (
    apply_trial_filters,
    build_mask,
    drop_missing_responses,
    filter_by_accuracy,
)


def _md() -> pd.DataFrame:
    return pd.DataFrame({
        "trial_type": ["stimulus_onset"] * 6,
        "condition": ["congruent", "incongruent", "congruent", "incongruent", "congruent", "incongruent"],
        "rt_ms": [400.0, 500.0, 600.0, np.nan, 800.0, np.nan],
        "accuracy": ["correct", "incorrect", "correct", "incorrect", "correct", np.nan],
        "outcome_type": [
            "response_correct", "response_incorrect", "response_correct",
            "stop_success", "response_correct", "go_timeout",
        ],
    })


def _epochs_from_md(md: pd.DataFrame) -> mne.Epochs:
    n = len(md)
    info = mne.create_info(["Fz", "Cz"], 250.0, ["eeg", "eeg"])
    data = np.random.default_rng(0).standard_normal((n, 2, 100)) * 1e-6
    codes = pd.Categorical(md["condition"]).codes + 1
    events = np.column_stack([np.arange(n) * 200 + 1000, np.zeros(n, dtype=int), codes])
    return mne.EpochsArray(
        data, info, events=events, tmin=-0.1, baseline=None,
        event_id={c: i + 1 for i, c in enumerate(sorted(md["condition"].unique()))},
        metadata=md.reset_index(drop=True), verbose=False,
    )


def test_build_mask_condition_column_matches_condition_labels():
    md = _md()
    mask = build_mask(md, conditions=["congruent"], condition_column="condition")
    assert mask.tolist() == [True, False, True, False, True, False]

    # AND with RT bounds on rt_ms (ms)
    mask_rt = build_mask(
        md, conditions=["congruent"], condition_column="condition",
        rt=(300, 650), rt_column="rt_ms",
    )
    assert mask_rt.tolist() == [True, False, True, False, False, False]


def test_build_mask_accuracy_categorical_and_numeric_interop():
    md = _md()
    assert build_mask(md, accuracy="correct", accuracy_column="accuracy").tolist() == [
        True, False, True, False, True, False
    ]
    assert build_mask(md, accuracy="incorrect", accuracy_column="accuracy").tolist() == [
        False, True, False, True, False, False
    ]
    # Numeric 1 / 0 also match 'correct' / 'incorrect' strings
    assert build_mask(md, accuracy=1, accuracy_column="accuracy").tolist() == [
        True, False, True, False, True, False
    ]
    assert build_mask(md, accuracy=0, accuracy_column="accuracy").tolist() == [
        False, True, False, True, False, False
    ]

    # Numeric accuracy column also matches 'correct' / 'incorrect'
    md_num = md.copy()
    md_num["accuracy"] = [1.0, 0.0, 1.0, 0.0, 1.0, np.nan]
    assert build_mask(md_num, accuracy="correct", accuracy_column="accuracy").tolist() == [
        True, False, True, False, True, False
    ]


def test_filter_by_accuracy_categorical_strings():
    md = _md()
    kept_c = filter_by_accuracy(md, keep="correct")
    assert len(kept_c) == 3
    assert set(kept_c["accuracy"]) == {"correct"}
    kept_i = filter_by_accuracy(md, keep="incorrect")
    assert len(kept_i) == 2
    assert set(kept_i["accuracy"]) == {"incorrect"}
    with pytest.raises(ValueError):
        filter_by_accuracy(md, keep="bogus")


def test_drop_missing_responses_exempts_no_response_outcomes():
    md = _md()
    # Baseline: drops both NaN RT rows (index 3 stop_success, index 5 go_timeout)
    dropped = drop_missing_responses(md, rt_column="rt_ms")
    assert len(dropped) == 4

    kept = drop_missing_responses(
        md, rt_column="rt_ms",
        no_response_outcomes=["stop_success"],
        outcome_column="outcome_type",
    )
    # Keeps 4 real-RT rows + stop_success (intentional non-response); drops go_timeout NaN
    assert len(kept) == 5
    assert "stop_success" in set(kept["outcome_type"])
    assert "go_timeout" not in set(kept["outcome_type"])


def test_apply_trial_filters_passes_no_response_outcomes():
    from types import SimpleNamespace

    md = _md()
    cfg = SimpleNamespace(
        drop_first_n=0, drop_last_n=0, drop_missing_responses=True,
        rt_field="rt_ms", rt_min=None, rt_max=None,
        accuracy_filter=None, accuracy_field="accuracy",
        no_response_outcomes=["stop_success"], outcome_column="outcome_type",
    )
    out = apply_trial_filters(md, cfg)
    assert len(out) == 5
    assert "stop_success" in set(out["outcome_type"])
    assert "go_timeout" not in set(out["outcome_type"])


def _task_cfg():
    return TaskConfig(
        task_name="flanker_pont",
        description="PONT flanker",
        task_type="event-related",
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0.0),
        condition_column="condition",
        conditions=[
            {"name": "congruent", "event_codes": ["congruent"]},
            {"name": "incongruent", "event_codes": ["incongruent"]},
        ],
        response_mapping={
            "response_column": "accuracy",
            "categories": {"correct": "correct", "incorrect": "incorrect"},
            "rt_column": "rt_ms",
            "rt_units": "ms",
            "rt_min": 100,
            "rt_max": 1000,
        },
    )


def test_trial_sorter_select_condition_column_string_accuracy_and_ms_rt():
    md = _md()
    ep = _epochs_from_md(md)
    sorter = TrialSorter(_task_cfg())

    sel, rec = sorter.select(ep, conditions=["congruent"], accuracy="correct")
    assert len(sel) == 3 and rec.n_after == 3
    assert sel.metadata["accuracy"].tolist() == ["correct"] * 3
    assert sel.metadata["condition"].tolist() == ["congruent"] * 3

    # accuracy=0 / 1 also work against string accuracy column via response_mapping
    sel0, _ = sorter.select(ep, accuracy=0)
    assert len(sel0) == 2
    assert set(sel0.metadata["accuracy"]) == {"incorrect"}

    # RT bounds interpreted in ms per response_mapping.rt_units='ms' (rt_column='rt_ms')
    sel_rt, _ = sorter.select(ep, rt=(450, 700))
    assert sorted(sel_rt.metadata["rt_ms"].tolist()) == [500.0, 600.0]

    # rt_units='s' with seconds rt_column works with second bounds
    cfg_s = _task_cfg().model_copy(deep=True)
    cfg_s.response_mapping.rt_column = "response_time"
    cfg_s.response_mapping.rt_units = "s"
    md_s = md.copy()
    md_s["response_time"] = md_s["rt_ms"] / 1000.0
    ep_s = _epochs_from_md(md_s)
    sel_s, _ = TrialSorter(cfg_s).select(ep_s, rt=(0.45, 0.7))
    assert sorted(sel_s.metadata["rt_ms"].tolist()) == [500.0, 600.0]

    # Invalid accuracy still rejected loudly
    with pytest.raises(ValueError, match="accuracy must be"):
        sorter.select(ep, accuracy=2)


def test_trial_sorter_condition_column_ignores_numeric_trigger_event_codes():
    # Even if ConditionSpec.event_codes holds raw trigger codes [81], selecting a
    # named condition with condition_column='condition' matches condition labels.
    cfg = _task_cfg().model_copy(deep=True)
    cfg.conditions[0].event_codes = [81]
    cfg.conditions[1].event_codes = [81]
    md = _md()
    ep = _epochs_from_md(md)
    sel, _ = TrialSorter(cfg).select(ep, conditions=["incongruent"])
    assert len(sel) == 3
    assert set(sel.metadata["condition"]) == {"incongruent"}


def test_epochs_select_cli_parser_accepts_categorical_accuracy():
    from eegcpm.cli.epochs_select import add_epochs_select_parser

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command")
    add_epochs_select_parser(sub)
    base = ["epochs-select", "--project", "/tmp/x", "--preprocessing", "p1", "--task", "t", "--name", "sel"]

    args_c = p.parse_args(base + ["--accuracy", "correct"])
    assert args_c.accuracy == "correct"
    args_1 = p.parse_args(base + ["--accuracy", "1"])
    assert args_1.accuracy == 1 and isinstance(args_1.accuracy, int)
    with pytest.raises(SystemExit):
        p.parse_args(base + ["--accuracy", "7"])


def test_rt_units_default_and_numeric_spec_accuracy_and_string_forms():
    from eegcpm.core.task_config import ResponseSpec

    rm = ResponseSpec(response_column="accuracy", categories={"correct": 1})
    assert rm.rt_units == "s"  # BIDS response_time default unit

    md = _md().copy()
    md.loc[0, "accuracy"] = "01"   # unusual string encoding for correct
    assert bool(build_mask(md, accuracy="correct", accuracy_column="accuracy")[0]) is True

    # np.int64(1) and 1.0 normalized to int 1 in SelectionRecord.spec
    ep = _epochs_from_md(_md())
    cfg = _task_cfg()
    sorter = TrialSorter(cfg)
    _, rec_np = sorter.select(ep, accuracy=np.int64(1))
    _, rec_fl = sorter.select(ep, accuracy=1.0)
    assert rec_np.spec["accuracy"] == 1 and type(rec_np.spec["accuracy"]) is int
    assert rec_fl.spec["accuracy"] == 1 and type(rec_fl.spec["accuracy"]) is int

    # sort_by_condition fallback also matches event_codes in condition_column
    md_codes = _md().copy()
    md_codes["cond_code_str"] = [str(x) for x in [135, 136, 135, 136, 135, 136]]
    ep2 = _epochs_from_md(md_codes)
    cfg2 = cfg.model_copy(deep=True)
    cfg2.condition_column = "cond_code_str"
    cfg2.conditions[0].event_codes = [135]
    cfg2.conditions[0].name = "alpha"
    cfg2.conditions[1].event_codes = [136]
    cfg2.conditions[1].name = "beta"
    res = TrialSorter(cfg2).sort_by_condition(ep2)
    assert res["alpha"]["n_trials"] == 3 and res["beta"]["n_trials"] == 3
