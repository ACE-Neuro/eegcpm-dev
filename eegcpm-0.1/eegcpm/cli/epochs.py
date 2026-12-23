"""CLI command for epoch extraction."""

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import List

import mne
import numpy as np

from eegcpm.core.paths import EEGCPMPaths, find_preprocessed_raw
from eegcpm.core.task_config import TaskConfig
from eegcpm.data.event_mapping import (
    find_events_tsv,
    get_event_mapping_for_run,
)
from eegcpm.data.run_events import build_run_events_and_metadata, combine_run_bundles
from eegcpm.modules.epochs import EpochExtractionModule
from eegcpm.modules.qc.epochs_qc import generate_epochs_qc_report

logger = logging.getLogger(__name__)


def _natural_run_key(p: Path) -> tuple:
    s = p.name.replace("run-", "")
    return (0, int(s), p.name) if s.isdigit() else (1, 0, p.name)


def _norm_run_id(s) -> object:
    st = str(s).strip()
    return int(st) if st.isdigit() else st


def _resolve_task_config_path(
    args, config_data: dict, task: str, paths: EEGCPMPaths, config_path: Path
) -> Path:
    explicit = getattr(args, "task_config", None) or config_data.get("task_config")
    if explicit:
        p = Path(explicit)
        if not p.is_absolute() and not p.is_file():
            rel = config_path.parent / p
            if rel.is_file():
                p = rel
        if not p.is_file():
            raise FileNotFoundError(f"Explicit task config not found: {p}")
        return p

    candidates = [
        paths.eegcpm_root / "configs" / "tasks" / f"{task}.yaml",
        Path(__file__).resolve().parents[1] / "config" / "tasks" / f"{task}.yaml",
        config_path.parent / f"{task}.yaml",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Task config not found for task {task!r}; tried: {[str(c) for c in candidates]}. "
        "Pass --task-config or set task_config in the epochs YAML."
    )


def epochs_command(args):
    """Run epoch extraction on preprocessed data.

    Combines multiple runs per subject/session/task into a single epoch file.
    Each run's events and BIDS ``events.tsv`` metadata are resolved against that
    run's own raw recording before concatenation, then combined with exact
    per-run sample offsets via ``mne.concatenate_raws(..., events_list=...)``.

    Returns
    -------
    int
        0 when at least one subject/session succeeded and none failed; 1 otherwise.
    """
    project_root = Path(args.project)
    config_path = Path(args.config)

    print(f"\n{'='*60}")
    print("EEGCPM Epoch Extraction")
    print(f"{'='*60}\n")

    paths = EEGCPMPaths(project_root)

    import yaml
    with open(config_path, encoding="utf-8") as f:
        config_data = yaml.safe_load(f) or {}

    bids_root_override = getattr(args, "bids_root", None) or config_data.get("bids_root")
    if bids_root_override:
        bids_root = Path(bids_root_override)
        if not bids_root.is_absolute() and not bids_root.is_dir():
            rel_b = config_path.parent / bids_root
            if rel_b.is_dir():
                bids_root = rel_b
        if not bids_root.is_dir():
            raise FileNotFoundError(
                f"Explicit BIDS root directory does not exist: {bids_root} "
                f"(override={bids_root_override!r})"
            )
    else:
        bids_root = paths.bids_root

    is_epochs_config = config_data.get("stage") == "epochs"
    override_keys = [
        "tmin", "tmax", "baseline", "decim", "detrend", "rejection",
        "compute_eeg_metrics", "tsv_filter_col", "tsv_filter_val",
        "condition_column", "stimulus_event_types", "stimulus_event_col",
        "outcome_event_types", "condition_value_map",
    ]

    if is_epochs_config:
        print(f"📄 Loading epochs config: {config_path}")
        print(f"   Variant: {config_data.get('variant', 'N/A')}")
        depends_on = config_data.get("depends_on", {}) or {}
        preprocessing = getattr(args, "preprocessing", None) or depends_on.get("preprocessing")
        task = getattr(args, "task", None) or depends_on.get("task")
        if not all([preprocessing, task]):
            raise ValueError("Epochs config must specify preprocessing and task in depends_on")
        task_config_path = _resolve_task_config_path(args, config_data, task, paths, config_path)
        print(f"📄 Loading task config: {task_config_path}")
        task_config = TaskConfig.from_yaml(task_config_path)
        processing_config = task_config.model_dump()
        for key in override_keys:
            if key in config_data:
                processing_config[key] = config_data[key]
    else:
        print(f"📄 Loading task config: {config_path}")
        task_config = TaskConfig.from_yaml(config_path)
        preprocessing = getattr(args, "preprocessing", None)
        task = getattr(args, "task", None)
        if not preprocessing and task_config.depends_on:
            preprocessing = task_config.depends_on.get("preprocessing")
        if not task:
            task = getattr(task_config, "task_name", None)
            if not task and task_config.depends_on:
                task = task_config.depends_on.get("task")
        if not all([preprocessing, task]):
            raise ValueError("Must specify --preprocessing and --task (or include in config)")
        processing_config = task_config.model_dump()

    print("\n⚙️  Processing Parameters:")
    print(f"   Time window: {processing_config.get('tmin')} to {processing_config.get('tmax')} s")
    print(f"   Baseline: {processing_config.get('baseline')}")
    condition_column = processing_config.get("condition_column")
    stimulus_event_types = processing_config.get("stimulus_event_types")
    if condition_column:
        print(f"   Condition labels from metadata column: {condition_column} "
              f"(stimulus rows: {stimulus_event_types})")

    print("\n📊 Dependencies:")
    print(f"   Preprocessing: {preprocessing}")
    print(f"   Task: {task}")

    preprocessing_dir = paths.derivatives_root / "preprocessing" / preprocessing
    if not preprocessing_dir.exists():
        raise FileNotFoundError(f"Preprocessing directory not found: {preprocessing_dir}")

    subject_dirs = sorted(preprocessing_dir.glob("sub-*"))
    if not subject_dirs:
        raise FileNotFoundError(f"No subjects found in: {preprocessing_dir}")

    if args.subjects:
        subject_dirs = [d for d in subject_dirs if d.name.replace("sub-", "") in args.subjects]

    print(f"\n👥 Found {len(subject_dirs)} subjects to process")

    n_success = 0
    n_failed = 0
    failed_subjects = []
    qc_failures: List[str] = []
    event_codes_default = list(task_config.get_event_codes_to_epoch())

    for subject_dir in subject_dirs:
        subject_id = subject_dir.name.replace("sub-", "")
        session_dirs = sorted(subject_dir.glob("ses-*"))
        if not session_dirs:
            logger.warning("No sessions found for sub-%s, skipping", subject_id)
            print(f"\n⚠️  No sessions found for sub-{subject_id}, skipping")
            continue

        for session_dir in session_dirs:
            session_id = session_dir.name.replace("ses-", "")
            if args.sessions and session_id not in args.sessions:
                continue

            print(f"\n🔄 Processing: sub-{subject_id}, ses-{session_id}")
            task_dirs = sorted(session_dir.glob(f"task-{task}*"))
            if not task_dirs:
                logger.warning("Task %s not found for sub-%s/ses-%s, skipping", task, subject_id, session_id)
                print(f"   ⚠️  Task '{task}' not found, skipping")
                continue
            task_dir = task_dirs[0]

            candidate_run_dirs = sorted(task_dir.glob("run-*"), key=_natural_run_key)
            if not candidate_run_dirs:
                if find_preprocessed_raw(task_dir) is not None:
                    candidate_run_dirs = [task_dir]
                else:
                    print("   ⚠️  No runs found, skipping")
                    continue

            run_dirs = list(candidate_run_dirs)
            if getattr(args, "runs", None):
                wanted_runs = {_norm_run_id(r) for r in args.runs}
                run_dirs = [
                    d for d in run_dirs
                    if _norm_run_id(d.name.replace("run-", "")) in wanted_runs
                ]
                if not run_dirs:
                    print(f"   ⚠️  No matching runs found (requested: {', '.join(args.runs)}), skipping")
                    continue
                print(f"   📂 Found {len(run_dirs)} runs (filtered from --runs: {', '.join(args.runs)})")
            else:
                print(f"   📂 Found {len(run_dirs)} runs (combining all)")

            try:
                raw_list = []
                loaded_run_dirs: List[Path] = []
                bundles = []
                run_tsv_sources: List[str] = []

                for run_dir in run_dirs:
                    raw_file = find_preprocessed_raw(run_dir)
                    if raw_file is None:
                        logger.warning("No preprocessed FIF in %s; skipping this run (not part of concatenation)", run_dir)
                        print(f"   ⚠️  No preprocessed file in {run_dir.name}, skipping run")
                        continue

                    run_label = run_dir.name
                    run_id_str = run_dir.name.replace("run-", "") if run_dir.name.startswith("run-") else None
                    print(f"   📖 Loading: {raw_file.name}")
                    raw = mne.io.read_raw_fif(raw_file, preload=True, verbose=False)

                    # Locate THIS run's BIDS events.tsv (never run_dirs[0] for all runs)
                    events_tsv = find_events_tsv(
                        bids_root, subject_id, session_id, task, run=run_id_str
                    )
                    events_tsv = Path(events_tsv) if events_tsv and Path(events_tsv).is_file() else None
                    if events_tsv is None and task_config.task_name and task_config.task_name != task:
                        alt_tsv = find_events_tsv(
                            bids_root, subject_id, session_id, task_config.task_name, run=run_id_str
                        )
                        if alt_tsv and Path(alt_tsv).is_file():
                            events_tsv = Path(alt_tsv)

                    # Per-run BIDS event mapping (applied to marker codes inside
                    # run_events only, never corrupting TSV trial_type matching).
                    event_mapping = None
                    if not condition_column:
                        event_mapping = get_event_mapping_for_run(
                            bids_root=bids_root, subject=subject_id, session=session_id,
                            task=task, run=run_id_str or "",
                        ) or None

                    bundle = build_run_events_and_metadata(
                        raw,
                        events_tsv=events_tsv,
                        event_codes_to_epoch=list(event_codes_default),
                        event_mapping=event_mapping,
                        condition_column=condition_column,
                        stimulus_event_types=stimulus_event_types,
                        stimulus_event_col=processing_config.get("stimulus_event_col") or "trial_type",
                        outcome_event_types=processing_config.get("outcome_event_types"),
                        condition_value_map=processing_config.get("condition_value_map"),
                        tsv_filter_col=processing_config.get("tsv_filter_col"),
                        tsv_filter_val=processing_config.get("tsv_filter_val"),
                    )
                    if bundle.metadata is not None:
                        md_b = bundle.metadata.copy()
                        if "source_run" not in md_b.columns:
                            md_b["source_run"] = run_label
                        bundle.metadata = md_b
                    if bundle.source_tsv and bundle.source_tsv not in run_tsv_sources:
                        run_tsv_sources.append(bundle.source_tsv)

                    raw_list.append(raw)
                    loaded_run_dirs.append(run_dir)
                    bundles.append(bundle)
                    print(f"   ✓ {run_label}: {len(bundle.events)} candidate events ({bundle.source})")

                if not raw_list:
                    logger.error("No valid preprocessed runs for sub-%s/ses-%s", subject_id, session_id)
                    print("   ❌ No valid runs found")
                    n_failed += 1
                    failed_subjects.append(f"{subject_id}/ses-{session_id}")
                    continue

                # Equalize channel sets across runs and remove projectors on copies
                common_channels = set(raw_list[0].ch_names)
                for raw in raw_list[1:]:
                    common_channels = common_channels.intersection(set(raw.ch_names))
                common_channels = sorted(common_channels)
                if not common_channels:
                    raise ValueError(f"No common channels across runs for sub-{subject_id}/ses-{session_id}")

                raw_list_picked = []
                for raw in raw_list:
                    raw_pick = raw.copy().pick(common_channels)
                    raw_pick.del_proj()
                    raw_list_picked.append(raw_pick)

                events_lists, merged_event_id, combined_md = combine_run_bundles(bundles)

                if len(raw_list_picked) > 1:
                    print(f"   🔗 Concatenating {len(raw_list_picked)} runs using {len(common_channels)} common channels")
                    raw_combined, events_combined = mne.concatenate_raws(
                        raw_list_picked, events_list=events_lists, verbose=False
                    )
                else:
                    raw_combined = raw_list_picked[0]
                    events_combined = events_lists[0]

                print(f"   ✓ Combined data: {raw_combined.n_times} samples, {len(raw_combined.ch_names)} channels; "
                      f"{len(events_combined)} candidate events before condition filter")

                # Select which condition/event types to epoch (EpochExtractionModule
                # keeps events and metadata in lockstep when filtering by event_id).
                if condition_column is not None:
                    wanted_names = {c.name for c in task_config.conditions}
                    filtered_event_id = {
                        name: code for name, code in merged_event_id.items()
                        if name in wanted_names
                    }
                    if not filtered_event_id:
                        raise ValueError(
                            f"No epoch conditions matched for sub-{subject_id}/ses-{session_id}: "
                            f"task conditions {sorted(wanted_names)} not found among event labels "
                            f"{list(merged_event_id.keys())}"
                        )
                else:
                    filtered_event_id = merged_event_id if merged_event_id else None
                    if event_codes_default and not filtered_event_id:
                        raise ValueError(
                            f"No events matched requested event codes {event_codes_default} "
                            f"for sub-{subject_id}/ses-{session_id}; available labels: "
                            f"{list(merged_event_id.keys())}"
                        )

                print(f"   🎯 Epoching {len(filtered_event_id) if filtered_event_id else 'all'} event types: "
                      f"{list(filtered_event_id.keys()) if filtered_event_id else 'all'}")

                output_dir = paths.get_epochs_dir(
                    preprocessing=preprocessing, task=task, subject=subject_id, session=session_id
                )
                subject = SimpleNamespace(id=subject_id, session=session_id)
                module = EpochExtractionModule(config=processing_config, output_dir=output_dir)

                metadata_source_str = (
                    ";".join(run_tsv_sources) if (combined_md is not None and run_tsv_sources) else None
                )
                result = module.process(
                    raw_combined,
                    subject=subject,
                    events=events_combined,
                    event_id=filtered_event_id,
                    metadata=combined_md,
                    metadata_source=metadata_source_str,
                )

                if result.success:
                    print("   ✅ Success!")
                    print(f"   📁 Output: {output_dir}")

                    if "data" in result.outputs:
                        epochs = result.outputs["data"]
                        print(f"   📊 Epochs: {len(epochs)} trials")
                        if hasattr(epochs, "event_id"):
                            print(f"   🏷️  Conditions: {list(epochs.event_id.keys())}")

                        if result.metadata and "rejection" in result.metadata:
                            rej_meta = result.metadata["rejection"]
                            if "stats" in rej_meta:
                                stats = rej_meta["stats"]
                                print("   🔍 Rejection Statistics:")
                                print(f"      Original events: {stats.get('n_original', 'N/A')}")
                                if rej_meta["strategy"] in ["threshold", "both"]:
                                    print(f"      After threshold rejection: {stats.get('n_after_threshold', 'N/A')} "
                                          f"({stats.get('n_rejected_threshold', 'N/A')} rejected)")
                                if rej_meta["strategy"] in ["autoreject", "both"] and "n_after_autoreject" in stats:
                                    print(f"      After AutoReject: {stats.get('n_after_autoreject')} "
                                          f"({stats.get('n_rejected_autoreject')} additional rejected)")
                                print(f"      Final: {len(epochs)} epochs kept")

                        try:
                            qc_report_path = output_dir / f"{subject_id}_ses-{session_id}_task-{task}_epochs_qc.html"
                            generate_epochs_qc_report(
                                epochs=epochs,
                                task_config=processing_config,
                                output_path=qc_report_path,
                                runs_included=[d.name for d in loaded_run_dirs],
                                runs_excluded=[
                                    d.name for d in candidate_run_dirs if d not in loaded_run_dirs
                                ],
                                subject_id=subject_id,
                                session=session_id,
                                task=task,
                            )
                            print(f"   📊 QC Report: {qc_report_path.name}")
                        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as qc_error:
                            logger.warning(
                                "QC report generation failed for sub-%s/ses-%s: %s",
                                subject_id, session_id, qc_error,
                            )
                            print(f"   ⚠️  QC report generation failed: {qc_error}")
                            qc_failures.append(f"{subject_id}/ses-{session_id}: {qc_error}")

                    if result.output_files:
                        print(f"   📄 Files: {len(result.output_files)}")
                    n_success += 1
                else:
                    logger.error("Epoch module failed for sub-%s/ses-%s: %s", subject_id, session_id, result.errors)
                    print(f"   ❌ Failed: {result.errors}")
                    n_failed += 1
                    failed_subjects.append(f"{subject_id}/ses-{session_id}")

            except Exception as e:
                logger.exception("Epoch extraction error for sub-%s/ses-%s", subject_id, session_id)
                print(f"   ❌ Error: {e}")
                n_failed += 1
                failed_subjects.append(f"{subject_id}/ses-{session_id}")

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"✅ Successful: {n_success}")
    print(f"❌ Failed: {n_failed}")

    if failed_subjects:
        print("\nFailed subjects:")
        for subj in failed_subjects:
            print(f"  - {subj}")

    if qc_failures:
        print(f"\n⚠️  QC reports not generated for {len(qc_failures)} run(s):")
        for item in qc_failures:
            print(f"  - {item}")

    print()
    return 0 if (n_failed == 0 and n_success > 0) else 1


def discover_events_command(args):
    """Discover event codes from preprocessed FIF files.

    Reads a preprocessed FIF file and prints the annotation descriptions
    and event codes, helping users determine the correct event_codes
    for their task config.
    """
    project_root = Path(args.project)
    paths = EEGCPMPaths(project_root)

    preprocessing = args.preprocessing
    task = args.task

    preprocessing_dir = paths.derivatives_root / "preprocessing" / preprocessing
    if not preprocessing_dir.exists():
        print(f"Error: Preprocessing directory not found: {preprocessing_dir}")
        return

    # Find subjects
    subject_dirs = list(preprocessing_dir.glob("sub-*"))
    if not subject_dirs:
        print(f"Error: No subjects found in {preprocessing_dir}")
        return

    # Limit to one subject/session for quick discovery
    subject_dirs = subject_dirs[:1] if not args.subjects else [
        d for d in subject_dirs if d.name.replace("sub-", "") in args.subjects
    ]

    for subject_dir in subject_dirs:
        subject_id = subject_dir.name.replace("sub-", "")
        session_dirs = list(subject_dir.glob("ses-*"))
        if not session_dirs:
            continue

        session_dir = session_dirs[0]
        session_id = session_dir.name.replace("ses-", "")

        task_dirs = list(session_dir.glob(f"task-{task}*"))
        if not task_dirs:
            print(f"  No task-{task} directory found for sub-{subject_id}")
            continue

        task_dir = task_dirs[0]
        run_dirs = sorted(task_dir.glob("run-*"))
        if not run_dirs:
            run_dirs = [task_dir]

        print(f"\n📋 Event Discovery: sub-{subject_id}/ses-{session_id}/task-{task}")
        print(f"{'='*60}")

        for run_dir in run_dirs[:1]:
            # Find preprocessed FIF file (run dir first, then task dir)
            fif_path = find_preprocessed_raw(run_dir)
            if fif_path is None and run_dir != task_dir:
                fif_path = find_preprocessed_raw(task_dir)

            if fif_path is None:
                print(f"  No preprocessed FIF file found in {run_dir}")
                continue

            print(f"  File: {fif_path.name}")

            # Read raw data (just headers, don't load data)
            raw = mne.io.read_raw_fif(fif_path, preload=False, verbose=False)

            # Get events from annotations
            try:
                events, event_dict = mne.events_from_annotations(raw, verbose=False)
                print("\n  📊 Events from annotations:")
                print(f"     Total events: {len(events)}")
                print(f"     Event types: {len(event_dict)}")
                print()
                for name, code in sorted(event_dict.items(), key=lambda x: x[1]):
                    count = np.sum(events[:, 2] == code)
                    print(f"     {name:>20s} (code {code:>4d}): {count:5d} occurrences")

                print("\n  💡 Task config event_codes should use these annotation names.")
                print(f"     For numeric codes, use the annotation name as a string (e.g., '{list(event_dict.keys())[0]}').")
                print("     Example condition config:")
                first_key = list(event_dict.keys())[0]
                print("       conditions:")
                print("         - name: condition_name")
                print(f"           event_codes: [{first_key}]")

            except ValueError:
                print("  No annotations found in file. Trying stim channel...")
                try:
                    events = mne.find_events(raw, verbose=False)
                    unique_codes = np.unique(events[:, 2])
                    print("\n  📊 Events from stim channel:")
                    print(f"     Total events: {len(events)}")
                    print(f"     Unique codes: {list(unique_codes)}")
                    print()
                    for code in unique_codes:
                        count = np.sum(events[:, 2] == code)
                        print(f"     Code {code:>4d}: {count:5d} occurrences")
                except (RuntimeError, ValueError, TypeError) as exc:
                    # Diagnostic command: `mne.find_events` raises RuntimeError
                    # when there is no stim channel and ValueError/TypeError for
                    # unusable event data. Record it (log) and show it (B7-A1).
                    logger.warning(
                        "discover-events: find_events failed for %s: %s", fif_path, exc)
                    print(f"  Error reading events: {exc}")

            # Also check for BIDS events.tsv
            bids_events_path = (
                paths.bids_root / f"sub-{subject_id}" / f"ses-{session_id}" / "eeg" /
                f"sub-{subject_id}_ses-{session_id}_task-{task}_events.tsv"
            )
            print(f"\n  📁 BIDS events.tsv: {bids_events_path}")
            if bids_events_path.exists():
                import pandas as pd
                df = pd.read_csv(bids_events_path, sep='\t')
                print(f"     Found! Columns: {list(df.columns)}")
                if 'trial_type' in df.columns and 'value' in df.columns:
                    mapping = dict(zip(df['trial_type'], df['value'].astype(str)))
                    print("     trial_type → value mapping:")
                    for k, v in mapping.items():
                        print(f"       {k} → {v}")
                    print("\n     ✅ Event mapping available. String event_codes will be auto-translated.")
                else:
                    print("     ⚠️  No trial_type/value columns for event translation.")
            else:
                print("     ⚠️  Not found. String event_codes cannot be translated.")
                print("     Use numeric annotation names in task config event_codes.")
