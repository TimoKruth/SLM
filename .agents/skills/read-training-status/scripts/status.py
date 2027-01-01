#!/usr/bin/env python3
"""Bounded, read-only summary of local SLM campaign artifacts; no ML imports."""
import argparse
import datetime as dt
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ACTIVE = {"running", "starting", "evaluating", "training"}
MAX_BYTES = 2_000_000
EVALUATION_TAGS = {
    "arm": {"fp32-base", "fp32-short", "fp32-both", "int8-short", "int8-both"},
    "section": {"breadth", "free", "original", "likelihood", "direct", "routed", "ordered", "shuffled"},
    "schedule": {"arrival", "grouped", "release"},
    "precision": {"fp32", "fp16", "int8", "int4"},
}


def read_json(path, errors):
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("JSON exceeds 2 MB limit")
        return json.loads(raw)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        errors.append({"file": str(path), "error": str(exc)})
        return None


def timestamp(value):
    if type(value) in (float, int) and 0 < value < 253402300799 and math.isfinite(value):
        return float(value)
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.timestamp() if parsed.tzinfo else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def iso(value):
    return dt.datetime.fromtimestamp(value).astimezone().isoformat(timespec="seconds")


def age(path, now):
    try:
        return round(now - path.stat().st_mtime, 1)
    except OSError:
        return None


def process(pid):
    if not isinstance(pid, int) or pid <= 0:
        return {"pid": pid, "present": None}
    try:
        result = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                                capture_output=True, text=True, timeout=2)
        state = result.stdout.strip()
        if result.returncode not in (0, 1):
            return {"pid": pid, "present": None, "error": "ps failed"}
        return {"pid": pid, "present": bool(state), "state": state or None,
                "zombie": state.startswith("Z")}
    except (OSError, subprocess.TimeoutExpired):
        return {"pid": pid, "present": None}


def depth_progress(state, row):
    """Split cumulative progress at every evaluation and model transition."""
    arm = row.get("arm")
    allowed = {f"{layers}-{seed}" for layers in (12, 26, 48) for seed in (30123101, 30123102)}
    arm = arm if isinstance(arm, str) and arm in allowed else "unknown"
    step, update, done = (row.get(k) for k in ("step", "update", "assessed"))
    if type(step) is int and 1 <= step <= 1800:
        state["training_tags"] = {"arm": arm, "block": (step - 1) // 100}
    elif type(update) is int and update in (100, 200, 300) and type(done) is int:
        total = 1021 if update == 300 else 64
        if 0 <= done <= total:
            state["progress"] = {"phase": "depth", "completed": done, "total": total}
            state["evaluation_tags"] = {"arm": arm, "update": update}


ABLATION_ORDER = ("ce1", "slow1", "frozen1", "frozen2", "slow2", "ce2")


LEARNING_ORDER = ("raw1", "clean1", "ordered1", "repeat1", "repeat2", "ordered2", "clean2", "raw2")
RECALL_ORDER = ("blocked1", "spaced1", "varied1", "varied2", "spaced2", "blocked2")
CACHE_ORDER = ("fixed1", "varied1", "direct1", "direct2", "varied2", "fixed2")
FILTER_ORDER = ("filter1", "filter2")
CURRICULUM_ORDER = ("sorted1", "sorted2")
ACQUISITION_KINDS = ("plain-spaced", "plain-cluster", "rewrite-cluster", "rewrite-spaced")
ACQUISITION_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in "12" for fold in ("ab" if seed == "1" else "ba")
    for kind in (ACQUISITION_KINDS if seed == "1" else reversed(ACQUISITION_KINDS))
)
BINDING_KINDS = ("mixed", "typed", "typed-extra", "mixed-extra")
BINDING_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in "12" for fold in ("ab" if seed == "1" else "ba")
    for kind in (BINDING_KINDS if seed == "1" else reversed(BINDING_KINDS))
)
READOUT_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in "12" for fold in ("ab" if seed == "1" else "ba")
    for kind in (("local", "persistent") if seed == "1" else ("persistent", "local"))
)
AUTHOR_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in "12" for fold in ("ab" if seed == "1" else "ba")
    for kind in (("uniform", "learned") if seed == "1" else ("learned", "uniform"))
)
SCALE_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in range(1, 7) for fold in ("ab" if seed % 2 else "ba")
    for kind in (("ordinary", "scaled") if seed % 2 else ("scaled", "ordinary"))
)
INTERACTION_ORDER = ("uniform1", "attention1", "attention2", "uniform2")
WEIGHTING_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in range(1, 7) for fold in ("ab" if seed % 2 else "ba")
    for kind in (("base", "rare", "double", "both") if seed % 2 else ("both", "double", "rare", "base"))
)
NEIGHBOR_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in range(1, 7) for fold in ("ab" if seed % 2 else "ba")
    for kind in (("base", "both") if seed % 2 else ("both", "base"))
)
POSITION_ORDER = tuple(
    f"{kind}-{fold}{seed}" for seed in range(1, 9) for fold in ("ab" if seed % 2 else "ba")
    for kind in (("base", "position") if seed % 2 else ("position", "base"))
)
FIT_PLANS = {
    "fastcycle.study_position": (POSITION_ORDER, 384, "results.json"),
    "fastcycle.study_neighbors": (NEIGHBOR_ORDER, 384, "results.json"),
    "fastcycle.study_weighting": (WEIGHTING_ORDER, 384, "results.json"),
    "fastcycle.study_interaction": (INTERACTION_ORDER, 1125, "results.json"),
    "fastcycle.study_scale": (SCALE_ORDER, 384, "results.json"),
    "fastcycle.study_authors": (AUTHOR_ORDER, 384, "results.json"),
    "fastcycle.study_readout": (READOUT_ORDER, 384, "results.json"),
    "fastcycle.study_day": (BINDING_ORDER, 384, "results.json"),
    "fastcycle.study_binding": (BINDING_ORDER, 384, "results.json"),
    "fastcycle.study_acquisition": (ACQUISITION_ORDER, 384, "results.json"),
    "fastcycle.study_curriculum": (CURRICULUM_ORDER, 3200, "results.json"),
    "fastcycle.study_cache": (CACHE_ORDER, 960, "results.json"),
    "fastcycle.study_filter": (FILTER_ORDER, 3200, "results.json"),
    "fastcycle.study_recall": (RECALL_ORDER, 960, "results.json"),
    "fastcycle.study_ablation": (ABLATION_ORDER, 1800, "training.json"),
    "fastcycle.study_learning": (LEARNING_ORDER, 3200, "results.json"),
}


def learning_progress(state, row):
    arm, step = row.get("arm"), row.get("step")
    phase = state["phase"]
    order, size, _ = FIT_PLANS["fastcycle.study_" + phase]
    if "completed" not in row:
        valid = type(step) is int and 1 <= step <= size * len(order) and arm == order[(step - 1) // size]
        state["training_tags"] = {"arm": arm if valid else "unknown"}
        return
    stage = row.get("stage")
    total = row.get("total")
    if phase == "interaction":
        valid = arm in order and stage == "probe" and total == 723
    elif phase=="position":
        valid = arm in ("authors","neighbors") and stage=="probe" and total==1152
    elif phase in ("scale", "weighting", "neighbors"):
        valid = arm is None and stage == "probe" and total == 1152
        arm = "all"
    elif phase == "authors":
        valid = arm in order and stage == "probe" and total == 1152
    elif phase in ("acquisition", "binding", "readout"):
        valid = (arm in order or (arm == "start" and phase != "readout")) and ((stage == "probe" and total == 768)
                                               or (stage == "development" and total == 30))
    elif phase in ("cache", "recall"):
        count = 1056 if phase == "cache" else 576
        valid = ((stage == "probe" and arm in (*order, "start") and total == count)
                 or (phase == "recall" and stage == "development" and arm in order and total == 30))
    else:
        valid = ((phase in ("learning", "curriculum") and stage == "difficulty"
                  and arm in ("30125001", "30125002") and total == 1600)
                 or (stage == "recall" and total == 288
                     and (arm in order or (phase == "learning" and arm == "start")))
                 or (stage == "development" and arm in order and total == 1021))
    state["evaluation_tags"] = {"arm": arm if valid else "unknown", "stage": stage if valid else "unknown"}


def long_progress(state, row):
    """The long campaign resets its token counters for each fit."""
    ablation = state.get("phase") == "ablation"
    order = ABLATION_ORDER if ablation else ("large1", "small1", "small2", "large2")
    arm, step = row.get("arm"), row.get("step")
    if "completed" not in row:
        valid = type(step) is int and 1 <= step <= 1800 * len(order) and arm == order[(step - 1) // 1800]
        state["training_tags"] = {"arm": arm if valid else "unknown"}
        return
    update = row.get("update")
    valid = type(update) is int and update in (0, 600, 1200, 1800)
    if ablation:
        valid = valid and arm in order and update != 0
    else:
        valid = valid and (arm in order or (arm == "start" and update == 0))
    state["evaluation_tags"] = {"arm": arm if valid else "unknown",
                                "update": update if valid else "unknown"}


def tandem_progress(state, row):
    """Expose only the two measured tracks, never arbitrary labels from a worker."""
    names = ("98m", "351m")
    if row.get("stage") == "evaluation":
        allowed = {f"{name}-{when}" for name in names for when in ("start", "end")}
        arm = row.get("arm")
        state["evaluation_tags"] = {"arm": arm if isinstance(arm, str) and arm in allowed else "unknown"}
        return
    tracks = row.get("tracks")
    if row.get("stage") != "training" or not isinstance(tracks, dict) or set(tracks) != set(names):
        return
    valid = {}
    for name in names:
        t = tracks[name]
        if not isinstance(t, dict):
            return
        if not all(type(t.get(k)) is int and 0 <= t[k] < 10**12 for k in ("step", "saved", "tokens")):
            return
        seconds = t.get("seconds")
        if type(seconds) not in (int, float) or not 0 <= seconds <= 7200 or t["saved"] > t["step"]:
            return
        valid[name] = {k: t[k] for k in ("step", "saved", "tokens", "seconds")}
    if all(sum(t[k] for t in valid.values()) == row.get(k) for k in ("step", "tokens")):
        state["tracks"] = valid


def live_state(run, data, errors):
    """Use only the current phase's durable progress, never a previous worker's heartbeat."""
    if "completed_tasks" in data and "total_tasks" in data:
        done, total = data["completed_tasks"], data["total_tasks"]
        if type(done) is int and type(total) is int and 0 <= done <= total:
            return dict(data, progress={"phase": run.name, "completed": done, "total": total})
    if data.get("status") not in ACTIVE or not (run / "authorization.json").exists():
        return data
    auth = read_json(run / "authorization.json", errors)
    if not isinstance(auth, dict) or not auth.get("parent") or not timestamp(auth.get("deadline")) or auth.get("deadline") != data.get("deadline"):
        return data
    state = dict(data, pid=data.get("pid") or auth["parent"])
    progress = read_json(run / "progress.json", errors)
    if not isinstance(progress, dict):
        return state
    phase = str(data.get("phase", ""))
    worker = str(progress.get("phase", ""))
    current = phase == worker or (phase.endswith("-train") and worker == phase[:-6]) or (
        phase.endswith("-evaluate") and worker.startswith(phase[:-9] + "-"))
    if phase == "challenge":
        current = worker in ("original", "assisted", "candidate", "diagnostic")
    stamp = timestamp(progress.get("heartbeat"))
    if phase and current and stamp and stamp >= (timestamp(data.get("heartbeat")) or 0):
        state["heartbeat"] = progress["heartbeat"]
        state["progress"] = {k:progress[k] for k in ("phase", "completed", "total", "step", "tokens",
            "targets", "elapsed", "loss") if k in progress}
        if phase == "tandem":
            tandem_progress(state, progress)
        elif phase == "depth":
            depth_progress(state, progress)
        elif phase in ("learning", "recall", "filter", "cache", "curriculum", "acquisition", "binding", "readout", "authors", "scale", "interaction", "weighting", "neighbors", "position"):
            learning_progress(state, progress)
        elif phase == "packing" and "completed" in progress:
            stage = "comparison" if progress.get("stage")=="comparison" and progress.get("total")==13 else "unknown"
            state["evaluation_tags"] = {"stage":stage}
        elif phase == "support" and "completed" in progress:
            stage = progress.get("stage")
            valid = stage in ("index", "training", "external", "orders")
            state["evaluation_tags"] = {"stage": stage if valid else "unknown"}
        elif phase == "context":
            if "completed" in progress:
                stage = progress.get("stage")
                state["evaluation_tags"] = {"stage": stage if stage in ("train", "eval") else "unknown"}
            elif "step" in progress:
                arm = progress.get("arm")
                state["training_tags"] = {"arm": arm if arm in ("first", "second") else "unknown"}
        elif phase == "memory" and "completed" in progress:
            stage = progress.get("stage")
            valid = stage in ("encode-a", "encode-b", "probes")
            state["evaluation_tags"] = {"stage": stage if valid else "unknown"}
        elif phase in ("merge", "evening") and "completed" in progress:
            arms = ("shared", "raw", "all") if phase == "merge" else ("control", "candidate")
            arm, stage = progress.get("arm"), progress.get("stage")
            valid = arm in arms and stage in ("choices", "other")
            state["evaluation_tags"] = {"arm": arm if valid else "unknown",
                                        "stage": stage if valid else "unknown"}
        elif phase in ("long197", "ablation"):
            long_progress(state, progress)
        elif "completed" in progress:
            tags = {}
            for key, allowed in EVALUATION_TAGS.items():
                if key in progress:
                    value = progress[key]
                    tags[key] = value if isinstance(value, str) and value in allowed else "unknown"
            if tags:
                state["evaluation_tags"] = tags
    return state


def discover(project, errors, now):
    candidates = []
    root = project / "runs"
    paths = list(root.glob("*/status.json"))
    # Only known reference lanes have independent controllers. Never recurse
    # into checkpoint, worker or trial directories.
    for prefix in ("challenge-*", "replication-*"):
        for name in ("qwen38", "qwen4", "qwen4-current"):
            paths.extend(root.glob(prefix + "/" + name + "/status.json"))
    for path in sorted(paths):
        data = read_json(path, errors)
        if not isinstance(data, dict) or "status" not in data:
            continue
        # Exclude standalone trial/system-status files from automatic campaign selection.
        if not any(k in data for k in ("stages", "phase", "finished_at", "started", "finished")):
            continue
        data = live_state(path.parent, data, errors)
        stamp = next((timestamp(data.get(k)) for k in
                      ("heartbeat", "finished", "finished_at", "started")
                      if timestamp(data.get(k)) is not None), 0)
        active = data.get("status") in ACTIVE
        candidates.append({"run": str(path.parent), "status": data["status"],
                           "phase": data.get("phase"), "timestamp": stamp,
                           "status_age_seconds": age(path, now),
                           "process": process(data.get("pid")) if active else None})
    plausible = [c for c in candidates if c["status"] in ACTIVE and
                 c["process"]["present"] is not False and not c["process"].get("zombie")]
    if len(plausible) == 1:
        return Path(plausible[0]["run"]), candidates
    if len(plausible) > 1:
        return None, plausible
    latest = max(candidates, key=lambda c: c["timestamp"], default=None)
    return (Path(latest["run"]) if latest else None), candidates


def planned_updates(plan):
    """Only these single-phase protocols expose cumulative steps in progress.json."""
    if not isinstance(plan, dict) or not isinstance(plan.get("recipe"), dict):
        return None
    recipe = plan["recipe"]
    count = recipe.get("updates")
    if plan.get("module") == "fastcycle.study_joint" and isinstance(count, dict):
        values = list(count.values())
    elif plan.get("module") in ("fastcycle.study_fallback", "fastcycle.study_consistency"):
        values = [count]
    elif isinstance(plan.get("module"), str) and plan["module"] in FIT_PLANS:
        order, updates, _ = FIT_PLANS[plan["module"]]
        if recipe.get("arms") != list(order) or count != updates:
            return None
        values = [count] * len(order)
    elif plan.get("module") in ("fastcycle.study_options", "fastcycle.study_reader"):
        arms = recipe.get("arms")
        if not isinstance(arms, (list, dict)) or not 1 <= len(arms) <= 16:
            return None
        values = [count] * len(arms)
    else:
        return None
    if values and all(type(n) is int and 0 < n <= 10**9 for n in values):
        return sum(values)


def battery_pause(run, now, since):
    """Report a fresh, intentional wait without changing the last actual step time."""
    path = run / "battery.jsonl"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 2048))
            line = stream.read(2048).splitlines()[-1]
        item = json.loads(line)
        if not isinstance(item, dict) or item.get("state") != "rest":
            return None
        stamp = timestamp(item.get("at"))
        if stamp and since and since <= stamp <= now and now - stamp <= 30:
            return round(now - stamp, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def summarize(run, now, errors):
    data = read_json(run / "status.json", errors)
    if not isinstance(data, dict):
        return {"run": str(run), "error": "missing_or_invalid_status"}
    # Derive tags from the bounded worker fields only. Ignore raw status tags.
    data.pop("tracks", None)
    data.pop("evaluation_tags", None)
    data.pop("training_tags", None)
    data = live_state(run, data, errors)
    result = {"run": str(run), "status": data.get("status"), "phase": data.get("phase"),
              "warnings": [], "status_age_seconds": age(run / "status.json", now)}
    for key in ("progress", "tracks", "evaluation_tags", "training_tags", "completed", "started", "finished", "finished_at", "deadline", "heartbeat", "evonn_current",
                "total_budget_spent_seconds", "frozen_inputs_unchanged"):
        if key in data:
            result[key] = data[key]
    heartbeat = timestamp(data.get("heartbeat"))
    result["heartbeat_age_seconds"] = round(now - heartbeat, 1) if heartbeat else None
    deadline = timestamp(data.get("deadline"))
    if deadline:
        result["budget_seconds_remaining_now"] = max(0, round(deadline - now))
    if data.get("status") in ACTIVE:
        result["supervisor_process"] = process(data.get("pid"))
        freshness = result["heartbeat_age_seconds"]
        if freshness is None:
            freshness = result["status_age_seconds"]
        rest_age = battery_pause(run, now, heartbeat) if data.get("phase") in ("binding", "memory", "readout", "context", "authors", "support", "packing", "scale", "interaction", "weighting", "neighbors", "position", "tandem") else None
        if rest_age is not None:
            result["battery_rest_age_seconds"] = rest_age
        elif freshness is None or freshness > 180:
            result["warnings"].append("stale_or_missing_liveness_timestamp")
        if freshness is not None and freshness < -5:
            result["warnings"].append("timestamp_in_future_check_clock")
        if result["supervisor_process"]["present"] is False or result["supervisor_process"].get("zombie"):
            result["warnings"].append("recorded_running_but_supervisor_not_live")
        if deadline and now > deadline:
            result["warnings"].append("recorded_running_past_deadline")
    if (run / "STOP").exists():
        result["warnings"].append("STOP_file_present")
    plan = read_json(run / "plan.json", errors)
    if isinstance(plan, dict) and isinstance(plan.get("recipe"), dict):
        if plan.get("module") in ("fastcycle.study_day", "fastcycle.study_memory", "fastcycle.study_readout", "fastcycle.study_context", "fastcycle.study_authors", "fastcycle.study_support", "fastcycle.study_scale", "fastcycle.study_interaction", "fastcycle.study_weighting", "fastcycle.study_neighbors", "fastcycle.study_position", "fastcycle.study_packing") and plan["recipe"].get("device") == "cpu":
            result["reserve_policy"] = "cpu"
    updates = planned_updates(plan)
    if updates is not None:
        result["planned_updates"] = updates
    jobs = plan.get("jobs", []) if isinstance(plan, dict) else []
    jobs = jobs if isinstance(jobs, list) else []
    job_names = [j if isinstance(j, str) else j.get("name") for j in jobs if isinstance(j, (str, dict))]
    raw_stages = data.get("stages", [])
    stages = [s for s in raw_stages if isinstance(s, dict)] if isinstance(raw_stages, list) else []
    result["stages_completed"] = sum(s.get("status") == "completed" for s in stages)
    result["unsuccessful_stages"] = [{k: s[k] for k in ("name", "status", "exit_code") if k in s}
                                        for s in stages if s.get("status") in ("failed", "timeout", "paused")
                                        or s.get("exit_code") not in (None, 0)]
    # Distinguish training count from evaluation stages and controls.
    train_stages = [s for s in stages if s.get("name") in job_names]
    completed_names = {s.get("name") for s in train_stages if s.get("status") == "completed"}
    result["training_counts"] = {"planned": len(job_names) or None,
        "completed": len(completed_names) if job_names else None}
    if updates and plan.get("module") in FIT_PLANS:
        order, _, journal_name = FIT_PLANS[plan["module"]]
        journal = run / journal_name
        records = {}
        if journal.exists():
            records = read_json(journal, errors)
            if isinstance(records, dict) and order in (LEARNING_ORDER, CURRICULUM_ORDER, READOUT_ORDER, AUTHOR_ORDER, SCALE_ORDER, INTERACTION_ORDER, WEIGHTING_ORDER, NEIGHBOR_ORDER, POSITION_ORDER):
                records = records.get("fits")
            elif isinstance(records, dict) and order == BINDING_ORDER:
                fits = records.get("fits")
                records = {k:v for k,v in fits.items() if k != "start"} if isinstance(fits, dict) and "start" in fits else None
            elif isinstance(records, dict) and order in (RECALL_ORDER, CACHE_ORDER, ACQUISITION_ORDER):
                records = {k:v for k,v in records.items() if k != "start"} if "start" in records else None
        names = set(records) if isinstance(records, dict) else None
        if names is not None and names == set(order[:len(names)]):
            result["training_counts"] = {"planned": len(order), "completed": len(names)}
        else:
            result["warnings"].append("unexpected_fit_inventory")
    result["completed_training"] = []
    for name in sorted(completed_names):
        if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
            continue
        trial = read_json(run / "trials" / name / "status.json", errors)
        if isinstance(trial, dict):
            result["completed_training"].append({"name": name, **{k: trial[k] for k in
                ("status", "additional_tokens", "cumulative_tokens", "elapsed_seconds", "endpoint") if k in trial}})
    active = [s for s in stages if s.get("status") in ACTIVE]
    result["active_stages"] = []
    for stage in active:
        current = {k: stage[k] for k in ("name", "module", "started", "maximum_seconds") if k in stage}
        current["process"] = process(stage.get("pid"))
        if current["process"]["present"] is False or current["process"].get("zombie"):
            result["warnings"].append("active_stage_process_not_live: " + str(stage.get("name")))
        start = timestamp(stage.get("started"))
        budget = stage.get("maximum_seconds")
        if start:
            current["wall_elapsed_seconds"] = round(now - start)
            if isinstance(budget, (int, float)) and budget > 0:
                current["stage_budget_end_estimate"] = iso(start + budget)
                current["budget_fraction_elapsed"] = round((now - start) / budget, 4)
        name = stage.get("name", "")
        if isinstance(name, str) and Path(name).name == name and name not in ("", ".", ".."):
            trial_path = run / "trials" / name / "status.json"
            trial = read_json(trial_path, errors)
            if isinstance(trial, dict):
                current["training"] = {k: trial[k] for k in
                    ("status", "event", "step", "additional_tokens", "cumulative_tokens", "elapsed_seconds", "lr") if k in trial}
                current["training_status_age_seconds"] = age(trial_path, now)
                if current["training_status_age_seconds"] is not None and current["training_status_age_seconds"] > 180:
                    result["warnings"].append("active_training_status_stale: " + name)
        result["active_stages"].append(current)
    quality = read_json(run / "quality.json", errors)
    if isinstance(quality, list):
        result["quality"] = [{k: row[k] for k in ("repetition", "condition", "endpoint", "accuracy", "answer_loss") if k in row}
                             for row in quality if isinstance(row, dict)]
        result["quality_file_age_seconds"] = age(run / "quality.json", now)
    assessment = read_json(run / "assessment.json", errors)
    if assessment:
        result["assessment"] = assessment
    # Curated aggregate evidence only; never scan raw answers or load a model.
    speed_reports = []
    for path in sorted((run.parent.parent / "reports").glob("*/inference-speed.json")):
        report = read_json(path, errors)
        if (isinstance(report, dict) and isinstance(report.get("run"), str)
                and (run.parent.parent / report["run"]).resolve() == run.resolve()):
            speed_reports.append({**report, "report_file": str(path)})
    if speed_reports:
        result["historical_inference_speed"] = speed_reports
    result["condition_files"] = [str(run / name) for name in
                                 ("RUN_CONDITIONS.json", "RUN_CONDITIONS.md", "START_AUTHORIZATION.json") if (run / name).exists()]
    return result


def resources():
    script = Path.home() / ".codex/skills/read-system-resources/scripts/snapshot.py"
    try:
        output = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=8)
        if output.returncode:
            return {"error": "resource helper failed", "exit_code": output.returncode}
        data = json.loads(output.stdout)
        window = data.get("window", {})
        return {"latest": data.get("latest"), "live_memory": data.get("live_memory"),
                "cpu_5min": window.get("cpu_busy_pct"), "gpu_5min": window.get("gpu_device_pct"),
                "swapouts_5min": window.get("swapouts"), "sample_count": window.get("sample_count"),
                "warnings": data.get("warnings", []), "error": data.get("powerwatch_error")}
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resources", action="store_true")
    args = parser.parse_args()
    now = time.time()
    errors = []
    run = args.run.expanduser().resolve() if args.run else None
    candidates = []
    if run is None:
        run, candidates = discover(args.project.expanduser().resolve(), errors, now)
    result = {"queried_at": iso(now)}
    if run:
        result.update(summarize(run, now, errors))
    else:
        result.update({"error": "ambiguous_campaigns" if candidates else "no_campaign_found", "candidates": candidates})
    if args.resources:
        result["resources"] = resources()
    result["read_errors"] = errors
    result["query_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
