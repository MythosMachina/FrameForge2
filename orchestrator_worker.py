#!/usr/bin/env python3
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from orchestration_common import (
    BUNDLE_ROOT,
    POLL_SECONDS,
    claim_role_lock,
    db_conn,
    ensure_tables,
    fetch_next_run,
    get_queue_mode,
    get_setting_int,
    log_error,
    log,
    mark_run_status,
    recover_inflight_runs,
    set_plan_step,
    set_queue_mode,
    update_worker_status,
)

ROLE = "orchestrator"
PROGRESS_PREFIX = "[progress] "


def _parse_progress(line: str) -> Optional[dict]:
    if not line.startswith(PROGRESS_PREFIX):
        return None
    raw = line[len(PROGRESS_PREFIX) :].strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if not payload.get("step"):
        return None
    return payload


def detect_step(line: str) -> Optional[str]:
    l = line.lower()
    if "step 1: normalize filenames" in l:
        return "rename"
    if "step 2: capping" in l:
        return "cap"
    if "images-only input" in l:
        return "images_only"
    if "step 2.5: archive" in l:
        return "archive"
    if "step 2.5: move capped frames" in l:
        return "move_capped"
    if "step 2.5: move remaining source" in l:
        return "merge_inputs"
    if "step 3: select caps" in l:
        return "select"
    if "step 4: crop and flip" in l:
        return "cropflip"
    if "manual tagging pause" in l:
        return "manual_pause"
    if "ready to train" in l:
        return "ready_to_train"
    if "step 5: move finished set" in l:
        return "move_final"
    if "step 6: autotag" in l:
        return "autotag"
    if "step 7a: train init" in l:
        return "train_plan"
    if "step 7b: train run" in l:
        return "train_run"
    if "workflow done" in l:
        return "done"
    if "workflow_start" in l:
        return "workflow_start"
    return None


def build_workflow_cmd(flags: dict) -> list[str]:
    args = ["python3", str(BUNDLE_ROOT / "workflow.py")]
    if flags.get("autotag"):
        args.append("--autotag")
    if flags.get("autochar"):
        args.append("--autochar")
    if flags.get("tagverify"):
        args.append("--tagverify")
    if flags.get("facecap"):
        args.append("--facecap")
    if flags.get("gpu"):
        args.append("--gpu")
    if flags.get("train"):
        args.append("--train")
    if flags.get("imagesOnly"):
        args.append("--images-only")
    if flags.get("manualTagging") and not flags.get("manualResume"):
        args.append("--manual-tagging")
    if flags.get("manualResume"):
        args.append("--manual-resume")
    if flags.get("trainResume"):
        args.append("--train-resume")
    return args


def _recover_inflight_runs(conn) -> None:
    recover_inflight_runs(conn)


def _parse_flags(run: dict) -> dict:
    flags = {}
    try:
        if run.get("flags"):
            flags = json.loads(run["flags"])
    except Exception:
        flags = {}
    return flags


def _watch_run(handle: dict) -> None:
    run = handle["run"]
    flags = handle["flags"]
    proc = handle["proc"]
    log_path = handle["log_path"]
    conn = None
    try:
        conn = db_conn()
        ensure_tables(conn)
    except Exception:
        conn = None

    last_step = None
    last_meta: dict[str, dict] = {}
    last_meta_ts: dict[str, float] = {}
    if proc.stdout:
        with open(log_path, "w", encoding="utf-8") as log_fp:
            for line in proc.stdout:
                if not line:
                    break
                log_fp.write(line)
                log_fp.flush()
                step = detect_step(line)
                if step:
                    last_step = step
                    try:
                        set_plan_step(conn, run["runId"], step, "done")
                    except Exception:
                        pass
                progress = _parse_progress(line)
                if progress:
                    step_name = str(progress.get("step"))
                    now = time.time()
                    payload = {
                        "current": progress.get("current"),
                        "total": progress.get("total"),
                        "message": progress.get("message"),
                        "level": progress.get("level"),
                        "ts": progress.get("ts", int(now)),
                    }
                    last_payload = last_meta.get(step_name)
                    last_time = last_meta_ts.get(step_name, 0.0)
                    if payload != last_payload and now - last_time >= 0.5:
                        try:
                            set_plan_step(conn, run["runId"], step_name, "running", meta=payload)
                            last_meta[step_name] = payload
                            last_meta_ts[step_name] = now
                        except Exception:
                            pass
    ret = proc.wait()

    if ret == 0:
        if flags.get("manualTagging") and last_step == "manual_pause":
            mark_run_status(conn, run["id"], "manual_tagging", last_step or "manual_pause")
            log(ROLE, f"run {run['runId']} waiting manual tagging (log: {log_path})")
        elif last_step == "ready_to_train":
            mark_run_status(conn, run["id"], "ready_to_train", last_step or "ready_to_train")
            log(ROLE, f"run {run['runId']} ready_to_train (log: {log_path})")
        else:
            mark_run_status(conn, run["id"], "ready_for_finish", last_step or "packaging")
            log(ROLE, f"run {run['runId']} ready_for_finish (log: {log_path})")
    else:
        msg = f"workflow exited {ret}; log: {log_path}"
        mark_run_status(conn, run["id"], "failed_worker", last_step or "failed_worker", error=msg, finished=True)
        log_error(
            conn,
            run_id_db=run["id"],
            component=ROLE,
            stage=last_step or "workflow",
            step=last_step or "failed_worker",
            error_type="external_process_failed",
            error_code=f"workflow_exit_{ret}",
            error_message=msg,
            log_path=log_path,
        )
        set_queue_mode(conn, "paused")
        log(ROLE, f"run {run['runId']} failed: {msg}")
    handle["last_step"] = last_step
    handle["done"] = True
    if conn:
        try:
            conn.close()
        except Exception:
            pass


def _spawn_run(run: dict, run_status: str, parallel_jobs: int) -> dict:
    flags = _parse_flags(run)
    if run_status == "ready_to_train":
        flags["trainResume"] = True
        flags["manualTagging"] = False

    env = dict(**os.environ)
    env["RUN_ID"] = run["runId"]
    run_name = run.get("runName") or run["runId"]
    env["RUN_NAME"] = run_name
    env["RUN_DB"] = os.environ.get("RUN_DB", "")
    env["FRAMEFORGE_INPUT_ROOT"] = str(BUNDLE_ROOT / "INBOX" / run_name)
    env["FRAMEFORGE_WORKFLOW_ROOT"] = str(BUNDLE_ROOT / "_system" / "workflow" / run_name)
    env["PARALLEL_JOBS"] = str(parallel_jobs)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Let the orchestrator own DB status updates; workflow only emits train progress.
    env["ORCHESTRATOR_DRIVER"] = "1"
    train_profile = run.get("trainProfile") or flags.get("trainProfile")
    if train_profile:
        env["TRAIN_PROFILE"] = str(train_profile)
    if flags.get("autocharPreset"):
        env["AUTOCHAR_PRESET"] = flags["autocharPreset"]

    cmd = build_workflow_cmd(flags)
    log_dir = BUNDLE_ROOT / "_system" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"workflow_{run['runId']}.log"
    proc = subprocess.Popen(
        cmd,
        cwd=str(BUNDLE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    handle = {
        "run": run,
        "flags": flags,
        "proc": proc,
        "log_path": log_path,
        "done": False,
        "last_step": None,
    }
    thread = threading.Thread(target=_watch_run, args=(handle,), daemon=True)
    handle["thread"] = thread
    thread.start()
    return handle


def main() -> None:
    while True:
        try:
            conn = db_conn()
            ensure_tables(conn)
            _recover_inflight_runs(conn)
        except Exception as exc:
            log(ROLE, f"DB unavailable: {exc}")
            time.sleep(POLL_SECONDS)
            continue

        try:
            if not claim_role_lock(conn, ROLE):
                log(ROLE, "another orchestrator is active; exiting")
                if conn:
                    conn.close()
                return
            break
        except Exception:
            if conn:
                conn.close()
            time.sleep(POLL_SECONDS)

    active_runs: dict[str, dict] = {}

    while True:
        try:
            mode = get_queue_mode(conn)
            if mode in {"paused", "stopped"} and not active_runs:
                update_worker_status(conn, ROLE, mode, message=f"queue {mode}")
                time.sleep(POLL_SECONDS)
                continue

            # clean finished runs
            for run_id, handle in list(active_runs.items()):
                if handle.get("done"):
                    active_runs.pop(run_id, None)

            parallel_jobs = max(1, get_setting_int(conn, "parallel_jobs", 1))
            slots = max(0, parallel_jobs - len(active_runs))
            if mode not in {"paused", "stopped"} and slots > 0:
                claimed_ids: set[str] = set()
                for _ in range(slots):
                    run = fetch_next_run(conn, "ready_to_train")
                    run_status = "ready_to_train"
                    if not run:
                        run = fetch_next_run(conn, "queued_initiated")
                        run_status = "queued_initiated"
                    if not run:
                        break
                    if run["runId"] in active_runs or run["runId"] in claimed_ids:
                        continue
                    mark_run_status(conn, run["id"], "running", "workflow_start", started=True)
                    handle = _spawn_run(run, run_status, parallel_jobs)
                    active_runs[run["runId"]] = handle
                    claimed_ids.add(run["runId"])
                    log(ROLE, f"spawned run {run['runId']} ({run_status})")

            active_ids = list(active_runs.keys())
            if active_ids:
                display_id = active_ids[0] if len(active_ids) == 1 else "multi"
                update_worker_status(
                    conn,
                    ROLE,
                    "busy",
                    run_id=display_id,
                    message=f"active {len(active_ids)}/{parallel_jobs}",
                )
            else:
                update_worker_status(conn, ROLE, "idle")

            time.sleep(POLL_SECONDS)
        except Exception as exc:
            log(ROLE, f"error: {exc}")
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
