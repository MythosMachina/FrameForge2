import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import time
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import autotag
from pipeline.augment import run_bulk as run_cropflip_bulk
from pipeline.capping import cap_all as cap_all_videos
from pipeline.capping import iter_videos
from pipeline.limits import cap_selected_images, cap_total_outputs
from pipeline.rename import normalize_filenames
from pipeline.reporting import ProgressReporter
from pipeline.selection import run_selection
from pipeline.train_lora import LoraTrainConfig, SdxlLoraAdapter
from pipeline.train_engine import TrainEngine
from pipeline.train_store import fetch_train_control
from pipeline.train_types import TrainConfig
from db_broker_client import broker_enabled, broker_exec, broker_query


# Bundle-local paths (portable, descriptive)
BUNDLE_ROOT = Path(__file__).resolve().parent
SYSTEM_ROOT = BUNDLE_ROOT / "_system"
RUN_NAME = os.environ.get("RUN_NAME") or os.environ.get("RUN_ID") or ""
INPUT_ROOT = Path(os.environ.get("FRAMEFORGE_INPUT_ROOT", str(BUNDLE_ROOT / "INBOX")))  # place source videos/folders here
_default_workflow_root = SYSTEM_ROOT / "workflow"
if RUN_NAME:
    _default_workflow_root = _default_workflow_root / RUN_NAME
WORKFLOW_ROOT = Path(os.environ.get("FRAMEFORGE_WORKFLOW_ROOT", str(_default_workflow_root)))
FRAMES_ROOT = WORKFLOW_ROOT / "capped"    # ffmpeg output
WORKSPACE_ROOT = WORKFLOW_ROOT / "work"   # selection + crops live here
WORKSPACE_RAW = WORKFLOW_ROOT / "raw"     # capped frames before selection
READY_AUTOTAG = WORKFLOW_ROOT / "ready"   # staging area for autotag before final_ready
ARCHIVE_MP4 = BUNDLE_ROOT / "ARCHIVE" / "mp4"        # MP4 archive (flat)
FINAL_OUTPUT = BUNDLE_ROOT / "OUTPUTS" / "datasets"  # optional final move target
TRAIN_OUTPUT = SYSTEM_ROOT / "trainer" / "output"    # training artifacts (renew)
TRAIN_STAGING = SYSTEM_ROOT / "trainer" / "dataset" / "images"  # training staging area
FINAL_LORA = BUNDLE_ROOT / "OUTPUTS" / "loras"        # destination for finished LoRAs

WORKING_SELECTED = WORKSPACE_ROOT  # selected images live directly in WORKSPACE_ROOT

# Workflow switches
ENABLE_FINAL_MOVE = True  # move selected+cropped output to FINAL_OUTPUT at the end
FLAGS_ROOT = SYSTEM_ROOT / "flags"
TRAIN_FLAG = FLAGS_ROOT / "TRAINING_RUNNING"
TAG_FLAG = FLAGS_ROOT / "TAGGING_RUNNING"

# Optional integration with webapp for step status
RUN_ID = os.environ.get("RUN_ID")
RUN_DB = os.environ.get("RUN_DB")
LAST_STEP = ""

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_SETTINGS = {
    "capping_fps": 8,
    "capping_jpeg_quality": 2,
    "selection_target_per_character": 40,
    "selection_face_quota": 10,
    "selection_hamming_threshold": 6,
    "selection_hamming_relaxed": 4,
    "output_max_images": 600,
    "autotag_general_threshold": 0.55,
    "autotag_character_threshold": 0.4,
    "autotag_max_tags": 30,
    "autotag_model_id": "SmilingWolf/wd-eva02-large-tagger-v3",
    # Trainer defaults, aligned with webapp settings
    "trainer_base_model": "ponyDiffusionV6XL.safetensors",
    "trainer_vae": "madebyollin/sdxl-vae-fp16-fix",
    "trainer_resolution": 1024,
    "trainer_batch_size": 1,
    "trainer_grad_accum": 4,
    "trainer_epochs": 10,
    "trainer_max_train_steps": 0,
    "trainer_learning_rate": 0.00003,
    "trainer_te_learning_rate": 0.00003,
    "trainer_lr_scheduler": "constant",
    "trainer_lr_warmup_steps": 0,
    "trainer_lora_rank": 32,
    "trainer_lora_alpha": 32,
    "trainer_te_lora_rank": 16,
    "trainer_te_lora_alpha": 16,
    "trainer_clip_skip": 1,
    "trainer_network_dropout": 0.0,
    "trainer_caption_dropout": 0.05,
    "trainer_shuffle_caption": True,
    "trainer_keep_tokens": 1,
    "trainer_min_snr_gamma": 5.0,
    "trainer_noise_offset": 0.0,
    "trainer_weight_decay": 0.0,
    "trainer_sample_prompt_1": "front view",
    "trainer_sample_prompt_2": "face close up",
    "trainer_sample_prompt_3": "sitting, smile",
    "trainer_bucket_min_reso": 768,
    "trainer_bucket_max_reso": 1024,
    "trainer_bucket_step": 64,
    "trainer_optimizer": "adamw",
    "trainer_use_8bit_adam": False,
    "trainer_gradient_checkpointing": True,
    "trainer_dataloader_workers": 1,
    "trainer_use_prodigy": False,
    "trainer_max_grad_norm": 1,
    "trainer_model_prediction_type": "epsilon",
    "trainer_timestep_sampling": "uniform",
    "trainer_sdxl_no_half_vae": True,
    "hf_token": "",
    "trainer_mixed_precision": "fp16",
    "trainer_validation_split": 0.0,
    "trainer_validation_steps": 0,
}


def update_run_step(step: str) -> None:
    """
    Write current step into webapp SQLite if RUN_ID and RUN_DB are provided.
    Silently ignore errors to avoid breaking pipeline.
    """
    # If orchestrator drives status, skip most internal updates except training progress,
    # so the UI can reflect live train progress even in orchestrator-driven mode.
    if os.environ.get("ORCHESTRATOR_DRIVER") == "1" and not step.startswith("train_progress"):
        return
    global LAST_STEP
    LAST_STEP = step
    if not RUN_ID or not RUN_DB:
        return
    if broker_enabled():
        try:
            broker_exec("update_run_step", {"run_id": RUN_ID, "step": step})
        except Exception:
            pass
        return
    try:
        conn = sqlite3.connect(RUN_DB)
        cur = conn.cursor()
        cur.execute("UPDATE Run SET lastStep=?, status='running' WHERE runId=?", (step, RUN_ID))
        conn.commit()
        conn.close()
    except Exception:
        pass


def mark_run_done_by_name(run_name: str) -> None:
    """
    Mark a run as done in the DB by matching runName or runId prefix.
    """
    db_path = os.environ.get("RUN_DB")
    if not db_path or not Path(db_path).exists():
        return
    run_id_part = None
    if run_name and run_name.split("_", 1)[0].isdigit():
        run_id_part = run_name.split("_", 1)[0]
    if broker_enabled():
        try:
            broker_exec("mark_run_done", {"run_name": run_name})
        except Exception:
            pass
        return
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(
            "UPDATE Run SET status='done', lastStep='done', finishedAt=CURRENT_TIMESTAMP WHERE runName=? OR runId=?",
            (run_name, run_id_part or run_name),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset workflow bundle")
    parser.add_argument("--autotag", action="store_true", help="Run autotagging after processing (CPU default)")
    parser.add_argument("--autotag-config", type=Path, help="Path to autotag.config.json (optional override)")
    parser.add_argument("--autotag-threshold", type=float, help="Override general tag threshold")
    parser.add_argument("--autotag-character-threshold", type=float, help="Override character tag threshold")
    parser.add_argument("--autotag-max-tags", type=int, help="Limit number of tags per image (including trigger)")
    parser.add_argument("--autotag-model", help="Override the tagger model id")
    parser.add_argument("--autochar", action="store_true", help="Filter hair/eye tags after autotag (regex-based)")
    parser.add_argument("--autochar-preset", type=str, help="Comma-separated autochar presets to apply from DB/legacy files")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for autotagging (training always uses GPU)")
    parser.add_argument("--train", action="store_true", help="Run auto-training on final_ready datasets")
    parser.add_argument("--tagverify", action="store_true", help="Verify color tags via HSV mask to drop false positives")
    parser.add_argument("--facecap", action="store_true", help="Create face crops during capping for face quota")
    parser.add_argument("--images-only", action="store_true", help="Skip video capping/archive; treat input as images")
    parser.add_argument("--manual-tagging", action="store_true", help="Pause after crop/flip for manual tag editing")
    parser.add_argument("--manual-resume", action="store_true", help="Resume manual tagging flow and skip autotag")
    parser.add_argument("--train-resume", action="store_true", help="Resume training only from finalized dataset")
    parser.add_argument("--dry-run", action="store_true", help="Run a logic dry-run without writing/moving files")
    return parser.parse_args()


def _to_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _read_log_tail(path: Optional[Path], max_lines: int = 200) -> tuple[str, bool]:
    if not path or not path.exists():
        return "", True
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        tail = "".join(lines[-max_lines:]) if lines else ""
        return tail, False
    except Exception:
        return "", True


def _insert_error_log(
    *,
    run_id: Optional[str],
    component: str,
    stage: str,
    step: str,
    error_type: str,
    error_code: str,
    error_message: str,
    error_detail: str,
    log_path: Optional[Path] = None,
) -> None:
    db_path = os.environ.get("RUN_DB")
    tail, missing = _read_log_tail(log_path)
    detail = error_detail or ""
    if missing and "[log_missing]" not in detail:
        detail = (detail + "\n" if detail else "") + "[log_missing] log tail unavailable"
        if error_type in {"", "unclassified"}:
            error_type = "log_missing"
    sql = (
        "INSERT INTO ErrorLog (runId, component, stage, step, errorType, errorCode, "
        "errorMessage, errorDetail, logPath, logTail, logMissing, createdAt) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)"
    )
    params = [
        run_id,
        component,
        stage,
        step,
        error_type,
        error_code,
        error_message,
        detail,
        str(log_path) if log_path else None,
        tail,
        1 if missing else 0,
    ]
    if broker_enabled():
        try:
            broker_exec("sql_exec", {"sql": sql, "params": params})
        except Exception:
            pass
        return
    if not db_path:
        return
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(sql, params)
        conn.commit()
        conn.close()
    except Exception:
        pass


def log(msg: str) -> None:
    print(f"[info] {msg}", flush=True)


def _classify_exception(exc: Exception) -> tuple[str, str, str]:
    if isinstance(exc, subprocess.CalledProcessError):
        code = str(exc.returncode) if exc.returncode is not None else "nonzero_exit"
        msg = str(exc) or "external process failed"
        detail = ""
        if getattr(exc, "cmd", None):
            detail = f"cmd: {exc.cmd}"
        return "external_process_failed", code, msg + (f"\n{detail}" if detail else "")
    if isinstance(exc, FileNotFoundError):
        code = exc.filename or "file_not_found"
        msg = str(exc) or "dependency unavailable"
        return "dependency_unavailable", code, msg
    if isinstance(exc, OSError):
        code = str(getattr(exc, "errno", "") or "os_error")
        msg = str(exc) or "filesystem error"
        return "io_filesystem", code, msg
    return "workflow_exception", exc.__class__.__name__, str(exc)


def ensure_dir_empty(path: Path, dry_run: bool = False) -> None:
    if dry_run:
        log(f"[dry-run] Would clear directory: {path}")
        return
    try:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    except FileNotFoundError:
        # Another worker may have already removed it.
        return
    path.mkdir(parents=True, exist_ok=True)


def load_settings_from_db() -> Dict[str, float]:
    settings = dict(DEFAULT_SETTINGS)
    db_path = os.environ.get("RUN_DB")
    if not db_path or not Path(db_path).exists():
        return settings
    if broker_enabled():
        try:
            resp = broker_query(
                "sql_query",
                {"sql": "SELECT key, value FROM Setting", "params": []},
            )
            rows = resp.get("data") or []
            for row in rows:
                key = row.get("key")
                val = row.get("value")
                if key not in settings:
                    continue
                try:
                    num = float(val)
                    settings[key] = num
                except Exception:
                    settings[key] = val
            return settings
        except Exception:
            return settings
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='Setting';")
        if not cur.fetchone():
            conn.close()
            return settings
        cur.execute("SELECT key, value FROM Setting;")
        rows = cur.fetchall()
        conn.close()
        for key, val in rows:
            if key not in settings:
                continue
            try:
                num = float(val)
                settings[key] = num
            except Exception:
                settings[key] = val
    except Exception:
        pass
    return settings


def _fetch_train_profile(profile_name: Optional[str]) -> Optional[dict]:
    db_path = os.environ.get("RUN_DB")
    if not db_path:
        return None
    if broker_enabled():
        try:
            if profile_name:
                resp = broker_query(
                    "sql_query",
                    {
                        "sql": "SELECT name, settings FROM TrainProfile WHERE name=? LIMIT 1",
                        "params": [profile_name],
                    },
                )
                rows = resp.get("data") or []
                if rows:
                    return rows[0]
            resp = broker_query(
                "sql_query",
                {"sql": "SELECT name, settings FROM TrainProfile WHERE isDefault=1 ORDER BY id ASC LIMIT 1", "params": []},
            )
            rows = resp.get("data") or []
            if rows:
                return rows[0]
            resp = broker_query(
                "sql_query",
                {"sql": "SELECT name, settings FROM TrainProfile ORDER BY id ASC LIMIT 1", "params": []},
            )
            rows = resp.get("data") or []
            return rows[0] if rows else None
        except Exception:
            return None
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        if profile_name:
            cur.execute("SELECT name, settings FROM TrainProfile WHERE name=? LIMIT 1;", (profile_name,))
            row = cur.fetchone()
            if row:
                conn.close()
                return {"name": row[0], "settings": row[1]}
        cur.execute("SELECT name, settings FROM TrainProfile WHERE isDefault=1 ORDER BY id ASC LIMIT 1;")
        row = cur.fetchone()
        if row:
            conn.close()
            return {"name": row[0], "settings": row[1]}
        cur.execute("SELECT name, settings FROM TrainProfile ORDER BY id ASC LIMIT 1;")
        row = cur.fetchone()
        conn.close()
        if row:
            return {"name": row[0], "settings": row[1]}
    except Exception:
        pass
    return None


def apply_train_profile(settings: Dict[str, float]) -> Dict[str, float]:
    """
    Override trainer-relevant settings based on TRAIN_PROFILE env or default DB profile.
    """
    profile = os.environ.get("TRAIN_PROFILE", "").strip().lower() or None
    record = _fetch_train_profile(profile)
    if not record:
        return settings
    try:
        overrides = json.loads(record.get("settings") or "{}")
    except Exception:
        return settings
    if not isinstance(overrides, dict):
        return settings
    merged = dict(settings)
    merged.update(overrides)
    return merged


def move_videos_flat(paths: Iterable[Path], src_root: Path, dst_root: Path, dry_run: bool = False) -> List[Path]:
    """
    Move only files (e.g., MP4) into dst_root without recreating source folders.
    Names are prefixed with the relative path to avoid collisions.
    """
    moved: List[Path] = []
    dst_root.mkdir(parents=True, exist_ok=True)
    for src in paths:
        if not src.is_file():
            continue
        rel = src.relative_to(src_root)
        name_parts = list(rel.parts)
        base_name = "_".join(name_parts)
        dst = dst_root / base_name
        # ensure unique
        if dst.exists():
            stem, suffix = dst.stem, dst.suffix
            counter = 1
            while dst.exists():
                dst = dst_root / f"{stem}_{counter}{suffix}"
                counter += 1
        log(f"Move {src} -> {dst}")
        if not dry_run:
            shutil.move(str(src), dst)
        moved.append(dst)
    return moved


def move_capping_to_raw(dry_run: bool = False) -> List[Path]:
    moved: List[Path] = []
    if not FRAMES_ROOT.exists():
        return moved
    for entry in sorted(FRAMES_ROOT.iterdir()):
        if not entry.is_dir():
            continue
        rel = entry.name
        dst = WORKSPACE_RAW / rel
        if dst.exists():
            shutil.rmtree(dst)
        log(f"Move capped frames {entry} -> {dst}")
        if not dry_run:
            shutil.move(str(entry), dst)
        moved.append(dst)
    # Clean up empty folders left behind
    for entry in sorted(FRAMES_ROOT.glob("**/*"), reverse=True):
        if entry.is_dir() and not dry_run:
            try:
                entry.rmdir()
            except OSError:
                pass
    return moved


def move_images_to_raw(src_root: Path, dst_root: Path, dry_run: bool = False) -> List[Path]:
    """
    Move existing image folders (no capping) directly into workspace/raw.
    """
    moved: List[Path] = []
    if not src_root.exists():
        return moved
    dst_root.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src_root.iterdir()):
        if not entry.is_dir():
            continue
        dst = dst_root / entry.name
        if dst.exists():
            shutil.rmtree(dst)
        log(f"Move images {entry} -> {dst}")
        if not dry_run:
            shutil.move(str(entry), dst)
        moved.append(dst)
    return moved


def move_source_dirs_to_working(dry_run: bool = False) -> List[Path]:
    """
    Move remaining folders from INPUT_ROOT into WORKSPACE_ROOT (after MP4 removal).
    If the target exists, merge contents and ensure unique filenames.
    """
    moved: List[Path] = []
    if not INPUT_ROOT.exists():
        return moved

    def move_item(child: Path, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / child.name
        if target.exists():
            stem, suffix = target.stem, target.suffix
            counter = 1
            while target.exists():
                target = dest_dir / f"{stem}_{counter}{suffix}"
                counter += 1
        log(f"Move {child} -> {target}")
        if not dry_run:
            shutil.move(str(child), target)

    for folder in sorted(INPUT_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        dest = WORKSPACE_ROOT / folder.name
        if dest.exists():
            for child in sorted(folder.iterdir()):
                move_item(child, dest)
            try:
                folder.rmdir()
            except OSError:
                pass
        else:
            log(f"Move {folder} -> {dest}")
            if not dry_run:
                shutil.move(str(folder), dest)
        moved.append(dest)
    return moved


def run_crop_and_flip(
    target_dirs: Iterable[Path],
    *,
    dry_run: bool = False,
    reporter: Optional[ProgressReporter] = None,
) -> None:
    for folder in target_dirs:
        if not folder.is_dir():
            continue
        if dry_run:
            log(f"[dry-run] Would crop+flip in {folder}")
            continue
        cap_selected_images(folder, max_images=40, reporter=reporter)
        log(f"Crop+Flip in {folder}")
        run_cropflip_bulk([folder], reporter=reporter)


def main(args: argparse.Namespace) -> None:
    dry_run = args.dry_run
    manual_pause = args.manual_tagging and not args.manual_resume
    manual_resume = args.manual_resume
    train_resume = args.train_resume
    skip_prep = manual_resume or train_resume
    reporter = ProgressReporter(run_id=RUN_ID)
    update_run_step("init")
    settings = apply_train_profile(load_settings_from_db())
    cap_fps = int(settings.get("capping_fps", DEFAULT_SETTINGS["capping_fps"]))
    cap_quality = int(settings.get("capping_jpeg_quality", DEFAULT_SETTINGS["capping_jpeg_quality"]))
    target_per_char = int(settings.get("selection_target_per_character", DEFAULT_SETTINGS["selection_target_per_character"]))
    face_quota = int(settings.get("selection_face_quota", DEFAULT_SETTINGS["selection_face_quota"]))
    hamming_threshold = int(settings.get("selection_hamming_threshold", DEFAULT_SETTINGS["selection_hamming_threshold"]))
    hamming_relaxed = int(settings.get("selection_hamming_relaxed", DEFAULT_SETTINGS["selection_hamming_relaxed"]))
    max_output_images = int(settings.get("output_max_images", DEFAULT_SETTINGS["output_max_images"]))
    autotag_general_default = float(settings.get("autotag_general_threshold", DEFAULT_SETTINGS["autotag_general_threshold"]))
    autotag_character_default = float(settings.get("autotag_character_threshold", DEFAULT_SETTINGS["autotag_character_threshold"]))
    autotag_max_tags_default = int(settings.get("autotag_max_tags", DEFAULT_SETTINGS["autotag_max_tags"]))
    autotag_model_default = settings.get("autotag_model_id", DEFAULT_SETTINGS["autotag_model_id"])
    if not INPUT_ROOT.exists() and not skip_prep:
        if dry_run:
            log(f"[dry-run] Input root missing: {INPUT_ROOT}. Skipping processing.")
            update_run_step("done")
            return
        raise FileNotFoundError(f"Source root not found: {INPUT_ROOT}")
    if not dry_run:
        FRAMES_ROOT.mkdir(parents=True, exist_ok=True)
        ARCHIVE_MP4.mkdir(parents=True, exist_ok=True)
        WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
        READY_AUTOTAG.mkdir(parents=True, exist_ok=True)
        FINAL_LORA.mkdir(parents=True, exist_ok=True)
        TRAIN_OUTPUT.mkdir(parents=True, exist_ok=True)
        FLAGS_ROOT.mkdir(parents=True, exist_ok=True)
    if args.autotag and not skip_prep:
        ensure_dir_empty(READY_AUTOTAG, dry_run=dry_run)
    # Ensure training staging is clear before runs
    if not manual_pause:
        ensure_dir_empty(TRAIN_STAGING, dry_run=dry_run)

    if not skip_prep:
        log(f"Step 1: Normalize filenames in {INPUT_ROOT.name}")
        update_run_step("rename")
        if dry_run:
            log(f"[dry-run] Would normalize filenames under {INPUT_ROOT}")
        else:
            normalize_filenames(INPUT_ROOT, reporter=reporter)

    target_dirs = []
    if not skip_prep:
        log("Prepare raw folder in Working")
        ensure_dir_empty(WORKSPACE_RAW, dry_run=dry_run)
        old_selected = WORKSPACE_ROOT / "selected"
        if old_selected.exists() and not dry_run:
            shutil.rmtree(old_selected)

        videos = list(iter_videos(INPUT_ROOT))
        images_only = args.images_only or not videos

        if images_only:
            reason = "flag" if args.images_only else "no videos found"
            log(f"Step 2: Images-only input ({reason}), skip capping/archive")
            update_run_step("images_only")
            move_images_to_raw(INPUT_ROOT, WORKSPACE_RAW, dry_run=dry_run)
        else:
            log(f"Step 2: Capping videos ({cap_fps} fps)")
            update_run_step("cap")
            if dry_run:
                log(f"[dry-run] Would cap {len(videos)} videos to {FRAMES_ROOT} (fps={cap_fps}, jpeg={cap_quality}, facecap={args.facecap})")
            else:
                produced = cap_all_videos(
                    INPUT_ROOT,
                    FRAMES_ROOT,
                    facecap=args.facecap,
                    fps=cap_fps,
                    jpeg_quality=cap_quality,
                    reporter=reporter,
                )
                log(f"Capping complete: {len(produced)} video folders")

            log("Step 2.5: Archive MP4s to archive_mp4 (files only, flat)")
            update_run_step("archive")
            move_videos_flat(videos, INPUT_ROOT, ARCHIVE_MP4, dry_run=dry_run)

            log("Step 2.5: Move capped frames into workspace/raw")
            update_run_step("move_capped")
            move_capping_to_raw(dry_run=dry_run)

        log("Step 2.5: Move remaining source folders into workspace (merge)")
        update_run_step("merge_inputs")
        move_source_dirs_to_working(dry_run=dry_run)

        log("Step 3: Select caps (40 per character, 10 face quota)")
        update_run_step("select")
        if dry_run:
            folders = [p for p in WORKSPACE_RAW.iterdir()] if WORKSPACE_RAW.exists() else []
            log(f"[dry-run] Would run selection on {len(folders)} folders from {WORKSPACE_RAW} -> {WORKING_SELECTED}")
        else:
            run_selection(
                src_root=WORKSPACE_RAW,
                dest_root=WORKING_SELECTED,
                face_quota=face_quota,
                target_per_char=target_per_char,
                hamming_threshold=hamming_threshold,
                hamming_relaxed=hamming_relaxed,
                reporter=reporter,
            )

        log("Step 4: Crop and Flip selected images")
        update_run_step("cropflip")
        target_dirs = (
            [
                p
                for p in WORKING_SELECTED.iterdir()
                if p.is_dir()
                and not p.name.startswith("_")
                and p.name not in {"selected", "raw"}
            ]
            if WORKING_SELECTED.exists()
            else []
        )
        run_crop_and_flip(target_dirs, dry_run=dry_run, reporter=reporter)
        for folder in target_dirs:
            if dry_run:
                log(f"[dry-run] Would cap total outputs in {folder} to {max_output_images}")
            else:
                cap_total_outputs(folder, max_total=max_output_images, reporter=reporter)
    else:
        target_dirs = (
            [
                p
                for p in WORKING_SELECTED.iterdir()
                if p.is_dir()
                and not p.name.startswith("_")
                and p.name not in {"selected", "raw"}
            ]
            if WORKING_SELECTED.exists()
            else []
        )

    if ENABLE_FINAL_MOVE and not train_resume:
        dest_root = READY_AUTOTAG if (args.autotag and not skip_prep) else FINAL_OUTPUT
        log(f"Step 5: Move finished set to {dest_root.name}")
        update_run_step("move_final")
        if not dry_run:
            dest_root.mkdir(parents=True, exist_ok=True)
        for folder in target_dirs:
            preset_marker = folder / ".autochar_preset"
            if preset_marker.exists() and not args.autotag and not dry_run:
                try:
                    preset_marker.unlink()
                except OSError:
                    pass
            dst = dest_root / folder.name
            if dst.exists():
                if dry_run:
                    log(f"[dry-run] Would replace existing destination: {dst}")
                else:
                    log(f"Destination exists, replacing: {dst}")
                    shutil.rmtree(dst, ignore_errors=True)
            log(f"Move {folder} -> {dst}{' [dry-run]' if dry_run else ''}")
            if not dry_run:
                shutil.move(str(folder), dst)

    if args.autotag and not skip_prep:
        if not dry_run:
            TAG_FLAG.write_text("running", encoding="utf-8")
        tag_root = READY_AUTOTAG if ENABLE_FINAL_MOVE else WORKING_SELECTED
        device = "cuda" if args.gpu else "cpu"
        if args.gpu and not dry_run:
            try:
                import torch

                if not torch.cuda.is_available():
                    log("CUDA requested for autotag but unavailable; falling back to CPU.")
                    device = "cpu"
            except Exception:
                log("CUDA check failed for autotag; falling back to CPU.")
                device = "cpu"
        log(f"Step 6: Autotag images in {tag_root} (device={device})")
        update_run_step("autotag")
        if dry_run:
            log("[dry-run] Would autotag folders and promote to final_ready")
        else:
            if args.autochar_preset:
                # Keep DB autochar presets authoritative by pushing the requested preset via env
                os.environ.setdefault("AUTOCHAR_PRESET", args.autochar_preset)
            autotag.tag_folder(
                root=tag_root,
                model_id=args.autotag_model if args.autotag_model is not None else autotag_model_default,
                general_threshold=args.autotag_threshold if args.autotag_threshold is not None else autotag_general_default,
                character_threshold=args.autotag_character_threshold if args.autotag_character_threshold is not None else autotag_character_default,
                max_tags=args.autotag_max_tags if args.autotag_max_tags is not None else autotag_max_tags_default,
                config_path=args.autotag_config,
                device=device,
                autochar_enabled=args.autochar,
                verify_colors=args.tagverify,
            )
        if ENABLE_FINAL_MOVE and not dry_run:
            FINAL_OUTPUT.mkdir(parents=True, exist_ok=True)
            for folder in tag_root.iterdir():
                if not folder.is_dir() or folder.name == "raw":
                    continue
                dst = FINAL_OUTPUT / folder.name
                if dst.exists():
                    shutil.rmtree(dst, ignore_errors=True)
                log(f"Move {folder} -> {dst}")
                shutil.move(str(folder), dst)
        log("Step 6: Autotag done")
        if TAG_FLAG.exists() and not dry_run:
            TAG_FLAG.unlink()
        if manual_pause:
            log("Step 6.5: Manual tagging pause")
            update_run_step("manual_pause")
            return
    if args.train:
        if not train_resume:
            log("Step 6.5: Ready to train")
            update_run_step("ready_to_train")
            return
        if dry_run:
            log("[dry-run] Training requested but skipped (dry-run mode).")
        else:
            TRAIN_FLAG.write_text("running", encoding="utf-8")
            try:
                log("Step 7a: Train init (renew)")
                update_run_step("train_plan")
                total_steps = int(settings.get("trainer_max_train_steps", DEFAULT_SETTINGS["trainer_max_train_steps"]))
                total_epochs = int(settings.get("trainer_epochs", DEFAULT_SETTINGS["trainer_epochs"]))
                run_id = str(os.environ.get("RUN_ID") or "")
                if not run_id:
                    raise RuntimeError("Training requires RUN_ID for reporting/control.")
                dataset_dir = None
                if FINAL_OUTPUT.exists():
                    for folder in sorted(FINAL_OUTPUT.iterdir()):
                        if folder.is_dir() and folder.name.startswith(f"{run_id}_"):
                            dataset_dir = folder
                            break
                if not dataset_dir:
                    raise RuntimeError(f"No dataset found for run {run_id} in {FINAL_OUTPUT}")
                base_model = str(settings.get("trainer_base_model") or "").strip()
                candidate = Path(base_model) if base_model else None
                fallback = BUNDLE_ROOT / "_system" / "models" / "ponyDiffusionV6XL.safetensors"
                if candidate and not candidate.is_absolute():
                    candidate = (BUNDLE_ROOT / "_system" / "models" / candidate).resolve()
                base_model_path = candidate if candidate and candidate.exists() else fallback
                batch_size = int(settings.get("trainer_batch_size", DEFAULT_SETTINGS["trainer_batch_size"]))
                grad_accum = int(settings.get("trainer_grad_accum", DEFAULT_SETTINGS["trainer_grad_accum"]))
                parallel_jobs = max(1, int(os.environ.get("PARALLEL_JOBS", "1")))
                if parallel_jobs > 1 and batch_size > 1:
                    scaled = max(1, batch_size // parallel_jobs)
                    if scaled < batch_size:
                        factor = max(1, batch_size // scaled)
                        batch_size = scaled
                        grad_accum *= factor
                learning_rate = float(settings.get("trainer_learning_rate", DEFAULT_SETTINGS["trainer_learning_rate"]))
                optimizer_name = str(settings.get("trainer_optimizer") or "").strip().lower()
                if not optimizer_name:
                    optimizer_name = "prodigy" if _to_bool(settings.get("trainer_use_prodigy"), False) else "adamw"
                sample_prompts = [
                    str(settings.get("trainer_sample_prompt_1", "front view")).strip(),
                    str(settings.get("trainer_sample_prompt_2", "face close up")).strip(),
                    str(settings.get("trainer_sample_prompt_3", "sitting, smile")).strip(),
                ]
                sample_prompts = [p for p in sample_prompts if p]
                trigger = dataset_dir.name.split("_", 1)[-1] if "_" in dataset_dir.name else dataset_dir.name
                if trigger:
                    prefixed = []
                    for prompt in sample_prompts:
                        if prompt.lower().startswith(trigger.lower()):
                            prefixed.append(prompt)
                        else:
                            prefixed.append(f"{trigger}, {prompt}")
                    sample_prompts = prefixed
                vae_setting = str(settings.get("trainer_vae") or "").strip()
                vae_path = Path(vae_setting) if vae_setting else None
                vae_repo_id = None
                if vae_setting and not (vae_path and vae_path.exists()):
                    vae_repo_id = vae_setting
                train_cfg = LoraTrainConfig(
                    dataset_dir=dataset_dir,
                    output_dir=TRAIN_OUTPUT / dataset_dir.name,
                    base_model_path=base_model_path,
                    vae_path=vae_path if vae_path and vae_path.exists() else None,
                    vae_repo_id=vae_repo_id,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    resolution=int(settings.get("trainer_resolution", DEFAULT_SETTINGS["trainer_resolution"])),
                    num_workers=int(settings.get("trainer_dataloader_workers", DEFAULT_SETTINGS["trainer_dataloader_workers"])),
                    max_steps=total_steps if total_steps > 0 else None,
                    bucket_min_reso=int(settings.get("trainer_bucket_min_reso", DEFAULT_SETTINGS["trainer_bucket_min_reso"])),
                    bucket_max_reso=int(settings.get("trainer_bucket_max_reso", DEFAULT_SETTINGS["trainer_bucket_max_reso"])),
                    bucket_step=int(settings.get("trainer_bucket_step", DEFAULT_SETTINGS["trainer_bucket_step"])),
                    optimizer=optimizer_name or "adamw",
                    optimizer_args=str(settings.get("trainer_optimizer_args") or ""),
                    lr_scheduler=str(settings.get("trainer_lr_scheduler", DEFAULT_SETTINGS["trainer_lr_scheduler"])),
                    mixed_precision=str(settings.get("trainer_mixed_precision", DEFAULT_SETTINGS["trainer_mixed_precision"])),
                    gradient_accumulation_steps=grad_accum,
                    gradient_checkpointing=_to_bool(
                        settings.get("trainer_gradient_checkpointing"),
                        DEFAULT_SETTINGS["trainer_gradient_checkpointing"],
                    ),
                    max_grad_norm=float(settings.get("trainer_max_grad_norm", DEFAULT_SETTINGS["trainer_max_grad_norm"])),
                    weight_decay=float(settings.get("trainer_weight_decay", DEFAULT_SETTINGS["trainer_weight_decay"])),
                    min_snr_gamma=float(settings.get("trainer_min_snr_gamma", DEFAULT_SETTINGS["trainer_min_snr_gamma"])),
                    noise_offset=float(settings.get("trainer_noise_offset", DEFAULT_SETTINGS["trainer_noise_offset"])),
                    cache_latents=_to_bool(settings.get("trainer_cache_latents"), False),
                    cache_latents_to_disk=_to_bool(settings.get("trainer_cache_latents_to_disk"), False),
                    caption_dropout_rate=float(settings.get("trainer_caption_dropout", DEFAULT_SETTINGS["trainer_caption_dropout"])),
                    shuffle_caption=_to_bool(settings.get("trainer_shuffle_caption"), DEFAULT_SETTINGS["trainer_shuffle_caption"]),
                    sample_every_n_epochs=int(settings.get("trainer_sample_every_n_epochs", 1)),
                    save_every_n_epochs=int(settings.get("trainer_save_every_n_epochs", 1)),
                    validation_split=float(
                        settings.get("trainer_validation_split", DEFAULT_SETTINGS["trainer_validation_split"])
                    ),
                    validation_steps=(
                        int(settings.get("trainer_validation_steps", DEFAULT_SETTINGS["trainer_validation_steps"]))
                        or None
                    ),
                    guidance_scale=float(settings.get("trainer_guidance_scale", 3.5)),
                    model_prediction_type=str(settings.get("trainer_model_prediction_type", "epsilon")),
                    timestep_sampling=str(settings.get("trainer_timestep_sampling", "uniform")),
                    sdxl_no_half_vae=_to_bool(settings.get("trainer_sdxl_no_half_vae"), False),
                    vae_fallback_path=BUNDLE_ROOT / "_system" / "models" / "sdxl_vae.safetensors",
                    rank=int(settings.get("trainer_lora_rank", DEFAULT_SETTINGS["trainer_lora_rank"])),
                    lora_alpha=int(settings.get("trainer_lora_alpha", DEFAULT_SETTINGS["trainer_lora_alpha"])),
                    te_rank=int(settings.get("trainer_te_lora_rank", DEFAULT_SETTINGS["trainer_te_lora_rank"])),
                    te_alpha=int(settings.get("trainer_te_lora_alpha", DEFAULT_SETTINGS["trainer_te_lora_alpha"])),
                    clip_skip=int(settings.get("trainer_clip_skip", DEFAULT_SETTINGS.get("trainer_clip_skip", 2))),
                )
                config = TrainConfig(
                    run_id=run_id,
                    total_steps=total_steps if total_steps > 0 else None,
                    total_epochs=total_epochs,
                    sample_prompts=sample_prompts,
                )
                log("Step 7b: Train run (renew)")
                update_run_step("train_run")
                engine = TrainEngine(SdxlLoraAdapter(train_cfg))
                engine.run(config)
                ctrl = fetch_train_control(run_id)
                if ctrl and ctrl.state in {"train_paused", "train_stopped"}:
                    log("Ready to train (paused)")
                    update_run_step("ready_to_train")
                    return
                log("Training done.")
            finally:
                if TRAIN_FLAG.exists():
                    TRAIN_FLAG.unlink()
    update_run_step("done")
    log("Workflow done.")


if __name__ == "__main__":
    try:
        main(parse_args())
    except Exception as exc:
        run_id = os.environ.get("RUN_ID")
        log_path = None
        if run_id:
            log_path = BUNDLE_ROOT / "_system" / "logs" / f"workflow_{run_id}.log"
        stage = LAST_STEP or "workflow"
        error_type, error_code, message = _classify_exception(exc)
        _insert_error_log(
            run_id=run_id,
            component="workflow",
            stage=stage,
            step=stage,
            error_type=error_type,
            error_code=error_code,
            error_message=message,
            error_detail=traceback.format_exc(),
            log_path=log_path,
        )
        raise
