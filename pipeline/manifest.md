# FrameForge Renew - Pipeline Manifest

This document defines the pipeline steps, inputs/outputs, and progress events.

## Progress event format
All steps emit structured progress lines to stdout:

```
[progress] {"step":"select","current":3,"total":10,"message":"CharacterA 40 images","level":"info","ts":1710000000}
```

Fields:
- step: pipeline step name (string)
- current: current item index (int, optional)
- total: total items (int, optional)
- message: human readable message (string, optional)
- level: info | warn | error
- ts: unix timestamp (int)

The orchestrator stores these events into `RunPlan.meta` for live UI reporting.

## Steps

### rename
Purpose: Normalize filenames inside each folder.
Inputs: `INBOX/<run>/...`
Outputs: same folders, renamed files.
Module: `pipeline/rename.py`

### cap
Purpose: Extract frames from videos; optionally face crops.
Inputs: `INBOX/<run>/...` (video files)
Outputs: `_system/workflow/capped/...`
Module: `pipeline/capping.py`

### select
Purpose: Select diverse images per character.
Inputs: `_system/workflow/raw/...`
Outputs: `_system/workflow/work/<character>/...`
Module: `pipeline/selection.py`

### cropflip
Purpose: Create crops and flips for training variety.
Inputs: `_system/workflow/work/<character>/...`
Outputs: same folder with additional variants.
Module: `pipeline/augment.py`

### cropflip (limit phase)
Purpose: Enforce per-folder and total image caps.
Inputs: `_system/workflow/work/<character>/...`
Outputs: overflow moved to `_overflow`.
Module: `pipeline/limits.py`

### autotag
Purpose: Write tags for each image.
Inputs: `READY_AUTOTAG` or `OUTPUTS/datasets` (depending on flow)
Outputs: caption `.txt` files.
Module: `autotag.py`

### train
Purpose: Run training with structured metrics and control flags.
Inputs: staged datasets + train config.
Outputs: checkpoints, logs, samples, metrics.
Module: `pipeline/train_engine.py` (adapter-based).
Current adapter: `pipeline/train_lora.py` (SDXL LoRA training).
Config source: `trainer_*` settings from DB.
Base model location (default): `_system/models/ponyDiffusionV6XL.safetensors`.

Train control table:
- `TrainControl` (pause/stop requests and state).

Train metrics table:
- `TrainMetrics` (epoch, step, loss, lr, throughput, ETA).

Train state file:
- `_system/train_state/<run_id>.json` (epoch/step for pause/resume).

Training features:
- Bucketing based on `trainer_bucket_*` settings (min/max/step).
- Loss breakdown stored in `TrainMetrics.raw` (`loss_mse`, `loss_weighted`, optional `snr_mean`).
- Validation split via `trainer_validation_split` and `trainer_validation_steps`.

Samples:
- Saved to `TRAIN_OUTPUT/<run>/samples/` at configured epoch interval.

LoRA scope:
- UNet LoRA always on; Text Encoder LoRA enabled when `trainer_te_lora_rank` > 0.

## Notes
- Step names map to `RunPlan.step` in the database.
- Additional phases should use existing step names and include a `phase` field in meta.
