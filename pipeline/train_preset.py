import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class PresetConfig:
    mixed_precision: str = "fp16"
    optimizer: str = "AdamW"
    optimizer_args: str = ""
    lr_scheduler: str = "constant"
    learning_rate: float = 1e-4
    text_encoder_lr: Optional[float] = None
    unet_lr: Optional[float] = None
    network_dim: int = 16
    network_alpha: int = 16
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = True
    min_snr_gamma: float = 0.0
    noise_offset: float = 0.0
    cache_latents: bool = False
    cache_latents_to_disk: bool = False
    bucket_reso_steps: int = 64
    min_bucket_reso: int = 256
    max_bucket_reso: int = 1024
    caption_dropout_rate: float = 0.0
    shuffle_caption: bool = True
    sample_every_n_epochs: int = 1
    save_every_n_epochs: int = 1
    guidance_scale: float = 3.5
    model_prediction_type: str = "epsilon"
    sdxl_no_half_vae: bool = False


def _as_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(val: Any, default: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _as_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def load_preset(path: Path) -> PresetConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return PresetConfig(
        mixed_precision=str(data.get("mixed_precision", "fp16")),
        optimizer=str(data.get("optimizer", "AdamW")),
        optimizer_args=str(data.get("optimizer_args", "")),
        lr_scheduler=str(data.get("lr_scheduler", "constant")),
        learning_rate=_as_float(data.get("learning_rate", 1e-4), 1e-4),
        text_encoder_lr=_as_float(data.get("text_encoder_lr"), None) if data.get("text_encoder_lr") else None,
        unet_lr=_as_float(data.get("unet_lr"), None) if data.get("unet_lr") else None,
        network_dim=_as_int(data.get("network_dim", 16), 16),
        network_alpha=_as_int(data.get("network_alpha", 16), 16),
        batch_size=_as_int(data.get("train_batch_size", 1), 1),
        gradient_accumulation_steps=_as_int(data.get("gradient_accumulation_steps", 1), 1),
        gradient_checkpointing=_as_bool(data.get("gradient_checkpointing", True), True),
        min_snr_gamma=_as_float(data.get("min_snr_gamma", 0.0), 0.0),
        noise_offset=_as_float(data.get("noise_offset", 0.0), 0.0),
        cache_latents=_as_bool(data.get("cache_latents", False), False),
        cache_latents_to_disk=_as_bool(data.get("cache_latents_to_disk", False), False),
        bucket_reso_steps=_as_int(data.get("bucket_reso_steps", 64), 64),
        min_bucket_reso=_as_int(data.get("min_bucket_reso", 256), 256),
        max_bucket_reso=_as_int(data.get("max_bucket_reso", 1024), 1024),
        caption_dropout_rate=_as_float(data.get("caption_dropout_rate", 0.0), 0.0),
        shuffle_caption=_as_bool(data.get("shuffle_caption", True), True),
        sample_every_n_epochs=_as_int(data.get("sample_every_n_epochs", 1), 1),
        save_every_n_epochs=_as_int(data.get("save_every_n_epochs", 1), 1),
        guidance_scale=_as_float(data.get("guidance_scale", 3.5), 3.5),
        model_prediction_type=str(data.get("model_prediction_type", "epsilon")),
        sdxl_no_half_vae=_as_bool(data.get("sdxl_no_half_vae", False), False),
    )


def merge_preset_with_settings(preset: PresetConfig, settings: Dict[str, Any]) -> PresetConfig:
    merged = PresetConfig(**preset.__dict__)
    if settings.get("trainer_learning_rate") is not None:
        merged.learning_rate = float(settings["trainer_learning_rate"])
    if settings.get("trainer_batch_size") is not None:
        merged.batch_size = int(settings["trainer_batch_size"])
    if settings.get("trainer_grad_accum") is not None:
        merged.gradient_accumulation_steps = int(settings["trainer_grad_accum"])
    if settings.get("trainer_lora_rank") is not None:
        merged.network_dim = int(settings["trainer_lora_rank"])
    if settings.get("trainer_lora_alpha") is not None:
        merged.network_alpha = int(settings["trainer_lora_alpha"])
    if settings.get("trainer_min_snr_gamma") is not None:
        merged.min_snr_gamma = float(settings["trainer_min_snr_gamma"])
    if settings.get("trainer_noise_offset") is not None:
        merged.noise_offset = float(settings["trainer_noise_offset"])
    if settings.get("trainer_caption_dropout") is not None:
        merged.caption_dropout_rate = float(settings["trainer_caption_dropout"])
    if settings.get("trainer_shuffle_caption") is not None:
        merged.shuffle_caption = bool(settings["trainer_shuffle_caption"])
    if settings.get("trainer_gradient_checkpointing") is not None:
        merged.gradient_checkpointing = bool(settings["trainer_gradient_checkpointing"])
    if settings.get("trainer_optimizer"):
        merged.optimizer = str(settings["trainer_optimizer"])
    if settings.get("trainer_use_prodigy"):
        merged.optimizer = "Prodigy"
    if settings.get("trainer_lr_scheduler"):
        merged.lr_scheduler = str(settings["trainer_lr_scheduler"])
    if settings.get("trainer_bucket_step") is not None:
        merged.bucket_reso_steps = int(settings["trainer_bucket_step"])
    if settings.get("trainer_bucket_min_reso") is not None:
        merged.min_bucket_reso = int(settings["trainer_bucket_min_reso"])
    if settings.get("trainer_bucket_max_reso") is not None:
        merged.max_bucket_reso = int(settings["trainer_bucket_max_reso"])
    return merged
