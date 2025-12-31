import hashlib
import math
import os
import random
import time
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from pipeline.train_engine import PauseTraining, StopTraining, TrainingAdapter, TrainSession
from pipeline.train_state import load_train_state

try:
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from diffusers.schedulers import DDPMScheduler, EulerAncestralDiscreteScheduler
    from diffusers.training_utils import compute_snr
except Exception as exc:  # pragma: no cover - import guard
    raise RuntimeError("diffusers is required for LoRA training") from exc

try:
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
except Exception as exc:  # pragma: no cover - import guard
    raise RuntimeError("peft is required for LoRA training") from exc

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception as exc:  # pragma: no cover - import guard
    raise RuntimeError("safetensors is required for LoRA export") from exc

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class LoraTrainConfig:
    dataset_dir: Path
    output_dir: Path
    base_model_path: Path
    vae_path: Optional[Path] = None
    vae_repo_id: Optional[str] = None
    vae_fallback_path: Optional[Path] = None
    batch_size: int = 1
    learning_rate: float = 1e-4
    resolution: int = 1024
    num_workers: int = 2
    rank: int = 16
    lora_alpha: int = 0
    te_rank: int = 0
    te_alpha: int = 0
    clip_skip: Optional[int] = None
    max_steps: Optional[int] = None
    bucket_min_reso: int = 0
    bucket_max_reso: int = 0
    bucket_step: int = 0
    optimizer: str = "AdamW"
    optimizer_args: str = ""
    lr_scheduler: str = "constant"
    mixed_precision: str = "fp16"
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = True
    max_grad_norm: float = 0.0
    weight_decay: float = 0.0
    min_snr_gamma: float = 0.0
    zero_terminal_snr: bool = False
    noise_offset: float = 0.0
    cache_latents: bool = False
    cache_latents_to_disk: bool = False
    caption_dropout_rate: float = 0.0
    shuffle_caption: bool = True
    sample_every_n_epochs: int = 1
    save_every_n_epochs: int = 1
    validation_split: float = 0.0
    validation_seed: int = 42
    validation_steps: Optional[int] = None
    guidance_scale: float = 3.5
    model_prediction_type: str = "epsilon"
    timestep_sampling: str = "uniform"
    sdxl_no_half_vae: bool = False


BucketItem = Tuple[Path, str, Tuple[int, int], Tuple[int, int]]


def _round_to_step(value: int, step: int) -> int:
    if step <= 0:
        return value
    return max(step, int(round(value / step) * step))


def _bucket_for(
    width: int,
    height: int,
    *,
    base_reso: int,
    min_reso: int,
    max_reso: int,
    step: int,
) -> Tuple[int, int]:
    if min_reso <= 0 or max_reso <= 0 or step <= 0:
        return (base_reso, base_reso)
    area = base_reso * base_reso
    scale = math.sqrt(area / max(1.0, width * height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    new_w = _round_to_step(new_w, step)
    new_h = _round_to_step(new_h, step)
    new_w = max(min_reso, min(max_reso, new_w))
    new_h = max(min_reso, min(max_reso, new_h))
    return (new_w, new_h)


class BucketedCaptionDataset(Dataset):
    def __init__(
        self,
        root: Path,
        resolution: int,
        *,
        bucket_min: int,
        bucket_max: int,
        bucket_step: int,
        items: Optional[List[BucketItem]] = None,
    ) -> None:
        self.root = root
        self.resolution = resolution
        self.bucket_min = bucket_min
        self.bucket_max = bucket_max
        self.bucket_step = bucket_step
        if items is None:
            items = self._scan_items(root)
        self.items: List[BucketItem] = items
        self.buckets: Dict[Tuple[int, int], List[int]] = {}
        for idx, item in enumerate(self.items):
            bucket = item[3]
            self.buckets.setdefault(bucket, []).append(idx)

    def _scan_items(self, root: Path) -> List[BucketItem]:
        items: List[BucketItem] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            caption_path = path.with_suffix(".txt")
            caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.exists() else ""
            with Image.open(path) as img:
                orig_size = img.size
            bucket_size = _bucket_for(
                orig_size[0],
                orig_size[1],
                base_reso=self.resolution,
                min_reso=self.bucket_min,
                max_reso=self.bucket_max,
                step=self.bucket_step,
            )
            items.append((path, caption, orig_size, bucket_size))
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[Path, torch.Tensor, str, Tuple[int, int], Tuple[int, int]]:
        path, caption, orig_size, bucket_size = self.items[idx]
        target_h, target_w = bucket_size[1], bucket_size[0]
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = TF.resize(
                img,
                [target_h, target_w],
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            )
            tensor = TF.to_tensor(img)
            # VAE expects inputs in [-1, 1].
            tensor = tensor * 2.0 - 1.0
        return path, tensor, caption, orig_size, bucket_size


class BucketBatchSampler(Sampler[List[int]]):
    def __init__(self, buckets: Dict[Tuple[int, int], List[int]], batch_size: int, *, shuffle: bool, seed: int = 42) -> None:
        self.buckets = {key: list(values) for key, values in buckets.items()}
        self.batch_size = max(1, batch_size)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        batches: List[List[int]] = []
        bucket_keys = list(self.buckets.keys())
        if self.shuffle:
            rng.shuffle(bucket_keys)
        for key in bucket_keys:
            indices = list(self.buckets[key])
            if self.shuffle:
                rng.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i : i + self.batch_size]
                if batch:
                    batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        total = 0
        for indices in self.buckets.values():
            total += math.ceil(len(indices) / self.batch_size)
        return total


class LatentCache:
    def __init__(self, root: Path, *, to_disk: bool = False) -> None:
        self.to_disk = to_disk
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.memory: Dict[str, torch.Tensor] = {}

    def _key(self, path: Path) -> str:
        return hashlib.sha256(str(path).encode("utf-8")).hexdigest()

    def get(self, path: Path) -> Optional[torch.Tensor]:
        key = self._key(path)
        if key in self.memory:
            return self.memory[key]
        if self.to_disk:
            file_path = self.root / f"{key}.pt"
            if file_path.exists():
                return torch.load(file_path, map_location="cpu")
        return None

    def set(self, path: Path, latent: torch.Tensor) -> None:
        key = self._key(path)
        if self.to_disk:
            file_path = self.root / f"{key}.pt"
            torch.save(latent.detach().cpu(), file_path)
        else:
            self.memory[key] = latent.detach().cpu()


class SdxlLoraAdapter(TrainingAdapter):
    def __init__(self, config: LoraTrainConfig) -> None:
        self.cfg = config

    def _enable_lora(self, unet: nn.Module, rank: int, alpha: int) -> None:
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha or rank,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            lora_dropout=0.0,
            bias="none",
        )
        unet.add_adapter(config)
        for name, param in unet.named_parameters():
            param.requires_grad = "lora" in name.lower()

    def _enable_text_encoder_lora(self, encoder: nn.Module, rank: int, alpha: int) -> None:
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha or rank,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        encoder.add_adapter(config)
        for name, param in encoder.named_parameters():
            param.requires_grad = "lora" in name.lower()

    def _build_optimizer(self, params, cfg: LoraTrainConfig):
        name = cfg.optimizer.lower()
        if name == "prodigy":
            try:
                from prodigyopt import Prodigy
            except Exception:
                return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            kwargs = {}
            if cfg.optimizer_args:
                for pair in cfg.optimizer_args.split():
                    if "=" not in pair:
                        continue
                    key, value = pair.split("=", 1)
                    try:
                        value_cast = float(value)
                    except ValueError:
                        value_cast = value
                    kwargs[key] = value_cast
            return Prodigy(params, lr=cfg.learning_rate, **kwargs)
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    def _collect_lora_state(self, model: nn.Module, prefix: str) -> Dict[str, torch.Tensor]:
        try:
            state = get_peft_model_state_dict(model, adapter_name="default")
        except Exception:
            state = {k: v for k, v in model.state_dict().items() if "lora_" in k.lower()}
        return {f"{prefix}{k}": v for k, v in state.items()}

    def _load_caption_map(self, dataset_dir: Path) -> Dict[str, str]:
        captions: Dict[str, str] = {}
        if not dataset_dir.exists():
            return captions
        for path in dataset_dir.rglob("*"):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            caption_path = path.with_suffix(".txt")
            if not caption_path.exists():
                continue
            try:
                text = caption_path.read_text(encoding="utf-8").strip()
            except Exception:
                continue
            if not text:
                continue
            rel = str(path.relative_to(dataset_dir))
            captions[rel] = text
        return captions

    def _build_tag_frequency(self, captions: Dict[str, str]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for text in captions.values():
            for raw in text.split(","):
                tag = raw.strip()
                if not tag:
                    continue
                counts[tag] = counts.get(tag, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def _json_or_none(self, payload: object, max_bytes: int = 2_000_000) -> Optional[str]:
        try:
            raw = json.dumps(payload, ensure_ascii=True)
        except Exception:
            return None
        if len(raw.encode("utf-8")) > max_bytes:
            return None
        return raw

    def _save_lora_weights(
        self,
        cfg: LoraTrainConfig,
        *,
        unet: nn.Module,
        text_encoder: Optional[nn.Module],
        text_encoder_2: Optional[nn.Module],
        epoch: int,
        step: int,
        ckpt_name: Optional[str] = None,
        is_final: bool = False,
    ) -> Path:
        state: Dict[str, torch.Tensor] = {}
        state.update(self._collect_lora_state(unet, "unet."))
        if text_encoder is not None:
            state.update(self._collect_lora_state(text_encoder, "text_encoder."))
        if text_encoder_2 is not None:
            state.update(self._collect_lora_state(text_encoder_2, "text_encoder_2."))
        if not state:
            raise RuntimeError("No LoRA weights found to save.")

        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        run_name = cfg.output_dir.name
        if ckpt_name:
            ckpt = cfg.output_dir / ckpt_name
        else:
            ckpt = cfg.output_dir / f"{run_name}_e{epoch:03d}.safetensors"
        captions = self._load_caption_map(cfg.dataset_dir)
        tag_freq = self._build_tag_frequency(captions)
        caption_map_json = self._json_or_none(captions)
        tag_freq_json = self._json_or_none(tag_freq)
        top_tags = list(tag_freq.items())[:200]
        top_tags_json = self._json_or_none(top_tags, max_bytes=200_000)
        metadata = {
            "frameforge": "renew",
            "run_id": str(cfg.output_dir.name),
            "epoch": str(epoch),
            "step": str(step),
            "lora_rank": str(cfg.rank),
            "lora_alpha": str(cfg.lora_alpha or cfg.rank),
        }
        if is_final:
            metadata["final"] = "true"
        if tag_freq_json:
            metadata["ss_tag_frequency"] = tag_freq_json
        if top_tags_json:
            metadata["ff_tag_frequency_top"] = top_tags_json
        if caption_map_json:
            metadata["ff_caption_map"] = caption_map_json
        elif captions:
            metadata["ff_caption_map"] = "truncated"
        safe_save_file(state, str(ckpt), metadata=metadata)
        return ckpt

    def _compute_loss(
        self,
        *,
        noise_pred: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
        noisy_latents: torch.Tensor,
        noise_scheduler: DDPMScheduler,
        cfg: LoraTrainConfig,
        sigmas_all: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        pred_type = (cfg.model_prediction_type or "epsilon").lower()
        model_pred = noise_pred
        use_v_pred = pred_type == "v_prediction"
        if use_v_pred:
            target = noise_scheduler.get_velocity(noisy_latents, noise, timesteps)
        else:
            target = noise

        mse = nn.functional.mse_loss(model_pred.float(), target.float(), reduction="none")
        per_sample = mse.mean(dim=list(range(1, mse.ndim)))
        loss_scalar = per_sample.mean()
        if cfg.min_snr_gamma > 0:
            snr_values = getattr(noise_scheduler, "all_snr", None)
            if snr_values is None:
                snr_values = compute_snr(noise_scheduler, timesteps)
            else:
                snr_values = snr_values.to(device=per_sample.device)[timesteps]
            snr_values = torch.clamp(snr_values, min=1e-6)
            gamma = torch.full_like(snr_values, cfg.min_snr_gamma)
            if use_v_pred:
                snr_weight = torch.minimum(snr_values, gamma) / (snr_values + 1)
            else:
                snr_weight = torch.minimum(snr_values, gamma) / snr_values
            weighted = (per_sample * snr_weight).mean()
            return loss_scalar, weighted, snr_values
        return loss_scalar, loss_scalar, None

    def _sigmas_for_scheduler(
        self,
        noise_scheduler: DDPMScheduler,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        alphas_cumprod = noise_scheduler.alphas_cumprod
        if not torch.is_tensor(alphas_cumprod):
            alphas_cumprod = torch.tensor(alphas_cumprod)
        alphas_cumprod = alphas_cumprod.to(device=device, dtype=dtype)
        sigmas = torch.sqrt((1 - alphas_cumprod) / alphas_cumprod)
        return sigmas

    def _prepare_scheduler_for_custom_training(self, noise_scheduler: DDPMScheduler, device: torch.device) -> None:
        if hasattr(noise_scheduler, "all_snr"):
            return
        alphas_cumprod = noise_scheduler.alphas_cumprod
        if not torch.is_tensor(alphas_cumprod):
            alphas_cumprod = torch.tensor(alphas_cumprod)
        alphas_cumprod = alphas_cumprod.to(device=device)
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        all_snr = (sqrt_alphas_cumprod / sqrt_one_minus_alphas_cumprod) ** 2
        noise_scheduler.all_snr = all_snr.to(device)

    def _fix_noise_scheduler_betas_for_zero_terminal_snr(self, noise_scheduler: DDPMScheduler) -> None:
        betas = noise_scheduler.betas
        if not torch.is_tensor(betas):
            betas = torch.tensor(betas)
        betas = betas.clone()
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_sqrt = torch.sqrt(alphas_bar)
        first = alphas_bar_sqrt[0].clone()
        last = alphas_bar_sqrt[-1].clone()
        alphas_bar_sqrt = alphas_bar_sqrt - last
        alphas_bar_sqrt = alphas_bar_sqrt * (first / (first - last))
        alphas_bar = alphas_bar_sqrt ** 2
        alphas = alphas_bar[1:] / alphas_bar[:-1]
        alphas = torch.cat([alphas_bar[:1], alphas])
        betas = 1.0 - alphas
        noise_scheduler.betas = betas
        noise_scheduler.alphas = alphas
        noise_scheduler.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def _sample_timesteps_sigma(
        self,
        sigmas_all: torch.Tensor,
        batch_size: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        weights = sigmas_all / sigmas_all.sum()
        idx = torch.multinomial(weights, batch_size, replacement=True)
        return idx.to(device=device)

    def _collate(self, batch):
        paths, images, captions, orig_sizes, bucket_sizes = zip(*batch)
        return list(paths), torch.stack(images), list(captions), list(orig_sizes), list(bucket_sizes)

    def _build_split(self, dataset: BucketedCaptionDataset, cfg: LoraTrainConfig):
        if cfg.validation_split <= 0 or len(dataset) < 2:
            return dataset, None
        indices = list(range(len(dataset)))
        rng = random.Random(cfg.validation_seed)
        rng.shuffle(indices)
        split = int(len(indices) * (1.0 - cfg.validation_split))
        if split <= 0 or split >= len(indices):
            return dataset, None
        train_idx = indices[:split]
        val_idx = indices[split:]
        train_items = [dataset.items[i] for i in train_idx]
        val_items = [dataset.items[i] for i in val_idx]
        train_ds = BucketedCaptionDataset(
            dataset.root,
            dataset.resolution,
            bucket_min=dataset.bucket_min,
            bucket_max=dataset.bucket_max,
            bucket_step=dataset.bucket_step,
            items=train_items,
        )
        val_ds = BucketedCaptionDataset(
            dataset.root,
            dataset.resolution,
            bucket_min=dataset.bucket_min,
            bucket_max=dataset.bucket_max,
            bucket_step=dataset.bucket_step,
            items=val_items,
        )
        return train_ds, val_ds

    def _find_resume_checkpoint(self, cfg: LoraTrainConfig) -> Optional[Path]:
        if not cfg.output_dir.exists():
            return None
        candidates = list(cfg.output_dir.glob("lora_step_*.safetensors"))
        if not candidates:
            run_name = cfg.output_dir.name
            candidates = list(cfg.output_dir.glob(f"{run_name}_e*.safetensors"))
        if not candidates:
            return None

        def _key(path: Path) -> Tuple[int, int]:
            name = path.stem
            if name.startswith("lora_step_"):
                try:
                    return (1, int(name.split("_")[-1]))
                except ValueError:
                    return (1, 0)
            match = re.search(r"_e(\d+)$", name)
            if match:
                try:
                    return (0, int(match.group(1)))
                except ValueError:
                    return (0, 0)
            return (0, 0)
        return max(candidates, key=_key)

    def _load_checkpoint(
        self,
        ckpt_path: Path,
        *,
        unet: nn.Module,
        text_encoder: Optional[nn.Module],
        text_encoder_2: Optional[nn.Module],
    ) -> Tuple[int, int]:
        weights = safe_load_file(str(ckpt_path))

        def _strip(prefix: str) -> Dict[str, torch.Tensor]:
            out: Dict[str, torch.Tensor] = {}
            for key, val in weights.items():
                if key.startswith(prefix):
                    out[key[len(prefix) :]] = val
            return out

        unet_state = _strip("unet.")
        if unet_state:
            set_peft_model_state_dict(unet, unet_state, adapter_name="default")
        if text_encoder is not None:
            te_state = _strip("text_encoder.")
            if te_state:
                set_peft_model_state_dict(text_encoder, te_state, adapter_name="default")
        if text_encoder_2 is not None:
            te2_state = _strip("text_encoder_2.")
            if te2_state:
                set_peft_model_state_dict(text_encoder_2, te2_state, adapter_name="default")

        epoch = 0
        step = 0
        name = ckpt_path.stem
        if name.startswith("lora_step_"):
            try:
                step = int(name.split("_")[-1])
            except ValueError:
                step = 0
        else:
            match = re.search(r"_e(\d+)$", name)
            if match:
                try:
                    epoch = int(match.group(1))
                except ValueError:
                    epoch = 0
        return epoch, step

    def _load_lora_weights_into(
        self,
        ckpt_path: Path,
        *,
        unet: nn.Module,
        text_encoder: Optional[nn.Module],
        text_encoder_2: Optional[nn.Module],
    ) -> None:
        weights = safe_load_file(str(ckpt_path))

        def _strip(prefix: str) -> Dict[str, torch.Tensor]:
            out: Dict[str, torch.Tensor] = {}
            for key, val in weights.items():
                if key.startswith(prefix):
                    out[key[len(prefix) :]] = val
            return out

        unet_state = _strip("unet.")
        if unet_state:
            set_peft_model_state_dict(unet, unet_state, adapter_name="default")
        if text_encoder is not None:
            te_state = _strip("text_encoder.")
            if te_state:
                set_peft_model_state_dict(text_encoder, te_state, adapter_name="default")
        if text_encoder_2 is not None:
            te2_state = _strip("text_encoder_2.")
            if te2_state:
                set_peft_model_state_dict(text_encoder_2, te2_state, adapter_name="default")

    def _apply_caption_rules(self, caption: str, cfg: LoraTrainConfig) -> str:
        if cfg.caption_dropout_rate > 0:
            if torch.rand(1).item() < cfg.caption_dropout_rate:
                return ""
        if not cfg.shuffle_caption:
            return caption
        tags = [t.strip() for t in caption.split(",") if t.strip()]
        if len(tags) <= 1:
            return caption
        rng = torch.randperm(len(tags)).tolist()
        shuffled = [tags[i] for i in rng]
        return ", ".join(shuffled)

    def _sample(self, pipe: StableDiffusionXLPipeline, cfg: LoraTrainConfig, epoch: int, prompts: List[str]) -> None:
        if cfg.sample_every_n_epochs <= 0:
            return
        if epoch % cfg.sample_every_n_epochs != 0:
            return
        sample_dir = cfg.output_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        run_name = cfg.output_dir.name
        lora_path = cfg.output_dir / f"{run_name}_e{epoch:03d}.safetensors"
        if not lora_path.exists():
            lora_path = self._save_lora_weights(
                cfg,
                unet=pipe.unet,
                text_encoder=getattr(pipe, "text_encoder", None),
                text_encoder_2=getattr(pipe, "text_encoder_2", None),
                epoch=epoch,
                step=0,
            )

        sample_pipe = StableDiffusionXLPipeline.from_single_file(
            cfg.base_model_path,
            torch_dtype=pipe.unet.dtype,
        )
        vae_dtype = sample_pipe.dtype
        if cfg.sdxl_no_half_vae and sample_pipe.device.type == "cuda":
            vae_dtype = torch.float32
        if cfg.vae_path and cfg.vae_path.exists():
            sample_pipe.vae = AutoencoderKL.from_single_file(cfg.vae_path, torch_dtype=vae_dtype)
        elif cfg.vae_fallback_path and cfg.vae_fallback_path.exists():
            sample_pipe.vae = AutoencoderKL.from_single_file(cfg.vae_fallback_path, torch_dtype=vae_dtype)
        elif cfg.vae_repo_id:
            sample_pipe.vae = AutoencoderKL.from_pretrained(cfg.vae_repo_id, torch_dtype=vae_dtype)
        sample_pipe.to(pipe.device)
        if not isinstance(sample_pipe.scheduler, EulerAncestralDiscreteScheduler):
            sample_pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(sample_pipe.scheduler.config)

        self._enable_lora(sample_pipe.unet, cfg.rank, cfg.lora_alpha)
        if cfg.te_rank and cfg.te_rank > 0:
            if getattr(sample_pipe, "text_encoder", None) is not None:
                self._enable_text_encoder_lora(sample_pipe.text_encoder, cfg.te_rank, cfg.te_alpha)
            if getattr(sample_pipe, "text_encoder_2", None) is not None:
                self._enable_text_encoder_lora(sample_pipe.text_encoder_2, cfg.te_rank, cfg.te_alpha)
        self._load_lora_weights_into(
            lora_path,
            unet=sample_pipe.unet,
            text_encoder=getattr(sample_pipe, "text_encoder", None),
            text_encoder_2=getattr(sample_pipe, "text_encoder_2", None),
        )
        sample_pipe.unet.eval()
        if getattr(sample_pipe, "text_encoder", None) is not None:
            sample_pipe.text_encoder.eval()
        if getattr(sample_pipe, "text_encoder_2", None) is not None:
            sample_pipe.text_encoder_2.eval()
        sample_pipe.vae.eval()

        generator = torch.Generator(device=pipe.device).manual_seed(1234)
        with torch.no_grad():
            for idx, prompt in enumerate(prompts, start=1):
                result = sample_pipe(
                    prompt,
                    num_inference_steps=30,
                    guidance_scale=cfg.guidance_scale,
                    clip_skip=cfg.clip_skip,
                    generator=generator,
                    output_type="pil",
                )
                image = result.images[0]
                image.save(sample_dir / f"sample_e{epoch:03d}_{idx:02d}.png")

    def _encode_prompt(
        self,
        pipe: StableDiffusionXLPipeline,
        captions: List[str],
        *,
        device: torch.device,
        dtype: torch.dtype,
        use_autocast: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            result = pipe.encode_prompt(
                captions,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
                clip_skip=self.cfg.clip_skip,
            )
        if isinstance(result, tuple):
            if len(result) < 2:
                raise RuntimeError("encode_prompt returned unexpected tuple length")
            if len(result) >= 4:
                return result[0], result[2]
            if len(result) == 3:
                return result[0], result[2]
            return result[0], result[1]
        raise RuntimeError("encode_prompt returned unexpected result type")

    def _build_add_time_ids(
        self,
        pipe: StableDiffusionXLPipeline,
        orig_sizes: List[Tuple[int, int]],
        target_sizes: List[Tuple[int, int]],
        pooled: Optional[torch.Tensor],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        proj_dim = None
        if pooled is not None and pooled.ndim >= 2:
            proj_dim = int(pooled.shape[-1])
        if proj_dim is None:
            add_dim = int(pipe.unet.config.addition_time_embed_dim)
            proj_dim = int(pipe.unet.add_embedding.linear_1.in_features - add_dim * 6)
        add_time_ids = []
        for (w, h), (tw, th) in zip(orig_sizes, target_sizes):
            add_time_ids.append(
                pipe._get_add_time_ids(
                    (int(w), int(h)),
                    (0, 0),
                    (int(tw), int(th)),
                    dtype=pooled.dtype if pooled is not None else torch.float32,
                    text_encoder_projection_dim=proj_dim,
                )
            )
        if not add_time_ids:
            return torch.empty((0, 6), device=device, dtype=pooled.dtype if pooled is not None else torch.float32)
        return torch.cat(add_time_ids, dim=0).to(device)

    def _run_validation(
        self,
        pipe: StableDiffusionXLPipeline,
        val_loader: DataLoader,
        noise_scheduler: DDPMScheduler,
        device: torch.device,
        dtype: torch.dtype,
        cfg: LoraTrainConfig,
        sigmas_all: torch.Tensor,
        *,
        use_autocast: bool,
    ) -> Optional[float]:
        if val_loader is None:
            return None
        unet = pipe.unet
        te1 = getattr(pipe, "text_encoder", None)
        te2 = getattr(pipe, "text_encoder_2", None)
        unet_was_train = unet.training
        te1_was_train = te1.training if te1 is not None else False
        te2_was_train = te2.training if te2 is not None else False
        unet.eval()
        if te1 is not None:
            te1.eval()
        if te2 is not None:
            te2.eval()
        total_loss = 0.0
        steps = 0
        with torch.no_grad():
            for batch in val_loader:
                paths, images, captions, orig_sizes, bucket_sizes = batch
                images = images.to(device=device, dtype=pipe.vae.dtype)
                latents = pipe.vae.encode(images).latent_dist.sample()
                latents = latents * pipe.vae.config.scaling_factor
                noise = torch.randn_like(latents)
                if cfg.noise_offset:
                    noise = noise + cfg.noise_offset * torch.randn_like(noise)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                clean_captions = [self._apply_caption_rules(c, cfg) for c in captions]
                prompt_embeds, pooled = self._encode_prompt(
                    pipe,
                    clean_captions,
                    device=device,
                    dtype=dtype,
                    use_autocast=use_autocast,
                )
                orig_sizes = [(int(w), int(h)) for w, h in orig_sizes]
                target_sizes = [(int(w), int(h)) for w, h in bucket_sizes]
                add_time_ids = self._build_add_time_ids(
                    pipe,
                    orig_sizes,
                    target_sizes,
                    pooled,
                    device=device,
                )
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": add_time_ids},
                ).sample
                _, weighted_loss, _ = self._compute_loss(
                    noise_pred=noise_pred,
                    noise=noise,
                    timesteps=timesteps,
                    noisy_latents=noisy_latents,
                    noise_scheduler=noise_scheduler,
                    cfg=cfg,
                    sigmas_all=sigmas_all,
                )
                total_loss += float(weighted_loss.detach().cpu())
                steps += 1
                if cfg.validation_steps and steps >= cfg.validation_steps:
                    break
        if unet_was_train:
            unet.train()
        if te1 is not None and te1_was_train:
            te1.train()
        if te2 is not None and te2_was_train:
            te2.train()
        if steps == 0:
            return None
        return total_loss / steps

    def run(self, session: TrainSession) -> None:
        cfg = self.cfg
        if not cfg.base_model_path.exists():
            raise RuntimeError(f"Base model missing: {cfg.base_model_path}")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        if device.type == "cuda":
            if cfg.mixed_precision.lower() == "bf16":
                dtype = torch.bfloat16
            elif cfg.mixed_precision.lower() == "fp16":
                dtype = torch.float16

        dataset = BucketedCaptionDataset(
            cfg.dataset_dir,
            cfg.resolution,
            bucket_min=cfg.bucket_min_reso,
            bucket_max=cfg.bucket_max_reso,
            bucket_step=cfg.bucket_step,
        )
        if not dataset.items:
            raise RuntimeError(f"Training dataset is empty: {cfg.dataset_dir}")
        train_dataset, val_dataset = self._build_split(dataset, cfg)
        train_sampler = BucketBatchSampler(
            train_dataset.buckets,
            cfg.batch_size,
            shuffle=True,
            seed=cfg.validation_seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=max(0, cfg.num_workers),
            pin_memory=torch.cuda.is_available(),
            collate_fn=self._collate,
        )
        val_loader = None
        if val_dataset is not None and len(val_dataset) > 0:
            val_sampler = BucketBatchSampler(
                val_dataset.buckets,
                cfg.batch_size,
                shuffle=False,
                seed=cfg.validation_seed,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_sampler=val_sampler,
                num_workers=max(0, cfg.num_workers),
                pin_memory=torch.cuda.is_available(),
                collate_fn=self._collate,
            )

        pipe = StableDiffusionXLPipeline.from_single_file(
            cfg.base_model_path,
            torch_dtype=dtype,
        )
        vae_dtype = dtype
        if cfg.sdxl_no_half_vae and device.type == "cuda":
            vae_dtype = torch.float32
        vae_candidate = None
        if cfg.vae_path and cfg.vae_path.exists():
            vae_candidate = cfg.vae_path
        elif cfg.vae_fallback_path and cfg.vae_fallback_path.exists():
            vae_candidate = cfg.vae_fallback_path
        if vae_candidate is not None:
            pipe.vae = AutoencoderKL.from_single_file(vae_candidate, torch_dtype=vae_dtype).to(device)
        elif cfg.vae_repo_id:
            pipe.vae = AutoencoderKL.from_pretrained(
                cfg.vae_repo_id,
                torch_dtype=vae_dtype,
            ).to(device)
        elif cfg.sdxl_no_half_vae and device.type == "cuda":
            pipe.vae.to(torch.float32)
        pipe.to(device)
        if device.type == "cuda":
            parallel_jobs = max(1, int(os.environ.get("PARALLEL_JOBS", "1")))
            total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
            low_vram = parallel_jobs > 1 or total_gb < 20.0
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                if low_vram:
                    try:
                        pipe.enable_attention_slicing()
                    except Exception:
                        pass
            if low_vram:
                try:
                    pipe.enable_vae_slicing()
                    pipe.enable_vae_tiling()
                except Exception:
                    pass
        pipe.set_progress_bar_config(disable=True)
        noise_scheduler = DDPMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            num_train_timesteps=1000,
            clip_sample=False,
        )
        if cfg.zero_terminal_snr:
            self._fix_noise_scheduler_betas_for_zero_terminal_snr(noise_scheduler)
        self._prepare_scheduler_for_custom_training(noise_scheduler, device=device)
        sigmas_all = self._sigmas_for_scheduler(noise_scheduler, device=device, dtype=torch.float32)
        unet = pipe.unet
        self._enable_lora(unet, cfg.rank, cfg.lora_alpha)
        unet.train()
        if cfg.gradient_checkpointing:
            unet.enable_gradient_checkpointing()
        train_params = list(filter(lambda p: p.requires_grad, unet.parameters()))
        if cfg.te_rank and cfg.te_rank > 0:
            if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
                self._enable_text_encoder_lora(pipe.text_encoder, cfg.te_rank, cfg.te_alpha)
                pipe.text_encoder.train()
                train_params += list(filter(lambda p: p.requires_grad, pipe.text_encoder.parameters()))
            if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
                self._enable_text_encoder_lora(pipe.text_encoder_2, cfg.te_rank, cfg.te_alpha)
                pipe.text_encoder_2.train()
                train_params += list(filter(lambda p: p.requires_grad, pipe.text_encoder_2.parameters()))
        use_amp = device.type == "cuda" and cfg.mixed_precision.lower() == "fp16"
        use_autocast = device.type == "cuda" and cfg.mixed_precision.lower() in {"fp16", "bf16"}
        if use_amp and dtype == torch.float16:
            for param in train_params:
                if param.dtype == torch.float16:
                    param.data = param.data.float()
        optim = self._build_optimizer(train_params, cfg)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        state = load_train_state(session.config.run_id, session.config.state_path)
        start_epoch = int(state.get("epoch", 0)) if state else 0
        start_step = int(state.get("step", 0)) if state else 0

        total_steps = session.config.total_steps
        total_epochs = session.config.total_epochs or 1
        steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.gradient_accumulation_steps)))
        if cfg.max_steps and cfg.max_steps > 0:
            max_steps = cfg.max_steps
            max_epochs_cap = max_steps // steps_per_epoch
            if max_epochs_cap < 1:
                max_epochs_cap = 1
            total_epochs = min(total_epochs, max_epochs_cap)
        else:
            max_steps = total_steps or (steps_per_epoch * total_epochs)
        session.config.total_epochs = total_epochs
        session.config.total_steps = max_steps
        global_step = start_step
        scheduler = None
        if cfg.lr_scheduler.lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max_steps)
        resume_ckpt = self._find_resume_checkpoint(cfg)
        if resume_ckpt:
            ckpt_epoch, ckpt_step = self._load_checkpoint(
                resume_ckpt,
                unet=unet,
                text_encoder=getattr(pipe, "text_encoder", None),
                text_encoder_2=getattr(pipe, "text_encoder_2", None),
            )
            if start_epoch <= 0:
                start_epoch = ckpt_epoch
            if start_step <= 0:
                global_step = ckpt_step
        if start_epoch <= 0:
            start_epoch = 1
        latent_cache = None
        if cfg.cache_latents:
            latent_cache = LatentCache(cfg.output_dir / "latents", to_disk=cfg.cache_latents_to_disk)
        sample_prompts = session.config.sample_prompts or []

        for epoch in range(1, total_epochs + 1):
            if epoch < start_epoch:
                continue
            epoch_loss = 0.0
            epoch_steps = 0
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            micro_step = 0
            accum_mse = 0.0
            accum_weighted = 0.0
            accum_snr = 0.0
            accum_samples = 0
            step_start = time.perf_counter()
            ema_step_time = None
            for batch_idx, batch in enumerate(train_loader, start=1):
                if global_step >= max_steps:
                    break
                paths, images, captions, orig_sizes, bucket_sizes = batch
                images = images.to(device=device, dtype=pipe.vae.dtype)
                cached_latents = None
                if latent_cache:
                    cached_list = []
                    all_cached = True
                    for p in paths:
                        cached = latent_cache.get(Path(p))
                        if cached is None:
                            all_cached = False
                            break
                        cached_list.append(cached)
                    if all_cached and cached_list:
                        cached_latents = torch.cat([c.to(device) for c in cached_list], dim=0)
                if cached_latents is not None:
                    latents = cached_latents
                else:
                    latents = pipe.vae.encode(images).latent_dist.sample()
                    latents = latents * pipe.vae.config.scaling_factor
                    if latent_cache:
                        for idx, p in enumerate(paths):
                            latent_cache.set(Path(p), latents[idx : idx + 1])
                noise = torch.randn_like(latents)
                if cfg.noise_offset:
                    noise = noise + cfg.noise_offset * torch.randn_like(noise)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                clean_captions = [self._apply_caption_rules(c, cfg) for c in captions]
                prompt_embeds, pooled = self._encode_prompt(
                    pipe,
                    clean_captions,
                    device=device,
                    dtype=dtype,
                    use_autocast=use_autocast,
                )
                orig_sizes = [(int(w), int(h)) for w, h in orig_sizes]
                target_sizes = [(int(w), int(h)) for w, h in bucket_sizes]
                add_time_ids = self._build_add_time_ids(
                    pipe,
                    orig_sizes,
                    target_sizes,
                    pooled,
                    device=device,
                )

                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                    noise_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=prompt_embeds,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": add_time_ids},
                    ).sample
                    mse_loss, weighted_loss, snr = self._compute_loss(
                        noise_pred=noise_pred,
                        noise=noise,
                        timesteps=timesteps,
                        noisy_latents=noisy_latents,
                        noise_scheduler=noise_scheduler,
                        cfg=cfg,
                        sigmas_all=sigmas_all,
                    )
                    loss = weighted_loss
                    if cfg.gradient_accumulation_steps > 1:
                        loss = loss / cfg.gradient_accumulation_steps

                micro_step += 1
                if micro_step % cfg.gradient_accumulation_steps == 1:
                    optim.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                accum_mse += float(mse_loss.detach().cpu())
                accum_weighted += float(weighted_loss.detach().cpu())
                if snr is not None:
                    accum_snr += float(snr.mean().detach().cpu())
                accum_samples += images.shape[0]
                if micro_step % cfg.gradient_accumulation_steps == 0:
                    if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                        if use_amp:
                            scaler.unscale_(optim)
                        torch.nn.utils.clip_grad_norm_(train_params, cfg.max_grad_norm)
                    if use_amp:
                        scaler.step(optim)
                        scaler.update()
                    else:
                        optim.step()
                    if scheduler:
                        scheduler.step()
                    global_step += 1
                    batch_time = (time.perf_counter() - step_start) * 1000.0
                    step_start = time.perf_counter()
                    avg_mse = accum_mse / max(1, cfg.gradient_accumulation_steps)
                    avg_weighted = accum_weighted / max(1, cfg.gradient_accumulation_steps)
                    epoch_steps += 1
                    epoch_loss += avg_weighted
                    samples_per_sec = 0.0
                    if batch_time > 0:
                        samples_per_sec = (accum_samples * 1000.0) / batch_time
                    step_time_sec = batch_time / 1000.0
                    if ema_step_time is None:
                        ema_step_time = step_time_sec
                    else:
                        ema_step_time = (ema_step_time * 0.9) + (step_time_sec * 0.1)
                    eta_sec = max(0.0, (max_steps - global_step) * ema_step_time)
                    extra_raw = {
                        "loss_mse": avg_mse,
                        "loss_weighted": avg_weighted,
                    }
                    if accum_snr > 0:
                        extra_raw["snr_mean"] = accum_snr / max(1, cfg.gradient_accumulation_steps)
                    try:
                        session.report_step(
                            step=global_step,
                            total=max_steps,
                            epoch=epoch,
                            loss=float(avg_weighted),
                            lr=float(optim.param_groups[0]["lr"]),
                            samples_per_sec=samples_per_sec,
                            batch_time_ms=batch_time,
                            eta_sec=eta_sec,
                            extra_raw=extra_raw,
                        )
                    except (PauseTraining, StopTraining):
                        ckpt = cfg.output_dir / f"lora_step_{global_step}.pt"
                        torch.save(
                            {
                                "unet": unet.state_dict(),
                                "text_encoder": pipe.text_encoder.state_dict() if getattr(pipe, "text_encoder", None) else None,
                                "text_encoder_2": pipe.text_encoder_2.state_dict() if getattr(pipe, "text_encoder_2", None) else None,
                                "optimizer": optim.state_dict(),
                                "scheduler": scheduler.state_dict() if scheduler else None,
                                "epoch": epoch,
                                "step": global_step,
                            },
                            ckpt,
                        )
                        raise
                    accum_mse = 0.0
                    accum_weighted = 0.0
                    accum_snr = 0.0
                    accum_samples = 0
            if epoch_steps:
                avg_loss = epoch_loss / epoch_steps
                session.report_epoch(epoch=epoch, total=total_epochs, loss=avg_loss)
                if cfg.save_every_n_epochs and epoch % cfg.save_every_n_epochs == 0:
                    self._save_lora_weights(
                        cfg,
                        unet=unet,
                        text_encoder=getattr(pipe, "text_encoder", None),
                        text_encoder_2=getattr(pipe, "text_encoder_2", None),
                        epoch=epoch,
                        step=global_step,
                    )
                if val_loader is not None:
                    val_loss = self._run_validation(
                        pipe,
                        val_loader,
                        noise_scheduler,
                        device,
                        dtype,
                        cfg,
                        sigmas_all,
                        use_autocast=use_autocast,
                    )
                    if val_loss is not None:
                        session.report_validation(epoch=epoch, loss=val_loss)
                if sample_prompts:
                    self._sample(pipe, cfg, epoch, sample_prompts)
            if global_step >= max_steps:
                break

        # Save a final checkpoint without epoch suffix for downstream consumers.
        run_name = cfg.output_dir.name
        self._save_lora_weights(
            cfg,
            unet=unet,
            text_encoder=getattr(pipe, "text_encoder", None),
            text_encoder_2=getattr(pipe, "text_encoder_2", None),
            epoch=total_epochs,
            step=global_step,
            ckpt_name=f"{run_name}.safetensors",
            is_final=True,
        )
