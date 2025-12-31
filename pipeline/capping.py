import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional
from urllib.request import urlretrieve

import numpy as np
from PIL import Image

from pipeline.reporting import ProgressReporter

VIDEO_EXTS = {".mp4", ".mov", ".mkv"}
FPS = 8
JPEG_QUALITY = 2
FACE_SAMPLE_STRIDE = 3
MAX_FACE_CROPS = 200
FACE_PAD_RATIO = 0.2
FACE_MODEL_URL = "https://github.com/YapaLab/yolo-face/releases/download/v0.0.0/yolov12n-face.pt"


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float


def iter_videos(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            yield path


def cap_video(src: Path, out_dir: Path, fps: int = FPS, jpeg_quality: int = JPEG_QUALITY) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        print(f"[skip] frames already exist: {out_dir}")
        return

    output_pattern = out_dir / "%06d.jpg"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "warning",
        "-i",
        str(src),
        "-vf",
        f"fps={fps}",
        "-qscale:v",
        str(jpeg_quality),
        str(output_pattern),
    ]
    print(f"[cap ] {src} -> {out_dir}")
    subprocess.run(cmd, check=True)


def ensure_face_model(models_root: Path) -> Optional[Path]:
    dest = models_root / "face" / "yolov12n-face.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    try:
        print(f"[face] downloading face model to {dest}")
        urlretrieve(FACE_MODEL_URL, dest)
        return dest
    except Exception as exc:
        print(f"[face] download failed: {exc}")
        return None


def load_face_detector(models_root: Path):
    try:
        from ultralytics import YOLO
    except Exception:
        return None
    model_path = ensure_face_model(models_root)
    if model_path is None:
        return None
    try:
        return YOLO(model_path)
    except Exception as exc:
        print(f"[face] failed to load detector: {exc}")
        return None


def detect_faces(detector, image: Image.Image) -> list[Box]:
    if detector is None:
        return []
    results = detector.predict(np.array(image), verbose=False)
    boxes: list[Box] = []
    for r in results:
        if not hasattr(r, "boxes"):
            continue
        for b in r.boxes:
            if b.conf is not None and float(b.conf) < 0.25:
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            boxes.append(Box(x1, y1, x2, y2))
    return boxes


def crop_faces(
    detector,
    frames_dir: Path,
    *,
    stride: int = FACE_SAMPLE_STRIDE,
    max_crops: int = MAX_FACE_CROPS,
) -> int:
    face_dir = frames_dir / "face"
    face_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    frames = sorted(
        p
        for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    for idx, frame_path in enumerate(frames):
        if idx % stride != 0:
            continue
        if written >= max_crops:
            break
        try:
            img = Image.open(frame_path)
        except Exception:
            continue
        boxes = detect_faces(detector, img)
        for b in boxes:
            if written >= max_crops:
                break
            w, h = img.size
            pad_x = (b.x2 - b.x1) * FACE_PAD_RATIO
            pad_y = (b.y2 - b.y1) * FACE_PAD_RATIO
            x1 = max(0, int(b.x1 - pad_x))
            y1 = max(0, int(b.y1 - pad_y))
            x2 = min(w, int(b.x2 + pad_x))
            y2 = min(h, int(b.y2 + pad_y))
            crop = img.crop((x1, y1, x2, y2))
            out_name = face_dir / f"{frame_path.stem}_face{written + 1}{frame_path.suffix.lower()}"
            try:
                crop.save(out_name)
                written += 1
            except Exception:
                continue
    return written


def cap_all(
    source_root: Path,
    capping_root: Path,
    *,
    facecap: bool = False,
    fps: int = FPS,
    jpeg_quality: int = JPEG_QUALITY,
    models_root: Optional[Path] = None,
    reporter: Optional[ProgressReporter] = None,
) -> List[Path]:
    produced: List[Path] = []
    models_root = models_root or (Path(__file__).resolve().parents[1] / "_system" / "models")
    detector = load_face_detector(models_root) if facecap else None
    videos = list(iter_videos(source_root))
    total = len(videos)
    if reporter:
        reporter.event("cap", current=0, total=total, message="starting")
    for idx, video in enumerate(sorted(videos), start=1):
        rel_parent = video.parent.relative_to(source_root)
        out_dir = capping_root / rel_parent / video.stem
        cap_video(video, out_dir, fps=fps, jpeg_quality=jpeg_quality)
        crops = 0
        if facecap:
            crops = crop_faces(detector, out_dir)
            if crops:
                print(f"[face] {video} -> {crops} crops")
        produced.append(out_dir)
        if reporter:
            reporter.event(
                "cap",
                current=idx,
                total=total,
                message=str(video),
                extra={"face_crops": crops},
            )
    if reporter:
        reporter.event("cap", current=total, total=total, message="done")
    return produced
