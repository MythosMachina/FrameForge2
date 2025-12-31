import re
from pathlib import Path
from typing import Iterable, List, Optional

from PIL import Image

from pipeline.reporting import ProgressReporter


def _save(img: Image.Image, path: Path) -> Path:
    counter = 1
    stem, suffix = path.stem, path.suffix
    while path.exists():
        path = path.with_name(f"{stem}_{counter}{suffix}")
        counter += 1
    img.save(path)
    return path


def _process_image(src: Path, outdir: Path) -> List[Path]:
    base = src.stem
    ext = src.suffix.lower()

    with Image.open(src) as original:
        w, h = original.size
        outputs: List[Path] = []

        orig_path = outdir / f"{base}_original{ext}"
        outputs.append(_save(original, orig_path))

        crops = {
            "top_half": (0, 0, w, h // 2),
            "bottom_half": (0, h // 2, w, h),
            "center": (
                (w - min(w, h)) // 2,
                (h - min(w, h)) // 2,
                (w + min(w, h)) // 2,
                (h + min(w, h)) // 2,
            ),
        }

        for name, box in crops.items():
            cropped = original.crop(box)
            path = outdir / f"{base}_{name}{ext}"
            outputs.append(_save(cropped, path))

    for path in list(outputs):
        with Image.open(path) as img:
            flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
            flip_path = path.with_name(f"{path.stem}_flip{path.suffix}")
            outputs.append(_save(flipped, flip_path))

    return outputs


def run_folder(folder: Path, *, reporter: Optional[ProgressReporter] = None) -> int:
    pattern = re.compile(r"^[1-9][0-9]*\.(jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)
    images = [p for p in sorted(folder.iterdir()) if p.is_file() and pattern.match(p.name)]
    total = len(images)
    processed = 0
    if reporter:
        reporter.event("cropflip", current=0, total=total, message=str(folder))
    for image in images:
        _process_image(image, folder)
        processed += 1
        if reporter:
            reporter.event("cropflip", current=processed, total=total, message=str(image))
    return processed


def run_bulk(target_dirs: Iterable[Path], *, reporter: Optional[ProgressReporter] = None) -> int:
    total = 0
    for folder in target_dirs:
        if not folder.is_dir():
            continue
        total += run_folder(folder, reporter=reporter)
    return total
