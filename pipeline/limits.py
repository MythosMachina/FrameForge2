import re
import shutil
from pathlib import Path
from typing import List, Optional

from pipeline.reporting import ProgressReporter

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def cap_selected_images(
    folder: Path,
    *,
    max_images: int = 40,
    reporter: Optional[ProgressReporter] = None,
) -> None:
    numeric = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if not re.fullmatch(r"[1-9][0-9]*", p.stem):
            continue
        numeric.append(p)
    if len(numeric) <= max_images:
        return
    overflow = folder / "_overflow"
    overflow.mkdir(exist_ok=True)
    moved = 0
    for p in numeric[max_images:]:
        dst = overflow / p.name
        counter = 1
        while dst.exists():
            dst = overflow / f"{p.stem}_{counter}{p.suffix.lower()}"
            counter += 1
        shutil.move(str(p), dst)
        moved += 1
    if reporter:
        reporter.event(
            "cropflip",
            message=f"{folder.name} moved {moved} to _overflow",
            extra={"phase": "limit"},
        )


def cap_total_outputs(
    folder: Path,
    *,
    max_total: int = 600,
    reporter: Optional[ProgressReporter] = None,
) -> None:
    images = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if len(images) <= max_total:
        return
    overflow = folder / "_overflow"
    overflow.mkdir(exist_ok=True)
    non_flip = [p for p in images if "flip" not in p.stem]
    flip = [p for p in images if "flip" in p.stem]
    keep: List[Path] = []
    moved = 0
    for lst in (non_flip, flip):
        for p in lst:
            if len(keep) < max_total:
                keep.append(p)
            else:
                dst = overflow / p.name
                counter = 1
                while dst.exists():
                    dst = overflow / f"{p.stem}_{counter}{p.suffix.lower()}"
                    counter += 1
                shutil.move(str(p), dst)
                moved += 1
    if reporter:
        reporter.event(
            "cropflip",
            message=f"{folder.name} trimmed to {len(keep)} (moved {moved})",
            extra={"phase": "limit"},
        )
