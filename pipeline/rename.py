import os
from pathlib import Path
from typing import Iterable, List, Optional

from pipeline.reporting import ProgressReporter


def _iter_files(root: Path) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            yield Path(dirpath) / filename


def normalize_filenames(root: Path, reporter: Optional[ProgressReporter] = None) -> int:
    """
    Rename files inside each folder to <folder>_<index>.<ext>.
    Returns the number of renamed files.
    """
    files: List[Path] = list(_iter_files(root))
    total = len(files)
    renamed = 0
    if reporter:
        reporter.event("rename", current=0, total=total, message="starting")

    # Group by parent directory to apply per-folder numbering.
    by_dir: dict[Path, List[Path]] = {}
    for path in files:
        by_dir.setdefault(path.parent, []).append(path)

    for folder, paths in sorted(by_dir.items()):
        folder_name = folder.name
        temp_paths: List[tuple[Path, Path]] = []
        for idx, path in enumerate(sorted(paths), start=1):
            ext = path.suffix
            new_name = f"{folder_name}_{idx}{ext}"
            target = folder / new_name
            temp = folder / f".{path.name}.fftmp"
            if path == target:
                continue
            if temp.exists():
                temp.unlink(missing_ok=True)
            path.rename(temp)
            temp_paths.append((temp, target))
        for temp, target in temp_paths:
            if target.exists():
                target.unlink(missing_ok=True)
            temp.rename(target)
            renamed += 1
            if reporter:
                reporter.event("rename", current=renamed, total=total, message=str(target))

    if reporter:
        reporter.event("rename", current=renamed, total=total, message="done")
    return renamed
