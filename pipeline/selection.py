from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

from pipeline.reporting import ProgressReporter

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TARGET_PER_CHARACTER = 40
FACE_QUOTA = 10
HAMMING_THRESHOLD = 6
HAMMING_RELAXED = 4


def iter_images(folder: Path) -> Iterable[Path]:
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def character_key(folder_name: str) -> str:
    if "_" in folder_name:
        base, last = folder_name.rsplit("_", 1)
        if last.isdigit():
            return base
    return folder_name


def phash(path: Path, size: int = 8) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size * 4, size * 4), Image.LANCZOS)
    dct = np.fft.fft2(np.asarray(img, dtype=np.float32))
    dct_low = np.real(dct)[:size, :size]
    median = np.median(dct_low)
    bits = (dct_low > median).astype(np.uint8).flatten()
    return bits


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def select_diverse(
    paths: List[Path],
    limit: int,
    seed_hashes: List[np.ndarray] | None = None,
    threshold: int = HAMMING_THRESHOLD,
    relaxed: int = HAMMING_RELAXED,
) -> List[Tuple[Path, np.ndarray]]:
    selected: List[Tuple[Path, np.ndarray]] = []
    used_paths: set[Path] = set()

    def run_with_threshold(thresh: int, seeds: List[np.ndarray]) -> None:
        hashes: List[np.ndarray] = list(seeds)
        nonlocal selected, used_paths
        for p in sorted(paths):
            if p in used_paths:
                continue
            try:
                h = phash(p)
            except Exception:
                continue
            if all(hamming(h, prev_hash) >= thresh for prev_hash in hashes):
                hashes.append(h)
                selected.append((p, h))
                used_paths.add(p)
            if len(selected) >= limit:
                break

    seeds = list(seed_hashes) if seed_hashes else []
    run_with_threshold(threshold, seeds)
    if len(selected) < limit:
        run_with_threshold(relaxed, seeds)
    return selected


def run_selection(
    *,
    src_root: Path,
    dest_root: Path,
    face_quota: int = FACE_QUOTA,
    target_per_char: int = TARGET_PER_CHARACTER,
    hamming_threshold: int = HAMMING_THRESHOLD,
    hamming_relaxed: int = HAMMING_RELAXED,
    reporter: Optional[ProgressReporter] = None,
) -> None:
    if not src_root.exists():
        print(f"[warn] source root not found: {src_root}")
        return
    dest_root.mkdir(parents=True, exist_ok=True)

    def has_direct_images(folder: Path) -> bool:
        return any(child.is_file() and child.suffix.lower() in IMAGE_EXTS for child in folder.iterdir())

    def datasets_from_root(root: Path) -> List[Path]:
        datasets: List[Path] = []
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "00"):
            children = [c for c in sorted(folder.iterdir()) if c.is_dir()]
            if children and not has_direct_images(folder):
                datasets.append(folder)
            else:
                datasets.append(folder)
        return datasets

    datasets = datasets_from_root(src_root)
    total = len(datasets)
    if reporter:
        reporter.event("select", current=0, total=total, message="starting")

    for idx, folder in enumerate(datasets, start=1):
        char = character_key(folder.name)
        all_images: List[Path] = list(iter_images(folder))

        face_imgs = [p for p in all_images if any("face" in part.lower() for part in p.parts)]
        other_imgs = [p for p in all_images if p not in face_imgs]

        def source_key(path: Path) -> str:
            rel = path.relative_to(folder)
            return rel.parts[0] if len(rel.parts) > 1 else "_root"

        def group_by_source(paths: List[Path]) -> dict[str, List[Path]]:
            grouped: dict[str, List[Path]] = {}
            for p in paths:
                grouped.setdefault(source_key(p), []).append(p)
            return {k: sorted(v) for k, v in grouped.items()}

        chosen_pairs: List[Tuple[Path, np.ndarray]] = []

        face_groups = group_by_source(face_imgs)
        face_selected: List[Tuple[Path, np.ndarray]] = []
        face_hashes: List[np.ndarray] = []
        for paths in face_groups.values():
            if len(face_selected) >= face_quota:
                break
            picked = select_diverse(paths, limit=1, seed_hashes=face_hashes, threshold=hamming_threshold, relaxed=hamming_relaxed)
            face_selected.extend(picked)
            face_hashes.extend([h for _, h in picked])
        remaining_face = max(face_quota - len(face_selected), 0)
        if remaining_face > 0:
            all_faces_sorted = sorted(face_imgs)
            extra_faces = select_diverse(all_faces_sorted, limit=remaining_face, seed_hashes=face_hashes, threshold=hamming_threshold, relaxed=hamming_relaxed)
            face_selected.extend(extra_faces)
            face_hashes.extend([h for _, h in extra_faces])
        if len(face_selected) > face_quota:
            face_selected = face_selected[:face_quota]
        chosen_pairs.extend(face_selected)

        remaining = target_per_char - len(chosen_pairs)
        if remaining > 0 and other_imgs:
            other_groups = group_by_source(other_imgs)
            current_hashes = list(face_hashes)
            for paths in other_groups.values():
                if remaining <= 0:
                    break
                picked = select_diverse(paths, limit=1, seed_hashes=current_hashes, threshold=hamming_threshold, relaxed=hamming_relaxed)
                chosen_pairs.extend(picked)
                current_hashes.extend([h for _, h in picked])
                remaining = target_per_char - len(chosen_pairs)

            if remaining > 0:
                sorted_other = sorted(other_imgs)
                third = max(1, len(sorted_other) // 3)
                quadrants = [
                    sorted_other[:third],
                    sorted_other[third:2 * third],
                    sorted_other[2 * third:],
                ]
                for quad in quadrants:
                    if remaining <= 0:
                        break
                    if not quad:
                        continue
                    per_quad_limit = min(8, remaining)
                    sample = random.sample(quad, min(len(quad), per_quad_limit))
                    quad_selected = select_diverse(sample, limit=per_quad_limit, seed_hashes=current_hashes, threshold=hamming_threshold, relaxed=hamming_relaxed)
                    chosen_pairs.extend(quad_selected)
                    current_hashes.extend([h for _, h in quad_selected])
                    remaining = target_per_char - len(chosen_pairs)

        if len(chosen_pairs) < target_per_char:
            missing = target_per_char - len(chosen_pairs)
            chosen_paths = {c[0] for c in chosen_pairs}
            for p in sorted(other_imgs):
                if p in chosen_paths:
                    continue
                chosen_pairs.append((p, np.array([])))
                if len(chosen_pairs) >= target_per_char:
                    break

        if len(chosen_pairs) > target_per_char:
            chosen_pairs = chosen_pairs[:target_per_char]

        chosen = [p for p, _ in chosen_pairs]
        if not chosen:
            print(f"[skip] {char}: no images found")
            if reporter:
                reporter.event("select", current=idx, total=total, message=f"skip {char}")
            continue

        out_dir = dest_root / char
        out_dir.mkdir(parents=True, exist_ok=True)
        for out_idx, src in enumerate(chosen, start=1):
            dest = out_dir / f"{out_idx}{src.suffix.lower()}"
            counter = 1
            while dest.exists():
                dest = out_dir / f"{out_idx}_{counter}{src.suffix.lower()}"
                counter += 1
            shutil.copy2(src, dest)
        print(f"[ok] {char}: copied {len(chosen)} images to {out_dir}")
        if reporter:
            reporter.event(
                "select",
                current=idx,
                total=total,
                message=f"{char} {len(chosen)} images",
            )

    if reporter:
        reporter.event("select", current=total, total=total, message="done")
