from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional, Set

from app.config.database_config import get_database_config

from app.services.interpreter.metadata import FileMetadata

logger = logging.getLogger(__name__)


def is_path_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except Exception as exc:
        logger.debug("is_path_under: suppressed error: %s", exc)
        return False


def discover_data_file_paths(
    *,
    data_dir: str | Path,
    output_dir: Optional[str | Path] = None,
) -> List[str]:
    data_dir_path = Path(data_dir).resolve()
    if not data_dir_path.exists():
        raise ValueError(f"Data directory does not exist: {data_dir}")

    runtime_excluded_roots: List[Path] = []
    try:
        db_root = Path(get_database_config().db_root).resolve()
        if is_path_under(db_root, data_dir_path):
            runtime_excluded_roots.append(db_root)
    except Exception as e:
        logger.warning("Failed to resolve DB_ROOT for input discovery exclusion: %s", e)

    for legacy_name in ("databases", "evidence"):
        legacy_root = (data_dir_path / legacy_name).resolve()
        if legacy_root.exists():
            runtime_excluded_roots.append(legacy_root)

    if output_dir:
        try:
            output_dir_path = Path(output_dir).resolve()
            if is_path_under(output_dir_path, data_dir_path):
                runtime_excluded_roots.append(output_dir_path)
        except Exception as e:
            logger.warning("Failed to resolve output_dir for input discovery exclusion: %s", e)

    unique_roots: List[Path] = []
    seen_roots: Set[str] = set()
    for root in runtime_excluded_roots:
        key = root.as_posix().lower()
        if key in seen_roots:
            continue
        seen_roots.add(key)
        unique_roots.append(root)
    runtime_excluded_roots = unique_roots

    discovered_files = sorted(
        [p for p in data_dir_path.rglob("*") if p.is_file()],
        key=lambda p: p.as_posix().lower(),
    )
    if runtime_excluded_roots:
        filtered_files: List[Path] = []
        excluded_count = 0
        for file_path in discovered_files:
            if any(is_path_under(file_path, root) for root in runtime_excluded_roots):
                excluded_count += 1
                continue
            filtered_files.append(file_path)
        discovered_files = filtered_files
        if excluded_count > 0:
            logger.info(
                "Input discovery excluded runtime files: excluded=%s | roots=%s",
                excluded_count,
                ", ".join(root.as_posix() for root in runtime_excluded_roots),
            )

    data_file_paths = [
        str(f)
        for f in discovered_files
        if f.suffix.lower() != ".zip"
        and not any(keyword in f.name.lower() for keyword in ["readme", "license", "changelog"])
    ]
    return data_file_paths


def build_lightweight_metadata(file_paths: Iterable[str | Path]) -> List[FileMetadata]:
    metadata_list: List[FileMetadata] = []
    for fp in file_paths:
        try:
            p = Path(fp)
            size = p.stat().st_size if p.exists() else 0
            metadata_list.append(
                FileMetadata(
                    filename=p.name,
                    file_path=str(p),
                    file_extension=p.suffix.lower(),
                    file_size_bytes=size,
                )
            )
        except Exception as e:
            logger.warning("Failed to stat file for metadata: %s (%s)", fp, e)
    return metadata_list
