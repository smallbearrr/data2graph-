from __future__ import annotations

import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel, Field

from ...config.decomposer_config import get_decomposer_settings
from app.services.llm.llm_gateway import LLMGateway
from ..interpreter.metadata.data_inventory import build_lightweight_metadata, discover_data_file_paths
from ..interpreter.metadata import FileMetadata
from ..llm.llm_gateway import LLMGateway

logger = logging.getLogger(__name__)

_TABLE_EXTENSIONS = {".csv", ".tsv"}
_JSON_EXTENSIONS = {".json"}
_TEXT_EXTENSIONS = {".txt", ".md", ".rst"}


class StructuredPreview(BaseModel):
    path: str
    kind: str
    row_count_preview: Optional[int] = None
    columns: List[str] = Field(default_factory=list)
    sample_rows: List[Dict[str, Any]] = Field(default_factory=list)
    top_level_type: Optional[str] = None
    top_level_keys: List[str] = Field(default_factory=list)
    sample_items: List[Any] = Field(default_factory=list)
    preview_lines: List[str] = Field(default_factory=list)


class DirectoryGroupSummary(BaseModel):
    group: str
    file_count: int
    total_size_bytes: int
    extensions: Dict[str, int] = Field(default_factory=dict)


class RepresentativeFile(BaseModel):
    path: str
    group: str
    extension: str
    size_bytes: int


class PreflightProfile(BaseModel):
    file_inventory: Dict[str, Any]
    directory_groups: List[DirectoryGroupSummary]
    structured_previews: List[StructuredPreview]
    representative_files: List[RepresentativeFile]
    profiling_notes: List[str] = Field(default_factory=list)


def _safe_decode_text(path: Path, max_chars: int = 4000) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(path, "r", encoding=encoding, errors="replace") as fh:
                return fh.read(max_chars)
        except Exception as exc:
            logger.debug("_safe_decode_text: suppressed error: %s", exc)
            continue
    return ""


def _relative_group(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
        if not rel.parts:
            return "."
        if len(rel.parts) == 1:
            return "."
        return rel.parts[0]
    except Exception as exc:
        logger.debug("_relative_group: suppressed error: %s", exc)
        return "."


def _safe_table_preview(path: Path, delimiter: str) -> StructuredPreview:
    columns: List[str] = []
    sample_rows: List[Dict[str, Any]] = []
    row_count_preview = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            columns = [str(col).strip() for col in (reader.fieldnames or []) if str(col).strip()][:20]
            for row in reader:
                row_count_preview += 1
                if len(sample_rows) < 3:
                    sample_rows.append(
                        {
                            key: str(value)[:120]
                            for key, value in list((row or {}).items())[:12]
                        }
                    )
                if row_count_preview >= 25:
                    break
    except Exception as e:
        logger.warning("Preflight table preview failed for %s: %s", path, e)
    return StructuredPreview(
        path=path.as_posix(),
        kind="table",
        row_count_preview=row_count_preview,
        columns=columns,
        sample_rows=sample_rows,
    )


def _safe_json_preview(path: Path) -> StructuredPreview:
    top_level_type = None
    top_level_keys: List[str] = []
    sample_items: List[Any] = []
    try:
        if path.stat().st_size > 2_000_000:
            raise ValueError("json file too large for eager preflight parse")
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            top_level_type = "object"
            top_level_keys = [str(k) for k in list(payload.keys())[:20]]
            sample_items = [
                {str(k): str(v)[:120] for k, v in list(payload.items())[:8]}
            ]
        elif isinstance(payload, list):
            top_level_type = "array"
            for item in payload[:3]:
                if isinstance(item, dict):
                    sample_items.append(
                        {str(k): str(v)[:120] for k, v in list(item.items())[:8]}
                    )
                else:
                    sample_items.append(str(item)[:200])
        else:
            top_level_type = type(payload).__name__
            sample_items = [str(payload)[:200]]
    except Exception as e:
        logger.warning("Preflight json preview failed for %s: %s", path, e)
    return StructuredPreview(
        path=path.as_posix(),
        kind="json",
        top_level_type=top_level_type,
        top_level_keys=top_level_keys,
        sample_items=sample_items,
    )


def _safe_text_preview(path: Path) -> StructuredPreview:
    text = _safe_decode_text(path, max_chars=2500)
    lines = [line.strip() for line in text.splitlines() if line.strip()][:8]
    return StructuredPreview(
        path=path.as_posix(),
        kind="text",
        preview_lines=lines,
    )


class PreflightDataProfiler:
    def __init__(
        self,
        *,
        llm_service: Optional[LLMGateway] = None,
        llm_provider: Optional[str] = None,
    ) -> None:
        self._llm_service = llm_service
        self._llm_provider = llm_provider

    def profile(self, *, data_dir: str | Path, output_dir: Optional[str | Path] = None) -> PreflightProfile:
        root = Path(data_dir).resolve()
        file_paths = discover_data_file_paths(data_dir=root, output_dir=output_dir)
        metadata_list = build_lightweight_metadata(file_paths)

        extension_counts = Counter((meta.file_extension or "").lower() or "(none)" for meta in metadata_list)
        total_size_bytes = sum(int(meta.file_size_bytes or 0) for meta in metadata_list)

        group_acc: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"file_count": 0, "total_size_bytes": 0, "extensions": Counter()}
        )
        for meta in metadata_list:
            path = Path(meta.file_path)
            group = _relative_group(path, root)
            group_acc[group]["file_count"] += 1
            group_acc[group]["total_size_bytes"] += int(meta.file_size_bytes or 0)
            group_acc[group]["extensions"][(meta.file_extension or "").lower() or "(none)"] += 1

        directory_groups = [
            DirectoryGroupSummary(
                group=group,
                file_count=payload["file_count"],
                total_size_bytes=payload["total_size_bytes"],
                extensions=dict(payload["extensions"]),
            )
            for group, payload in sorted(
                group_acc.items(),
                key=lambda item: (-int(item[1]["file_count"]), str(item[0])),
            )
        ]

        previews = self._build_structured_previews(root=root, metadata_list=metadata_list)
        representatives = self._build_representative_files(root=root, metadata_list=metadata_list)
        profiling_notes = self._build_profiling_notes(
            metadata_list=metadata_list,
            directory_groups=directory_groups,
            extension_counts=extension_counts,
        )

        return PreflightProfile(
            file_inventory={
                "total_files": len(metadata_list),
                "total_size_bytes": total_size_bytes,
                "extension_counts": dict(extension_counts),
                "files": [
                    {
                        "path": Path(meta.file_path).as_posix(),
                        "extension": meta.file_extension,
                        "size_bytes": int(meta.file_size_bytes or 0),
                        "group": _relative_group(Path(meta.file_path), root),
                    }
                    for meta in metadata_list[:120]
                ],
            },
            directory_groups=directory_groups,
            structured_previews=previews,
            representative_files=representatives,
            profiling_notes=profiling_notes,
        )

    def build_context(
        self,
        *,
        data_dir: str | Path,
        output_dir: Optional[str | Path] = None,
        readme_content: str = "",
    ) -> Tuple[PreflightProfile, str]:
        profile = self.profile(data_dir=data_dir, output_dir=output_dir)
        summary = self._compress_profile(profile=profile, readme_content=readme_content)
        return profile, summary

    def _build_structured_previews(
        self,
        *,
        root: Path,
        metadata_list: List[FileMetadata],
    ) -> List[StructuredPreview]:
        previews: List[StructuredPreview] = []
        seen_groups: set[str] = set()
        for meta in sorted(metadata_list, key=lambda item: (Path(item.file_path).suffix.lower(), Path(item.file_path).name.lower())):
            path = Path(meta.file_path)
            ext = (meta.file_extension or "").lower()
            group = _relative_group(path, root)
            if len(previews) >= 8:
                break
            if ext in _TABLE_EXTENSIONS:
                previews.append(_safe_table_preview(path, "\t" if ext == ".tsv" else ","))
                seen_groups.add(group)
            elif ext in _JSON_EXTENSIONS:
                previews.append(_safe_json_preview(path))
                seen_groups.add(group)
            elif ext in _TEXT_EXTENSIONS and group not in seen_groups:
                previews.append(_safe_text_preview(path))
                seen_groups.add(group)
        return previews

    def _build_representative_files(
        self,
        *,
        root: Path,
        metadata_list: List[FileMetadata],
    ) -> List[RepresentativeFile]:
        grouped: Dict[str, List[FileMetadata]] = defaultdict(list)
        for meta in metadata_list:
            grouped[_relative_group(Path(meta.file_path), root)].append(meta)

        representatives: List[RepresentativeFile] = []
        for group, rows in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
            if len(representatives) >= 10:
                break
            row = sorted(
                rows,
                key=lambda meta: (-int(meta.file_size_bytes or 0), Path(meta.file_path).name.lower()),
            )[0]
            representatives.append(
                RepresentativeFile(
                    path=Path(row.file_path).as_posix(),
                    group=group,
                    extension=(row.file_extension or "").lower(),
                    size_bytes=int(row.file_size_bytes or 0),
                )
            )
        return representatives

    def _build_profiling_notes(
        self,
        *,
        metadata_list: List[FileMetadata],
        directory_groups: List[DirectoryGroupSummary],
        extension_counts: Counter,
    ) -> List[str]:
        notes: List[str] = []
        if not metadata_list:
            return ["No data files were discovered during preflight profiling."]

        notes.append(
            f"Discovered {len(metadata_list)} data files spanning {len(directory_groups)} top-level directory groups."
        )
        dominant_formats = [
            f"{ext} ({count})"
            for ext, count in extension_counts.most_common(4)
            if ext and ext != "(none)"
        ]
        if dominant_formats:
            notes.append(f"Dominant file formats: {', '.join(dominant_formats)}.")
        largest_groups = [
            f"{row.group} ({row.file_count} files)"
            for row in directory_groups[:4]
            if row.group
        ]
        if largest_groups:
            notes.append(f"Largest directory groups: {', '.join(largest_groups)}.")
        structured_count = sum(
            1 for meta in metadata_list if (meta.file_extension or "").lower() in (_TABLE_EXTENSIONS | _JSON_EXTENSIONS)
        )
        notes.append(
            f"Structured assets available for analysis: {structured_count} tables or JSON files."
        )
        return notes

    def _compress_profile(self, *, profile: PreflightProfile, readme_content: str) -> str:
        fallback = self._deterministic_summary(profile)
        llm_service = self._resolve_llm_service()
        if llm_service is None:
            return fallback

        payload = {
            "file_inventory": profile.file_inventory,
            "directory_groups": [row.model_dump() for row in profile.directory_groups[:8]],
            "structured_previews": [row.model_dump() for row in profile.structured_previews[:6]],
            "representative_files": [row.model_dump() for row in profile.representative_files[:8]],
            "profiling_notes": profile.profiling_notes,
        }
        readme_excerpt = str(readme_content or "").strip()
        if len(readme_excerpt) > 2000:
            readme_excerpt = readme_excerpt[:2000].strip() + "\n...(truncated)"

        prompt = (
            "You are preparing decomposition context for a data-analysis planner.\n"
            "Summarize the deterministic preflight data profile below into concise planning context.\n"
            "Strict rules:\n"
            "- Use only facts present in the profile and README excerpt.\n"
            "- Do not invent experiments, hypotheses, or domain claims.\n"
            "- Focus on dataset organization, major file groups, structured assets, and obvious analysis units.\n"
            "- Keep the result under 220 words.\n\n"
            f"README excerpt:\n{readme_excerpt or '(No README content)'}\n\n"
            f"Preflight profile JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            "Return plain English prose only."
        )
        try:
            text = llm_service.chat(prompt=prompt, timeout=90)
            cleaned = str(text or "").strip()
            return cleaned or fallback
        except Exception as e:
            logger.warning("Preflight LLM compression failed, using deterministic summary: %s", e)
            return fallback

    def _resolve_llm_service(self) -> Optional[LLMGateway]:
        if self._llm_service is not None:
            return self._llm_service
        try:
            settings = get_decomposer_settings()
            client_kwargs: Dict[str, Any] = {}
            provider = settings.provider or self._llm_provider
            if provider:
                client_kwargs["provider"] = provider
            if settings.api_key:
                client_kwargs["api_key"] = settings.api_key
            if settings.api_url:
                client_kwargs["url"] = settings.api_url
            if settings.model:
                client_kwargs["model"] = settings.model
            client = LLMGateway(**client_kwargs)
            self._llm_service = client
            return self._llm_service
        except Exception as e:
            logger.warning("Preflight profiler failed to initialize LLM service: %s", e)
            return None

    def _deterministic_summary(self, profile: PreflightProfile) -> str:
        inventory = profile.file_inventory or {}
        lines: List[str] = []
        lines.append(
            f"The dataset contains {int(inventory.get('total_files') or 0)} discovered files."
        )
        groups = [row.group for row in profile.directory_groups[:5] if row.group]
        if groups:
            lines.append(f"Top-level groups include: {', '.join(groups)}.")
        ext_counts = inventory.get("extension_counts") or {}
        if isinstance(ext_counts, dict) and ext_counts:
            top_formats = sorted(ext_counts.items(), key=lambda item: (-int(item[1]), str(item[0])))[:4]
            lines.append(
                "Dominant formats are "
                + ", ".join(f"{ext} ({count})" for ext, count in top_formats if ext)
                + "."
            )
        if profile.structured_previews:
            preview_paths = [Path(item.path).name for item in profile.structured_previews[:4]]
            lines.append(
                f"Representative structured previews are available for: {', '.join(preview_paths)}."
            )
        if profile.profiling_notes:
            lines.extend(profile.profiling_notes[:3])
        return " ".join(line.strip() for line in lines if line.strip())
