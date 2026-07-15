from __future__ import annotations

import json
import logging
import os
import re
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from app.services.interpreter.report.figure_reference_gallery import (
    FigureCritic,
    FigureReferenceRetriever,
)
from app.services.interpreter.execution.task_executor_types import (
    ExecutionErrorCategory,
    RetryAction,
    StructuredReusePlan,
    TaskExecutionPolicy,
    TaskType,
)
from app.config import env_flags

logger = logging.getLogger(__name__)


class TaskExecutorCoreMixin:
    """Shared TaskExecutor helpers for CrewAI-oriented code execution and retrieval."""

    _SCIENTIFIC_COLOR_STYLE_CONTRACT = (
        "Use a low-saturation cool-toned scientific color style, with only one restrained "
        "warm accent color for highlighting key results. Avoid rainbow palettes, neon colors, "
        "highly saturated colors, and decorative color schemes."
    )

    _COMPLEX_VISUAL_TYPES = {
        "matrix-link-composite",
        "circos",
        "chord",
        "network",
        "pathway-network",
        "sankey",
        "alluvial",
        "parallel-sets",
        "clustered-matrix",
        "upset",
        "hierarchy",
        "multivariate",
        "spatial-genomic-track",
        "temporal-flow",
        "composite",
    }

    _COMPLEX_VISUAL_PLOT_FAMILIES = {
        "composite",
        "circos",
        "network",
        "pathway-network",
    }

    @classmethod
    def _scientific_color_style_contract(cls) -> str:
        return cls._SCIENTIFIC_COLOR_STYLE_CONTRACT

    @classmethod
    def _normalize_complex_visual_type(cls, value: Any) -> Optional[str]:
        normalized = str(value or "").strip().lower().replace("_", "-")
        aliases = {
            "matrix-link": "matrix-link-composite",
            "matrix-network": "matrix-link-composite",
            "correlation-network": "matrix-link-composite",
            "mantel": "matrix-link-composite",
            "chord-diagram": "chord",
            "sankey-diagram": "sankey",
            "alluvial-diagram": "alluvial",
            "parallel-categories": "parallel-sets",
            "clustermap": "clustered-matrix",
            "clustered-heatmap": "clustered-matrix",
            "set-overlap": "upset",
            "upset-plot": "upset",
            "tree": "hierarchy",
            "sunburst": "hierarchy",
            "treemap": "hierarchy",
            "circle-packing": "hierarchy",
            "parallel-coordinates": "multivariate",
            "radar": "multivariate",
            "spider": "multivariate",
            "bubble-matrix": "multivariate",
            "genomic-track": "spatial-genomic-track",
            "genome-track": "spatial-genomic-track",
            "streamgraph": "temporal-flow",
            "river": "temporal-flow",
        }
        normalized = aliases.get(normalized, normalized)
        return normalized if normalized in cls._COMPLEX_VISUAL_TYPES else None

    @staticmethod
    def _text_has_any(text: str, tokens: tuple[str, ...]) -> bool:
        return any(token in text for token in tokens)

    @classmethod
    def _infer_complex_visual_type(cls, *parts: str) -> Optional[str]:
        text = "\n".join(str(part or "") for part in parts).lower()
        if not text.strip():
            return None
        if cls._text_has_any(text, ("mantel", "matrix-link", "matrix link", "correlation network")):
            return "matrix-link-composite"
        if cls._text_has_any(
            text,
            ("correlation matrix", "distance matrix", "pairwise matrix", "association matrix"),
        ) and cls._text_has_any(text, ("arc", "arcs", "link", "links", "edge", "edges", "network", "relationship")):
            return "matrix-link-composite"
        if cls._text_has_any(text, ("circos", "circular genome", "circular genomic", "ribbon plot")):
            return "circos"
        if cls._text_has_any(text, ("chord diagram", "chord plot")):
            return "chord"
        if cls._text_has_any(text, ("sankey", "alluvial", "parallel sets", "parallel categories", "flow diagram")):
            if "parallel" in text:
                return "parallel-sets"
            if "alluvial" in text:
                return "alluvial"
            return "sankey"
        if cls._text_has_any(text, ("source", "target")) and (
            cls._text_has_any(text, ("flow", "transition", "stage", "stages"))
            or (
                cls._text_has_any(text, ("value", "weight"))
                and cls._text_has_any(text, ("sankey", "alluvial", "flow"))
            )
        ):
            return "sankey"
        if cls._text_has_any(text, ("edge list", "edges", "node", "nodes", "network", "graph topology", "interaction")):
            return "pathway-network" if cls._text_has_any(text, ("pathway", "gene", "protein")) else "network"
        if cls._text_has_any(text, ("clustermap", "clustered heatmap", "dendrogram", "annotation track", "sample x feature", "sample-by-feature")):
            return "clustered-matrix"
        if cls._text_has_any(text, ("upset", "set overlap", "set intersection", "multiple sets", "set membership")):
            return "upset"
        if cls._text_has_any(text, ("parent-child", "parent child", "taxonomy", "hierarchy", "hierarchical", "sunburst", "treemap", "circle packing")):
            return "hierarchy"
        if cls._text_has_any(text, ("parallel coordinates", "radar", "spider", "bubble matrix", "multivariate")):
            return "multivariate"
        if cls._text_has_any(text, ("chromosome", "genomic interval", "genome track", "genomic track", "sv link", "structural variant")):
            return "spatial-genomic-track"
        if cls._text_has_any(text, ("streamgraph", "river plot", "temporal flow", "timeline with dependencies", "gantt")):
            return "temporal-flow"
        if cls._text_has_any(text, ("cluster membership", "membership heatmap")) and cls._text_has_any(text, ("matrix", "heatmap", "network")):
            return "clustered-matrix"
        if cls._text_has_any(text, ("multi-panel", "multipanel", "integrated figure", "composite figure")) and cls._text_has_any(
            text,
            ("matrix", "network", "flow", "hierarchy", "genomic", "set", "multivariate"),
        ):
            return "composite"
        return None

    @classmethod
    def _complex_visual_goal(cls, complex_visual_type: str) -> str:
        goals = {
            "matrix-link-composite": "Combine a matrix-like association view with explicit relationship arcs or links so pairwise structure and highlighted associations can be read together.",
            "circos": "Show ordered sectors with sparse explicit links or tracks without inventing unsupported circular relationships.",
            "chord": "Show weighted pairwise flows or relationships between sectors with readable ribbons or arcs.",
            "network": "Expose explicit entity relationships using node-link structure rather than reducing the result to isolated bars.",
            "pathway-network": "Connect biological entities or pathways into a readable mechanism-oriented relationship view.",
            "sankey": "Show source-target-value flow across stages or categories with widths mapped to observed quantities.",
            "alluvial": "Show category transitions across stages while preserving group continuity.",
            "parallel-sets": "Show multi-dimensional categorical flow or overlap across ordered categorical dimensions.",
            "clustered-matrix": "Show high-dimensional matrix structure with clustering or annotation tracks when supported.",
            "upset": "Show multi-set intersections without collapsing overlap structure into stacked bars.",
            "hierarchy": "Show nested taxonomy or containment structure with area, radial, or tree layout.",
            "multivariate": "Show multi-metric profiles across entities without reducing them to a single grouped bar chart.",
            "spatial-genomic-track": "Show genomic, spatial, or interval structure with position-aware tracks and links.",
            "temporal-flow": "Show time/stage-dependent flow or dependency structure beyond a simple trend line.",
            "composite": "Integrate multiple linked views into one coherent report figure where each panel shares a common claim.",
        }
        return goals.get(str(complex_visual_type or "").strip().lower(), goals["composite"])

    @classmethod
    def _plot_family_for_complex_visual_type(cls, complex_visual_type: Optional[str]) -> Optional[str]:
        normalized_type = cls._normalize_complex_visual_type(complex_visual_type)
        if normalized_type == "chord":
            return "circos"
        if normalized_type in {"circos", "network", "pathway-network"}:
            return normalized_type
        if normalized_type:
            return "composite"
        return None

    @classmethod
    def _complex_visual_contract_block(
        cls,
        *,
        complex_visual_type: Optional[str],
        complex_visual_required: Optional[bool],
        complex_visual_rationale: str = "",
    ) -> str:
        normalized_type = cls._normalize_complex_visual_type(complex_visual_type)
        if not normalized_type and not complex_visual_required:
            return ""
        normalized_type = normalized_type or "composite"
        required_text = "yes" if complex_visual_required is not False else "recommended when supported"
        rationale = str(complex_visual_rationale or "").strip() or cls._complex_visual_goal(normalized_type)
        return "\n".join(
            [
                "## Complex Visualization Contract",
                f"- Complex visual required: {required_text}",
                f"- Complex visual type: {normalized_type}",
                f"- Data-grounded rationale: {rationale}",
                "- The requirement is structural: it must use relation, matrix-link, flow, hierarchy, genomic/spatial, set-overlap, clustered-matrix, or multivariate structure.",
                "- Ordinary grouped comparisons, bar charts, line charts, boxplots, scatterplots, violin plots, lollipop plots, and simple small multiples do not count as complex visualizations by themselves.",
                "- Do not invent links, sectors, hierarchy, genomic positions, set memberships, or flow transitions. If the upstream data do not support the requested structure, state that limitation and choose the closest honest complex alternative.",
            ]
        )

    @staticmethod
    def _normalize_local_path_text(value: str) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        try:
            return Path(text).expanduser().resolve().as_posix()
        except Exception as exc:
            logger.debug("_normalize_local_path_text: suppressed error: %s", exc)
            return text.replace("\\", "/")

    def _default_workspace_directory(self) -> str:
        try:
            data_path = str(Path(self.data_dir).resolve())
            output_path = str(Path(self.output_dir).resolve())
            common = os.path.commonpath([data_path, output_path])
            if common:
                return self._normalize_local_path_text(common)
        except Exception as exc:
            logger.debug("_default_workspace_directory: suppressed error: %s", exc)
        try:
            return self._normalize_local_path_text(str(Path(self.output_dir).resolve().parent))
        except Exception as exc:
            logger.debug("_default_workspace_directory: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(self.output_dir))

    @staticmethod
    def _clamp_timeout_seconds(value: int, *, lower: int, upper: int) -> int:
        return max(lower, min(upper, int(value)))

    def _build_timeout_ladder(self, *, default_timeout: int, max_timeout: int) -> List[int]:
        raw = env_flags.code_exec_timeout_ladder()
        ladder: List[int] = []
        for token in raw.split(","):
            parsed = self._parse_positive_int(token)
            if parsed is None:
                continue
            clamped = self._clamp_timeout_seconds(parsed, lower=default_timeout, upper=max_timeout)
            if clamped not in ladder:
                ladder.append(clamped)
        if default_timeout not in ladder:
            ladder.insert(0, default_timeout)
        ladder = sorted(set(ladder))
        if max_timeout not in ladder:
            ladder.append(max_timeout)
        return sorted(set(ladder))

    @staticmethod
    def _next_timeout_from_ladder(current: int, ladder: List[int]) -> Optional[int]:
        for value in sorted(set(int(x) for x in ladder if int(x) > 0)):
            if value > current:
                return value
        return None

    def _llm_estimate_runtime_seconds(
        self,
        *,
        task_title: str,
        task_description: str,
        is_visualization: bool,
        default_timeout: int,
        max_timeout: int,
    ) -> Dict[str, Any]:
        prompt = f"""Estimate runtime for one Python execution attempt and return JSON only.

Task title: {task_title}
Task description:
{self._trim_text(task_description, max_chars=4000) or task_description}

Constraints:
- Assume this task runs on local CPU Python environment.
- Focus on single-attempt wall-clock estimate in seconds.
- If uncertain, be conservative.
- Return JSON with keys:
  - estimated_runtime_sec (integer)
  - confidence (0-1 float)
  - reason (short string)

Context:
- visualization_task={str(bool(is_visualization)).lower()}
- default_timeout_sec={default_timeout}
- max_timeout_sec={max_timeout}
"""
        raw = self.llm_service.chat(prompt=prompt, temperature=0.1)
        parsed = self._extract_json_object(raw) or {}
        estimated = self._parse_positive_int(str(parsed.get("estimated_runtime_sec", "")))
        if estimated is None:
            estimated = default_timeout
        confidence = parsed.get("confidence")
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            confidence_value = 0.3
        confidence_value = max(0.0, min(1.0, confidence_value))
        reason = str(parsed.get("reason", "")).strip()
        return {
            "estimated_runtime_sec": estimated,
            "confidence": confidence_value,
            "reason": reason,
            "source": "llm",
        }

    def _advise_code_execution_profile(
        self,
        *,
        task_title: str,
        task_description: str,
        is_visualization: bool,
    ) -> Dict[str, Any]:
        default_timeout = env_flags.code_exec_timeout_default_sec()
        max_timeout = env_flags.code_exec_timeout_max_sec() or 172800
        if max_timeout < default_timeout:
            max_timeout = default_timeout
        background_threshold = env_flags.code_exec_background_threshold_sec()
        allow_background = env_flags.code_exec_allow_background()
        confirm_mode = env_flags.code_exec_timeout_confirm_mode()

        suggestion: Dict[str, Any] = {
            "estimated_runtime_sec": default_timeout,
            "confidence": 0.0,
            "reason": "default_timeout",
            "source": "default",
        }
        if confirm_mode in {"llm_plus_system", "llm"}:
            try:
                suggestion = self._llm_estimate_runtime_seconds(
                    task_title=task_title,
                    task_description=task_description,
                    is_visualization=is_visualization,
                    default_timeout=default_timeout,
                    max_timeout=max_timeout,
                )
            except Exception as e:
                logger.warning("Runtime estimation via LLM failed; fallback to default timeout: %s", e)

        suggested = int(suggestion.get("estimated_runtime_sec") or default_timeout)
        approved_timeout = self._clamp_timeout_seconds(
            suggested,
            lower=default_timeout,
            upper=max_timeout,
        )
        execution_mode = (
            "background"
            if allow_background and approved_timeout >= background_threshold
            else "foreground"
        )
        return {
            "task_type": TaskType.CODE.value,
            "execution_mode": execution_mode,
            "suggested_timeout_sec": suggested,
            "approved_timeout_sec": approved_timeout,
            "default_timeout_sec": default_timeout,
            "max_timeout_sec": max_timeout,
            "background_threshold_sec": background_threshold,
            "allow_background": allow_background,
            "confirm_mode": confirm_mode,
            "suggestion": suggestion,
        }

    def suggest_execution_profile(
        self,
        *,
        task_title: str,
        task_description: str,
        force_task_type: Optional[str] = None,
        is_visualization: bool = False,
    ) -> Dict[str, Any]:
        forced_task_type_enum: Optional[TaskType] = None
        if force_task_type:
            try:
                forced_task_type_enum = TaskType(force_task_type)
            except ValueError:
                forced_task_type_enum = None

        task_type = forced_task_type_enum or self._analyze_task_type(task_title, task_description)
        if task_type == TaskType.REPORT:
            return {
                "task_type": task_type.value,
                "execution_mode": "foreground",
                "timeout_decision": None,
            }

        timeout_decision = self._advise_code_execution_profile(
            task_title=task_title,
            task_description=task_description,
            is_visualization=is_visualization,
        )
        return {
            "task_type": TaskType.ANALYSIS.value,
            "execution_mode": str(timeout_decision.get("execution_mode", "foreground")),
            "timeout_decision": timeout_decision,
        }

    def _build_data_fingerprint(self) -> str:
        rows: List[str] = []
        for metadata in self.metadata_list:
            path = Path(metadata.file_path)
            mtime_ns = 0
            try:
                if path.exists():
                    mtime_ns = path.stat().st_mtime_ns
            except Exception:
                mtime_ns = 0
            rows.append(
                "|".join(
                    [
                        path.as_posix(),
                        str(metadata.file_size_bytes or 0),
                        str(mtime_ns),
                        str(metadata.file_extension or ""),
                    ]
                )
            )
        raw = "\n".join(sorted(rows))
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _stable_note_id(self, seed: str) -> str:
        return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:8]

    def _match_readme_hints_for_file(self, file_path: str) -> List[str]:
        hints_text = str(self.readme_path_hints or "").strip()
        if not hints_text:
            return []
        path_text = Path(file_path).as_posix().lower()
        filename = Path(file_path).name.lower()
        rel_path = ""
        try:
            rel_path = Path(file_path).resolve().relative_to(Path(self.data_dir).resolve()).as_posix().lower()
        except Exception:
            rel_path = Path(file_path).name.lower()

        matched: List[str] = []
        for raw_line in hints_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if (
                filename and filename in lower
            ) or (
                rel_path and rel_path in lower
            ) or (
                path_text and path_text in lower
            ):
                matched.append(line)
        return matched[:6]

    @staticmethod
    def _normalize_glossary_text(value: str) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        text = text.strip(" ,;:.")
        return text

    @staticmethod
    def _is_valid_abbreviation(token: str) -> bool:
        text = str(token or "").strip()
        if len(text) < 2 or len(text) > 20:
            return False
        if not re.search(r"[A-Z]", text):
            return False
        letters = re.sub(r"[^A-Za-z]", "", text)
        if not letters:
            return False
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / max(len(letters), 1)
        return upper_ratio >= 0.6

    def _extract_readme_glossary_entries(
        self,
        readme_text: str,
        *,
        max_entries: int,
    ) -> Dict[str, str]:
        text = str(readme_text or "")
        if not text.strip():
            return {}

        patterns = [
            re.compile(
                r"(?P<full>[A-Za-z][A-Za-z0-9_\-/, ]{3,140}?)\s*\((?P<abbr>[A-Z][A-Z0-9_\-]{1,19})\)"
            ),
            re.compile(
                r"(?P<abbr>[A-Z][A-Z0-9_\-]{1,19})\s*\((?P<full>[A-Za-z][A-Za-z0-9_\-/, ]{3,140}?)\)"
            ),
        ]

        entries: Dict[str, str] = {}
        for pattern in patterns:
            for match in pattern.finditer(text):
                abbr = self._normalize_glossary_text(match.group("abbr"))
                full = self._normalize_glossary_text(match.group("full"))
                if not abbr or not full:
                    continue
                if not self._is_valid_abbreviation(abbr):
                    continue
                if len(full) < 4 or len(full) > 180:
                    continue
                if abbr not in entries:
                    entries[abbr] = full
                if len(entries) >= max_entries:
                    return entries
        return entries

    def _bootstrap_readme_glossary_card(self) -> None:
        enabled = env_flags.readme_glossary_card_enabled()
        if not enabled:
            logger.info("README glossary card bootstrap is disabled.")
            return

        if not self.readme_file_path or not self.readme_file_path.exists():
            return

        try:
            readme_text = self.readme_file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            logger.warning("Failed to read README for glossary bootstrap: %s", e)
            return

        max_entries = env_flags.readme_glossary_max_entries()
        entries = self._extract_readme_glossary_entries(
            readme_text,
            max_entries=max_entries,
        )
        if not entries:
            logger.info("README glossary card bootstrap skipped: no explicit abbreviation pairs found.")
            return

        file_tag = f"data_fp:{self._data_fingerprint[:12]}"
        seed = (
            f"readme_glossary|{self._data_fingerprint}|"
            f"{self.readme_file_path.as_posix().lower()}"
        )
        ordered_items = sorted(entries.items(), key=lambda item: item[0].lower())
        glossary_lines = [f"- {abbr}: {full}" for abbr, full in ordered_items]
        glossary_text = "\n".join(glossary_lines)
        note = {
            "note_id": self._stable_note_id(seed),
            "title": "README Glossary Card",
            "claim": (
                "This card records abbreviation/term definitions explicitly stated in README. "
                "Use these definitions as the canonical source during reporting."
            ),
            "supports": self._trim_text(glossary_text, max_chars=12000),
            "summary": f"{len(ordered_items)} glossary entries extracted from README.",
            "task_id": f"readme_glossary:{self._stable_note_id(seed + '|task')}",
            "task_type": "info_gathering",
            "status": "ready",
            "sources": [
                {
                    "path": self.readme_file_path.as_posix(),
                    "kind": "documentation",
                    "source_tier": "local",
                }
            ],
            "tags": ["card:glossary", "card:info_gathering", file_tag],
            "quality_score": 92,
            "semantic_text": self._trim_text(
                "\n".join(
                    [
                        "README glossary definitions",
                        " ".join(entries.keys()),
                        glossary_text,
                    ]
                ),
                max_chars=16000,
            ),
            "metadata": {
                "schema": "readme_glossary_v1",
                "data_fingerprint": self._data_fingerprint,
                "entry_count": len(ordered_items),
                "entries": [{"abbr": abbr, "full": full} for abbr, full in ordered_items],
            },
        }
        try:
            self.evidence_store.write_note(note)
            logger.info(
                "README glossary card created: note_id=%s | entries=%s",
                note["note_id"],
                len(ordered_items),
            )
        except Exception as e:
            logger.warning("Failed to create README glossary card: %s", e)

    def _bootstrap_local_index_cards(self) -> None:
        enabled = env_flags.info_gather_bootstrap_local_cards()
        if not enabled:
            logger.info("Local index card bootstrap is disabled by INFO_GATHER_BOOTSTRAP_LOCAL_CARDS.")
            return

        if not self.metadata_list:
            logger.info("Local index card bootstrap skipped: no input files discovered.")
            return

        max_files = env_flags.info_gather_local_card_max_files()
        bundle_size = env_flags.info_gather_bundle_max_files()
        max_bundles = env_flags.info_gather_bundle_max_count()
        top_dirs = env_flags.info_gather_manifest_top_dirs()
        file_tag = f"data_fp:{self._data_fingerprint[:12]}"

        records: List[Dict[str, Any]] = []
        ext_counts: Dict[str, int] = {}
        dir_counts: Dict[str, int] = {}
        created = 0

        for metadata in self.metadata_list[:max_files]:
            abs_path = Path(metadata.file_path).resolve()
            rel_path = abs_path.as_posix()
            try:
                rel_path = abs_path.relative_to(Path(self.data_dir).resolve()).as_posix()
            except Exception:
                rel_path = abs_path.as_posix()

            dir_path = Path(rel_path).parent.as_posix()
            if dir_path in {"", "."}:
                dir_path = "."
            ext = (metadata.file_extension or "").strip().lower() or "(none)"
            matched_hints = self._match_readme_hints_for_file(str(abs_path))

            records.append(
                {
                    "relative_path": rel_path,
                    "absolute_path": abs_path.as_posix(),
                    "dir_path": dir_path,
                    "extension": ext,
                    "size_bytes": int(metadata.file_size_bytes or 0),
                    "readme_hints": matched_hints,
                }
            )
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
            dir_counts[dir_path] = dir_counts.get(dir_path, 0) + 1

        hints = str(self.readme_path_hints or "").strip()
        top_ext_lines = [
            f"- {ext}: {count} files"
            for ext, count in sorted(ext_counts.items(), key=lambda x: (-x[1], x[0]))[:20]
        ]
        top_dir_lines = [
            f"- {dir_path}: {count} files"
            for dir_path, count in sorted(dir_counts.items(), key=lambda x: (-x[1], x[0]))[:top_dirs]
        ]
        manifest_seed = f"local_manifest|{self._data_fingerprint}|{Path(self.data_dir).as_posix().lower()}"
        manifest_note = {
            "note_id": self._stable_note_id(manifest_seed),
            "title": "Local Manifest Card",
            "claim": "This manifest indexes local files and directory structure for task routing.",
            "supports": "\n".join(
                [
                    f"Data Directory: {Path(self.data_dir).as_posix()}",
                    f"Total Indexed Files: {len(records)}",
                    f"Total Indexed Directories: {len(dir_counts)}",
                    "Top Extensions:",
                    *top_ext_lines,
                    "Top Directories:",
                    *top_dir_lines,
                    (
                        "README Path Hints:\n"
                        + self._trim_text(hints, max_chars=2000)
                        if hints
                        else "README Path Hints: (none)"
                    ),
                ]
            ),
            "summary": (
                f"{len(records)} files across {len(dir_counts)} directories; "
                f"{len(ext_counts)} extension types indexed."
            ),
            "task_id": f"local_manifest:{self._stable_note_id(manifest_seed + '|task')}",
            "task_type": "info_gathering",
            "status": "ready",
            "sources": [
                {"path": Path(self.data_dir).as_posix(), "kind": "directory", "source_tier": "local"},
                *(
                    [
                        {
                            "path": self.readme_file_path.as_posix(),
                            "kind": "documentation",
                            "source_tier": "local",
                        }
                    ]
                    if self.readme_file_path
                    else []
                ),
            ],
            "tags": ["card:local_manifest", "card:info_gathering", file_tag],
            "quality_score": 84,
            "semantic_text": "\n".join(
                [
                    Path(self.data_dir).as_posix(),
                    " ".join(sorted(ext_counts.keys())[:50]),
                    " ".join(sorted(dir_counts.keys())[:80]),
                    self._trim_text(hints, max_chars=4000),
                ]
            ).strip(),
            "metadata": {
                "schema": "local_index_v1",
                "data_fingerprint": self._data_fingerprint,
                "indexed_file_count": len(records),
                "indexed_dir_count": len(dir_counts),
                "top_extensions": top_ext_lines,
                "top_directories": top_dir_lines,
                "sample_paths": [r["relative_path"] for r in records[:200]],
            },
        }
        try:
            self.evidence_store.write_note(manifest_note)
            created += 1
        except Exception as e:
            logger.warning("Failed to create local manifest card: %s", e)

        bundles_created = 0
        files_by_dir: Dict[str, List[Dict[str, Any]]] = {}
        for row in records:
            files_by_dir.setdefault(str(row.get("dir_path", ".")), []).append(row)

        for dir_path, rows in sorted(
            files_by_dir.items(),
            key=lambda item: (-len(item[1]), item[0]),
        ):
            if bundles_created >= max_bundles:
                break
            rows_sorted = sorted(rows, key=lambda x: str(x.get("relative_path", "")))
            chunks = [
                rows_sorted[start : start + bundle_size]
                for start in range(0, len(rows_sorted), bundle_size)
            ]
            total_chunks = len(chunks)
            for chunk_idx, chunk in enumerate(chunks, start=1):
                if bundles_created >= max_bundles:
                    break
                chunk_suffix = (
                    f" [{chunk_idx}/{total_chunks}]"
                    if total_chunks > 1
                    else ""
                )
                bundle_seed = (
                    f"local_bundle|{self._data_fingerprint}|{dir_path.lower()}|{chunk_idx}"
                )
                preview_lines: List[str] = []
                hint_lines: List[str] = []
                files_meta: List[Dict[str, Any]] = []
                for row in chunk:
                    rel_path = str(row.get("relative_path", "")).strip()
                    ext = str(row.get("extension", "")).strip()
                    size_bytes = int(row.get("size_bytes") or 0)
                    hints_row = [str(x).strip() for x in row.get("readme_hints") or [] if str(x).strip()]
                    preview_lines.append(f"- {rel_path} ({ext}, {size_bytes} bytes)")
                    for hint in hints_row:
                        if hint not in hint_lines:
                            hint_lines.append(hint)
                    files_meta.append(
                        {
                            "relative_path": rel_path,
                            "extension": ext,
                            "size_bytes": size_bytes,
                            "readme_hints": hints_row[:3],
                        }
                    )

                bundle_note = {
                    "note_id": self._stable_note_id(bundle_seed),
                    "title": f"Local Bundle Card / {dir_path}{chunk_suffix}",
                    "claim": f"Bundle for directory `{dir_path}` with {len(chunk)} indexed files.",
                    "supports": "\n".join(
                        [
                            f"Directory: {dir_path}",
                            f"Bundle Chunk: {chunk_idx}/{total_chunks}",
                            f"Files in Bundle: {len(chunk)}",
                            "Files:",
                            *preview_lines[:30],
                            (
                                "README Hints:\n" + "\n".join(f"- {x}" for x in hint_lines[:12])
                                if hint_lines
                                else "README Hints: (none)"
                            ),
                        ]
                    ),
                    "summary": (
                        f"{dir_path} chunk {chunk_idx}/{total_chunks}: {len(chunk)} files"
                    ),
                    "task_id": f"local_bundle:{self._stable_note_id(bundle_seed + '|task')}",
                    "task_type": "info_gathering",
                    "status": "ready",
                    "sources": [{"path": dir_path, "kind": "directory", "source_tier": "local"}],
                    "tags": ["card:local_bundle", "card:info_gathering", file_tag],
                    "quality_score": 80 if hint_lines else 74,
                    "semantic_text": "\n".join(
                        [
                            dir_path,
                            " ".join([str(r.get("relative_path", "")) for r in chunk]),
                            " ".join(hint_lines[:20]),
                        ]
                    ).strip(),
                    "metadata": {
                        "schema": "local_index_v1",
                        "data_fingerprint": self._data_fingerprint,
                        "directory_path": dir_path,
                        "chunk_index": chunk_idx,
                        "chunk_total": total_chunks,
                        "file_count": len(chunk),
                        "files": files_meta,
                    },
                }
                try:
                    self.evidence_store.write_note(bundle_note)
                    created += 1
                    bundles_created += 1
                except Exception as e:
                    logger.warning(
                        "Failed to create local bundle card for %s chunk %s: %s",
                        dir_path,
                        chunk_idx,
                        e,
                    )

        logger.info(
            "Local index card bootstrap finished: manifest+bundles created=%s (bundles=%s, indexed_files=%s).",
            created,
            bundles_created,
            len(records),
        )

    def _build_shared_info_context(self, *, query_text: str = "") -> str:
        if not env_flags.info_gather_reuse_evidence():
            return ""
        max_cards = env_flags.info_gather_shared_card_limit()
        max_chars = env_flags.info_gather_shared_max_chars()
        tags = ["card:info_gathering", f"data_fp:{self._data_fingerprint[:12]}"]
        try:
            cards = self.evidence_store.list_notes(tags=tags)
            if not cards:
                cards = self.evidence_store.list_notes(tags=["card:info_gathering"])
        except Exception as e:
            logger.warning("Failed to load shared info-gather cards: %s", e)
            return ""
        if not cards:
            return ""

        notes_map = self.evidence_store.load_notes_map()
        selected_ids = [str(row.get("note_id", "")).strip() for row in cards if str(row.get("note_id", "")).strip()]
        if query_text.strip() and selected_ids:
            try:
                selected_ids = self.evidence_store.rerank_note_ids(
                    selected_ids,
                    query_text=query_text,
                    top_k=max_cards,
                )
            except Exception as e:
                logger.warning("Failed to rerank shared info cards: %s", e)
                selected_ids = selected_ids[:max_cards]
        else:
            selected_ids = selected_ids[:max_cards]

        lines: List[str] = []
        for note_id in selected_ids:
            note = notes_map.get(note_id) or {}
            if not isinstance(note, dict):
                continue
            summary = self._trim_text(str(note.get("summary", "")).strip(), max_chars=240)
            supports = self._trim_text(str(note.get("supports", "")).strip(), max_chars=600)
            note_meta = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
            intent_summary = self._trim_text(
                str(note_meta.get("intent_summary", "")).strip(), max_chars=220
            )
            target_files = note_meta.get("target_files") or []
            target_files_text = ", ".join(
                [str(x).strip() for x in target_files if str(x).strip()]
            )
            if not summary and not supports:
                continue
            lines.append(f"- Card `{note_id}`")
            if intent_summary:
                lines.append(f"  - Intent: {intent_summary}")
            if target_files_text:
                lines.append(f"  - Target Files: {target_files_text}")
            if summary:
                lines.append(f"  - Summary: {summary}")
            if supports:
                lines.append(f"  - Key Output: {supports}")
        text = "\n".join(lines).strip()
        if not text:
            return ""
        return self._trim_text(text, max_chars=max_chars)

    @staticmethod
    def _short_list_for_log(values: List[str], *, max_items: int = 6) -> str:
        cleaned = [str(x).strip() for x in values if str(x).strip()]
        if not cleaned:
            return "(none)"
        if len(cleaned) <= max_items:
            return ", ".join(cleaned)
        return f"{', '.join(cleaned[:max_items])}, ... (+{len(cleaned) - max_items})"

    def _summarize_note_candidates_for_log(
        self, rows: List[Dict[str, Any]], *, max_items: int = 5
    ) -> str:
        if not rows:
            return "(none)"
        parts: List[str] = []
        for row in rows[:max_items]:
            note_id = str(row.get("note_id", "")).strip() or "unknown"
            raw_score = row.get("semantic_score")
            score_text = (
                f"{float(raw_score):.3f}"
                if isinstance(raw_score, (int, float))
                else "n/a"
            )
            mode = str(row.get("retrieval_mode", "")).strip() or "unknown"
            quality = row.get("quality_score")
            quality_text = str(quality) if quality is not None else "n/a"
            title = self._trim_text(str(row.get("title", "")).strip(), max_chars=80) or "-"
            parts.append(
                f"{note_id}(score={score_text},quality={quality_text},mode={mode},title={title})"
            )
        return "; ".join(parts)

    @staticmethod
    def _tokenize_query_terms(query: str) -> List[str]:
        terms = re.findall(r"[a-zA-Z0-9_./-]+", str(query or "").lower())
        seen: Set[str] = set()
        ordered: List[str] = []
        for term in terms:
            if len(term) < 2 or term in seen:
                continue
            seen.add(term)
            ordered.append(term)
        return ordered

    def _rank_bundle_files_for_query(
        self,
        *,
        query_text: str,
        bundle_notes: List[Dict[str, Any]],
        notes_map: Dict[str, Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        terms = self._tokenize_query_terms(query_text)
        ranked: List[Dict[str, Any]] = []

        for row in bundle_notes:
            note_id = str(row.get("note_id", "")).strip()
            if not note_id:
                continue
            note = notes_map.get(note_id) or {}
            if not isinstance(note, dict):
                continue
            note_meta = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
            files = note_meta.get("files") if isinstance(note_meta.get("files"), list) else []
            for item in files:
                if not isinstance(item, dict):
                    continue
                rel_path = str(item.get("relative_path", "")).strip()
                ext = str(item.get("extension", "")).strip()
                size_bytes = int(item.get("size_bytes") or 0)
                hints = [str(x).strip() for x in item.get("readme_hints") or [] if str(x).strip()]
                if not rel_path:
                    continue

                haystack = " ".join([rel_path.lower(), ext.lower(), " ".join(hints).lower()])
                score = 0.0
                for term in terms:
                    if term and term in rel_path.lower():
                        score += 2.0
                    elif term and term in haystack:
                        score += 0.8
                if ext and f".{ext.lstrip('.')}".lower() in query_text.lower():
                    score += 0.6
                score += float(row.get("semantic_score") or 0.0) * 0.5

                ranked.append(
                    {
                        "bundle_note_id": note_id,
                        "relative_path": rel_path,
                        "extension": ext,
                        "size_bytes": size_bytes,
                        "readme_hints": hints,
                        "score": score,
                    }
                )

        ranked.sort(
            key=lambda x: (
                -float(x.get("score") or 0.0),
                str(x.get("relative_path") or ""),
            )
        )

        unique_rows: List[Dict[str, Any]] = []
        seen_paths: Set[str] = set()
        for row in ranked:
            rel_path = str(row.get("relative_path", "")).strip().lower()
            if not rel_path or rel_path in seen_paths:
                continue
            seen_paths.add(rel_path)
            unique_rows.append(row)
            if len(unique_rows) >= max(1, int(top_k)):
                break
        return unique_rows

    def _render_local_index_context(
        self,
        *,
        manifest_note: Optional[Dict[str, Any]],
        bundle_rows: List[Dict[str, Any]],
        selected_files: List[Dict[str, Any]],
    ) -> str:
        lines: List[str] = []
        if self.data_dir:
            lines.append("### Data Root")
            lines.append(f"- Base directory: `{Path(self.data_dir).as_posix()}`")
        if manifest_note and isinstance(manifest_note, dict):
            note_id = str(manifest_note.get("note_id", "")).strip()
            title = str(manifest_note.get("title", "")).strip() or "Local Manifest Card"
            summary = self._trim_text(str(manifest_note.get("summary", "")).strip(), max_chars=500)
            supports = self._trim_text(str(manifest_note.get("supports", "")).strip(), max_chars=1800)
            lines.append("### Local Manifest")
            lines.append(f"- Card `{note_id}`: {title}")
            if summary:
                lines.append(f"- Summary: {summary}")
            if supports:
                lines.append(f"- Key Info:\n{supports}")

        if bundle_rows:
            lines.append("\n### Matched Bundles")
            for row in bundle_rows:
                note_id = str(row.get("note_id", "")).strip()
                title = self._trim_text(str(row.get("title", "")).strip(), max_chars=180)
                score = row.get("semantic_score")
                mode = str(row.get("retrieval_mode", "")).strip() or "unknown"
                lines.append(
                    f"- `{note_id}` score={float(score):.3f} mode={mode}: {title or '-'}"
                    if isinstance(score, (int, float))
                    else f"- `{note_id}` score=n/a mode={mode}: {title or '-'}"
                )

        if selected_files:
            lines.append("\n### Selected Local Paths")
            for item in selected_files:
                rel_path = str(item.get("relative_path", "")).strip()
                ext = str(item.get("extension", "")).strip() or "N/A"
                size_bytes = int(item.get("size_bytes") or 0)
                bundle_note_id = str(item.get("bundle_note_id", "")).strip() or "unknown"
                lines.append(
                    f"- `{rel_path}` ({ext}, {size_bytes} bytes) [from Card {bundle_note_id}]"
                )
                hints = [str(x).strip() for x in item.get("readme_hints") or [] if str(x).strip()]
                if hints:
                    lines.append(
                        f"  - README Hints: {self._short_list_for_log(hints, max_items=3)}"
                    )
        return "\n".join(lines).strip()

    @staticmethod
    def _parse_error_category_token(
        token: str,
    ) -> Optional[ExecutionErrorCategory]:
        text = str(token or "").strip().lower()
        if not text:
            return None
        try:
            return ExecutionErrorCategory(text)
        except ValueError:
            text = text.replace("-", "_").upper()
            try:
                return ExecutionErrorCategory[text]
            except Exception as exc:
                logger.debug("_parse_error_category_token: suppressed error: %s", exc)
                return None

    def _parse_category_set_env(
        self, env_name: str
    ) -> Optional[set[ExecutionErrorCategory]]:
        raw = os.getenv(env_name)
        if raw is None:
            return None
        categories: set[ExecutionErrorCategory] = set()
        for token in str(raw).split(","):
            category = self._parse_error_category_token(token)
            if category is not None:
                categories.add(category)
                continue
            stripped = str(token).strip()
            if stripped:
                logger.warning(
                    f"Unknown retry category {stripped!r} in {env_name}; ignoring."
                )
        return categories

    def _parse_category_limits_env(
        self, env_name: str
    ) -> Dict[ExecutionErrorCategory, int]:
        raw = os.getenv(env_name)
        if raw is None:
            return {}

        parsed: Dict[ExecutionErrorCategory, int] = {}
        entries = [entry.strip() for entry in str(raw).split(",") if entry.strip()]
        for entry in entries:
            if "=" not in entry:
                logger.warning(
                    f"Invalid retry limit entry {entry!r} in {env_name}; expected category=value."
                )
                continue
            key, value = entry.split("=", 1)
            category = self._parse_error_category_token(key)
            limit = self._parse_positive_int(value)
            if category is None:
                logger.warning(
                    f"Unknown retry category {key!r} in {env_name}; ignoring."
                )
                continue
            if limit is None:
                logger.warning(
                    f"Invalid retry limit value {value!r} for {key!r} in {env_name}; ignoring."
                )
                continue
            parsed[category] = limit
        return parsed

    def _build_execution_policy(self, max_fix_attempts: int) -> TaskExecutionPolicy:
        """
        Build retry policy with env overrides.

        Supported env vars:
        - TASK_RETRY_MAX_ATTEMPTS
        - TASK_RETRY_MAX_FIX_ATTEMPTS
        - TASK_RETRY_CATEGORY_LIMITS (e.g. "syntax_error=3,data_path_error=2")
        - TASK_RETRY_NON_RETRYABLE (comma-separated categories)
        - TASK_RETRY_FORCE_RETHINK (comma-separated categories)
        """
        policy = TaskExecutionPolicy()

        # Backward-compatible default: call-site parameter controls fallback max attempts.
        # Keep policy defaults as lower bound so we do not accidentally regress retry depth.
        fallback_attempts = self._parse_positive_int(str(max_fix_attempts)) or policy.max_attempts
        policy.max_attempts = max(policy.max_attempts, fallback_attempts)
        policy.max_fix_attempts = min(policy.max_fix_attempts, policy.max_attempts)

        env_max_attempts = env_flags.task_retry_max_attempts()
        if env_max_attempts is not None:
            policy.max_attempts = env_max_attempts

        env_max_fix_attempts = env_flags.task_retry_max_fix_attempts()
        if env_max_fix_attempts is not None:
            policy.max_fix_attempts = min(env_max_fix_attempts, policy.max_attempts)
        else:
            policy.max_fix_attempts = min(policy.max_fix_attempts, policy.max_attempts)

        for category, limit in list(policy.category_attempt_limits.items()):
            policy.category_attempt_limits[category] = max(1, min(limit, policy.max_attempts))

        category_limits = self._parse_category_limits_env("TASK_RETRY_CATEGORY_LIMITS")
        for category, limit in category_limits.items():
            policy.category_attempt_limits[category] = max(1, min(limit, policy.max_attempts))

        non_retryable = self._parse_category_set_env("TASK_RETRY_NON_RETRYABLE")
        if non_retryable is not None:
            policy.non_retryable_categories = non_retryable

        force_rethink = self._parse_category_set_env("TASK_RETRY_FORCE_RETHINK")
        if force_rethink is not None:
            policy.force_rethink_categories = force_rethink

        # A category cannot be both non-retryable and force-rethink.
        policy.force_rethink_categories = (
            policy.force_rethink_categories - policy.non_retryable_categories
        )
        return policy

    def _classify_execution_error_text(
        self,
        *,
        status: str,
        error_text: str,
        output_text: str = "",
    ) -> ExecutionErrorCategory:
        normalized_status = str(status or "").lower()
        merged_text = f"{str(error_text or '').lower()}\n{str(output_text or '').lower()}"

        if normalized_status == "timeout" or any(
            key in merged_text
            for key in (
                "timed out",
                "timeout",
                "deadline exceeded",
                "context deadline exceeded",
            )
        ):
            return ExecutionErrorCategory.TIMEOUT

        if any(
            key in merged_text
            for key in (
                "permissionerror",
                "permission denied",
                "operation not permitted",
                "read-only file system",
                "authenticationerror",
                "unauthorized",
                "forbidden",
                "access denied",
                "insufficient permissions",
                "invalid x-api-key",
                "invalid api key",
                "incorrect api key",
                "api key is invalid",
                "expired api key",
                "usage_limit_exceeded",
                "you've hit your usage limit",
                "quota exceeded",
                "rate limit exceeded",
                "insufficient_quota",
            )
        ):
            return ExecutionErrorCategory.PERMISSION

        if any(
            key in merged_text
            for key in (
                "syntaxerror",
                "indentationerror",
                "taberror",
                "invalid syntax",
            )
        ):
            return ExecutionErrorCategory.SYNTAX

        if any(
            key in merged_text
            for key in (
                "modulenotfounderror",
                "no module named",
                "importerror",
                "cannot import name",
            )
        ):
            return ExecutionErrorCategory.MISSING_DEPENDENCY

        if any(
            key in merged_text
            for key in (
                "filenotfounderror",
                "no such file or directory",
                "path does not exist",
                "notadirectoryerror",
                "isadirectoryerror",
            )
        ):
            return ExecutionErrorCategory.DATA_PATH

        shape_patterns = [
            r"\bkeyerror\b",
            r"\bindexerror\b",
            r"length mismatch",
            r"shape",
            r"columns? not found",
            r"could not convert",
            r"broadcast",
        ]
        if any(re.search(pattern, merged_text) for pattern in shape_patterns):
            return ExecutionErrorCategory.DATA_SHAPE

        if normalized_status in {"failed", "error"}:
            return ExecutionErrorCategory.RUNTIME
        return ExecutionErrorCategory.UNKNOWN

    def _decide_retry_action(
        self,
        *,
        policy: TaskExecutionPolicy,
        category: ExecutionErrorCategory,
        attempt: int,
        has_rethink_handler: bool,
    ) -> RetryAction:
        if attempt >= policy.max_attempts:
            return RetryAction.STOP

        if category in policy.non_retryable_categories:
            return RetryAction.STOP

        category_limit = policy.category_attempt_limits.get(category, policy.max_attempts)
        category_limit = max(1, min(category_limit, policy.max_attempts))
        if attempt >= category_limit:
            return RetryAction.STOP

        if has_rethink_handler and category in policy.force_rethink_categories:
            return RetryAction.RETHINK

        if has_rethink_handler and attempt >= policy.max_fix_attempts:
            return RetryAction.RETHINK

        return RetryAction.FIX

    def _is_plotting_task(
        self,
        task_title: str,
        task_description: str,
        *,
        is_visualization: bool = False,
    ) -> bool:
        strict = env_flags.code_reuse_strict_vis_only()
        if strict:
            return bool(is_visualization)

        return self._looks_like_plotting_task_text(
            task_title=task_title,
            task_description=task_description,
        )

    @staticmethod
    def _looks_like_plotting_task_text(
        *,
        task_title: str,
        task_description: str,
    ) -> bool:
        text = f"{task_title}\n{task_description}".lower()
        plotting_tokens = [
            "plot",
            "chart",
            "figure",
            "visualization",
            "visualisation",
            "graph",
            "scatter",
            "volcano",
            "heatmap",
            "histogram",
            "density",
            "bar chart",
            "line chart",
            "boxplot",
            "violin",
            "pca",
            "principal component",
            "umap",
            "tsne",
            "t-sne",
            "confusion matrix",
            "calibration",
            "scree",
            "network",
            "circos",
            "chord",
            "circular",
            "benchmark",
            "comparison plot",
        ]
        return any(token in text for token in plotting_tokens)

    @staticmethod
    def _extract_metric_names(task_title: str, task_description: str) -> List[str]:
        text = f"{task_title}\n{task_description}".lower()
        token_map = {
            "ari": r"\bari\b|adjusted rand",
            "nmi": r"\bnmi\b|normalized mutual",
            "auc": r"\bauc\b|roc[-\s]?auc",
            "f1": r"\bf1\b|f1[-\s]?score",
            "accuracy": r"\baccuracy\b",
            "precision": r"\bprecision\b",
            "recall": r"\brecall\b",
            "silhouette": r"\bsilhouette\b",
            "mse": r"\bmse\b|mean squared error",
            "rmse": r"\brmse\b|root mean squared error",
            "mae": r"\bmae\b|mean absolute error",
            "r2": r"\br2\b|r-squared|r squared",
            "pearson": r"\bpearson\b",
            "spearman": r"\bspearman\b",
            "logloss": r"\blog[-\s]?loss\b",
        }
        names: List[str] = []
        seen: Set[str] = set()
        for metric_name, pattern in token_map.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                if metric_name not in seen:
                    seen.add(metric_name)
                    names.append(metric_name)

        generic_stop = {
            "score",
            "scores",
            "metric",
            "metrics",
            "result",
            "results",
            "value",
            "values",
            "comparison",
            "baseline",
        }
        for match in re.finditer(r"\b([a-z][a-z0-9_]{2,24})\s*(?:score|metric)s?\b", text):
            token = str(match.group(1) or "").strip().lower()
            if not token or token in generic_stop:
                continue
            if token not in seen:
                seen.add(token)
                names.append(token)

        if not names and re.search(r"\b(metric|score|evaluate|evaluation)\b", text):
            names.append("metric")
        return names[:6]

    @classmethod
    def _is_metric_task_generic(cls, task_title: str, task_description: str) -> bool:
        return len(cls._extract_metric_names(task_title, task_description)) > 0

    @staticmethod
    def _infer_metric_family(metric_names: List[str]) -> str:
        names = {str(x or "").strip().lower() for x in (metric_names or [])}
        if names.intersection({"ari", "nmi", "silhouette"}):
            return "clustering"
        if names.intersection({"auc", "f1", "accuracy", "precision", "recall", "logloss"}):
            return "classification"
        if names.intersection({"mse", "rmse", "mae", "r2", "pearson", "spearman"}):
            return "regression"
        return "other"

    def _extract_metric_input_candidates(
        self,
        *,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        max_paths: int = 24,
    ) -> List[str]:
        candidates: List[str] = []
        seen: Set[str] = set()

        def _append_paths(paths: List[str]) -> None:
            nonlocal candidates
            for raw in paths:
                normalized = self._normalize_path_text(raw).rstrip(".,;:")
                if not normalized:
                    continue
                key = normalized.lower()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(normalized)
                if len(candidates) >= max_paths:
                    return

        _append_paths(self._extract_structured_artifact_paths(task_description, max_paths=max_paths))
        if len(candidates) < max_paths:
            _append_paths(self._extract_structured_artifact_paths(subtask_results, max_paths=max_paths))
        if len(candidates) < max_paths:
            _append_paths(self._extract_structured_artifact_paths(gathered_info, max_paths=max_paths))
        if len(candidates) < max_paths:
            _append_paths([Path(meta.file_path).as_posix() for meta in (self.metadata_list or [])[:max_paths]])
        return candidates[:max_paths]

    @staticmethod
    def _build_metric_input_signature(metric_names: List[str], input_paths: List[str]) -> str:
        seed_obj = {
            "metric_names": sorted({str(x).strip().lower() for x in (metric_names or []) if str(x).strip()}),
            "input_paths": sorted(
                {
                    str(path).strip().replace("\\", "/").lower()
                    for path in (input_paths or [])
                    if str(path).strip()
                }
            ),
        }
        seed_text = json.dumps(seed_obj, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:16]

    def _find_reusable_metric_plan(
        self,
        *,
        metric_names: List[str],
        metric_family: str,
        input_signature: str,
    ) -> Optional[Dict[str, Any]]:
        notes_map = self.evidence_store.load_notes_map()
        metric_set = {str(x).strip().lower() for x in (metric_names or []) if str(x).strip()}
        candidates: List[Dict[str, Any]] = []
        family_fallback: List[Dict[str, Any]] = []
        metric_fallback: List[Dict[str, Any]] = []
        for note_id, note in notes_map.items():
            if not isinstance(note, dict):
                continue
            tags = {str(x).strip().lower() for x in (note.get("tags") or []) if str(x).strip()}
            if "card:metric_plan" not in tags:
                continue
            metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
            note_metric_names = {
                str(x).strip().lower()
                for x in (metadata.get("metric_names") or [])
                if str(x).strip()
            }
            note_signature = str(metadata.get("input_signature", "")).strip()
            row = {
                "note_id": str(note_id),
                "created_at": str(note.get("created_at", "")),
                "plan": metadata.get("plan") if isinstance(metadata.get("plan"), dict) else {},
                "metric_names": sorted(note_metric_names),
                "metric_family": str(metadata.get("metric_family", "")).strip(),
                "input_signature": note_signature,
            }
            if metric_set and note_metric_names.intersection(metric_set) and note_signature == input_signature:
                candidates.append(row)
                continue
            if (
                str(row["metric_family"]).strip().lower() == str(metric_family).strip().lower()
                and note_signature == input_signature
            ):
                family_fallback.append(row)
                continue
            if metric_set and note_metric_names.intersection(metric_set):
                metric_fallback.append(row)

        def _pick(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not rows:
                return None
            rows_sorted = sorted(rows, key=lambda item: str(item.get("created_at", "")), reverse=True)
            return rows_sorted[0]

        return _pick(candidates) or _pick(family_fallback) or _pick(metric_fallback)

    @staticmethod
    def _metric_plan_to_prompt_block(metric_plan: Dict[str, Any]) -> str:
        if not isinstance(metric_plan, dict) or not metric_plan:
            return ""
        try:
            plan_json = json.dumps(metric_plan, ensure_ascii=False, indent=2)
        except Exception:
            plan_json = str(metric_plan)
        return (
            "## Metric Plan (Reuse First)\n"
            "A previous metric pipeline is available. Prefer reusing it for consistency.\n"
            "If you intentionally change any preprocessing/reduction/clustering/score parameters, "
            "you MUST explain the change in code comments and ensure outputs remain reproducible.\n\n"
            f"{plan_json}"
        )

    def _draft_metric_plan(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        metric_names: List[str],
        metric_family: str,
        input_paths: List[str],
        input_signature: str,
        reusable_plan: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        previous_plan_json = "{}"
        previous_note_id = ""
        previous_hit = False
        if reusable_plan:
            previous_hit = True
            previous_note_id = str(reusable_plan.get("note_id", "")).strip()
            try:
                previous_plan_json = json.dumps(reusable_plan.get("plan") or {}, ensure_ascii=False, indent=2)
            except Exception:
                previous_plan_json = "{}"

        prompt = f"""You are planning a reproducible metric-computation pipeline for a code task.

Task title: {task_title}
Task description: {self._trim_text(task_description, max_chars=5000)}
Metric names (detected): {", ".join(metric_names) if metric_names else "(unknown)"}
Metric family: {metric_family}
Input signature: {input_signature}
Candidate input paths:
{chr(10).join(f"- {p}" for p in input_paths[:16]) if input_paths else "- (none)"}

Subtask results (truncated):
{self._trim_text(subtask_results, max_chars=8000) or "(none)"}

Gathered info (truncated):
{self._trim_text(gathered_info, max_chars=8000) or "(none)"}

Previous reusable metric plan hit: {previous_hit}
Previous plan note_id: {previous_note_id or "(none)"}
Previous plan JSON:
{previous_plan_json}

Return STRICT JSON only with schema:
{{
  "metric_names": ["ari"],
  "metric_family": "clustering",
  "inputs": ["results/xxx.csv"],
  "preprocess": {{}},
  "dim_reduction": {{}},
  "model_or_algorithm": "kmeans",
  "algorithm_params": {{}},
  "scoring": {{}},
  "output_targets": ["results/metrics_xxx.csv"],
  "rationale": "short rationale",
  "reuse_decision": {{
    "reused_previous_plan": true,
    "source_note_id": "{previous_note_id}",
    "changed": false,
    "change_note": ""
  }}
}}

Rules:
1. Prefer reusing previous plan when available.
2. If changed=true, change_note must explain why.
3. Keep plan concrete for reproducibility (normalization/PCA/clustering/score params where applicable).
4. Do not invent unavailable inputs.
"""
        parsed = None
        try:
            raw = self.llm_service.chat(prompt=prompt, temperature=0.1)
            parsed = self._extract_json_object(raw)
        except Exception as e:
            logger.warning("Metric plan generation failed; using fallback plan. err=%s", e)

        if not isinstance(parsed, dict):
            parsed = {}
        normalized_metric_names = self._uniq_str_list(
            parsed.get("metric_names") if isinstance(parsed.get("metric_names"), list) else metric_names
        ) or list(metric_names)
        reuse_decision_raw = parsed.get("reuse_decision") if isinstance(parsed.get("reuse_decision"), dict) else {}
        reuse_decision = {
            "reused_previous_plan": bool(reuse_decision_raw.get("reused_previous_plan", bool(reusable_plan))),
            "source_note_id": str(
                reuse_decision_raw.get("source_note_id")
                or (reusable_plan.get("note_id") if reusable_plan else "")
                or ""
            ).strip(),
            "changed": bool(reuse_decision_raw.get("changed", False)),
            "change_note": str(reuse_decision_raw.get("change_note", "")).strip(),
        }
        if reuse_decision["changed"] and not reuse_decision["change_note"]:
            reuse_decision["change_note"] = "Changed from previous plan due to task-specific requirements."

        return {
            "metric_names": normalized_metric_names,
            "metric_family": str(parsed.get("metric_family") or metric_family or "other").strip().lower(),
            "inputs": self._uniq_str_list(parsed.get("inputs") if isinstance(parsed.get("inputs"), list) else input_paths),
            "preprocess": parsed.get("preprocess") if isinstance(parsed.get("preprocess"), dict) else {},
            "dim_reduction": parsed.get("dim_reduction") if isinstance(parsed.get("dim_reduction"), dict) else {},
            "model_or_algorithm": str(parsed.get("model_or_algorithm", "")).strip(),
            "algorithm_params": parsed.get("algorithm_params") if isinstance(parsed.get("algorithm_params"), dict) else {},
            "scoring": parsed.get("scoring") if isinstance(parsed.get("scoring"), dict) else {},
            "output_targets": self._uniq_str_list(
                parsed.get("output_targets") if isinstance(parsed.get("output_targets"), list) else []
            ),
            "rationale": str(parsed.get("rationale", "")).strip(),
            "reuse_decision": reuse_decision,
            "input_signature": input_signature,
        }

    @staticmethod
    def _format_small_dict(value: Dict[str, Any], *, max_items: int = 8) -> str:
        if not isinstance(value, dict) or not value:
            return "(none)"
        pairs: List[str] = []
        for idx, (k, v) in enumerate(value.items()):
            if idx >= max_items:
                pairs.append("...")
                break
            pairs.append(f"{k}={v}")
        return ", ".join(pairs) if pairs else "(none)"

    def _render_metric_plan_summary(self, metric_plan: Dict[str, Any]) -> str:
        metric_names = self._uniq_str_list(metric_plan.get("metric_names") or [])
        algo = str(metric_plan.get("model_or_algorithm", "")).strip() or "(unspecified)"
        preprocess = self._format_small_dict(metric_plan.get("preprocess") or {})
        dim_reduction = self._format_small_dict(metric_plan.get("dim_reduction") or {})
        algo_params = self._format_small_dict(metric_plan.get("algorithm_params") or {})
        scoring = self._format_small_dict(metric_plan.get("scoring") or {})
        return (
            f"metrics={','.join(metric_names) if metric_names else 'metric'} | "
            f"algorithm={algo} ({algo_params}) | "
            f"preprocess={preprocess} | dim_reduction={dim_reduction} | scoring={scoring}"
        )

    def _persist_metric_plan_card(
        self,
        *,
        task_title: str,
        metric_plan: Dict[str, Any],
        task_type: str = "code",
        status: str = "completed",
    ) -> Optional[str]:
        if not isinstance(metric_plan, dict) or not metric_plan:
            return None
        metric_names = self._uniq_str_list(metric_plan.get("metric_names") or [])
        metric_family = str(metric_plan.get("metric_family", "other")).strip().lower() or "other"
        input_signature = str(metric_plan.get("input_signature", "")).strip()
        reuse_decision = metric_plan.get("reuse_decision") if isinstance(metric_plan.get("reuse_decision"), dict) else {}
        source_note_id = str(reuse_decision.get("source_note_id", "")).strip()
        changed = bool(reuse_decision.get("changed", False))

        plan_payload = json.dumps(metric_plan, ensure_ascii=False, sort_keys=True)
        note_seed = (
            f"metric_plan|{self._data_fingerprint}|{','.join(metric_names)}|"
            f"{input_signature}|{hashlib.sha1(plan_payload.encode('utf-8')).hexdigest()}"
        )
        note_id = self._stable_note_id(note_seed)
        summary = self._render_metric_plan_summary(metric_plan)
        supports = json.dumps(metric_plan, ensure_ascii=False, indent=2)
        title_metric = metric_names[0] if metric_names else "metric"
        tags = [
            "card:metric_plan",
            f"metric_family:{metric_family}",
            f"data_fp:{self._data_fingerprint[:12]}",
        ]
        for name in metric_names[:4]:
            tags.append(f"metric:{name}")
        if source_note_id:
            tags.append("metric_plan:reused")
        if changed:
            tags.append("metric_plan:changed")

        note = {
            "note_id": note_id,
            "title": f"Metric Plan / {title_metric.upper()} / {task_title}",
            "claim": "This task follows a structured metric-computation protocol for reproducibility.",
            "supports": supports,
            "summary": summary,
            "task_id": f"metric_plan:{input_signature or title_metric}",
            "task_type": task_type,
            "status": status,
            "tags": tags,
            "sources": [],
            "artifacts": [],
            "quality_score": 88,
            "semantic_text": "\n".join(
                [
                    f"metric names: {', '.join(metric_names)}",
                    f"metric family: {metric_family}",
                    f"input signature: {input_signature}",
                    summary,
                    f"source plan note: {source_note_id}" if source_note_id else "",
                    f"change note: {reuse_decision.get('change_note', '')}" if changed else "",
                ]
            ).strip(),
            "metadata": {
                "report_eligible": True,
                "metric_names": metric_names,
                "metric_family": metric_family,
                "input_signature": input_signature,
                "plan": metric_plan,
                "reused_previous_plan": bool(reuse_decision.get("reused_previous_plan", False)),
                "source_note_id": source_note_id,
                "changed": changed,
                "change_note": str(reuse_decision.get("change_note", "")).strip(),
            },
        }
        try:
            result = self.evidence_store.write_note(note)
            return str(result.get("note_id", "")).strip() or note_id
        except Exception as e:
            logger.warning("Failed to persist metric plan card: %s", e)
            return None

    def _extract_structured_artifact_paths(
        self,
        text: str,
        *,
        max_paths: int = 16,
    ) -> List[str]:
        blob = str(text or "")
        if not blob.strip():
            return []
        pattern = re.compile(
            r"([A-Za-z0-9_\-./\\]+?\.(?:csv|tsv|json|jsonl|npy|npz|parquet|pkl|pickle))",
            re.IGNORECASE,
        )
        paths: List[str] = []
        seen: Set[str] = set()
        for match in pattern.finditer(blob):
            candidate = self._normalize_path_text(match.group(1)).rstrip(".,;:")
            lower = candidate.lower()
            if not candidate or lower.startswith("http://") or lower.startswith("https://"):
                continue
            if lower in seen:
                continue
            seen.add(lower)
            paths.append(candidate)
            if len(paths) >= max_paths:
                break
        return paths

    @staticmethod
    def _is_structured_data_path(path: str) -> bool:
        lower = str(path or "").strip().lower()
        if not lower:
            return False
        return lower.endswith(
            (
                ".csv",
                ".tsv",
                ".json",
                ".jsonl",
                ".npy",
                ".npz",
                ".parquet",
                ".pkl",
                ".pickle",
            )
        )

    @staticmethod
    def _is_reusable_upstream_structured_path(path: str) -> bool:
        normalized = str(path or "").strip().replace("\\", "/").lower()
        if not normalized:
            return False
        name = Path(normalized).name
        if name in {"node_output.json", "report.json", "report_outline.json"}:
            return False
        if "/node_" in normalized and name.endswith(".json"):
            return False
        if normalized.endswith(
            (
                ".csv",
                ".tsv",
                ".parquet",
                ".npy",
                ".npz",
                ".json",
                ".jsonl",
                ".pkl",
                ".pickle",
            )
        ):
            return True
        if bool(re.search(r"(?:^|/)metrics_[^/]+\.csv$", normalized)):
            return True
        return False

    def _resolve_existing_output_paths(self, candidates: List[str]) -> List[str]:
        resolved: List[str] = []
        seen: Set[str] = set()
        for raw in candidates:
            normalized = self._normalize_path_text(raw).rstrip(".,;:")
            if not normalized:
                continue
            if not self._is_reusable_upstream_structured_path(normalized):
                continue

            lookup_candidates: List[Path] = []
            candidate_path = Path(normalized)
            if candidate_path.is_absolute():
                lookup_candidates.append(candidate_path)
            else:
                lookup_candidates.append(Path(self.output_dir) / normalized)
                lookup_candidates.append(Path(self.output_dir) / "results" / candidate_path.name)

            matched_path: Optional[Path] = None
            for path in lookup_candidates:
                try:
                    if path.exists() and path.is_file():
                        matched_path = path.resolve()
                        break
                except Exception as exc:
                    logger.debug("_resolve_existing_output_paths: suppressed error: %s", exc)
                    continue
            if matched_path is None:
                continue

            try:
                rel = matched_path.relative_to(Path(self.output_dir).resolve()).as_posix()
            except Exception:
                rel = matched_path.as_posix()
            key = rel.lower()
            if key in seen:
                continue
            seen.add(key)
            resolved.append(rel)
        return resolved

    def _extract_upstream_structured_paths(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
    ) -> List[str]:
        direct_paths = self._extract_structured_artifact_paths(subtask_results, max_paths=64)
        resolved_direct = self._resolve_existing_output_paths(direct_paths)
        if resolved_direct:
            return resolved_direct

        query = "\n".join(
            [
                task_title.strip(),
                task_description.strip(),
                subtask_results.strip(),
            ]
        ).strip()
        file_tag = f"data_fp:{self._data_fingerprint[:12]}"
        rows = self.evidence_store.search_similar_notes(
            query_text=query,
            top_k=10,
            min_similarity=0.55,
            tags=[file_tag],
        )
        if not rows:
            rows = self.evidence_store.search_similar_notes(
                query_text=query,
                top_k=10,
                min_similarity=0.55,
            )
        notes_map = self.evidence_store.load_notes_map()
        collected: List[str] = []
        seen: Set[str] = set()
        for row in rows:
            note_id = str(row.get("note_id", "")).strip()
            note = notes_map.get(note_id) if note_id else None
            if not isinstance(note, dict):
                continue
            for path in self._collect_note_paths(note):
                normalized = self._normalize_path_text(path)
                if not self._is_structured_data_path(normalized):
                    continue
                if not self._is_reusable_upstream_structured_path(normalized):
                    continue
                key = normalized.lower()
                if key in seen:
                    continue
                seen.add(key)
                collected.append(normalized)
                if len(collected) >= 24:
                    break
            if len(collected) >= 24:
                break
        return self._resolve_existing_output_paths(collected)

    def _select_structured_reuse_plan(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        is_visualization: bool = False,
    ) -> StructuredReusePlan:
        if not self._is_plotting_task(
            task_title,
            task_description,
            is_visualization=is_visualization,
        ):
            return StructuredReusePlan(
                mode="none",
                upstream_structured_paths=[],
                rationale="Non-plotting task.",
            )
        upstream_paths = self._extract_upstream_structured_paths(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
        )
        if upstream_paths:
            return StructuredReusePlan(
                mode="reuse",
                upstream_structured_paths=upstream_paths,
                rationale="Upstream structured artifacts are available for plotting.",
            )
        return StructuredReusePlan(
            mode="bootstrap",
            upstream_structured_paths=[],
            rationale="No reusable upstream structured artifact found.",
        )

    def _extract_code_write_paths(self, code: str, *, max_paths: int = 32) -> List[str]:
        text = str(code or "")
        if not text.strip():
            return []
        patterns = [
            re.compile(
                r"\.(?:to_csv|to_json|to_parquet|to_pickle|to_excel|savefig|save|dump)\s*\(\s*[rubf]*['\"]([^'\"]+)['\"]",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bopen\s*\(\s*[rubf]*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa+]+['\"]",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bnp\.save(?:z)?\s*\(\s*[rubf]*['\"]([^'\"]+)['\"]",
                re.IGNORECASE,
            ),
        ]
        paths: List[str] = []
        seen: Set[str] = set()
        for pattern in patterns:
            for match in pattern.finditer(text):
                candidate = self._normalize_path_text(match.group(1)).rstrip(".,;:")
                if not candidate:
                    continue
                key = candidate.lower()
                if key in seen:
                    continue
                seen.add(key)
                paths.append(candidate)
                if len(paths) >= max_paths:
                    return paths
        return paths

    def _code_references_any_upstream_path(
        self,
        *,
        code: str,
        upstream_paths: List[str],
    ) -> bool:
        code_lower = str(code or "").lower()
        if not code_lower.strip():
            return False
        for path in upstream_paths:
            normalized = self._normalize_path_text(path)
            if not normalized:
                continue
            full_key = normalized.lower()
            base_key = Path(normalized).name.lower()
            if full_key and full_key in code_lower:
                return True
            if base_key and base_key in code_lower:
                return True
        return False

    def _code_overwrites_upstream_paths(
        self,
        *,
        code: str,
        upstream_paths: List[str],
    ) -> List[str]:
        write_paths = self._extract_code_write_paths(code)
        if not write_paths or not upstream_paths:
            return []

        upstream_full = {self._normalize_path_text(p).lower() for p in upstream_paths if p}
        upstream_base = {
            Path(self._normalize_path_text(p)).name.lower()
            for p in upstream_paths
            if self._normalize_path_text(p)
        }
        collided: List[str] = []
        for path in write_paths:
            normalized = self._normalize_path_text(path).lower()
            if not normalized:
                continue
            basename = Path(normalized).name.lower()
            if normalized in upstream_full or basename in upstream_base:
                collided.append(path)
        return collided

    @staticmethod
    def _code_contains_metric_recompute_signal(code: str) -> bool:
        text = str(code or "").lower()
        if not text.strip():
            return False
        patterns = [
            r"\badjusted_rand_score\b",
            r"\bnormalized_mutual_info_score\b",
            r"\bsilhouette_score\b",
            r"\bkmeans\b",
            r"\bdbscan\b",
            r"\bagglomerativeclustering\b",
            r"\bspectralclustering\b",
            r"\bmini_batch_kmeans\b",
            r"\bpca\s*\(",
            r"\bfit_predict\s*\(",
        ]
        return any(re.search(pattern, text) for pattern in patterns)

    def _validate_structured_reuse_plan_on_success(
        self,
        *,
        plan: StructuredReusePlan,
        code: str,
    ) -> Optional[Tuple[ExecutionErrorCategory, str]]:
        if plan.mode == "none":
            return None

        if plan.mode == "reuse":
            references_upstream = self._code_references_any_upstream_path(
                code=code,
                upstream_paths=plan.upstream_structured_paths,
            )
            if not references_upstream:
                return (
                    ExecutionErrorCategory.DATA_PATH,
                    "Reuse mode violation: code did not reference any upstream structured artifact.",
                )

            overwrite_paths = self._code_overwrites_upstream_paths(
                code=code,
                upstream_paths=plan.upstream_structured_paths,
            )
            if overwrite_paths:
                return (
                    ExecutionErrorCategory.RUNTIME,
                    "Reuse mode violation: code attempts to overwrite upstream artifacts: "
                    + ", ".join(overwrite_paths[:6]),
                )

            if self._code_contains_metric_recompute_signal(code):
                return (
                    ExecutionErrorCategory.RUNTIME,
                    "Reuse mode violation: plotting task includes metric recomputation signals; "
                    "reuse upstream structured metrics instead.",
                )
            return None

        # bootstrap mode: do not enforce hard failure to avoid false positives.
        return None

    @staticmethod
    def _infer_plot_family(
        task_title: str,
        task_description: str,
        subtask_results: str = "",
    ) -> str:
        text = f"{task_title}\n{task_description}\n{subtask_results}".lower()
        complex_family = TaskExecutorCoreMixin._plot_family_for_complex_visual_type(
            TaskExecutorCoreMixin._infer_complex_visual_type(text)
        )
        if complex_family:
            return complex_family
        if "volcano" in text:
            return "volcano"
        if any(token in text for token in ["pca", "principal component", "umap", "tsne", "t-sne", "embedding", "projection"]):
            return "embedding"
        if any(token in text for token in ["confusion matrix", "confusion"]):
            return "confusion-matrix"
        if any(token in text for token in ["calibration", "reliability", "confidence vs", "confidence-versus"]):
            return "calibration"
        if any(token in text for token in ["effect size", "effect-size", "odds ratio", "beta coefficient", "fold change"]):
            return "effect-size"
        if any(token in text for token in ["circos", "chord diagram", "circular genome", "circular genomic", "synteny", "ribbon plot"]):
            return "circos"
        if any(token in text for token in ["network", "graph topology", "pathway network", "interaction"]):
            return "pathway-network" if any(token in text for token in ["pathway", "gene", "protein"]) else "network"
        if any(token in text for token in ["composition", "proportion", "fraction", "percentage breakdown"]):
            return "composition"
        if any(token in text for token in ["missingness", "missing data", "missing value", "retained", "dropped"]):
            return "missingness"
        if any(token in text for token in ["coverage", "depth", "hit coverage", "sample coverage"]):
            return "coverage"
        if any(token in text for token in ["quality control", "quality-control", "qc", "diagnostic"]):
            return "quality-control"
        if any(token in text for token in ["heatmap", "matrix", "confusion matrix", "correlation matrix"]):
            return "heatmap"
        if any(token in text for token in ["trajectory", "trend", "time series", "epoch", "iteration", "over time"]):
            return "line"
        if any(token in text for token in ["scatter", "correlation", "relationship", "umap", "tsne", "pca", "volcano"]):
            return "scatter"
        if any(token in text for token in ["distribution", "histogram", "density", "violin", "boxplot", "box plot"]):
            return "distribution"
        if any(token in text for token in ["pathway", "gene set", "enrichment", "rank", "top features", "top genes"]):
            return "ranked-comparison"
        if any(token in text for token in ["compare", "comparison", "benchmark", "ablation", "method", "methods"]):
            return "comparison"
        return "comparison"

    @staticmethod
    def _infer_plot_goal(
        *,
        plot_family: str,
        task_title: str,
        task_description: str,
    ) -> str:
        text = f"{task_title}\n{task_description}".lower()
        if plot_family == "volcano":
            return "Separate statistically strong differential signals from background points with explicit effect-size and significance thresholds."
        if plot_family == "embedding":
            return "Show sample or entity separation in a low-dimensional projection while preserving group labels and outliers."
        if plot_family == "confusion-matrix":
            return "Expose error structure across classes or contexts rather than reporting only aggregate accuracy."
        if plot_family == "calibration":
            return "Show whether confidence or probability estimates align with observed correctness."
        if plot_family == "effect-size":
            return "Highlight effect magnitude, direction, and uncertainty for the strongest signals."
        if plot_family == "pathway-network":
            return "Connect ranked biological entities or pathways into an interpretable mechanism-oriented view."
        if plot_family == "composite":
            return "Create an integrated complex scientific figure that links matrix, relationship, flow, hierarchy, genomic, or multivariate structure to one report claim."
        if plot_family == "composition":
            return "Show relative composition across groups without hiding small but meaningful categories."
        if plot_family == "missingness":
            return "Make missing data, filtering, and retained sample structure explicit for quality assessment."
        if plot_family == "coverage":
            return "Show how evidence or hit coverage is distributed across the analyzed entities."
        if plot_family == "quality-control":
            return "Surface data-quality diagnostics that affect trust in the downstream results."
        if plot_family == "network":
            return "Show relationships among entities while keeping node and edge semantics readable."
        if plot_family == "circos":
            return "Show circular genomic/entity relationships with ordered sectors, readable tracks, and sparse explicit links."
        if plot_family == "heatmap":
            return "Expose a matrix-like signal pattern while preserving exact local differences."
        if plot_family == "line":
            return "Show a trend over an ordered axis and make cross-series changes easy to compare."
        if plot_family == "scatter":
            return "Reveal relationships, gradients, or cluster separation without hiding point density."
        if plot_family == "distribution":
            return "Communicate spread, skew, and outliers rather than only central tendency."
        if plot_family == "ranked-comparison":
            if any(token in text for token in ["pathway", "gene set", "enrichment"]):
                return "Highlight the ordering and effect size of top bioinformatics hits with readable labels and an explicit ranking metric."
            return "Compare ranked entities clearly and emphasize the top signal without clutter."
        return "Compare methods or groups cleanly and make the main ranking or contrast immediately obvious."

    @staticmethod
    def _infer_visualization_role(
        *,
        task_title: str,
        task_description: str,
        plot_family: str = "",
    ) -> str:
        text = f"{task_title}\n{task_description}\n{plot_family}".lower()
        if any(token in text for token in ["missingness", "quality", "qc", "filter", "retained", "dropped", "diagnostic"]):
            return "quality-control"
        if any(token in text for token in ["rank", "top ", "feature importance", "pathway", "enrichment", "gene set"]):
            return "ranking"
        if any(token in text for token in ["confidence", "calibration", "error", "uncertainty", "confusion"]):
            return "uncertainty"
        if any(token in text for token in ["network", "mechanism", "pathway network", "interaction"]):
            return "mechanism"
        if any(token in text for token in ["circos", "chord", "circular genome", "synteny", "ribbon"]):
            return "mechanism"
        if any(token in text for token in ["overview", "distribution", "composition", "sample", "cohort", "pca", "embedding"]):
            return "data-overview"
        if any(token in text for token in ["result", "differential", "association", "performance", "benchmark", "effect"]):
            return "core-result"
        return "supporting-evidence"

    @staticmethod
    def _normalize_figure_budget(value: Any, *, default: int = 2) -> int:
        try:
            parsed = int(value) if value is not None and str(value).strip() else default
        except (TypeError, ValueError):
            parsed = default
        return max(1, min(3, parsed))

    def _infer_figure_budget(
        self,
        *,
        task_title: str,
        task_description: str,
        plot_family: str,
        visualization_role: str,
        configured_budget: Any = None,
    ) -> int:
        if configured_budget is not None:
            return self._normalize_figure_budget(configured_budget, default=2)
        text = f"{task_title}\n{task_description}\n{plot_family}\n{visualization_role}".lower()
        if any(token in text for token in ["figure pack", "multi-panel", "multiple figures", "dashboard"]):
            return 3
        if plot_family in {
            "volcano",
            "embedding",
            "confusion-matrix",
            "calibration",
            "effect-size",
            "pathway-network",
            "circos",
            "composite",
            "ranked-comparison",
            "missingness",
            "quality-control",
        }:
            return 2
        if visualization_role in {"core-result", "quality-control", "ranking", "uncertainty"}:
            return 2
        return 1

    def _build_plot_design_brief(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        reuse_plan: StructuredReusePlan,
        is_visualization: bool = False,
    ) -> str:
        if not self._is_plotting_task(
            task_title,
            task_description,
            is_visualization=is_visualization,
        ):
            return ""

        plot_family = self._infer_plot_family(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
        )
        goal = self._infer_plot_goal(
            plot_family=plot_family,
            task_title=task_title,
            task_description=task_description,
        )
        family_recommendations = {
            "comparison": "Prefer grouped bar charts, dot plots, or lollipop plots for method comparisons; avoid crowded multi-panel layouts unless strictly necessary.",
            "ranked-comparison": "Prefer sorted horizontal bars, dot plots, or lollipop plots; keep the top-ranked items readable and label the ranking metric directly.",
            "line": "Prefer solid primary lines with markers at each data point; use dashed lines only for baselines or secondary references.",
            "scatter": "Prefer solid markers and encode categories with both color and shape when multiple groups are present.",
            "volcano": "Use effect size on the x-axis and significance on the y-axis, with threshold lines and a small labeled set of strongest hits.",
            "embedding": "Use PCA/UMAP/t-SNE-style axes only when the data support them; encode groups with color and marker shape.",
            "confusion-matrix": "Use an annotated matrix with normalized and/or raw values, and keep class labels readable.",
            "calibration": "Use reliability curves or confidence bins with a diagonal reference line and observed correctness.",
            "effect-size": "Use forest, lollipop, or signed dot plots that preserve direction, magnitude, and uncertainty when available.",
            "pathway-network": "Use compact network or pathway relationship layouts only when relationships are explicit; otherwise fall back to ranked pathway charts.",
            "composition": "Prefer stacked bars, proportional dot plots, or small multiples over pie charts for group composition.",
            "missingness": "Use missingness heatmaps or retained/dropped count summaries that make filtering transparent.",
            "coverage": "Show coverage as ranked bars, cumulative curves, or distribution views depending on the available metric.",
            "quality-control": "Use diagnostic plots that expose anomalies, filtering effects, and sample-level quality variation.",
            "network": "Use readable node-link diagrams only for small explicit relationship sets; otherwise summarize relationships as a matrix.",
            "circos": "Use a circos/chord layout only for ordered sectors with explicit links; keep tracks sparse, sector labels readable, and link opacity restrained.",
            "composite": "Use an integrated complex layout only when the data support matrix-link, flow, hierarchy, clustered-matrix, set-overlap, genomic-track, or multivariate structure; ordinary grouped bars/lines/boxplots/scatters do not satisfy a composite requirement.",
            "distribution": "Prefer box/violin/histogram views that expose spread and outliers; do not collapse everything to a single mean bar.",
            "heatmap": "Prefer square cells, a perceptually uniform colormap, and in-cell annotations when the matrix is small enough to remain legible.",
        }

        lines = [
            "## Plot Design Brief",
            f"- Preferred plot family: {plot_family}",
            f"- Communicative goal: {goal}",
            f"- Family-specific recommendation: {family_recommendations.get(plot_family, family_recommendations['comparison'])}",
            "- Treat this as a publication-style figure pack, not a quick exploratory sketch.",
            "- In this project, prefer concise, bioinformatics-oriented visuals that foreground quantitative evidence and biological interpretation.",
            "- If multiple reportable views are useful, produce a small non-duplicate figure pack rather than repeated variants of the same chart.",
            "- Use deliberate, readable visual encodings that fit the data and preserve group/method meaning across panels.",
            "- Use a low-saturation cool-toned scientific color style, with only one restrained warm accent color for highlighting key results. Avoid rainbow palettes, neon colors, highly saturated colors, and decorative color schemes.",
        ]
        if reuse_plan.mode == "reuse" and reuse_plan.upstream_structured_paths:
            lines.append("- Design the figure around the already-computed structured metrics instead of rebuilding the analysis from scratch.")
        if plot_family == "ranked-comparison":
            lines.append("- For pathway, gene-set, or feature rankings, sort clearly by the reported metric and keep long labels readable.")
        return "\n".join(lines)

    def _get_figure_reference_retriever(self) -> FigureReferenceRetriever:
        cached = getattr(self, "_figure_reference_retriever", None)
        if isinstance(cached, FigureReferenceRetriever):
            return cached
        retriever = FigureReferenceRetriever()
        setattr(self, "_figure_reference_retriever", retriever)
        return retriever

    def _get_figure_critic(self) -> FigureCritic:
        cached = getattr(self, "_figure_critic", None)
        if isinstance(cached, FigureCritic):
            return cached
        critic = FigureCritic()
        setattr(self, "_figure_critic", critic)
        return critic

    def _prepare_figure_reference_context(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        plot_family: str,
        is_visualization: bool = False,
    ) -> Dict[str, Any]:
        if not env_flags.figure_reference_prompt_enabled():
            return {}
        if not self._is_plotting_task(
            task_title,
            task_description,
            is_visualization=is_visualization,
        ):
            return {}
        try:
            context = self._get_figure_reference_retriever().build_context(
                task_title=task_title,
                task_description=task_description,
                plot_family=plot_family,
                subtask_results=subtask_results,
                visualization_purpose=task_title,
                visualization_analysis=subtask_results,
                top_k=3,
            )
        except Exception as e:
            logger.warning("Figure reference retrieval skipped: %s", e)
            return {}

        prompt_block = self._hard_truncate_text(
            str(context.get("reference_prompt_block") or ""),
            max_chars=5000,
        )
        planner_spec = self._hard_truncate_text(
            str(context.get("figure_planner_spec") or ""),
            max_chars=4000,
        )
        context["reference_prompt_block"] = prompt_block
        context["figure_planner_spec"] = planner_spec
        context["reference_summary"] = list(context.get("reference_summary") or [])[:3]
        context["reference_ids"] = list(context.get("reference_ids") or [])[:3]
        context["style_cues"] = list(context.get("style_cues") or [])[:8]
        context["reference_visual_patterns"] = list(context.get("reference_visual_patterns") or [])[:6]
        return context

    @staticmethod
    def _build_figure_critic_retry_guidance(figure_critic_summary: Dict[str, Any]) -> str:
        issues = [str(item).strip() for item in list(figure_critic_summary.get("critic_issues") or []) if str(item).strip()]
        revised_plot_spec = str(figure_critic_summary.get("revised_plot_spec") or "").strip()
        if not issues and not revised_plot_spec:
            return ""
        lines = ["## Figure Critique Guidance"]
        if issues:
            lines.append("- Critique issues:")
            lines.extend(f"  - {issue}" for issue in issues[:8])
        if revised_plot_spec:
            lines.append("- Revised plot spec:")
            lines.append(revised_plot_spec)
        lines.append("- Regenerate the figure artifacts accordingly while keeping the final response JSON-only.")
        return "\n".join(lines)

    def _resolve_visual_repair_path(self, path_text: str) -> Optional[Path]:
        normalized = self._normalize_path_text(str(path_text or ""))
        if not normalized:
            return None
        candidate = Path(normalized)
        if not candidate.is_absolute():
            candidate = Path(self.output_dir) / normalized
        try:
            candidate = candidate.resolve()
        except Exception as exc:
            logger.debug("_resolve_visual_repair_path: suppressed error: %s", exc)
        if candidate.is_file():
            return candidate
        return None

    def _visual_repair_relative_path(self, path: Path, fallback: str = "") -> str:
        output_root = Path(self.output_dir).resolve()
        try:
            return path.resolve().relative_to(output_root).as_posix()
        except Exception as exc:
            logger.debug("_visual_repair_relative_path: suppressed error: %s", exc)
            return self._normalize_path_text(fallback) or path.as_posix()

    def _collect_visual_repair_code_context(
        self,
        artifacts: List[str],
        *,
        max_files: int = 5,
        max_chars_per_file: int = 16000,
        total_max_chars: int = 60000,
    ) -> List[Dict[str, Any]]:
        output_root = Path(self.output_dir).resolve()
        scripts_dir = output_root / "scripts"
        candidates: Dict[str, Dict[str, Any]] = {}
        plotting_tokens = (
            "matplotlib",
            "seaborn",
            "plotly",
            "bokeh",
            "altair",
            "pycirclize",
            "circos",
            "chord",
            "networkx",
            "savefig",
            ".plot(",
            "imshow",
            "pcolormesh",
            "scatter",
            "heatmap",
        )

        def add_candidate(path_text: str, *, reported: bool) -> None:
            resolved = self._resolve_visual_repair_path(path_text)
            if resolved is None or resolved.suffix.lower() != ".py":
                return
            key = resolved.as_posix()
            if key in candidates:
                candidates[key]["reported"] = bool(candidates[key].get("reported") or reported)
                return
            rel = self._visual_repair_relative_path(resolved, path_text)
            if not reported and not (rel.startswith("scripts/") or "/scripts/" in rel):
                return
            try:
                stat = resolved.stat()
                mtime = float(stat.st_mtime)
                size = int(stat.st_size)
            except Exception:
                mtime = 0.0
                size = 0
            candidates[key] = {
                "path": resolved,
                "artifact": rel,
                "reported": bool(reported),
                "mtime": mtime,
                "size_bytes": size,
            }

        for artifact in artifacts or []:
            add_candidate(str(artifact), reported=True)

        if scripts_dir.is_dir():
            try:
                script_paths = sorted(
                    scripts_dir.rglob("*.py"),
                    key=lambda item: item.stat().st_mtime if item.exists() else 0.0,
                    reverse=True,
                )
            except Exception:
                script_paths = []
            for script_path in script_paths[:30]:
                add_candidate(script_path.as_posix(), reported=False)

        ranked: List[Dict[str, Any]] = []
        for item in candidates.values():
            resolved = item["path"]
            try:
                sample = resolved.read_text(encoding="utf-8", errors="replace")[:30000]
            except Exception:
                sample = ""
            haystack = f"{item.get('artifact', '')}\n{sample}".lower()
            plotting_score = 1 if any(token in haystack for token in plotting_tokens) else 0
            if not item.get("reported") and not plotting_score:
                continue
            score = (100 if item.get("reported") else 0) + (25 if plotting_score else 0)
            ranked.append({**item, "score": score, "sample": sample})

        ranked.sort(
            key=lambda item: (
                int(item.get("score") or 0),
                float(item.get("mtime") or 0.0),
                str(item.get("artifact") or ""),
            ),
            reverse=True,
        )

        selected: List[Dict[str, Any]] = []
        total_chars = 0
        for item in ranked[: max(1, int(max_files))]:
            resolved = item["path"]
            code = ""
            if max_chars_per_file > 0 and total_chars < total_max_chars:
                try:
                    raw_code = resolved.read_text(encoding="utf-8", errors="replace")
                except Exception as exc:
                    raw_code = f"<failed to read source code: {exc}>"
                remaining = max(0, int(total_max_chars) - total_chars)
                code_limit = max(0, min(int(max_chars_per_file), remaining))
                if code_limit > 0:
                    code = self._hard_truncate_text(raw_code, max_chars=code_limit)
                    total_chars += len(code)
            selected.append(
                {
                    "artifact": str(item.get("artifact") or ""),
                    "path": resolved.as_posix(),
                    "size_bytes": int(item.get("size_bytes") or 0),
                    "reported": bool(item.get("reported")),
                    "code": code,
                }
            )
        return selected

    @staticmethod
    def _visual_repair_is_raster_image(path_text: str) -> bool:
        return str(path_text or "").strip().lower().endswith((".png", ".jpg", ".jpeg", ".webp"))

    def _visual_repair_paths_match(self, left: str, right: str) -> bool:
        left_norm = self._normalize_path_text(str(left or "")).strip()
        right_norm = self._normalize_path_text(str(right or "")).strip()
        if not left_norm or not right_norm:
            return False
        left_lower = left_norm.lower()
        right_lower = right_norm.lower()
        if left_lower == right_lower:
            return True
        if left_lower.endswith("/" + right_lower) or right_lower.endswith("/" + left_lower):
            return True
        try:
            return Path(left_lower).name == Path(right_lower).name
        except Exception as exc:
            logger.debug("_visual_repair_paths_match: suppressed error: %s", exc)
            return False

    def _visual_repair_issue_path(self, issue_text: str) -> str:
        head = str(issue_text or "").split(":", 1)[0].strip()
        if self._is_figure_like_path(head):
            return self._normalize_path_text(head)
        return ""

    def _visual_repair_bundle_path(self, repair_event: Dict[str, Any]) -> Path:
        output_root = Path(self.output_dir).resolve()
        snapshot_dir = self._normalize_path_text(str(repair_event.get("snapshot_dir") or ""))
        if snapshot_dir:
            return (output_root / snapshot_dir / "visual_repair_bundle.json").resolve()
        safe_title = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(repair_event.get("task_title") or "repair").lower()).strip("._-")
        digest = hashlib.sha1(str(repair_event or {}).encode("utf-8", errors="ignore")).hexdigest()[:10]
        return (output_root / "visual_audit_repair_history" / "_repair_bundles" / f"{safe_title or 'repair'}_{digest}.json").resolve()

    def _write_visual_repair_bundle(self, payload: Dict[str, Any], repair_event: Dict[str, Any]) -> str:
        bundle_path = self._visual_repair_bundle_path(repair_event)
        try:
            bundle_path.parent.mkdir(parents=True, exist_ok=True)
            bundle_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return self._visual_repair_relative_path(bundle_path, bundle_path.as_posix())
        except Exception as exc:
            logger.warning("Failed to write visual repair bundle: %s", exc)
            return ""

    def _build_visual_repair_bundle_payload(
        self,
        *,
        task_title: str,
        figure_candidates: List[str],
        code_context: List[Dict[str, Any]],
        persisted_artifacts: List[str],
        critique_summary: Dict[str, Any],
        repair_event: Dict[str, Any],
    ) -> Dict[str, Any]:
        del persisted_artifacts
        summary = dict(critique_summary or {})
        event = dict(repair_event or {})
        visual_audits = [dict(audit) for audit in list(summary.get("visual_audits") or []) if isinstance(audit, dict)]
        critic_issues = [
            str(issue).strip()
            for issue in list(summary.get("critic_issues") or [])
            if str(issue or "").strip()
        ]

        copied_snapshot_by_artifact: Dict[str, str] = {}
        for copied in list(event.get("copied_figures") or []):
            if not isinstance(copied, dict):
                continue
            artifact = self._normalize_path_text(str(copied.get("artifact") or ""))
            snapshot = self._normalize_path_text(str(copied.get("snapshot_path") or ""))
            if artifact and snapshot:
                copied_snapshot_by_artifact[artifact] = snapshot

        image_entries: List[Dict[str, Any]] = []
        seen_images: Set[str] = set()
        for raw_figure in figure_candidates:
            resolved = self._resolve_visual_repair_path(raw_figure)
            rel = (
                self._visual_repair_relative_path(resolved, raw_figure)
                if resolved is not None
                else self._normalize_path_text(raw_figure)
            )
            if not rel or not self._is_figure_like_path(rel):
                continue
            key = rel.lower()
            if key in seen_images:
                continue
            seen_images.add(key)
            snapshot = copied_snapshot_by_artifact.get(rel, "")
            if not snapshot:
                for copied_artifact, copied_snapshot in copied_snapshot_by_artifact.items():
                    if self._visual_repair_paths_match(copied_artifact, rel):
                        snapshot = copied_snapshot
                        break
            snapshot_resolved = self._resolve_visual_repair_path(snapshot) if snapshot else None
            image_entries.append(
                {
                    "artifact_path": rel,
                    "absolute_image_path": resolved.as_posix() if resolved is not None else "",
                    "snapshot_image_path": snapshot,
                    "snapshot_absolute_path": snapshot_resolved.as_posix() if snapshot_resolved is not None else "",
                    "is_raster_for_pixel_upload": self._visual_repair_is_raster_image(rel),
                    "issues": [],
                    "visual_audits": [],
                    "retry_guidance": [],
                    "related_plotting_scripts": [],
                    "script_match_status": "unmatched",
                }
            )

        for entry in image_entries:
            image_paths = [
                str(entry.get("artifact_path") or ""),
                str(entry.get("absolute_image_path") or ""),
                str(entry.get("snapshot_image_path") or ""),
                str(entry.get("snapshot_absolute_path") or ""),
            ]
            entry_issues: List[str] = []
            entry_guidance: List[str] = []
            entry_audits: List[Dict[str, Any]] = []
            for audit in visual_audits:
                audit_paths = [
                    str(audit.get("reviewed_artifact") or ""),
                    str(audit.get("reviewed_path") or ""),
                ]
                if not any(
                    self._visual_repair_paths_match(audit_path, image_path)
                    for audit_path in audit_paths
                    for image_path in image_paths
                    if audit_path and image_path
                ):
                    continue
                entry_audits.append(audit)
                entry_issues.extend(
                    str(issue).strip()
                    for issue in list(audit.get("issues") or [])
                    if str(issue or "").strip()
                )
                guidance = str(audit.get("retry_guidance") or "").strip()
                if guidance:
                    entry_guidance.append(guidance)

            for issue in critic_issues:
                issue_path = self._visual_repair_issue_path(issue)
                if issue_path and not any(
                    self._visual_repair_paths_match(issue_path, image_path)
                    for image_path in image_paths
                    if image_path
                ):
                    continue
                if issue_path or len(image_entries) == 1:
                    entry_issues.append(issue)

            artifact_path = str(entry.get("artifact_path") or "")
            image_stem = Path(artifact_path).stem.lower()
            image_name = Path(artifact_path).name.lower()
            matched_scripts: List[Dict[str, Any]] = []
            fallback_scripts: List[Dict[str, Any]] = []
            for code_item in code_context:
                artifact = str(code_item.get("artifact") or "")
                code = str(code_item.get("code") or "")
                haystack = f"{artifact}\n{code}".lower()
                code_ref = {
                    "artifact": artifact,
                    "path": str(code_item.get("path") or ""),
                    "size_bytes": int(code_item.get("size_bytes") or 0),
                    "reported": bool(code_item.get("reported")),
                }
                fallback_scripts.append(code_ref)
                if (
                    artifact_path.lower() in haystack
                    or image_name in haystack
                    or (image_stem and image_stem in haystack)
                ):
                    matched_scripts.append({**code_ref, "match_reason": "references_image_output"})

            if matched_scripts:
                entry["related_plotting_scripts"] = matched_scripts
                entry["script_match_status"] = "matched"
            else:
                entry["related_plotting_scripts"] = fallback_scripts[:5]
                entry["script_match_status"] = "fallback_all_captured_scripts"

            entry["issues"] = self._uniq_str_list(entry_issues)
            entry["visual_audits"] = entry_audits
            entry["retry_guidance"] = self._uniq_str_list(entry_guidance)

        return {
            "schema": "visual_repair_bundle.v1",
            "task_title": task_title,
            "policy": (
                "Each failed image is repaired against its own visual issues and related plotting script. "
                "Repair must preserve the prior analysis and modify only the code needed to fix the listed visual defects."
            ),
            "image_count": len(image_entries),
            "images": image_entries,
            "code_context": [
                {
                    "artifact": str(item.get("artifact") or ""),
                    "path": str(item.get("path") or ""),
                    "size_bytes": int(item.get("size_bytes") or 0),
                    "reported": bool(item.get("reported")),
                    "code": str(item.get("code") or ""),
                }
                for item in code_context
            ],
            "global_critique": {
                "critic_issues": critic_issues,
                "issue_flags": list(summary.get("issue_flags") or []),
                "revised_plot_spec": str(summary.get("revised_plot_spec") or ""),
                "retry_recommended": bool(summary.get("retry_recommended")),
            },
            "repair_event": event,
            "pixel_upload": {
                "enabled": env_flags.figure_visual_repair_pixel_upload_enabled(),
                "model": env_flags.figure_visual_repair_model(),
                "instructions": [],
            },
        }

    def _build_visual_repair_pixel_prompt(self, *, image_entry: Dict[str, Any], code_context: List[Dict[str, Any]]) -> str:
        related = {
            str(item.get("artifact") or "")
            for item in list(image_entry.get("related_plotting_scripts") or [])
            if str(item.get("artifact") or "").strip()
        }
        selected_code = [
            item
            for item in code_context
            if str(item.get("artifact") or "") in related or str(item.get("path") or "") in related
        ]
        if not selected_code:
            selected_code = code_context[:3]
        code_payload = [
            {
                "artifact": str(item.get("artifact") or ""),
                "path": str(item.get("path") or ""),
                "code": self._hard_truncate_text(str(item.get("code") or ""), max_chars=14000),
            }
            for item in selected_code[:3]
        ]
        context_json = self._hard_truncate_text(
            json.dumps(
                {
                    "image": {
                        "artifact_path": image_entry.get("artifact_path"),
                        "issues": image_entry.get("issues"),
                        "retry_guidance": image_entry.get("retry_guidance"),
                        "visual_audits": image_entry.get("visual_audits"),
                        "related_plotting_scripts": image_entry.get("related_plotting_scripts"),
                    },
                    "original_plotting_code": code_payload,
                },
                ensure_ascii=False,
                indent=2,
            ),
            max_chars=36000,
        )
        return f"""You are a multimodal figure repair planner.

You are given the failed figure image as an image attachment plus its audit findings and original plotting code below.
Inspect the attached image pixels directly. Do not rely only on filenames or the textual critique.

Rules:
- Preserve the analytical result, input data, plotted variables, and chart intent.
- Modify the existing plotting code only; do not replace the output with an unrelated simpler chart.
- Only change what is required to fix the listed visual defects, such as layout, figure size, font size, label rotation, annotation placement, legend position, axis limits, or subplot spacing.
- Do not recompute unrelated analyses or change the source data semantics.

Return exactly one JSON object with no markdown:
{{
  "status": "ok|uncertain",
  "diagnosis": "what the image pixels show",
  "required_code_changes": ["specific minimal code edits"],
  "forbidden_changes": ["changes that would violate preserving the original figure intent"],
  "verification_focus": ["what to inspect after rerendering"]
}}

Repair context:
{context_json}
"""

    def _build_multimodal_visual_repair_instructions(self, bundle_payload: Dict[str, Any]) -> Dict[str, Any]:
        pixel_meta = dict(bundle_payload.get("pixel_upload") or {})
        if not bool(pixel_meta.get("enabled")):
            return {"status": "disabled", "instructions": []}
        max_images = env_flags.figure_visual_repair_max_images()
        model = str(pixel_meta.get("model") or "qwen3.5-plus").strip()
        try:
            from app.services.interpreter.metadata.image_analyzer import ImageAnalyzer

            analyzer = ImageAnalyzer.from_qwen_config(model=model)
        except Exception as exc:
            logger.debug("_build_multimodal_visual_repair_instructions: suppressed error: %s", exc)
            return {
                "status": "unavailable",
                "reason": str(exc),
                "instructions": [],
            }

        instructions: List[Dict[str, Any]] = []
        code_context = list(bundle_payload.get("code_context") or [])
        for image_entry in list(bundle_payload.get("images") or [])[:max_images]:
            if not isinstance(image_entry, dict):
                continue
            image_path = str(image_entry.get("absolute_image_path") or "").strip()
            if not image_path or not self._visual_repair_is_raster_image(image_path):
                instructions.append(
                    {
                        "artifact_path": image_entry.get("artifact_path"),
                        "status": "skipped_non_raster_or_missing_path",
                    }
                )
                continue
            resolved = Path(image_path)
            if not resolved.is_file():
                instructions.append(
                    {
                        "artifact_path": image_entry.get("artifact_path"),
                        "status": "skipped_missing_image_file",
                        "absolute_image_path": image_path,
                    }
                )
                continue
            prompt = self._build_visual_repair_pixel_prompt(
                image_entry=image_entry,
                code_context=code_context,
            )
            try:
                raw_response = analyzer.analyze(resolved, prompt=prompt)
                parsed: Optional[Dict[str, Any]] = None
                extractor = getattr(self, "_extract_json_object", None)
                if callable(extractor):
                    try:
                        parsed = extractor(raw_response)
                    except Exception:
                        parsed = None
                if parsed is None:
                    try:
                        candidate = json.loads(raw_response)
                        parsed = candidate if isinstance(candidate, dict) else None
                    except Exception:
                        parsed = None
                instructions.append(
                    {
                        "artifact_path": image_entry.get("artifact_path"),
                        "absolute_image_path": image_path,
                        "status": "ok" if isinstance(parsed, dict) else "raw_text",
                        "model": model,
                        "pixel_upload": "sent_as_image_url_data",
                        "repair_instruction": parsed if isinstance(parsed, dict) else {},
                        "raw_response": "" if isinstance(parsed, dict) else self._hard_truncate_text(raw_response, max_chars=6000),
                    }
                )
            except Exception as exc:
                instructions.append(
                    {
                        "artifact_path": image_entry.get("artifact_path"),
                        "absolute_image_path": image_path,
                        "status": "error",
                        "model": model,
                        "error": str(exc),
                    }
                )
        return {
            "status": "ok" if instructions else "no_images",
            "model": model,
            "max_images": max_images,
            "instructions": instructions,
        }

    def _build_visual_repair_context_block(
        self,
        *,
        task_title: str,
        persisted_artifacts: List[str],
        critique_summary: Dict[str, Any],
        repair_event: Optional[Dict[str, Any]] = None,
    ) -> str:
        summary = dict(critique_summary or {})
        event = dict(repair_event or {})
        figure_candidates: List[str] = []
        figure_candidates.extend(
            str(path)
            for path in list(summary.get("reviewed_figure_paths") or [])
            if str(path or "").strip()
        )
        for audit in list(summary.get("visual_audits") or []):
            if not isinstance(audit, dict):
                continue
            for key in ("reviewed_artifact", "reviewed_path"):
                value = str(audit.get(key) or "").strip()
                if value:
                    figure_candidates.append(value)
        figure_candidates.extend(
            str(path)
            for path in list(persisted_artifacts or [])
            if self._is_figure_like_path(str(path))
        )
        figure_candidates = self._uniq_str_list(figure_candidates)

        snapshot_by_artifact: Dict[str, str] = {}
        for copied in list(event.get("copied_figures") or []):
            if not isinstance(copied, dict):
                continue
            artifact = self._normalize_path_text(str(copied.get("artifact") or ""))
            snapshot = self._normalize_path_text(str(copied.get("snapshot_path") or ""))
            if artifact and snapshot:
                snapshot_by_artifact[artifact] = snapshot

        figure_lines: List[str] = []
        for figure in figure_candidates[:10]:
            resolved = self._resolve_visual_repair_path(figure)
            rel = (
                self._visual_repair_relative_path(resolved, figure)
                if resolved is not None
                else self._normalize_path_text(figure)
            )
            figure_lines.append(f"- Artifact: {rel}")
            if resolved is not None:
                figure_lines.append(f"  Absolute path: {resolved.as_posix()}")
            snapshot = snapshot_by_artifact.get(rel)
            if snapshot:
                snapshot_path = self._resolve_visual_repair_path(snapshot)
                figure_lines.append(f"  Snapshot before repair: {snapshot}")
                if snapshot_path is not None:
                    figure_lines.append(f"  Snapshot absolute path: {snapshot_path.as_posix()}")

        code_artifacts: List[str] = []
        for copied in list(event.get("copied_source_code") or []):
            if not isinstance(copied, dict):
                continue
            snapshot = self._normalize_path_text(str(copied.get("snapshot_path") or ""))
            if snapshot:
                code_artifacts.append(snapshot)
        code_artifacts.extend(str(path) for path in list(persisted_artifacts or []))
        code_context = self._collect_visual_repair_code_context(code_artifacts)
        repair_bundle = self._build_visual_repair_bundle_payload(
            task_title=task_title,
            figure_candidates=figure_candidates,
            code_context=code_context,
            persisted_artifacts=list(persisted_artifacts or []),
            critique_summary=summary,
            repair_event=event,
        )
        pixel_repair = self._build_multimodal_visual_repair_instructions(repair_bundle)
        repair_bundle["pixel_upload"] = {
            **dict(repair_bundle.get("pixel_upload") or {}),
            **dict(pixel_repair or {}),
        }
        repair_bundle_path = self._write_visual_repair_bundle(repair_bundle, event)
        if isinstance(repair_event, dict):
            repair_event["repair_bundle_path"] = repair_bundle_path
            repair_event["image_pixel_upload_status"] = str((repair_bundle.get("pixel_upload") or {}).get("status") or "").strip()
            repair_event["multimodal_repair_instruction_count"] = len(
                list((repair_bundle.get("pixel_upload") or {}).get("instructions") or [])
            )

        critique_payload = {
            "task_title": task_title,
            "critic_issues": list(summary.get("critic_issues") or []),
            "issue_flags": list(summary.get("issue_flags") or []),
            "retry_recommended": bool(summary.get("retry_recommended")),
            "revised_plot_spec": str(summary.get("revised_plot_spec") or ""),
            "visual_audits": list(summary.get("visual_audits") or []),
            "reviewed_figure_paths": list(summary.get("reviewed_figure_paths") or []),
        }
        critique_json = self._hard_truncate_text(
            json.dumps(critique_payload, ensure_ascii=False, indent=2),
            max_chars=24000,
        )
        pixel_repair_json = self._hard_truncate_text(
            json.dumps(repair_bundle.get("pixel_upload") or {}, ensure_ascii=False, indent=2),
            max_chars=24000,
        )

        lines = [
            "## Visual Repair Context",
            "Use these inputs together before regenerating any figure:",
            "1. The rejected image file(s) listed below.",
            "2. The pixel-level multimodal repair instructions generated from the rejected image pixels.",
            "3. The repair critique / visual audit findings.",
            "4. The original plotting code from the previous attempt.",
            "",
            "Hard repair constraints:",
            "- Base the repair on the original plotting code below.",
            "- Modify only the lines needed to fix the listed visual/content defects.",
            "- Preserve the analytical result, plotted variables, input data, and chart intent.",
            "- Do not replace the figure with an unrelated simpler chart.",
            "- Do not recompute unrelated analyses or change source data semantics.",
            "",
            "### Rejected Image Inputs",
        ]
        lines.extend(figure_lines or ["- No readable figure path was captured; use the artifact list and critique below."])
        lines.extend(
            [
                "",
                "### Visual Repair Bundle",
                f"- Bundle JSON: {repair_bundle_path or '<failed to write bundle>'}",
                "",
                "### Pixel-Level Multimodal Repair Instructions",
                pixel_repair_json,
                "",
                "### Repair Feedback",
                critique_json,
                "",
                "### Original Plotting Code",
            ]
        )
        if code_context:
            for item in code_context:
                code = str(item.get("code") or "")
                code = code.replace("```", "'''")
                lines.extend(
                    [
                        f"#### {item.get('artifact') or item.get('path')}",
                        f"Absolute path: {item.get('path')}",
                        "```python",
                        code or "<source code was captured but not included because the prompt budget was exhausted>",
                        "```",
                    ]
                )
        else:
            lines.append("- No previous plotting script was found under the reported artifacts or output/scripts.")
        lines.extend(
            [
                "",
                "Repair requirements:",
                "- Inspect the rejected image paths, pixel-level repair instructions, and original plotting code before deciding what to change.",
                "- Address the listed visual/content defects directly; do not replace the output with an unrelated simpler chart.",
                "- Start from the captured plotting script and make the smallest targeted edits necessary.",
                "- Regenerate the required results and return JSON-only with canonical `results/...` and `scripts/...` artifact paths.",
            ]
        )
        return "\n".join(lines)

    def _build_plotting_guardrail_block(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        reuse_plan: StructuredReusePlan,
        is_visualization: bool = False,
    ) -> str:
        if not self._is_plotting_task(
            task_title,
            task_description,
            is_visualization=is_visualization,
        ):
            return ""
        lines = [
            "## Plotting Task Guardrails (System-Enforced)",
            "- Use a white or seaborn-light background with a clean sans-serif font.",
            "- Keep grids light gray and dashed or dotted, and place them behind the data.",
            "- Avoid rainbow/jet colormaps, 3D effects, shadows, and decorative chartjunk.",
            "- Use color together with marker shapes or hatching when groups need to be distinguished accessibly.",
            "- For line plots, include geometric markers at data points instead of bare lines.",
            "- For bar charts, prefer black outlines or clean borderless fills with readable spacing.",
            "- For heatmaps, prefer square cells and annotate values inside cells when legible.",
            "- Save every final reportable figure under `results/` with a descriptive filename and publication-ready layout.",
            "- For figure packs, keep 1-3 genuinely distinct figures; do not save duplicated PNG/SVG/PDF variants unless they are required as alternate formats.",
        ]

        if env_flags.figure_design_principles_enabled():
            lines.extend(
                [
                    "",
                    "## Manuscript Figure Design Principles (System-Enforced)",
                    "- Define the one-sentence claim for each panel before choosing the chart type.",
                    "- Choose geometry from the intrinsic data structure: pairwise relationships use matrices/networks, hierarchies use trees/dendrograms, repeated scenarios use aligned facets, and ordered genomic relationships may use circos/chord layouts only when links or tracks are explicit.",
                    "- Match mark density to evidence: directly label small n, aggregate/facet/bin large n, and collapse repeated identical outcomes unless exceptions are the claim.",
                    "- Build comparison into the geometry with shared axes, aligned baselines, repeated row/order conventions, and quiet reference marks such as zero lines, thresholds, medians, or null bands when they define interpretation.",
                    "- Map visual channels deliberately: position for primary quantitative comparisons, color for one semantic role at a time, shape for exceptions or measurement type, and size only for coarse magnitude.",
                    "- Keep visual variety purposeful; produce distinct figures only when the data structure or claim differs.",
                    "- Preserve biological/genomic structure instead of flattening topology, pathways, programs, or genomic coordinates into generic bars when structure is the evidence.",
                    "- Treat typography as hierarchy: panel labels navigate, titles state claims, axis labels define measurements, and annotations mark only interpretation-changing exceptions.",
                    "- Audit negative space: whitespace must separate groups, protect labels, or create reading order; unexplained blank regions should be tightened, filled with relevant data, or resolved by changing layout.",
                    "- Ensure every plotted value comes from source data or rendered computation, not manual transcription; write reproducible scripts with the final raster/vector artifacts when practical.",
                    "- Run a final figure-level audit before accepting outputs: reject severe label overlap, unused whitespace, inconsistent color semantics, missing reference geometry, misleading chart forms, and caption/title-panel mismatches.",
                    "- For circos figures, the circular layout must read as one complete integrated genome/entity structure; broad empty annuli, large unexplained blank arcs in data-bearing tracks, and fragmented tracks/links are failure modes.",
                ]
            )

        if reuse_plan.mode == "reuse":
            lines.extend(
                [
                    "- Reuse mode is active because upstream structured artifacts are available.",
                    "- MUST read and reuse upstream structured artifacts for plotting.",
                    "- MUST mention the reused input artifact path(s) in your methods summary.",
                    "- MUST NOT overwrite upstream structured artifacts.",
                    "- MUST NOT recompute already-available metrics from raw data.",
                    "- Never fabricate fallback/demo/example values.",
                    "- Upstream structured artifacts to reuse first:",
                ]
            )
            for path in reuse_plan.upstream_structured_paths[:12]:
                lines.append(f"  - {path}")
        elif reuse_plan.mode == "bootstrap":
            lines.extend(
                [
                    "- Bootstrap mode is active because no reusable upstream structured artifact was found.",
                    "- You may compute required metrics from raw data and then visualize them.",
                    "- If quantitative metrics are computed, persist them to `results/metrics_<name>.csv` (method/value style table preferred).",
                    "- Never fabricate fallback/demo/example values.",
                ]
            )
        else:
            structured_paths = self._extract_structured_artifact_paths(subtask_results)
            if structured_paths:
                lines.append("- Candidate upstream structured artifacts:")
                for path in structured_paths[:10]:
                    lines.append(f"  - {path}")
        return "\n".join(lines)

    def _categorize_code_execution_error(self, error_text: str) -> ExecutionErrorCategory:
        return self._classify_execution_error_text(
            status="failed",
            error_text=str(error_text or ""),
            output_text="",
        )

    def _build_code_execution_retry_policy(self, max_attempts: int) -> TaskExecutionPolicy:
        policy = self._build_execution_policy(max_fix_attempts=max_attempts)
        hard_cap = max(1, self._parse_positive_int(str(max_attempts)) or 1)
        policy.max_attempts = max(1, min(policy.max_attempts, hard_cap))
        policy.max_fix_attempts = min(policy.max_fix_attempts, policy.max_attempts)
        for category, limit in list(policy.category_attempt_limits.items()):
            policy.category_attempt_limits[category] = max(1, min(limit, policy.max_attempts))
        return policy

    def _resolve_code_execution_retry_action(
        self,
        *,
        policy: TaskExecutionPolicy,
        category: ExecutionErrorCategory,
        attempt: int,
    ) -> RetryAction:
        action = self._decide_retry_action(
            policy=policy,
            category=category,
            attempt=attempt,
            has_rethink_handler=True,
        )
        if action == RetryAction.FIX:
            return RetryAction.RETHINK
        return action

    def _build_code_execution_retry_guidance(
        self,
        *,
        category: ExecutionErrorCategory,
        error_text: str,
        timeout_sec: int,
    ) -> str:
        lines = [
            "## Retry Guidance",
            f"- Previous error category: {category.value}",
            f"- Current per-attempt timeout budget: {int(timeout_sec)} seconds.",
        ]

        if category == ExecutionErrorCategory.DATA_PATH:
            lines.extend(
                [
                    "- Validate all input paths before heavy computation.",
                    "- Use only files that actually exist under the provided data directory.",
                    "- If required files are missing, return failed with explicit missing path.",
                ]
            )
        elif category == ExecutionErrorCategory.DATA_SHAPE:
            lines.extend(
                [
                    "- Inspect schema/columns before metric computation.",
                    "- Add shape/column guards to avoid KeyError/length mismatch.",
                ]
            )
        elif category == ExecutionErrorCategory.TIMEOUT:
            lines.extend(
                [
                    "- Reduce unnecessary scans and expensive loops.",
                    "- Persist intermediate outputs under results/ so reruns avoid duplicate work.",
                ]
            )
        elif category == ExecutionErrorCategory.PERMISSION:
            lines.extend(
                [
                    "- Do not write outside output/results directories.",
                    "- Do not call unavailable remote dependencies when local alternatives exist.",
                ]
            )
        elif category == ExecutionErrorCategory.MISSING_DEPENDENCY:
            lines.extend(
                [
                    "- Prefer built-in libraries and already-available dependencies.",
                    "- Avoid optional packages unless they are guaranteed in this environment.",
                ]
            )
        else:
            lines.append("- Re-plan the approach and keep the workflow deterministic.")

        if error_text:
            lines.append("- Previous error snippet:")
            lines.append(self._hard_truncate_text(error_text, max_chars=1400))
        return "\n".join(lines)

    def _code_exec_timeout_sec(self) -> int:
        return env_flags.crewai_code_timeout_sec()

    def _code_exec_max_attempts(self) -> int:
        return env_flags.crewai_code_max_attempts()

    def _build_code_exec_retry_policy(self, max_attempts: int) -> TaskExecutionPolicy:
        return self._build_code_execution_retry_policy(max_attempts=max_attempts)

    def _resolve_code_exec_retry_action(
        self,
        *,
        policy: TaskExecutionPolicy,
        category: ExecutionErrorCategory,
        attempt: int,
    ) -> RetryAction:
        return self._resolve_code_execution_retry_action(
            policy=policy,
            category=category,
            attempt=attempt,
        )

    def _categorize_code_exec_error(self, error_text: str) -> ExecutionErrorCategory:
        return self._categorize_code_execution_error(error_text)

    def _build_code_exec_retry_guidance(
        self,
        *,
        category: ExecutionErrorCategory,
        error_text: str,
        timeout_sec: int,
    ) -> str:
        guidance = self._build_code_execution_retry_guidance(
            category=category,
            error_text=error_text,
            timeout_sec=timeout_sec,
        )
        extra = [
            "## CrewAI Python-Only Guardrail",
            "- Use only Python execution inside the mounted workspace.",
            "- Do not rely on host-native binaries, shell commands, or `*.exe` tooling.",
            "- If the task fundamentally requires a host CLI, return failed with a clear explanation.",
        ]
        error_lower = str(error_text or "").lower()
        if "artifact persistence validation failed" in error_lower:
            extra.extend(
                [
                    "## Artifact Persistence Recovery",
                    "- The previous attempt reported artifact paths that did not exist on disk.",
                    "- In the next attempt, create parent directories explicitly with `Path(...).parent.mkdir(parents=True, exist_ok=True)` before writing files.",
                    "- Write every declared result file under the mounted `/workspace/output/.../results/` directory and every reusable script under `/workspace/output/.../scripts/`.",
                    "- Do not describe a script or result file without actually writing it.",
                    "- Before returning JSON, verify every artifact with `Path(path).exists()` and `Path(path).is_file()` and only report paths that pass both checks.",
                    "- If verification fails, return `status=failed` with the concrete path that could not be persisted.",
                ]
            )
        return f"{guidance}\n\n" + "\n".join(extra)

    @staticmethod
    def _looks_like_visual_quality_audit_task_text(task_text: str) -> bool:
        text = str(task_text or "").lower()
        audit_signal = any(
            token in text
            for token in (
                "quality check",
                "quality audit",
                "qc report",
                "visual audit",
                "inspect",
                "verify",
                "validate",
                "review",
            )
        )
        existing_artifact_signal = any(
            token in text
            for token in (
                "final png",
                "final pngs",
                "saved png",
                "saved pngs",
                "existing png",
                "existing pngs",
                "all png",
                "all pngs",
                "final image",
                "final images",
                "saved image",
                "saved images",
                "artifact",
                "artifacts",
            )
        )
        report_signal = any(token in text for token in ("json", "structured summary", "structured report", "report"))
        creation_signal = any(
            re.search(pattern, text)
            for pattern in (
                r"\b(?:generate|create|make|draw|plot|render)\b(?:\W+\w+){0,8}\W+(?:figure|plot|chart|heatmap|visuali[sz]ation|graph|png)",
                r"\bvisuali[sz]e\b",
            )
        )
        return bool(audit_signal and report_signal and (existing_artifact_signal or not creation_signal) and not creation_signal)

    def _resolve_analysis_contract(
        self,
        *,
        task_title: str,
        task_description: str,
        is_visualization: bool,
        execution_profile: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        profile = execution_profile if isinstance(execution_profile, dict) else {}
        raw_mode = str(profile.get("analysis_mode") or "").strip().lower()
        analysis_mode = (
            "visualization"
            if raw_mode == "visualization" or is_visualization
            else "general"
        )
        task_text = f"{task_title}\n{task_description}".lower()
        if self._looks_like_visual_quality_audit_task_text(task_text):
            analysis_mode = "general"
        plot_family = str(profile.get("plot_family") or "").strip().lower()
        if analysis_mode == "visualization" and not plot_family:
            plot_family = self._infer_plot_family(
                task_title=task_title,
                task_description=task_description,
            )
        if analysis_mode == "visualization":
            if "volcano" in task_text:
                plot_family = "volcano"
            elif any(token in task_text for token in ["pca", "principal component", "umap", "tsne"]):
                plot_family = "embedding"
            elif "bland-altman" in task_text:
                plot_family = "comparison"
        complex_visual_type = self._normalize_complex_visual_type(profile.get("complex_visual_type"))
        if analysis_mode == "visualization" and not complex_visual_type:
            complex_visual_type = self._infer_complex_visual_type(task_title, task_description)
        raw_complex_required = profile.get("complex_visual_required")
        if isinstance(raw_complex_required, str):
            complex_visual_required = raw_complex_required.strip().lower() in {"1", "true", "yes", "on"}
        elif raw_complex_required is None:
            complex_visual_required = bool(complex_visual_type)
        else:
            complex_visual_required = bool(raw_complex_required)
        complex_visual_rationale = str(profile.get("complex_visual_rationale") or "").strip()
        if analysis_mode == "visualization" and complex_visual_type:
            complex_family = self._plot_family_for_complex_visual_type(complex_visual_type)
            if complex_family and plot_family not in self._COMPLEX_VISUAL_PLOT_FAMILIES:
                plot_family = complex_family
        visual_goal = str(profile.get("visual_goal") or "").strip()
        if analysis_mode == "visualization" and not visual_goal:
            visual_goal = self._infer_plot_goal(
                plot_family=plot_family or "comparison",
                task_title=task_title,
                task_description=task_description,
            )
        if analysis_mode == "visualization" and complex_visual_type:
            visual_goal_lower = visual_goal.lower()
            if not visual_goal or any(token in visual_goal_lower for token in ("bar chart", "grouped comparison")):
                visual_goal = self._complex_visual_goal(complex_visual_type)
        if analysis_mode == "visualization":
            visual_goal_lower = visual_goal.lower()
            confidence_first_goal = (
                "Show how prediction confidence relates to correctness or error patterns using available outputs."
            )
            if (
                "confidence" in task_text
                and ("correct" in task_text or "error" in task_text)
                and (
                    not visual_goal
                    or (
                        "confidence" not in visual_goal_lower
                        and any(
                            token in visual_goal_lower
                            for token in [
                                "length",
                                "sequence propert",
                                "genome length",
                                "phage length",
                            ]
                        )
                    )
                )
                ):
                visual_goal = confidence_first_goal
        visualization_role = str(profile.get("visualization_role") or "").strip().lower()
        if analysis_mode == "visualization" and not visualization_role:
            visualization_role = self._infer_visualization_role(
                task_title=task_title,
                task_description=task_description,
                plot_family=plot_family or "comparison",
            )
        figure_budget = None
        if analysis_mode == "visualization":
            figure_budget = self._infer_figure_budget(
                task_title=task_title,
                task_description=task_description,
                plot_family=plot_family or "comparison",
                visualization_role=visualization_role or "supporting-evidence",
                configured_budget=profile.get("figure_budget"),
            )
            if complex_visual_type and profile.get("figure_budget") is None:
                figure_budget = 3
        figure_intent = str(profile.get("figure_intent") or "").strip()
        if analysis_mode == "visualization" and not figure_intent:
            figure_intent = visual_goal or "Provide report-ready visual evidence for the analysis result."
        uses_structured = profile.get("uses_upstream_structured_artifacts")
        if uses_structured is None:
            uses_structured = True if analysis_mode == "visualization" else None
        return {
            "analysis_mode": analysis_mode,
            "plot_family": plot_family or None,
            "visual_goal": visual_goal or None,
            "visualization_role": visualization_role or None,
            "figure_budget": figure_budget,
            "figure_intent": figure_intent or None,
            "complex_visual_type": complex_visual_type or None,
            "complex_visual_required": complex_visual_required if analysis_mode == "visualization" else None,
            "complex_visual_rationale": complex_visual_rationale or (
                self._complex_visual_goal(complex_visual_type) if complex_visual_type else None
            ),
            "uses_upstream_structured_artifacts": uses_structured,
        }

    def _build_visualization_planner_prompt(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        plot_family: str,
        visual_goal: str,
        visualization_role: str = "",
        figure_budget: int = 1,
        figure_intent: str = "",
        complex_visual_type: Optional[str] = None,
        complex_visual_required: Optional[bool] = None,
        complex_visual_rationale: str = "",
        reference_context: Dict[str, Any],
        critique_feedback: str = "",
    ) -> str:
        dep_context = self._hard_truncate_text(
            self._sanitize_workspace_prompt_text(subtask_results),
            max_chars=24000,
        )
        gathered = self._hard_truncate_text(
            self._sanitize_workspace_prompt_text(gathered_info),
            max_chars=12000,
        )
        reference_summary = "\n".join(
            f"- {item}"
            for item in list(reference_context.get("reference_summary") or [])[:4]
        ) or "(none)"
        feedback_block = (
            f"\n\n## Critique Feedback To Incorporate\n{critique_feedback}"
            if critique_feedback
            else ""
        )
        budget = max(1, min(3, int(figure_budget or 1)))
        normalized_complex_type = self._normalize_complex_visual_type(complex_visual_type)
        complex_block = self._complex_visual_contract_block(
            complex_visual_type=normalized_complex_type,
            complex_visual_required=complex_visual_required,
            complex_visual_rationale=complex_visual_rationale,
        )
        if complex_block:
            complex_block = f"\n{complex_block}\n"
        complex_rationale_json = (complex_visual_rationale or "").replace('"', "'")
        complex_required_json = (
            bool(normalized_complex_type)
            if complex_visual_required is None
            else bool(complex_visual_required)
        )
        return f"""You are the visualization portfolio planner for one scientific analysis node.

## Task
- Title: {task_title}
- Description:
{task_description}
- Required plot family: {plot_family or "comparison"}
- Visual goal: {visual_goal or "Produce a publication-ready figure grounded in the computed results."}
- Visualization role: {visualization_role or "supporting-evidence"}
- Figure budget: produce 1-{budget} final reportable figure(s)
- Figure intent: {figure_intent or "Provide visual evidence for downstream report claims."}
{complex_block}

When the task description offers multiple visualization options, prefer the first option whose required signals are actually present in the upstream context.
Do not replace a confidence-based plot with a length-based plot unless the confidence-based route is impossible from the available data.
Treat `results/` as the only canonical reportable artifact directory.
If the task text mentions `output/`, `output/figures/`, repository-root copies, or mirrored duplicates, normalize the final artifact requirement back to `results/<descriptive_name>.<ext>`.
Do not require duplicate copies of the same figure under both `results/` and `output/`.
If the task explicitly asks for a volcano plot, treat it as a significance scatter plot with threshold lines, not as a PCA/UMAP-style embedding view.
Plan a compact figure pack, not a gallery dump. Each planned figure must support a distinct report claim.
If the data only support one honest figure, plan one figure and explain that via implementation notes.
Figure style: {self._scientific_color_style_contract()}
Every planned figure must include implementation notes and quality checks for readability, layout, label placement, and data-grounded visual encoding.

## Upstream Context
{dep_context or "(none)"}

## Additional Gathered Information
{gathered or "(none)"}

## Figure Reference Summary
{reference_summary}
{feedback_block}

Return only one JSON object:
{{
  "plot_family": "scatter|volcano|embedding|comparison|ranked-comparison|line|heatmap|confusion-matrix|distribution|calibration|effect-size|pathway-network|composition|missingness|coverage|quality-control|network|circos|composite",
  "visual_goal": "one concise sentence",
  "visualization_role": "data-overview|core-result|quality-control|ranking|uncertainty|mechanism|supporting-evidence",
  "figure_budget": {budget},
  "complex_visual_type": "{normalized_complex_type or ''}",
  "complex_visual_required": {str(complex_required_json).lower()},
  "complex_visual_rationale": "{complex_rationale_json}",
  "figure_plans": [
    {{
      "title": "short figure title",
      "plot_family": "one plot family from the allowed list",
      "visualization_role": "role for this figure",
      "visual_goal": "the claim this figure should support",
      "complex_visual_type": "optional complex visual type if this figure carries the structural complex requirement",
      "complex_visual_required": false,
      "complex_visual_rationale": "optional data-grounded rationale",
      "artifact_name": "results/descriptive_filename.png",
      "implementation_notes": ["how this figure should be constructed"],
      "artifact_requirements": ["what files should be saved for this figure"],
      "quality_checks": ["what the executor and critic must verify for this figure"]
    }}
  ],
  "implementation_notes": ["cross-figure implementation notes"],
  "artifact_requirements": ["all required output files"],
  "quality_checks": ["pack-level quality checks"]
}}
"""

    def _build_visualization_critic_prompt(
        self,
        *,
        task_title: str,
        plot_family: str,
        visual_goal: str,
        visualization_role: str = "",
        figure_budget: int = 1,
        complex_visual_type: Optional[str] = None,
        complex_visual_required: Optional[bool] = None,
        complex_visual_rationale: str = "",
        reference_context: Dict[str, Any],
        deterministic_feedback: str = "",
    ) -> str:
        reference_summary = "\n".join(
            f"- {item}"
            for item in list(reference_context.get("reference_summary") or [])[:4]
        ) or "(none)"
        deterministic_block = (
            f"\n\n## Deterministic Validation Signals\n{deterministic_feedback}"
            if deterministic_feedback
            else ""
        )
        budget = max(1, min(3, int(figure_budget or 1)))
        normalized_complex_type = self._normalize_complex_visual_type(complex_visual_type)
        complex_block = self._complex_visual_contract_block(
            complex_visual_type=normalized_complex_type,
            complex_visual_required=complex_visual_required,
            complex_visual_rationale=complex_visual_rationale,
        )
        if complex_block:
            complex_block = f"\n{complex_block}\n"
        return f"""You are the visualization critic for one scientific analysis node.

The prior tasks already produced:
- a visualization plan
- an execution result with artifacts and methods

## Review Objective
- Task title: {task_title}
- Expected plot family: {plot_family or "comparison"}
- Visual goal: {visual_goal or "Produce a publication-ready figure grounded in the computed results."}
- Visualization role: {visualization_role or "supporting-evidence"}
- Expected figure budget: 1-{budget} final reportable figure(s)
{complex_block}
Treat `results/` as the canonical artifact directory.
Do not recommend a redraw solely because a figure is missing from `output/` or the repository root if the same figure exists under `results/`.
Do not require duplicate copies of the same figure in multiple directories.
If the task explicitly asks for a volcano plot, judge it as a significance scatter plot with threshold lines. Do not require PCA/UMAP/embedding-style semantics for volcano outputs.
Approve partial packs when at least one high-quality, non-duplicate figure was produced and missing auxiliaries are not essential.
Recommend redraw when the output has severe label overlap, clipped text, unreadable axes, misleading chart geometry, inconsistent group/method encoding across panels, or a palette that prevents the intended comparison from being read.
Also recommend redraw for rainbow/jet/neon/highly saturated/decorative palettes unless the task explicitly requires them; expected style is: {self._scientific_color_style_contract()}
If a complex visualization is required, recommend redraw when the figure is only an ordinary grouped comparison, bar chart, line chart, boxplot, scatterplot, violin plot, lollipop plot, or simple small multiple.

## Figure Reference Summary
{reference_summary}
{deterministic_block}

Return only one JSON object:
{{
  "summary": "brief verdict",
  "retry_recommended": true,
  "critic_issues": ["what is wrong, if anything"],
  "revised_plot_spec": "specific redraw guidance or empty string",
  "approved_artifacts": ["artifact path if acceptable"],
  "warnings": ["optional warnings"]
}}
"""

    def _build_code_execution_prompt(
        self,
        *,
        task_title: str,
        task_description: str,
        subtask_results: str,
        gathered_info: str,
        skill_context: str,
        is_visualization: bool = False,
        reuse_plan: Optional[StructuredReusePlan] = None,
        figure_reference_block: str = "",
        figure_planner_spec: str = "",
    ) -> str:
        workspace_path = self._workspace_path()
        data_dir_path = Path(self.data_dir).resolve()
        output_dir_path = self._workspace_output_path()
        results_dir_path = self._workspace_results_path()
        scripts_dir_path = self._workspace_scripts_path()
        workspace_dir = "."
        data_dir_rel = self._host_to_workspace_relative_path(data_dir_path)
        output_dir_rel = self._host_to_workspace_relative_path(output_dir_path)
        results_dir_rel = self._host_to_workspace_relative_path(results_dir_path)
        scripts_dir_rel = self._host_to_workspace_relative_path(scripts_dir_path)
        workspace_dir_container = self._container_workspace_root()
        data_dir_container = data_dir_rel
        output_dir_container = output_dir_rel
        results_dir_container = results_dir_rel
        scripts_dir_container = scripts_dir_rel
        data_dir_host = data_dir_path.as_posix()
        output_dir_host = output_dir_path.as_posix()
        results_dir_host = results_dir_path.as_posix()
        scripts_dir_host = scripts_dir_path.as_posix()
        dep_context = self._hard_truncate_text(
            self._sanitize_workspace_prompt_text(subtask_results), max_chars=24000
        )
        gathered = self._hard_truncate_text(
            self._sanitize_workspace_prompt_text(gathered_info), max_chars=12000
        )
        skill_block = self._hard_truncate_text(skill_context, max_chars=16000)
        dataset_summary = self._hard_truncate_text(
            self._sanitize_workspace_prompt_text(self._format_datasets_summary()), max_chars=12000
        )
        discovered_inputs: List[str] = []
        discovered_absolute_inputs: List[str] = []
        metadata_items = list(getattr(self, "metadata_list", []) or [])
        for metadata in metadata_items[:24]:
            file_path = getattr(metadata, "file_path", None)
            if not file_path:
                continue
            absolute_path = self._normalize_local_path_text(str(file_path))
            if absolute_path:
                discovered_absolute_inputs.append(f"- {absolute_path}")
            try:
                normalized_path = self._host_to_workspace_relative_path(Path(file_path).resolve())
            except Exception:
                normalized_path = self._normalize_local_path_text(str(file_path))
            if normalized_path:
                discovered_inputs.append(f"- {normalized_path}")
        discovered_inputs_block = "\n".join(discovered_inputs) if discovered_inputs else "(none)"
        discovered_absolute_inputs_block = (
            "\n".join(discovered_absolute_inputs) if discovered_absolute_inputs else "(none)"
        )
        reuse_strategy = reuse_plan if isinstance(reuse_plan, StructuredReusePlan) else StructuredReusePlan()
        plot_design_block = self._build_plot_design_brief(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            reuse_plan=reuse_strategy,
            is_visualization=is_visualization,
        )
        plotting_block = self._build_plotting_guardrail_block(
            task_title=task_title,
            task_description=task_description,
            subtask_results=subtask_results,
            reuse_plan=reuse_strategy,
            is_visualization=is_visualization,
        )
        plot_blocks = [
            block
            for block in [
                plot_design_block,
                figure_reference_block,
                figure_planner_spec,
                plotting_block,
            ]
            if block
        ]
        plot_context_block = "\n\n".join(plot_blocks)
        plot_context_prompt = f"{plot_context_block}\n\n" if plot_context_block else ""

        return f"""You are an autonomous CrewAI coding agent using a Python CodeInterpreter runtime.

You must execute the task end-to-end by reading local files and writing Python-generated artifacts.
You MUST invoke the `Code Interpreter` tool for real computation, parsing, plotting, and file-producing steps.
Do not answer from reasoning alone when execution is required.

## Workspace
- Current working directory inside code runtime: {workspace_dir_container}
- Workspace-relative root for file I/O: {workspace_dir}
- Data directory (relative): {data_dir_container}
- Output directory (relative): {output_dir_container}
- Results directory (relative, write artifacts here): {results_dir_container}
- Scripts directory (relative, save reusable Python scripts here): {scripts_dir_container}
- Host absolute data directory (reference only): {data_dir_host}
- Host absolute output directory (reference only): {output_dir_host}
- Host absolute results directory (reference only): {results_dir_host}
- Host absolute scripts directory (reference only): {scripts_dir_host}

Host absolute Windows paths are references only. Use workspace-relative paths for actual runtime file I/O.

## Discovered Input Files (Workspace-Relative Paths)
{discovered_inputs_block}

## Discovered Input Files (Absolute Paths)
{discovered_absolute_inputs_block}

## Dataset Summary
{dataset_summary or "(none)"}

## Hard Requirements
1. Actually execute the analysis. Do NOT return pseudo/demo/mock/fallback values.
2. Keep preprocessing, metric definitions, and method parameters consistent with upstream context when applicable.
3. When executing code, prefer workspace-relative paths such as `{data_dir_container}` or `{results_dir_container}`.
4. Write generated artifacts under `{results_dir_container}` (or its subdirectories). These files sync back to the host output directory.
5. Save reusable Python scripts under `{scripts_dir_container}`. These files sync back to the host scripts directory.
6. Do NOT assume arbitrary paths. Use verified workspace-relative paths under `{data_dir_container}` or confirm existence first.
7. Do NOT assume a relative `data/` path.
8. Avoid host absolute paths. Use relative paths from the workspace root.
9. Do NOT report an artifact path unless the file exists on disk when execution finishes.
10. If required inputs are missing, return explicit failure with concrete file/path reason.
11. Prefer reproducible scripts and deterministic behavior where possible.
12. Python-only runtime: do NOT call host-native binaries, `*.exe`, PowerShell, shell commands, or other external CLIs.
13. If the task fundamentally requires a non-Python host CLI, return `status=failed` and explain that the CrewAI Python-only runtime cannot execute it.
14. For every successful run, explicitly create the parent directories for each artifact before writing files.
15. If you mention a `.py`, `.csv`, `.json`, `.png`, or similar artifact in the JSON response, you must actually write that file to disk first.
16. Before returning the final JSON, verify each artifact path with `Path(path).exists()` and `Path(path).is_file()` and exclude any path that fails verification.
17. For analysis tasks, prefer to persist both:
    - at least one reusable Python script under `{scripts_dir_container}`
    - at least one concrete result artifact under `{results_dir_container}`
18. If file presence, file paths, or schema are uncertain, use the available file/directory tools first before concluding that a file is missing or a column does not exist.
19. Do not claim that an input file is missing until you have explicitly inspected the mounted data directory and, when relevant, read the file content.
20. For visualization tasks, implement the planner's figure pack: write 1-3 distinct reportable figures when supported by data, and do not save near-duplicate variants of the same image.
21. If one auxiliary figure fails but at least one high-quality planned figure is written, return `status=success` with the successful artifacts and put the skipped/failed auxiliary in `warnings`.
22. For genomic coordinates, normalize chromosome naming before joins or overlaps, for example map `1` and `chr1` to the same chromosome naming convention.
23. For aggregated numeric result tables, verify the claimed signal columns are not entirely missing/NaN before returning `status=success`; if they are all missing, fix parsing, joins, coordinate normalization, or aggregation first.
24. For visualization tasks, use this figure style contract unless the task explicitly requires another domain palette: {self._scientific_color_style_contract()}
25. For visualization tasks, keep the same group/method encoding across every emitted panel and figure.
26. For visualization tasks, if the planner or task contract requires a complex visualization, implement the requested structural form. Ordinary grouped comparisons, bar charts, line charts, boxplots, scatterplots, violin plots, lollipop plots, and simple small multiples do not satisfy a complex visualization requirement.
27. For visualization tasks, mention key visual encoding choices in `methods` when they affect interpretation.

## Task
- Title: {task_title}
- Description:
{task_description}

{plot_context_prompt}## Upstream Context
{dep_context or "(none)"}

## Additional Gathered Information
{gathered or "(none)"}

## Skill Context
{skill_block or "(none)"}

Return ONLY one JSON object with this schema:
{{
  "status": "success|failed",
  "summary": "short factual summary",
  "methods": "what was executed and with which key parameters",
  "artifacts": ["relative/or/absolute/path1", "path2"],
  "key_results": ["result sentence 1", "result sentence 2"],
  "warnings": ["optional warning"],
  "error": "non-empty when failed"
}}
"""
