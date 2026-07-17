from __future__ import annotations

import json
from collections import Counter
import logging
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from app.services.interpreter.report.figure_reference_gallery import (
    FigureReferenceGallery,
    default_gallery_json_path,
)

logger = logging.getLogger(__name__)


EmbedTextsFn = Callable[[List[str]], List[List[float]]]


def _read_score_env(name: str, *, default: float) -> float:
    raw = str(os.getenv(name, str(default)) or "").strip()
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = default
    return max(0.0, min(1.0, value))


def _report_figure_min_semantic_score() -> float:
    return _read_score_env("REPORT_FIGURE_MIN_SEMANTIC_SCORE", default=0.7)


def _dedupe_scored_rows_by_path(scored_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    by_path: Dict[str, Dict[str, Any]] = {}
    for row in scored_rows or []:
        if not isinstance(row, dict):
            continue
        relative_path = str(row.get("relative_path") or "").strip()
        if not relative_path:
            continue
        key = relative_path.lower()
        node_id = _coerce_int(row.get("source_node_id"))
        existing = by_path.get(key)
        if existing is None:
            copy = dict(row)
            copy["source_node_ids"] = [node_id] if node_id else []
            by_path[key] = copy
            deduped.append(copy)
            continue
        merged_node_ids = {
            _coerce_int(item)
            for item in list(existing.get("source_node_ids") or []) + [node_id]
            if _coerce_int(item)
        }
        existing["source_node_ids"] = sorted(merged_node_ids)
    return deduped


@dataclass
class FigureIndexEntry:
    figure_id: str
    relative_path: str
    absolute_path: str
    source_node_id: int
    source_node_name: str
    source_task_type: str
    semantic_text: str
    structural_features: Dict[str, Any]
    source_relations: Dict[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChapterFigureQuery:
    chapter_id: int
    chapter_title: str
    chapter_role: str
    semantic_text: str
    selected_local_evidence_ids: List[str]
    source_node_ids: List[int]
    preferred_figure_paths: List[str]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompositeFigureResult:
    composite_figure_path: str
    composite_children: List[str]
    composite_layout: str
    panel_labels: List[str]
    source_node_ids: List[int]
    caption: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ChapterFigureSelection:
    figure_mode: str
    selected_rows: List[Dict[str, Any]]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FigureSemanticIndex:
    def __init__(
        self,
        *,
        output_dir: Path | str,
        embed_texts: Optional[EmbedTextsFn] = None,
        reference_gallery_path: Optional[Path | str] = None,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.embed_texts = embed_texts
        self.runtime_dir = self.output_dir / "report" / "report_runtime" / "figure_index"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.reference_gallery_path = (
            Path(reference_gallery_path).resolve()
            if reference_gallery_path
            else default_gallery_json_path().resolve()
        )
        self.local_entries_path = self.runtime_dir / "local_entries.json"
        self.local_embeddings_path = self.runtime_dir / "local_embeddings.json"
        self.reference_entries_path = self.runtime_dir / "reference_entries.json"
        self.reference_embeddings_path = self.runtime_dir / "reference_embeddings.json"

    def ensure_reference_cache(self) -> Dict[str, Any]:
        gallery = FigureReferenceGallery(self.reference_gallery_path)
        entries: List[Dict[str, Any]] = []
        semantic_texts: List[str] = []
        for ref in gallery.references:
            semantic_text = "\n".join(
                part
                for part in [
                    ref.visual_intent,
                    ref.content_text,
                    ref.plot_family,
                    " ".join(str(x).strip() for x in (ref.style_cues or []) if str(x).strip()),
                    " ".join(str(x).strip() for x in (ref.layout_motifs or []) if str(x).strip()),
                ]
                if str(part or "").strip()
            ).strip()
            entries.append(
                {
                    "id": ref.id,
                    "image_path": ref.image_path,
                    "plot_family": ref.plot_family,
                    "style_cues": list(ref.style_cues or []),
                    "layout_motifs": list(ref.layout_motifs or []),
                    "semantic_text": semantic_text,
                }
            )
            semantic_texts.append(semantic_text)
        self.reference_entries_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        vectors = self._embed_texts_safe(semantic_texts, context="reference_gallery_cache")
        if vectors and len(vectors) == len(entries):
            self.reference_embeddings_path.write_text(
                json.dumps({entry["id"]: vector for entry, vector in zip(entries, vectors)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return {
            "entry_count": len(entries),
            "embedding_count": len(vectors),
            "path": self.reference_entries_path.relative_to(self.output_dir).as_posix(),
        }

    def build_local_index(self) -> Dict[str, Any]:
        entries = self._collect_local_entries()
        self.local_entries_path.write_text(
            json.dumps([entry.as_dict() for entry in entries], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        vectors = self._embed_texts_safe([entry.semantic_text for entry in entries], context="local_figure_index")
        if vectors and len(vectors) == len(entries):
            self.local_embeddings_path.write_text(
                json.dumps({entry.figure_id: vector for entry, vector in zip(entries, vectors)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return {
            "entry_count": len(entries),
            "embedding_count": len(vectors),
            "entries": entries,
        }

    def search_local_figures(
        self,
        *,
        query: ChapterFigureQuery,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        entries = self._load_local_entries()
        embedding_map = self._load_embeddings(self.local_embeddings_path)
        if not entries:
            return {"status": "empty_index", "candidates": [], "selected": []}
        bound_node_ids = [
            _coerce_int(node_id)
            for node_id in list(query.source_node_ids or [])
            if _coerce_int(node_id)
        ]
        if not bound_node_ids:
            return {
                "status": "no_bound_nodes",
                "query": query.as_dict(),
                "candidate_count": 0,
                "bound_entry_count": 0,
                "candidates": [],
                "selected": [],
            }
        bound_entries = [
            entry
            for entry in entries
            if _coerce_int(entry.source_node_id) in set(bound_node_ids)
        ]
        if not bound_entries:
            return {
                "status": "no_bound_figures",
                "query": query.as_dict(),
                "candidate_count": 0,
                "bound_entry_count": 0,
                "candidates": [],
                "selected": [],
            }
        query_vectors = self._embed_texts_safe([query.semantic_text], context=f"chapter_{query.chapter_id}_query")
        if not query_vectors:
            return {
                "status": "embedding_unavailable",
                "query": query.as_dict(),
                "bound_entry_count": len(bound_entries),
                "candidates": [],
                "selected": [],
            }
        query_vector = query_vectors[0]
        preferred_paths = {
            str(path or "").strip().replace("\\", "/").lower()
            for path in list(query.preferred_figure_paths or [])
            if str(path or "").strip()
        }
        scored: List[Dict[str, Any]] = []
        for entry in bound_entries:
            vector = embedding_map.get(entry.figure_id)
            if not vector:
                continue
            similarity = _cosine_similarity(query_vector, vector)
            relative_path = str(entry.relative_path or "").strip()
            scored.append(
                {
                    "figure_id": entry.figure_id,
                    "relative_path": relative_path,
                    "source_node_id": entry.source_node_id,
                    "source_node_name": entry.source_node_name,
                    "score": similarity,
                    "structural_features": dict(entry.structural_features or {}),
                    "source_relations": dict(entry.source_relations or {}),
                    "preferred_by_review": bool(relative_path.lower() in preferred_paths),
                }
            )
        scored.sort(
            key=lambda row: (
                0 if bool(row.get("preferred_by_review")) else 1,
                -float(row.get("score") or 0.0),
                str(row.get("relative_path") or ""),
            )
        )
        deduped_scored = _dedupe_scored_rows_by_path(scored)
        top_candidates = deduped_scored[: max(1, int(top_k))]
        selected = self._apply_structural_constraints(
            top_candidates,
            preferred_node_ids=query.source_node_ids,
            preferred_paths=query.preferred_figure_paths,
        )
        return {
            "status": "ok",
            "query": query.as_dict(),
            "candidate_count": len(top_candidates),
            "bound_entry_count": len(bound_entries),
            "preferred_match_count": sum(1 for row in top_candidates if bool(row.get("preferred_by_review"))),
            "candidates": top_candidates,
            "selected": selected,
        }

    def _collect_local_entries(self) -> List[FigureIndexEntry]:
        entries: List[FigureIndexEntry] = []
        for node_output_path in sorted(self.output_dir.glob("node_*/node_output.json")):
            payload = _read_json(node_output_path)
            if not payload:
                continue
            node_id = _coerce_int(payload.get("node_id"))
            node_name = str(payload.get("node_name") or "").strip()
            task_type = str(payload.get("task_type") or "").strip().lower()
            input_summary = payload.get("input_summary") if isinstance(payload.get("input_summary"), dict) else {}
            output_summary = payload.get("output_summary") if isinstance(payload.get("output_summary"), dict) else {}
            execution_profile = payload.get("execution_profile") if isinstance(payload.get("execution_profile"), dict) else {}
            backend_trace = execution_profile.get("backend_trace") if isinstance(execution_profile.get("backend_trace"), dict) else {}
            planner_spec = backend_trace.get("figure_planner_spec")
            reference_summary = backend_trace.get("reference_summary") if isinstance(backend_trace.get("reference_summary"), list) else []
            figure_paths = [
                str(item).strip().replace("\\", "/")
                for item in (payload.get("generated_files") or [])
                if _is_image_path(str(item or ""))
            ]
            for relative_path in figure_paths:
                absolute_path = (self.output_dir / relative_path).resolve()
                if not absolute_path.exists():
                    continue
                width, height = _safe_read_image_size(absolute_path)
                aspect_ratio = round(float(width) / float(height), 4) if width and height else None
                semantic_text = "\n".join(
                    part
                    for part in [
                        node_name,
                        str(input_summary.get("task_instruction") or "").strip(),
                        str(output_summary.get("code_description") or "").strip(),
                        str(output_summary.get("code_output_preview") or "").strip(),
                        str(output_summary.get("visualization_purpose") or "").strip(),
                        str(output_summary.get("visualization_analysis") or "").strip(),
                        _json_text(planner_spec),
                        _json_text(reference_summary),
                        relative_path,
                    ]
                    if str(part or "").strip()
                ).strip()
                entries.append(
                    FigureIndexEntry(
                        figure_id=f"node_{node_id}:{relative_path}",
                        relative_path=relative_path,
                        absolute_path=absolute_path.as_posix(),
                        source_node_id=node_id,
                        source_node_name=node_name,
                        source_task_type=task_type,
                        semantic_text=semantic_text,
                        structural_features={
                            "width": width,
                            "height": height,
                            "aspect_ratio": aspect_ratio,
                        },
                        source_relations={
                            "node_output_path": node_output_path.relative_to(self.output_dir).as_posix(),
                            "task_instruction": str(input_summary.get("task_instruction") or "").strip(),
                            "generated_file": relative_path,
                        },
                    )
                )
        return entries

    def _load_local_entries(self) -> List[FigureIndexEntry]:
        if not self.local_entries_path.exists():
            self.build_local_index()
        payload = _read_json(self.local_entries_path)
        rows: List[FigureIndexEntry] = []
        for item in payload if isinstance(payload, list) else []:
            if not isinstance(item, dict):
                continue
            rows.append(
                FigureIndexEntry(
                    figure_id=str(item.get("figure_id") or "").strip(),
                    relative_path=str(item.get("relative_path") or "").strip(),
                    absolute_path=str(item.get("absolute_path") or "").strip(),
                    source_node_id=_coerce_int(item.get("source_node_id")),
                    source_node_name=str(item.get("source_node_name") or "").strip(),
                    source_task_type=str(item.get("source_task_type") or "").strip(),
                    semantic_text=str(item.get("semantic_text") or "").strip(),
                    structural_features=dict(item.get("structural_features") or {}),
                    source_relations=dict(item.get("source_relations") or {}),
                )
            )
        return rows

    def _apply_structural_constraints(
        self,
        scored_rows: List[Dict[str, Any]],
        *,
        preferred_node_ids: Optional[List[int]] = None,
        preferred_paths: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not scored_rows:
            return []
        top_score = float(scored_rows[0].get("score") or 0.0)
        min_score = max(0.08, top_score * 0.55)
        eligible = [row for row in scored_rows if float(row.get("score") or 0.0) >= min_score]
        if len(eligible) < 2:
            return []

        preferred_path_set = {
            str(path or "").strip().replace("\\", "/").lower()
            for path in list(preferred_paths or [])
            if str(path or "").strip()
        }
        if preferred_path_set:
            preferred_rows = [
                row
                for row in eligible
                if str(row.get("relative_path") or "").strip().replace("\\", "/").lower() in preferred_path_set
            ]
            if len(preferred_rows) >= 2:
                preferred_distinct: List[Dict[str, Any]] = []
                preferred_used_nodes: set[int] = set()
                for row in preferred_rows:
                    node_id = _coerce_int(row.get("source_node_id"))
                    if node_id and node_id in preferred_used_nodes:
                        continue
                    preferred_distinct.append(row)
                    if node_id:
                        preferred_used_nodes.add(node_id)
                    if len(preferred_distinct) >= 4:
                        break
                if len(preferred_distinct) >= 2:
                    return preferred_distinct
                return preferred_rows[:4]

        preferred_set = {_coerce_int(node_id) for node_id in list(preferred_node_ids or []) if _coerce_int(node_id)}
        if preferred_set:
            preferred_rows = [row for row in eligible if _coerce_int(row.get("source_node_id")) in preferred_set]
            if len(preferred_rows) >= 2:
                preferred_distinct: List[Dict[str, Any]] = []
                preferred_used_nodes: set[int] = set()
                for row in preferred_rows:
                    node_id = _coerce_int(row.get("source_node_id"))
                    if node_id and node_id in preferred_used_nodes:
                        continue
                    preferred_distinct.append(row)
                    if node_id:
                        preferred_used_nodes.add(node_id)
                    if len(preferred_distinct) >= 4:
                        break
                if len(preferred_distinct) >= 2:
                    return preferred_distinct
                return preferred_rows[:4]
        else:
            preferred_rows = []

        selected: List[Dict[str, Any]] = list(preferred_rows)
        used_nodes: set[int] = {
            node_id
            for node_id in (_coerce_int(row.get("source_node_id")) for row in selected)
            if node_id
        }
        for row in eligible:
            if row in selected:
                continue
            node_id = _coerce_int(row.get("source_node_id"))
            if node_id and node_id in used_nodes:
                continue
            selected.append(row)
            if node_id:
                used_nodes.add(node_id)
            if len(selected) >= 4:
                return selected
        if len(selected) >= 2:
            return selected[:4]
        for row in eligible:
            if row in selected:
                continue
            selected.append(row)
            if len(selected) >= 4:
                break
        return selected if len(selected) >= 2 else []

    def _embed_texts_safe(self, texts: List[str], *, context: str) -> List[List[float]]:
        if not self.embed_texts or not texts:
            return []
        try:
            vectors = self.embed_texts(texts)
        except Exception as exc:
            logger.info("Figure semantic embeddings unavailable (%s): %s", context, exc)
            return []
        normalized: List[List[float]] = []
        for vector in vectors or []:
            if isinstance(vector, list) and vector:
                normalized.append([float(x) for x in vector])
        if len(normalized) != len(texts):
            return []
        return normalized

    def _load_embeddings(self, path: Path) -> Dict[str, List[float]]:
        payload = _read_json(path)
        if not isinstance(payload, dict):
            return {}
        rows: Dict[str, List[float]] = {}
        for key, value in payload.items():
            if not isinstance(value, list) or not value:
                continue
            try:
                rows[str(key)] = [float(x) for x in value]
            except (TypeError, ValueError):
                continue
        return rows


class CompositeFigureBuilder:
    PANEL_LABELS = ["A", "B", "C", "D"]

    def __init__(self, *, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.composites_dir = self.output_dir / "report" / "composites"
        self.composites_dir.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        *,
        chapter_id: int,
        chapter_title: str,
        selected_rows: List[Dict[str, Any]],
    ) -> Optional[CompositeFigureResult]:
        if len(selected_rows) < 2:
            return None
        children = [str(row.get("relative_path") or "").strip() for row in selected_rows[:4] if str(row.get("relative_path") or "").strip()]
        if len(children) < 2:
            return None
        layout = "1x2" if len(children) == 2 else "2x2"
        rows = 1 if len(children) == 2 else 2
        cols = 2
        figure, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 4.2), dpi=180)
        if isinstance(axes, np.ndarray):
            axes_list = axes.flatten().tolist()
        else:
            axes_list = [axes]
        for axis in axes_list:
            axis.axis("off")
        panel_labels = self.PANEL_LABELS[: len(children)]
        source_node_ids: List[int] = []
        for index, child_path in enumerate(children):
            absolute_path = (self.output_dir / child_path).resolve()
            try:
                image = mpimg.imread(absolute_path)
            except Exception:
                plt.close(figure)
                return None
            axis = axes_list[index]
            axis.imshow(image)
            axis.axis("off")
            axis.text(
                0.02,
                0.98,
                panel_labels[index],
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=16,
                fontweight="bold",
                color="#102a43",
                bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "none", "boxstyle": "round,pad=0.22"},
            )
            node_id = _coerce_int(selected_rows[index].get("source_node_id"))
            if node_id and node_id not in source_node_ids:
                source_node_ids.append(node_id)
        figure.patch.set_facecolor("white")
        plt.subplots_adjust(left=0.035, right=0.985, top=0.97, bottom=0.03, wspace=0.04, hspace=0.06)
        composite_filename = f"chapter_{chapter_id:02d}_composite.png"
        composite_path = self.composites_dir / composite_filename
        figure.savefig(composite_path, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        plt.close(figure)
        caption = _build_composite_caption(chapter_title=chapter_title, child_paths=children, panel_labels=panel_labels)
        return CompositeFigureResult(
            composite_figure_path=composite_path.relative_to(self.output_dir).as_posix(),
            composite_children=children,
            composite_layout=layout,
            panel_labels=panel_labels,
            source_node_ids=source_node_ids,
            caption=caption,
        )


def _rerank_candidates_for_global_novelty(
    candidates: List[Dict[str, Any]],
    *,
    figure_use_counts: Dict[str, int],
    source_node_use_counts: Dict[int, int],
    preferred_node_ids: List[int],
) -> List[Dict[str, Any]]:
    preferred_set = {_coerce_int(node_id) for node_id in list(preferred_node_ids or []) if _coerce_int(node_id)}
    reranked: List[Dict[str, Any]] = []
    for row in candidates:
        copy = dict(row)
        relative_path = str(copy.get("relative_path") or "").strip()
        node_id = _coerce_int(copy.get("source_node_id"))
        figure_use = int(figure_use_counts.get(relative_path, 0))
        node_use = int(source_node_use_counts.get(node_id, 0)) if node_id else 0
        adjusted_score = float(copy.get("score") or 0.0) - (0.22 * figure_use) - (0.08 * node_use)
        if node_id and node_id in preferred_set:
            adjusted_score += 0.06
        copy["adjusted_score"] = adjusted_score
        copy["global_reuse_count"] = figure_use
        copy["source_node_reuse_count"] = node_use
        reranked.append(copy)
    reranked.sort(
        key=lambda row: (
            -float(row.get("adjusted_score") or 0.0),
            int(row.get("global_reuse_count") or 0),
            int(row.get("source_node_reuse_count") or 0),
            -float(row.get("score") or 0.0),
            str(row.get("relative_path") or ""),
        )
    )
    return reranked


def _build_candidate_pools(
    reranked: List[Dict[str, Any]],
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    if not reranked:
        return []
    pools: List[Tuple[str, List[Dict[str, Any]]]] = []
    fresh_only = [row for row in reranked if int(row.get("global_reuse_count") or 0) == 0]
    if len(fresh_only) >= 2:
        pools.append(("fresh_only", fresh_only))
    lightly_reused = [row for row in reranked if int(row.get("global_reuse_count") or 0) <= 1]
    if len(lightly_reused) >= 2 and len(lightly_reused) != len(fresh_only):
        pools.append(("light_reuse", lightly_reused))
    under_cap = [row for row in reranked if int(row.get("global_reuse_count") or 0) < 2]
    if len(under_cap) >= 2 and len(under_cap) != len(lightly_reused):
        pools.append(("under_cap", under_cap))
    pools.append(("fallback", reranked))
    return pools


def _aspect_bucket(row: Dict[str, Any]) -> str:
    features = dict(row.get("structural_features") or {})
    ratio = features.get("aspect_ratio")
    try:
        value = float(ratio)
    except (TypeError, ValueError):
        return "unknown"
    if value < 0.9:
        return "portrait"
    if value > 1.25:
        return "landscape"
    return "square"


def _aspect_compatible(rows: List[Dict[str, Any]]) -> bool:
    buckets = {_aspect_bucket(row) for row in rows if isinstance(row, dict)}
    buckets.discard("unknown")
    return len(buckets) <= 1 if buckets else True


def _quality_filtered_candidates(
    reranked: List[Dict[str, Any]],
    *,
    chapter_role: str,
) -> List[Dict[str, Any]]:
    if not reranked:
        return []
    top_score = float(reranked[0].get("adjusted_score") or reranked[0].get("score") or 0.0)
    min_score = max(_report_figure_min_semantic_score(), top_score - 0.10)
    filtered: List[Dict[str, Any]] = []
    for row in reranked:
        score = float(row.get("adjusted_score") or row.get("score") or 0.0)
        reuse_count = int(row.get("global_reuse_count") or 0)
        if score < min_score:
            continue
        if chapter_role not in {"conclusion"} and reuse_count >= 1 and len(reranked) > 2:
            continue
        filtered.append(row)
    if len(filtered) >= 2:
        return filtered

    relaxed_min_score = max(0.0, top_score - 0.35)
    relaxed: List[Dict[str, Any]] = []
    for row in reranked:
        score = float(row.get("adjusted_score") or row.get("score") or 0.0)
        reuse_count = int(row.get("global_reuse_count") or 0)
        if score < relaxed_min_score:
            continue
        if chapter_role not in {"conclusion"} and reuse_count >= 2 and len(reranked) > 2:
            continue
        relaxed.append(row)
    return relaxed


def _selection_novelty_summary(
    selected: List[Dict[str, Any]],
    *,
    figure_use_counts: Dict[str, int],
) -> Dict[str, int]:
    fresh_count = 0
    reused_count = 0
    max_reuse = 0
    for row in selected:
        relative_path = str(row.get("relative_path") or "").strip()
        reuse_count = int(figure_use_counts.get(relative_path, 0))
        if reuse_count <= 0:
            fresh_count += 1
        else:
            reused_count += 1
        if reuse_count > max_reuse:
            max_reuse = reuse_count
    return {
        "fresh_count": fresh_count,
        "reused_count": reused_count,
        "max_reuse": max_reuse,
    }


def _attempt_selection(
    *,
    index: FigureSemanticIndex,
    candidates: List[Dict[str, Any]],
    preferred_node_ids: List[int],
    used_signatures: set[tuple[str, ...]],
    figure_use_counts: Dict[str, int],
    source_node_use_counts: Dict[int, int],
) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    attempts = 0
    working = list(candidates)
    while attempts < 4 and working:
        selected = index._apply_structural_constraints(working, preferred_node_ids=preferred_node_ids)
        if len(selected) < 2:
            return selected
        if not _aspect_compatible(selected):
            removable = max(
                selected,
                key=lambda row: (
                    int(figure_use_counts.get(str(row.get("relative_path") or "").strip(), 0)),
                    0 if _aspect_bucket(row) != "unknown" else 1,
                    -float(row.get("adjusted_score") or row.get("score") or 0.0),
                ),
            )
            remove_path = str(removable.get("relative_path") or "").strip()
            filtered = [row for row in working if str(row.get("relative_path") or "").strip() != remove_path]
            if len(filtered) == len(working):
                return []
            working = filtered
            attempts += 1
            continue
        signature = tuple(
            sorted(
                str(row.get("relative_path") or "").strip()
                for row in selected
                if str(row.get("relative_path") or "").strip()
            )
        )
        if signature not in used_signatures:
            return selected
        removable = max(
            selected,
            key=lambda row: (
                int(figure_use_counts.get(str(row.get("relative_path") or "").strip(), 0)),
                int(source_node_use_counts.get(_coerce_int(row.get("source_node_id")), 0)),
                -float(row.get("adjusted_score") or row.get("score") or 0.0),
            ),
        )
        remove_path = str(removable.get("relative_path") or "").strip()
        filtered = [row for row in working if str(row.get("relative_path") or "").strip() != remove_path]
        if len(filtered) == len(working):
            break
        working = filtered
        attempts += 1
    return index._apply_structural_constraints(candidates, preferred_node_ids=preferred_node_ids)



def _choose_nonredundant_selection(
    *,
    index: FigureSemanticIndex,
    candidates: List[Dict[str, Any]],
    chapter_role: str = "other",
    preferred_node_ids: List[int],
    used_signatures: set[tuple[str, ...]],
    figure_use_counts: Dict[str, int],
    source_node_use_counts: Dict[int, int],
) -> List[Dict[str, Any]]:
    reranked = _rerank_candidates_for_global_novelty(
        candidates,
        figure_use_counts=figure_use_counts,
        source_node_use_counts=source_node_use_counts,
        preferred_node_ids=preferred_node_ids,
    )
    if not reranked:
        return []
    reranked = _quality_filtered_candidates(reranked, chapter_role=chapter_role)
    for _, pool in _build_candidate_pools(reranked):
        selected = _attempt_selection(
            index=index,
            candidates=pool,
            preferred_node_ids=preferred_node_ids,
            used_signatures=used_signatures,
            figure_use_counts=figure_use_counts,
            source_node_use_counts=source_node_use_counts,
        )
        if len(selected) < 2:
            continue
        novelty = _selection_novelty_summary(selected, figure_use_counts=figure_use_counts)
        if novelty["fresh_count"] >= 2:
            return selected
        if novelty["fresh_count"] >= 1 and novelty["max_reuse"] <= 1:
            return selected
        if novelty["max_reuse"] < 2:
            return selected
    return []


def _choose_strict_bound_selection(
    *,
    index: FigureSemanticIndex,
    candidates: List[Dict[str, Any]],
    chapter_role: str,
    preferred_node_ids: List[int],
    used_signatures: set[tuple[str, ...]],
    figure_use_counts: Dict[str, int],
    source_node_use_counts: Dict[int, int],
) -> ChapterFigureSelection:
    reranked = _rerank_candidates_for_global_novelty(
        candidates,
        figure_use_counts=figure_use_counts,
        source_node_use_counts=source_node_use_counts,
        preferred_node_ids=preferred_node_ids,
    )
    if not reranked:
        return ChapterFigureSelection(figure_mode="none", selected_rows=[])
    reranked = _quality_filtered_candidates(reranked, chapter_role=chapter_role)
    multi_selected = _choose_nonredundant_selection(
        index=index,
        candidates=reranked,
        chapter_role=chapter_role,
        preferred_node_ids=preferred_node_ids,
        used_signatures=used_signatures,
        figure_use_counts=figure_use_counts,
        source_node_use_counts=source_node_use_counts,
    )
    if len(multi_selected) >= 2:
        return ChapterFigureSelection(figure_mode="composite", selected_rows=multi_selected)
    single_candidates = [row for row in reranked if int(row.get("global_reuse_count") or 0) == 0]
    if not single_candidates:
        single_candidates = reranked
    return ChapterFigureSelection(figure_mode="single", selected_rows=[single_candidates[0]])


def _normalize_path_text(value: str) -> str:
    return str(value or "").replace("\\", "/").strip().rstrip(".,;:")


def _is_figure_like_path(path: str) -> bool:
    suffix = Path(str(path or "").strip()).suffix.lower()
    return suffix in {".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf"}


def _figure_identity_key(path: str) -> str:
    normalized = _normalize_path_text(path).lower()
    if not normalized:
        return ""
    path_obj = Path(normalized)
    stem = path_obj.stem.strip().lower()
    if not stem:
        return normalized
    parent = path_obj.parent.as_posix().strip().lower()
    if not parent or parent == ".":
        return stem
    return f"{parent}/{stem}"


def _figure_format_priority(path_text: str) -> int:
    ext = Path(str(path_text or "")).suffix.lower()
    priorities = {
        ".png": 0,
        ".jpg": 1,
        ".jpeg": 1,
        ".webp": 2,
        ".svg": 3,
        ".pdf": 9,
    }
    return priorities.get(ext, 5)


def _dedupe_display_paths(paths: List[str]) -> List[str]:
    deduped: List[str] = []
    best_by_identity: Dict[str, Tuple[int, str]] = {}
    for raw_path in paths or []:
        normalized = _normalize_path_text(str(raw_path or ""))
        if not normalized or not _is_figure_like_path(normalized):
            continue
        identity = _figure_identity_key(normalized)
        if not identity:
            continue
        priority = _figure_format_priority(normalized)
        existing = best_by_identity.get(identity)
        if existing is None:
            best_by_identity[identity] = (priority, normalized)
            deduped.append(normalized)
            continue
        existing_priority, existing_path = existing
        if priority < existing_priority:
            best_by_identity[identity] = (priority, normalized)
            deduped = [normalized if item == existing_path else item for item in deduped]
    return list(dict.fromkeys(deduped))


def _resolve_output_figure_path(output_root: Path, raw_path: str) -> Optional[Path]:
    normalized = _normalize_path_text(raw_path)
    if not normalized:
        return None
    path_obj = Path(normalized)
    candidates: List[Path] = []
    if path_obj.is_absolute():
        candidates.append(path_obj)
    else:
        candidates.extend(
            [
                output_root / normalized,
                Path.cwd() / normalized,
            ]
        )
        if "/" not in normalized and "\\" not in normalized:
            candidates.append(output_root / "results" / normalized)
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.as_posix().lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
        except Exception as exc:
            logger.debug("_resolve_output_figure_path: suppressed error: %s", exc)
            continue
    return None


def _canonical_output_figure_path(output_root: Path, raw_path: str) -> str:
    normalized = _normalize_path_text(raw_path)
    absolute_path = _resolve_output_figure_path(output_root, normalized)
    if absolute_path is None:
        return normalized
    try:
        return absolute_path.relative_to(output_root).as_posix()
    except Exception as exc:
        logger.debug("_canonical_output_figure_path: suppressed error: %s", exc)
        return absolute_path.as_posix()


def _aspect_bucket_from_path(output_root: Path, raw_path: str) -> str:
    absolute_path = _resolve_output_figure_path(output_root, raw_path)
    if absolute_path is None:
        return "unknown"
    width, height = _safe_read_image_size(absolute_path)
    if not width or not height:
        return "unknown"
    ratio = float(width) / float(height)
    if ratio < 0.9:
        return "portrait"
    if ratio > 1.25:
        return "landscape"
    return "square"


def _paths_aspect_compatible(output_root: Path, figure_paths: List[str]) -> bool:
    buckets = {
        _aspect_bucket_from_path(output_root, path)
        for path in figure_paths
        if str(path or "").strip()
    }
    buckets.discard("unknown")
    return len(buckets) <= 1 if buckets else False


def _chapter_requested_figure_paths(chapter: Dict[str, Any]) -> List[str]:
    ordered: List[str] = []
    seen: set[str] = set()
    sources = [
        list(chapter.get("section_figures") or []),
        list((chapter.get("visual_review") or {}).get("selected_figures") or [])
        if isinstance(chapter.get("visual_review"), dict)
        else [],
        list(chapter.get("figure_candidates") or []),
    ]
    for items in sources:
        for raw_path in items:
            normalized = _normalize_path_text(str(raw_path or ""))
            if not normalized or not _is_figure_like_path(normalized):
                continue
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(normalized)
    return ordered


def _collect_score_hints(chapter_outputs: List[Dict[str, Any]]) -> Dict[str, float]:
    hints: Dict[str, float] = {}
    for chapter in chapter_outputs or []:
        visual_review = chapter.get("visual_review") if isinstance(chapter.get("visual_review"), dict) else {}
        for row in list(visual_review.get("figure_scores") or []):
            if not isinstance(row, dict):
                continue
            normalized = _normalize_path_text(str(row.get("path") or ""))
            if not normalized:
                continue
            try:
                score = float(row.get("score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            key = normalized.lower()
            if key not in hints or score > hints[key]:
                hints[key] = score
    return hints


def _quality_score_threshold() -> float:
    raw = str(os.getenv("REPORT_FIGURE_QUALITY_SCORE_MIN", "0.0") or "").strip()
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _evaluate_figure_quality(
    *,
    output_root: Path,
    raw_path: str,
    score_hint: Optional[float],
) -> Dict[str, Any]:
    normalized = _canonical_output_figure_path(output_root, raw_path)
    identity = _figure_identity_key(normalized)
    payload = {
        "path": normalized,
        "identity": identity,
        "allowed": False,
        "reason": "",
        "score_hint": score_hint,
    }
    if not normalized or not _is_figure_like_path(normalized):
        payload["reason"] = "invalid_figure_path"
        return payload
    basename = Path(normalized).name.lower()
    if any(token in basename for token in ["debug", "temp", "draft", "copy", "backup"]):
        payload["reason"] = "rejected_debug_like_name"
        return payload
    absolute_path = _resolve_output_figure_path(output_root, normalized)
    if absolute_path is None:
        payload["reason"] = "missing_file"
        return payload
    suffix = absolute_path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        width, height = _safe_read_image_size(absolute_path)
        if not width or not height or min(width, height) < 24:
            payload["reason"] = "unreadable_or_too_small"
            return payload
        payload["width"] = width
        payload["height"] = height
    threshold = _quality_score_threshold()
    if score_hint is not None and float(score_hint) < threshold:
        payload["reason"] = "score_below_threshold"
        return payload
    payload["allowed"] = True
    payload["reason"] = "ok"
    return payload


def _build_selected_rows(
    *,
    chapter: Dict[str, Any],
    figure_paths: List[str],
) -> List[Dict[str, Any]]:
    source_node_ids = [
        _coerce_int(node_id)
        for node_id in list(chapter.get("source_node_ids") or [])
        if _coerce_int(node_id)
    ]
    fallback_node_id = source_node_ids[0] if source_node_ids else 0
    rows: List[Dict[str, Any]] = []
    for index, path in enumerate(figure_paths):
        rows.append(
            {
                "relative_path": str(path or "").strip(),
                "source_node_id": fallback_node_id,
                "source_node_name": str(chapter.get("chapter_title") or "").strip(),
                "score": 1.0 - (index * 0.001),
            }
        )
    return rows


def _portfolio_min_blocks() -> int:
    raw = str(os.getenv("REPORT_FIGURE_PORTFOLIO_MIN_BLOCKS", "3") or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 3
    return max(0, min(6, value))


def _portfolio_max_blocks() -> int:
    raw = str(os.getenv("REPORT_FIGURE_PORTFOLIO_MAX_BLOCKS", "6") or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 6
    return max(1, min(12, value))


def _collect_global_candidate_figure_paths(
    *,
    output_root: Path,
    chapter_outputs: List[Dict[str, Any]],
) -> List[str]:
    ordered: List[str] = []

    def _add(raw_path: str) -> None:
        normalized = _normalize_path_text(str(raw_path or ""))
        if normalized and _is_figure_like_path(normalized):
            ordered.append(normalized)

    for chapter in chapter_outputs or []:
        for path in _chapter_requested_figure_paths(dict(chapter or {})):
            _add(path)

    for node_output_path in sorted(output_root.glob("node_*/node_output.json")):
        payload = _read_json(node_output_path)
        if not isinstance(payload, dict):
            continue
        for path in list(payload.get("generated_files") or []):
            _add(str(path or ""))
        execution_profile = payload.get("execution_profile") if isinstance(payload.get("execution_profile"), dict) else {}
        backend_trace = execution_profile.get("backend_trace") if isinstance(execution_profile.get("backend_trace"), dict) else {}
        for key in ("persisted_artifacts", "synced_artifacts", "reported_artifacts"):
            for path in list(backend_trace.get(key) or []):
                _add(str(path or ""))

    for path in sorted((output_root / "results").glob("**/*")) if (output_root / "results").exists() else []:
        if path.is_file() and _is_figure_like_path(path.name):
            try:
                _add(path.relative_to(output_root).as_posix())
            except Exception:
                _add(path.as_posix())

    return _dedupe_display_paths(ordered)


def _chapter_portfolio_priority(chapter: Dict[str, Any]) -> tuple[int, int]:
    role = str(chapter.get("chapter_role") or "").strip().lower()
    role_rank = {
        "results": 0,
        "conclusion": 1,
        "methods": 2,
        "analysis": 2,
        "other": 3,
        "background": 4,
        "introduction": 4,
    }
    return (role_rank.get(role, 3), _coerce_int(chapter.get("chapter_id")))


def _display_block_count(rows: List[Dict[str, Any]], output_root: Path) -> int:
    count = 0
    for row in rows:
        paths = _dedupe_display_paths(list(row.get("_assigned_display") or []))
        if not paths:
            continue
        if len(paths) >= 2 and len(paths) <= 4 and _paths_aspect_compatible(output_root, paths):
            count += 1
        else:
            count += len(paths)
    return count


def build_chapter_composites(
    *,
    output_dir: Path | str,
    chapter_outputs: List[Dict[str, Any]],
    outline: Optional[Dict[str, Any]],
    notes_map: Optional[Dict[str, Dict[str, Any]]],
    report_binding: Optional[Dict[str, Any]],
    embed_texts: Optional[EmbedTextsFn],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    output_root = Path(output_dir).resolve()
    del outline, notes_map, report_binding, embed_texts
    builder = CompositeFigureBuilder(output_dir=output_root)
    score_hints = _collect_score_hints(chapter_outputs)
    quality_cache: Dict[str, Dict[str, Any]] = {}
    globally_assigned: Dict[str, int] = {}
    updated: List[Dict[str, Any]] = []
    chapter_traces: List[Dict[str, Any]] = []
    chapters_sorted = sorted(
        [dict(chapter or {}) for chapter in (chapter_outputs or [])],
        key=lambda row: int(row.get("chapter_id") or 0),
    )
    global_candidates = _collect_global_candidate_figure_paths(
        output_root=output_root,
        chapter_outputs=chapters_sorted,
    )
    for chapter in chapters_sorted:
        row = dict(chapter or {})
        chapter_id = _coerce_int(row.get("chapter_id"))
        requested = _chapter_requested_figure_paths(row)
        approved: List[str] = []
        rejected: List[Dict[str, Any]] = []
        for path in requested:
            cache_key = path.lower()
            quality = quality_cache.get(cache_key)
            if quality is None:
                quality = _evaluate_figure_quality(
                    output_root=output_root,
                    raw_path=path,
                    score_hint=score_hints.get(cache_key),
                )
                quality_cache[cache_key] = quality
            if bool(quality.get("allowed")):
                approved.append(str(quality.get("path") or path).strip())
            else:
                rejected.append(dict(quality))

        assigned_display: List[str] = []
        borrowed_reference_only: List[Dict[str, Any]] = []
        for path in approved:
            identity = _figure_identity_key(path)
            if not identity:
                continue
            owner = globally_assigned.get(identity)
            if owner is None:
                globally_assigned[identity] = chapter_id
                assigned_display.append(path)
            else:
                borrowed_reference_only.append(
                    {
                        "path": path,
                        "display_owner_chapter_id": owner,
                    }
                )

        approved = _dedupe_display_paths(approved)
        assigned_display = _dedupe_display_paths(assigned_display)
        row["_requested_figures"] = list(requested)
        row["_assigned_display"] = list(assigned_display)
        row["_approved_figures"] = list(approved)
        row["_rejected_figures"] = list(rejected)
        row["_borrowed_reference_only"] = list(borrowed_reference_only)
        updated.append(row)

    min_blocks = _portfolio_min_blocks()
    max_blocks = _portfolio_max_blocks()
    displayed_identities = {
        identity
        for row in updated
        for identity in (
            _figure_identity_key(path)
            for path in _dedupe_display_paths(list(row.get("_assigned_display") or []))
        )
        if identity
    }
    approved_global: List[str] = []
    for path in global_candidates:
        cache_key = path.lower()
        quality = quality_cache.get(cache_key)
        if quality is None:
            quality = _evaluate_figure_quality(
                output_root=output_root,
                raw_path=path,
                score_hint=score_hints.get(cache_key),
            )
            quality_cache[cache_key] = quality
        if bool(quality.get("allowed")):
            approved_global.append(str(quality.get("path") or path).strip())

    candidate_cursor = 0
    target_rows = sorted(updated, key=_chapter_portfolio_priority)
    while (
        min_blocks > 0
        and _display_block_count(updated, output_root) < min(min_blocks, max_blocks)
        and target_rows
        and candidate_cursor < len(approved_global)
    ):
        candidate = approved_global[candidate_cursor]
        candidate_cursor += 1
        identity = _figure_identity_key(candidate)
        if not identity or identity in displayed_identities:
            continue
        target = min(
            target_rows,
            key=lambda row: (
                len(_dedupe_display_paths(list(row.get("_assigned_display") or []))),
                *_chapter_portfolio_priority(row),
            ),
        )
        assigned = _dedupe_display_paths(list(target.get("_assigned_display") or []))
        if len(assigned) >= 4:
            continue
        assigned.append(candidate)
        target["_assigned_display"] = _dedupe_display_paths(assigned)
        displayed_identities.add(identity)
        globally_assigned.setdefault(identity, _coerce_int(target.get("chapter_id")))

    final_updated: List[Dict[str, Any]] = []
    for row in updated:
        chapter_id = _coerce_int(row.get("chapter_id"))
        requested = list(row.pop("_requested_figures", []) or [])
        approved = list(row.pop("_approved_figures", []) or [])
        rejected = list(row.pop("_rejected_figures", []) or [])
        borrowed_reference_only = list(row.pop("_borrowed_reference_only", []) or [])
        assigned_display = _dedupe_display_paths(list(row.pop("_assigned_display", []) or []))
        row["section_figures"] = list(assigned_display)
        row["figure_hits"] = list(assigned_display)
        row["composite_figure"] = None
        row["composite_children"] = []
        row["composite_layout"] = None
        row["panel_labels"] = []
        row["composite_caption"] = ""

        figure_mode = "none"
        if len(assigned_display) == 1:
            figure_mode = "single"
        elif len(assigned_display) >= 2:
            if len(assigned_display) <= 4 and _paths_aspect_compatible(output_root, assigned_display):
                selected_rows = _build_selected_rows(chapter=row, figure_paths=assigned_display)
                composite = builder.build(
                    chapter_id=chapter_id,
                    chapter_title=str(row.get("chapter_title") or f"Chapter {chapter_id}"),
                    selected_rows=selected_rows,
                )
                if composite is not None:
                    row["section_figures"] = [composite.composite_figure_path]
                    row["figure_hits"] = [composite.composite_figure_path]
                    row["composite_figure"] = composite.composite_figure_path
                    row["composite_children"] = list(composite.composite_children)
                    row["composite_layout"] = composite.composite_layout
                    row["panel_labels"] = list(composite.panel_labels)
                    row["source_node_ids"] = list(composite.source_node_ids)
                    row["composite_caption"] = composite.caption
                    figure_mode = "composite"
                else:
                    figure_mode = "multi"
            else:
                figure_mode = "multi"
        row["figure_mode"] = figure_mode

        trace = {
            "chapter_id": chapter_id,
            "chapter_title": row.get("chapter_title"),
            "status": "ok",
            "requested_figures": list(requested),
            "approved_figures": list(approved),
            "rejected_figures": rejected,
            "borrowed_reference_only": borrowed_reference_only,
            "displayed_figures": list(row.get("section_figures") or []),
            "display_children": list(row.get("composite_children") or []),
            "display_count": len(list(row.get("section_figures") or [])),
            "figure_mode": figure_mode,
            "quality_threshold": _quality_score_threshold(),
            "portfolio_min_blocks": min_blocks,
            "portfolio_max_blocks": max_blocks,
        }
        if borrowed_reference_only:
            trace["note"] = "Borrowed figures may still be referenced in text but are not displayed twice."
        row["figure_retrieval_trace"] = trace
        final_updated.append(row)
        chapter_traces.append(trace)

    return final_updated, {
        "enabled": True,
        "status": "ok",
        "portfolio": {
            "candidate_count": len(global_candidates),
            "approved_candidate_count": len(approved_global),
            "min_blocks": min_blocks,
            "max_blocks": max_blocks,
            "display_block_count": sum(int(row.get("display_count") or 0) for row in chapter_traces),
        },
        "quality_filter": {
            "candidate_count": len(quality_cache),
            "approved_count": sum(1 for row in quality_cache.values() if bool(row.get("allowed"))),
            "rejected_count": sum(1 for row in quality_cache.values() if not bool(row.get("allowed"))),
        },
        "chapters": chapter_traces,
    }


def _build_chapter_query(
    *,
    chapter: Dict[str, Any],
    outline_chapter: Dict[str, Any],
    notes_map: Dict[str, Dict[str, Any]],
    report_binding: Dict[str, Any],
) -> ChapterFigureQuery:
    chapter_id = _coerce_int(chapter.get("chapter_id"))
    chapter_title = str(chapter.get("chapter_title") or outline_chapter.get("title") or f"Chapter {chapter_id}").strip()
    chapter_role = str(chapter.get("chapter_role") or "other").strip().lower() or "other"
    chapter_goals = outline_chapter.get("goals") if isinstance(outline_chapter.get("goals"), list) else []
    candidate_ids = [
        str(item).strip()
        for item in (
            chapter.get("reranked_evidence")
            or chapter.get("candidate_evidence")
            or outline_chapter.get("candidate_evidence")
            or []
        )
        if str(item).strip()
    ]
    local_notes: List[Dict[str, Any]] = []
    selected_local_evidence_ids: List[str] = []
    for note_id in candidate_ids:
        note = notes_map.get(note_id)
        if not isinstance(note, dict) or not _note_is_local(note):
            continue
        local_notes.append(note)
        selected_local_evidence_ids.append(note_id)
    upstream_summaries = report_binding.get("upstream_node_summaries") if isinstance(report_binding.get("upstream_node_summaries"), list) else []
    source_node_ids: List[int] = []
    preferred_figure_paths: List[str] = []
    for note in local_notes:
        node_id = _coerce_int(note.get("node_id"))
        if node_id and node_id not in source_node_ids:
            source_node_ids.append(node_id)
    for path in list(chapter.get("figure_candidates") or []):
        normalized = str(path or "").strip().replace("\\", "/")
        if normalized and normalized not in preferred_figure_paths:
            preferred_figure_paths.append(normalized)
    visual_review = chapter.get("visual_review") if isinstance(chapter.get("visual_review"), dict) else {}
    for path in list(visual_review.get("selected_figures") or []):
        normalized = str(path or "").strip().replace("\\", "/")
        if normalized and normalized not in preferred_figure_paths:
            preferred_figure_paths.append(normalized)
    semantic_parts: List[str] = [chapter_title, chapter_role]
    semantic_parts.extend(str(item).strip() for item in chapter_goals if str(item).strip())
    for note in local_notes:
        semantic_parts.extend(
            part
            for part in [
                str(note.get("title") or "").strip(),
                str(note.get("summary") or "").strip(),
                str(note.get("claim") or "").strip(),
                str(note.get("supports") or "").strip(),
            ]
            if part
        )
    for summary in upstream_summaries:
        if not isinstance(summary, dict):
            continue
        semantic_parts.extend(
            part
            for part in [
                str(summary.get("node_name") or "").strip(),
                str(summary.get("summary") or "").strip(),
            ]
            if part
        )
    semantic_text = "\n".join(part for part in semantic_parts if part).strip()
    return ChapterFigureQuery(
        chapter_id=chapter_id,
        chapter_title=chapter_title,
        chapter_role=chapter_role,
        semantic_text=semantic_text,
        selected_local_evidence_ids=selected_local_evidence_ids,
        source_node_ids=source_node_ids,
        preferred_figure_paths=preferred_figure_paths,
    )


def _note_is_local(note: Dict[str, Any]) -> bool:
    task_type = str(note.get("task_type") or "").strip().lower()
    sources = note.get("sources") if isinstance(note.get("sources"), list) else []
    if task_type == "code":
        return True
    for source in sources:
        if not isinstance(source, dict):
            continue
        if str(source.get("source_tier") or "").strip().lower() == "local":
            return True
        if str(source.get("source_kind") or source.get("kind") or "").strip().lower() in {"local", "artifact", "dataset", "code"}:
            return True
    return False


def _build_composite_caption(*, chapter_title: str, child_paths: List[str], panel_labels: List[str]) -> str:
    parts = []
    for label, child in zip(panel_labels, child_paths):
        stem = Path(child).stem.replace("_", " ").replace("-", " ").strip()
        parts.append(f"{label}: {stem}")
    suffix = "; ".join(parts)
    if not suffix:
        return chapter_title
    return f"{chapter_title}. {suffix}."


def _safe_read_image_size(path: Path) -> Tuple[Optional[int], Optional[int]]:
    try:
        image = mpimg.imread(path)
        shape = getattr(image, "shape", None)
        if not isinstance(shape, tuple) or len(shape) < 2:
            return None, None
        height = int(shape[0])
        width = int(shape[1])
        return width, height
    except Exception as exc:
        logger.debug("_safe_read_image_size: suppressed error: %s", exc)
        return None, None


def _is_image_path(value: str) -> bool:
    suffix = Path(str(value or "").strip()).suffix.lower()
    return suffix in {".png", ".jpg", ".jpeg", ".webp"}


def _json_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception as exc:
        logger.debug("_json_text: suppressed error: %s", exc)
        return str(value)


def _read_json(path: Path) -> Any:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("_read_json: suppressed error: %s", exc)
        return {}


def _coerce_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += float(x) * float(y)
        norm_a += float(x) * float(x)
        norm_b += float(y) * float(y)
    if norm_a <= 0.0 or norm_b <= 0.0:
        return -1.0
    return float(dot / math.sqrt(norm_a * norm_b))
