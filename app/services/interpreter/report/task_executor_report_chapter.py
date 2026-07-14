from __future__ import annotations

import csv
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.interpreter.report.report_json_contract import (
    ReportChapterDraftContract,
    ReportChapterRewriteContract,
    parse_json_contract,
)
from app.services.interpreter.report.report_rounds import parse_report_round_limit
from app.services.interpreter.execution.task_executor_types import TaskExecutionResult, TaskType

logger = logging.getLogger(__name__)


class TaskExecutorReportChapterMixin:
    """Report chapter drafting and judge aggregation methods for TaskExecutor."""

    @staticmethod
    def _report_debug(message: str) -> None:
        text = f"[report-debug] {message}"
        logger.info(text)
        print(text, flush=True)

    @staticmethod
    def _chapter_notes_map(notes_content: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        notes_map: Dict[str, Dict[str, Any]] = {}
        for note in notes_content or []:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get("note_id") or "").strip()
            if not note_id:
                continue
            notes_map[note_id] = dict(note)
        return notes_map

    @staticmethod
    def _chapter_supporting_paper_cap(chapter_role: str) -> int:
        role = str(chapter_role or "").strip().lower()
        if role in {"background", "methods"}:
            return 4
        return 2

    @staticmethod
    def _chapter_method_paper_cap(chapter_role: str) -> int:
        role = str(chapter_role or "").strip().lower()
        if role in {"background", "methods"}:
            return 2
        return 1

    @staticmethod
    def _supporting_similarity_tokens(text: str, *, max_tokens: int = 40) -> Set[str]:
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "into", "using", "used",
            "were", "was", "are", "our", "their", "these", "those", "than", "then", "into",
            "results", "result", "study", "analysis", "paper", "chapter", "report", "evidence",
            "cells", "cell", "data", "datasets", "dataset", "method", "methods",
        }
        tokens: List[str] = []
        seen: Set[str] = set()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", str(text or "").lower()):
            if token in stopwords or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
            if len(tokens) >= max_tokens:
                break
        return set(tokens)

    @staticmethod
    def _supporting_trend_markers(text: str) -> Set[str]:
        lowered = str(text or "").casefold()
        marker_groups = {
            "clustering": ["clustering", "cluster", "ari", "nmi", "silhouette"],
            "robustness": ["robust", "robustness", "stable", "stability", "noise", "noisy", "sparse", "sparsity"],
            "network_directness": ["direct", "indirect", "association", "associations", "network", "conditional"],
            "representation": ["representation", "feature", "features", "matrix", "embedding", "degree"],
            "comparison": ["compare", "comparison", "comparative", "benchmark", "evaluation", "assessment"],
        }
        markers: Set[str] = set()
        for group, terms in marker_groups.items():
            if any(term in lowered for term in terms):
                markers.add(group)
        return markers

    def _note_supporting_text(self, note: Dict[str, Any]) -> str:
        metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
        signal = metadata.get("supporting_paper_signal") if isinstance(metadata, dict) else {}
        signal_terms: List[str] = []
        if isinstance(signal, dict):
            signal_terms = [
                str(item).strip()
                for item in list(signal.get("topic_terms") or []) + list(signal.get("trend_terms") or [])
                if str(item).strip()
            ]
        parts = [
            note.get("title"),
            note.get("claim"),
            note.get("summary"),
            note.get("supports"),
            note.get("semantic_text"),
            " ".join(self._note_method_entities(note)),
            " ".join(signal_terms),
        ]
        return " ".join(str(part or "").strip() for part in parts if str(part or "").strip())

    def _note_report_paper_eligible(self, note: Dict[str, Any]) -> bool:
        if not self._select_public_paper_source(note):
            return False
        metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
        if metadata.get("report_eligible") is False:
            return False
        relevance = metadata.get("relevance_decision") if isinstance(metadata, dict) else {}
        if (
            str(metadata.get("agent") or "").strip() == "deep_research"
            and not isinstance(relevance, dict)
        ):
            return False
        if (
            str(metadata.get("agent") or "").strip() == "deep_research"
            and isinstance(relevance, dict)
            and "accepted" not in relevance
        ):
            return False
        if isinstance(relevance, dict) and relevance.get("accepted") is False:
            return False
        return True

    def _supporting_paper_rank_row(
        self,
        *,
        note_id: str,
        note: Dict[str, Any],
        chapter_role: str,
        chapter_title: str,
        chapter_goals: List[str],
        local_context_text: str,
        local_tokens: Set[str],
        local_trend_markers: Set[str],
        prefers_synthesis_support: bool,
    ) -> Dict[str, Any]:
        paper_text = self._note_supporting_text(note)
        paper_tokens = self._supporting_similarity_tokens(paper_text)
        shared_tokens = sorted(local_tokens & paper_tokens)
        metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
        note_method_entities = self._uniq_str_list(
            list(self._note_method_entities(note))
            + list(metadata.get("title_method_entities") or [])
        )
        local_blob = local_context_text.casefold()
        shared_methods = [
            entity
            for entity in note_method_entities
            if entity and entity.casefold() in local_blob
        ]
        paper_trend_markers = self._supporting_trend_markers(paper_text)
        shared_trend_markers = sorted(local_trend_markers & paper_trend_markers)
        signal = metadata.get("supporting_paper_signal") if isinstance(metadata, dict) else {}
        try:
            signal_score = float(signal.get("score") or 0.0) if isinstance(signal, dict) else 0.0
        except (TypeError, ValueError):
            signal_score = 0.0
        chapter_markers = self._supporting_trend_markers(
            " ".join([chapter_title] + [str(item or "") for item in (chapter_goals or [])])
        )
        score = int(signal_score * 120)
        score += min(72, len(shared_tokens) * 12)
        score += len(shared_methods) * 55
        score += len(shared_trend_markers) * 35
        score += len(chapter_markers & paper_trend_markers) * 18
        if prefers_synthesis_support:
            score += 24
        if chapter_role in {"results", "conclusion"} and (shared_methods or shared_trend_markers):
            score += 28
        is_directly_supporting = bool(
            shared_methods or shared_trend_markers or len(shared_tokens) >= 3
        )
        if chapter_role in {"background", "methods"} and len(shared_tokens) >= 2:
            is_directly_supporting = True
        is_method_adjacent = bool(note_method_entities)
        if chapter_role in {"background", "methods"}:
            supporting_eligible = bool(
                is_directly_supporting
                or is_method_adjacent
                or signal_score >= 0.45
                or len(shared_tokens) >= 2
            )
        else:
            supporting_eligible = bool(
                is_directly_supporting
                or (
                    signal_score >= 0.6
                    and (
                        bool(shared_methods)
                        or bool(shared_trend_markers)
                        or len(shared_tokens) >= 2
                    )
                )
            )
        return {
            "note_id": note_id,
            "score": score,
            "shared_tokens": shared_tokens[:8],
            "shared_methods": shared_methods,
            "shared_trend_markers": shared_trend_markers,
            "signal_score": round(signal_score, 4),
            "is_directly_supporting": is_directly_supporting,
            "supporting_eligible": supporting_eligible,
            "is_method_adjacent": is_method_adjacent,
        }

    @staticmethod
    def _normalize_numeric_method_paper_citations(
        *,
        text: str,
        chapter_role: str,
        selected_method_paper_ids: List[str],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> str:
        raw_text = str(text or "")
        if not raw_text:
            return raw_text
        role = str(chapter_role or "").strip().lower()
        if role not in {"background", "methods"}:
            return raw_text
        ordered_note_ids = [
            note_id
            for note_id in (selected_method_paper_ids or [])
            if str(note_id).strip() and str(note_id).strip() in notes_map
        ]
        if not ordered_note_ids:
            return raw_text
        if any(f"[Card {note_id}]" in raw_text for note_id in ordered_note_ids):
            return raw_text
        matches = list(re.finditer(r"(?<!Card\s)\[(\d+)\]", raw_text))
        if not matches:
            return raw_text
        ordered_numeric_labels: List[str] = []
        seen_labels: Set[str] = set()
        for match in matches:
            label = str(match.group(1) or "").strip()
            if not label or label in seen_labels:
                continue
            seen_labels.add(label)
            ordered_numeric_labels.append(label)
        if not ordered_numeric_labels or len(ordered_numeric_labels) > len(ordered_note_ids):
            return raw_text
        label_to_note = {
            ordered_numeric_labels[idx]: ordered_note_ids[idx]
            for idx in range(min(len(ordered_numeric_labels), len(ordered_note_ids)))
        }
        return re.sub(
            r"(?<!Card\s)\[(\d+)\]",
            lambda match: (
                f"[Card {label_to_note[str(match.group(1) or '').strip()]}]"
                if str(match.group(1) or "").strip() in label_to_note
                else match.group(0)
            ),
            raw_text,
        )

    @staticmethod
    def _chapter_prefers_synthesis_support(chapter_title: str, chapter_goals: List[str]) -> bool:
        text = " ".join([str(chapter_title or "")] + [str(item or "") for item in (chapter_goals or [])]).casefold()
        return any(
            marker in text
            for marker in ("compare", "comparative", "effectiveness", "benchmark", "synthesize", "synthesis")
        )

    def _prepare_chapter_bundle(
        self,
        *,
        chapter: Dict[str, Any],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        chapter_id = int(chapter.get("chapter_id") or 0)
        chapter_title = str(chapter.get("title", "")).strip() or f"Chapter {chapter_id or 1}"
        chapter_role = self._infer_chapter_role(chapter_title)
        goals = self._uniq_str_list(chapter.get("goals") or [])
        candidate_ids = self._uniq_str_list(chapter.get("candidate_evidence") or [])

        max_notes = self._parse_positive_int_env("REPORT_MAX_NOTES_PER_CHAPTER") or 16
        max_glossary_notes = self._parse_positive_int_env("REPORT_GLOSSARY_MAX_NOTES") or 2
        max_supporting_paper_notes = self._chapter_supporting_paper_cap(chapter_role)
        max_method_paper_notes = self._chapter_method_paper_cap(chapter_role)
        prefers_synthesis_support = self._chapter_prefers_synthesis_support(chapter_title, goals)

        def _note_rank_value(note_id: str) -> int:
            note = notes_map.get(note_id) or {}
            quality = note.get("quality_score")
            try:
                score = int(quality)
            except (TypeError, ValueError):
                score = 0
            priority = self._report_card_priority(list(note.get("tags") or []))
            has_figure = 1 if self._note_has_figure_evidence(note) else 0
            figure_bonus = 450 if has_figure else 0
            return priority * 1000 + figure_bonus + score

        def _note_rank(note_id: str) -> Tuple[int, str]:
            return (-_note_rank_value(note_id), note_id)

        def _paper_rank(note_id: str) -> Tuple[int, str]:
            note = notes_map.get(note_id) or {}
            bonus = 0
            if self._note_is_method_paper(note):
                bonus += 240 if chapter_role in {"background", "methods"} else 160
                if prefers_synthesis_support:
                    bonus += 80
                metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
                method_rank = metadata.get("method_rank")
                try:
                    method_rank_num = int(method_rank)
                except (TypeError, ValueError):
                    method_rank_num = 0
                if method_rank_num > 0:
                    bonus += max(0, 160 - method_rank_num * 25)
                title_method_entities = metadata.get("title_method_entities")
                if isinstance(title_method_entities, list):
                    bonus += min(80, len([x for x in title_method_entities if str(x).strip()]) * 30)
                source = self._select_public_paper_source(note) or {}
                try:
                    year_num = int(source.get("year") or 0)
                except (TypeError, ValueError):
                    year_num = 0
                if year_num > 0:
                    bonus += max(0, 2050 - year_num)
            return (-(_note_rank_value(note_id) + bonus), note_id)

        glossary_ids: List[str] = []
        for note_id, note in notes_map.items():
            if not isinstance(note, dict):
                continue
            tags = [str(x).strip().lower() for x in (note.get("tags") or [])]
            if "card:glossary" in tags:
                glossary_ids.append(str(note_id).strip())
        glossary_ids = sorted([x for x in glossary_ids if x], key=_note_rank)[:max_glossary_notes]

        non_glossary_candidates = [nid for nid in candidate_ids if nid not in set(glossary_ids)]
        paper_candidate_ids: List[str] = []
        local_candidate_ids: List[str] = []
        for note_id in non_glossary_candidates:
            note = notes_map.get(note_id) or {}
            if self._select_public_paper_source(note):
                if not self._note_report_paper_eligible(note):
                    continue
                paper_candidate_ids.append(note_id)
            else:
                local_candidate_ids.append(note_id)
        prioritized_paper_ids = sorted(paper_candidate_ids, key=_paper_rank)
        prioritized_local_ids = sorted(local_candidate_ids, key=_note_rank)

        local_context_parts = [chapter_title] + list(goals)
        local_context_parts.extend(
            self._note_supporting_text(notes_map.get(note_id) or {})
            for note_id in prioritized_local_ids[:8]
        )
        local_context_text = " ".join(part for part in local_context_parts if str(part or "").strip())
        local_tokens = self._supporting_similarity_tokens(local_context_text)
        local_trend_markers = self._supporting_trend_markers(local_context_text)

        reserve_paper_slots = 0 if prioritized_local_ids else min(
            max_supporting_paper_notes,
            max(0, max_notes - len(glossary_ids)),
        )
        local_budget = max(0, max_notes - len(glossary_ids) - reserve_paper_slots)
        if paper_candidate_ids and prioritized_local_ids:
            local_budget = max(1, local_budget)
            selected_local_ids = prioritized_local_ids[:local_budget]
        else:
            selected_local_ids = prioritized_local_ids[: max(0, max_notes - len(glossary_ids))]
        remaining_capacity = max(0, max_notes - len(glossary_ids) - len(selected_local_ids))

        prioritized_method_paper_ids = [
            note_id for note_id in prioritized_paper_ids if self._note_is_method_paper(notes_map.get(note_id) or {})
        ]
        foundational_method_paper_ids = prioritized_method_paper_ids[:max_method_paper_notes]
        supporting_rank_rows = [
            self._supporting_paper_rank_row(
                note_id=note_id,
                note=notes_map.get(note_id) or {},
                chapter_role=chapter_role,
                chapter_title=chapter_title,
                chapter_goals=goals,
                local_context_text=local_context_text,
                local_tokens=local_tokens,
                local_trend_markers=local_trend_markers,
                prefers_synthesis_support=prefers_synthesis_support,
            )
            for note_id in prioritized_paper_ids
            if note_id not in foundational_method_paper_ids
        ]
        supporting_rank_rows.sort(
            key=lambda row: (
                -int(row.get("score") or 0),
                str(row.get("note_id") or ""),
            )
        )
        has_local_grounding = bool(selected_local_ids or glossary_ids or prioritized_local_ids)
        prioritized_supporting_ids = [
            str(row.get("note_id") or "").strip()
            for row in supporting_rank_rows
            if str(row.get("note_id") or "").strip()
            and (
                bool(row.get("supporting_eligible"))
                or not has_local_grounding
            )
        ]

        selected_method_paper_ids: List[str] = []
        selected_supporting_paper_ids: List[str] = []
        if prioritized_paper_ids:
            paper_budget = min(max_supporting_paper_notes, remaining_capacity)
            if not selected_local_ids:
                paper_budget = min(max_notes - len(glossary_ids), max(1, max_supporting_paper_notes))
            selected_method_paper_ids = foundational_method_paper_ids[: min(max_method_paper_notes, paper_budget)]
            remaining_paper_budget = max(0, paper_budget - len(selected_method_paper_ids))
            selected_supporting_paper_ids = prioritized_supporting_ids[:remaining_paper_budget]
        selected_method_paper_ids = [
            note_id
            for note_id in selected_method_paper_ids
            if self._note_is_method_paper(notes_map.get(note_id) or {})
        ]
        selected_supporting_paper_ids = [
            note_id
            for note_id in selected_supporting_paper_ids
            if note_id not in selected_method_paper_ids
        ]
        selected_paper_ids = self._uniq_str_list(
            list(selected_method_paper_ids) + list(selected_supporting_paper_ids)
        )
        selected_ids = self._uniq_str_list(
            glossary_ids + selected_local_ids + selected_method_paper_ids + selected_supporting_paper_ids
        )[:max_notes]
        candidate_ids = self._uniq_str_list(glossary_ids + candidate_ids)
        notes_content: List[Dict[str, Any]] = []
        source_urls: List[str] = []
        seen_urls: Set[str] = set()

        for note_id in selected_ids:
            note = notes_map.get(note_id) or {}
            if not isinstance(note, dict):
                continue
            sources = list(note.get("sources") or [])
            for src in sources:
                if not isinstance(src, dict):
                    continue
                url = str(src.get("url", "")).strip()
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    source_urls.append(url)

            notes_content.append(
                {
                    "note_id": note_id,
                    "title": str(note.get("title", "")).strip(),
                    "claim": str(note.get("claim", "")).strip(),
                    "supports": str(note.get("supports", "")).strip(),
                    "summary": str(note.get("summary", "")).strip(),
                    "contradicts": str(note.get("contradicts", "")).strip(),
                    "sources": sources,
                    "artifacts": list(note.get("artifacts") or []),
                    "tags": list(note.get("tags") or []),
                    "quality_score": note.get("quality_score"),
                    "task_type": str(note.get("task_type", "")).strip(),
                    "node_id": str(note.get("node_id", "")).strip(),
                    "status": str(note.get("status", "")).strip(),
                }
            )

        figure_candidates_map = self._collect_chapter_figure_candidates(notes_content)
        generated_result_figures = self._list_generated_result_figures(max_figures=12)
        figure_candidates_map = self._merge_generated_figure_candidates(
            candidates=figure_candidates_map,
            notes_content=notes_content,
            generated_paths=generated_result_figures,
        )
        figure_candidates = [
            str(item.get("path", "")).strip()
            for item in figure_candidates_map.values()
            if isinstance(item, dict) and str(item.get("path", "")).strip()
        ]
        figure_candidates = self._uniq_str_list(figure_candidates)
        table_candidates_map = self._collect_chapter_table_candidates(notes_content)
        table_candidates = [
            str(item.get("path", "")).strip()
            for item in table_candidates_map.values()
            if isinstance(item, dict) and str(item.get("path", "")).strip()
        ]
        table_candidates = self._uniq_str_list(table_candidates)

        return {
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": chapter_role,
            "chapter_goals": goals,
            "candidate_evidence": candidate_ids,
            "selected_evidence": selected_ids,
            "selected_local_evidence": list(selected_local_ids),
            "selected_paper_evidence": list(selected_paper_ids),
            "selected_method_paper_ids": list(selected_method_paper_ids),
            "selected_supporting_paper_ids": list(selected_supporting_paper_ids),
            "local_evidence_count": len(selected_local_ids),
            "paper_evidence_count": len(selected_paper_ids),
            "supporting_paper_count": len(selected_supporting_paper_ids),
            "method_paper_selected": bool(selected_method_paper_ids),
            "supporting_paper_selected": bool(selected_supporting_paper_ids),
            "paper_mix_summary": {
                "method_paper_count": len(selected_method_paper_ids),
                "supporting_paper_count": len(selected_supporting_paper_ids),
                "supporting_rank_rows": supporting_rank_rows[:6],
            },
            "notes_content": notes_content,
            "source_urls": source_urls,
            "figure_candidates": figure_candidates,
            "figure_candidate_map": figure_candidates_map,
            "table_candidates": table_candidates,
        }

    @staticmethod
    def _extract_visual_review_keywords(*parts: str, max_keywords: int = 12) -> List[str]:
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "into", "using",
            "figure", "figures", "table", "tables", "chapter", "results", "result", "analysis",
            "summary", "section", "report", "grounded", "evidence", "data", "local", "paper",
        }
        keywords: List[str] = []
        seen: Set[str] = set()
        for part in parts:
            for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", str(part or "").lower()):
                if token in stopwords or token in seen:
                    continue
                seen.add(token)
                keywords.append(token)
                if len(keywords) >= max_keywords:
                    return keywords
        return keywords

    @staticmethod
    def _visual_path_stem_variants(path: str) -> Set[str]:
        stem = Path(str(path or "")).stem.lower().strip()
        if not stem:
            return set()
        suffixes = (
            "_summary",
            "_figure",
            "_fig",
            "_plot",
            "_chart",
            "_graphic",
            "_visualization",
            "_viz",
            "_overview",
        )
        variants: Set[str] = {stem}
        queue: List[str] = [stem]
        while queue:
            current = queue.pop()
            for suffix in suffixes:
                if not current.endswith(suffix):
                    continue
                trimmed = current[: -len(suffix)].rstrip("_-")
                if trimmed and trimmed not in variants:
                    variants.add(trimmed)
                    queue.append(trimmed)
        return variants

    def _merge_generated_figure_candidates(
        self,
        *,
        candidates: Dict[str, Dict[str, Any]],
        notes_content: List[Dict[str, Any]],
        generated_paths: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        note_artifact_index: List[Tuple[str, Set[str]]] = []
        for note in notes_content or []:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get("note_id") or "").strip()
            if not note_id:
                continue
            raw_paths: List[str] = []
            for artifact in note.get("artifacts") or []:
                normalized = self._normalize_path_text(str(artifact or ""))
                if normalized:
                    raw_paths.append(normalized)
            for src in note.get("sources") or []:
                if not isinstance(src, dict):
                    continue
                normalized = self._normalize_path_text(str(src.get("path", "") or ""))
                if normalized:
                    raw_paths.append(normalized)
            stem_variants: Set[str] = set()
            for raw_path in raw_paths:
                stem_variants.update(self._visual_path_stem_variants(raw_path))
            if stem_variants:
                note_artifact_index.append((note_id, stem_variants))

        for raw_path in generated_paths or []:
            normalized = self._normalize_path_text(str(raw_path or "")).strip()
            if not normalized or not self._is_figure_like_path(normalized):
                continue
            key = normalized.lower()
            item = candidates.get(key)
            if not item:
                item = {
                    "path": normalized,
                    "basename": Path(normalized).name.lower(),
                    "note_ids": [],
                }
                candidates[key] = item
            figure_variants = self._visual_path_stem_variants(normalized)
            for note_id, artifact_variants in note_artifact_index:
                matched = False
                for figure_variant in figure_variants:
                    for artifact_variant in artifact_variants:
                        if (
                            figure_variant == artifact_variant
                            or figure_variant.startswith(f"{artifact_variant}_")
                            or artifact_variant.startswith(f"{figure_variant}_")
                        ):
                            matched = True
                            break
                    if matched:
                        break
                if matched and note_id not in item["note_ids"]:
                    item["note_ids"].append(note_id)
        return candidates

    def _prioritize_chapter_visual_candidates(
        self,
        *,
        paths: List[str],
        candidate_map: Dict[str, Dict[str, Any]],
        chapter_role: str,
        local_note_ids: Set[str],
        paper_note_ids: Set[str],
        chapter_keywords: List[str],
        max_items: int,
        kind: str,
    ) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
        local_bonus = {
            "background": 40,
            "methods": 70,
            "results": 220,
            "conclusion": 160,
        }
        paper_bonus = {
            "background": 150,
            "methods": 50,
            "results": 20,
            "conclusion": 90,
        }
        ranked: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for index, raw_path in enumerate(paths):
            normalized = self._normalize_path_text(str(raw_path or "")).strip()
            if not normalized:
                continue
            lowered = normalized.lower()
            item = candidate_map.get(lowered) if isinstance(candidate_map, dict) else None
            basename = str((item or {}).get("basename") or Path(normalized).name.lower()).strip()
            note_ids = {str(x).strip() for x in ((item or {}).get("note_ids") or []) if str(x).strip()}
            local_hits = sorted(note_ids.intersection(local_note_ids))
            paper_hits = sorted(note_ids.intersection(paper_note_ids))
            score = 0
            if "/results/" in lowered or lowered.startswith("results/"):
                score += 45 if chapter_role in {"results", "conclusion"} else 15
            if local_hits:
                score += local_bonus.get(chapter_role, 80) + min(30, len(local_hits) * 10)
            if paper_hits:
                score += paper_bonus.get(chapter_role, 40) + min(18, len(paper_hits) * 6)
            if not note_ids and ("/results/" in lowered or lowered.startswith("results/")):
                score += 30
            for keyword in chapter_keywords:
                if keyword and keyword in basename:
                    score += 16
                elif keyword and keyword in lowered:
                    score += 8
            if any(token in basename for token in ["top", "rank", "overview", "pathway", "enrichment", "summary"]):
                score += 12
            if any(token in basename for token in ["debug", "temp", "draft", "copy", "backup"]):
                score -= 80
            if kind == "figure" and any(token in basename for token in ["plot", "figure", "heatmap", "scatter", "bar"]):
                score += 6
            if kind == "table" and any(token in basename for token in ["table", "ranked", "metrics", "summary", "results"]):
                score += 6
            ranked.append((score, index, normalized, {
                "path": normalized,
                "score": score,
                "local_note_ids": local_hits,
                "paper_note_ids": paper_hits,
                "basename": basename,
            }))

        ranked.sort(key=lambda row: (-int(row[0]), int(row[1]), str(row[2]).lower()))
        selected = [row[2] for row in ranked[:max(0, int(max_items or 0))] if str(row[2]).strip()]
        dropped = [row[2] for row in ranked[max(0, int(max_items or 0)):] if str(row[2]).strip()]
        score_rows = [row[3] for row in ranked]
        return self._uniq_str_list(selected), self._uniq_str_list(dropped), score_rows

    @staticmethod
    def _visual_score_row_map(score_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        mapped: Dict[str, Dict[str, Any]] = {}
        for row in score_rows or []:
            if not isinstance(row, dict):
                continue
            path = str(row.get("path") or "").strip()
            if not path:
                continue
            mapped[path] = dict(row)
        return mapped

    def _criticize_chapter_visual_candidates(
        self,
        *,
        chapter_bundle: Dict[str, Any],
        prior_selected_figures: Optional[List[str]] = None,
        prior_selected_tables: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        bundle = dict(chapter_bundle or {})
        chapter_role = str(bundle.get("chapter_role") or "other").strip().lower()
        visual_review = dict(bundle.get("visual_review") or {})
        selected_figures = self._uniq_str_list(
            bundle.get("figure_candidates") or visual_review.get("selected_figures") or []
        )
        selected_tables = self._uniq_str_list(
            bundle.get("table_candidates") or visual_review.get("selected_tables") or []
        )
        figure_scores = list(visual_review.get("figure_scores") or [])
        table_scores = list(visual_review.get("table_scores") or [])
        figure_score_map = self._visual_score_row_map(figure_scores)
        _table_score_map = self._visual_score_row_map(table_scores)
        prior_figure_set = {
            self._normalize_path_text(path).strip().lower()
            for path in (prior_selected_figures or [])
            if self._normalize_path_text(path).strip()
        }
        prior_table_set = {
            self._normalize_path_text(path).strip().lower()
            for path in (prior_selected_tables or [])
            if self._normalize_path_text(path).strip()
        }

        suggestions: List[str] = []
        revisions: List[str] = []
        issue_flags: List[str] = []
        original_figures = list(selected_figures)
        original_tables = list(selected_tables)

        def _promote_figure(path: str, *, reason: str) -> None:
            nonlocal selected_figures
            normalized = self._normalize_path_text(path).strip()
            if not normalized or normalized not in selected_figures:
                score_order = [row.get("path") for row in figure_scores if isinstance(row, dict)]
                if normalized in score_order:
                    selected_figures = [normalized] + [x for x in selected_figures if x != normalized]
                    while len(selected_figures) > max(1, len(original_figures)):
                        selected_figures.pop()
                else:
                    return
            else:
                selected_figures = [normalized] + [x for x in selected_figures if x != normalized]
            revisions.append(reason)

        if selected_figures and chapter_role in {"results", "conclusion"}:
            top_path = selected_figures[0]
            top_row = figure_score_map.get(top_path) or {}
            top_score = int(top_row.get("score") or 0)
            top_local_hits = list(top_row.get("local_note_ids") or [])
            top_is_repeated = self._normalize_path_text(top_path).strip().lower() in prior_figure_set

            if not top_local_hits:
                for row in figure_scores:
                    if not isinstance(row, dict):
                        continue
                    candidate_path = str(row.get("path") or "").strip()
                    if not candidate_path or candidate_path == top_path:
                        continue
                    candidate_score = int(row.get("score") or 0)
                    candidate_local_hits = list(row.get("local_note_ids") or [])
                    if candidate_local_hits and candidate_score >= top_score - 48:
                        _promote_figure(
                            candidate_path,
                            reason="promoted_grounded_local_result_figure",
                        )
                        suggestions.append(
                            "Prefer a figure explicitly grounded in local evidence when drafting results or conclusions."
                        )
                        issue_flags.append("top_figure_not_locally_grounded")
                        break

            top_path = selected_figures[0]
            top_row = figure_score_map.get(top_path) or {}
            top_score = int(top_row.get("score") or 0)
            top_is_repeated = self._normalize_path_text(top_path).strip().lower() in prior_figure_set
            if top_is_repeated:
                for row in figure_scores:
                    if not isinstance(row, dict):
                        continue
                    candidate_path = str(row.get("path") or "").strip()
                    if not candidate_path or candidate_path == top_path:
                        continue
                    candidate_score = int(row.get("score") or 0)
                    candidate_is_repeated = (
                        self._normalize_path_text(candidate_path).strip().lower() in prior_figure_set
                    )
                    candidate_local_hits = list(row.get("local_note_ids") or [])
                    if candidate_is_repeated:
                        continue
                    if candidate_score >= top_score - 24 and (
                        candidate_local_hits or chapter_role == "conclusion"
                    ):
                        _promote_figure(
                            candidate_path,
                            reason="promoted_novel_figure_over_repeat",
                        )
                        suggestions.append(
                            "Avoid repeating the same lead figure across later chapters when a similarly strong alternative is available."
                        )
                        issue_flags.append("top_figure_reused_from_prior_chapter")
                        break

        if selected_tables:
            repeated_tables = [
                path
                for path in selected_tables
                if self._normalize_path_text(path).strip().lower() in prior_table_set
            ]
            if repeated_tables and chapter_role in {"background", "conclusion"}:
                suggestions.append(
                    "Keep supporting tables concise in background or conclusion sections when the same table already appeared earlier."
                )
                issue_flags.append("table_reused_from_prior_chapter")

        selected_figures = self._uniq_str_list(selected_figures)
        selected_tables = self._uniq_str_list(selected_tables)
        bundle["figure_candidates"] = selected_figures
        bundle["table_candidates"] = selected_tables
        if visual_review:
            visual_review["selected_figures"] = list(selected_figures)
            visual_review["selected_tables"] = list(selected_tables)
        bundle["visual_review"] = visual_review
        bundle["visual_critique"] = {
            "critic_suggestions": suggestions,
            "revisions_applied": revisions,
            "issue_flags": issue_flags,
            "selected_figures_before": original_figures,
            "selected_figures_after": list(selected_figures),
            "selected_tables_before": original_tables,
            "selected_tables_after": list(selected_tables),
            "prior_selected_figures": list(prior_selected_figures or []),
            "prior_selected_tables": list(prior_selected_tables or []),
        }
        return bundle

    def _review_chapter_visual_candidates(
        self,
        *,
        chapter_bundle: Dict[str, Any],
    ) -> Dict[str, Any]:
        bundle = dict(chapter_bundle or {})
        chapter_role = str(bundle.get("chapter_role") or "other").strip().lower()
        notes_content = list(bundle.get("notes_content") or [])
        raw_figure_map = bundle.get("figure_candidate_map") or {}
        figure_map = {
            str(key).strip().lower(): dict(value)
            for key, value in raw_figure_map.items()
            if isinstance(value, dict) and str(key).strip()
        }
        if not figure_map:
            figure_map = self._collect_chapter_figure_candidates(notes_content)
        table_map = self._collect_chapter_table_candidates(notes_content)
        figure_paths = self._uniq_str_list(bundle.get("figure_candidates") or [])
        table_paths = self._uniq_str_list(bundle.get("table_candidates") or [])
        if not figure_paths:
            figure_paths = [
                str(item.get("path") or "").strip()
                for item in figure_map.values()
                if isinstance(item, dict) and str(item.get("path") or "").strip()
            ]
        if not figure_paths:
            figure_paths = self._list_generated_result_figures(max_figures=12)
        figure_map = self._merge_generated_figure_candidates(
            candidates=figure_map,
            notes_content=notes_content,
            generated_paths=figure_paths,
        )
        if not table_paths:
            table_paths = [
                str(item.get("path") or "").strip()
                for item in table_map.values()
                if isinstance(item, dict) and str(item.get("path") or "").strip()
            ]

        local_note_ids: Set[str] = set()
        paper_note_ids: Set[str] = set()
        for note in notes_content:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get("note_id") or "").strip()
            if not note_id:
                continue
            if self._select_public_paper_source(note):
                paper_note_ids.add(note_id)
            else:
                local_note_ids.add(note_id)

        chapter_keywords = self._extract_visual_review_keywords(
            str(bundle.get("chapter_title") or ""),
            " ".join(str(x or "") for x in (bundle.get("chapter_goals") or [])),
            chapter_role,
        )
        max_figures = self._parse_positive_int_env("REPORT_REVIEW_MAX_FIGURE_CANDIDATES") or 6
        max_tables = self._parse_positive_int_env("REPORT_REVIEW_MAX_TABLE_CANDIDATES") or 4

        reviewed_figures, dropped_figures, figure_scores = self._prioritize_chapter_visual_candidates(
            paths=figure_paths,
            candidate_map=figure_map,
            chapter_role=chapter_role,
            local_note_ids=local_note_ids,
            paper_note_ids=paper_note_ids,
            chapter_keywords=chapter_keywords,
            max_items=max_figures,
            kind="figure",
        )
        reviewed_tables, dropped_tables, table_scores = self._prioritize_chapter_visual_candidates(
            paths=table_paths,
            candidate_map=table_map,
            chapter_role=chapter_role,
            local_note_ids=local_note_ids,
            paper_note_ids=paper_note_ids,
            chapter_keywords=chapter_keywords,
            max_items=max_tables,
            kind="table",
        )

        priority_mode = {
            "background": "paper_context_ok",
            "methods": "procedure_support",
            "results": "local_evidence_first",
            "conclusion": "local_evidence_with_support",
        }.get(chapter_role, "balanced")
        needs_figure = bool(chapter_role in {"results", "conclusion"} and not reviewed_figures)
        needs_table = bool(chapter_role == "methods" and not reviewed_tables and table_paths)
        bundle["figure_candidates"] = reviewed_figures
        bundle["table_candidates"] = reviewed_tables
        bundle["visual_review"] = {
            "priority_mode": priority_mode,
            "selected_figures": list(reviewed_figures),
            "dropped_figures": list(dropped_figures),
            "selected_tables": list(reviewed_tables),
            "dropped_tables": list(dropped_tables),
            "needs_figure": needs_figure,
            "needs_table": needs_table,
            "figure_scores": figure_scores[: min(len(figure_scores), 8)],
            "table_scores": table_scores[: min(len(table_scores), 8)],
        }
        return bundle

    def _build_fallback_chapter_content(
        self,
        *,
        chapter_title: str,
        chapter_role: str,
        chapter_bundle: Dict[str, Any],
    ) -> str:
        notes_content = chapter_bundle.get("notes_content") or []
        max_items = self._parse_positive_int_env("REPORT_FALLBACK_MAX_EVIDENCE_ITEMS") or 6
        max_paper_items = self._parse_positive_int_env("REPORT_FALLBACK_MAX_PAPER_ITEMS") or 2
        role_intro = {
            "background": "The structured model response was unavailable, so this fallback chapter summarizes the grounded context evidence directly.",
            "methods": "The structured model response was unavailable, so this fallback chapter summarizes the grounded methodological evidence directly.",
            "results": "The structured model response was unavailable, so this fallback chapter summarizes the strongest grounded findings directly.",
            "conclusion": "The structured model response was unavailable, so this fallback chapter conservatively synthesizes grounded evidence directly.",
        }.get(
            chapter_role,
            "The structured model response was unavailable, so this fallback chapter summarizes the available grounded evidence directly.",
        )
        evidence_lines: List[str] = []
        paper_lines: List[str] = []
        for note in notes_content:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get("note_id", "")).strip()
            if not note_id:
                continue
            summary = str(
                note.get("summary")
                or note.get("claim")
                or note.get("supports")
                or note.get("title")
                or ""
            ).strip()
            summary = " ".join(summary.split()).strip()
            if len(summary) > 260:
                summary = summary[:257].rstrip() + "..."
            if not summary:
                continue
            if summary[-1] not in ".!?":
                summary += "."
            line = f"- {summary} [Card {note_id}]"
            if self._select_public_paper_source(note):
                if len(paper_lines) < max_paper_items:
                    paper_lines.append(line)
            elif len(evidence_lines) < max_items:
                evidence_lines.append(line)
            if len(evidence_lines) >= max_items and len(paper_lines) >= max_paper_items:
                break

        lines: List[str] = [f"### {chapter_title}", "", role_intro, ""]
        if evidence_lines:
            lines.append("Grounded findings:")
            lines.extend(evidence_lines)
            lines.append("")
        if paper_lines:
            lines.append("Literature context:")
            lines.extend(paper_lines)
            lines.append("")
        if not evidence_lines and not paper_lines:
            lines.append("Evidence was available, but no concise fallback summary could be assembled.")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def _draft_report_chapter_candidate(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter_bundle: Dict[str, Any],
        style_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        chapter_start = time.perf_counter()
        profile = style_profile or self._get_report_style_profile()
        language = str(profile.get("language", "en")).strip().lower()
        citation_policy = str(profile.get("citation_policy", "mixed")).strip().lower()
        claim_rigor = str(profile.get("claim_rigor", "moderate_conservative")).strip().lower()
        chapter_target = str(profile.get("chapter_target_paragraphs", "2-4")).strip()

        chapter_id = int(chapter_bundle.get("chapter_id") or 0)
        chapter_title = str(chapter_bundle.get("chapter_title", "")).strip() or f"Chapter {chapter_id or 1}"
        chapter_role = str(chapter_bundle.get("chapter_role", "")).strip() or self._infer_chapter_role(chapter_title)
        selected_evidence = self._uniq_str_list(chapter_bundle.get("selected_evidence") or [])
        selected_method_paper_ids = self._uniq_str_list(chapter_bundle.get("selected_method_paper_ids") or [])
        selected_supporting_paper_ids = self._uniq_str_list(chapter_bundle.get("selected_supporting_paper_ids") or [])
        local_evidence_count = int(chapter_bundle.get("local_evidence_count") or 0)
        paper_evidence_count = int(chapter_bundle.get("paper_evidence_count") or 0)
        supporting_paper_count = int(chapter_bundle.get("supporting_paper_count") or len(selected_supporting_paper_ids))
        source_urls = self._uniq_str_list(chapter_bundle.get("source_urls") or [])
        figure_candidates = self._uniq_str_list(chapter_bundle.get("figure_candidates") or [])
        table_candidates = self._uniq_str_list(chapter_bundle.get("table_candidates") or [])

        notes_payload = json.dumps(
            chapter_bundle.get("notes_content") or [],
            ensure_ascii=False,
            indent=2,
        )
        notes_payload = self._trim_text(notes_payload, max_chars=160000)
        figure_candidates_text = (
            "\n".join(f"- {x}" for x in figure_candidates[:12])
            if figure_candidates
            else "(No explicit figure candidates provided)"
        )
        table_candidates_text = (
            "\n".join(f"- {x}" for x in table_candidates[:12])
            if table_candidates
            else "(No explicit table candidates provided)"
        )
        glossary_lines = self._extract_glossary_lines_from_notes(
            chapter_bundle.get("notes_content") or []
        )
        glossary_text = "\n".join(glossary_lines) if glossary_lines else "(No explicit glossary definitions provided)"
        goals_text = "\n".join(f"- {item}" for item in (chapter_bundle.get("chapter_goals") or []))
        if not goals_text:
            goals_text = "- Summarize key evidence and conclusions for this chapter."

        judge_enabled = self._read_bool_env("REPORT_JUDGE_ENABLED", default=True)
        max_rewrite_rounds = parse_report_round_limit(
            os.getenv("REPORT_JUDGE_MAX_REWRITE_ROUNDS"),
            default=4,
            maximum=5,
        )

        language_rule = {
            "en": "Write in English only.",
            "zh": "Write in Chinese with formal academic tone.",
            "bilingual": "Write in bilingual format (Chinese first, then English translation).",
        }.get(language, "Write in English only.")
        citation_rule = {
            "strict": "Every numeric statement (core and narrative) must include sentence-level [Card <note_id>] citation.",
            "paragraph": "Numeric statements may use paragraph-level citation, but core metrics still prefer sentence-level citation.",
            "mixed": "Core numeric statements MUST include sentence-level [Card <note_id>] citation; narrative numeric statements may use paragraph-level citation.",
        }.get(
            citation_policy,
            "Core numeric statements MUST include sentence-level [Card <note_id>] citation; narrative numeric statements may use paragraph-level citation.",
        )
        rigor_rule = {
            "strict_conservative": "Use highly conservative claims; avoid causal language and avoid significance wording unless p-values/CI are explicitly in evidence.",
            "moderate_conservative": "Use conservative claims (suggests/indicates); avoid causal language and avoid unsupported significance wording.",
            "open": "Use normal scientific phrasing but remain evidence-grounded.",
        }.get(
            claim_rigor,
            "Use conservative claims (suggests/indicates); avoid causal language and avoid unsupported significance wording.",
        )
        background_numeric_policy = str(profile.get("background_numeric_policy", "forbid")).strip().lower()
        results_numeric_policy = str(profile.get("results_numeric_policy", "require")).strip().lower()
        role_rule = ""
        if chapter_role == "background":
            role_rule = (
                "Chapter role constraint (Background): Describe context, objective, and terminology only. "
                "Do NOT report quantitative outcomes, metric comparisons, or performance conclusions here."
            )
        elif chapter_role == "methods":
            role_rule = (
                "Chapter role constraint (Methods): Describe pipeline, preprocessing, and algorithm settings only. "
                "Do NOT report concrete metric outcome values here; those belong in Quantitative Results."
            )
        elif chapter_role == "results":
            role_rule = (
                "Chapter role constraint (Results): Concentrate quantitative outcomes and comparisons in this chapter. "
                "Core metric statements must be explicit and evidence-cited."
            )
        elif chapter_role == "conclusion":
            role_rule = (
                "Chapter role constraint (Conclusion): Provide concise synthesis and limitations only; "
                "keep local experimental findings as the primary basis, and cite external papers only when they are directionally consistent with those results as supporting context. "
                "Do not introduce new methods/results not already grounded in evidence, and do not let literature replace local evidence."
            )
        else:
            role_rule = (
                "Chapter role constraint: Keep this chapter complementary to Methods and Quantitative Results; "
                "avoid duplicating long metric paragraphs."
            )

        prompt = f"""You are writing one chapter of a scientific Experimental Results section.

Global task:
- Title: {task_title}
- Description: {task_description}

Current chapter:
- Chapter ID: {chapter_id}
- Title: {chapter_title}
- Local evidence cards selected: {local_evidence_count}
- Supporting paper cards selected: {paper_evidence_count}
- Selected method paper note IDs: {", ".join(selected_method_paper_ids) if selected_method_paper_ids else "(none)"}
- Selected supporting paper note IDs: {", ".join(selected_supporting_paper_ids) if selected_supporting_paper_ids else "(none)"}
- Goals:
{goals_text}

Allowed evidence (full cards JSON):
{notes_payload}

Available figure candidates:
{figure_candidates_text}

Available table candidates:
{table_candidates_text}

Canonical glossary definitions:
{glossary_text}

Return STRICT JSON only:
{{
  "content_markdown": "chapter content in markdown (without top-level # title)",
  "reranked_evidence": ["note_id_1", "note_id_2"],
  "cited_urls": ["https://..."]
}}

Rules:
1. Use only the provided evidence.
2. Citation policy: {citation_rule}
3. Prefer `card:metric` evidence for quantitative values whenever available.
4. Mention figure/artifact names exactly as provided in evidence.
5. If evidence is missing for a claim, explicitly state that limitation.
6. Do NOT invent acronym expansions without explicit evidence definitions.
7. Do NOT repeat the chapter title as a markdown heading in content_markdown.
8. If evidence contains conflicting numeric values, report them separately with citations.
9. {language_rule}
10. Academic style target: journal-style writing, {rigor_rule}
11. Length target: approximately {chapter_target} paragraphs.
12. If figure paths are included, they may be rendered below this chapter.
13. If CSV/TSV paths are included, preview tables may be rendered below this chapter.
14. {role_rule}
15. Keep local experimental evidence primary in every chapter. External papers may support interpretation or method provenance, but may not replace local findings or local quantitative conclusions.
16. If selected method paper note IDs are provided for a Background or Methods chapter, explicitly cite those method papers for provenance, prioritizing the foundational/original method papers before downstream variants.
17. If selected supporting paper note IDs are provided, use them only as supporting citations that are directionally consistent with the local findings or chapter goals. Prefer 1-2 directly relevant supporting papers over many generic literature mentions.
"""

        parsed: Dict[str, Any] = {}
        generation_contract: Dict[str, Any] = {
            "schema": "report_chapter.generation.v1",
            "status": "not_run",
            "parse_error": None,
        }
        raw_response = ""
        generation_seconds = 0.0
        try:
            generation_start = time.perf_counter()
            raw_response = self.llm_service.chat(
                prompt=prompt,
                temperature=0.2,
                timeout=self._report_chapter_draft_timeout_seconds(),
            )
            generation_seconds = time.perf_counter() - generation_start
            contract_parse = parse_json_contract(
                raw_text=raw_response,
                schema_name="report_chapter.generation.v1",
                model_cls=ReportChapterDraftContract,
            )
            generation_contract = contract_parse.as_meta()
            if contract_parse.ok:
                parsed = contract_parse.model.model_dump()
        except Exception as e:
            logger.warning(f"Report chapter generation failed for chapter {chapter_id}: {e}")
            generation_contract = {
                "schema": "report_chapter.generation.v1",
                "status": "llm_error",
                "parse_error": str(e),
            }

        content_markdown = ""
        reranked_evidence: List[str] = []
        cited_urls: List[str] = []
        if parsed:
            content_markdown = str(
                parsed.get("content_markdown")
                or parsed.get("content")
                or ""
            ).strip()
            reranked_evidence = self._uniq_str_list(parsed.get("reranked_evidence") or [])
            cited_urls = self._uniq_str_list(parsed.get("cited_urls") or [])

        if not content_markdown:
            content_markdown = str(raw_response or "").strip()
        if not content_markdown:
            content_markdown = self._build_fallback_chapter_content(
                chapter_title=chapter_title,
                chapter_role=chapter_role,
                chapter_bundle=chapter_bundle,
            )

        return {
            "chapter_start": chapter_start,
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": chapter_role,
            "content_markdown": content_markdown,
            "initial_draft_markdown": str(content_markdown or "").strip(),
            "selected_evidence": list(selected_evidence),
            "selected_local_evidence": list(chapter_bundle.get("selected_local_evidence") or []),
            "selected_paper_evidence": list(chapter_bundle.get("selected_paper_evidence") or []),
            "selected_method_paper_ids": list(selected_method_paper_ids),
            "selected_supporting_paper_ids": list(selected_supporting_paper_ids),
            "local_evidence_count": local_evidence_count,
            "paper_evidence_count": paper_evidence_count,
            "supporting_paper_count": supporting_paper_count,
            "source_urls": list(source_urls),
            "figure_candidates": list(figure_candidates),
            "table_candidates": list(table_candidates),
            "reranked_evidence": list(reranked_evidence),
            "cited_urls": list(cited_urls),
            "generation_contract": generation_contract,
            "generation_seconds": generation_seconds,
            "judge_enabled": bool(judge_enabled),
            "max_rewrite_rounds": int(max_rewrite_rounds),
            "background_numeric_policy": background_numeric_policy,
            "results_numeric_policy": results_numeric_policy,
            "style_profile": dict(profile or {}),
        }

    def _finalize_report_chapter_candidate(
        self,
        *,
        task_title: str,
        task_description: str,
        chapter_bundle: Dict[str, Any],
        draft_candidate: Dict[str, Any],
        style_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        finalize_started = time.perf_counter()
        profile = style_profile or draft_candidate.get("style_profile") or self._get_report_style_profile()
        chapter_start = float(draft_candidate.get("chapter_start") or time.perf_counter())
        chapter_id = int(draft_candidate.get("chapter_id") or chapter_bundle.get("chapter_id") or 0)
        chapter_title = str(draft_candidate.get("chapter_title") or chapter_bundle.get("chapter_title") or "").strip() or f"Chapter {chapter_id or 1}"
        chapter_role = str(draft_candidate.get("chapter_role") or chapter_bundle.get("chapter_role") or "").strip() or self._infer_chapter_role(chapter_title)
        self._report_debug(
            "ChapterFinalize start "
            f"chapter={chapter_id} role={chapter_role} "
            f"title={chapter_title!r}"
        )
        selected_evidence = self._uniq_str_list(
            draft_candidate.get("selected_evidence") or chapter_bundle.get("selected_evidence") or []
        )
        selected_method_paper_ids = self._uniq_str_list(
            draft_candidate.get("selected_method_paper_ids") or chapter_bundle.get("selected_method_paper_ids") or []
        )
        selected_supporting_paper_ids = self._uniq_str_list(
            draft_candidate.get("selected_supporting_paper_ids") or chapter_bundle.get("selected_supporting_paper_ids") or []
        )
        local_evidence_count = int(
            draft_candidate.get("local_evidence_count")
            or chapter_bundle.get("local_evidence_count")
            or 0
        )
        paper_evidence_count = int(
            draft_candidate.get("paper_evidence_count")
            or chapter_bundle.get("paper_evidence_count")
            or 0
        )
        supporting_paper_count = int(
            draft_candidate.get("supporting_paper_count")
            or chapter_bundle.get("supporting_paper_count")
            or len(selected_supporting_paper_ids)
        )
        source_urls = self._uniq_str_list(
            draft_candidate.get("source_urls") or chapter_bundle.get("source_urls") or []
        )
        figure_candidates = self._uniq_str_list(
            draft_candidate.get("figure_candidates") or chapter_bundle.get("figure_candidates") or []
        )
        table_candidates = self._uniq_str_list(
            draft_candidate.get("table_candidates") or chapter_bundle.get("table_candidates") or []
        )
        reranked_evidence = self._uniq_str_list(draft_candidate.get("reranked_evidence") or [])
        cited_urls = self._uniq_str_list(draft_candidate.get("cited_urls") or [])
        generation_contract = dict(draft_candidate.get("generation_contract") or {})
        generation_seconds = float(draft_candidate.get("generation_seconds") or 0.0)
        judge_enabled = bool(draft_candidate.get("judge_enabled", self._read_bool_env("REPORT_JUDGE_ENABLED", default=True)))
        max_rewrite_rounds = max(0, min(int(draft_candidate.get("max_rewrite_rounds") or 0), 5))
        claim_rigor = str(profile.get("claim_rigor", "moderate_conservative")).strip().lower()
        language = str(profile.get("language", "en")).strip().lower()
        citation_policy = str(profile.get("citation_policy", "mixed")).strip().lower()
        background_numeric_policy = str(
            draft_candidate.get("background_numeric_policy") or profile.get("background_numeric_policy", "forbid")
        ).strip().lower()
        results_numeric_policy = str(
            draft_candidate.get("results_numeric_policy") or profile.get("results_numeric_policy", "require")
        ).strip().lower()
        content_markdown = str(draft_candidate.get("content_markdown") or "").strip()
        initial_draft_markdown = str(draft_candidate.get("initial_draft_markdown") or content_markdown or "").strip()

        judge_seconds_total = 0.0
        rewrite_seconds_total = 0.0
        rewrite_rounds = 0
        judge_rounds: List[Dict[str, Any]] = []
        final_processed = ""
        final_numeric_claim_count = 0
        final_citation_audit: Dict[str, Any] = {}
        final_policy_violations: List[Dict[str, Any]] = []
        final_section_figures: List[str] = []
        final_section_tables: List[str] = []
        final_judge_result: Dict[str, Any] = {
            "pass": True,
            "judge_status": "disabled",
            "critical_issues": [],
            "rewrite_suggestions": [],
            "contract": {
                "schema": "report_judge.chapter.v1",
                "status": "disabled",
                "parse_error": None,
            },
        }
        rewrite_history: List[Dict[str, Any]] = []
        chapter_notes_map = self._chapter_notes_map(chapter_bundle.get("notes_content") or [])
        self._report_debug(
            "ChapterFinalize prepared "
            f"chapter={chapter_id} judge_enabled={judge_enabled} "
            f"max_rewrite_rounds={max_rewrite_rounds} "
            f"selected_evidence={len(selected_evidence)} notes={len(chapter_notes_map)}"
        )
        selected_method_paper_ids = self._uniq_str_list(
            draft_candidate.get("selected_method_paper_ids") or chapter_bundle.get("selected_method_paper_ids") or []
        )
        selected_supporting_paper_ids = self._uniq_str_list(
            draft_candidate.get("selected_supporting_paper_ids") or chapter_bundle.get("selected_supporting_paper_ids") or []
        )

        while True:
            processed = self._strip_duplicate_leading_heading(
                content_markdown=content_markdown,
                chapter_title=chapter_title,
            )
            min_heading_level = self._parse_positive_int_env(
                "REPORT_CHAPTER_MIN_HEADING_LEVEL"
            ) or 3
            processed = self._normalize_chapter_heading_levels(
                processed,
                min_level=min_heading_level,
            )
            processed = self._normalize_numeric_method_paper_citations(
                text=processed,
                chapter_role=chapter_role,
                selected_method_paper_ids=selected_method_paper_ids,
                notes_map=chapter_notes_map,
            )
            normalize_citations = getattr(self, "_normalize_raw_paper_card_citations", None)
            if callable(normalize_citations):
                processed = normalize_citations(
                    text=processed,
                    notes_map=chapter_notes_map,
                )

            role_policy_violations: List[Dict[str, Any]] = []
            numeric_claim_count = 0
            if chapter_role == "background":
                processed, role_policy_violations, numeric_claim_count = self._enforce_background_content_policy(
                    content_markdown=processed,
                    background_numeric_policy=background_numeric_policy,
                )
            else:
                core_claims_tmp, narrative_claims_tmp = self._classify_numeric_claims(
                    content_markdown=processed,
                )
                numeric_claim_count = len(core_claims_tmp) + len(narrative_claims_tmp)
                if (
                    chapter_role == "results"
                    and results_numeric_policy == "require"
                    and numeric_claim_count == 0
                ):
                    role_policy_violations.append(
                        {
                            "type": "results_numeric_missing",
                            "message": "Quantitative Results chapter has no detected numeric claim.",
                        }
                    )

            processed, rhetoric_violations = self._apply_academic_rhetoric_guardrails(
                content_markdown=processed,
                claim_rigor=claim_rigor,
                language=language,
            )
            citation_audit = self._audit_chapter_citation_policy(
                content_markdown=processed,
                selected_evidence_ids=selected_evidence,
                citation_policy=citation_policy,
            )
            cited_card_positions = self._extract_cited_card_positions(processed)
            policy_violations: List[Dict[str, Any]] = []
            policy_violations.extend(role_policy_violations)
            policy_violations.extend(list(citation_audit.get("violations") or []))
            policy_violations.extend(list(rhetoric_violations or []))
            if (
                selected_method_paper_ids
                and chapter_role in {"background", "methods"}
            ):
                missing_method_ids = [
                    note_id for note_id in selected_method_paper_ids if note_id not in cited_card_positions
                ]
                if missing_method_ids:
                    policy_violations.append(
                        {
                            "type": "method_paper_citation_incomplete",
                            "message": (
                                "Selected method paper evidence was only partially cited. Keep local results primary, "
                                "but cite the selected foundational method papers as provenance in Background/Methods."
                            ),
                            "missing_method_paper_ids": missing_method_ids,
                        }
                    )
            elif (
                selected_method_paper_ids
                and chapter_role != "results"
                and not any(note_id in cited_card_positions for note_id in selected_method_paper_ids)
            ):
                policy_violations.append(
                    {
                        "type": "method_paper_citation_missing",
                        "message": (
                            "Selected method paper evidence was not cited. Keep local results primary, "
                            "but cite at least one method paper as supporting provenance or literature context."
                        ),
                    }
                )
            max_section_figures = self._parse_positive_int_env("REPORT_SECTION_MAX_FIGURES") or 5
            strict_figure_reference = self._read_bool_env(
                "REPORT_SECTION_FIGURE_STRICT", default=True
            )
            section_figures = self._select_referenced_section_figures(
                content_markdown=processed,
                notes_content=chapter_bundle.get("notes_content") or [],
                max_figures=max_section_figures,
                strict_mode=strict_figure_reference,
            )
            usage_mode = str(os.getenv("REPORT_FIGURE_USAGE_MODE", "strict") or "strict").strip().lower()
            if usage_mode == "prefer_all":
                if not section_figures and figure_candidates:
                    section_figures = figure_candidates[: max(1, min(2, max_section_figures))]

            max_section_tables = self._parse_positive_int_env("REPORT_SECTION_MAX_TABLES") or 2
            strict_table_reference = self._read_bool_env(
                "REPORT_SECTION_TABLE_STRICT", default=True
            )
            section_tables = self._select_referenced_section_tables(
                content_markdown=processed,
                notes_content=chapter_bundle.get("notes_content") or [],
                max_tables=max_section_tables,
                strict_mode=strict_table_reference,
            )
            table_usage_mode = str(
                os.getenv("REPORT_TABLE_USAGE_MODE", "strict") or "strict"
            ).strip().lower()
            if table_usage_mode == "prefer_all":
                if not section_tables and table_candidates:
                    section_tables = table_candidates[: max(1, min(2, max_section_tables))]

            final_processed = processed
            final_numeric_claim_count = numeric_claim_count
            final_citation_audit = citation_audit
            final_policy_violations = policy_violations
            final_section_figures = list(section_figures)
            final_section_tables = list(section_tables)

            if not judge_enabled:
                self._report_debug(f"ChapterFinalize judge skipped chapter={chapter_id}")
                break

            judge_start = time.perf_counter()
            self._report_debug(
                "ChapterFinalize judge start "
                f"chapter={chapter_id} round={len(judge_rounds) + 1} "
                f"timeout={self._report_chapter_judge_timeout_seconds()} "
                f"content_chars={len(processed)} "
                f"violations={len(final_policy_violations)}"
            )
            chapter_judge = self.report_judge_service.judge_chapter(
                task_title=task_title,
                task_description=task_description,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                chapter_role=chapter_role,
                content_markdown=processed,
                notes_content=chapter_bundle.get("notes_content") or [],
                citation_audit=final_citation_audit,
                policy_violations=final_policy_violations,
                style_profile=profile,
                timeout_seconds=self._report_chapter_judge_timeout_seconds(),
            )
            judge_elapsed = time.perf_counter() - judge_start
            judge_seconds_total += judge_elapsed
            judge_dump = chapter_judge.model_dump(by_alias=True)
            self._report_debug(
                "ChapterFinalize judge done "
                f"chapter={chapter_id} round={len(judge_rounds) + 1} "
                f"elapsed={judge_elapsed:.2f}s "
                f"status={judge_dump.get('judge_status')} "
                f"pass={judge_dump.get('pass')} "
                f"overall={judge_dump.get('overall_score')}"
            )
            judge_rounds.append(judge_dump)
            final_judge_result = dict(judge_dump)

            if chapter_judge.pass_ or rewrite_rounds >= max_rewrite_rounds:
                break

            rewrite_prompt = self.report_judge_service.build_chapter_rewrite_prompt(
                task_title=task_title,
                task_description=task_description,
                chapter_title=chapter_title,
                chapter_role=chapter_role,
                current_content_markdown=processed,
                critical_issues=list(chapter_judge.critical_issues or []),
                rewrite_suggestions=list(chapter_judge.rewrite_suggestions or []),
                policy_violations=list(final_policy_violations or []),
            )
            rewrite_start = time.perf_counter()
            self._report_debug(
                "ChapterFinalize rewrite start "
                f"chapter={chapter_id} round={rewrite_rounds + 1} "
                f"timeout={self._report_chapter_rewrite_timeout_seconds()} "
                f"prompt_chars={len(rewrite_prompt)}"
            )
            rewrite_raw = self.llm_service.chat(
                prompt=rewrite_prompt,
                temperature=0.2,
                timeout=self._report_chapter_rewrite_timeout_seconds(),
            )
            rewrite_elapsed = time.perf_counter() - rewrite_start
            rewrite_seconds_total += rewrite_elapsed
            rewrite_rounds += 1
            self._report_debug(
                "ChapterFinalize rewrite done "
                f"chapter={chapter_id} round={rewrite_rounds} "
                f"elapsed={rewrite_elapsed:.2f}s "
                f"raw_chars={len(str(rewrite_raw or ''))}"
            )
            rewrite_contract_parse = parse_json_contract(
                raw_text=rewrite_raw,
                schema_name="report_chapter.rewrite.v1",
                model_cls=ReportChapterRewriteContract,
            )
            rewrite_contract = rewrite_contract_parse.as_meta()
            rewritten = (
                str(rewrite_contract_parse.model.content_markdown).strip()
                if rewrite_contract_parse.ok and rewrite_contract_parse.model is not None
                else str(rewrite_raw or "").strip()
            )
            rewrite_history.append(
                {
                    "round": rewrite_rounds,
                    "input_markdown": processed,
                    "output_markdown": rewritten,
                    "duration_seconds": round(rewrite_elapsed, 4),
                    "applied": bool(rewritten),
                    "contract": rewrite_contract,
                }
            )
            if not rewritten:
                break
            content_markdown = rewritten

        allowed_ids = set(selected_evidence)
        reranked_evidence = [nid for nid in reranked_evidence if nid in allowed_ids]
        if not reranked_evidence:
            reranked_evidence = list(selected_evidence)

        cited_urls = [url for url in cited_urls if url]
        if not cited_urls:
            cited_urls = list(source_urls)

        if judge_enabled and not judge_rounds:
            final_judge_result = {
                "pass": False,
                "judge_status": "llm_error",
                "critical_issues": ["Judge did not produce any result."],
                "rewrite_suggestions": [],
                "contract": {
                    "schema": "report_judge.chapter.v1",
                    "status": "llm_error",
                    "parse_error": "missing_judge_rounds",
                },
            }
        chapter_total_seconds = round(time.perf_counter() - chapter_start, 4)
        self._report_debug(
            "ChapterFinalize done "
            f"chapter={chapter_id} elapsed={time.perf_counter() - finalize_started:.2f}s "
            f"judge_rounds={len(judge_rounds)} rewrite_rounds={rewrite_rounds}"
        )
        timing_payload = {
            "generation_seconds": round(generation_seconds, 4),
            "judge_seconds": round(judge_seconds_total, 4),
            "rewrite_seconds": round(rewrite_seconds_total, 4),
            "rewrite_rounds": rewrite_rounds,
            "total_seconds": chapter_total_seconds,
        }
        timing_v1 = {
            "schema_version": "timing.v1",
            "unit": "seconds",
            "chapter_id": chapter_id,
            "phases": {
                "generation": timing_payload["generation_seconds"],
                "judge": timing_payload["judge_seconds"],
                "rewrite": timing_payload["rewrite_seconds"],
                "total": timing_payload["total_seconds"],
            },
            "counts": {
                "judge_rounds": len(judge_rounds),
                "rewrite_rounds": rewrite_rounds,
            },
        }

        return {
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_role": chapter_role,
            "draft_markdown": initial_draft_markdown,
            "content_markdown": final_processed,
            "candidate_evidence": self._uniq_str_list(chapter_bundle.get("candidate_evidence") or []),
            "selected_evidence": list(selected_evidence),
            "selected_local_evidence": list(chapter_bundle.get("selected_local_evidence") or []),
            "selected_paper_evidence": list(chapter_bundle.get("selected_paper_evidence") or []),
            "reranked_evidence": reranked_evidence,
            "selected_method_paper_ids": list(selected_method_paper_ids),
            "selected_supporting_paper_ids": list(selected_supporting_paper_ids),
            "local_evidence_count": local_evidence_count,
            "paper_evidence_count": paper_evidence_count,
            "supporting_paper_count": supporting_paper_count,
            "method_paper_selected": bool(selected_method_paper_ids),
            "supporting_paper_selected": bool(selected_supporting_paper_ids),
            "paper_mix_summary": dict(chapter_bundle.get("paper_mix_summary") or {}),
            "cited_urls": cited_urls,
            "evidence_count": len(selected_evidence),
            "section_figures": final_section_figures,
            "section_tables": final_section_tables,
            "core_numeric_claims": list(final_citation_audit.get("core_numeric_claims") or []),
            "narrative_claims": list(final_citation_audit.get("narrative_claims") or []),
            "numeric_claim_count": final_numeric_claim_count,
            "figure_hits": list(final_section_figures),
            "table_hits": list(final_section_tables),
            "policy_violations": final_policy_violations,
            "style_profile": profile,
            "judge_result": final_judge_result,
            "judge_rounds": judge_rounds,
            "rewrite_history": rewrite_history,
            "contracts": {
                "generation": generation_contract,
                "rewrite_rounds": [
                    dict((row or {}).get("contract") or {})
                    for row in rewrite_history
                ],
                "judge_final": (
                    dict(final_judge_result.get("contract") or {})
                    if isinstance(final_judge_result, dict)
                    else {}
                ),
            },
            "judge_passed": bool(final_judge_result.get("pass", True)),
            "timing": timing_payload,
            "timing_v1": timing_v1,
        }

    def _assemble_report_draft(
        self,
        *,
        report_title: str,
        chapter_outputs: List[Dict[str, Any]],
        reproducibility_section: Optional[str] = None,
    ) -> Tuple[str, List[str], List[str], Dict[str, Any]]:
        ordered = sorted(
            chapter_outputs,
            key=lambda item: int(item.get("chapter_id") or 0),
        )
        lines: List[str] = [f"# {report_title}", ""]
        all_generated_figures = self._list_generated_result_figures(max_figures=120)

        all_urls: List[str] = []
        seen_urls: Set[str] = set()
        used_figure_paths: List[str] = []
        used_figure_seen: Set[str] = set()
        used_table_paths: List[str] = []
        used_table_seen: Set[str] = set()

        for chapter in ordered:
            title = str(chapter.get("chapter_title", "")).strip() or "Untitled Chapter"
            content = str(chapter.get("content_markdown", "")).strip()
            chapter_figure_paths = self._dedupe_display_figure_paths(
                list(chapter.get("section_figures") or [])
            )
            if not chapter_figure_paths and self._read_bool_env("REPORT_INFER_SECTION_FIGURES", default=False):
                available_for_inference = [
                    path
                    for path in all_generated_figures
                    if self._figure_display_identity(path) not in used_figure_seen
                ]
                chapter_figure_paths = self._infer_section_figures_from_content(
                    content_markdown=content,
                    available_paths=available_for_inference,
                    max_figures=max(1, min(3, self._parse_positive_int_env("REPORT_SECTION_MAX_FIGURES") or 5)),
                )
                chapter_figure_paths = self._dedupe_display_figure_paths(chapter_figure_paths)
            rendered_content = self._append_section_figure_gallery(
                content_markdown=content or "_No content generated._",
                figure_paths=chapter_figure_paths,
            )
            rendered_content = self._append_section_table_previews(
                content_markdown=rendered_content,
                table_paths=list(chapter.get("section_tables") or []),
            )
            lines.append(f"## {title}")
            lines.append("")
            lines.append(rendered_content)
            lines.append("")
            for url in chapter.get("cited_urls") or []:
                text = str(url or "").strip()
                if text and text not in seen_urls:
                    seen_urls.add(text)
                    all_urls.append(text)
            hidden_children = [
                self._normalize_path_text(str(item or ""))
                for item in (chapter.get("composite_children") or [])
                if self._normalize_path_text(str(item or ""))
            ]
            for figure_path in chapter_figure_paths + hidden_children:
                norm = self._normalize_path_text(str(figure_path or ""))
                if not norm:
                    continue
                key = self._figure_display_identity(norm)
                if key in used_figure_seen:
                    continue
                used_figure_seen.add(key)
                used_figure_paths.append(norm)
            for table_path in chapter.get("section_tables") or []:
                norm = self._normalize_path_text(str(table_path or ""))
                if not norm:
                    continue
                key = norm.lower()
                if key in used_table_seen:
                    continue
                used_table_seen.add(key)
                used_table_paths.append(norm)

        repro_text = str(reproducibility_section or "").strip()
        if repro_text:
            lines.append(repro_text)
            lines.append("")

        include_appendix = self._read_bool_env("REPORT_INCLUDE_GLOBAL_FIGURE_APPENDIX", default=False)
        total_figures_cap = self._parse_positive_int_env("REPORT_TOTAL_MAX_FIGURES") or 12
        appendix_figures: List[str] = []
        if include_appendix:
            figure_score_map = self._collect_report_figure_semantic_scores(ordered)
            all_generated_figures = self._list_generated_result_figures(max_figures=max(total_figures_cap * 4, 120))
            used_set = {
                self._figure_display_identity(x)
                for x in used_figure_paths
                if self._figure_display_identity(x)
            }
            appendix_min_score = self._report_appendix_min_semantic_score()
            unused_figures = [
                x
                for x in all_generated_figures
                if self._figure_display_identity(x) not in used_set
                and float(figure_score_map.get(x.lower(), 0.0)) >= appendix_min_score
            ]
            unused_figures = self._dedupe_display_figure_paths(unused_figures)
            appendix_figures = unused_figures[:total_figures_cap]
            if appendix_figures:
                lines.extend(self._render_global_figure_appendix(appendix_figures))

        if all_urls:
            lines.append("## References")
            lines.append("")
            for idx, url in enumerate(all_urls, start=1):
                lines.append(f"{idx}. {url}")
            lines.append("")

        figure_usage = {
            "used_in_chapters": used_figure_paths,
            "used_table_previews": used_table_paths,
            "unused_appended": appendix_figures,
            "total_generated_figures": len(all_generated_figures),
        }
        return "\n".join(lines).strip() + "\n", all_urls, appendix_figures, figure_usage

    @staticmethod
    def _prettify_figure_label(path_text: str) -> str:
        stem = Path(str(path_text or "")).stem
        text = re.sub(r"[_\-]+", " ", stem).strip()
        text = re.sub(r"\s+", " ", text)
        return text.title() if text else "Figure"

    @staticmethod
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

    def _figure_display_identity(self, path_text: str) -> str:
        normalized = self._normalize_path_text(str(path_text or ""))
        if not normalized:
            return ""
        return self._figure_identity_key(normalized)

    def _dedupe_display_figure_paths(self, figure_paths: List[str]) -> List[str]:
        deduped: List[str] = []
        best_by_identity: Dict[str, Tuple[int, str]] = {}
        for raw_path in figure_paths or []:
            normalized = self._normalize_path_text(str(raw_path or ""))
            if not normalized or not self._is_figure_like_path(normalized):
                continue
            identity = self._figure_display_identity(normalized)
            if not identity:
                continue
            priority = self._figure_format_priority(normalized)
            existing = best_by_identity.get(identity)
            if existing is None:
                best_by_identity[identity] = (priority, normalized)
                deduped.append(normalized)
                continue
            existing_priority, existing_path = existing
            if priority < existing_priority:
                best_by_identity[identity] = (priority, normalized)
                deduped = [normalized if item == existing_path else item for item in deduped]
        return self._uniq_str_list(deduped)

    @staticmethod
    def _read_fraction_env(name: str, default: float) -> float:
        raw = str(os.getenv(name, str(default)) or "").strip()
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = default
        return max(0.0, min(1.0, value))

    def _report_appendix_min_semantic_score(self) -> float:
        default = self._read_fraction_env("REPORT_FIGURE_MIN_SEMANTIC_SCORE", 0.7)
        return self._read_fraction_env("REPORT_APPENDIX_MIN_SEMANTIC_SCORE", default)

    def _collect_report_figure_semantic_scores(
        self,
        chapter_outputs: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for chapter in chapter_outputs or []:
            retrieval_trace = (
                chapter.get("figure_retrieval_trace")
                if isinstance(chapter.get("figure_retrieval_trace"), dict)
                else {}
            )
            for row in list(retrieval_trace.get("selected") or []) + list(retrieval_trace.get("candidates") or []):
                if not isinstance(row, dict):
                    continue
                normalized = self._normalize_path_text(
                    str(row.get("relative_path") or row.get("path") or "")
                )
                if not normalized:
                    continue
                try:
                    score = float(row.get("adjusted_score") or row.get("score") or 0.0)
                except (TypeError, ValueError):
                    score = 0.0
                key = normalized.lower()
                previous = scores.get(key)
                if previous is None or score > previous:
                    scores[key] = score
        return scores

    def _infer_section_figures_from_content(
        self,
        *,
        content_markdown: str,
        available_paths: List[str],
        max_figures: int,
    ) -> List[str]:
        content_lower = str(content_markdown or "").lower()
        ranked: List[Tuple[int, str]] = []
        stopwords = {"results", "result", "figure", "plot", "image", "chart", "output"}

        for raw_path in available_paths or []:
            norm = self._normalize_path_text(str(raw_path or ""))
            if not norm:
                continue
            basename = Path(norm).name.lower()
            stem = Path(norm).stem.lower()
            exact_pos = self._first_occurrence(content_lower, norm, basename, stem)
            if exact_pos is not None:
                ranked.append((exact_pos, norm))
                continue

            tokens = [
                token
                for token in re.split(r"[_\-\s]+", stem)
                if len(token) >= 3 and token not in stopwords
            ]
            token_hits = sum(1 for token in tokens if token in content_lower)
            if token_hits <= 0:
                continue
            ranked.append((10**9 - token_hits * 1000, norm))

        ranked.sort(key=lambda item: (item[0], item[1].lower()))
        ordered: List[str] = []
        seen: Set[str] = set()
        for _, path in ranked:
            key = path.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(path)
            if len(ordered) >= max_figures:
                break
        return ordered

    def _summarize_report_audits(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        citation_audit_chapters: List[Dict[str, Any]] = []
        rhetoric_audit_chapters: List[Dict[str, Any]] = []
        citation_totals = {
            "core_total": 0,
            "core_cited": 0,
            "narrative_total": 0,
            "narrative_cited": 0,
            "total_violations": 0,
        }
        rhetoric_totals = {
            "total_violations": 0,
            "softened_count": 0,
            "unsupported_significance_count": 0,
            "non_english_detected_count": 0,
        }

        for chapter in chapter_outputs:
            chapter_id = int(chapter.get("chapter_id") or 0)
            core_numeric_claims = list(chapter.get("core_numeric_claims") or [])
            narrative_claims = list(chapter.get("narrative_claims") or [])
            policy_violations = list(chapter.get("policy_violations") or [])
            citation_violations = [
                item
                for item in policy_violations
                if str(item.get("type", "")).strip().startswith("missing_")
            ]
            rhetoric_violations = [
                item
                for item in policy_violations
                if str(item.get("type", "")).strip()
                in {
                    "rhetoric_softened",
                    "unsupported_significance_claim",
                    "non_english_output_detected",
                }
            ]
            chapter_citation_core_cited = sum(
                1 for row in core_numeric_claims if bool(row.get("has_sentence_citation"))
            )
            chapter_citation_narrative_cited = sum(
                1
                for row in narrative_claims
                if bool(row.get("has_sentence_citation")) or bool(row.get("has_paragraph_citation"))
            )

            citation_audit_chapters.append(
                {
                    "chapter_id": chapter_id,
                    "chapter_title": chapter.get("chapter_title"),
                    "core_total": len(core_numeric_claims),
                    "core_cited": chapter_citation_core_cited,
                    "narrative_total": len(narrative_claims),
                    "narrative_cited": chapter_citation_narrative_cited,
                    "violations": citation_violations,
                }
            )
            rhetoric_audit_chapters.append(
                {
                    "chapter_id": chapter_id,
                    "chapter_title": chapter.get("chapter_title"),
                    "violations": rhetoric_violations,
                }
            )

            citation_totals["core_total"] += len(core_numeric_claims)
            citation_totals["core_cited"] += chapter_citation_core_cited
            citation_totals["narrative_total"] += len(narrative_claims)
            citation_totals["narrative_cited"] += chapter_citation_narrative_cited
            citation_totals["total_violations"] += len(citation_violations)
            rhetoric_totals["total_violations"] += len(rhetoric_violations)
            rhetoric_totals["softened_count"] += sum(
                1 for row in rhetoric_violations if str(row.get("type", "")) == "rhetoric_softened"
            )
            rhetoric_totals["unsupported_significance_count"] += sum(
                1
                for row in rhetoric_violations
                if str(row.get("type", "")) == "unsupported_significance_claim"
            )
            rhetoric_totals["non_english_detected_count"] += sum(
                1
                for row in rhetoric_violations
                if str(row.get("type", "")) == "non_english_output_detected"
            )

        return {
            "citation_by_chapter": citation_audit_chapters,
            "rhetoric_by_chapter": rhetoric_audit_chapters,
            "citation_totals": citation_totals,
            "rhetoric_totals": rhetoric_totals,
        }

    def _build_layered_judge_scores(self, dimension_scores: Dict[str, Any]) -> Dict[str, float]:
        faithfulness = self._to_float((dimension_scores or {}).get("faithfulness"), 0.0)
        citation_integrity = self._to_float((dimension_scores or {}).get("citation_integrity"), 0.0)
        readability = self._to_float((dimension_scores or {}).get("readability"), 0.0)
        structure_completeness = self._to_float(
            (dimension_scores or {}).get("structure_completeness"), 0.0
        )

        # Primary tier focuses on factuality and citation trustworthiness.
        primary_mean = (faithfulness + citation_integrity) / 2.0
        primary_floor = min(faithfulness, citation_integrity)
        primary_score = round((0.7 * primary_floor) + (0.3 * primary_mean), 2)

        # Secondary tier captures communication quality.
        secondary_score = round((readability + structure_completeness) / 2.0, 2)

        # Hierarchical score privileges primary tier over secondary tier.
        hierarchical_score = round((0.75 * primary_score) + (0.25 * secondary_score), 2)
        return {
            "primary_score": primary_score,
            "secondary_score": secondary_score,
            "hierarchical_score": hierarchical_score,
        }

    def _build_report_judge_summary(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
        global_judge: Optional[Dict[str, Any]],
        judge_enabled: bool,
        citation_totals: Dict[str, Any],
        rhetoric_totals: Dict[str, Any],
    ) -> Dict[str, Any]:
        chapters: List[Dict[str, Any]] = []
        chapter_passed = 0
        chapter_primary_scores: List[float] = []
        chapter_secondary_scores: List[float] = []
        chapter_hierarchical_scores: List[float] = []
        dim_min = int(self.report_judge_service.dim_min)
        overall_min = int(self.report_judge_service.overall_min)

        ordered = sorted(
            chapter_outputs,
            key=lambda item: int(item.get("chapter_id") or 0),
        )
        for chapter in ordered:
            chapter_id = int(chapter.get("chapter_id") or 0)
            judge_result = chapter.get("judge_result")
            if not isinstance(judge_result, dict):
                judge_result = {}
            dimension_scores = judge_result.get("dimension_scores")
            if not isinstance(dimension_scores, dict):
                dimension_scores = {}
            timing = chapter.get("timing")
            if not isinstance(timing, dict):
                timing = {}
            chapter_pass = bool(
                chapter.get(
                    "judge_passed",
                    judge_result.get("pass", True if not judge_enabled else False),
                )
            )
            layered_scores = self._build_layered_judge_scores(dimension_scores)
            chapter_primary_scores.append(float(layered_scores.get("primary_score") or 0.0))
            chapter_secondary_scores.append(float(layered_scores.get("secondary_score") or 0.0))
            chapter_hierarchical_scores.append(float(layered_scores.get("hierarchical_score") or 0.0))
            layered_pass = {
                "primary_pass": bool((layered_scores.get("primary_score") or 0.0) >= dim_min),
                "hierarchical_pass": bool(
                    (layered_scores.get("hierarchical_score") or 0.0) >= overall_min
                ),
            }
            if chapter_pass:
                chapter_passed += 1
            chapters.append(
                {
                    "chapter_id": chapter_id,
                    "chapter_title": chapter.get("chapter_title"),
                    "chapter_role": chapter.get("chapter_role", "other"),
                    "judge_passed": chapter_pass,
                    "judge_status": str(
                        judge_result.get("judge_status", "disabled" if not judge_enabled else "missing")
                    ).strip(),
                    "overall_score": judge_result.get("overall_score"),
                    "dimension_scores": dimension_scores,
                    "layered_scores": layered_scores,
                    "layered_pass": layered_pass,
                    "critical_issue_count": len(judge_result.get("critical_issues") or []),
                    "rewrite_suggestion_count": len(judge_result.get("rewrite_suggestions") or []),
                    "rewrite_rounds": int(timing.get("rewrite_rounds") or 0),
                }
            )

        chapter_total = len(chapters)
        chapter_failed = max(0, chapter_total - chapter_passed)
        pass_rate = round((chapter_passed / chapter_total), 4) if chapter_total else 1.0
        global_payload = dict(global_judge or {})
        if not global_payload:
            global_payload = {
                "pass": True if not judge_enabled else False,
                "judge_status": "disabled" if not judge_enabled else "not_run",
                "overall_score": None,
                "dimension_scores": {},
                "document_level_issues": [],
                "priority_fix_order": [],
                "confidence": 0.0,
            }
        global_dimension_scores = global_payload.get("dimension_scores")
        if not isinstance(global_dimension_scores, dict):
            global_dimension_scores = {}
        global_layered_scores = self._build_layered_judge_scores(global_dimension_scores)
        global_layered_pass = {
            "primary_pass": bool((global_layered_scores.get("primary_score") or 0.0) >= dim_min),
            "hierarchical_pass": bool((global_layered_scores.get("hierarchical_score") or 0.0) >= overall_min),
        }
        global_payload["layered_scores"] = global_layered_scores
        global_payload["layered_pass"] = global_layered_pass

        chapter_primary_avg = round(sum(chapter_primary_scores) / chapter_total, 2) if chapter_total else 0.0
        chapter_secondary_avg = (
            round(sum(chapter_secondary_scores) / chapter_total, 2) if chapter_total else 0.0
        )
        chapter_hierarchical_avg = (
            round(sum(chapter_hierarchical_scores) / chapter_total, 2) if chapter_total else 0.0
        )
        chapter_primary_min = round(min(chapter_primary_scores), 2) if chapter_primary_scores else 0.0
        chapter_hierarchical_min = (
            round(min(chapter_hierarchical_scores), 2) if chapter_hierarchical_scores else 0.0
        )
        document_layered_scores = {
            "primary_score": round((0.6 * (global_layered_scores.get("primary_score") or 0.0)) + (0.4 * chapter_primary_avg), 2),
            "secondary_score": round((0.6 * (global_layered_scores.get("secondary_score") or 0.0)) + (0.4 * chapter_secondary_avg), 2),
            "hierarchical_score": round((0.6 * (global_layered_scores.get("hierarchical_score") or 0.0)) + (0.4 * chapter_hierarchical_avg), 2),
        }
        document_layered_pass = {
            "primary_pass": bool((document_layered_scores.get("primary_score") or 0.0) >= dim_min),
            "hierarchical_pass": bool((document_layered_scores.get("hierarchical_score") or 0.0) >= overall_min),
        }
        layered_aggregation = {
            "version": "judge_layered_v1",
            "weights": {
                "primary_from_dims": {
                    "faithfulness": 0.5,
                    "citation_integrity": 0.5,
                    "floor_weight": 0.7,
                    "mean_weight": 0.3,
                },
                "hierarchical": {
                    "primary": 0.75,
                    "secondary": 0.25,
                },
                "document_merge": {
                    "global": 0.6,
                    "chapter_avg": 0.4,
                },
            },
            "chapter_distribution": {
                "primary_avg": chapter_primary_avg,
                "primary_min": chapter_primary_min,
                "secondary_avg": chapter_secondary_avg,
                "hierarchical_avg": chapter_hierarchical_avg,
                "hierarchical_min": chapter_hierarchical_min,
            },
            "global_scores": global_layered_scores,
            "document_scores": document_layered_scores,
            "document_pass": document_layered_pass,
        }
        global_pass = bool(global_payload.get("pass", True if not judge_enabled else False))
        document_passed = bool(global_pass and chapter_failed == 0)
        document_passed_layered = bool(
            document_passed
            and document_layered_pass["primary_pass"]
            and document_layered_pass["hierarchical_pass"]
        )

        return {
            "enabled": judge_enabled,
            "generated_at": datetime.now().isoformat(),
            "thresholds": {
                "dimension_min": dim_min,
                "overall_min": overall_min,
            },
            "chapter_stats": {
                "total": chapter_total,
                "passed": chapter_passed,
                "failed": chapter_failed,
                "pass_rate": pass_rate,
            },
            "layered_aggregation": layered_aggregation,
            "global": global_payload,
            "document_passed": document_passed,
            "document_passed_layered": document_passed_layered,
            "citation_totals": citation_totals,
            "rhetoric_totals": rhetoric_totals,
            "chapters": chapters,
        }

    @staticmethod
    def _render_report_judge_summary_markdown(summary: Dict[str, Any]) -> str:
        def _fmt_score(value: Any) -> str:
            try:
                return f"{float(value):.1f}"
            except (TypeError, ValueError):
                return "-"

        enabled = bool(summary.get("enabled"))
        chapter_stats = summary.get("chapter_stats")
        if not isinstance(chapter_stats, dict):
            chapter_stats = {}
        global_block = summary.get("global")
        if not isinstance(global_block, dict):
            global_block = {}

        chapter_total = int(chapter_stats.get("total") or 0)
        chapter_passed = int(chapter_stats.get("passed") or 0)
        chapter_pass_rate = float(chapter_stats.get("pass_rate") or 0.0)
        lines: List[str] = [
            "# Report Judge Summary",
            "",
            f"- Enabled: {str(enabled).lower()}",
            f"- Chapter Pass: {chapter_passed}/{chapter_total} ({chapter_pass_rate * 100:.1f}%)",
            f"- Global Pass: {str(bool(global_block.get('pass', False))).lower()}",
            f"- Document Pass: {str(bool(summary.get('document_passed', False))).lower()}",
            f"- Document Pass (Layered): {str(bool(summary.get('document_passed_layered', False))).lower()}",
            "",
        ]
        layered = summary.get("layered_aggregation")
        if not isinstance(layered, dict):
            layered = {}
        chapter_distribution = layered.get("chapter_distribution")
        if not isinstance(chapter_distribution, dict):
            chapter_distribution = {}
        document_scores = layered.get("document_scores")
        if not isinstance(document_scores, dict):
            document_scores = {}
        if layered:
            lines.append("## Layered Aggregation")
            lines.append("")
            lines.append(
                f"- Chapter Primary Avg/Min: {_fmt_score(chapter_distribution.get('primary_avg'))} / {_fmt_score(chapter_distribution.get('primary_min'))}"
            )
            lines.append(
                f"- Chapter Hierarchical Avg/Min: {_fmt_score(chapter_distribution.get('hierarchical_avg'))} / {_fmt_score(chapter_distribution.get('hierarchical_min'))}"
            )
            lines.append(
                f"- Document Primary/Secondary/Hierarchical: {_fmt_score(document_scores.get('primary_score'))} / {_fmt_score(document_scores.get('secondary_score'))} / {_fmt_score(document_scores.get('hierarchical_score'))}"
            )
            lines.append("")

        rows = summary.get("chapters")
        if isinstance(rows, list) and rows:
            lines.append("## Chapter Scores")
            lines.append("")
            lines.append(
                "| ID | Title | Pass | Overall | Primary | Secondary | Hier | Faithfulness | Citation | Readability | Structure | Status |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for row in rows:
                if not isinstance(row, dict):
                    continue
                scores = row.get("dimension_scores")
                if not isinstance(scores, dict):
                    scores = {}
                layered_scores = row.get("layered_scores")
                if not isinstance(layered_scores, dict):
                    layered_scores = {}
                title = str(row.get("chapter_title") or "").replace("|", "/")
                lines.append(
                    "| {id} | {title} | {passed} | {overall} | {primary} | {secondary} | {hier} | {faith} | {cite} | {read} | {struct} | {status} |".format(
                        id=int(row.get("chapter_id") or 0),
                        title=title,
                        passed="yes" if bool(row.get("judge_passed")) else "no",
                        overall=_fmt_score(row.get("overall_score")),
                        primary=_fmt_score(layered_scores.get("primary_score")),
                        secondary=_fmt_score(layered_scores.get("secondary_score")),
                        hier=_fmt_score(layered_scores.get("hierarchical_score")),
                        faith=_fmt_score(scores.get("faithfulness")),
                        cite=_fmt_score(scores.get("citation_integrity")),
                        read=_fmt_score(scores.get("readability")),
                        struct=_fmt_score(scores.get("structure_completeness")),
                        status=str(row.get("judge_status") or "-").replace("|", "/"),
                    )
                )
            lines.append("")

        global_scores = global_block.get("dimension_scores")
        if not isinstance(global_scores, dict):
            global_scores = {}
        lines.append("## Global Score")
        lines.append("")
        lines.append(f"- Status: {str(global_block.get('judge_status') or 'unknown')}")
        lines.append(f"- Overall: {_fmt_score(global_block.get('overall_score'))}")
        lines.append(f"- Faithfulness: {_fmt_score(global_scores.get('faithfulness'))}")
        lines.append(f"- Citation Integrity: {_fmt_score(global_scores.get('citation_integrity'))}")
        lines.append(f"- Readability: {_fmt_score(global_scores.get('readability'))}")
        lines.append(f"- Structure Completeness: {_fmt_score(global_scores.get('structure_completeness'))}")
        global_layered = global_block.get("layered_scores")
        if not isinstance(global_layered, dict):
            global_layered = {}
        lines.append(
            f"- Layered Primary/Secondary/Hierarchical: {_fmt_score(global_layered.get('primary_score'))} / {_fmt_score(global_layered.get('secondary_score'))} / {_fmt_score(global_layered.get('hierarchical_score'))}"
        )

        issues = global_block.get("document_level_issues")
        if isinstance(issues, list) and issues:
            lines.append("")
            lines.append("## Priority Issues")
            lines.append("")
            for issue in issues[:10]:
                text = str(issue or "").strip()
                if text:
                    lines.append(f"- {text}")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _to_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def _build_pipeline_timing_v1(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
        pipeline_total_seconds: float,
        global_judge_seconds: float,
    ) -> Dict[str, Any]:
        chapter_rows: List[Dict[str, Any]] = []
        chapter_generation = 0.0
        chapter_judge = 0.0
        chapter_rewrite = 0.0
        chapter_judge_rounds = 0
        chapter_rewrite_rounds = 0

        ordered = sorted(
            chapter_outputs,
            key=lambda item: int(item.get("chapter_id") or 0),
        )
        for chapter in ordered:
            chapter_id = int(chapter.get("chapter_id") or 0)
            chapter_title = str(chapter.get("chapter_title") or "").strip()
            timing_v1 = chapter.get("timing_v1")
            timing = chapter.get("timing")
            if not isinstance(timing, dict):
                timing = {}
            if isinstance(timing_v1, dict) and isinstance(timing_v1.get("phases"), dict):
                phases = dict(timing_v1.get("phases") or {})
                counts = dict(timing_v1.get("counts") or {})
                generation_seconds = round(self._to_float(phases.get("generation")), 4)
                judge_seconds = round(self._to_float(phases.get("judge")), 4)
                rewrite_seconds = round(self._to_float(phases.get("rewrite")), 4)
                total_seconds = round(self._to_float(phases.get("total")), 4)
                judge_rounds = int(counts.get("judge_rounds") or len(chapter.get("judge_rounds") or []))
                rewrite_rounds = int(counts.get("rewrite_rounds") or timing.get("rewrite_rounds") or 0)
            else:
                generation_seconds = round(self._to_float(timing.get("generation_seconds")), 4)
                judge_seconds = round(self._to_float(timing.get("judge_seconds")), 4)
                rewrite_seconds = round(self._to_float(timing.get("rewrite_seconds")), 4)
                total_seconds = round(
                    self._to_float(
                        timing.get("total_seconds"),
                        default=generation_seconds + judge_seconds + rewrite_seconds,
                    ),
                    4,
                )
                judge_rounds = len(chapter.get("judge_rounds") or [])
                rewrite_rounds = int(timing.get("rewrite_rounds") or 0)

            chapter_generation += generation_seconds
            chapter_judge += judge_seconds
            chapter_rewrite += rewrite_seconds
            chapter_judge_rounds += max(0, judge_rounds)
            chapter_rewrite_rounds += max(0, rewrite_rounds)
            chapter_rows.append(
                {
                    "chapter_id": chapter_id,
                    "chapter_title": chapter_title,
                    "phases": {
                        "generation": generation_seconds,
                        "judge": judge_seconds,
                        "rewrite": rewrite_seconds,
                        "total": total_seconds,
                    },
                    "counts": {
                        "judge_rounds": max(0, judge_rounds),
                        "rewrite_rounds": max(0, rewrite_rounds),
                    },
                }
            )

        return {
            "schema_version": "timing.v1",
            "unit": "seconds",
            "pipeline": {
                "total": round(self._to_float(pipeline_total_seconds), 4),
                "chapter_generation": round(chapter_generation, 4),
                "chapter_judge": round(chapter_judge, 4),
                "chapter_rewrite": round(chapter_rewrite, 4),
                "global_judge": round(self._to_float(global_judge_seconds), 4),
            },
            "counts": {
                "chapters": len(chapter_rows),
                "chapter_judge_rounds": chapter_judge_rounds,
                "chapter_rewrite_rounds": chapter_rewrite_rounds,
            },
            "chapters": chapter_rows,
        }
