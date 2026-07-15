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
    ReportOutlineContract,
    parse_json_contract,
)
from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.services.interpreter.execution.task_executor_types import TaskExecutionResult, TaskType

logger = logging.getLogger(__name__)


class TaskExecutorReportOutlineMixin:
    """Report outline and analysis helpers for TaskExecutor."""

    @staticmethod
    def _safe_html_text(text: str) -> str:
        return (
            str(text or "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    @staticmethod
    def _figure_identity_key(path: str) -> str:
        normalized = str(path or "").replace("\\", "/").strip().lower()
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

    def _collect_chapter_figure_candidates(
        self,
        notes_content: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        candidates: Dict[str, Dict[str, Any]] = {}
        for note in notes_content or []:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get("note_id", "")).strip()
            raw_paths: List[str] = []

            for artifact in note.get("artifacts") or []:
                normalized = self._normalize_path_text(str(artifact or ""))
                if normalized:
                    raw_paths.append(normalized)

            for src in note.get("sources") or []:
                if not isinstance(src, dict):
                    continue
                path = self._normalize_path_text(str(src.get("path", "") or ""))
                if path:
                    raw_paths.append(path)

            for path in raw_paths:
                canonical = self._canonical_report_artifact_path(path)
                if not self._is_figure_like_path(canonical):
                    continue
                key = canonical.lower()
                item = candidates.get(key)
                if not item:
                    item = {
                        "path": canonical,
                        "basename": Path(canonical).name.lower(),
                        "note_ids": [],
                    }
                    candidates[key] = item
                if note_id and note_id not in item["note_ids"]:
                    item["note_ids"].append(note_id)

        return candidates

    @staticmethod
    def _is_tabular_preview_path(path: str) -> bool:
        lower = str(path or "").strip().lower()
        if not lower:
            return False
        return lower.endswith((".csv", ".tsv"))

    def _canonical_report_artifact_path(self, raw_path: str) -> str:
        norm = self._normalize_path_text(raw_path)
        if not norm:
            return ""

        candidates: List[Path] = []
        as_path = Path(norm)
        if as_path.is_absolute():
            candidates.append(as_path)
        else:
            candidates.extend(
                [
                    Path(self.output_dir) / norm,
                    Path(self.data_dir) / norm,
                    Path.cwd() / norm,
                ]
            )
            if "/" not in norm and "\\" not in norm:
                candidates.append(Path(self.output_dir) / "results" / norm)

        seen: Set[str] = set()
        output_root = Path(self.output_dir).resolve()
        data_root = Path(self.data_dir).resolve()
        for candidate in candidates:
            key = candidate.as_posix().lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                if candidate.exists() and candidate.is_file():
                    resolved = candidate.resolve()
                    try:
                        return resolved.relative_to(output_root).as_posix()
                    except Exception as exc:
                        logger.debug("_canonical_report_artifact_path: suppressed error: %s", exc)
                    try:
                        return resolved.relative_to(data_root).as_posix()
                    except Exception as exc:
                        logger.debug("_canonical_report_artifact_path: suppressed error: %s", exc)
                    return resolved.as_posix()
            except Exception as exc:
                logger.debug("_canonical_report_artifact_path: suppressed error: %s", exc)
                continue
        return norm

    def _collect_chapter_table_candidates(
        self,
        notes_content: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        candidates: Dict[str, Dict[str, Any]] = {}
        for note in notes_content or []:
            if not isinstance(note, dict):
                continue
            note_id = str(note.get("note_id", "")).strip()
            raw_paths: List[str] = []

            for artifact in note.get("artifacts") or []:
                normalized = self._normalize_path_text(str(artifact or ""))
                if normalized:
                    raw_paths.append(normalized)

            for src in note.get("sources") or []:
                if not isinstance(src, dict):
                    continue
                path = self._normalize_path_text(str(src.get("path", "") or ""))
                if path:
                    raw_paths.append(path)

            for path in raw_paths:
                canonical = self._canonical_report_artifact_path(path)
                if not self._is_tabular_preview_path(canonical):
                    continue
                key = canonical.lower()
                item = candidates.get(key)
                if not item:
                    item = {
                        "path": canonical,
                        "basename": Path(canonical).name.lower(),
                        "note_ids": [],
                    }
                    candidates[key] = item
                if note_id and note_id not in item["note_ids"]:
                    item["note_ids"].append(note_id)
        return candidates

    @staticmethod
    def _extract_cited_card_positions(content_markdown: str) -> Dict[str, int]:
        positions: Dict[str, int] = {}
        for match in re.finditer(r"\[Card\s+([^\]]+)\]", content_markdown or "", flags=re.IGNORECASE):
            note_id = str(match.group(1) or "").strip()
            if note_id and note_id not in positions:
                positions[note_id] = match.start()
        return positions

    def _get_report_style_profile(self) -> Dict[str, Any]:
        style = str(os.getenv("REPORT_ACADEMIC_STYLE", "journal") or "journal").strip().lower()
        language = str(os.getenv("REPORT_LANGUAGE", "en") or "en").strip().lower()
        template = str(os.getenv("REPORT_TEMPLATE", "adaptive") or "adaptive").strip().lower()
        citation_policy = str(os.getenv("REPORT_CITATION_POLICY", "mixed") or "mixed").strip().lower()
        claim_rigor = str(
            os.getenv("REPORT_CLAIM_RIGOR", "moderate_conservative") or "moderate_conservative"
        ).strip().lower()
        chapter_target = str(os.getenv("REPORT_CHAPTER_TARGET_PARAGRAPHS", "2-4") or "2-4").strip()
        background_numeric_policy = str(
            os.getenv("REPORT_BACKGROUND_NUMERIC_POLICY", "forbid") or "forbid"
        ).strip().lower()
        results_numeric_policy = str(
            os.getenv("REPORT_RESULTS_NUMERIC_POLICY", "require") or "require"
        ).strip().lower()
        force_fixed_background = self._read_bool_env("REPORT_FORCE_FIXED_BACKGROUND", default=True)
        force_fixed_conclusion = self._read_bool_env("REPORT_FORCE_FIXED_CONCLUSION", default=True)
        if citation_policy not in {"strict", "mixed", "paragraph"}:
            citation_policy = "mixed"
        if language not in {"en", "zh", "bilingual"}:
            language = "en"
        if template not in {"adaptive", "fixed_imrad"}:
            template = "adaptive"
        if background_numeric_policy not in {"forbid", "allow_limited", "allow"}:
            background_numeric_policy = "forbid"
        if results_numeric_policy not in {"require", "allow", "optional"}:
            results_numeric_policy = "require"
        return {
            "academic_style": style,
            "language": language,
            "template": template,
            "citation_policy": citation_policy,
            "claim_rigor": claim_rigor,
            "chapter_target_paragraphs": chapter_target,
            "background_numeric_policy": background_numeric_policy,
            "results_numeric_policy": results_numeric_policy,
            "force_fixed_background": force_fixed_background,
            "force_fixed_conclusion": force_fixed_conclusion,
        }

    @staticmethod
    def _contains_cjk(text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))

    @staticmethod
    def _extract_card_ids_from_text(text: str) -> List[str]:
        ids: List[str] = []
        seen: Set[str] = set()
        for match in re.finditer(r"\[Card\s+([^\]]+)\]", str(text or ""), flags=re.IGNORECASE):
            note_id = str(match.group(1) or "").strip()
            if not note_id or note_id in seen:
                continue
            seen.add(note_id)
            ids.append(note_id)
        return ids

    @staticmethod
    def _infer_chapter_role(chapter_title: str) -> str:
        title = str(chapter_title or "").strip().lower()
        if any(x in title for x in {"background", "objective", "introduction"}):
            return "background"
        if "conclusion" in title:
            return "conclusion"
        if "method" in title or "experimental setup" in title:
            return "methods"
        if "quantitative result" in title or title == "quantitative results" or "results" in title:
            return "results"
        return "other"

    def _split_markdown_paragraphs(self, content_markdown: str) -> List[str]:
        content = str(content_markdown or "").strip()
        if not content:
            return []
        raw_blocks = re.split(r"\n\s*\n", content)
        blocks: List[str] = []
        for block in raw_blocks:
            text = str(block or "").strip()
            if not text:
                continue
            if text.startswith("#"):
                continue
            if text.startswith("<div"):
                continue
            if text.startswith("```"):
                continue
            blocks.append(text)
        return blocks

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        blob = str(text or "").strip()
        if not blob:
            return []
        pieces = re.split(r"(?<=[\.\!\?\;])\s+|\n+", blob)
        return [str(x).strip() for x in pieces if str(x).strip()]

    @staticmethod
    def _normalize_sentence_for_overlap(sentence: str) -> str:
        text = str(sentence or "").lower()
        text = re.sub(r"\[card\s+[^\]]+\]", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"`[^`]+`", " ", text)
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _is_result_numeric_sentence(sentence: str) -> bool:
        text = str(sentence or "")
        lower = text.lower()
        if not re.search(r"\d", text):
            return False
        result_patterns = [
            r"\bari\b",
            r"\bnmi\b",
            r"\bauc\b",
            r"\bf1\b",
            r"\bscore\b",
            r"\bexplained variance\b",
            r"\bcumulative variance\b",
            r"\bimprovement\b",
            r"\boutperform",
            r"\bhigher than\b",
            r"\blower than\b",
            r"\bmetric\b",
            r"\bresults?/metrics?_",
        ]
        return any(re.search(pattern, lower) for pattern in result_patterns)

    @staticmethod
    def _is_result_outcome_sentence(sentence: str) -> bool:
        lower = str(sentence or "").lower()
        if not lower:
            return False
        outcome_patterns = [
            r"\boutperform",
            r"\bunderperform",
            r"\bbetter than\b",
            r"\bworse than\b",
            r"\bhighest\b",
            r"\blowest\b",
            r"\byielded\b",
            r"\bachieved\b",
            r"\bshowed\b",
            r"\bindicat(?:e|es|ed)\b",
            r"\bsuggest(?:s|ed)\b",
            r"\bperformance\b",
            r"\bclustering\b",
            r"\bresults?\b",
            r"\bmetrics?\b",
            r"\bari\b",
            r"\bnmi\b",
            r"\bexplained variance\b",
            r"\bcumulative variance\b",
        ]
        return any(re.search(pattern, lower) for pattern in outcome_patterns)

    def _enforce_background_content_policy(
        self,
        *,
        content_markdown: str,
        background_numeric_policy: str,
    ) -> Tuple[str, List[Dict[str, Any]], int]:
        policy = str(background_numeric_policy or "forbid").strip().lower()
        if policy != "forbid":
            core_claims, narrative_claims = self._classify_numeric_claims(
                content_markdown=content_markdown
            )
            return content_markdown, [], len(core_claims) + len(narrative_claims)

        violations: List[Dict[str, Any]] = []
        kept_blocks: List[str] = []
        removed_count = 0
        for block in re.split(r"\n\s*\n", str(content_markdown or "").strip()):
            text = str(block or "").strip()
            if not text:
                continue
            if text.startswith("#") or text.startswith("<div") or text.startswith("```"):
                kept_blocks.append(text)
                continue
            sentences = self._split_sentences(text)
            if not sentences:
                kept_blocks.append(text)
                continue
            kept_sentences: List[str] = []
            for sentence in sentences:
                if self._is_result_numeric_sentence(sentence) or self._is_result_outcome_sentence(sentence):
                    removed_count += 1
                    violations.append(
                        {
                            "type": "background_result_content_removed",
                            "message": "Removed result-like statement from Background chapter.",
                            "text": self._trim_text(sentence, max_chars=220),
                        }
                    )
                    continue
                kept_sentences.append(sentence)
            if kept_sentences:
                kept_blocks.append(" ".join(kept_sentences))

        rewritten = "\n\n".join(kept_blocks).strip()
        core_claims, narrative_claims = self._classify_numeric_claims(
            content_markdown=rewritten
        )
        numeric_count = len(core_claims) + len(narrative_claims)
        return rewritten or content_markdown, violations, numeric_count

    def _audit_methods_results_overlap(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        methods = None
        results = None
        for chapter in chapter_outputs:
            role = self._infer_chapter_role(str(chapter.get("chapter_title", "")))
            if role == "methods" and methods is None:
                methods = chapter
            elif role == "results" and results is None:
                results = chapter
        if not methods or not results:
            return {
                "methods_result_overlap_sentences": [],
                "overlap_ratio": 0.0,
                "removed_or_rewritten_count": 0,
            }

        method_sents = self._split_sentences(str(methods.get("content_markdown", "")))
        result_sents = self._split_sentences(str(results.get("content_markdown", "")))
        result_norm = {
            self._normalize_sentence_for_overlap(s)
            for s in result_sents
            if self._normalize_sentence_for_overlap(s)
        }
        overlaps: List[Dict[str, Any]] = []
        for sent in method_sents:
            norm = self._normalize_sentence_for_overlap(sent)
            if not norm:
                continue
            if norm in result_norm:
                overlaps.append(
                    {
                        "methods_sentence": self._trim_text(sent, max_chars=260),
                    }
                )
        denom = max(1, len(method_sents))
        return {
            "methods_result_overlap_sentences": overlaps[:20],
            "overlap_ratio": round(len(overlaps) / denom, 4),
            "removed_or_rewritten_count": len(overlaps),
        }

    def _prune_methods_overlap_with_results(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        outputs = [dict(chapter) for chapter in chapter_outputs]
        background_idx: Optional[int] = None
        methods_idx: Optional[int] = None
        results_idx: Optional[int] = None
        for idx, chapter in enumerate(outputs):
            role = self._infer_chapter_role(str(chapter.get("chapter_title", "")))
            if role == "background" and background_idx is None:
                background_idx = idx
            elif role == "methods" and methods_idx is None:
                methods_idx = idx
            elif role == "results" and results_idx is None:
                results_idx = idx

        if results_idx is None:
            audit = self._audit_methods_results_overlap(chapter_outputs=outputs)
            return outputs, audit

        results_content = str(outputs[results_idx].get("content_markdown", ""))
        result_norm = {
            self._normalize_sentence_for_overlap(s)
            for s in self._split_sentences(results_content)
            if self._normalize_sentence_for_overlap(s)
        }
        def _rewrite_without_overlap(content: str) -> Tuple[str, List[str]]:
            rewritten_blocks: List[str] = []
            removed_local: List[str] = []
            for block in re.split(r"\n\s*\n", str(content or "").strip()):
                text = str(block or "").strip()
                if not text:
                    continue
                if text.startswith("#") or text.startswith("<div"):
                    rewritten_blocks.append(text)
                    continue
                kept_sents: List[str] = []
                for sent in self._split_sentences(text):
                    norm = self._normalize_sentence_for_overlap(sent)
                    if norm and norm in result_norm:
                        removed_local.append(sent)
                        continue
                    kept_sents.append(sent)
                if kept_sents:
                    rewritten_blocks.append(" ".join(kept_sents))
            return "\n\n".join(rewritten_blocks).strip() or content, removed_local

        removed_methods: List[str] = []
        if methods_idx is not None:
            methods_content = str(outputs[methods_idx].get("content_markdown", ""))
            rewritten_methods, removed_methods = _rewrite_without_overlap(methods_content)
            outputs[methods_idx]["content_markdown"] = rewritten_methods
            methods_policy = list(outputs[methods_idx].get("policy_violations") or [])
            for sent in removed_methods[:12]:
                methods_policy.append(
                    {
                        "type": "methods_results_overlap_removed",
                        "message": "Removed sentence duplicated in Quantitative Results chapter.",
                        "text": self._trim_text(sent, max_chars=220),
                    }
                )
            outputs[methods_idx]["policy_violations"] = methods_policy

        removed_background: List[str] = []
        if background_idx is not None:
            background_content = str(outputs[background_idx].get("content_markdown", ""))
            rewritten_background, removed_background = _rewrite_without_overlap(background_content)
            outputs[background_idx]["content_markdown"] = rewritten_background
            background_policy = list(outputs[background_idx].get("policy_violations") or [])
            for sent in removed_background[:12]:
                background_policy.append(
                    {
                        "type": "background_results_overlap_removed",
                        "message": "Removed sentence duplicated in body result chapters.",
                        "text": self._trim_text(sent, max_chars=220),
                    }
                )
            outputs[background_idx]["policy_violations"] = background_policy

        audit = self._audit_methods_results_overlap(chapter_outputs=outputs)
        audit["removed_or_rewritten_count"] = max(
            int(audit.get("removed_or_rewritten_count") or 0),
            len(removed_methods) + len(removed_background),
        )
        audit["background_removed_or_rewritten_count"] = len(removed_background)
        return outputs, audit

    def _classify_numeric_claims(
        self,
        *,
        content_markdown: str,
        allowed_ids: Optional[Set[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        allowed = set(allowed_ids or set())
        core_claims: List[Dict[str, Any]] = []
        narrative_claims: List[Dict[str, Any]] = []
        core_pattern = re.compile(
            r"\b(ari|nmi|auc|f1|accuracy|precision|recall|silhouette|score|metric|improvement|increase|decrease)\b|(?:%|=|\+/-)",
            flags=re.IGNORECASE,
        )
        numeric_pattern = re.compile(r"\d")

        for paragraph in self._split_markdown_paragraphs(content_markdown):
            paragraph_cards = self._extract_card_ids_from_text(paragraph)
            if allowed:
                paragraph_cards = [x for x in paragraph_cards if x in allowed]
            sentences = self._split_sentences(paragraph)
            for sentence in sentences:
                if not numeric_pattern.search(sentence):
                    continue
                sentence_cards = self._extract_card_ids_from_text(sentence)
                if allowed:
                    sentence_cards = [x for x in sentence_cards if x in allowed]
                is_core = bool(core_pattern.search(sentence))
                item = {
                    "text": self._trim_text(sentence, max_chars=380) or sentence,
                    "sentence_card_ids": sentence_cards,
                    "paragraph_card_ids": paragraph_cards,
                    "has_sentence_citation": bool(sentence_cards),
                    "has_paragraph_citation": bool(paragraph_cards),
                }
                if is_core:
                    core_claims.append(item)
                else:
                    narrative_claims.append(item)
        return core_claims, narrative_claims

    def _audit_chapter_citation_policy(
        self,
        *,
        content_markdown: str,
        selected_evidence_ids: List[str],
        citation_policy: str,
    ) -> Dict[str, Any]:
        allowed = {str(x).strip() for x in selected_evidence_ids if str(x).strip()}
        core_claims, narrative_claims = self._classify_numeric_claims(
            content_markdown=content_markdown,
            allowed_ids=allowed,
        )
        policy = str(citation_policy or "mixed").strip().lower()

        violations: List[Dict[str, Any]] = []
        for claim in core_claims:
            if not claim.get("has_sentence_citation"):
                violations.append(
                    {
                        "type": "missing_core_numeric_citation",
                        "message": "Core numeric statement lacks sentence-level [Card ...] citation.",
                        "text": claim.get("text", ""),
                    }
                )

        if policy == "strict":
            for claim in narrative_claims:
                if not claim.get("has_sentence_citation"):
                    violations.append(
                        {
                            "type": "missing_narrative_numeric_citation",
                            "message": "Numeric narrative statement lacks sentence-level [Card ...] citation under strict policy.",
                            "text": claim.get("text", ""),
                        }
                    )
        elif policy == "mixed":
            for claim in narrative_claims:
                if not (claim.get("has_sentence_citation") or claim.get("has_paragraph_citation")):
                    violations.append(
                        {
                            "type": "missing_narrative_numeric_citation",
                            "message": "Numeric narrative statement lacks paragraph-level citation under mixed policy.",
                            "text": claim.get("text", ""),
                        }
                    )

        return {
            "policy": policy,
            "core_numeric_claims": core_claims,
            "narrative_claims": narrative_claims,
            "violations": violations,
            "core_total": len(core_claims),
            "narrative_total": len(narrative_claims),
            "core_cited": sum(1 for x in core_claims if x.get("has_sentence_citation")),
            "narrative_cited": sum(
                1
                for x in narrative_claims
                if x.get("has_sentence_citation") or x.get("has_paragraph_citation")
            ),
        }

    def _apply_academic_rhetoric_guardrails(
        self,
        *,
        content_markdown: str,
        claim_rigor: str,
        language: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        text = str(content_markdown or "")
        violations: List[Dict[str, Any]] = []
        normalized_rigor = str(claim_rigor or "").strip().lower()

        replacements = [
            (r"\bproves?\b", "suggests"),
            (r"\bcauses?\b", "is associated with"),
            (r"\bcausal(?:ly)?\b", "associative"),
            (r"\bdefinitively\b", "consistently"),
            (r"\bundoubtedly\b", "notably"),
            (r"\bguarantees?\b", "supports"),
        ]
        for pattern, replacement in replacements:
            if re.search(pattern, text, flags=re.IGNORECASE):
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
                violations.append(
                    {
                        "type": "rhetoric_softened",
                        "message": f"Replaced over-strong phrase matching `{pattern}`.",
                    }
                )

        if normalized_rigor in {"moderate_conservative", "strict_conservative"}:
            linewise: List[str] = []
            for raw_line in text.splitlines():
                line = raw_line
                if re.search(r"statistically significant", line, flags=re.IGNORECASE):
                    has_stats = bool(
                        re.search(
                            r"\bp\s*[<=>]\s*0?\.\d+|\bconfidence interval\b|\b95%\s*ci\b",
                            line,
                            flags=re.IGNORECASE,
                        )
                    )
                    if not has_stats:
                        line = re.sub(
                            r"statistically significant",
                            "notable",
                            line,
                            flags=re.IGNORECASE,
                        )
                        violations.append(
                            {
                                "type": "unsupported_significance_claim",
                                "message": "Softened unsupported statistical significance wording.",
                                "text": self._trim_text(raw_line, max_chars=220),
                            }
                        )
                linewise.append(line)
            text = "\n".join(linewise)

        if str(language).lower() == "en" and self._contains_cjk(text):
            violations.append(
                {
                    "type": "non_english_output_detected",
                    "message": "Detected CJK characters while REPORT_LANGUAGE=en.",
                }
            )
        return text, violations

    @staticmethod
    def _first_occurrence(content_lower: str, *needles: str) -> Optional[int]:
        best: Optional[int] = None
        for needle in needles:
            value = str(needle or "").strip().lower()
            if not value:
                continue
            idx = content_lower.find(value)
            if idx == -1:
                continue
            if best is None or idx < best:
                best = idx
        return best

    def _select_referenced_section_figures(
        self,
        *,
        content_markdown: str,
        notes_content: List[Dict[str, Any]],
        max_figures: int,
        strict_mode: bool,
    ) -> List[str]:
        candidates = self._collect_chapter_figure_candidates(notes_content)
        explicit_paths = self._extract_explicit_figure_paths_from_content(content_markdown)
        for path in explicit_paths:
            key = path.lower()
            item = candidates.get(key)
            if not item:
                item = {
                    "path": path,
                    "basename": Path(path).name.lower(),
                    "note_ids": [],
                }
                candidates[key] = item
        if not candidates:
            return []

        content_text = str(content_markdown or "")
        content_lower = content_text.lower()
        cited_card_positions = self._extract_cited_card_positions(content_text)
        ranked: List[Tuple[int, str]] = []

        for item in candidates.values():
            path = str(item.get("path", "")).strip()
            basename = str(item.get("basename", "")).strip()
            note_ids = [str(x).strip() for x in (item.get("note_ids") or []) if str(x).strip()]
            path_pos = self._first_occurrence(content_lower, path, basename)
            card_pos_candidates = [
                cited_card_positions[nid]
                for nid in note_ids
                if nid in cited_card_positions
            ]
            card_pos = min(card_pos_candidates) if card_pos_candidates else None

            if strict_mode:
                if path_pos is None and card_pos is None:
                    continue
            elif path_pos is None and card_pos is None:
                continue

            position_candidates = [x for x in (path_pos, card_pos) if x is not None]
            best_pos = min(position_candidates) if position_candidates else 10**9
            ranked.append((best_pos, path))

        ranked.sort(key=lambda x: (x[0], x[1].lower()))
        ordered_paths: List[str] = []
        seen: Set[str] = set()
        for _, path in ranked:
            key = path.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered_paths.append(path)
            if len(ordered_paths) >= max_figures:
                break
        return ordered_paths

    def _extract_explicit_figure_paths_from_content(self, content_markdown: str) -> List[str]:
        content = str(content_markdown or "")
        if not content.strip():
            return []
        patterns = [
            r"(results/[^\s<>()\[\]{}\"']+\.(?:png|jpg|jpeg|svg|pdf|webp))",
            r"(/?output/[^\s<>()\[\]{}\"']+\.(?:png|jpg|jpeg|svg|pdf|webp))",
        ]
        ordered: List[str] = []
        seen: Set[str] = set()
        for pattern in patterns:
            for match in re.finditer(pattern, content, flags=re.IGNORECASE):
                normalized = self._normalize_path_text(match.group(1)).rstrip(".,;:")
                if not normalized or not self._is_figure_like_path(normalized):
                    continue
                key = normalized.lower()
                if key in seen:
                    continue
                seen.add(key)
                ordered.append(normalized)
        return ordered

    @staticmethod
    def _prettify_figure_label(path_text: str) -> str:
        stem = Path(str(path_text or "")).stem
        text = re.sub(r"[_\-]+", " ", stem).strip()
        text = re.sub(r"\s+", " ", text)
        return text.title() if text else "Figure"

    def _select_referenced_section_tables(
        self,
        *,
        content_markdown: str,
        notes_content: List[Dict[str, Any]],
        max_tables: int,
        strict_mode: bool,
    ) -> List[str]:
        candidates = self._collect_chapter_table_candidates(notes_content)
        if not candidates:
            return []

        content_text = str(content_markdown or "")
        content_lower = content_text.lower()
        cited_card_positions = self._extract_cited_card_positions(content_text)
        ranked: List[Tuple[int, str]] = []

        for item in candidates.values():
            path = str(item.get("path", "")).strip()
            basename = str(item.get("basename", "")).strip()
            note_ids = [str(x).strip() for x in (item.get("note_ids") or []) if str(x).strip()]
            path_pos = self._first_occurrence(content_lower, path, basename)
            card_pos_candidates = [
                cited_card_positions[nid]
                for nid in note_ids
                if nid in cited_card_positions
            ]
            card_pos = min(card_pos_candidates) if card_pos_candidates else None

            if strict_mode:
                if path_pos is None and card_pos is None:
                    continue
            elif path_pos is None and card_pos is None:
                continue

            position_candidates = [x for x in (path_pos, card_pos) if x is not None]
            best_pos = min(position_candidates) if position_candidates else 10**9
            ranked.append((best_pos, path))

        ranked.sort(key=lambda x: (x[0], x[1].lower()))
        ordered_paths: List[str] = []
        seen: Set[str] = set()
        for _, path in ranked:
            key = path.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered_paths.append(path)
            if len(ordered_paths) >= max_tables:
                break
        return ordered_paths

    def _append_section_figure_gallery(
        self,
        *,
        content_markdown: str,
        figure_paths: List[str],
    ) -> str:
        if not figure_paths:
            return content_markdown

        width = str(os.getenv("REPORT_SECTION_FIGURE_WIDTH", "78%") or "78%").strip()
        if not re.match(r"^\d+(\.\d+)?(%|px)?$", width):
            width = "78%"

        lines: List[str] = [str(content_markdown or "").rstrip(), ""]
        for raw_path in figure_paths:
            norm_path = self._normalize_path_text(raw_path)
            if not norm_path:
                continue
            safe_src = self._safe_html_text(norm_path)
            safe_alt = self._safe_html_text(Path(norm_path).name or "figure")
            lines.append('<div align="center">')
            lines.append(f'  <img src="{safe_src}" alt="{safe_alt}" width="{width}" />')
            lines.append(f'  <p><sub>Fig: <code>{safe_src}</code></sub></p>')
            lines.append("</div>")
            lines.append("")

        return "\n".join(lines).rstrip()

    def _resolve_preview_table_path(self, raw_path: str) -> Optional[Path]:
        norm = self._normalize_path_text(raw_path)
        if not norm:
            return None

        candidates: List[Path] = []
        as_path = Path(norm)
        if as_path.is_absolute():
            candidates.append(as_path)
        else:
            candidates.extend(
                [
                    Path(self.output_dir) / norm,
                    Path(self.data_dir) / norm,
                    Path.cwd() / norm,
                ]
            )
            if "/" not in norm and "\\" not in norm:
                candidates.append(Path(self.output_dir) / "results" / norm)

        seen: Set[str] = set()
        for candidate in candidates:
            key = str(candidate).lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                if candidate.exists() and candidate.is_file():
                    return candidate
            except Exception as exc:
                logger.debug("_resolve_preview_table_path: suppressed error: %s", exc)
                continue
        return None

    @staticmethod
    def _truncate_table_cell(value: Any, *, max_chars: int) -> str:
        text = str(value or "").replace("\n", " ").replace("\r", " ").strip()
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[:max_chars]
        return text[: max_chars - 3] + "..."

    def _load_table_preview_rows(
        self,
        *,
        table_path: Path,
        max_rows: int,
        max_cols: int,
        max_cell_chars: int,
    ) -> Tuple[List[str], List[List[str]]]:
        if max_rows <= 0 or max_cols <= 0:
            return [], []

        try:
            with open(table_path, "r", encoding="utf-8-sig", errors="ignore", newline="") as f:
                sample = f.read(8192)
                f.seek(0)
                delimiter = "\t" if table_path.suffix.lower() == ".tsv" else ","
                if table_path.suffix.lower() == ".csv":
                    try:
                        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
                        delimiter = str(dialect.delimiter or ",")
                    except Exception:
                        delimiter = ","
                has_header = True
                try:
                    has_header = csv.Sniffer().has_header(sample)
                except Exception:
                    has_header = True

                reader = csv.reader(f, delimiter=delimiter)
                raw_rows: List[List[str]] = []
                for row in reader:
                    normalized_row = [str(cell or "").strip() for cell in row]
                    if not any(normalized_row):
                        continue
                    raw_rows.append(normalized_row)
                    if len(raw_rows) >= max_rows + 1:
                        break
        except Exception as exc:
            logger.debug("_load_table_preview_rows: suppressed error: %s", exc)
            return [], []

        if not raw_rows:
            return [], []

        if has_header:
            header = list(raw_rows[0])
            body = [list(r) for r in raw_rows[1 : 1 + max_rows]]
        else:
            col_count = max(len(r) for r in raw_rows)
            header = [f"col_{idx + 1}" for idx in range(col_count)]
            body = [list(r) for r in raw_rows[:max_rows]]

        col_count = max(len(header), max((len(r) for r in body), default=0), 1)
        if len(header) < col_count:
            header.extend([f"col_{idx + 1}" for idx in range(len(header), col_count)])

        header = [self._truncate_table_cell(x, max_chars=max_cell_chars) for x in header]
        body_norm: List[List[str]] = []
        for row in body:
            cells = list(row) + [""] * max(0, col_count - len(row))
            body_norm.append(
                [self._truncate_table_cell(x, max_chars=max_cell_chars) for x in cells[:col_count]]
            )

        truncated = col_count > max_cols
        if truncated:
            header = header[:max_cols] + ["..."]
            body_norm = [row[:max_cols] + ["..."] for row in body_norm]
        else:
            header = header[:max_cols]
            body_norm = [row[:max_cols] for row in body_norm]

        return header, body_norm

    def _render_table_preview_block(self, *, table_path: str) -> Optional[str]:
        max_rows = self._parse_positive_int_env("REPORT_SECTION_TABLE_PREVIEW_ROWS") or 5
        max_cols = self._parse_positive_int_env("REPORT_SECTION_TABLE_MAX_COLS") or 8
        max_cell_chars = self._parse_positive_int_env("REPORT_SECTION_TABLE_MAX_CELL_CHARS") or 120

        resolved = self._resolve_preview_table_path(table_path)
        if not resolved:
            return None

        header, body_rows = self._load_table_preview_rows(
            table_path=resolved,
            max_rows=max_rows,
            max_cols=max_cols,
            max_cell_chars=max_cell_chars,
        )
        if not header:
            return None

        safe_path = self._safe_html_text(self._normalize_path_text(table_path))
        lines: List[str] = ['<div align="center">', '  <table border="1" cellspacing="0" cellpadding="4">', "    <thead>", "      <tr>"]
        for col in header:
            lines.append(f"        <th>{self._safe_html_text(col)}</th>")
        lines.extend(["      </tr>", "    </thead>", "    <tbody>"])
        for row in body_rows:
            lines.append("      <tr>")
            for cell in row:
                lines.append(f"        <td>{self._safe_html_text(cell)}</td>")
            lines.append("      </tr>")
        lines.extend(["    </tbody>", "  </table>", f"  <p><sub>Preview of <code>{safe_path}</code></sub></p>", "</div>"])
        return "\n".join(lines)

    def _append_section_table_previews(
        self,
        *,
        content_markdown: str,
        table_paths: List[str],
    ) -> str:
        if not table_paths:
            return content_markdown

        lines: List[str] = [str(content_markdown or "").rstrip(), ""]
        appended = 0
        for raw_path in table_paths:
            norm = self._normalize_path_text(raw_path)
            if not norm:
                continue
            block = self._render_table_preview_block(table_path=norm)
            if not block:
                continue
            lines.append(block)
            lines.append("")
            appended += 1
        if appended <= 0:
            return content_markdown
        return "\n".join(lines).rstrip()

    def _dedupe_section_figures_across_chapters(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        outputs = [dict(chapter) for chapter in chapter_outputs]
        seen_global: Set[str] = set()
        removed_total = 0
        removed_by_chapter: Dict[str, int] = {}

        ordered_indices = sorted(
            range(len(outputs)),
            key=lambda idx: int(outputs[idx].get("chapter_id") or 0),
        )
        for idx in ordered_indices:
            chapter = outputs[idx]
            chapter_id = str(chapter.get("chapter_id", "")).strip() or str(idx + 1)
            kept: List[str] = []
            seen_local: Set[str] = set()
            composite_figure = self._normalize_path_text(str(chapter.get("composite_figure") or ""))
            composite_children = [
                self._normalize_path_text(str(path or ""))
                for path in (chapter.get("composite_children") or [])
                if self._normalize_path_text(str(path or ""))
            ]
            for path in chapter.get("section_figures") or []:
                norm = self._canonical_report_artifact_path(str(path or ""))
                if not norm or not self._is_figure_like_path(norm):
                    continue
                content_paths = [norm]
                if composite_figure and composite_children and norm.lower() == composite_figure.lower():
                    content_paths = list(composite_children)
                figure_keys = {
                    key
                    for key in [self._figure_identity_key(norm)] + [self._figure_identity_key(item) for item in content_paths]
                    if key
                }
                if figure_keys.intersection(seen_local):
                    continue
                if figure_keys.intersection(seen_global):
                    removed_total += 1
                    removed_by_chapter[chapter_id] = removed_by_chapter.get(chapter_id, 0) + 1
                    continue
                seen_local.update(figure_keys)
                seen_global.update(figure_keys)
                kept.append(norm)
            chapter["section_figures"] = kept
            chapter["figure_hits"] = list(kept)

        return outputs, {
            "figure_duplicates_removed": removed_total,
            "figure_duplicates_removed_by_chapter": removed_by_chapter,
        }

    def _dedupe_section_tables_across_chapters(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        outputs = [dict(chapter) for chapter in chapter_outputs]
        seen_global: Set[str] = set()
        removed_total = 0
        removed_by_chapter: Dict[str, int] = {}

        ordered_indices = sorted(
            range(len(outputs)),
            key=lambda idx: int(outputs[idx].get("chapter_id") or 0),
        )
        for idx in ordered_indices:
            chapter = outputs[idx]
            chapter_id = str(chapter.get("chapter_id", "")).strip() or str(idx + 1)
            kept: List[str] = []
            seen_local: Set[str] = set()
            for path in chapter.get("section_tables") or []:
                norm = self._canonical_report_artifact_path(str(path or ""))
                if not norm or not self._is_tabular_preview_path(norm):
                    continue
                key = norm.lower()
                if key in seen_local:
                    continue
                seen_local.add(key)
                if key in seen_global:
                    removed_total += 1
                    removed_by_chapter[chapter_id] = removed_by_chapter.get(chapter_id, 0) + 1
                    continue
                seen_global.add(key)
                kept.append(norm)
            chapter["section_tables"] = kept
            chapter["table_hits"] = list(kept)

        return outputs, {
            "table_duplicates_removed": removed_total,
            "table_duplicates_removed_by_chapter": removed_by_chapter,
        }

    def _list_generated_result_figures(self, *, max_figures: int = 40) -> List[str]:
        figures: List[str] = []
        seen: Set[str] = set()
        results_dir = Path(self.output_dir) / "results"
        if not results_dir.exists():
            return []
        for path in sorted(results_dir.iterdir(), key=lambda p: p.name.lower()):
            if not path.is_file():
                continue
            rel = f"results/{path.name}"
            if not self._is_figure_like_path(rel):
                continue
            key = rel.lower()
            if key in seen:
                continue
            seen.add(key)
            figures.append(rel)
            if len(figures) >= max_figures:
                break
        return figures

    def _build_global_figure_pool(
        self,
        *,
        chapter_outputs: List[Dict[str, Any]],
        max_total: int,
    ) -> List[str]:
        ordered: List[str] = []
        seen: Set[str] = set()

        for chapter in chapter_outputs:
            for path in chapter.get("section_figures") or []:
                norm = self._normalize_path_text(path)
                if not norm or not self._is_figure_like_path(norm):
                    continue
                key = norm.lower()
                if key in seen:
                    continue
                seen.add(key)
                ordered.append(norm)
                if len(ordered) >= max_total:
                    return ordered

        for path in self._list_generated_result_figures(max_figures=max_total * 2):
            norm = self._normalize_path_text(path)
            if not norm or not self._is_figure_like_path(norm):
                continue
            key = norm.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(norm)
            if len(ordered) >= max_total:
                break
        return ordered

    def _render_global_figure_appendix(self, figure_paths: List[str]) -> List[str]:
        if not figure_paths:
            return []
        width = str(os.getenv("REPORT_SECTION_FIGURE_WIDTH", "78%") or "78%").strip()
        if not re.match(r"^\d+(\.\d+)?(%|px)?$", width):
            width = "78%"
        lines: List[str] = ["## Figure Appendix", ""]
        for idx, raw_path in enumerate(figure_paths, start=1):
            norm = self._normalize_path_text(raw_path)
            if not norm:
                continue
            safe_src = self._safe_html_text(norm)
            safe_alt = self._safe_html_text(Path(norm).name or f"figure-{idx}")
            caption = self._safe_html_text(self._prettify_figure_label(norm))
            lines.append('<div align="center">')
            lines.append(f'  <img src="{safe_src}" alt="{safe_alt}" width="{width}" />')
            lines.append(f'  <p><sub>Figure {idx}. {caption}</sub></p>')
            lines.append("</div>")
            lines.append("")
        return lines

    @staticmethod
    def _normalize_heading_text(value: str) -> str:
        text = str(value or "").strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text

    def _strip_duplicate_leading_heading(
        self,
        *,
        content_markdown: str,
        chapter_title: str,
    ) -> str:
        lines = str(content_markdown or "").splitlines()
        if not lines:
            return str(content_markdown or "")

        chapter_norm = self._normalize_heading_text(chapter_title)
        idx = 0
        removed_any = False

        for _ in range(2):
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            if idx >= len(lines):
                break
            line = lines[idx].lstrip()
            if not line.startswith("#"):
                break
            heading_text = re.sub(r"^#+\s*", "", line).strip()
            heading_norm = self._normalize_heading_text(heading_text)
            if heading_norm != chapter_norm:
                break
            removed_any = True
            idx += 1
            while idx < len(lines) and not lines[idx].strip():
                idx += 1

        if not removed_any:
            return str(content_markdown or "")
        return "\n".join(lines[idx:]).strip()

    @staticmethod
    def _normalize_chapter_heading_levels(
        content_markdown: str,
        *,
        min_level: int = 3,
    ) -> str:
        lines = str(content_markdown or "").splitlines()
        if not lines:
            return str(content_markdown or "")

        min_level = max(1, min(6, int(min_level)))
        in_fence = False
        heading_levels: List[int] = []
        heading_pattern = re.compile(r"^(\s{0,3})(#{1,6})(\s+.*)$")

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            match = heading_pattern.match(line)
            if not match:
                continue
            heading_levels.append(len(match.group(2)))

        if not heading_levels:
            return str(content_markdown or "")

        current_min = min(heading_levels)
        if current_min >= min_level:
            return str(content_markdown or "")
        delta = min_level - current_min

        normalized: List[str] = []
        in_fence = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                normalized.append(line)
                continue
            if in_fence:
                normalized.append(line)
                continue
            match = heading_pattern.match(line)
            if not match:
                normalized.append(line)
                continue
            prefix, hashes, rest = match.groups()
            level = len(hashes)
            new_level = max(min_level, min(6, level + delta))
            normalized.append(f"{prefix}{'#' * new_level}{rest}")

        return "\n".join(normalized).strip()

    @staticmethod
    def _extract_glossary_lines_from_notes(notes_content: List[Dict[str, Any]]) -> List[str]:
        pairs: Dict[str, str] = {}
        pattern = re.compile(r"^\s*-\s*([A-Za-z0-9_\-]{2,24})\s*:\s*(.+?)\s*$")
        for note in notes_content:
            if not isinstance(note, dict):
                continue
            tags = [str(x).strip().lower() for x in (note.get("tags") or [])]
            if "card:glossary" not in tags:
                continue
            supports = str(note.get("supports", "") or "")
            for raw_line in supports.splitlines():
                match = pattern.match(raw_line)
                if not match:
                    continue
                abbr = str(match.group(1)).strip()
                full = str(match.group(2)).strip()
                if not abbr or not full:
                    continue
                if abbr not in pairs:
                    pairs[abbr] = full
        return [f"- {abbr}: {full}" for abbr, full in sorted(pairs.items(), key=lambda item: item[0].lower())]

    @staticmethod
    def _coerce_bool(value: Any) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if value is None:
            return None
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
        return None

    def _collect_note_paths(self, note: Dict[str, Any]) -> List[str]:
        paths: List[str] = []
        seen: Set[str] = set()

        for raw in note.get("artifacts") or []:
            normalized = self._normalize_path_text(str(raw or "")).rstrip(".,;:")
            lower = normalized.lower()
            if not normalized or lower in seen:
                continue
            seen.add(lower)
            paths.append(normalized)

        for src in note.get("sources") or []:
            if not isinstance(src, dict):
                continue
            raw_path = src.get("path")
            normalized = self._normalize_path_text(str(raw_path or "")).rstrip(".,;:")
            lower = normalized.lower()
            if not normalized or lower in seen:
                continue
            seen.add(lower)
            paths.append(normalized)

        return paths

    def _note_has_figure_evidence(self, note: Dict[str, Any]) -> bool:
        if not isinstance(note, dict):
            return False
        for path in self._collect_note_paths(note):
            if self._is_figure_like_path(path):
                return True
        return False

    def _build_report_node_profiles(
        self,
        notes_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        profiles: Dict[str, Dict[str, Any]] = {}
        for note in notes_map.values():
            if not isinstance(note, dict):
                continue
            node_id = str(note.get("node_id", "")).strip()
            if not node_id:
                continue
            profile = profiles.setdefault(
                node_id,
                {
                    "figure_artifact_count": 0,
                    "non_figure_artifact_count": 0,
                },
            )
            for path in self._collect_note_paths(note):
                if self._is_figure_like_path(path):
                    profile["figure_artifact_count"] += 1
                else:
                    profile["non_figure_artifact_count"] += 1

        for profile in profiles.values():
            figure_count = int(profile.get("figure_artifact_count") or 0)
            non_figure_count = int(profile.get("non_figure_artifact_count") or 0)
            profile["figure_only_artifacts"] = figure_count > 0 and non_figure_count == 0
        return profiles

    @staticmethod
    def _report_card_priority(tags: List[Any]) -> int:
        normalized = {str(x).strip().lower() for x in (tags or []) if str(x).strip()}
        if "card:metric" in normalized:
            return 120
        if "card:metric_plan" in normalized:
            return 108
        if "card:method" in normalized:
            return 95
        if "card:finding" in normalized:
            return 85
        if "card:artifact" in normalized:
            return 70
        if "card:execution" in normalized:
            return 60
        if "card:glossary" in normalized:
            return 50
        return 40

    def _report_note_exclusion_reason(self, note: Dict[str, Any]) -> Optional[str]:
        if not isinstance(note, dict):
            return "invalid_note"

        task_type = str(note.get("task_type", "")).strip().lower()
        tags = [str(x).strip().lower() for x in (note.get("tags") or [])]
        metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
        allow_report_seed = (
            "seed:actual_data" in tags
            or self._coerce_bool(metadata.get("allow_report_seed")) is True
        )
        if task_type == TaskType.REPORT.value and not allow_report_seed:
            return "report_task_note"

        status = str(note.get("status", "")).strip().lower()
        if status and status != "completed":
            return "non_completed_status"

        report_eligible_meta = self._coerce_bool(metadata.get("report_eligible"))
        if report_eligible_meta is False:
            return "metadata_report_ineligible"

        tags = [str(x).strip().lower() for x in (note.get("tags") or [])]
        if "quality:report_excluded" in tags:
            return "tag_report_excluded"
        if "quality:error_signal" in tags:
            return "tag_error_signal"
        if "quality:demo_signal" in tags:
            return "tag_demo_signal"

        text_blob = "\n".join(
            [
                str(note.get("title", "")),
                str(note.get("summary", "")),
                str(note.get("claim", "")),
                str(note.get("supports", "")),
            ]
        ).lower()
        text_blob_wo_error_bar = re.sub(r"\berror\s+bars?\b", " ", text_blob)
        if any(
            re.search(pattern, text_blob_wo_error_bar)
            for pattern in [
                r"\btraceback\b",
                r"\bexception\b",
                r"\berror during processing\b",
                r"\bfilenotfounderror\b",
                r"\bno such file or directory\b",
                r"\bdata file not found\b",
                r"\bexecution failed\b",
                r"\bfailed to (load|read|parse|process|execute)\b",
            ]
        ):
            return "text_error_signal"
        if any(
            re.search(pattern, text_blob)
            for pattern in [
                r"\bdemo(nstration)?\b",
                r"\bexample\s+(?:ari|score|scores|result|results|value|values|metric|metrics)\b",
                r"\bfallback\b",
                r"\bplaceholder\b",
                r"\bsynthetic\b",
                r"\bmock\b",
            ]
        ):
            return "text_demo_signal"
        return None

    def _collect_report_evidence(self) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        store = getattr(self, "evidence_store", None)
        if store is None:
            store = EvidenceStore(output_dir=Path(self.output_dir))
        index = store.load_index()
        notes_map = store.load_notes_map()
        by_node = index.get("by_node_id", {}) if isinstance(index, dict) else {}
        node_profiles = self._build_report_node_profiles(notes_map)

        ordered_note_ids: List[str] = []
        seen_note_ids: Set[str] = set()

        def _append_note_id(note_id: Any) -> None:
            text = str(note_id or "").strip()
            if not text or text in seen_note_ids:
                return
            seen_note_ids.add(text)
            ordered_note_ids.append(text)

        def _node_sort_key(raw: Any) -> Tuple[int, Any]:
            parsed = self._parse_positive_int(raw)
            if parsed is not None:
                return (0, parsed)
            return (1, str(raw))

        if isinstance(by_node, dict):
            for node_key in sorted(by_node.keys(), key=_node_sort_key):
                bucket = by_node.get(node_key) or []
                if not isinstance(bucket, list):
                    continue
                for note_id in bucket:
                    _append_note_id(note_id)

        # Backfill any notes that are not present in by_node mapping.
        for note_id in notes_map.keys():
            _append_note_id(note_id)

        max_cards = self._parse_positive_int_env("REPORT_MAX_EVIDENCE_CARDS") or 120
        min_quality = self._parse_positive_int_env("REPORT_MIN_EVIDENCE_QUALITY")
        if min_quality is None:
            min_quality = 25
        candidate_cards: List[Dict[str, Any]] = []
        excluded_counts: Dict[str, int] = {}
        excluded_examples: Dict[str, List[str]] = {}
        figure_only_filter_enabled = self._read_bool_env(
            "REPORT_EXCLUDE_FIGURE_ONLY_FINDINGS",
            default=False,
        )
        position_map: Dict[str, int] = {
            note_id: idx for idx, note_id in enumerate(ordered_note_ids)
        }
        for note_id in ordered_note_ids:
            note = notes_map.get(note_id)
            if not isinstance(note, dict):
                continue
            reason = self._report_note_exclusion_reason(note)
            if reason:
                excluded_counts[reason] = excluded_counts.get(reason, 0) + 1
                sample = excluded_examples.setdefault(reason, [])
                if len(sample) < 5:
                    sample.append(str(note_id))
                continue
            quality_value = note.get("quality_score")
            try:
                quality_score = int(quality_value)
            except (TypeError, ValueError):
                quality_score = None
            if quality_score is not None and quality_score < min_quality:
                reason = "low_quality_score"
                excluded_counts[reason] = excluded_counts.get(reason, 0) + 1
                sample = excluded_examples.setdefault(reason, [])
                if len(sample) < 5:
                    sample.append(str(note_id))
                continue
            if figure_only_filter_enabled:
                node_id = str(note.get("node_id", "")).strip()
                tags = [str(x).strip().lower() for x in (note.get("tags") or [])]
                is_finding = "card:finding" in tags
                task_type = str(note.get("task_type", "")).strip().lower()
                profile = node_profiles.get(node_id) or {}
                if (
                    is_finding
                    and task_type == TaskType.CODE.value
                    and bool(profile.get("figure_only_artifacts"))
                ):
                    reason = "figure_only_finding"
                    excluded_counts[reason] = excluded_counts.get(reason, 0) + 1
                    sample = excluded_examples.setdefault(reason, [])
                    if len(sample) < 5:
                        sample.append(str(note_id))
                    continue
            tags = list(note.get("tags") or [])
            quality_value = note.get("quality_score")
            try:
                quality_score_num = int(quality_value)
            except (TypeError, ValueError):
                quality_score_num = -1
            has_figure_evidence = self._note_has_figure_evidence(note)
            priority = self._report_card_priority(tags)
            if has_figure_evidence:
                priority += 8

            candidate_cards.append(
                {
                    "note_id": note_id,
                    "title": str(note.get("title", "")).strip() or "Untitled evidence",
                    "summary": str(note.get("summary", "")).strip(),
                    "claim": str(note.get("claim", "")).strip(),
                    "supports": str(note.get("supports", "")).strip(),
                    "quality_score": note.get("quality_score"),
                    "tags": tags,
                    "sources": list(note.get("sources") or []),
                    "task_type": str(note.get("task_type", "")).strip(),
                    "node_id": str(note.get("node_id", "")).strip(),
                    "status": str(note.get("status", "")).strip(),
                    "_priority": priority,
                    "_quality_num": quality_score_num,
                    "_has_figure": 1 if has_figure_evidence else 0,
                    "_order_idx": position_map.get(note_id, 10**9),
                }
            )

        candidate_cards.sort(
            key=lambda row: (
                -int(row.get("_priority") or 0),
                -int(row.get("_has_figure") or 0),
                -int(row.get("_quality_num") or -1),
                int(row.get("_order_idx") or 10**9),
                str(row.get("note_id") or ""),
            )
        )
        cards = candidate_cards[:max_cards]
        for row in cards:
            row.pop("_priority", None)
            row.pop("_quality_num", None)
            row.pop("_has_figure", None)
            row.pop("_order_idx", None)

        if excluded_counts:
            detail = ", ".join(
                f"{key}={value}" for key, value in sorted(excluded_counts.items())
            )
            sample_detail = "; ".join(
                f"{key}:{','.join(values)}"
                for key, values in sorted(excluded_examples.items())
                if values
            )
            logger.info(
                "Report evidence filtering applied | selected=%s | excluded=%s | detail=%s | sample_note_ids=%s",
                len(cards),
                sum(excluded_counts.values()),
                detail,
                sample_detail or "(none)",
            )
        else:
            logger.info("Report evidence filtering applied | selected=%s | excluded=0", len(cards))

        return cards, notes_map

    @staticmethod
    def _format_plan_value(value: Any, *, max_chars: int = 240) -> str:
        if value is None:
            return "(none)"
        if isinstance(value, dict):
            text = ", ".join(f"{k}={v}" for k, v in list(value.items())[:8])
        elif isinstance(value, list):
            text = ", ".join(str(x) for x in value[:8])
        else:
            text = str(value)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > max_chars:
            return text[: max_chars - 3] + "..."
        return text or "(none)"

    def _build_reproducibility_protocol_section(
        self,
        *,
        notes_map: Dict[str, Dict[str, Any]],
        evidence_cards: List[Dict[str, Any]],
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        if not self._read_bool_env("REPORT_INCLUDE_REPRO_PROTOCOL", default=True):
            return None, {"enabled": False, "total_plans": 0, "rows": []}

        selected_ids = {
            str(card.get("note_id", "")).strip()
            for card in (evidence_cards or [])
            if str(card.get("note_id", "")).strip()
        }
        rows: List[Dict[str, Any]] = []
        for note_id, note in (notes_map or {}).items():
            if not isinstance(note, dict):
                continue
            tags = {str(x).strip().lower() for x in (note.get("tags") or []) if str(x).strip()}
            if "card:metric_plan" not in tags:
                continue
            metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
            plan = metadata.get("plan") if isinstance(metadata.get("plan"), dict) else {}
            metric_names = self._uniq_str_list(metadata.get("metric_names") or plan.get("metric_names") or [])
            input_signature = str(metadata.get("input_signature") or plan.get("input_signature") or "").strip()
            key = (
                ",".join(sorted(str(x).lower() for x in metric_names if str(x).strip()))
                + "|"
                + input_signature
            )
            row = {
                "note_id": str(note_id),
                "created_at": str(note.get("created_at", "")),
                "metric_names": metric_names,
                "metric_family": str(metadata.get("metric_family") or plan.get("metric_family") or "other"),
                "input_signature": input_signature,
                "plan": plan,
                "selected": str(note_id) in selected_ids,
                "reused_previous_plan": bool(metadata.get("reused_previous_plan", False)),
                "source_note_id": str(metadata.get("source_note_id", "")).strip(),
                "changed": bool(metadata.get("changed", False)),
                "change_note": str(metadata.get("change_note", "")).strip(),
                "_key": key,
            }
            rows.append(row)

        if not rows:
            # Fallback: build reproducibility protocol from node_output artifacts.
            for artifact_path in sorted(Path(self.output_dir).glob("node_*/node_output.json")):
                try:
                    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.debug("_build_reproducibility_protocol_section: suppressed error: %s", exc)
                    continue
                metric_protocol = (
                    payload.get("metric_protocol")
                    if isinstance(payload, dict)
                    and isinstance(payload.get("metric_protocol"), dict)
                    else {}
                )
                plan = metric_protocol.get("metric_plan") if isinstance(metric_protocol.get("metric_plan"), dict) else {}
                if not plan:
                    continue
                metric_names = self._uniq_str_list(plan.get("metric_names") or [])
                input_signature = str(plan.get("input_signature", "")).strip()
                key = (
                    ",".join(sorted(str(x).lower() for x in metric_names if str(x).strip()))
                    + "|"
                    + input_signature
                )
                reuse_decision = (
                    plan.get("reuse_decision")
                    if isinstance(plan.get("reuse_decision"), dict)
                    else {}
                )
                rows.append(
                    {
                        "note_id": str(metric_protocol.get("metric_plan_note_id", "")).strip(),
                        "created_at": str(payload.get("completed_at", "")),
                        "metric_names": metric_names,
                        "metric_family": str(plan.get("metric_family", "other")),
                        "input_signature": input_signature,
                        "plan": plan,
                        "selected": False,
                        "reused_previous_plan": bool(reuse_decision.get("reused_previous_plan", False)),
                        "source_note_id": str(reuse_decision.get("source_note_id", "")).strip(),
                        "changed": bool(reuse_decision.get("changed", False)),
                        "change_note": str(reuse_decision.get("change_note", "")).strip(),
                        "_key": key,
                    }
                )

        if not rows:
            return None, {"enabled": True, "total_plans": 0, "rows": []}

        rows.sort(
            key=lambda item: (
                -int(bool(item.get("selected"))),
                str(item.get("created_at", "")),
            ),
            reverse=True,
        )

        # Keep latest representative per (metric_names,input_signature) key.
        deduped: List[Dict[str, Any]] = []
        seen_keys: Set[str] = set()
        for row in rows:
            key = str(row.get("_key", "")).strip()
            if key and key in seen_keys:
                continue
            if key:
                seen_keys.add(key)
            deduped.append(row)

        max_rows = self._parse_positive_int_env("REPORT_REPRO_MAX_PLANS") or 8
        deduped = deduped[:max_rows]

        lines: List[str] = ["## Reproducibility Protocol", ""]
        for idx, row in enumerate(deduped, start=1):
            plan = row.get("plan") if isinstance(row.get("plan"), dict) else {}
            metric_text = ", ".join(row.get("metric_names") or []) or "metric"
            lines.append(f"### Protocol {idx}: {metric_text}")
            lines.append("")
            if row.get("note_id"):
                lines.append(f"- Plan Card: [Card {row.get('note_id')}]")
            else:
                lines.append("- Plan Source: node_output artifact")
            lines.append(f"- Metric Family: {row.get('metric_family')}")
            lines.append(f"- Input Signature: `{row.get('input_signature') or '(none)'}`")
            lines.append(f"- Inputs: {self._format_plan_value(plan.get('inputs'))}")
            lines.append(f"- Preprocess: {self._format_plan_value(plan.get('preprocess'))}")
            lines.append(f"- Dimensionality Reduction: {self._format_plan_value(plan.get('dim_reduction'))}")
            lines.append(
                f"- Algorithm: {self._format_plan_value(plan.get('model_or_algorithm'))} "
                f"({self._format_plan_value(plan.get('algorithm_params'))})"
            )
            lines.append(f"- Scoring: {self._format_plan_value(plan.get('scoring'))}")
            lines.append(f"- Output Targets: {self._format_plan_value(plan.get('output_targets'))}")
            lines.append(
                f"- Reuse: {'yes' if row.get('reused_previous_plan') else 'no'}"
                + (
                    f" (source [Card {row.get('source_note_id')}])"
                    if row.get("source_note_id")
                    else ""
                )
            )
            if row.get("changed"):
                lines.append(f"- Change Note: {row.get('change_note') or '(no change note provided)'}")
            lines.append("")

        protocol_payload = {
            "enabled": True,
            "total_plans": len(deduped),
            "rows": [
                {
                    "note_id": row.get("note_id"),
                    "metric_names": row.get("metric_names"),
                    "metric_family": row.get("metric_family"),
                    "input_signature": row.get("input_signature"),
                    "reused_previous_plan": row.get("reused_previous_plan"),
                    "source_note_id": row.get("source_note_id"),
                    "changed": row.get("changed"),
                    "change_note": row.get("change_note"),
                    "plan": row.get("plan") if isinstance(row.get("plan"), dict) else {},
                }
                for row in deduped
            ],
        }
        return "\n".join(lines).strip() + "\n", protocol_payload

    def _group_report_outline_evidence_ids(
        self,
        evidence_cards: List[Dict[str, Any]],
    ) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {
            "all": [],
            "glossary": [],
            "execution": [],
            "metric": [],
            "method": [],
            "finding": [],
            "artifact": [],
            "remaining": [],
        }
        for card in evidence_cards:
            note_id = str(card.get("note_id", "")).strip()
            if not note_id:
                continue
            grouped["all"].append(note_id)
            tags = [str(x).strip().lower() for x in (card.get("tags") or [])]
            if "card:glossary" in tags:
                grouped["glossary"].append(note_id)
            elif "card:execution" in tags:
                grouped["execution"].append(note_id)
            elif "card:metric" in tags:
                grouped["metric"].append(note_id)
            elif "card:method" in tags:
                grouped["method"].append(note_id)
            elif "card:finding" in tags:
                grouped["finding"].append(note_id)
            elif "card:artifact" in tags:
                grouped["artifact"].append(note_id)
            else:
                grouped["remaining"].append(note_id)
        for key in list(grouped.keys()):
            grouped[key] = self._uniq_str_list(grouped[key])
        return grouped

    def _build_report_outline_fallback(
        self,
        task_title: str,
        evidence_cards: List[Dict[str, Any]],
        *,
        style_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        profile = style_profile or self._get_report_style_profile()
        template = str(profile.get("template", "")).strip().lower()
        grouped = self._group_report_outline_evidence_ids(evidence_cards)
        evidence_ids = grouped["all"]
        glossary_ids = grouped["glossary"]
        execution_ids = grouped["execution"]
        metric_ids = grouped["metric"]
        method_ids = grouped["method"]
        finding_ids = grouped["finding"]
        artifact_ids = grouped["artifact"]
        remaining_ids = grouped["remaining"]

        if template == "fixed_imrad":
            return {
                "title": f"{task_title} - Experimental Results",
                "chapters": [
                    {
                        "chapter_id": 1,
                        "title": "Background and Objective",
                        "goals": [
                            "State objective, task setting, and evidence scope without introducing unsupported claims."
                        ],
                        "candidate_evidence": self._uniq_str_list(glossary_ids + execution_ids + remaining_ids),
                    },
                    {
                        "chapter_id": 2,
                        "title": "Experimental Setup and Methods",
                        "goals": ["Describe datasets, preprocessing, and methods grounded in evidence."],
                        "candidate_evidence": self._uniq_str_list(method_ids + execution_ids + glossary_ids),
                    },
                    {
                        "chapter_id": 3,
                        "title": "Quantitative Results",
                        "goals": [
                            "Report core metrics and quantitative comparisons with explicit evidence citations."
                        ],
                        "candidate_evidence": self._uniq_str_list(metric_ids + finding_ids + execution_ids),
                    },
                    {
                        "chapter_id": 4,
                        "title": "Visual Evidence and Interpretation",
                        "goals": ["Interpret figures/artifacts and connect them to quantitative findings."],
                        "candidate_evidence": self._uniq_str_list(artifact_ids + finding_ids + metric_ids),
                    },
                    {
                        "chapter_id": 5,
                        "title": "Limitations and Validity",
                        "goals": [
                            "State evidence gaps, conflicting observations, and methodological limitations."
                        ],
                        "candidate_evidence": self._uniq_str_list(remaining_ids + execution_ids + finding_ids),
                    },
                    {
                        "chapter_id": 6,
                        "title": "Conclusion",
                        "goals": ["Provide a conservative synthesis strictly bounded by available evidence."],
                        "candidate_evidence": self._uniq_str_list(evidence_ids),
                    },
                ],
            }

        chapters: List[Dict[str, Any]] = []
        if metric_ids:
            chapters.append(
                {
                    "chapter_id": 1,
                    "title": "Quantitative Metrics",
                    "goals": ["Report key quantitative metrics and their direct evidence cards."],
                    "candidate_evidence": self._uniq_str_list(metric_ids),
                }
            )
        if method_ids:
            chapters.append(
                {
                    "chapter_id": len(chapters) + 1,
                    "title": "Experimental Setup and Methods",
                    "goals": ["Describe datasets, methods, and execution setup."],
                    "candidate_evidence": self._uniq_str_list(method_ids),
                }
            )
        if finding_ids or remaining_ids:
            chapters.append(
                {
                    "chapter_id": len(chapters) + 1,
                    "title": "Main Findings",
                    "goals": ["Summarize key quantitative and qualitative results."],
                    "candidate_evidence": self._uniq_str_list(finding_ids + remaining_ids),
                }
            )
        if artifact_ids:
            chapters.append(
                {
                    "chapter_id": len(chapters) + 1,
                    "title": "Figures and Artifacts",
                    "goals": ["Explain figure evidence and generated artifacts."],
                    "candidate_evidence": self._uniq_str_list(artifact_ids),
                }
            )
        if not chapters:
            chapters.append(
                {
                    "chapter_id": 1,
                    "title": "Experimental Results",
                    "goals": ["Provide a grounded experimental summary."],
                    "candidate_evidence": self._uniq_str_list(evidence_ids),
                }
            )

        return {
            "title": f"{task_title} - Experimental Results",
            "chapters": chapters,
        }

    def _compose_outline_with_fixed_chapters(
        self,
        *,
        dynamic_chapters: List[Dict[str, Any]],
        evidence_cards: List[Dict[str, Any]],
        style_profile: Dict[str, Any],
        max_total_chapters: int,
    ) -> List[Dict[str, Any]]:
        grouped = self._group_report_outline_evidence_ids(evidence_cards)
        note_map = {
            str(card.get("note_id", "")).strip(): card
            for card in evidence_cards
            if isinstance(card, dict) and str(card.get("note_id", "")).strip()
        }
        paper_ids = self._uniq_str_list(
            [
                note_id
                for note_id in grouped["all"]
                if self._select_public_paper_source(note_map.get(note_id) or {})
                and self._note_report_paper_eligible(note_map.get(note_id) or {})
            ]
        )
        method_paper_ids = self._uniq_str_list(
            [
                note_id
                for note_id in grouped["all"]
                if self._note_is_method_paper(note_map.get(note_id) or {})
            ]
        )
        all_ids = set(grouped["all"])
        force_background = bool(style_profile.get("force_fixed_background", True))
        force_conclusion = bool(style_profile.get("force_fixed_conclusion", True))

        middle_chapters: List[Dict[str, Any]] = []
        for chapter in dynamic_chapters:
            if not isinstance(chapter, dict):
                continue
            title = str(chapter.get("title", "")).strip()
            if not title:
                continue
            role = self._infer_chapter_role(title)
            if force_background and role == "background":
                continue
            if force_conclusion and role == "conclusion":
                continue
            goals = self._uniq_str_list(chapter.get("goals") or [])
            candidate = self._uniq_str_list(chapter.get("candidate_evidence") or [])
            candidate = [nid for nid in candidate if nid in all_ids]
            middle_chapters.append(
                {
                    "title": title,
                    "goals": goals[:5],
                    "candidate_evidence": self._uniq_str_list(candidate + paper_ids + method_paper_ids),
                }
            )

        reserved_slots = int(force_background) + int(force_conclusion)
        effective_total = max(max_total_chapters, reserved_slots + 1)
        max_middle = max(1, effective_total - reserved_slots)
        if len(middle_chapters) > max_middle:
            middle_chapters = middle_chapters[:max_middle]

        if not middle_chapters:
            middle_evidence = self._uniq_str_list(
                grouped["metric"] + grouped["finding"] + grouped["artifact"] + grouped["remaining"] + grouped["execution"]
            ) or self._uniq_str_list(grouped["all"])
            middle_chapters = [
                {
                    "title": "Quantitative Results",
                    "goals": [
                        "Report core quantitative findings and comparisons with explicit evidence citations."
                    ],
                    "candidate_evidence": middle_evidence,
                }
            ]

        chapters: List[Dict[str, Any]] = []
        if force_background:
            background_evidence = self._uniq_str_list(
                grouped["glossary"] + grouped["execution"] + grouped["method"] + grouped["remaining"]
            ) or self._uniq_str_list(grouped["all"])
            chapters.append(
                {
                    "title": "Background and Objective",
                    "goals": [
                        "State task scope, dataset context, and terminology only.",
                        "Avoid reporting quantitative outcome values in this chapter.",
                    ],
                    "candidate_evidence": self._uniq_str_list(background_evidence + paper_ids + method_paper_ids),
                }
            )

        chapters.extend(middle_chapters)

        if force_conclusion:
            conclusion_evidence = self._uniq_str_list(
                grouped["metric"]
                + grouped["finding"]
                + grouped["artifact"]
                + grouped["execution"]
                + paper_ids
                + grouped["remaining"]
            ) or self._uniq_str_list(grouped["all"])
            chapters.append(
                {
                    "title": "Conclusion",
                    "goals": [
                        "Provide a conservative synthesis strictly bounded by available evidence.",
                        "Keep local experimental findings primary, and use paper citations only when they align with those findings as supporting context.",
                    ],
                    "candidate_evidence": self._uniq_str_list(conclusion_evidence + method_paper_ids),
                }
            )

        normalized: List[Dict[str, Any]] = []
        for i, chapter in enumerate(chapters, start=1):
            normalized.append(
                {
                    "chapter_id": i,
                    "title": str(chapter.get("title", "")).strip() or f"Chapter {i}",
                    "goals": self._uniq_str_list(chapter.get("goals") or [])[:5],
                    "candidate_evidence": self._uniq_str_list(chapter.get("candidate_evidence") or []),
                }
            )
        return normalized

    def _review_report_outline_payload(
        self,
        *,
        outline_payload: Dict[str, Any],
        evidence_cards: List[Dict[str, Any]],
        style_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        outline = dict(outline_payload or {})
        profile = style_profile or outline.get("style_profile") or self._get_report_style_profile()
        all_ids = {
            str(card.get("note_id", "")).strip()
            for card in evidence_cards
            if str(card.get("note_id", "")).strip()
        }
        chapters_in = list(outline.get("chapters") or [])
        normalized: List[Dict[str, Any]] = []
        role_conflicts: List[str] = []

        for idx, chapter in enumerate(chapters_in, start=1):
            if not isinstance(chapter, dict):
                continue
            title = str(chapter.get("title", "")).strip() or f"Chapter {idx}"
            role = self._infer_chapter_role(title)
            candidate = self._uniq_str_list(chapter.get("candidate_evidence") or [])
            candidate = [note_id for note_id in candidate if note_id in all_ids]
            goals = self._uniq_str_list(chapter.get("goals") or [])[:5]
            normalized.append(
                {
                    "chapter_id": idx,
                    "title": title,
                    "goals": goals,
                    "candidate_evidence": candidate,
                }
            )
            if role == "conclusion" and idx != len(chapters_in):
                role_conflicts.append(f"conclusion_not_last:{title}")
            if role == "background" and idx != 1:
                role_conflicts.append(f"background_not_first:{title}")

        chapters = normalized
        grouped = self._group_report_outline_evidence_ids(evidence_cards)
        note_map = {
            str(card.get("note_id", "")).strip(): card
            for card in evidence_cards
            if isinstance(card, dict) and str(card.get("note_id", "")).strip()
        }
        method_paper_ids = self._uniq_str_list(
            [
                note_id
                for note_id, note in note_map.items()
                if self._note_is_method_paper(note)
            ]
        )
        paper_ids = self._uniq_str_list(
            [
                note_id
                for note_id, note in note_map.items()
                if self._select_public_paper_source(note)
                and self._note_report_paper_eligible(note)
            ]
        )
        local_result_ids = self._uniq_str_list(
            grouped["metric"]
            + grouped["finding"]
            + grouped["artifact"]
            + grouped["execution"]
            + grouped["remaining"]
        )
        if paper_ids:
            for chapter in chapters:
                role = self._infer_chapter_role(str(chapter.get("title", "")))
                if role in {"background", "methods", "conclusion"}:
                    chapter["candidate_evidence"] = self._uniq_str_list(
                        list(chapter.get("candidate_evidence") or []) + paper_ids + method_paper_ids
                    )
        conclusion_local_evidence_added: List[str] = []
        for chapter in chapters:
            role = self._infer_chapter_role(str(chapter.get("title", "")))
            if role != "conclusion":
                continue
            current_ids = list(chapter.get("candidate_evidence") or [])
            has_local = any(note_id in local_result_ids for note_id in current_ids)
            if has_local or not local_result_ids:
                continue
            additions = [note_id for note_id in local_result_ids if note_id not in current_ids][:4]
            if not additions:
                continue
            chapter["candidate_evidence"] = self._uniq_str_list(current_ids + additions)
            conclusion_local_evidence_added.extend(additions)

        covered: Set[str] = set()
        for chapter in chapters:
            for note_id in chapter.get("candidate_evidence", []):
                if note_id in all_ids:
                    covered.add(note_id)

        uncovered = sorted(all_ids - covered)
        reassigned_uncovered: List[str] = []
        if uncovered and chapters:
            target_idx = len(chapters) - 1
            for idx, chapter in enumerate(chapters):
                if self._infer_chapter_role(str(chapter.get("title", ""))) == "results":
                    target_idx = idx
                    break
            if target_idx == len(chapters) - 1 and len(chapters) >= 2:
                last_role = self._infer_chapter_role(str(chapters[-1].get("title", "")))
                if last_role == "conclusion":
                    target_idx = len(chapters) - 2
            reassigned_uncovered = list(uncovered)
            chapters[target_idx]["candidate_evidence"] = self._uniq_str_list(
                list(chapters[target_idx].get("candidate_evidence") or []) + reassigned_uncovered
            )
            covered = set(all_ids)
            uncovered = []

        coverage_rate = (len(covered) / len(all_ids) * 100.0) if all_ids else 0.0
        review_summary = {
            "role_conflicts": role_conflicts,
            "reassigned_uncovered_evidence": reassigned_uncovered,
            "coverage_repaired": bool(reassigned_uncovered),
            "conclusion_local_evidence_added": self._uniq_str_list(conclusion_local_evidence_added),
        }
        outline["chapters"] = chapters
        outline["total_evidence"] = len(all_ids)
        outline["covered_evidence"] = len(covered)
        outline["coverage_rate"] = coverage_rate
        outline["uncovered_evidence"] = uncovered
        outline["style_profile"] = profile
        outline["review"] = review_summary
        return outline
