from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.services.interpreter.protocols import (
    ReportArtifactOwner,
    ReportFlowServiceLike,
    ReportRenderServiceLike,
)
from app.services.interpreter.report.report_rounds import parse_report_round_limit

logger = logging.getLogger(__name__)


class ReportArtifactService:
    def __init__(
        self,
        owner: ReportArtifactOwner,
        *,
        flow_service: ReportFlowServiceLike,
        render_service: ReportRenderServiceLike,
    ) -> None:
        self.owner = owner
        self.flow_service = flow_service
        self.render_service = render_service

    @staticmethod
    def _report_debug(message: str) -> None:
        text = f"[report-debug] {message}"
        logger.info(text)
        print(text, flush=True)

    @staticmethod
    def _has_raw_card_marker(markdown: str) -> bool:
        return bool(
            re.search(
                r"\[\s*Card(?:\s+|[-:]+)\s*[^\]\s]+\s*\]",
                str(markdown or ""),
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _apply_report_repair_patches(
        *,
        report_markdown: str,
        patches: List[Dict[str, Any]],
        allowed_excerpts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        text = str(report_markdown or "")
        applied: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        allowed = [str(item) for item in (allowed_excerpts or []) if str(item).strip()]
        for index, patch in enumerate(patches or [], start=1):
            find_text = str(patch.get("find") or "")
            replace_text = str(patch.get("replace") or "")
            if not find_text.strip():
                skipped.append({**dict(patch), "skip_reason": "empty_find", "patch_index": index})
                continue
            if allowed:
                matching_allowed = [
                    (allowed_index, excerpt)
                    for allowed_index, excerpt in enumerate(allowed)
                    if find_text in excerpt
                ]
                if not matching_allowed:
                    skipped.append(
                        {
                            **dict(patch),
                            "skip_reason": "outside_judge_excerpt",
                            "patch_index": index,
                        }
                    )
                    continue
                unique_regions = [
                    (allowed_index, excerpt)
                    for allowed_index, excerpt in matching_allowed
                    if text.count(excerpt) == 1
                ]
                if len(unique_regions) != 1:
                    skipped.append(
                        {
                            **dict(patch),
                            "skip_reason": "allowed_excerpt_not_unique",
                            "match_count": len(unique_regions),
                            "patch_index": index,
                        }
                    )
                    continue
                allowed_index, excerpt = unique_regions[0]
                local_count = excerpt.count(find_text)
                if local_count != 1:
                    skipped.append(
                        {
                            **dict(patch),
                            "skip_reason": "find_not_unique_in_allowed_excerpt",
                            "match_count": local_count,
                            "patch_index": index,
                        }
                    )
                    continue
                if find_text == replace_text:
                    skipped.append({**dict(patch), "skip_reason": "no_change", "patch_index": index})
                    continue
                repaired_excerpt = excerpt.replace(find_text, replace_text, 1)
                text = text.replace(excerpt, repaired_excerpt, 1)
                allowed[allowed_index] = repaired_excerpt
                applied.append({**dict(patch), "patch_index": index})
                continue

            count = text.count(find_text)
            if count != 1:
                skipped.append(
                    {
                        **dict(patch),
                        "skip_reason": "find_not_unique",
                        "match_count": count,
                        "patch_index": index,
                    }
                )
                continue
            if find_text == replace_text:
                skipped.append({**dict(patch), "skip_reason": "no_change", "patch_index": index})
                continue
            text = text.replace(find_text, replace_text, 1)
            applied.append({**dict(patch), "patch_index": index})
        return {
            "report_markdown": text,
            "applied": applied,
            "skipped": skipped,
            "changed": text != str(report_markdown or ""),
        }

    @staticmethod
    def _global_judge_issue_rows(global_judge_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        raw_issues = global_judge_payload.get("document_issues")
        if isinstance(raw_issues, list):
            for index, item in enumerate(raw_issues, start=1):
                if not isinstance(item, dict):
                    continue
                issue_id = str(item.get("issue_id") or f"global-issue-{index}").strip()
                problem = str(item.get("problem") or item.get("issue") or "").strip()
                required_change = str(item.get("required_change") or item.get("fix") or "").strip()
                exact_excerpt = str(item.get("exact_excerpt") or item.get("excerpt") or "")
                rows.append(
                    {
                        "issue_id": issue_id,
                        "chapter_title": str(item.get("chapter_title") or "").strip(),
                        "exact_excerpt": exact_excerpt,
                        "problem": problem,
                        "required_change": required_change,
                        "severity": str(item.get("severity") or "major").strip(),
                    }
                )
        if rows:
            return rows

        for index, issue in enumerate(global_judge_payload.get("document_level_issues") or [], start=1):
            text = str(issue or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "issue_id": f"global-issue-{index}",
                    "chapter_title": "",
                    "exact_excerpt": "",
                    "problem": text,
                    "required_change": "",
                    "severity": "major",
                }
            )
        return rows

    @staticmethod
    def _markdown_section_for_issue(report_markdown: str, issue: Dict[str, Any]) -> str:
        text = str(report_markdown or "")
        exact_excerpt = str(issue.get("exact_excerpt") or "").strip()
        if exact_excerpt and exact_excerpt in text:
            offset = text.find(exact_excerpt)
        else:
            chapter_title = str(issue.get("chapter_title") or "").strip()
            offset = -1
            if chapter_title:
                heading_pattern = re.compile(
                    rf"(?im)^##\s+{re.escape(chapter_title)}\s*$"
                )
                match = heading_pattern.search(text)
                if match:
                    offset = match.start()
            if offset < 0:
                return exact_excerpt

        headings = list(re.finditer(r"(?m)^##\s+.+$", text))
        if not headings:
            return text
        section_start = 0
        section_end = len(text)
        for index, heading in enumerate(headings):
            if heading.start() <= offset:
                section_start = heading.start()
                section_end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            else:
                break
        return text[section_start:section_end].strip()

    @staticmethod
    def _global_judge_layered_pass(global_judge_payload: Dict[str, Any], *, dim_min: int, overall_min: int) -> bool:
        scores = global_judge_payload.get("dimension_scores")
        if not isinstance(scores, dict):
            return False
        try:
            values = [float(scores.get(key) or 0.0) for key in ("faithfulness", "citation_integrity", "readability", "structure_completeness")]
            overall = float(global_judge_payload.get("overall_score") or 0.0)
        except (TypeError, ValueError):
            return False
        return all(value >= float(dim_min) for value in values) and overall >= float(overall_min)

    def _run_public_report_repair_loop(
        self,
        *,
        task_title: str,
        task_description: str,
        public_markdown: str,
        chapter_judge_results: List[Dict[str, Any]],
        citation_totals: Dict[str, Any],
        rhetoric_totals: Dict[str, Any],
        figure_usage: Dict[str, Any],
        judge_enabled: bool,
    ) -> Dict[str, Any]:
        max_rounds = parse_report_round_limit(
            os.getenv("REPORT_JUDGE_MAX_REPAIR_ROUNDS"),
            default=4,
            maximum=10,
        )
        current_markdown = str(public_markdown or "")
        repair_history: List[Dict[str, Any]] = []
        skipped_accumulator: List[Dict[str, Any]] = []
        global_judge_payload: Dict[str, Any]
        global_judge_seconds = 0.0

        def run_global_judge(round_index: int) -> Dict[str, Any]:
            nonlocal global_judge_seconds
            if not judge_enabled:
                return {
                    "pass": True,
                    "judge_status": "disabled",
                    "overall_score": None,
                    "dimension_scores": {},
                    "document_issues": [],
                    "document_level_issues": [],
                    "priority_fix_order": [],
                    "confidence": 0.0,
                    "contract": {
                        "schema": "report_judge.global.v1",
                        "status": "disabled",
                        "parse_error": None,
                    },
                }
            try:
                judge_start = time.perf_counter()
                judged = self.owner.report_judge_service.judge_global(
                    task_title=task_title,
                    task_description=task_description,
                    report_markdown=current_markdown,
                    chapter_judge_results=chapter_judge_results,
                    citation_totals=citation_totals,
                    rhetoric_totals=rhetoric_totals,
                    figure_usage=figure_usage or {},
                    timeout_seconds=self.flow_service.report_global_judge_timeout_seconds(),
                )
                global_judge_seconds += time.perf_counter() - judge_start
                return judged.model_dump(by_alias=True)
            except Exception as e:
                logger.warning("Global report judge failed during repair round %s: %s", round_index, e)
                return {
                    "pass": False,
                    "judge_status": "llm_error",
                    "overall_score": 0.0,
                    "dimension_scores": {},
                    "document_issues": [],
                    "document_level_issues": [str(e)],
                    "priority_fix_order": ["Retry global judge after report generation stabilizes."],
                    "confidence": 0.0,
                    "contract": {
                        "schema": "report_judge.global.v1",
                        "status": "llm_error",
                        "parse_error": str(e),
                    },
                }

        global_judge_payload = run_global_judge(0)
        dim_min = int(getattr(self.owner.report_judge_service, "dim_min", 70) or 70)
        overall_min = int(getattr(self.owner.report_judge_service, "overall_min", 75) or 75)
        final_passed = bool(global_judge_payload.get("pass")) and self._global_judge_layered_pass(
            global_judge_payload,
            dim_min=dim_min,
            overall_min=overall_min,
        )
        self._report_debug(
            "ReportRepair initial judge "
            f"pass={global_judge_payload.get('pass')} "
            f"overall={global_judge_payload.get('overall_score')} "
            f"max_rounds={max_rounds}"
        )

        for round_index in range(1, max_rounds + 1):
            if final_passed or not judge_enabled:
                break
            issue_rows = self._global_judge_issue_rows(global_judge_payload)
            if not issue_rows:
                repair_history.append(
                    {
                        "round": round_index,
                        "status": "no_repairable_issues",
                        "global_judge": global_judge_payload,
                        "applied": [],
                        "skipped": [],
                    }
                )
                break
            grouped_issues: List[Dict[str, Any]] = []
            for issue in issue_rows:
                section_markdown = self._markdown_section_for_issue(current_markdown, issue)
                if not section_markdown:
                    continue
                for group in grouped_issues:
                    if group["section_markdown"] == section_markdown:
                        group["issues"].append(issue)
                        break
                else:
                    grouped_issues.append({"section_markdown": section_markdown, "issues": [issue]})

            repair_payloads: List[Dict[str, Any]] = []
            applied: List[Dict[str, Any]] = []
            skipped: List[Dict[str, Any]] = []
            for group in grouped_issues:
                section_markdown = str(group.get("section_markdown") or "")
                section_issues = list(group.get("issues") or [])
                repair_payload = self.owner.report_judge_service.build_global_report_repair_patches(
                    task_title=task_title,
                    task_description=task_description,
                    report_markdown=section_markdown,
                    global_judge=global_judge_payload,
                    judge_issues=section_issues,
                    previous_failures=skipped_accumulator[-20:],
                    timeout_seconds=self.flow_service.report_global_judge_timeout_seconds(),
                )
                repair_payloads.append(
                    {
                        "section_markdown_chars": len(section_markdown),
                        "issue_ids": [
                            str(issue.get("issue_id") or "")
                            for issue in section_issues
                            if str(issue.get("issue_id") or "").strip()
                        ],
                        "payload": repair_payload,
                    }
                )
                patch_result = self._apply_report_repair_patches(
                    report_markdown=current_markdown,
                    patches=list(repair_payload.get("patches") or []),
                    allowed_excerpts=[section_markdown],
                )
                current_markdown = str(patch_result.get("report_markdown") or current_markdown)
                applied.extend(list(patch_result.get("applied") or []))
                skipped.extend(list(patch_result.get("skipped") or []))
            skipped_accumulator.extend(skipped)
            repair_history.append(
                {
                    "round": round_index,
                    "status": "patched" if applied else "no_patch_applied",
                    "global_judge": global_judge_payload,
                    "issues": issue_rows,
                    "repair_payload": {"local_repairs": repair_payloads},
                    "applied": applied,
                    "skipped": skipped,
                }
            )
            self._report_debug(
                "ReportRepair round "
                f"round={round_index} applied={len(applied)} skipped={len(skipped)}"
            )
            if not applied:
                break
            global_judge_payload = run_global_judge(round_index)
            final_passed = bool(global_judge_payload.get("pass")) and self._global_judge_layered_pass(
                global_judge_payload,
                dim_min=dim_min,
                overall_min=overall_min,
            )

        repair_exhausted = bool(judge_enabled and not final_passed and len(repair_history) >= max_rounds)
        return {
            "markdown": current_markdown,
            "global_judge": global_judge_payload,
            "global_judge_seconds": global_judge_seconds,
            "history": repair_history,
            "rounds": len(repair_history),
            "max_rounds": max_rounds,
            "final_passed": final_passed,
            "repair_exhausted": repair_exhausted,
            "unresolved_issues": self._global_judge_issue_rows(global_judge_payload) if not final_passed else [],
        }

    def write_report_runtime_contract(
        self,
        *,
        output_dir: Path,
        chapter_outputs: List[Dict[str, Any]],
        report_judge_summary: Dict[str, Any],
        pipeline_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        report_dir = self.flow_service.report_output_dir(output_dir)
        runtime_root = report_dir / "report_runtime"
        chapters_root = runtime_root / "chapters"
        global_root = runtime_root / "global"
        chapters_root.mkdir(parents=True, exist_ok=True)
        global_root.mkdir(parents=True, exist_ok=True)

        chapter_entries: List[Dict[str, Any]] = []
        ordered = sorted(
            chapter_outputs,
            key=lambda item: int(item.get("chapter_id") or 0),
        )
        for chapter in ordered:
            chapter_id = int(chapter.get("chapter_id") or 0)
            chapter_dir = chapters_root / f"chapter_{chapter_id:02d}"
            judge_dir = chapter_dir / "judge"
            rewrite_dir = chapter_dir / "rewrite"
            chapter_dir.mkdir(parents=True, exist_ok=True)
            judge_dir.mkdir(parents=True, exist_ok=True)
            rewrite_dir.mkdir(parents=True, exist_ok=True)

            draft_path = chapter_dir / "draft.md"
            final_path = chapter_dir / "final.md"
            chapter_manifest_path = chapter_dir / "manifest.json"
            judge_final_path = judge_dir / "final.json"
            rewrite_history_path = rewrite_dir / "history.json"

            draft_path.write_text(str(chapter.get("draft_markdown") or ""), encoding="utf-8")
            final_path.write_text(str(chapter.get("content_markdown") or ""), encoding="utf-8")
            with open(judge_final_path, "w", encoding="utf-8") as f:
                json.dump(chapter.get("judge_result") or {}, f, ensure_ascii=False, indent=2)
            with open(rewrite_history_path, "w", encoding="utf-8") as f:
                json.dump(chapter.get("rewrite_history") or [], f, ensure_ascii=False, indent=2)

            manifest_payload = {
                "chapter_id": chapter_id,
                "chapter_title": chapter.get("chapter_title"),
                "chapter_role": chapter.get("chapter_role", "other"),
                "draft_path": draft_path.relative_to(output_dir).as_posix(),
                "final_path": final_path.relative_to(output_dir).as_posix(),
                "judge_final_path": judge_final_path.relative_to(output_dir).as_posix(),
                "rewrite_history_path": rewrite_history_path.relative_to(output_dir).as_posix(),
                "timing": chapter.get("timing") or {},
                "timing_v1": chapter.get("timing_v1") or {},
                "contracts": chapter.get("contracts") or {},
                "updated_at": datetime.now().isoformat(),
            }
            with open(chapter_manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest_payload, f, ensure_ascii=False, indent=2)

            chapter_entries.append(
                {
                    "chapter_id": chapter_id,
                    "root": chapter_dir.relative_to(output_dir).as_posix(),
                    "draft_path": draft_path.relative_to(output_dir).as_posix(),
                    "final_path": final_path.relative_to(output_dir).as_posix(),
                    "manifest_path": chapter_manifest_path.relative_to(output_dir).as_posix(),
                    "judge_final_path": judge_final_path.relative_to(output_dir).as_posix(),
                    "rewrite_history_path": rewrite_history_path.relative_to(output_dir).as_posix(),
                }
            )

        global_judge_path = global_root / "judge.json"
        global_summary_path = global_root / "summary.json"
        global_timing_path = global_root / "timing.json"
        global_contracts_path = global_root / "contracts.json"
        with open(global_judge_path, "w", encoding="utf-8") as f:
            json.dump(report_judge_summary.get("global") or {}, f, ensure_ascii=False, indent=2)
        with open(global_summary_path, "w", encoding="utf-8") as f:
            json.dump(report_judge_summary, f, ensure_ascii=False, indent=2)
        with open(global_timing_path, "w", encoding="utf-8") as f:
            json.dump(pipeline_meta.get("timing") or {}, f, ensure_ascii=False, indent=2)
        with open(global_contracts_path, "w", encoding="utf-8") as f:
            json.dump(pipeline_meta.get("contracts") or {}, f, ensure_ascii=False, indent=2)

        contract_payload = {
            "version": "report_contract_v1",
            "generated_at": datetime.now().isoformat(),
            "root": runtime_root.relative_to(output_dir).as_posix(),
            "chapters_dir": chapters_root.relative_to(output_dir).as_posix(),
            "global_dir": global_root.relative_to(output_dir).as_posix(),
            "chapters": chapter_entries,
            "global": {
                "judge_path": global_judge_path.relative_to(output_dir).as_posix(),
                "summary_path": global_summary_path.relative_to(output_dir).as_posix(),
                "timing_path": global_timing_path.relative_to(output_dir).as_posix(),
                "contracts_path": global_contracts_path.relative_to(output_dir).as_posix(),
            },
        }
        contract_path = runtime_root / "contract.json"
        with open(contract_path, "w", encoding="utf-8") as f:
            json.dump(contract_payload, f, ensure_ascii=False, indent=2)
        contract_payload["contract_path"] = contract_path.relative_to(output_dir).as_posix()
        return contract_payload

    def write_report_artifacts(
        self,
        *,
        task_title: str,
        task_description: str,
        outline: Dict[str, Any],
        chapter_outputs: List[Dict[str, Any]],
        report_markdown: str,
        references: List[str],
        appendix_figures: Optional[List[str]] = None,
        dedupe_audit: Optional[Dict[str, Any]] = None,
        figure_usage: Optional[Dict[str, Any]] = None,
        reproducibility_protocol: Optional[Dict[str, Any]] = None,
        report_judge_summary: Optional[Dict[str, Any]] = None,
        pipeline_meta: Optional[Dict[str, Any]] = None,
        report_internal_markdown: Optional[str] = None,
        report_public_markdown: Optional[str] = None,
        citation_map: Optional[Dict[str, int]] = None,
        bibliography_entries: Optional[List[Dict[str, Any]]] = None,
        chapter_citation_map: Optional[Dict[int, Dict[str, int]]] = None,
        chapter_bibliography_map: Optional[Dict[int, List[Dict[str, Any]]]] = None,
        research_payload: Optional[Dict[str, Any]] = None,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        output_dir = Path(self.owner.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_dir = self.flow_service.report_output_dir(output_dir)
        chapters_dir = report_dir / "chapters"
        chapters_dir.mkdir(parents=True, exist_ok=True)

        outline_path = report_dir / "report_outline.json"
        report_md_path = output_dir / "report.md"
        report_internal_md_path = output_dir / "report_internal.md"
        report_json_path = report_dir / "report.json"
        report_judge_summary_path = report_dir / "report_judge_summary.json"
        report_judge_summary_md_path = report_dir / "report_judge_summary.md"
        report_pipeline_meta_path = report_dir / "report_pipeline_meta.json"
        report_repair_history_path = report_dir / "report_runtime" / "global" / "repair" / "history.json"

        public_markdown = str(report_public_markdown if report_public_markdown is not None else report_markdown or "")
        internal_markdown = str(report_internal_markdown if report_internal_markdown is not None else report_markdown or "")
        citation_map_payload = {
            str(key): int(value)
            for key, value in dict(citation_map or {}).items()
            if str(key).strip()
        }
        bibliography_payload = [
            dict(entry)
            for entry in (bibliography_entries or [])
            if isinstance(entry, dict)
        ]
        chapter_citation_lookup: Dict[int, Dict[str, int]] = {}
        for key, value in dict(chapter_citation_map or {}).items():
            try:
                chapter_id = int(key)
            except (TypeError, ValueError):
                continue
            chapter_citation_lookup[chapter_id] = {
                str(note_id): int(index)
                for note_id, index in dict(value or {}).items()
                if str(note_id).strip()
            }
        chapter_bibliography_lookup: Dict[int, List[Dict[str, Any]]] = {}
        for key, value in dict(chapter_bibliography_map or {}).items():
            try:
                chapter_id = int(key)
            except (TypeError, ValueError):
                continue
            chapter_bibliography_lookup[chapter_id] = [
                dict(entry)
                for entry in (value or [])
                if isinstance(entry, dict)
            ]
        research_meta = dict(research_payload or {})
        report_binding_meta = self.flow_service.normalize_report_binding_payload(report_binding)

        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)

        chapter_artifacts: List[Dict[str, Any]] = []
        style_profile = outline.get("style_profile") if isinstance(outline, dict) else {}
        audit_summary = self.owner._summarize_report_audits(chapter_outputs=chapter_outputs)
        citation_audit_chapters = list(audit_summary.get("citation_by_chapter") or [])
        rhetoric_audit_chapters = list(audit_summary.get("rhetoric_by_chapter") or [])
        citation_totals = dict(audit_summary.get("citation_totals") or {})
        rhetoric_totals = dict(audit_summary.get("rhetoric_totals") or {})
        chapter_judge_files: List[Dict[str, Any]] = []
        judge_enabled_default = self.owner._read_bool_env("REPORT_JUDGE_ENABLED", default=True)
        if isinstance(report_judge_summary, dict):
            judge_summary_payload = dict(report_judge_summary)
        else:
            judge_summary_payload = self.owner._build_report_judge_summary(
                chapter_outputs=chapter_outputs,
                global_judge=None,
                judge_enabled=judge_enabled_default,
                citation_totals=citation_totals,
                rhetoric_totals=rhetoric_totals,
            )

        for chapter in chapter_outputs:
            chapter_id = int(chapter.get("chapter_id") or 0)
            chapter_path = chapters_dir / f"chapter_{chapter_id:02d}.md"
            chapter_meta_path = chapters_dir / f"chapter_{chapter_id:02d}.json"
            chapter_judge_path = chapters_dir / f"chapter_{chapter_id:02d}_judge.json"

            with open(chapter_path, "w", encoding="utf-8") as f:
                f.write(str(chapter.get("content_markdown", "")))
            core_numeric_claims = list(chapter.get("core_numeric_claims") or [])
            narrative_claims = list(chapter.get("narrative_claims") or [])
            policy_violations = list(chapter.get("policy_violations") or [])
            judge_result = chapter.get("judge_result")
            if not isinstance(judge_result, dict):
                judge_result = {}
            judge_rounds = list(chapter.get("judge_rounds") or [])
            chapter_judge_payload = {
                "chapter_id": chapter_id,
                "chapter_title": chapter.get("chapter_title"),
                "chapter_role": chapter.get("chapter_role", "other"),
                "judge_passed": bool(chapter.get("judge_passed", judge_result.get("pass", False))),
                "judge_result": judge_result,
                "judge_rounds": judge_rounds,
                "timing": chapter.get("timing") or {},
                "timing_v1": chapter.get("timing_v1") or {},
                "updated_at": datetime.now().isoformat(),
            }
            with open(chapter_judge_path, "w", encoding="utf-8") as f:
                json.dump(chapter_judge_payload, f, ensure_ascii=False, indent=2)
            chapter_judge_files.append(
                {
                    "chapter_id": chapter_id,
                    "path": chapter_judge_path.relative_to(output_dir).as_posix(),
                }
            )

            chapter_meta = {
                "chapter_id": chapter_id,
                "chapter_title": chapter.get("chapter_title"),
                "chapter_role": chapter.get("chapter_role", "other"),
                "candidate_evidence": chapter.get("candidate_evidence", []),
                "selected_evidence": chapter.get("selected_evidence", []),
                "selected_local_evidence": chapter.get("selected_local_evidence", []),
                "selected_paper_evidence": chapter.get("selected_paper_evidence", []),
                "selected_method_paper_ids": chapter.get("selected_method_paper_ids", []),
                "selected_supporting_paper_ids": chapter.get("selected_supporting_paper_ids", []),
                "local_evidence_count": chapter.get("local_evidence_count", 0),
                "paper_evidence_count": chapter.get("paper_evidence_count", 0),
                "supporting_paper_count": chapter.get("supporting_paper_count", 0),
                "method_paper_selected": chapter.get("method_paper_selected", False),
                "supporting_paper_selected": chapter.get("supporting_paper_selected", False),
                "paper_mix_summary": chapter.get("paper_mix_summary", {}),
                "reranked_evidence": chapter.get("reranked_evidence", []),
                "cited_urls": chapter.get("cited_urls", []),
                "evidence_count": chapter.get("evidence_count", 0),
                "section_figures": chapter.get("section_figures", []),
                "figure_hits": chapter.get("figure_hits", []),
                "figure_mode": chapter.get("figure_mode", ""),
                "composite_figure": chapter.get("composite_figure"),
                "composite_children": chapter.get("composite_children", []),
                "composite_layout": chapter.get("composite_layout"),
                "panel_labels": chapter.get("panel_labels", []),
                "figure_retrieval_trace": chapter.get("figure_retrieval_trace") or {},
                "source_node_ids": chapter.get("source_node_ids", []),
                "composite_caption": chapter.get("composite_caption") or "",
                "section_tables": chapter.get("section_tables", []),
                "table_hits": chapter.get("table_hits", []),
                "figure_candidates": chapter.get("figure_candidates", []),
                "table_candidates": chapter.get("table_candidates", []),
                "numeric_claim_count": chapter.get("numeric_claim_count", 0),
                "draft_markdown": chapter.get("draft_markdown", ""),
                "core_numeric_claims": core_numeric_claims,
                "narrative_claims": narrative_claims,
                "policy_violations": policy_violations,
                "style_profile": chapter.get("style_profile", style_profile or {}),
                "judge_passed": bool(chapter.get("judge_passed", judge_result.get("pass", False))),
                "judge_result": judge_result,
                "judge_rounds": judge_rounds,
                "rewrite_history": chapter.get("rewrite_history") or [],
                "timing": chapter.get("timing") or {},
                "timing_v1": chapter.get("timing_v1") or {},
                "citation_map": chapter_citation_lookup.get(chapter_id, {}),
                "bibliography_entries": chapter_bibliography_lookup.get(chapter_id, []),
                "updated_at": datetime.now().isoformat(),
            }
            with open(chapter_meta_path, "w", encoding="utf-8") as f:
                json.dump(chapter_meta, f, ensure_ascii=False, indent=2)
            chapter_artifacts.append(
                {
                    "chapter_id": chapter_id,
                    "path": chapter_path.relative_to(output_dir).as_posix(),
                    "meta_path": chapter_meta_path.relative_to(output_dir).as_posix(),
                    "judge_path": chapter_judge_path.relative_to(output_dir).as_posix(),
                }
            )

        with open(report_md_path, "w", encoding="utf-8") as f:
            f.write(public_markdown)
        with open(report_internal_md_path, "w", encoding="utf-8") as f:
            f.write(internal_markdown)

        judge_summary_payload["generated_at"] = datetime.now().isoformat()
        judge_summary_payload["chapter_judge_files"] = chapter_judge_files
        judge_summary_payload.setdefault("citation_totals", citation_totals)
        judge_summary_payload.setdefault("rhetoric_totals", rhetoric_totals)
        with open(report_judge_summary_path, "w", encoding="utf-8") as f:
            json.dump(judge_summary_payload, f, ensure_ascii=False, indent=2)

        with open(report_judge_summary_md_path, "w", encoding="utf-8") as f:
            f.write(self.owner._render_report_judge_summary_markdown(judge_summary_payload))

        pipeline_meta_payload = dict(pipeline_meta or {})
        repair_history = list(pipeline_meta_payload.get("report_repair_history") or [])
        report_repair_history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_repair_history_path, "w", encoding="utf-8") as f:
            json.dump(repair_history, f, ensure_ascii=False, indent=2)
        pipeline_meta_payload.setdefault("generated_at", datetime.now().isoformat())
        pipeline_meta_payload.setdefault(
            "judge_enabled",
            bool(judge_summary_payload.get("enabled", judge_enabled_default)),
        )
        pipeline_meta_payload.setdefault("chapter_count", len(chapter_outputs))
        if research_meta:
            pipeline_meta_payload["research"] = research_meta
        if any(
            report_binding_meta.get(key)
            for key in ("plan_id", "report_node_id", "report_node_name", "upstream_node_ids", "upstream_node_summaries")
        ):
            pipeline_meta_payload["plan_id"] = report_binding_meta.get("plan_id")
            pipeline_meta_payload["report_node_id"] = report_binding_meta.get("report_node_id")
            pipeline_meta_payload["report_node_name"] = report_binding_meta.get("report_node_name")
            pipeline_meta_payload["upstream_node_ids"] = list(report_binding_meta.get("upstream_node_ids") or [])
            pipeline_meta_payload["upstream_node_summaries"] = list(
                report_binding_meta.get("upstream_node_summaries") or []
            )
            pipeline_meta_payload["report_binding"] = report_binding_meta
        runtime_contract = self.write_report_runtime_contract(
            output_dir=output_dir,
            chapter_outputs=chapter_outputs,
            report_judge_summary=judge_summary_payload,
            pipeline_meta=pipeline_meta_payload,
        )
        pipeline_meta_payload["paths"] = {
            "report_md_path": report_md_path.relative_to(output_dir).as_posix(),
            "report_internal_md_path": report_internal_md_path.relative_to(output_dir).as_posix(),
            "report_json_path": report_json_path.relative_to(output_dir).as_posix(),
            "outline_path": outline_path.relative_to(output_dir).as_posix(),
            "report_judge_summary_path": report_judge_summary_path.relative_to(output_dir).as_posix(),
            "report_judge_summary_md_path": report_judge_summary_md_path.relative_to(output_dir).as_posix(),
            "report_runtime_contract_path": str(runtime_contract.get("contract_path", "")),
            "report_repair_history_path": report_repair_history_path.relative_to(output_dir).as_posix(),
        }
        pipeline_meta_payload["contract"] = runtime_contract
        with open(report_pipeline_meta_path, "w", encoding="utf-8") as f:
            json.dump(pipeline_meta_payload, f, ensure_ascii=False, indent=2)

        report_payload = {
            "title": outline.get("title"),
            "task_title": task_title,
            "task_description": task_description,
            "plan_id": report_binding_meta.get("plan_id"),
            "plan_title": report_binding_meta.get("plan_title"),
            "report_node_id": report_binding_meta.get("report_node_id"),
            "report_node_name": report_binding_meta.get("report_node_name"),
            "upstream_node_ids": list(report_binding_meta.get("upstream_node_ids") or []),
            "upstream_node_summaries": list(report_binding_meta.get("upstream_node_summaries") or []),
            "report_binding": report_binding_meta,
            "generated_at": datetime.now().isoformat(),
            "coverage": {
                "total_evidence": outline.get("total_evidence", 0),
                "covered_evidence": outline.get("covered_evidence", 0),
                "coverage_rate": outline.get("coverage_rate", 0.0),
                "uncovered_evidence": outline.get("uncovered_evidence", []),
            },
            "outline_path": outline_path.relative_to(output_dir).as_posix(),
            "chapters": chapter_artifacts,
            "references": references,
            "citation_map": citation_map_payload,
            "bibliography_entries": bibliography_payload,
            "research_note_ids": list(research_meta.get("research_note_ids") or []),
            "research": research_meta,
            "report_path": report_md_path.relative_to(output_dir).as_posix(),
            "report_internal_path": report_internal_md_path.relative_to(output_dir).as_posix(),
            "appendix_figures": list(appendix_figures or []),
            "figure_usage": figure_usage or {},
            "style_profile": style_profile or {},
            "citation_audit": {
                "by_chapter": citation_audit_chapters,
                "totals": citation_totals,
            },
            "rhetoric_audit": {
                "by_chapter": rhetoric_audit_chapters,
                "totals": rhetoric_totals,
            },
            "report_judge": judge_summary_payload,
            "report_repair": judge_summary_payload.get("public_report_repair") or {},
            "report_judge_summary_path": report_judge_summary_path.relative_to(output_dir).as_posix(),
            "report_judge_summary_md_path": report_judge_summary_md_path.relative_to(output_dir).as_posix(),
            "report_repair_history_path": report_repair_history_path.relative_to(output_dir).as_posix(),
            "report_pipeline_meta_path": report_pipeline_meta_path.relative_to(output_dir).as_posix(),
            "report_runtime_contract": runtime_contract,
            "report_runtime_contract_path": str(runtime_contract.get("contract_path", "")),
            "dedupe_audit": dedupe_audit or {},
            "reproducibility_protocol": reproducibility_protocol or {},
        }
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, ensure_ascii=False, indent=2)

        try:
            from .report_latex_export import export_report_to_latex

            export_manifest = export_report_to_latex(output_dir, rebuild_pdf=True)
            logger.info(
                "Report LaTeX export finished: status=%s | manifest=%s",
                export_manifest.get("status"),
                (output_dir / "report_latex" / "manifest.json").as_posix(),
            )
        except Exception as exc:
            logger.warning("Report LaTeX export skipped/failed: %s", exc)

        logger.info(
            "Reporter artifacts written: %s, %s, %s, %s, %s, %s, %s",
            report_md_path,
            report_internal_md_path,
            report_json_path,
            outline_path,
            report_judge_summary_path,
            report_pipeline_meta_path,
            runtime_contract.get("contract_path", ""),
        )
        return {
            "report_md_path": report_md_path.relative_to(output_dir).as_posix(),
            "report_internal_md_path": report_internal_md_path.relative_to(output_dir).as_posix(),
            "report_json_path": report_json_path.relative_to(output_dir).as_posix(),
            "outline_path": outline_path.relative_to(output_dir).as_posix(),
            "report_judge_summary_path": report_judge_summary_path.relative_to(output_dir).as_posix(),
            "report_judge_summary_md_path": report_judge_summary_md_path.relative_to(output_dir).as_posix(),
            "report_repair_history_path": report_repair_history_path.relative_to(output_dir).as_posix(),
            "report_pipeline_meta_path": report_pipeline_meta_path.relative_to(output_dir).as_posix(),
            "report_runtime_contract_path": str(runtime_contract.get("contract_path", "")),
        }

    def load_existing_report_chapter_outputs(
        self,
        *,
        output_dir: Path,
        style_profile: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        report_dir = self.flow_service.report_output_dir(output_dir)
        report_payload = self.flow_service.read_json_file(report_dir / "report.json")
        if not isinstance(report_payload, dict):
            report_payload = self.flow_service.read_json_file(output_dir / "report.json")
        if not isinstance(report_payload, dict):
            return []
        chapter_rows = report_payload.get("chapters")
        if not isinstance(chapter_rows, list):
            return []

        loaded: List[Dict[str, Any]] = []
        for item in chapter_rows:
            if not isinstance(item, dict):
                continue
            chapter_id = int(item.get("chapter_id") or 0)
            if chapter_id <= 0:
                continue

            chapter_path = self.flow_service.resolve_output_artifact_path(output_dir, item.get("path"))
            chapter_meta_path = self.flow_service.resolve_output_artifact_path(output_dir, item.get("meta_path"))
            chapter_judge_path = self.flow_service.resolve_output_artifact_path(output_dir, item.get("judge_path"))
            runtime_manifest_path = (
                report_dir / "report_runtime" / "chapters" / f"chapter_{chapter_id:02d}" / "manifest.json"
            )

            chapter_meta = self.flow_service.read_json_file(chapter_meta_path)
            if not isinstance(chapter_meta, dict):
                chapter_meta = {}
            chapter_judge_payload = self.flow_service.read_json_file(chapter_judge_path)
            if not isinstance(chapter_judge_payload, dict):
                chapter_judge_payload = {}
            runtime_manifest = self.flow_service.read_json_file(runtime_manifest_path)
            if not isinstance(runtime_manifest, dict):
                legacy_runtime_manifest_path = (
                    output_dir / "report_runtime" / "chapters" / f"chapter_{chapter_id:02d}" / "manifest.json"
                )
                runtime_manifest = self.flow_service.read_json_file(legacy_runtime_manifest_path)
                if not isinstance(runtime_manifest, dict):
                    runtime_manifest = {}

            content_markdown = ""
            try:
                if chapter_path.exists():
                    content_markdown = chapter_path.read_text(encoding="utf-8")
            except Exception:
                content_markdown = ""

            judge_result = chapter_meta.get("judge_result")
            if not isinstance(judge_result, dict):
                judge_result = chapter_judge_payload.get("judge_result")
            if not isinstance(judge_result, dict):
                judge_result = {}

            judge_rounds = chapter_meta.get("judge_rounds")
            if not isinstance(judge_rounds, list):
                judge_rounds = chapter_judge_payload.get("judge_rounds")
            if not isinstance(judge_rounds, list):
                judge_rounds = []

            rewrite_history = chapter_meta.get("rewrite_history")
            if not isinstance(rewrite_history, list):
                rewrite_history = []

            chapter_title = str(
                chapter_meta.get("chapter_title")
                or item.get("chapter_title")
                or f"Chapter {chapter_id}"
            ).strip() or f"Chapter {chapter_id}"
            chapter_role = str(
                chapter_meta.get("chapter_role")
                or self.owner._infer_chapter_role(chapter_title)
                or "other"
            ).strip() or "other"

            loaded.append(
                {
                    "chapter_id": chapter_id,
                    "chapter_title": chapter_title,
                    "chapter_role": chapter_role,
                    "draft_markdown": str(
                        chapter_meta.get("draft_markdown")
                        or content_markdown
                        or ""
                    ),
                    "content_markdown": content_markdown,
                    "candidate_evidence": list(chapter_meta.get("candidate_evidence") or []),
                    "selected_evidence": list(
                        chapter_meta.get("selected_evidence")
                        or chapter_meta.get("reranked_evidence")
                        or chapter_meta.get("candidate_evidence")
                        or []
                    ),
                    "selected_local_evidence": list(chapter_meta.get("selected_local_evidence") or []),
                    "selected_paper_evidence": list(chapter_meta.get("selected_paper_evidence") or []),
                    "reranked_evidence": list(chapter_meta.get("reranked_evidence") or []),
                    "selected_method_paper_ids": list(chapter_meta.get("selected_method_paper_ids") or []),
                    "selected_supporting_paper_ids": list(chapter_meta.get("selected_supporting_paper_ids") or []),
                    "local_evidence_count": int(chapter_meta.get("local_evidence_count") or 0),
                    "paper_evidence_count": int(chapter_meta.get("paper_evidence_count") or 0),
                    "supporting_paper_count": int(chapter_meta.get("supporting_paper_count") or 0),
                    "method_paper_selected": bool(chapter_meta.get("method_paper_selected", False)),
                    "supporting_paper_selected": bool(chapter_meta.get("supporting_paper_selected", False)),
                    "paper_mix_summary": (
                        dict(chapter_meta.get("paper_mix_summary"))
                        if isinstance(chapter_meta.get("paper_mix_summary"), dict)
                        else {}
                    ),
                    "cited_urls": list(chapter_meta.get("cited_urls") or []),
                    "evidence_count": int(chapter_meta.get("evidence_count") or 0),
                    "section_figures": list(chapter_meta.get("section_figures") or []),
                    "section_tables": list(chapter_meta.get("section_tables") or []),
                    "core_numeric_claims": list(chapter_meta.get("core_numeric_claims") or []),
                    "narrative_claims": list(chapter_meta.get("narrative_claims") or []),
                    "numeric_claim_count": int(chapter_meta.get("numeric_claim_count") or 0),
                    "figure_hits": list(chapter_meta.get("figure_hits") or chapter_meta.get("section_figures") or []),
                    "figure_mode": str(chapter_meta.get("figure_mode") or "").strip(),
                    "table_hits": list(chapter_meta.get("table_hits") or chapter_meta.get("section_tables") or []),
                    "policy_violations": list(chapter_meta.get("policy_violations") or []),
                    "style_profile": (
                        dict(chapter_meta.get("style_profile"))
                        if isinstance(chapter_meta.get("style_profile"), dict)
                        else dict(style_profile or {})
                    ),
                    "judge_result": judge_result,
                    "judge_rounds": judge_rounds,
                    "rewrite_history": rewrite_history,
                    "judge_passed": bool(
                        chapter_meta.get("judge_passed", judge_result.get("pass", False))
                    ),
                    "timing": chapter_meta.get("timing")
                    if isinstance(chapter_meta.get("timing"), dict)
                    else {},
                    "timing_v1": chapter_meta.get("timing_v1")
                    if isinstance(chapter_meta.get("timing_v1"), dict)
                    else {},
                    "contracts": runtime_manifest.get("contracts")
                    if isinstance(runtime_manifest.get("contracts"), dict)
                    else {},
                }
            )
        loaded.sort(key=lambda row: int(row.get("chapter_id") or 0))
        return loaded

    def finalize_report_pipeline_outputs(
        self,
        *,
        task_title: str,
        task_description: str,
        outline: Dict[str, Any],
        chapter_outputs: List[Dict[str, Any]],
        report_markdown: str,
        references: List[str],
        appendix_figures: List[str],
        figure_usage: Dict[str, Any],
        dedupe_audit: Dict[str, Any],
        reproducibility_protocol: Dict[str, Any],
        pipeline_start: float,
        notes_map: Optional[Dict[str, Dict[str, Any]]] = None,
        research_payload: Optional[Dict[str, Any]] = None,
        flow_meta: Optional[Dict[str, Any]] = None,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        audit_summary = self.owner._summarize_report_audits(chapter_outputs=chapter_outputs)
        citation_totals = dict(audit_summary.get("citation_totals") or {})
        rhetoric_totals = dict(audit_summary.get("rhetoric_totals") or {})
        judge_enabled = self.owner._read_bool_env("REPORT_JUDGE_ENABLED", default=True)
        chapter_judge_results: List[Dict[str, Any]] = []
        for chapter in chapter_outputs:
            judge_result = chapter.get("judge_result")
            if not isinstance(judge_result, dict):
                judge_result = {}
            timing = chapter.get("timing")
            if not isinstance(timing, dict):
                timing = {}
            chapter_judge_results.append(
                {
                    "chapter_id": int(chapter.get("chapter_id") or 0),
                    "chapter_title": chapter.get("chapter_title"),
                    "chapter_role": chapter.get("chapter_role", "other"),
                    "judge_passed": bool(chapter.get("judge_passed", judge_result.get("pass", False))),
                    "judge_result": judge_result,
                    "rewrite_rounds": int(timing.get("rewrite_rounds") or 0),
                }
            )

        global_judge_seconds = 0.0
        global_judge_payload: Dict[str, Any] = {
            "pass": True if not judge_enabled else False,
            "judge_status": "disabled" if not judge_enabled else "not_run",
            "overall_score": None if not judge_enabled else 0.0,
            "dimension_scores": {},
            "document_issues": [],
            "document_level_issues": [],
            "priority_fix_order": [],
            "confidence": 0.0,
            "contract": {
                "schema": "report_judge.global.v1",
                "status": "disabled" if not judge_enabled else "not_run",
                "parse_error": None,
            },
        }

        report_judge_summary = self.owner._build_report_judge_summary(
            chapter_outputs=chapter_outputs,
            global_judge=global_judge_payload,
            judge_enabled=judge_enabled,
            citation_totals=citation_totals,
            rhetoric_totals=rhetoric_totals,
        )
        pipeline_total_seconds = time.perf_counter() - pipeline_start
        timing_v1 = self.owner._build_pipeline_timing_v1(
            chapter_outputs=chapter_outputs,
            pipeline_total_seconds=pipeline_total_seconds,
            global_judge_seconds=global_judge_seconds,
        )
        timing_legacy = {
            "pipeline_total_seconds": timing_v1.get("pipeline", {}).get("total", 0.0),
            "chapter_generation_seconds": timing_v1.get("pipeline", {}).get("chapter_generation", 0.0),
            "chapter_judge_seconds": timing_v1.get("pipeline", {}).get("chapter_judge", 0.0),
            "chapter_rewrite_seconds": timing_v1.get("pipeline", {}).get("chapter_rewrite", 0.0),
            "chapter_rewrite_rounds": timing_v1.get("counts", {}).get("chapter_rewrite_rounds", 0),
            "global_judge_seconds": timing_v1.get("pipeline", {}).get("global_judge", 0.0),
        }
        chapter_contract_rows: List[Dict[str, Any]] = []
        generation_status_counts: Dict[str, int] = {}
        rewrite_status_counts: Dict[str, int] = {}
        for chapter in chapter_outputs:
            chapter_contracts = (
                chapter.get("contracts")
                if isinstance(chapter.get("contracts"), dict)
                else {}
            )
            generation_contract = (
                chapter_contracts.get("generation")
                if isinstance(chapter_contracts.get("generation"), dict)
                else {}
            )
            rewrite_rounds = (
                chapter_contracts.get("rewrite_rounds")
                if isinstance(chapter_contracts.get("rewrite_rounds"), list)
                else []
            )
            generation_status = str(generation_contract.get("status") or "missing")
            generation_status_counts[generation_status] = generation_status_counts.get(generation_status, 0) + 1
            rewrite_statuses: List[str] = []
            for row in rewrite_rounds:
                if not isinstance(row, dict):
                    continue
                status = str(row.get("status") or "missing")
                rewrite_statuses.append(status)
                rewrite_status_counts[status] = rewrite_status_counts.get(status, 0) + 1
            chapter_contract_rows.append(
                {
                    "chapter_id": int(chapter.get("chapter_id") or 0),
                    "chapter_title": chapter.get("chapter_title"),
                    "generation": generation_contract,
                    "rewrite_rounds": rewrite_rounds,
                    "judge_final": chapter_contracts.get("judge_final") or {},
                    "rewrite_statuses": rewrite_statuses,
                }
            )
        composite_chapter_rows: List[Dict[str, Any]] = []
        for chapter in chapter_outputs:
            composite_path = str(chapter.get("composite_figure") or "").strip()
            composite_chapter_rows.append(
                {
                    "chapter_id": int(chapter.get("chapter_id") or 0),
                    "chapter_title": chapter.get("chapter_title"),
                    "figure_mode": str(chapter.get("figure_mode") or "").strip(),
                    "section_figures": list(chapter.get("section_figures") or []),
                    "composite_figure": composite_path,
                    "composite_children": list(chapter.get("composite_children") or []),
                    "composite_layout": chapter.get("composite_layout"),
                    "panel_labels": list(chapter.get("panel_labels") or []),
                    "source_node_ids": list(chapter.get("source_node_ids") or []),
                    "figure_retrieval_trace": chapter.get("figure_retrieval_trace") or {},
                }
            )
        pipeline_meta = {
            "schema_version": "report_pipeline_meta.v1",
            "generated_at": datetime.now().isoformat(),
            "timing": timing_v1,
            "timing_legacy": timing_legacy,
            "judge": {
                "enabled": judge_enabled,
                "global": global_judge_payload,
                "chapter_stats": report_judge_summary.get("chapter_stats", {}),
            },
            "contracts": {
                "outline": outline.get("contract") if isinstance(outline.get("contract"), dict) else {},
                "global_judge": global_judge_payload.get("contract")
                if isinstance(global_judge_payload.get("contract"), dict)
                else {},
                "chapters": chapter_contract_rows,
                "chapter_generation_status_counts": generation_status_counts,
                "chapter_rewrite_status_counts": rewrite_status_counts,
            },
        }
        if composite_chapter_rows:
            pipeline_meta["figure_composites"] = {
                "chapter_count": len(composite_chapter_rows),
                "chapters": composite_chapter_rows,
            }
        if isinstance(flow_meta, dict) and flow_meta:
            pipeline_meta["report_flow"] = flow_meta

        public_view = self.render_service.build_public_report_view(
            report_markdown=report_markdown,
            chapter_outputs=chapter_outputs,
            notes_map=notes_map,
        )
        normalized_chapter_outputs = list(public_view.get("chapter_outputs") or chapter_outputs)
        public_markdown = str(public_view.get("public_markdown") or report_markdown)
        internal_markdown = str(public_view.get("internal_markdown") or report_markdown)
        repair_result = self._run_public_report_repair_loop(
            task_title=task_title,
            task_description=task_description,
            public_markdown=public_markdown,
            chapter_judge_results=chapter_judge_results,
            citation_totals=citation_totals,
            rhetoric_totals=rhetoric_totals,
            figure_usage=figure_usage or {},
            judge_enabled=judge_enabled,
        )
        public_markdown = str(repair_result.get("markdown") or public_markdown)
        sanitized_public_payload = self.render_service.sanitize_public_report_markdown(
            text=public_markdown,
            notes_map=notes_map,
            citation_map=public_view.get("citation_map") or {},
            bibliography_entries=public_view.get("bibliography_entries") or [],
        )
        sanitized_public_markdown = str(sanitized_public_payload.get("public_markdown") or public_markdown)
        public_sanitize_changed = sanitized_public_markdown != public_markdown
        public_markdown = sanitized_public_markdown
        public_view["citation_map"] = sanitized_public_payload.get("citation_map") or {}
        public_view["bibliography_entries"] = sanitized_public_payload.get("bibliography_entries") or []
        global_judge_payload = dict(repair_result.get("global_judge") or global_judge_payload)
        global_judge_seconds = float(global_judge_seconds or 0.0) + float(
            repair_result.get("global_judge_seconds") or 0.0
        )
        report_judge_summary = self.owner._build_report_judge_summary(
            chapter_outputs=normalized_chapter_outputs,
            global_judge=global_judge_payload,
            judge_enabled=judge_enabled,
            citation_totals=citation_totals,
            rhetoric_totals=rhetoric_totals,
        )
        report_judge_summary["public_report_repair"] = {
            "enabled": bool(judge_enabled),
            "rounds": int(repair_result.get("rounds") or 0),
            "max_rounds": int(repair_result.get("max_rounds") or 0),
            "final_passed": bool(repair_result.get("final_passed")),
            "repair_exhausted": bool(repair_result.get("repair_exhausted")),
            "unresolved_issues": list(repair_result.get("unresolved_issues") or []),
            "final_report_published": True,
        }
        report_judge_summary["public_report_sanitize"] = {
            "enabled": True,
            "changed": bool(public_sanitize_changed),
            "raw_card_markers_remaining": self._has_raw_card_marker(public_markdown),
        }
        report_judge_summary["final_public_document_passed"] = bool(repair_result.get("final_passed"))
        report_judge_summary["document_passed"] = bool(repair_result.get("final_passed"))
        report_judge_summary["document_passed_layered"] = bool(repair_result.get("final_passed"))
        pipeline_total_seconds = time.perf_counter() - pipeline_start
        timing_v1 = self.owner._build_pipeline_timing_v1(
            chapter_outputs=normalized_chapter_outputs,
            pipeline_total_seconds=pipeline_total_seconds,
            global_judge_seconds=global_judge_seconds,
        )
        timing_legacy = {
            "pipeline_total_seconds": timing_v1.get("pipeline", {}).get("total", 0.0),
            "chapter_generation_seconds": timing_v1.get("pipeline", {}).get("chapter_generation", 0.0),
            "chapter_judge_seconds": timing_v1.get("pipeline", {}).get("chapter_judge", 0.0),
            "chapter_rewrite_seconds": timing_v1.get("pipeline", {}).get("chapter_rewrite", 0.0),
            "chapter_rewrite_rounds": timing_v1.get("counts", {}).get("chapter_rewrite_rounds", 0),
            "global_judge_seconds": timing_v1.get("pipeline", {}).get("global_judge", 0.0),
        }
        pipeline_meta["timing"] = timing_v1
        pipeline_meta["timing_legacy"] = timing_legacy
        pipeline_meta["judge"] = {
            "enabled": judge_enabled,
            "global": global_judge_payload,
            "chapter_stats": report_judge_summary.get("chapter_stats", {}),
        }
        pipeline_meta["contracts"]["global_judge"] = (
            global_judge_payload.get("contract")
            if isinstance(global_judge_payload.get("contract"), dict)
            else {}
        )
        pipeline_meta["report_repair"] = dict(report_judge_summary.get("public_report_repair") or {})
        pipeline_meta["report_repair_history"] = list(repair_result.get("history") or [])
        pipeline_meta["public_report_sanitize"] = dict(
            report_judge_summary.get("public_report_sanitize") or {}
        )
        paths = self.write_report_artifacts(
            task_title=task_title,
            task_description=task_description,
            outline=outline,
            chapter_outputs=normalized_chapter_outputs,
            report_markdown=public_markdown,
            references=references,
            appendix_figures=appendix_figures,
            dedupe_audit=dedupe_audit,
            figure_usage=figure_usage,
            reproducibility_protocol=reproducibility_protocol,
            report_judge_summary=report_judge_summary,
            pipeline_meta=pipeline_meta,
            report_internal_markdown=internal_markdown,
            report_public_markdown=public_markdown,
            citation_map=public_view.get("citation_map") or {},
            bibliography_entries=public_view.get("bibliography_entries") or [],
            chapter_citation_map=public_view.get("chapter_citation_map") or {},
            chapter_bibliography_map=public_view.get("chapter_bibliography_map") or {},
            research_payload=research_payload,
            report_binding=report_binding,
        )
        return {
            "markdown": public_markdown,
            "internal_markdown": internal_markdown,
            "outline": outline,
            "chapters": normalized_chapter_outputs,
            "references": references,
            "citation_map": public_view.get("citation_map") or {},
            "bibliography_entries": public_view.get("bibliography_entries") or [],
            "research_note_ids": list((research_payload or {}).get("research_note_ids") or []),
            "appendix_figures": appendix_figures,
            "figure_usage": figure_usage,
            "dedupe_audit": dedupe_audit,
            "reproducibility_protocol": reproducibility_protocol,
            "report_judge": report_judge_summary,
            "global_judge": global_judge_payload,
            "pipeline_meta": pipeline_meta,
            **paths,
        }
