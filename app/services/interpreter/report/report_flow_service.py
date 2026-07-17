from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from app.services.interpreter.protocols import ReportFlowOwner

logger = logging.getLogger(__name__)


class ReportFlowService:
    def __init__(self, owner: ReportFlowOwner) -> None:
        self.owner = owner

    @staticmethod
    def report_output_dir(output_dir: Path) -> Path:
        report_dir = output_dir / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        return report_dir

    def report_llm_timeout_seconds(
        self,
        env_name: str,
        *,
        default_seconds: Optional[int] = None,
    ) -> Optional[int]:
        specific = self.owner._parse_positive_int_env(env_name)
        if specific is not None:
            return specific

        general = self.owner._parse_positive_int_env("REPORT_LLM_TIMEOUT_SECONDS")
        if general is not None:
            return general

        client_timeout = self.owner._parse_positive_int(
            str(getattr(self.owner.llm_service, "timeout", "")).strip()
        )
        fallback = default_seconds if isinstance(default_seconds, int) and default_seconds > 0 else None
        if client_timeout is not None and fallback is not None:
            return max(client_timeout, fallback)
        return client_timeout or fallback

    def report_outline_timeout_seconds(self) -> Optional[int]:
        return self.report_llm_timeout_seconds(
            "REPORT_OUTLINE_TIMEOUT_SECONDS",
            default_seconds=90,
        )

    def report_chapter_draft_timeout_seconds(self) -> Optional[int]:
        return self.report_llm_timeout_seconds(
            "REPORT_CHAPTER_DRAFT_TIMEOUT_SECONDS",
            default_seconds=120,
        )

    def report_chapter_judge_timeout_seconds(self) -> Optional[int]:
        return self.report_llm_timeout_seconds(
            "REPORT_CHAPTER_JUDGE_TIMEOUT_SECONDS",
            default_seconds=90,
        )

    def report_chapter_rewrite_timeout_seconds(self) -> Optional[int]:
        return self.report_llm_timeout_seconds(
            "REPORT_CHAPTER_REWRITE_TIMEOUT_SECONDS",
            default_seconds=180,
        )

    def report_global_judge_timeout_seconds(self) -> Optional[int]:
        return self.report_llm_timeout_seconds(
            "REPORT_GLOBAL_JUDGE_TIMEOUT_SECONDS",
            default_seconds=120,
        )

    def run_report_deep_research(
        self,
        *,
        task_title: str,
        task_description: str,
    ) -> Dict[str, Any]:
        enabled = self.owner._read_bool_env("REPORT_PAPER_RESEARCH_ENABLED", default=True)
        agent = getattr(self.owner, "deep_research_agent", None)
        if agent is None:
            return {
                "enabled": enabled,
                "skipped": True,
                "skip_reason": "agent_unavailable",
                "queries": [],
                "research_note_ids": [],
            }

        notes_map: Dict[str, Dict[str, Any]] = {}
        try:
            notes_map = self.owner.evidence_store.load_notes_map()
        except Exception:
            notes_map = {}
        evidence_cards: List[Dict[str, Any]] = []
        for note_id, note in (notes_map or {}).items():
            if not isinstance(note, dict):
                continue
            tags = {str(x).strip().lower() for x in (note.get("tags") or []) if str(x).strip()}
            if "agent:deep_research" in tags:
                continue
            if hasattr(self.owner, "_report_note_exclusion_reason") and self.owner._report_note_exclusion_reason(note):
                continue
            try:
                quality_score = int(note.get("quality_score") or 0)
            except (TypeError, ValueError):
                quality_score = 0
            evidence_cards.append(
                {
                    "note_id": str(note_id),
                    "title": str(note.get("title") or "").strip(),
                    "claim": str(note.get("claim") or "").strip(),
                    "summary": str(note.get("summary") or "").strip(),
                    "quality_score": quality_score,
                }
            )
        evidence_cards.sort(
            key=lambda row: (
                -int(row.get("quality_score") or 0),
                str(row.get("note_id") or ""),
            )
        )
        generated_files: List[str] = []
        for meta in getattr(self.owner, "metadata_list", []) or []:
            file_path = str(getattr(meta, "file_path", "") or "").strip()
            if file_path:
                generated_files.append(Path(file_path).as_posix())
        try:
            generated_files.extend(self.owner._list_generated_result_figures(max_figures=24))
        except Exception as exc:
            logger.warning("run_report_deep_research: suppressed error: %s", exc)
        try:
            payload = agent.run(
                task_title=task_title,
                task_description=task_description,
                readme_summary=str(getattr(self.owner, "metadata_description", "") or ""),
                existing_evidence=evidence_cards[:12],
                generated_files=self.owner._uniq_str_list(generated_files)[:40],
            )
            if isinstance(payload, dict):
                return payload
        except Exception as exc:
            logger.warning("DeepResearch preflight failed: %s", exc)
            return {
                "enabled": enabled,
                "skipped": True,
                "skip_reason": str(exc),
                "queries": [],
                "research_note_ids": [],
            }
        return {
            "enabled": enabled,
            "skipped": True,
            "skip_reason": "empty_payload",
            "queries": [],
            "research_note_ids": [],
        }

    def run_report_flow(
        self,
        *,
        task_title: str,
        task_description: str,
        style_profile: Optional[Dict[str, Any]] = None,
        continue_options: Optional[Dict[str, Any]] = None,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        from app.services.crewai_flow.report_flow import ReportFlow

        flow = ReportFlow(self.owner)
        return flow.kickoff(
            task_title=task_title,
            task_description=task_description,
            style_profile=style_profile,
            continue_options=continue_options,
            report_binding=report_binding,
        )

    @staticmethod
    def normalize_report_binding_payload(report_binding: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        payload = dict(report_binding or {})
        upstream_node_ids: List[int] = []
        for raw in list(payload.get("upstream_node_ids") or []):
            try:
                upstream_node_ids.append(int(raw))
            except (TypeError, ValueError):
                continue
        upstream_node_summaries: List[Dict[str, Any]] = []
        for raw in list(payload.get("upstream_node_summaries") or []):
            if not isinstance(raw, dict):
                continue
            upstream_node_summaries.append(
                {
                    "node_id": int(raw.get("node_id") or 0),
                    "node_name": str(raw.get("node_name") or "").strip(),
                    "task_type": str(raw.get("task_type") or "").strip() or None,
                    "status": str(raw.get("status") or "").strip() or None,
                    "summary": str(raw.get("summary") or "").strip(),
                    "generated_files": [
                        str(item).strip()
                        for item in (raw.get("generated_files") or [])
                        if str(item).strip()
                    ],
                    "artifact_count": int(raw.get("artifact_count") or 0),
                }
            )
        return {
            "plan_id": (
                int(payload.get("plan_id"))
                if str(payload.get("plan_id") or "").strip().isdigit()
                else None
            ),
            "plan_title": str(payload.get("plan_title") or "").strip() or None,
            "report_node_id": (
                int(payload.get("report_node_id"))
                if str(payload.get("report_node_id") or "").strip().isdigit()
                else None
            ),
            "report_node_name": str(payload.get("report_node_name") or "").strip() or None,
            "task_title": str(payload.get("task_title") or "").strip() or None,
            "upstream_node_ids": upstream_node_ids,
            "upstream_node_summaries": upstream_node_summaries,
        }

    def parse_report_continue_options(self, execution_profile: Dict[str, Any]) -> Dict[str, Any]:
        block = (
            execution_profile.get("report_continue")
            if isinstance(execution_profile.get("report_continue"), dict)
            else {}
        )
        explicit_enabled = (
            bool(block.get("enabled"))
            if isinstance(block.get("enabled"), bool)
            else None
        )

        profile_chapter_id = self.owner._parse_positive_int(str(block.get("chapter_id") or ""))
        env_chapter_id = self.owner._parse_positive_int_env("REPORT_CONTINUE_CHAPTER_ID")
        chapter_id = profile_chapter_id or env_chapter_id or 0

        profile_instruction = str(block.get("rewrite_instruction") or "").strip()
        env_instruction = str(os.getenv("REPORT_CONTINUE_REWRITE_INSTRUCTION", "") or "").strip()
        rewrite_instruction = profile_instruction or env_instruction

        enabled = chapter_id > 0
        if explicit_enabled is not None:
            enabled = bool(explicit_enabled) and chapter_id > 0

        return {
            "enabled": enabled,
            "chapter_id": chapter_id,
            "rewrite_instruction": rewrite_instruction,
        }

    def run_report_continue_pipeline(
        self,
        *,
        task_title: str,
        task_description: str,
        style_profile: Dict[str, Any],
        continue_options: Dict[str, Any],
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        flow_payload = self.run_report_flow(
            task_title=task_title,
            task_description=task_description,
            style_profile=style_profile,
            continue_options=continue_options,
            report_binding=report_binding,
        )
        if not isinstance(flow_payload, dict):
            return None
        result = flow_payload.get("result")
        return dict(result or {}) if isinstance(result, dict) else None

    def run_evidence_report_pipeline(
        self,
        *,
        task_title: str,
        task_description: str,
        report_binding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        flow_payload = self.run_report_flow(
            task_title=task_title,
            task_description=task_description,
            style_profile=self.owner._get_report_style_profile(),
            report_binding=report_binding,
        )
        if not isinstance(flow_payload, dict):
            return None
        result = flow_payload.get("result")
        return dict(result or {}) if isinstance(result, dict) else None

    @staticmethod
    def resolve_output_artifact_path(output_dir: Path, raw_path: Any) -> Path:
        text = str(raw_path or "").strip()
        if not text:
            return output_dir
        path = Path(text)
        if path.is_absolute():
            return path
        return output_dir / path

    @staticmethod
    def read_json_file(path: Path) -> Optional[Any]:
        try:
            if not path.exists():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("read_json_file: suppressed error: %s", exc)
            return None
