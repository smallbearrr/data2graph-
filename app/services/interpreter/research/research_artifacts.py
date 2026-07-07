from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.utils.env_utils import read_int_env
from app.utils.text_utils import stable_note_id, trim_text, uniq_str_list

logger = logging.getLogger(__name__)


class ResearchArtifactWriter:
    def __init__(
        self,
        *,
        output_dir: Path | str,
        evidence_store: EvidenceStore,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.research_dir = self.output_dir / "research"
        self.research_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_store = evidence_store
        self.session = session or requests.Session()

    @staticmethod
    def now_iso() -> str:
        return datetime.now().isoformat()

    def fetch_pdf_excerpt(self, *, pdf_url: str, note_id: str) -> tuple[str, Optional[str]]:
        if not pdf_url:
            return "", None
        try:
            response = self.session.get(pdf_url, timeout=25)
            response.raise_for_status()
        except Exception as exc:
            logger.info("DeepResearch PDF fetch skipped for %s: %s", pdf_url, exc)
            return "", None
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception:
            logger.info("DeepResearch PDF parsing skipped because pypdf is unavailable.")
            return "", None
        try:
            reader = PdfReader(BytesIO(response.content))
            max_pages = max(1, read_int_env("REPORT_PAPER_RESEARCH_MAX_PDF_PAGES", default=5))
            pages: List[str] = []
            for page in reader.pages[:max_pages]:
                pages.append(page.extract_text() or "")
            excerpt = trim_text("\n\n".join(pages), max_chars=6000)
            if not excerpt:
                return "", None
            artifact_dir = self.research_dir / "artifacts"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifact_dir / f"{note_id}_excerpt.txt"
            artifact_path.write_text(excerpt, encoding="utf-8")
            return excerpt, artifact_path.relative_to(self.output_dir).as_posix()
        except Exception as exc:
            logger.info("DeepResearch PDF parsing failed for %s: %s", pdf_url, exc)
            return "", None

    @staticmethod
    def first_sentence(text: str) -> str:
        blob = re.sub(r"\s+", " ", str(text or "")).strip()
        if not blob:
            return ""
        parts = re.split(r"(?<=[\.!?])\s+", blob)
        return parts[0].strip() if parts else blob

    def build_paper_note(
        self,
        *,
        paper: Dict[str, Any],
        pdf_excerpt: str,
        pdf_excerpt_path: Optional[str],
    ) -> Dict[str, Any]:
        source_key = str(
            paper.get("source_identity_key") or EvidenceStore.source_identity_key(paper)
        ).strip()
        note_id = stable_note_id(
            source_key or json.dumps(paper, ensure_ascii=False, sort_keys=True)
        )
        summary = trim_text(
            paper.get("summary") or paper.get("abstract") or "",
            max_chars=800,
        )
        claim = self.first_sentence(summary) or trim_text(paper.get("title"), max_chars=240)
        supports_parts: List[str] = []
        if summary:
            supports_parts.append(f"Abstract: {summary}")
        if pdf_excerpt:
            supports_parts.append(f"PDF excerpt: {trim_text(pdf_excerpt, max_chars=2400)}")
        supports = "\n\n".join(part for part in supports_parts if part).strip()
        if not supports:
            supports = trim_text(paper.get("title"), max_chars=240)
        tag_scope = (
            "paper:primary"
            if str(paper.get("source_tier") or "") == "primary"
            else "paper:background"
        )
        relevance_decision = (
            dict(paper.get("relevance_decision") or {})
            if isinstance(paper.get("relevance_decision"), dict)
            else {}
        )
        metadata = {
            "report_eligible": bool(paper.get("report_eligible", relevance_decision.get("accepted", True))),
            "agent": "deep_research",
            "schema": "deep_research.paper_note.v1",
            "paper_identity_key": source_key,
            "provider": paper.get("provider"),
            "query": paper.get("query"),
            "relevance_score": paper.get("score"),
            "relevance_decision": relevance_decision,
            "method_entities": uniq_str_list(paper.get("method_entity_hits") or []),
            "title_method_entities": uniq_str_list(paper.get("title_method_entity_hits") or []),
            "is_method_paper": bool(paper.get("is_method_paper")),
            "method_rank": paper.get("method_rank"),
            "supporting_paper_signal": (
                dict(paper.get("supporting_paper_signal") or {})
                if isinstance(paper.get("supporting_paper_signal"), dict)
                else {}
            ),
        }
        artifacts = [pdf_excerpt_path] if pdf_excerpt_path else []
        source = {
            "url": paper.get("url"),
            "kind": "paper",
            "source_kind": "paper",
            "source_tier": paper.get("source_tier") or "primary",
            "published_at": paper.get("published_at"),
            "title": paper.get("title"),
            "authors": paper.get("authors") or [],
            "venue": paper.get("venue"),
            "year": paper.get("year"),
            "doi": paper.get("doi"),
            "arxiv_id": paper.get("arxiv_id"),
            "abstract": paper.get("abstract") or paper.get("summary"),
            "pdf_url": paper.get("pdf_url"),
            "query": paper.get("query"),
        }
        tags = ["card:finding", "source:paper", "agent:deep_research", tag_scope]
        if bool(paper.get("is_method_paper")):
            tags.append("paper:method")
        return {
            "note_id": note_id,
            "title": f"Paper: {trim_text(paper.get('title'), max_chars=220)}",
            "claim": claim,
            "supports": supports,
            "summary": summary,
            "task_id": f"deep_research:{note_id}",
            "task_type": "analysis",
            "status": "completed",
            "sources": [source],
            "artifacts": artifacts,
            "tags": tags,
            "quality_score": max(
                45,
                min(88, 55 + int(float(paper.get("score") or 0.0) * 30)),
            ),
            "semantic_text": "\n".join(
                part
                for part in [
                    paper.get("title"),
                    summary,
                    pdf_excerpt,
                    " ".join(str(x) for x in (paper.get("authors") or [])),
                    str(paper.get("venue") or ""),
                ]
                if str(part or "").strip()
            ),
            "metadata": metadata,
        }

    def persist_papers(self, papers: List[Dict[str, Any]]) -> tuple[List[str], List[str], List[Dict[str, Any]]]:
        note_ids: List[str] = []
        method_note_ids: List[str] = []
        manifest_papers: List[Dict[str, Any]] = []
        method_rank = 0
        for paper in papers:
            paper = dict(paper)
            if bool(paper.get("is_method_paper")):
                method_rank += 1
                paper["method_rank"] = method_rank
            source_key = str(
                paper.get("source_identity_key") or EvidenceStore.source_identity_key(paper)
            ).strip()
            note_id = stable_note_id(
                source_key or json.dumps(paper, ensure_ascii=False, sort_keys=True)
            )
            pdf_excerpt = ""
            pdf_excerpt_path = None
            pdf_url = str(paper.get("pdf_url") or "").strip()
            if pdf_url:
                pdf_excerpt, pdf_excerpt_path = self.fetch_pdf_excerpt(
                    pdf_url=pdf_url,
                    note_id=note_id,
                )
            note = self.build_paper_note(
                paper=paper,
                pdf_excerpt=pdf_excerpt,
                pdf_excerpt_path=pdf_excerpt_path,
            )
            self.evidence_store.write_note(note)
            note_ids.append(note["note_id"])
            if bool(paper.get("is_method_paper")):
                method_note_ids.append(note["note_id"])
            manifest_papers.append(
                {
                    **paper,
                    "note_id": note["note_id"],
                    "pdf_excerpt_path": pdf_excerpt_path,
                }
            )
        return uniq_str_list(note_ids), uniq_str_list(method_note_ids), manifest_papers

    def render_summary(
        self,
        *,
        task_title: str,
        queries: List[str],
        manifest: Dict[str, Any],
    ) -> str:
        lines = [
            "# Deep Research Summary",
            "",
            f"- Task: {task_title}",
            f"- Generated at: {self.now_iso()}",
        ]
        if manifest.get("domain_context"):
            lines.append(f"- Domain context: {manifest.get('domain_context')}")
        if manifest.get("anchor_terms"):
            lines.append(f"- Anchor terms: {', '.join(manifest.get('anchor_terms') or [])}")
        if manifest.get("method_entities"):
            lines.append(f"- Method entities: {', '.join(manifest.get('method_entities') or [])}")
        if manifest.get("method_paper_note_ids"):
            lines.append(
                f"- Method paper notes: {', '.join(manifest.get('method_paper_note_ids') or [])}"
            )
        if queries:
            lines.append(f"- Queries: {', '.join(queries)}")
        lines.append(f"- Papers added: {len(manifest.get('research_note_ids') or [])}")
        if manifest.get("skipped"):
            lines.append(f"- Status: skipped ({manifest.get('skip_reason') or 'no results'})")
            return "\n".join(lines).strip() + "\n"
        lines.extend(["", "## Selected Papers", ""])
        for idx, paper in enumerate(manifest.get("papers") or [], start=1):
            title = str(paper.get("title") or "Untitled paper").strip()
            venue = str(paper.get("venue") or "Unknown venue").strip()
            year = str(paper.get("year") or "n.d.").strip()
            note_id = str(paper.get("note_id") or "").strip()
            authors = ", ".join(str(x) for x in (paper.get("authors") or [])[:6])
            query = str(paper.get("query") or "").strip()
            summary = trim_text(
                paper.get("summary") or paper.get("abstract") or "",
                max_chars=360,
            )
            lines.append(f"{idx}. **{title}** ({venue}, {year})")
            if authors:
                lines.append(f"   - Authors: {authors}")
            if query:
                lines.append(f"   - Query: {query}")
            if note_id:
                lines.append(f"   - Note ID: `{note_id}`")
            if summary:
                lines.append(f"   - Summary: {summary}")
        lines.append("")
        return "\n".join(lines).strip() + "\n"

    def write_research_artifacts(self, *, manifest: Dict[str, Any], summary_text: str) -> Dict[str, Any]:
        manifest_path = self.research_dir / "research_manifest.json"
        summary_path = self.research_dir / "research_summary.md"
        papers_path = self.research_dir / "papers.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_path.write_text(summary_text, encoding="utf-8")
        papers_path.write_text(
            json.dumps(manifest.get("papers") or [], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "research_manifest_path": manifest_path.relative_to(self.output_dir).as_posix(),
            "research_summary_path": summary_path.relative_to(self.output_dir).as_posix(),
            "research_papers_path": papers_path.relative_to(self.output_dir).as_posix(),
        }
