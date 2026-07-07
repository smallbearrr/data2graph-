from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.utils.env_utils import read_bool_env, read_float_env, read_int_env
from app.utils.text_utils import trim_text, uniq_str_list

from .query_builder import (
    build_method_query_seeds,
    build_query_context,
    derive_method_focus_entities,
    generate_queries,
)
from .research_artifacts import ResearchArtifactWriter
from .research_ranking import ResearchPaperRanker
from .search_providers import (
    hydrate_preprint_rows,
    lookup_method_papers,
    search_arxiv,
    search_biorxiv,
    search_crossref,
)
from .text_extractors import extract_keywords

logger = logging.getLogger(__name__)


class DeepResearchStageRunner:
    def __init__(
        self,
        *,
        output_dir: Path | str,
        evidence_store: EvidenceStore,
        llm_service: Any = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.evidence_store = evidence_store
        self.llm_service = llm_service
        self.session = session or requests.Session()
        self.ranker = ResearchPaperRanker()
        self.artifact_writer = ResearchArtifactWriter(
            output_dir=self.output_dir,
            evidence_store=evidence_store,
            session=self.session,
        )

    def run(
        self,
        *,
        task_title: str,
        task_description: str,
        readme_summary: str = "",
        existing_evidence: Optional[List[Dict[str, Any]]] = None,
        generated_files: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        enabled = read_bool_env("REPORT_PAPER_RESEARCH_ENABLED", default=True)
        manifest: Dict[str, Any] = {
            "schema_version": "deep_research_manifest.v1",
            "generated_at": self.artifact_writer.now_iso(),
            "enabled": enabled,
            "task_title": task_title,
            "task_description": trim_text(task_description, max_chars=1200),
            "domain_context": None,
            "anchor_terms": [],
            "method_entities": [],
            "method_query_seeds": [],
            "method_paper_note_ids": [],
            "queries": [],
            "papers": [],
            "rejected_papers": [],
            "research_note_ids": [],
            "skipped": False,
            "skip_reason": None,
        }
        if not enabled:
            manifest["skipped"] = True
            manifest["skip_reason"] = "disabled"
            summary_text = self.artifact_writer.render_summary(
                task_title=task_title,
                queries=[],
                manifest=manifest,
            )
            return {
                **manifest,
                **self.artifact_writer.write_research_artifacts(manifest=manifest, summary_text=summary_text),
            }

        evidence_cards = [card for card in (existing_evidence or []) if isinstance(card, dict)]
        files = [str(path).strip() for path in (generated_files or []) if str(path).strip()]
        query_context = build_query_context(
            task_title=task_title,
            task_description=task_description,
            readme_summary=readme_summary,
            evidence_cards=evidence_cards,
            generated_files=files,
        )
        manifest["domain_context"] = query_context.get("domain_context")
        manifest["anchor_terms"] = uniq_str_list(query_context.get("anchor_terms") or [])
        manifest["method_entities"] = uniq_str_list(query_context.get("method_entities") or [])
        manifest["strict_bio_anchor_terms"] = uniq_str_list(query_context.get("strict_bio_anchor_terms") or [])
        method_aliases = list(query_context.get("method_aliases") or [])
        domain_phrases = uniq_str_list(query_context.get("domain_phrases") or [])
        if not bool(query_context.get("research_ready", True)):
            manifest["skipped"] = True
            manifest["skip_reason"] = str(query_context.get("skip_reason") or "insufficient_domain_anchors")
            summary_text = self.artifact_writer.render_summary(
                task_title=task_title,
                queries=[],
                manifest=manifest,
            )
            return {
                **manifest,
                **self.artifact_writer.write_research_artifacts(manifest=manifest, summary_text=summary_text),
            }
        focus_method_entities = derive_method_focus_entities(
            method_entities=list(query_context.get("method_entities") or []),
            method_aliases=method_aliases,
        )
        manifest["method_query_seeds"] = build_method_query_seeds(
            task_title=task_title,
            task_description=task_description,
            readme_summary=readme_summary,
            method_entities=list(query_context.get("method_entities") or []),
            max_queries=max(1, read_int_env("REPORT_PAPER_RESEARCH_MAX_QUERIES", default=4)),
            domain_context=str(query_context.get("domain_context") or "generic"),
            anchor_terms=list(query_context.get("anchor_terms") or []),
        )
        queries = generate_queries(
            task_title=task_title,
            task_description=task_description,
            readme_summary=readme_summary,
            evidence_cards=evidence_cards,
            generated_files=files,
            domain_context=str(query_context.get("domain_context") or "generic"),
            anchor_terms=list(query_context.get("anchor_terms") or []),
            method_entities=list(query_context.get("method_entities") or []),
            llm_service=self.llm_service,
        )
        manifest["queries"] = queries
        if not queries:
            manifest["skipped"] = True
            manifest["skip_reason"] = "no_queries"
            summary_text = self.artifact_writer.render_summary(
                task_title=task_title,
                queries=queries,
                manifest=manifest,
            )
            return {
                **manifest,
                **self.artifact_writer.write_research_artifacts(manifest=manifest, summary_text=summary_text),
            }

        max_papers = max(1, read_int_env("REPORT_PAPER_RESEARCH_MAX_PAPERS", default=12))
        per_query_results = max(2, min(8, max_papers))
        keyword_terms = uniq_str_list(
            list(manifest.get("anchor_terms") or [])
            + list(manifest.get("method_entities") or [])
            + extract_keywords(task_title)
            + extract_keywords(task_description)
            + extract_keywords(readme_summary)
        )[:12]

        papers: List[Dict[str, Any]] = []
        rejected_papers: List[Dict[str, Any]] = []
        canonical_rows = lookup_method_papers(
            task_title=task_title,
            task_description=task_description,
            readme_summary=readme_summary,
            method_entities=focus_method_entities,
            method_aliases=method_aliases,
            domain_phrases=domain_phrases,
            domain_context=str(manifest.get("domain_context") or "generic"),
            anchor_terms=list(manifest.get("anchor_terms") or []),
            max_papers=max_papers,
            session=self.session,
        )
        papers.extend(canonical_rows)
        for query in queries:
            try:
                papers.extend(search_arxiv(query, max_results=per_query_results, session=self.session))
            except Exception as exc:
                logger.info("DeepResearch arXiv search failed for %s: %s", query, exc)
        biorxiv_rows: List[Dict[str, Any]] = []
        if len(papers) < max_papers:
            for query in queries:
                try:
                    biorxiv_rows.extend(search_biorxiv(query, max_results=per_query_results, session=self.session))
                except Exception as exc:
                    logger.info("DeepResearch bioRxiv search failed for %s: %s", query, exc)
        candidate_rows = hydrate_preprint_rows(papers + biorxiv_rows, session=self.session)
        ranked_payload = self.ranker.dedupe_rank_and_filter_papers(
            candidate_rows,
            keyword_terms=keyword_terms,
            anchor_terms=list(manifest.get("anchor_terms") or []),
            method_entities=focus_method_entities,
            domain_context=str(manifest.get("domain_context") or "generic"),
            max_papers=max_papers,
        )
        papers = list(ranked_payload.get("accepted") or [])
        rejected_papers = list(ranked_payload.get("rejected") or [])
        if len(papers) < min(3, max_papers):
            fallback_rows: List[Dict[str, Any]] = []
            for query in queries[: max(1, len(queries))]:
                try:
                    fallback_rows.extend(
                        search_crossref(
                            query,
                            max_results=max(2, per_query_results // 2),
                            session=self.session,
                        )
                    )
                except Exception as exc:
                    logger.info("DeepResearch fallback search failed for %s: %s", query, exc)
            candidate_rows = hydrate_preprint_rows(candidate_rows + fallback_rows, session=self.session)
            ranked_payload = self.ranker.dedupe_rank_and_filter_papers(
                candidate_rows,
                keyword_terms=keyword_terms,
                anchor_terms=list(manifest.get("anchor_terms") or []),
                method_entities=focus_method_entities,
                domain_context=str(manifest.get("domain_context") or "generic"),
                max_papers=max_papers,
            )
            papers = list(ranked_payload.get("accepted") or [])
            rejected_papers = list(ranked_payload.get("rejected") or [])

        min_score = max(
            0.0,
            min(1.0, read_float_env("REPORT_PAPER_RESEARCH_MIN_SCORE", default=0.45)),
        )
        papers = [paper for paper in papers if float(paper.get("score") or 0.0) >= min_score][:max_papers]
        manifest["rejected_papers"] = rejected_papers[: max_papers * 3]
        if not papers:
            manifest["skipped"] = True
            manifest["skip_reason"] = "no_papers"
            summary_text = self.artifact_writer.render_summary(
                task_title=task_title,
                queries=queries,
                manifest=manifest,
            )
            return {
                **manifest,
                **self.artifact_writer.write_research_artifacts(manifest=manifest, summary_text=summary_text),
            }

        note_ids, method_note_ids, manifest_papers = self.artifact_writer.persist_papers(papers)
        manifest["papers"] = manifest_papers
        manifest["research_note_ids"] = note_ids
        manifest["method_paper_note_ids"] = method_note_ids
        summary_text = self.artifact_writer.render_summary(
            task_title=task_title,
            queries=queries,
            manifest=manifest,
        )
        return {
            **manifest,
            **self.artifact_writer.write_research_artifacts(manifest=manifest, summary_text=summary_text),
        }
