from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.services.interpreter.shared.evidence_store import EvidenceStore
from app.utils.text_utils import uniq_str_list

from .text_extractors import is_bio_domain, matching_terms, normalize_entity_text


class ResearchPaperRanker:
    def score_paper(
        self,
        paper: Dict[str, Any],
        keyword_terms: List[str],
        *,
        anchor_terms: List[str],
        method_entities: Optional[List[str]] = None,
        method_entity_hits: Optional[List[str]] = None,
        title_method_entity_hits: Optional[List[str]] = None,
        domain_context: str,
    ) -> float:
        paper_text = " ".join(
            [
                str(paper.get("title") or ""),
                str(paper.get("summary") or ""),
                str(paper.get("abstract") or ""),
                str(paper.get("venue") or ""),
                " ".join(str(x) for x in (paper.get("authors") or [])),
            ]
        ).casefold()
        keyword_overlap = 0
        for term in keyword_terms:
            key = term.casefold()
            if len(key) < 3:
                continue
            if key in paper_text:
                keyword_overlap += 1
        anchor_overlap = 0
        for term in anchor_terms:
            key = term.casefold()
            if len(key) < 3:
                continue
            if key in paper_text:
                anchor_overlap += 1
        matched_methods = uniq_str_list(method_entity_hits or matching_terms(paper_text, method_entities))
        title_hits = uniq_str_list(title_method_entity_hits or matching_terms(str(paper.get("title") or ""), method_entities))
        provider = str(paper.get("provider") or "").strip().lower()
        if provider == "crossref":
            base = 0.2
        elif provider == "pubmed":
            base = 0.42
        else:
            base = 0.35
        if paper.get("abstract"):
            base += 0.1
        if paper.get("pdf_url"):
            base += 0.1
        if paper.get("doi"):
            base += 0.05
        if keyword_terms:
            base += min(0.35, keyword_overlap / max(len(keyword_terms), 1))
        if anchor_terms:
            if anchor_overlap == 0:
                base = min(base, 0.15)
            else:
                base += min(0.2, anchor_overlap / max(len(anchor_terms), 1))
        if title_hits:
            base += min(0.55, 0.28 + len(title_hits) * 0.13)
        elif matched_methods:
            base += min(0.3, 0.08 + len(matched_methods) * 0.08)
        elif method_entities:
            base = min(base, 0.35 if keyword_overlap > 0 else 0.2)
        if is_bio_domain(domain_context) and anchor_terms and anchor_overlap == 0 and not matched_methods:
            base = min(base, 0.15)
        return round(min(base, 1.0), 4)

    def is_method_defining_title(self, title: str, title_method_hits: List[str]) -> bool:
        normalized_title = re.sub(r"\s+", " ", str(title or "")).strip()
        if not normalized_title or not title_method_hits:
            return False
        lowered = normalized_title.casefold()
        if any(
            re.search(pattern, lowered)
            for pattern in (
                r"\breveals?\b",
                r"\bbased on\b",
                r"\bresearch on\b",
                r"\bpotential\b",
                r"\bmarker(?:s)?\b",
                r"\bpathway(?:s)?\b",
                r"\bassessment\b",
                r"\bbenchmark\b",
                r"\bcomparison\b",
                r"\bcomparative\b",
                r"\bapplication\b",
                r"\banalysis of\b",
                r"\bstudy of\b",
            )
        ):
            return False
        if any(
            re.search(pattern, lowered)
            for pattern in (
                r":",
                r"\bconstructed by\b",
                r"\bconstructed from\b",
                r"\bdata analysis by\b",
                r"\bmethod\b",
                r"\bframework\b",
                r"\bmodel\b",
                r"\balgorithm\b",
            )
        ):
            return True
        for hit in title_method_hits:
            normalized_hit = normalize_entity_text(hit)
            if normalized_hit and lowered.startswith(normalized_hit.casefold()):
                return True
        return False

    @staticmethod
    def infer_supporting_paper_signal(paper: Dict[str, Any]) -> Dict[str, Any]:
        text = " ".join(
            [
                str(paper.get("title") or ""),
                str(paper.get("summary") or ""),
                str(paper.get("abstract") or ""),
            ]
        ).casefold()
        topic_terms = {
            "clustering": ["clustering", "cluster", "ari", "nmi", "silhouette"],
            "single_cell": ["single-cell", "single cell", "scrna", "rna-seq", "transcriptomics"],
            "network": ["network", "cell-specific network", "conditional", "association"],
            "comparison": ["comparison", "comparative", "benchmark", "evaluation", "assessment"],
            "representation": ["representation", "feature", "matrix", "embedding", "degree"],
        }
        trend_terms = {
            "robustness": ["robust", "robustness", "stable", "stability"],
            "noise": ["noise", "noisy", "sparse", "sparsity"],
            "directness": ["direct", "indirect", "conditional"],
            "improvement": ["improved", "improvement", "better", "outperform", "enhanced"],
        }
        topic_hits = [label for label, terms in topic_terms.items() if any(term in text for term in terms)]
        trend_hits = [label for label, terms in trend_terms.items() if any(term in text for term in terms)]
        score = 0.0
        score += min(0.35, len(topic_hits) * 0.09)
        score += min(0.2, len(trend_hits) * 0.06)
        if any(term in text for term in topic_terms["comparison"]):
            score += 0.12
        if any(term in text for term in topic_terms["clustering"]):
            score += 0.12
        if any(term in text for term in topic_terms["single_cell"]):
            score += 0.1
        if str(paper.get("abstract") or "").strip():
            score += 0.08
        if str(paper.get("pdf_url") or "").strip():
            score += 0.08
        return {
            "score": round(min(score, 1.0), 4),
            "topic_terms": topic_hits,
            "trend_terms": trend_hits,
        }

    def dedupe_and_rank_papers(
        self,
        papers: List[Dict[str, Any]],
        *,
        keyword_terms: List[str],
        anchor_terms: List[str],
        method_entities: Optional[List[str]] = None,
        domain_context: str,
        max_papers: int,
    ) -> List[Dict[str, Any]]:
        deduped: Dict[str, Dict[str, Any]] = {}
        for paper in papers:
            if not isinstance(paper, dict):
                continue
            source_key = EvidenceStore.source_identity_key(paper)
            if not source_key:
                continue
            current = dict(paper)
            title_text = str(current.get("title") or "")
            paper_text = " ".join(
                [
                    title_text,
                    str(current.get("summary") or ""),
                    str(current.get("abstract") or ""),
                    str(current.get("venue") or ""),
                    " ".join(str(x) for x in (current.get("authors") or [])),
                ]
            ).casefold()
            method_entity_hits = matching_terms(paper_text, method_entities)
            title_method_entity_hits = matching_terms(title_text, method_entities)
            current["method_entity_hits"] = method_entity_hits
            current["title_method_entity_hits"] = title_method_entity_hits
            current["is_method_paper"] = self.is_method_defining_title(
                title_text,
                title_method_entity_hits,
            )
            current["supporting_paper_signal"] = self.infer_supporting_paper_signal(current)
            current["score"] = self.score_paper(
                current,
                keyword_terms,
                anchor_terms=anchor_terms,
                method_entities=method_entities,
                method_entity_hits=method_entity_hits,
                title_method_entity_hits=title_method_entity_hits,
                domain_context=domain_context,
            )
            existing = deduped.get(source_key)
            if existing is None or float(current.get("score") or 0.0) > float(existing.get("score") or 0.0):
                current["source_identity_key"] = source_key
                deduped[source_key] = current
        ordered = sorted(
            deduped.values(),
            key=lambda row: (
                -float(row.get("score") or 0.0),
                str(row.get("year") or ""),
                str(row.get("title") or ""),
            ),
        )
        return ordered[:max_papers]
