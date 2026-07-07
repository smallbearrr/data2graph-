"""Query building utilities for research agent."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.utils.env_utils import read_int_env
from app.utils.text_utils import extract_json_object, trim_text, uniq_str_list

from .text_extractors import (
    extract_domain_phrases,
    extract_keywords,
    extract_method_aliases,
    extract_method_entities,
    has_term,
    is_bio_domain,
    normalize_entity_text,
)

logger = logging.getLogger(__name__)


GENERIC_ANCHOR_STOPWORDS = {
    "about",
    "actual",
    "agent",
    "analysis",
    "analyses",
    "artifact",
    "artifacts",
    "available",
    "completed",
    "comprehensive",
    "computed",
    "concrete",
    "dataset",
    "datasets",
    "english",
    "experimental",
    "figure",
    "figures",
    "findings",
    "generated",
    "grounded",
    "identifier",
    "include",
    "including",
    "invent",
    "keep",
    "method",
    "methods",
    "metric",
    "metrics",
    "output",
    "outputs",
    "paper",
    "papers",
    "quantitative",
    "ranked",
    "readme",
    "reference",
    "references",
    "report",
    "reporting",
    "requirement",
    "requirements",
    "required",
    "result",
    "results",
    "section",
    "sections",
    "summary",
    "table",
    "tables",
    "task",
    "tasks",
    "top",
    "upstream",
    "values",
    "visualization",
    "visualizations",
    "word",
    "words",
    "write",
}

BIO_ANCHOR_MARKERS = {
    "amino",
    "bioinformatic",
    "blast",
    "blastp",
    "binding",
    "cancer",
    "cell",
    "clinvar",
    "dna",
    "enrichment",
    "expression",
    "gene",
    "genetic",
    "genome",
    "genomic",
    "gwas",
    "motif",
    "mutation",
    "pathway",
    "phenotype",
    "protein",
    "rbp",
    "rna",
    "sequence",
    "single cell",
    "single-cell",
    "transcript",
    "variant",
}


def _anchor_key(value: Any) -> str:
    return re.sub(r"[_/\\-]+", " ", str(value or "").casefold()).strip()


def _looks_like_bio_anchor(value: Any) -> bool:
    key = _anchor_key(value)
    if not key:
        return False
    return any(marker in key for marker in BIO_ANCHOR_MARKERS)


def build_query_context(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    evidence_cards: List[Dict[str, Any]],
    generated_files: List[str],
) -> Dict[str, Any]:
    """Build structured query context from task, evidence, and generated files."""
    generated_file_stems = "\n".join(
        re.sub(r"[_/\\-]+", " ", Path(str(path)).stem)
        for path in (generated_files or [])
    )
    evidence_text = "\n".join(
        " ".join(
            str(card.get(key) or "")
            for key in ("title", "claim", "summary", "supports")
        )
        for card in evidence_cards[:12]
        if isinstance(card, dict)
    )
    method_entities = extract_method_entities(
        task_title,
        task_description,
        readme_summary,
        generated_file_stems,
        evidence_text,
    )
    method_aliases = extract_method_aliases(
        task_title,
        task_description,
        readme_summary,
        generated_file_stems,
        evidence_text,
    )
    phrase_terms = extract_domain_phrases(
        task_title,
        task_description,
        readme_summary,
        generated_file_stems,
        evidence_text,
    )
    keyword_pool: List[str] = []
    keyword_pool.extend(extract_keywords(task_title))
    keyword_pool.extend(extract_keywords(task_description))
    keyword_pool.extend(extract_keywords(readme_summary)[:12])
    for card in evidence_cards[:8]:
        keyword_pool.extend(extract_keywords(str(card.get("title") or ""))[:4])
        keyword_pool.extend(extract_keywords(str(card.get("claim") or ""))[:4])
    for path_text in generated_files[:12]:
        keyword_pool.extend(extract_keywords(Path(str(path_text)).stem)[:3])

    anchor_candidates = uniq_str_list(method_entities + phrase_terms + keyword_pool)
    protected_anchor_keys = {
        _anchor_key(item)
        for item in list(method_entities or []) + list(phrase_terms or [])
        if _anchor_key(item)
    }
    filtered_anchors: List[str] = []
    seen = set()
    for item in anchor_candidates:
        key = _anchor_key(item)
        if not key or key in GENERIC_ANCHOR_STOPWORDS or key in seen:
            continue
        if key not in protected_anchor_keys and is_bio_domain("bioinformatics") and not _looks_like_bio_anchor(item):
            continue
        seen.add(key)
        filtered_anchors.append(str(item).strip())

    filtered_anchor_keys = {_anchor_key(candidate) for candidate in filtered_anchors}
    ordered: List[str] = []
    ordered_seen = set()
    for item in method_entities:
        key = _anchor_key(item)
        if key in ordered_seen or key not in filtered_anchor_keys:
            continue
        ordered.append(item)
        ordered_seen.add(key)
    for item in phrase_terms:
        key = _anchor_key(item)
        if key in ordered_seen or key not in filtered_anchor_keys:
            continue
        ordered.append(item)
        ordered_seen.add(key)
    for item in filtered_anchors:
        key = _anchor_key(item)
        if key in ordered_seen:
            continue
        ordered.append(item)
        ordered_seen.add(key)
    strict_bio_anchors = [
        item
        for item in ordered
        if _looks_like_bio_anchor(item)
    ]

    return {
        "domain_context": "bioinformatics",
        "anchor_terms": ordered[:8],
        "method_entities": uniq_str_list(method_entities)[:12],
        "method_aliases": method_aliases[:12],
        "domain_phrases": phrase_terms[:12],
        "research_ready": bool(strict_bio_anchors or method_entities),
        "skip_reason": None if bool(strict_bio_anchors or method_entities) else "insufficient_domain_anchors",
        "strict_bio_anchor_terms": strict_bio_anchors[:8],
    }


def build_method_query_seeds(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    method_entities: List[str],
    max_queries: int,
    domain_context: str,
    anchor_terms: List[str],
) -> List[str]:
    """Build canonical method-paper lookup seed queries."""
    methods = uniq_str_list(method_entities or [])
    if not methods:
        return []
    known_method_acronyms = {"CCSN", "CSN", "GEM", "NDM", "CNDM"}
    method_like_terms = [
        entity
        for entity in methods
        if (
            str(entity).upper() in known_method_acronyms
            or re.search(
                r"\b(network|framework|model|algorithm|method|matrix|representation|embedding)\b",
                str(entity),
                flags=re.IGNORECASE,
            )
        )
    ]
    if not method_like_terms:
        return []
    methods = method_like_terms
    combined_text = "\n".join([task_title, task_description, readme_summary]).casefold()
    method_keys = {
        entity.upper()
        for entity in methods
        if re.fullmatch(r"[A-Z][A-Z0-9]{1,10}", entity or "")
    }
    context_label = "single-cell RNA-seq"
    if "single-cell" not in combined_text and "single cell" not in combined_text:
        context_label = "bioinformatics"
    elif not any(marker in combined_text for marker in ("rna-seq", "scrna", "transcript")):
        context_label = "single-cell transcriptomics"

    queries: List[str] = []
    if "CCSN" in method_keys:
        queries.append(f"CCSN {context_label} paper")
    if "CSN" in method_keys:
        queries.append(f"CSN {context_label} paper")
    if {"CCSN", "CSN"} <= method_keys:
        queries.append(f"CCSN CSN {context_label} clustering comparison")
    rep_entities = [token for token in ["GEM", "NDM", "CNDM"] if token in method_keys]
    if len(rep_entities) >= 2:
        queries.append(f"{' '.join(rep_entities[:3])} {context_label} clustering comparison")
    elif rep_entities:
        queries.append(f"{rep_entities[0]} {context_label} representation paper")
    if not queries:
        queries.append(f"{methods[0]} {context_label} paper")
    sanitized = [
        sanitize_query(
            item,
            domain_context=domain_context,
            anchor_terms=anchor_terms,
        )
        for item in queries
    ]
    return uniq_str_list([item for item in sanitized if item])[:max_queries]


def build_method_lookup_queries(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    method_entities: List[str],
    method_aliases: List[Dict[str, str]],
    domain_phrases: List[str],
    domain_context: str,
    anchor_terms: List[str],
    max_queries: int,
) -> List[str]:
    """Build method lookup queries for canonical papers."""
    combined_text = "\n".join([task_title, task_description, readme_summary]).casefold()
    context_phrase = ""
    for candidate in domain_phrases:
        normalized = normalize_entity_text(candidate)
        if re.search(r"\bsingle[-\s]cell\b", normalized, flags=re.IGNORECASE):
            context_phrase = normalized
            break
    if not context_phrase:
        if "single-cell" in combined_text or "single cell" in combined_text:
            context_phrase = "single-cell RNA-seq" if (
                "rna-seq" in combined_text or "scrna" in combined_text or "transcript" in combined_text
            ) else "single-cell"
        elif domain_phrases:
            context_phrase = normalize_entity_text(domain_phrases[0])

    queries: List[str] = []
    for alias in method_aliases or []:
        abbr = normalize_entity_text(alias.get("abbr"))
        full = normalize_entity_text(alias.get("full"))
        if not abbr or not full:
            continue
        queries.append(f"{abbr} {full}")
        if context_phrase:
            queries.append(f"{abbr} {full} {context_phrase}")
        queries.append(f"{full} method")
    for entity in uniq_str_list(method_entities or []):
        normalized = normalize_entity_text(entity)
        if len(normalized) < 3:
            continue
        if re.fullmatch(r"[A-Z][A-Z0-9]{1,10}", normalized):
            if context_phrase:
                queries.append(f"{normalized} {context_phrase}")
            queries.append(f"{normalized} method")
        elif re.search(r"\b(network|matrix|representation)\b", normalized, flags=re.IGNORECASE):
            queries.append(normalized)
            if context_phrase:
                queries.append(f"{normalized} {context_phrase}")
    sanitized = [
        sanitize_query(
            item,
            domain_context=domain_context,
            anchor_terms=anchor_terms,
        )
        for item in queries
    ]
    return uniq_str_list([item for item in sanitized if item])[:max_queries]


def derive_method_focus_entities(
    *,
    method_entities: List[str],
    method_aliases: List[Dict[str, str]],
) -> List[str]:
    """Pick the method entities most likely to correspond to canonical papers."""
    focus: List[str] = []
    seen = set()

    def add(value: Any) -> None:
        text = normalize_entity_text(value)
        if len(text) < 2:
            return
        key = text.casefold()
        if key in seen:
            return
        seen.add(key)
        focus.append(text)

    for alias in method_aliases or []:
        abbr = normalize_entity_text(alias.get("abbr"))
        full = normalize_entity_text(alias.get("full"))
        if not abbr or not full:
            continue
        full_lower = full.casefold()
        if "matrix" in full_lower:
            continue
        if re.search(r"\b(network|framework|model|algorithm|method)\b", full, flags=re.IGNORECASE):
            add(abbr)
            add(full)

    if focus:
        return focus

    for entity in method_entities or []:
        normalized = normalize_entity_text(entity)
        if "matrix" in normalized.casefold():
            continue
        if re.search(r"\b(network|framework|model|algorithm|method)\b", normalized, flags=re.IGNORECASE):
            add(normalized)
    return focus


def sanitize_query(
    query: str,
    *,
    domain_context: str,
    anchor_terms: List[str],
) -> str:
    """Sanitize query text and force in-domain anchoring when needed."""
    text = re.sub(r"\s+", " ", str(query or "")).strip(" .,:;-")
    if not text:
        return ""
    words = [
        word
        for word in text.split()
        if _anchor_key(word).strip(".,:;()[]{}") not in GENERIC_ANCHOR_STOPWORDS
    ]
    text = " ".join(words).strip()
    if not text:
        return ""
    if is_bio_domain(domain_context):
        replacements = [
            (r"\bdisease[-\s]*context\s+bias\b", "disease association"),
            (r"\bbias\b", "relevance"),
            (r"\bfairness\b", "relevance"),
        ]
        for pattern, replacement in replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        lowered = text.casefold()
        has_anchor = any(has_term(lowered, term) for term in anchor_terms)
        if not has_anchor and anchor_terms:
            text = f"{' '.join(anchor_terms[:2])} {text}".strip()
        if not any(_looks_like_bio_anchor(term) and has_term(text, term) for term in anchor_terms):
            if not _looks_like_bio_anchor(text):
                return ""
    words = text.split()
    if len(words) > 16:
        text = " ".join(words[:16])
    return trim_text(text, max_chars=160)


def generate_queries_with_llm(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    evidence_cards: List[Dict[str, Any]],
    generated_files: List[str],
    max_queries: int,
    domain_context: str,
    anchor_terms: List[str],
    method_entities: Optional[List[str]],
    llm_service: Any,
) -> List[str]:
    """Generate research queries using the LLM service."""
    if not llm_service or not hasattr(llm_service, "chat"):
        return []
    if is_bio_domain(domain_context) and not anchor_terms:
        return []
    evidence_lines: List[str] = []
    for card in evidence_cards[:6]:
        title = trim_text(card.get("title"), max_chars=180)
        claim = trim_text(card.get("claim"), max_chars=240)
        if title or claim:
            evidence_lines.append(f"- {title}: {claim}")
    file_lines = [f"- {Path(path).stem}" for path in generated_files[:10] if str(path).strip()]
    anchor_lines = [f"- {term}" for term in anchor_terms[:8]]
    method_lines = [f"- {term}" for term in (method_entities or [])[:8]]
    prompt = f"""Generate {max_queries} or fewer concise scholarly search queries for paper retrieval.
Return STRICT JSON only: {{"queries": ["..."]}}

Task title: {task_title}
Task description: {trim_text(task_description, max_chars=1200)}
README summary: {trim_text(readme_summary, max_chars=1800)}
Domain context: {domain_context}
Anchor terms that must define the query domain:
{chr(10).join(anchor_lines) or '(none)'}
Method entities that should prefer canonical/original papers when relevant:
{chr(10).join(method_lines) or '(none)'}
Top evidence cards:
{chr(10).join(evidence_lines) or '(none)'}
Generated files:
{chr(10).join(file_lines) or '(none)'}

Rules:
1. Focus on papers that explain methods, datasets, baselines, or metric conventions relevant to this report.
2. Prefer keyword-rich queries, not natural language questions.
3. Keep each query under 16 words.
4. Do not include quotes or boolean operators.
5. Stay inside the same scientific domain as the anchor terms.
6. If the context is bioinformatics or biomedical, every query must stay explicitly in-domain and include at least one anchor term.
7. Avoid ambiguous standalone terms like bias or fairness unless the task is actually about model or social bias.
8. If method entities are present, prioritize original or canonical method papers for those entities.
"""
    try:
        raw = llm_service.chat(prompt=prompt, temperature=0.0)
    except Exception as exc:
        logger.warning("DeepResearch query rewrite failed: %s", exc)
        return []
    parsed = extract_json_object(raw)
    if not isinstance(parsed, dict):
        return []
    sanitized = [
        sanitize_query(
            item,
            domain_context=domain_context,
            anchor_terms=anchor_terms,
        )
        for item in (parsed.get("queries") or [])
    ]
    return uniq_str_list([item for item in sanitized if item])[:max_queries]


def generate_queries_heuristic(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    evidence_cards: List[Dict[str, Any]],
    generated_files: List[str],
    max_queries: int,
    domain_context: str,
    anchor_terms: List[str],
    method_entities: Optional[List[str]],
) -> List[str]:
    """Generate research queries heuristically."""
    anchor_terms = uniq_str_list(anchor_terms or [])
    method_entities = uniq_str_list(method_entities or [])
    if is_bio_domain(domain_context) and not anchor_terms:
        return []
    method_queries = build_method_query_seeds(
        task_title=task_title,
        task_description=task_description,
        readme_summary=readme_summary,
        method_entities=method_entities,
        max_queries=max_queries,
        domain_context=domain_context,
        anchor_terms=anchor_terms,
    )
    if method_queries:
        return method_queries[:max_queries]
    if is_bio_domain(domain_context):
        anchor_keys = {term.casefold() for term in anchor_terms}
        has_reactome = "reactome" in anchor_keys
        has_pathway = any("pathway" in key for key in anchor_keys)
        has_enrichment = any("enrichment" in key for key in anchor_keys)
        has_onco = bool(anchor_keys & {"oncogenic", "oncology", "cancer", "tumor", "disease"})
        queries: List[str] = []
        if has_pathway or has_enrichment or has_reactome:
            if has_reactome:
                queries.append("Reactome pathway enrichment FDR correction methods")
                queries.append("Reactome pathway enrichment disease association interpretation")
            else:
                queries.append("pathway enrichment FDR correction methods")
                queries.append("pathway enrichment disease association interpretation")
            queries.append("gene set enrichment analysis metric interpretation")
            if has_onco:
                queries.append("oncogenic gene set pathway enrichment benchmark studies")
        elif anchor_terms:
            queries.append(" ".join(anchor_terms[:4]))
            context_text = "\n".join([task_title, task_description, readme_summary])
            if has_term(context_text, "clustering"):
                queries.append(f"{' '.join(anchor_terms[:3])} clustering comparison")
            if has_term(context_text, "single-cell"):
                queries.append(f"{' '.join(anchor_terms[:3])} single-cell paper")
        if not queries:
            queries.append(trim_text(task_title or task_description or "bioinformatics methods paper", max_chars=80))
        sanitized = [
            sanitize_query(
                item,
                domain_context=domain_context,
                anchor_terms=anchor_terms,
            )
            for item in queries
        ]
        return uniq_str_list([item for item in sanitized if item])[:max_queries]

    keyword_pool: List[str] = []
    keyword_pool.extend(extract_keywords(task_title))
    keyword_pool.extend(extract_keywords(task_description))
    keyword_pool.extend(extract_keywords(readme_summary)[:12])
    for card in evidence_cards[:8]:
        keyword_pool.extend(extract_keywords(str(card.get("title") or ""))[:4])
        keyword_pool.extend(extract_keywords(str(card.get("claim") or ""))[:4])
    for path_text in generated_files[:12]:
        keyword_pool.extend(extract_keywords(Path(str(path_text)).stem)[:3])
    keywords = uniq_str_list(keyword_pool)
    topic = trim_text(task_title or task_description or "experimental study", max_chars=180)
    lead_terms = keywords[:6]
    queries: List[str] = []
    if topic:
        queries.append(topic)
        queries.append(f"{topic} benchmark")
    if lead_terms:
        queries.append(" ".join(lead_terms[:4]))
        queries.append(" ".join(lead_terms[:3] + ["comparison"]))
    if len(lead_terms) >= 2:
        queries.append(f"{lead_terms[0]} {lead_terms[1]} experimental results")
    sanitized = [
        sanitize_query(
            item,
            domain_context=domain_context,
            anchor_terms=anchor_terms,
        )
        for item in queries
    ]
    return uniq_str_list([item for item in sanitized if item])[:max_queries]


def generate_queries(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    evidence_cards: List[Dict[str, Any]],
    generated_files: List[str],
    domain_context: str,
    anchor_terms: List[str],
    method_entities: Optional[List[str]],
    llm_service: Optional[Any] = None,
) -> List[str]:
    """Generate research queries using LLM or heuristic fallback."""
    max_queries = max(1, read_int_env("REPORT_PAPER_RESEARCH_MAX_QUERIES", default=4))
    llm_queries = generate_queries_with_llm(
        task_title=task_title,
        task_description=task_description,
        readme_summary=readme_summary,
        evidence_cards=evidence_cards,
        generated_files=generated_files,
        max_queries=max_queries,
        domain_context=domain_context,
        anchor_terms=anchor_terms,
        method_entities=method_entities,
        llm_service=llm_service,
    )
    heuristic_queries = generate_queries_heuristic(
        task_title=task_title,
        task_description=task_description,
        readme_summary=readme_summary,
        evidence_cards=evidence_cards,
        generated_files=generated_files,
        max_queries=max_queries,
        domain_context=domain_context,
        anchor_terms=anchor_terms,
        method_entities=method_entities,
    )
    return uniq_str_list(heuristic_queries + llm_queries)[:max_queries]
