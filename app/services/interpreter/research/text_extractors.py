"""Text extraction and entity recognition utilities for research."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def extract_keywords(text: str) -> List[str]:
    """Extract ordered keywords from free text."""
    if not text:
        return []
    expanded_text = re.sub(r"[_/\\-]+", " ", str(text or ""))
    candidates: List[str] = []
    candidates.extend(re.findall(r"`([^`]{2,80})`", text))
    candidates.extend(re.findall(r"\b[A-Z][A-Za-z0-9_\-/]{2,}\b", text))
    candidates.extend(re.findall(r"\b[a-zA-Z][a-zA-Z0-9_\-/]{3,}\b", text))
    candidates.extend(re.findall(r"\b[A-Z][A-Za-z0-9]{2,}\b", expanded_text))
    candidates.extend(re.findall(r"\b[a-zA-Z][a-zA-Z0-9]{3,}\b", expanded_text))
    stopwords = {
        "about",
        "actual",
        "agent",
        "analyses",
        "this",
        "that",
        "with",
        "from",
        "using",
        "used",
        "results",
        "result",
        "report",
        "reporting",
        "analysis",
        "analyze",
        "dataset",
        "datasets",
        "method",
        "methods",
        "metric",
        "metrics",
        "paper",
        "papers",
        "study",
        "their",
        "there",
        "have",
        "were",
        "when",
        "only",
        "into",
        "between",
        "through",
        "based",
        "experimental",
        "english",
        "requirements",
        "requirement",
        "readme",
        "reference",
        "references",
        "include",
        "including",
        "keep",
        "write",
        "words",
        "word",
        "comprehensive",
        "completed",
        "upstream",
        "generated",
        "artifacts",
        "artifact",
        "section",
        "sections",
        "visualizations",
        "visualization",
        "figures",
        "figure",
        "tables",
        "table",
        "identifier",
        "available",
        "concrete",
        "quantitative",
        "findings",
        "claims",
        "grounded",
        "computed",
        "values",
        "invent",
        "task",
        "tasks",
        "required",
    }
    ordered: List[str] = []
    seen = set()
    for item in candidates:
        text_item = re.sub(r"\s+", " ", str(item or "")).strip(" .,:;()[]{}")
        if len(text_item) < 3:
            continue
        key = text_item.casefold()
        if key in stopwords or key in seen:
            continue
        seen.add(key)
        ordered.append(text_item)
    return ordered


def normalize_entity_text(value: Any) -> str:
    """Normalize entity text by collapsing whitespace and punctuation."""
    return re.sub(r"\s+", " ", str(value or "")).strip(" .,:;()[]{}")


def canonicalize_method_phrase(value: Any) -> str:
    """Canonicalize a method phrase into a more stable form."""
    text = normalize_entity_text(value)
    if not text:
        return ""
    for pattern in (
        r"(conditional\s+cell[-\s]specific\s+network)",
        r"(cell[-\s]specific\s+network)",
        r"(conditional\s+network\s+degree\s+matrix)",
        r"(network\s+degree\s+matrix)",
        r"(gene\s+expression\s+matrix)",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return normalize_entity_text(match.group(1))
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^(?:constructed\s+(?:using|from)|derived\s+from|based\s+on)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return normalize_entity_text(text)


def extract_domain_phrases(*texts: str) -> List[str]:
    """Extract canonical domain-specific phrases from texts."""
    patterns: List[Tuple[str, str]] = [
        ("RNA-binding protein", r"\brna[-\s]?binding\s+proteins?\b|\brbps?\b"),
        ("protein binding", r"\bprotein[-\s]?binding\b"),
        ("protein sequence", r"\bprotein\s+sequences?\b"),
        ("BLASTP", r"\bblastp\b"),
        ("feature importance", r"\bfeature\s+importance\b"),
        ("terminal ablation", r"\bterminal\s+ablation\b"),
        ("threshold scan", r"\bthreshold\s+scan\b"),
        ("single-cell RNA-seq", r"\bsingle[-\s]cell(?:\s+rna[-\s]?seq)?\b"),
        ("single-cell transcriptomics", r"\bsingle[-\s]cell\s+transcriptomic\w*\b"),
        ("cell-specific network", r"\bcell[-\s]specific\s+network\b"),
        ("conditional cell-specific network", r"\bconditional\s+cell[-\s]specific\s+network\b"),
        ("gene expression matrix", r"\bgene\s+expression\s+matrix\b"),
        ("network degree matrix", r"\bnetwork\s+degree\s+matrix\b"),
        ("conditional network degree matrix", r"\bconditional\s+network\s+degree\s+matrix\b"),
        ("pathway enrichment", r"\bpathway\s+enrichment\b"),
        ("gene set", r"\bgene\s+set\b"),
        ("reactome", r"\breactome\b"),
        ("clustering", r"\bcluster(?:ing)?\b"),
        ("ClinVar", r"\bclinvar\b"),
        ("GWAS", r"\bgwas\b|\bgenome[-\s]wide\s+association\b"),
        ("gene variant", r"\bgene\s+variants?\b|\bgenetic\s+variants?\b"),
        ("bioinformatics", r"\bbioinformatics?\b"),
    ]
    found: List[str] = []
    seen = set()
    for text in texts:
        blob = re.sub(r"[_/\\-]+", " ", str(text or ""))
        if not blob.strip():
            continue
        for canonical, pattern in patterns:
            if not re.search(pattern, blob, flags=re.IGNORECASE):
                continue
            key = canonical.casefold()
            if key in seen:
                continue
            seen.add(key)
            found.append(canonical)
    return found


def extract_method_entities(*texts: str) -> List[str]:
    """Extract method-related entities and abbreviations from texts."""
    acronym_stopwords = {
        "README",
        "JSON",
        "CSV",
        "TSV",
        "THE",
        "SINGLE",
        "CELL",
        "WORK",
        "UIC",
        "ARI",
        "NMI",
        "PCA",
        "PC",
        "KMEANS",
        "RNA",
        "DNA",
    }
    entities: List[str] = []
    seen = set()

    def add(value: Any) -> None:
        text = normalize_entity_text(value)
        if len(text) < 2:
            return
        if re.fullmatch(r"[A-Z][A-Z0-9]{1,10}", text) and text in acronym_stopwords:
            return
        key = text.casefold()
        if key in seen:
            return
        seen.add(key)
        entities.append(text)

    relation_pattern = re.compile(
        r"\b([A-Z][A-Z0-9]{1,10})\b[^.\n]{0,120}?\b(?:derived from|constructed using|constructed from|based on)\b[^.\n]{0,120}?\b([A-Z][A-Z0-9]{1,10})\b",
        flags=re.IGNORECASE,
    )
    alias_pattern = re.compile(
        r"([A-Za-z][A-Za-z0-9\-\s]{3,120}?)\s*\(([A-Z][A-Z0-9]{1,10})\)"
    )
    for text in texts:
        blob = str(text or "")
        if not blob.strip():
            continue
        for full, abbr in alias_pattern.findall(blob):
            normalized_full = canonicalize_method_phrase(full)
            phrase_match = re.search(
                r"(gene\s+expression\s+matrix|network\s+degree\s+matrix|conditional\s+network\s+degree\s+matrix|cell[-\s]specific\s+network|conditional\s+cell[-\s]specific\s+network)$",
                normalized_full,
                flags=re.IGNORECASE,
            )
            if phrase_match:
                normalized_full = normalize_entity_text(phrase_match.group(1))
            full_key = normalized_full.casefold()
            if any(
                marker in full_key
                for marker in (
                    "network",
                    "matrix",
                    "representation",
                    "single-cell",
                    "expression",
                    "transcript",
                )
            ):
                add(str(abbr).upper())
                add(normalized_full)
        for left, right in relation_pattern.findall(blob):
            add(str(left).upper())
            add(str(right).upper())
        for token in re.findall(r"\b[A-Z][A-Z0-9]{1,10}\b", blob):
            if 2 <= len(token) <= 5:
                add(token.upper())

    priority = ["CCSN", "CSN", "CNDM", "NDM", "GEM"]
    ordered: List[str] = []
    ordered_seen = set()
    for token in priority:
        for entity in entities:
            if entity.casefold() != token.casefold() or entity.casefold() in ordered_seen:
                continue
            ordered.append(entity)
            ordered_seen.add(entity.casefold())
    for entity in entities:
        key = entity.casefold()
        if key in ordered_seen:
            continue
        ordered.append(entity)
        ordered_seen.add(key)
    return ordered


def extract_method_aliases(*texts: str) -> List[Dict[str, str]]:
    """Extract method abbreviation/full-name pairs from texts."""
    alias_pattern = re.compile(
        r"([A-Za-z][A-Za-z0-9\-\s]{3,160}?)\s*\(([A-Z][A-Z0-9]{1,10})\)"
    )
    aliases: List[Dict[str, str]] = []
    seen = set()
    for text in texts:
        blob = str(text or "")
        if not blob.strip():
            continue
        for full, abbr in alias_pattern.findall(blob):
            normalized_full = canonicalize_method_phrase(full)
            if not normalized_full:
                continue
            if not (
                re.search(r"\b(network|matrix|representation|embedding)\b", normalized_full, flags=re.IGNORECASE)
                or re.search(r"\bsingle[-\s]cell\b", blob, flags=re.IGNORECASE)
            ):
                continue
            key = (str(abbr).upper(), normalized_full.casefold())
            if key in seen:
                continue
            seen.add(key)
            aliases.append({"abbr": str(abbr).upper(), "full": normalized_full})
    return aliases


def has_term(text: str, term: str) -> bool:
    """Check whether a normalized term occurs in text."""
    blob = str(text or "").casefold()
    needle = str(term or "").casefold().strip()
    if len(needle) < 3:
        return False
    if re.fullmatch(r"[a-z0-9_-]{2,8}", needle):
        return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", blob) is not None
    return needle in blob


def matching_terms(text: str, terms: List[str]) -> List[str]:
    """Return ordered unique terms that appear in text."""
    matched: List[str] = []
    seen = set()
    for term in terms or []:
        normalized = normalize_entity_text(term)
        if len(normalized) < 2:
            continue
        key = normalized.casefold()
        if key in seen:
            continue
        if not has_term(text, normalized):
            continue
        seen.add(key)
        matched.append(normalized)
    return matched


def is_bio_domain(domain_context: str) -> bool:
    """Check whether a domain label is explicitly bio-focused."""
    return str(domain_context or "").strip().casefold() in {"biomedical", "bioinformatics"}
