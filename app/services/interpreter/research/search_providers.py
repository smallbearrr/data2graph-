from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List
from urllib.parse import quote_plus
from xml.etree import ElementTree as ET

import requests

from ..shared.evidence_store import EvidenceStore
from app.utils.env_utils import read_int_env
from app.utils.text_utils import trim_text
from .query_builder import build_method_lookup_queries
from .text_extractors import extract_keywords

logger = logging.getLogger(__name__)


def search_arxiv(query: str, *, max_results: int, session: requests.Session) -> List[Dict[str, Any]]:
    """Search arXiv for papers matching the query."""
    url = (
        "https://export.arxiv.org/api/query?search_query=all:"
        f"{quote_plus(query)}&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    )
    response = session.get(url, timeout=20)
    response.raise_for_status()
    root = ET.fromstring(response.text)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    rows: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        abs_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            href = str(link.attrib.get("href") or "").strip()
            title = str(link.attrib.get("title") or "").strip().lower()
            rel = str(link.attrib.get("rel") or "").strip().lower()
            if title == "pdf" or (rel == "related" and href.endswith(".pdf")):
                pdf_url = href
                break
        authors = [
            (author.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for author in entry.findall("atom:author", ns)
        ]
        title = trim_text(
            entry.findtext("atom:title", default="", namespaces=ns),
            max_chars=600,
        )
        abstract = trim_text(
            entry.findtext("atom:summary", default="", namespaces=ns),
            max_chars=4000,
        )
        published_at = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        arxiv_id = abs_url.rstrip("/").split("/")[-1] if abs_url else ""
        doi = (entry.findtext("arxiv:doi", default="", namespaces=ns) or "").strip()
        rows.append(
            {
                "title": title,
                "authors": [name for name in authors if name],
                "summary": abstract,
                "abstract": abstract,
                "url": abs_url or f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": pdf_url or (f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None),
                "kind": "paper",
                "source_kind": "paper",
                "source_tier": "primary",
                "venue": "arXiv",
                "published_at": published_at or None,
                "year": published_at[:4] if published_at else None,
                "arxiv_id": arxiv_id or None,
                "doi": doi or None,
                "query": query,
                "provider": "arxiv",
            }
        )
    return rows


def search_biorxiv(query: str, *, max_results: int, session: requests.Session) -> List[Dict[str, Any]]:
    """Search bioRxiv for papers matching the query."""
    window_days = max(90, read_int_env("REPORT_PAPER_RESEARCH_BIORXIV_WINDOW_DAYS", default=365))
    max_pages = max(1, min(3, read_int_env("REPORT_PAPER_RESEARCH_BIORXIV_MAX_PAGES", default=1)))
    category_names = [
        "bioinformatics",
        "genomics",
        "systems biology",
        "cancer biology",
        "genetics",
        "molecular biology",
        "cell biology",
    ]
    
    # Extract keywords from query for filtering
    query_terms = [
        term.casefold()
        for term in extract_keywords(query)
        if len(str(term or "").strip()) >= 3
    ]
    
    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=window_days)
    rows: List[Dict[str, Any]] = []
    seen = set()
    
    for category in category_names:
        cursor = 0
        for _ in range(max_pages):
            try:
                response = session.get(
                    (
                        "https://api.biorxiv.org/details/biorxiv/"
                        f"{start_date.isoformat()}/{end_date.isoformat()}/{cursor}/json"
                    ),
                    params={"category": category.replace(" ", "_")},
                    timeout=20,
                )
                response.raise_for_status()
                body = response.json() if response.content else {}
            except Exception as exc:
                logger.info("bioRxiv search failed for %s (%s): %s", query, category, exc)
                break
            
            collection = body.get("collection") if isinstance(body, dict) else []
            if not isinstance(collection, list) or not collection:
                break
            
            for item in collection:
                if not isinstance(item, dict):
                    continue
                title = trim_text(item.get("title"), max_chars=600)
                abstract = trim_text(item.get("abstract"), max_chars=4000)
                doi = str(item.get("doi") or "").strip()
                if not title or not doi:
                    continue
                
                candidate_text = " ".join(
                    [title, abstract, str(item.get("category") or "")]
                ).casefold()
                overlap = sum(1 for term in query_terms if term in candidate_text)
                if query_terms and overlap == 0:
                    continue
                
                version = str(item.get("version") or "1").strip() or "1"
                source_key = (doi.casefold(), version)
                if source_key in seen:
                    continue
                seen.add(source_key)
                
                content_path = f"https://www.biorxiv.org/content/{doi}v{version}"
                rows.append(
                    {
                        "title": title,
                        "authors": [
                            part.strip()
                            for part in str(item.get("authors") or "").split(";")
                            if part.strip()
                        ],
                        "summary": abstract,
                        "abstract": abstract,
                        "url": content_path,
                        "pdf_url": f"{content_path}.full.pdf",
                        "kind": "paper",
                        "source_kind": "paper",
                        "source_tier": "primary",
                        "venue": "bioRxiv",
                        "published_at": str(item.get("date") or "").strip() or None,
                        "year": str(item.get("date") or "").strip()[:4] or None,
                        "arxiv_id": None,
                        "doi": doi,
                        "query": query,
                        "provider": "biorxiv",
                        "category": str(item.get("category") or "").strip() or None,
                        "query_overlap": overlap,
                    }
                )
                if len(rows) >= max_results:
                    break
            if len(rows) >= max_results:
                break
            
            messages = body.get("messages") if isinstance(body, dict) else []
            first_message = messages[0] if isinstance(messages, list) and messages else {}
            try:
                total_count = int(first_message.get("count") or 0)
            except Exception:
                total_count = 0
            cursor += 100
            if len(collection) < 100 or (total_count and cursor >= total_count):
                break
        if len(rows) >= max_results:
            break
    
    rows.sort(
        key=lambda row: (
            -int(row.get("query_overlap") or 0),
            str(row.get("published_at") or ""),
            str(row.get("title") or ""),
        )
    )
    return rows[:max_results]


def lookup_biorxiv_by_doi(doi: str, *, session: requests.Session) -> List[Dict[str, Any]]:
    """Look up a paper on bioRxiv/medRxiv by DOI."""
    normalized_doi = str(doi or "").strip().lower()
    if not normalized_doi or not normalized_doi.startswith("10.1101/"):
        return []
    
    rows: List[Dict[str, Any]] = []
    for server in ("biorxiv", "medrxiv"):
        try:
            response = session.get(
                f"https://api.biorxiv.org/details/{server}/{normalized_doi}/na/json",
                timeout=20,
            )
            response.raise_for_status()
            body = response.json() if response.content else {}
        except Exception as exc:
            logger.info("%s DOI lookup failed for %s: %s", server, normalized_doi, exc)
            continue
        
        collection = body.get("collection") if isinstance(body, dict) else []
        if not isinstance(collection, list) or not collection:
            continue
        
        for item in collection:
            if not isinstance(item, dict):
                continue
            title = trim_text(item.get("title"), max_chars=600)
            if not title:
                continue
            
            version = str(item.get("version") or "1").strip() or "1"
            content_path = f"https://www.{server}.org/content/{normalized_doi}v{version}"
            rows.append(
                {
                    "title": title,
                    "authors": [
                        part.strip()
                        for part in str(item.get("authors") or "").split(";")
                        if part.strip()
                    ],
                    "summary": trim_text(item.get("abstract"), max_chars=4000),
                    "abstract": trim_text(item.get("abstract"), max_chars=4000),
                    "url": content_path,
                    "pdf_url": f"{content_path}.full.pdf",
                    "kind": "paper",
                    "source_kind": "paper",
                    "source_tier": "primary",
                    "venue": "bioRxiv" if server == "biorxiv" else "medRxiv",
                    "published_at": str(item.get("date") or "").strip() or None,
                    "year": str(item.get("date") or "").strip()[:4] or None,
                    "arxiv_id": None,
                    "doi": normalized_doi,
                    "provider": server,
                }
            )
        if rows:
            break
    return rows


def search_pubmed(query: str, *, max_results: int, session: requests.Session) -> List[Dict[str, Any]]:
    """Search PubMed for papers matching the query."""
    search_response = session.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={
            "db": "pubmed",
            "retmode": "json",
            "retmax": max_results,
            "sort": "relevance",
            "term": query,
        },
        timeout=20,
    )
    search_response.raise_for_status()
    search_body = search_response.json() if search_response.content else {}
    search_result = search_body.get("esearchresult") if isinstance(search_body, dict) else {}
    id_list = search_result.get("idlist") if isinstance(search_result, dict) else []
    pmids = [str(item).strip() for item in (id_list or []) if str(item).strip()]
    if not pmids:
        return []
    
    fetch_response = session.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        params={
            "db": "pubmed",
            "retmode": "xml",
            "id": ",".join(pmids),
        },
        timeout=20,
    )
    fetch_response.raise_for_status()
    root = ET.fromstring(fetch_response.text)
    rows: List[Dict[str, Any]] = []
    
    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//PMID") or "").strip()
        title = trim_text(article.findtext(".//ArticleTitle"), max_chars=600)
        if not title:
            continue
        
        abstract_parts = [
            trim_text(node.text or "", max_chars=1200)
            for node in article.findall(".//Abstract/AbstractText")
            if trim_text(node.text or "", max_chars=1200)
        ]
        abstract = trim_text(" ".join(abstract_parts), max_chars=4000)
        
        authors: List[str] = []
        for author in article.findall(".//AuthorList/Author"):
            last_name = trim_text(author.findtext("LastName"), max_chars=80)
            fore_name = trim_text(author.findtext("ForeName"), max_chars=120)
            collective = trim_text(author.findtext("CollectiveName"), max_chars=160)
            full = " ".join(part for part in [fore_name, last_name] if part).strip() or collective
            if full:
                authors.append(full)
        
        journal = trim_text(article.findtext(".//Journal/Title"), max_chars=240)
        pub_year = (
            trim_text(article.findtext(".//PubDate/Year"), max_chars=8)
            or trim_text(article.findtext(".//ArticleDate/Year"), max_chars=8)
        )
        doi = ""
        for id_node in article.findall(".//ArticleIdList/ArticleId"):
            if str(id_node.attrib.get("IdType") or "").strip().lower() == "doi":
                doi = trim_text(id_node.text or "", max_chars=160)
                break
        
        rows.append(
            {
                "title": title,
                "authors": authors,
                "summary": abstract,
                "abstract": abstract,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
                "pdf_url": None,
                "kind": "paper",
                "source_kind": "paper",
                "source_tier": "primary",
                "venue": journal or "PubMed",
                "published_at": None,
                "year": pub_year or None,
                "arxiv_id": None,
                "doi": doi or None,
                "query": query,
                "provider": "pubmed",
                "pmid": pmid or None,
            }
        )
    return rows


def search_crossref(query: str, *, max_results: int, session: requests.Session) -> List[Dict[str, Any]]:
    """Search Crossref for papers matching the query."""
    response = session.get(
        "https://api.crossref.org/works",
        params={"query": query, "rows": max_results},
        timeout=20,
        headers={"User-Agent": "result-interpreter/1.0 (deep research)"},
    )
    response.raise_for_status()
    body = response.json() if response.content else {}
    message = body.get("message") if isinstance(body, dict) else {}
    items = message.get("items") if isinstance(message, dict) else []
    rows: List[Dict[str, Any]] = []
    
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        title_list = item.get("title") or []
        title = trim_text(title_list[0] if title_list else "", max_chars=600)
        if not title:
            continue
        
        authors: List[str] = []
        for author in item.get("author") or []:
            if not isinstance(author, dict):
                continue
            given = str(author.get("given") or "").strip()
            family = str(author.get("family") or "").strip()
            full = " ".join(part for part in [given, family] if part).strip()
            if full:
                authors.append(full)
        
        date_parts = (((item.get("issued") or {}).get("date-parts") or [[None]])[0] or [None])
        year = date_parts[0] if date_parts else None
        venue_list = item.get("container-title") or []
        abstract = re.sub(r"<[^>]+>", " ", str(item.get("abstract") or "")).strip()
        
        pdf_url = None
        for link in item.get("link") or []:
            if not isinstance(link, dict):
                continue
            if str(link.get("content-type") or "").strip().lower() == "application/pdf":
                pdf_url = str(link.get("URL") or "").strip() or None
                break
        
        rows.append(
            {
                "title": title,
                "authors": authors,
                "summary": trim_text(abstract, max_chars=4000),
                "abstract": trim_text(abstract, max_chars=4000),
                "url": str(item.get("URL") or "").strip() or None,
                "pdf_url": pdf_url,
                "kind": "paper",
                "source_kind": "paper",
                "source_tier": "secondary",
                "venue": str(venue_list[0] if venue_list else "").strip() or "Crossref",
                "published_at": None,
                "year": year,
                "arxiv_id": None,
                "doi": str(item.get("DOI") or "").strip() or None,
                "query": query,
                "provider": "crossref",
            }
        )
    return rows


def hydrate_preprint_rows(papers: List[Dict[str, Any]], *, session: requests.Session) -> List[Dict[str, Any]]:
    """Hydrate paper rows with preprint information from bioRxiv/medRxiv."""
    hydrated: Dict[str, Dict[str, Any]] = {}

    def _provider_rank(row: Dict[str, Any]) -> int:
        provider = str(row.get("provider") or "").strip().lower()
        if provider in {"biorxiv", "medrxiv"}:
            return 3
        if provider == "pubmed":
            return 2
        if provider == "crossref":
            return 1
        return 0

    def _upsert(row: Dict[str, Any]) -> None:
        source_key = EvidenceStore.source_identity_key(row)
        if not source_key:
            return
        existing = hydrated.get(source_key)
        if existing is None or _provider_rank(row) > _provider_rank(existing):
            hydrated[source_key] = row

    for paper in papers or []:
        if not isinstance(paper, dict):
            continue
        _upsert(paper)
        doi = str(paper.get("doi") or "").strip().lower()
        if not doi.startswith("10.1101/"):
            continue
        for preprint_row in lookup_biorxiv_by_doi(doi, session=session):
            if "query" not in preprint_row:
                preprint_row["query"] = paper.get("query")
            _upsert(preprint_row)
    
    return list(hydrated.values())


def lookup_method_papers(
    *,
    task_title: str,
    task_description: str,
    readme_summary: str,
    method_entities: List[str],
    method_aliases: List[Dict[str, str]],
    domain_phrases: List[str],
    domain_context: str,
    anchor_terms: List[str],
    max_papers: int,
    session: requests.Session,
) -> List[Dict[str, Any]]:
    """Look up papers related to method entities."""
    lookup_queries = build_method_lookup_queries(
        task_title=task_title,
        task_description=task_description,
        readme_summary=readme_summary,
        method_entities=method_entities,
        method_aliases=method_aliases,
        domain_phrases=domain_phrases,
        domain_context=domain_context,
        anchor_terms=anchor_terms,
        max_queries=max(4, min(10, max_papers)),
    )
    if not lookup_queries:
        return []
    
    rows: List[Dict[str, Any]] = []
    per_query_results = max(2, min(5, max_papers))
    
    for query in lookup_queries:
        try:
            rows.extend(search_pubmed(query, max_results=per_query_results, session=session))
        except Exception as exc:
            logger.info("PubMed lookup failed for %s: %s", query, exc)
        try:
            rows.extend(search_crossref(query, max_results=per_query_results, session=session))
        except Exception as exc:
            logger.info("Crossref lookup failed for %s: %s", query, exc)
    
    return hydrate_preprint_rows(rows, session=session)
