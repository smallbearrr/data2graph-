"""Research agent submodules for deep paper research."""

from .deep_research_agent import DeepResearchAgent
from .research_artifacts import ResearchArtifactWriter
from .research_ranking import ResearchPaperRanker
from .research_stage_runner import DeepResearchStageRunner
from .search_providers import (
    search_arxiv,
    search_biorxiv,
    search_crossref,
    search_pubmed,
    lookup_biorxiv_by_doi,
    hydrate_preprint_rows,
    lookup_method_papers,
)
from .text_extractors import (
    extract_keywords,
    normalize_entity_text,
    canonicalize_method_phrase,
    extract_domain_phrases,
    extract_method_entities,
    extract_method_aliases,
    has_term,
    matching_terms,
    is_bio_domain,
)
from .query_builder import (
    build_query_context,
    build_method_query_seeds,
    build_method_lookup_queries,
    derive_method_focus_entities,
    sanitize_query,
    generate_queries_with_llm,
    generate_queries_heuristic,
    generate_queries,
)

__all__ = [
    'DeepResearchAgent',
    'DeepResearchStageRunner',
    'ResearchArtifactWriter',
    'ResearchPaperRanker',
    # search_providers
    'search_arxiv',
    'search_biorxiv',
    'search_crossref',
    'search_pubmed',
    'lookup_biorxiv_by_doi',
    'hydrate_preprint_rows',
    'lookup_method_papers',
    # text_extractors
    'extract_keywords',
    'normalize_entity_text',
    'canonicalize_method_phrase',
    'extract_domain_phrases',
    'extract_method_entities',
    'extract_method_aliases',
    'has_term',
    'matching_terms',
    'is_bio_domain',
    # query_builder
    'build_query_context',
    'build_method_query_seeds',
    'build_method_lookup_queries',
    'derive_method_focus_entities',
    'sanitize_query',
    'generate_queries_with_llm',
    'generate_queries_heuristic',
    'generate_queries',
]
