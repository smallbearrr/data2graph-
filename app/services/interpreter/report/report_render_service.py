from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.interpreter.shared.evidence_store import EvidenceStore


class ReportRenderService:
    def __init__(self, owner: Any) -> None:
        self.owner = owner

    @staticmethod
    def strip_public_reference_section(report_markdown: str) -> str:
        text = str(report_markdown or "").strip()
        marker = "\n## References\n"
        if marker in text:
            return text.rsplit(marker, 1)[0].rstrip()
        return text

    @staticmethod
    def select_public_paper_source(note: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(note, dict):
            return None
        for source in note.get("sources") or []:
            if not isinstance(source, dict):
                continue
            source_kind = str(source.get("source_kind") or source.get("kind") or "").strip().lower()
            looks_like_paper = source_kind == "paper" or any(
                str(source.get(key) or "").strip() for key in ("doi", "arxiv_id", "title", "pdf_url")
            )
            if not looks_like_paper:
                continue
            normalized = EvidenceStore._normalize_sources([source])
            if normalized:
                return normalized[0]
        return None

    def note_method_entities(self, note: Dict[str, Any]) -> List[str]:
        if not isinstance(note, dict):
            return []
        metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
        values = metadata.get("method_entities") if isinstance(metadata, dict) else []
        return [
            str(item).strip()
            for item in (values or [])
            if str(item).strip()
        ]

    def note_is_method_paper(self, note: Dict[str, Any]) -> bool:
        if self.select_public_paper_source(note) is None:
            return False
        tags = {str(item).strip().lower() for item in (note.get("tags") or []) if str(item).strip()}
        if "paper:method" in tags:
            return True
        metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
        if bool(metadata.get("is_method_paper")):
            return True
        return False

    @staticmethod
    def format_public_bibliography_entry(source: Dict[str, Any]) -> str:
        authors = [str(x).strip() for x in (source.get("authors") or []) if str(x).strip()]
        if len(authors) > 3:
            authors_text = ", ".join(authors[:3]) + ", et al."
        else:
            authors_text = ", ".join(authors)
        title = str(source.get("title") or "Untitled paper").strip()
        venue = str(source.get("venue") or "").strip()
        year = str(source.get("year") or "").strip()
        doi = str(source.get("doi") or "").strip()
        arxiv_id = str(source.get("arxiv_id") or "").strip()
        url = str(source.get("url") or source.get("pdf_url") or "").strip()
        parts: List[str] = []
        if authors_text:
            parts.append(authors_text)
        if title:
            parts.append(f"{title}.")
        if venue and year:
            parts.append(f"{venue}, {year}.")
        elif venue:
            parts.append(f"{venue}.")
        elif year:
            parts.append(f"{year}.")
        if doi:
            parts.append(f"DOI: {doi}.")
        elif arxiv_id:
            parts.append(f"arXiv: {arxiv_id}.")
        if url:
            parts.append(url)
        return " ".join(part.strip() for part in parts if part.strip()).strip()

    @staticmethod
    def canonical_paper_reference_url(url: str) -> str:
        text = str(url or "").strip()
        if not text:
            return ""
        text = text.strip().strip('[](){}<>.,;:!?"\'')
        lowered = text.lower()

        arxiv_match = re.search(r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/([^?#]+)", lowered)
        if arxiv_match:
            arxiv_id = arxiv_match.group(1).strip().rstrip("/")
            if arxiv_id.endswith(".pdf"):
                arxiv_id = arxiv_id[:-4]
            return f"arxiv:{arxiv_id}"

        doi_match = re.search(r"https?://(?:dx\.)?doi\.org/(.+)", lowered)
        if doi_match:
            doi_value = doi_match.group(1).strip().rstrip("/")
            return f"doi:{doi_value}"

        return lowered.rstrip("/")

    @classmethod
    def paper_reference_aliases(cls, source: Dict[str, Any]) -> Set[str]:
        aliases: Set[str] = set()
        if not isinstance(source, dict):
            return aliases

        for key in ("url", "pdf_url"):
            alias = cls.canonical_paper_reference_url(str(source.get(key) or ""))
            if alias:
                aliases.add(alias)

        arxiv_id = str(source.get("arxiv_id") or "").strip()
        if arxiv_id:
            arxiv_variants = [
                f"https://arxiv.org/abs/{arxiv_id}",
                f"http://arxiv.org/abs/{arxiv_id}",
                f"https://arxiv.org/pdf/{arxiv_id}",
                f"http://arxiv.org/pdf/{arxiv_id}",
                f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                f"http://arxiv.org/pdf/{arxiv_id}.pdf",
            ]
            for variant in arxiv_variants:
                alias = cls.canonical_paper_reference_url(variant)
                if alias:
                    aliases.add(alias)

        doi_value = str(source.get("doi") or "").strip()
        if doi_value:
            doi_variants = [
                f"https://doi.org/{doi_value}",
                f"http://doi.org/{doi_value}",
                f"https://dx.doi.org/{doi_value}",
                f"http://dx.doi.org/{doi_value}",
            ]
            for variant in doi_variants:
                alias = cls.canonical_paper_reference_url(variant)
                if alias:
                    aliases.add(alias)

        return aliases

    def normalize_raw_paper_card_citations(
        self,
        *,
        text: str,
        notes_map: Dict[str, Dict[str, Any]],
    ) -> str:
        raw_text = str(text or "")
        if not raw_text or not isinstance(notes_map, dict):
            return raw_text

        url_to_note_id: Dict[str, str] = {}
        paper_note_ids: Set[str] = set()
        for note_id, note in notes_map.items():
            source = self.select_public_paper_source(note if isinstance(note, dict) else {})
            if not source:
                continue
            normalized_note_id = str(note_id).strip()
            if normalized_note_id:
                paper_note_ids.add(normalized_note_id)
            for alias in self.paper_reference_aliases(source):
                url_to_note_id.setdefault(alias, normalized_note_id)

        if not url_to_note_id and not paper_note_ids:
            return raw_text

        def _replace_from_url(url: str, fallback: str) -> str:
            canonical = self.canonical_paper_reference_url(url)
            note_id = url_to_note_id.get(canonical)
            if note_id:
                return f"[Card {note_id}]"
            return fallback

        def _replace_mixed_card(match: re.Match[str]) -> str:
            raw_inner = str(match.group(1) or "")
            card_match = re.search(r"\bCard\s+([A-Za-z0-9_:-]+)\b", raw_inner, flags=re.IGNORECASE)
            if not card_match:
                return match.group(0)
            note_id = str(card_match.group(1) or "").strip()
            if note_id and note_id in notes_map:
                return f"[Card {note_id}]"
            return match.group(0)

        def _replace_bare_note_id(match: re.Match[str]) -> str:
            note_id = str(match.group(1) or "").strip()
            if note_id and note_id in paper_note_ids:
                return f"[Card {note_id}]"
            return match.group(0)

        text_out = re.sub(
            r"\[([^\]\n]+?),\s*(https?://[^\]\s]+)\]",
            lambda match: _replace_from_url(str(match.group(2) or ""), match.group(0)),
            raw_text,
            flags=re.IGNORECASE,
        )
        text_out = re.sub(
            r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)",
            lambda match: _replace_from_url(str(match.group(2) or ""), match.group(0)),
            text_out,
            flags=re.IGNORECASE,
        )
        text_out = re.sub(
            r"\[([^\]\n]*\bCard\s+[A-Za-z0-9_:-]+\b[^\]\n]*)\]",
            _replace_mixed_card,
            text_out,
            flags=re.IGNORECASE,
        )
        text_out = re.sub(
            r"\[([A-Za-z][A-Za-z0-9_:-]{5,})\]",
            _replace_bare_note_id,
            text_out,
            flags=re.IGNORECASE,
        )
        text_out = re.sub(
            r"(?<!\]\()(?<!\]\s)(?P<url>https?://[^\s<>\]\)]+)",
            lambda match: _replace_from_url(str(match.group("url") or ""), match.group(0)),
            text_out,
            flags=re.IGNORECASE,
        )
        return text_out

    def infer_render_method_paper_ids(
        self,
        *,
        chapter: Dict[str, Any],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        existing = self.owner._uniq_str_list(chapter.get("selected_method_paper_ids") or [])
        if existing:
            return [note_id for note_id in existing if note_id in notes_map]

        chapter_role = str(
            chapter.get("chapter_role")
            or self.owner._infer_chapter_role(str(chapter.get("chapter_title") or ""))
            or "other"
        ).strip().lower()
        cap_resolver = getattr(self.owner, "_chapter_supporting_paper_cap", None)
        if callable(cap_resolver):
            paper_cap = max(1, int(cap_resolver(chapter_role) or 1))
        else:
            paper_cap = 2 if chapter_role in {"background", "methods"} else 1

        canonical_to_method_note: Dict[str, str] = {}
        ranked_method_candidates: List[Tuple[int, str, str]] = []
        for note_id, note in (notes_map or {}).items():
            if not isinstance(note, dict):
                continue
            if not self.note_is_method_paper(note):
                continue
            note_key = str(note_id).strip()
            if not note_key:
                continue
            source = self.select_public_paper_source(note) or {}
            for alias in self.paper_reference_aliases(source):
                if alias:
                    canonical_to_method_note.setdefault(alias, note_key)
            metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
            try:
                method_rank = int(metadata.get("method_rank") or 0)
            except (TypeError, ValueError):
                method_rank = 0
            ranked_method_candidates.append(
                (
                    method_rank if method_rank > 0 else 10_000,
                    str(note.get("title") or "").strip().lower(),
                    note_key,
                )
            )

        inferred_ids: List[str] = []
        for url in chapter.get("cited_urls") or []:
            canonical = self.canonical_paper_reference_url(str(url or ""))
            note_id = canonical_to_method_note.get(canonical)
            if note_id:
                inferred_ids.append(note_id)

        if inferred_ids:
            return self.owner._uniq_str_list(inferred_ids)[:paper_cap]

        candidate_ids = self.owner._uniq_str_list(
            chapter.get("selected_paper_evidence")
            or chapter.get("reranked_evidence")
            or chapter.get("candidate_evidence")
            or []
        )
        if candidate_ids:
            candidate_method_ids = [
                note_id
                for note_id in candidate_ids
                if note_id in notes_map and self.note_is_method_paper(notes_map.get(note_id) or {})
            ]
            if candidate_method_ids:
                order_map = {
                    note_id: index
                    for index, (_, _, note_id) in enumerate(sorted(ranked_method_candidates))
                }
                candidate_method_ids.sort(
                    key=lambda note_id: (
                        order_map.get(note_id, 10_000),
                        note_id,
                    )
                )
                return self.owner._uniq_str_list(candidate_method_ids)[:paper_cap]

        ranked_method_candidates.sort()
        return [note_id for _, _, note_id in ranked_method_candidates[:paper_cap]]

    def normalize_chapter_output_for_render(
        self,
        *,
        chapter: Dict[str, Any],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        row = dict(chapter or {})
        row["chapter_role"] = str(
            row.get("chapter_role")
            or self.owner._infer_chapter_role(str(row.get("chapter_title") or ""))
            or "other"
        ).strip().lower() or "other"
        selected_method_paper_ids = self.infer_render_method_paper_ids(
            chapter=row,
            notes_map=notes_map,
        )
        content = str(row.get("content_markdown") or "")
        normalize_numeric = getattr(self.owner, "_normalize_numeric_method_paper_citations", None)
        if callable(normalize_numeric):
            content = normalize_numeric(
                text=content,
                chapter_role=row.get("chapter_role"),
                selected_method_paper_ids=selected_method_paper_ids,
                notes_map=notes_map,
            )
        content = self.normalize_raw_paper_card_citations(
            text=content,
            notes_map=notes_map,
        )
        row["content_markdown"] = content
        if selected_method_paper_ids:
            row["selected_method_paper_ids"] = list(selected_method_paper_ids)
            row["method_paper_selected"] = True
        return row

    def render_chapter_report_section(self, *, chapter: Dict[str, Any]) -> str:
        title = str(chapter.get("chapter_title") or "").strip() or "Untitled Chapter"
        content = str(chapter.get("content_markdown") or "").strip()
        rendered_content = self.owner._append_section_figure_gallery(
            content_markdown=content or "_No content generated._",
            figure_paths=list(chapter.get("section_figures") or []),
        )
        rendered_content = self.owner._append_section_table_previews(
            content_markdown=rendered_content,
            table_paths=list(chapter.get("section_tables") or []),
        )
        return f"## {title}\n\n{rendered_content}\n"

    def rewrite_internal_report_from_chapter_outputs(
        self,
        *,
        report_markdown: str,
        chapter_outputs: List[Dict[str, Any]],
        notes_map: Dict[str, Dict[str, Any]],
    ) -> str:
        rewritten = self.normalize_raw_paper_card_citations(
            text=str(report_markdown or ""),
            notes_map=notes_map,
        )
        ordered = sorted(
            chapter_outputs or [],
            key=lambda item: int((item or {}).get("chapter_id") or 0),
        )
        for chapter in ordered:
            title = str((chapter or {}).get("chapter_title") or "").strip()
            if not title:
                continue
            replacement = self.render_chapter_report_section(chapter=chapter).rstrip() + "\n\n"
            pattern = re.compile(
                rf"(?ms)^##\s+{re.escape(title)}\s*\n.*?(?=^##\s+|\Z)"
            )
            if pattern.search(rewritten):
                rewritten = pattern.sub(replacement, rewritten, count=1)
        return rewritten

    def build_public_report_view(
        self,
        *,
        report_markdown: str,
        chapter_outputs: List[Dict[str, Any]],
        notes_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        note_lookup = notes_map if isinstance(notes_map, dict) else {}
        normalized_chapter_outputs: List[Dict[str, Any]] = []
        for chapter in chapter_outputs or []:
            normalized_chapter_outputs.append(
                self.normalize_chapter_output_for_render(
                    chapter=dict(chapter or {}),
                    notes_map=note_lookup,
                )
            )
        internal_markdown = self.rewrite_internal_report_from_chapter_outputs(
            report_markdown=str(report_markdown or ""),
            chapter_outputs=normalized_chapter_outputs,
            notes_map=note_lookup,
        )
        public_source = self.strip_public_reference_section(internal_markdown)
        citation_pattern = re.compile(r"\[Card\s+([^\]]+)\]", flags=re.IGNORECASE)
        note_to_index: Dict[str, int] = {}
        paper_key_to_index: Dict[str, int] = {}
        bibliography_entries: List[Dict[str, Any]] = []

        for match in citation_pattern.finditer(public_source):
            note_id = str(match.group(1) or "").strip()
            if not note_id:
                continue
            note = note_lookup.get(note_id) or {}
            source = self.select_public_paper_source(note)
            if not source:
                continue
            paper_key = EvidenceStore.source_identity_key(source) or f"note:{note_id}"
            index = paper_key_to_index.get(paper_key)
            if index is None:
                index = len(bibliography_entries) + 1
                paper_key_to_index[paper_key] = index
                bibliography_entries.append(
                    {
                        "index": index,
                        "paper_key": paper_key,
                        "note_ids": [note_id],
                        "title": source.get("title"),
                        "authors": list(source.get("authors") or []),
                        "venue": source.get("venue"),
                        "year": source.get("year"),
                        "doi": source.get("doi"),
                        "arxiv_id": source.get("arxiv_id"),
                        "url": source.get("url"),
                        "pdf_url": source.get("pdf_url"),
                        "query": source.get("query"),
                        "source": source,
                        "formatted_text": self.format_public_bibliography_entry(source),
                    }
                )
            else:
                entry = next(
                    (row for row in bibliography_entries if int(row.get("index") or 0) == index),
                    None,
                )
                if isinstance(entry, dict) and note_id not in (entry.get("note_ids") or []):
                    entry.setdefault("note_ids", []).append(note_id)
            note_to_index.setdefault(note_id, index)

        def _replace_citation(match: re.Match[str]) -> str:
            note_id = str(match.group(1) or "").strip()
            index = note_to_index.get(note_id)
            return f"[{index}]" if index is not None else ""

        public_markdown = citation_pattern.sub(_replace_citation, public_source)
        public_markdown = re.sub(r"[ \t]+\n", "\n", public_markdown)
        public_markdown = re.sub(r"\s+([,.;:])", r"\1", public_markdown)
        public_markdown = re.sub(r"\(\s*\)", "", public_markdown)
        public_markdown = re.sub(r"\n{3,}", "\n\n", public_markdown).strip()
        if bibliography_entries:
            lines = [public_markdown, "", "## References", ""] if public_markdown else ["## References", ""]
            for entry in bibliography_entries:
                lines.append(f"{entry['index']}. {entry['formatted_text']}")
            public_markdown = "\n".join(lines).strip() + "\n"
        elif public_markdown:
            public_markdown = public_markdown + "\n"

        chapter_citation_map: Dict[int, Dict[str, int]] = {}
        chapter_bibliography_map: Dict[int, List[Dict[str, Any]]] = {}
        for chapter in normalized_chapter_outputs:
            chapter_id = int(chapter.get("chapter_id") or 0)
            chapter_note_ids = self.owner._extract_card_ids_from_text(str(chapter.get("content_markdown") or ""))
            mapping = {
                note_id: note_to_index[note_id]
                for note_id in chapter_note_ids
                if note_id in note_to_index
            }
            chapter_citation_map[chapter_id] = mapping
            chapter_bibliography_map[chapter_id] = [
                dict(entry)
                for entry in bibliography_entries
                if any(note_id in mapping for note_id in (entry.get("note_ids") or []))
            ]

        return {
            "public_markdown": public_markdown,
            "internal_markdown": internal_markdown,
            "chapter_outputs": normalized_chapter_outputs,
            "citation_map": note_to_index,
            "bibliography_entries": bibliography_entries,
            "chapter_citation_map": chapter_citation_map,
            "chapter_bibliography_map": chapter_bibliography_map,
        }
