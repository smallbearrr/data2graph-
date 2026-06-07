import json
import logging
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from app.utils.env_utils import read_int_env, read_bool_env

logger = logging.getLogger(__name__)


class EvidenceStore:
    """Evidence store backed by Chroma only."""

    SOURCE_TIERS = {"official", "primary", "secondary", "unknown", "local"}
    SOURCE_KINDS = {
        "paper",
        "web",
        "local",
        "artifact",
        "dataset",
        "code",
        "unknown",
    }

    def __init__(
        self,
        output_dir: Path | str,
        evidence_dir: str = "evidence",
        collection_name: Optional[str] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.evidence_dir = self.output_dir / evidence_dir
        self.chroma_dir = self.evidence_dir / "chroma"
        self.collection_name = (
            str(collection_name or os.getenv("EVIDENCE_CHROMA_COLLECTION") or "evidence_cards")
            .strip()
        )
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_api_key, self.embedding_api_url, self.embedding_model = (
            self._resolve_embedding_config()
        )
        self.embedding_timeout_seconds = read_int_env(
            "EVIDENCE_EMBEDDING_TIMEOUT", default=30
        )
        self.require_external_embeddings = read_bool_env(
            "EVIDENCE_REQUIRE_EMBEDDING", default=True
        )
        self._has_embedding = bool(
            self.embedding_api_key and self.embedding_api_url and self.embedding_model
        )
        if self.require_external_embeddings and not self._has_embedding:
            raise RuntimeError(
                "Evidence embedding config is required but missing. "
                "Please set EVIDENCE_EMBEDDING_API_KEY, EVIDENCE_EMBEDDING_API_URL "
                "(or EVIDENCE_EMBEDDING_URL), and EVIDENCE_EMBEDDING_MODEL in .env."
            )

        try:
            import chromadb  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "chromadb is required for EvidenceStore. Install dependencies with "
                "`pip install -r requirements.txt`."
            ) from e

        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._legacy_jsonl_path = self.evidence_dir / "evidence.jsonl"
        self._migration_marker_path = self.evidence_dir / ".migrated_to_chroma"
        self._migrate_legacy_jsonl_if_needed()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().isoformat()

    @staticmethod
    def _read_int_env(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        try:
            return int(str(raw).strip())
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _read_bool_env(name: str, default: bool = False) -> bool:
        raw = os.getenv(name)
        if raw is None:
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _derive_embeddings_url(chat_url: Optional[str]) -> Optional[str]:
        if not chat_url:
            return None
        text = str(chat_url).strip()
        if not text:
            return None
        if "chat/completions" in text:
            return text.replace("chat/completions", "embeddings")
        if text.endswith("/embeddings"):
            return text
        return text

    @staticmethod
    def _resolve_embedding_config() -> Tuple[Optional[str], Optional[str], Optional[str]]:
        api_key = os.getenv("EVIDENCE_EMBEDDING_API_KEY")
        api_url = os.getenv("EVIDENCE_EMBEDDING_API_URL") or os.getenv("EVIDENCE_EMBEDDING_URL")
        model = os.getenv("EVIDENCE_EMBEDDING_MODEL")

        if not (api_key and api_url and model):
            try:
                from app.services.foundation.settings import get_settings

                s = get_settings()
                api_key = api_key or getattr(s, "glm_api_key", None) or getattr(
                    s, "openai_api_key", None
                )
                api_url = api_url or getattr(s, "glm_embeddings_api_url", None) or EvidenceStore._derive_embeddings_url(
                    getattr(s, "glm_api_url", None)
                )
                model = model or getattr(s, "glm_embedding_model", None)
            except Exception:
                pass

        api_key = str(api_key).strip() if api_key else None
        api_url = str(api_url).strip() if api_url else None
        model = str(model).strip() if model else None
        return api_key, api_url, model

    @staticmethod
    def _clamp_quality(value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return max(0, min(100, number))

    @classmethod
    def _normalize_source_tier(cls, tier: Optional[str]) -> str:
        text = str(tier or "unknown").strip().lower()
        return text if text in cls.SOURCE_TIERS else "unknown"

    @staticmethod
    def _to_unique_str_list(values: Optional[List[Any]]) -> List[str]:
        if not values:
            return []
        unique: List[str] = []
        seen = set()
        for item in values:
            text = str(item).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            unique.append(text)
        return unique

    @classmethod
    def _normalize_source_kind(cls, kind: Optional[str]) -> str:
        text = str(kind or "unknown").strip().lower()
        return text if text in cls.SOURCE_KINDS else "unknown"

    @staticmethod
    def _normalize_source_text(value: Any, *, max_chars: Optional[int] = None) -> Optional[str]:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if not text:
            return None
        if max_chars is not None and max_chars > 0 and len(text) > max_chars:
            return text[: max_chars - 3].rstrip() + "..."
        return text

    @staticmethod
    def _normalize_source_authors(value: Any) -> List[str]:
        rows: List[str] = []
        if isinstance(value, str):
            rows = re.split(r"[;\n]+", value)
        elif isinstance(value, list):
            rows = [str(item or "") for item in value]
        unique: List[str] = []
        seen = set()
        for item in rows:
            text = re.sub(r"\s+", " ", str(item or "")).strip()
            if not text:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            unique.append(text)
        return unique

    @staticmethod
    def _normalize_source_year(value: Any) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, int):
            return value if 1000 <= value <= 3000 else None
        text = str(value).strip()
        if not text:
            return None
        match = re.search(r"(19|20)\d{2}", text)
        if not match:
            return None
        try:
            year = int(match.group(0))
        except (TypeError, ValueError):
            return None
        return year if 1000 <= year <= 3000 else None

    @staticmethod
    def _normalize_title_for_key(title: Any) -> str:
        text = str(title or "").strip().casefold()
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def source_identity_key(cls, source: Optional[Dict[str, Any]]) -> str:
        if not isinstance(source, dict):
            return ""
        doi = cls._normalize_source_text(source.get("doi"))
        if doi:
            return f"doi:{doi.casefold()}"
        arxiv_id = cls._normalize_source_text(source.get("arxiv_id"))
        if arxiv_id:
            return f"arxiv:{arxiv_id.casefold()}"
        pdf_url = cls._normalize_source_text(source.get("pdf_url"))
        if pdf_url:
            return f"pdf:{pdf_url.casefold()}"
        url = cls._normalize_source_text(source.get("url"))
        if url:
            return f"url:{url.casefold()}"
        title = cls._normalize_title_for_key(source.get("title"))
        if title:
            return f"title:{title}"
        return ""

    @classmethod
    def _normalize_sources(
        cls, sources: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        seen_keys = set()
        for item in sources or []:
            if not isinstance(item, dict):
                continue
            authors = cls._normalize_source_authors(item.get("authors"))
            year = cls._normalize_source_year(item.get("year"))
            source_kind = cls._normalize_source_kind(item.get("source_kind") or item.get("kind"))
            source: Dict[str, Any] = {
                "url": cls._normalize_source_text(item.get("url"), max_chars=2048),
                "path": cls._normalize_source_text(item.get("path"), max_chars=2048),
                "kind": cls._normalize_source_kind(item.get("kind")),
                "source_kind": source_kind,
                "source_tier": cls._normalize_source_tier(item.get("source_tier")),
                "published_at": cls._normalize_source_text(item.get("published_at"), max_chars=80),
                "title": cls._normalize_source_text(item.get("title"), max_chars=600),
                "authors": authors or None,
                "venue": cls._normalize_source_text(item.get("venue"), max_chars=240),
                "year": year,
                "doi": cls._normalize_source_text(item.get("doi"), max_chars=240),
                "arxiv_id": cls._normalize_source_text(item.get("arxiv_id"), max_chars=120),
                "abstract": cls._normalize_source_text(item.get("abstract"), max_chars=4000),
                "pdf_url": cls._normalize_source_text(item.get("pdf_url"), max_chars=2048),
                "query": cls._normalize_source_text(item.get("query"), max_chars=400),
            }
            source = {k: v for k, v in source.items() if v is not None}
            identity_key = cls.source_identity_key(source)
            if identity_key:
                if identity_key in seen_keys:
                    continue
                seen_keys.add(identity_key)
            if source:
                normalized.append(source)
        return normalized

    @staticmethod
    def _compose_semantic_text(note: Dict[str, Any]) -> str:
        tags = note.get("tags") or []
        tags_text = ", ".join(str(x).strip() for x in tags if str(x).strip())
        parts = [
            str(note.get("title", "")).strip(),
            str(note.get("summary", "")).strip(),
            str(note.get("claim", "")).strip(),
            str(note.get("supports", "")).strip(),
            str(note.get("contradicts", "")).strip(),
            tags_text,
        ]
        return "\n".join(x for x in parts if x).strip()

    @staticmethod
    def _extract_embedding_vectors(body: Dict[str, Any]) -> List[List[float]]:
        vectors: List[List[float]] = []

        rows = body.get("data") or []
        if isinstance(rows, list):
            for item in rows:
                if not isinstance(item, dict):
                    continue
                embedding = item.get("embedding")
                if isinstance(embedding, list):
                    vectors.append([float(x) for x in embedding])

        if vectors:
            return vectors

        output = body.get("output")
        if isinstance(output, dict):
            embed_rows = output.get("embeddings") or []
            if isinstance(embed_rows, list):
                for item in embed_rows:
                    if not isinstance(item, dict):
                        continue
                    embedding = item.get("embedding")
                    if isinstance(embedding, list):
                        vectors.append([float(x) for x in embedding])

        return vectors

    @staticmethod
    def _truncate_for_embedding(text: str, max_chars: int) -> str:
        raw = str(text or "")
        if len(raw) <= max_chars:
            return raw
        if max_chars <= 3:
            return raw[:max_chars]
        return raw[: max_chars - 3] + "..."

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if not self._has_embedding:
            if self.require_external_embeddings:
                raise RuntimeError(
                    "Embedding configuration is unavailable while evidence embeddings are required."
                )
            return []
        headers = {
            "Authorization": f"Bearer {self.embedding_api_key}",
            "Content-Type": "application/json",
        }

        api_url = str(self.embedding_api_url or "").strip().lower()
        is_dashscope_text_embedding = (
            "dashscope.aliyuncs.com" in api_url and "services/embeddings" in api_url
        )
        batch_size = max(1, read_int_env("EVIDENCE_EMBEDDING_BATCH_SIZE", 16))
        max_chars = max(256, read_int_env("EVIDENCE_EMBEDDING_MAX_CHARS", 6000))
        max_retries = max(0, read_int_env("EVIDENCE_EMBEDDING_RETRIES", 2))
        normalized_texts = [
            self._truncate_for_embedding(text, max_chars=max_chars) for text in texts
        ]

        try:
            all_vectors: List[List[float]] = []
            total_batches = (len(normalized_texts) + batch_size - 1) // batch_size
            for batch_idx, start in enumerate(range(0, len(normalized_texts), batch_size), start=1):
                batch_texts = normalized_texts[start : start + batch_size]
                openai_payload = {"model": self.embedding_model, "input": batch_texts}
                dashscope_payload = {
                    "model": self.embedding_model,
                    "input": {"texts": batch_texts},
                }
                payload_candidates = (
                    [dashscope_payload, openai_payload]
                    if is_dashscope_text_embedding
                    else [openai_payload, dashscope_payload]
                )
                batch_vectors: Optional[List[List[float]]] = None
                last_error: Optional[str] = None

                for payload in payload_candidates:
                    payload_ok = False
                    for attempt in range(max_retries + 1):
                        try:
                            resp = requests.post(
                                self.embedding_api_url,
                                headers=headers,
                                json=payload,
                                timeout=self.embedding_timeout_seconds,
                            )
                        except Exception as e:
                            last_error = str(e)
                            if attempt < max_retries:
                                time.sleep(min(0.5 * (2 ** attempt), 3.0))
                                continue
                            break

                        if resp.status_code >= 500 and attempt < max_retries:
                            last_error = f"{resp.status_code} {resp.text}"
                            time.sleep(min(0.5 * (2 ** attempt), 3.0))
                            continue
                        if resp.status_code >= 300:
                            last_error = f"{resp.status_code} {resp.text}"
                            break

                        body = resp.json()
                        vectors = self._extract_embedding_vectors(
                            body if isinstance(body, dict) else {}
                        )
                        if vectors and len(vectors) == len(batch_texts):
                            batch_vectors = vectors
                            payload_ok = True
                            break
                        last_error = (
                            "Unexpected embedding response shape or size mismatch: "
                            f"requested={len(batch_texts)} returned={len(vectors)}"
                        )
                        break

                    if payload_ok:
                        break

                if batch_vectors is None:
                    raise RuntimeError(
                        f"Embedding batch {batch_idx}/{total_batches} failed: "
                        f"{last_error or 'unknown error'}"
                    )
                all_vectors.extend(batch_vectors)

            if len(all_vectors) != len(normalized_texts):
                raise RuntimeError(
                    "Embedding vector count mismatch after batching: "
                    f"requested={len(normalized_texts)} returned={len(all_vectors)}"
                )
            return all_vectors
        except Exception as e:
            if self.require_external_embeddings:
                raise RuntimeError(f"Embedding generation failed: {e}") from e
            logger.warning("Embedding generation failed, fallback to metadata search: %s", e)
            return []

    @staticmethod
    def _safe_json_loads(raw: str, default: Any) -> Any:
        try:
            return json.loads(raw)
        except Exception:
            return default

    def _build_chroma_metadata(self, note: Dict[str, Any]) -> Dict[str, Any]:
        quality = note.get("quality_score")
        quality_num = int(quality) if isinstance(quality, int) else -1
        return {
            "note_id": str(note.get("note_id", "")).strip(),
            "title": str(note.get("title", "")).strip(),
            "summary": str(note.get("summary", "")).strip(),
            "task_id": str(note.get("task_id", "")).strip(),
            "node_id": str(note.get("node_id", "")).strip(),
            "task_type": str(note.get("task_type", "")).strip(),
            "status": str(note.get("status", "")).strip(),
            "quality_score": quality_num,
            "created_at": str(note.get("created_at", "")).strip(),
            "tags_json": json.dumps(note.get("tags") or [], ensure_ascii=False),
            "sources_json": json.dumps(note.get("sources") or [], ensure_ascii=False),
            "artifacts_json": json.dumps(note.get("artifacts") or [], ensure_ascii=False),
            "metadata_json": json.dumps(note.get("metadata") or {}, ensure_ascii=False),
            "payload_json": json.dumps(note, ensure_ascii=False),
        }

    def _decode_note(self, metadata: Dict[str, Any], document: Optional[str]) -> Dict[str, Any]:
        payload_raw = str(metadata.get("payload_json", "")).strip()
        payload = self._safe_json_loads(payload_raw, default={}) if payload_raw else {}
        if not isinstance(payload, dict):
            payload = {}
        if not payload:
            payload = {
                "note_id": metadata.get("note_id"),
                "title": metadata.get("title"),
                "summary": metadata.get("summary"),
                "task_id": metadata.get("task_id") or None,
                "node_id": metadata.get("node_id") or None,
                "task_type": metadata.get("task_type") or None,
                "status": metadata.get("status") or None,
                "quality_score": None
                if int(metadata.get("quality_score", -1)) < 0
                else int(metadata.get("quality_score", 0)),
                "tags": self._safe_json_loads(str(metadata.get("tags_json", "[]")), default=[]),
                "sources": self._safe_json_loads(
                    str(metadata.get("sources_json", "[]")), default=[]
                ),
                "artifacts": self._safe_json_loads(
                    str(metadata.get("artifacts_json", "[]")), default=[]
                ),
                "metadata": self._safe_json_loads(
                    str(metadata.get("metadata_json", "{}")), default={}
                ),
                "created_at": metadata.get("created_at"),
            }
        if document and not payload.get("semantic_text"):
            payload["semantic_text"] = document
        return payload

    def _all_notes(self) -> List[Dict[str, Any]]:
        try:
            rows = self._collection.get(include=["metadatas", "documents"])
            ids = rows.get("ids") or []
            metas = rows.get("metadatas") or []
            docs = rows.get("documents") or []
            notes: List[Dict[str, Any]] = []
            for idx, note_id in enumerate(ids):
                meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
                doc = docs[idx] if idx < len(docs) else ""
                note = self._decode_note(meta, str(doc) if doc is not None else "")
                if "note_id" not in note:
                    note["note_id"] = note_id
                notes.append(note)
            return notes
        except Exception as e:
            logger.warning("Failed to read notes from Chroma: %s", e)
            return []

    def _migrate_legacy_jsonl_if_needed(self) -> None:
        if self._migration_marker_path.exists():
            return
        try:
            if self._collection.count() > 0:
                self._migration_marker_path.write_text(self._now_iso(), encoding="utf-8")
                return
        except Exception:
            pass
        if not self._legacy_jsonl_path.exists():
            self._migration_marker_path.write_text(self._now_iso(), encoding="utf-8")
            return

        migrated = 0
        try:
            with open(self._legacy_jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    text = line.strip()
                    if not text:
                        continue
                    payload = self._safe_json_loads(text, default={})
                    if not isinstance(payload, dict):
                        continue
                    try:
                        self.write_note(payload)
                        migrated += 1
                    except Exception:
                        continue
            logger.info("Migrated %s evidence notes from legacy JSONL to Chroma.", migrated)
        finally:
            self._migration_marker_path.write_text(self._now_iso(), encoding="utf-8")

    def write_note(self, note: Dict[str, Any]) -> Dict[str, Any]:
        title = str(note.get("title", "")).strip()
        claim = str(note.get("claim", "")).strip()
        supports = str(note.get("supports", "")).strip()
        if not title or not claim or not supports:
            raise ValueError("Evidence note requires non-empty title, claim, and supports.")

        note_id = str(note.get("note_id") or uuid.uuid4().hex[:8]).strip()
        task_id = str(note.get("task_id", "")).strip() or None
        node_id = str(note.get("node_id", "")).strip() or None
        task_type = str(note.get("task_type", "")).strip() or None
        tags = self._to_unique_str_list(note.get("tags"))
        sources = self._normalize_sources(note.get("sources"))
        quality_score = self._clamp_quality(note.get("quality_score"))
        semantic_text = (
            str(note.get("semantic_text", "")).strip() or self._compose_semantic_text(note)
        )

        normalized_note: Dict[str, Any] = {
            "note_id": note_id,
            "title": title,
            "claim": claim,
            "supports": supports,
            "summary": str(note.get("summary", "")).strip() or None,
            "contradicts": str(note.get("contradicts", "")).strip() or None,
            "task_id": task_id,
            "node_id": node_id,
            "task_type": task_type,
            "status": str(note.get("status", "")).strip() or None,
            "sources": sources,
            "artifacts": note.get("artifacts") or [],
            "tags": tags,
            "quality_score": quality_score,
            "semantic_text": semantic_text,
            "created_at": str(note.get("created_at") or self._now_iso()),
            "metadata": note.get("metadata") or {},
        }
        normalized_note = {k: v for k, v in normalized_note.items() if v is not None}
        metadata = self._build_chroma_metadata(normalized_note)

        embeddings = self._embed_texts([semantic_text])
        if self.require_external_embeddings and len(embeddings) != 1:
            raise RuntimeError(
                "Expected one embedding vector when persisting evidence note, but got none."
            )
        kwargs: Dict[str, Any] = {
            "ids": [note_id],
            "documents": [semantic_text],
            "metadatas": [metadata],
        }
        if embeddings and len(embeddings) == 1:
            kwargs["embeddings"] = embeddings
        self._collection.upsert(**kwargs)

        return {
            "status": "ok",
            "note_id": note_id,
            "collection": self.collection_name,
            "persist_dir": self.chroma_dir.relative_to(self.output_dir).as_posix(),
        }

    def load_index(self) -> Dict[str, Any]:
        notes_map = self.load_notes_map()
        index: Dict[str, Any] = {
            "schema_version": "2.0-chroma",
            "updated_at": self._now_iso(),
            "total_notes": len(notes_map),
            "notes": {},
            "by_task_id": {},
            "by_node_id": {},
            "by_tag": {},
            "by_task_type": {},
        }

        def _append(mapping: Dict[str, List[str]], key: Optional[str], note_id: str) -> None:
            key_text = str(key or "").strip()
            if not key_text:
                return
            bucket = mapping.setdefault(key_text, [])
            if note_id not in bucket:
                bucket.append(note_id)

        for note_id, note in notes_map.items():
            tags = self._to_unique_str_list(note.get("tags"))
            row = {
                "title": note.get("title"),
                "summary": note.get("summary"),
                "task_id": note.get("task_id"),
                "node_id": note.get("node_id"),
                "task_type": note.get("task_type"),
                "status": note.get("status"),
                "sources": note.get("sources", []),
                "tags": tags,
                "quality_score": note.get("quality_score"),
                "created_at": note.get("created_at"),
            }
            index["notes"][note_id] = row
            _append(index["by_task_id"], note.get("task_id"), note_id)
            _append(index["by_node_id"], note.get("node_id"), note_id)
            _append(index["by_task_type"], note.get("task_type"), note_id)
            for tag in tags:
                _append(index["by_tag"], tag, note_id)

        return index

    def load_notes_map(self) -> Dict[str, Dict[str, Any]]:
        notes_map: Dict[str, Dict[str, Any]] = {}
        for note in self._all_notes():
            note_id = str(note.get("note_id", "")).strip()
            if not note_id:
                continue
            notes_map[note_id] = note
        return notes_map

    def get_note(self, note_id: str) -> Optional[Dict[str, Any]]:
        target = str(note_id or "").strip()
        if not target:
            return None
        try:
            rows = self._collection.get(ids=[target], include=["metadatas", "documents"])
            ids = rows.get("ids") or []
            if not ids:
                return None
            metas = rows.get("metadatas") or []
            docs = rows.get("documents") or []
            meta = metas[0] if metas and isinstance(metas[0], dict) else {}
            doc = docs[0] if docs else ""
            return self._decode_note(meta, str(doc) if doc is not None else "")
        except Exception:
            return None

    def list_notes(
        self,
        *,
        task_id: Optional[str] = None,
        node_id: Optional[str] = None,
        task_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        min_quality: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        notes = self.load_notes_map()
        required_tags = set(self._to_unique_str_list(tags))
        quality_floor = self._clamp_quality(min_quality)
        results: List[Dict[str, Any]] = []

        for note_id, note in notes.items():
            if task_id and str(note.get("task_id", "")) != str(task_id):
                continue
            if node_id and str(note.get("node_id", "")) != str(node_id):
                continue
            if task_type and str(note.get("task_type", "")) != str(task_type):
                continue
            if required_tags:
                note_tags = set(note.get("tags") or [])
                if not required_tags.issubset(note_tags):
                    continue
            if quality_floor is not None:
                quality = note.get("quality_score")
                if quality is None or int(quality) < quality_floor:
                    continue

            row = {"note_id": note_id}
            row.update(
                {
                    "title": note.get("title"),
                    "summary": note.get("summary"),
                    "task_id": note.get("task_id"),
                    "node_id": note.get("node_id"),
                    "task_type": note.get("task_type"),
                    "status": note.get("status"),
                    "sources": note.get("sources", []),
                    "tags": note.get("tags", []),
                    "quality_score": note.get("quality_score"),
                    "created_at": note.get("created_at"),
                }
            )
            results.append(row)

        results.sort(key=lambda row: row.get("created_at", ""), reverse=True)
        return results

    def search_notes(self, keyword: str) -> List[Dict[str, Any]]:
        needle = str(keyword or "").strip().lower()
        if not needle:
            return []
        results: List[Dict[str, Any]] = []
        for note_id, note in self.load_notes_map().items():
            haystack = " ".join(
                [
                    str(note.get("title", "")),
                    str(note.get("summary", "")),
                    str(note.get("claim", "")),
                    str(note.get("supports", "")),
                    " ".join(note.get("tags") or []),
                ]
            ).lower()
            if needle in haystack:
                row = {"note_id": note_id}
                row.update(
                    {
                        "title": note.get("title"),
                        "summary": note.get("summary"),
                        "task_id": note.get("task_id"),
                        "node_id": note.get("node_id"),
                        "task_type": note.get("task_type"),
                        "status": note.get("status"),
                        "sources": note.get("sources", []),
                        "tags": note.get("tags", []),
                        "quality_score": note.get("quality_score"),
                        "created_at": note.get("created_at"),
                    }
                )
                results.append(row)
        results.sort(key=lambda row: row.get("created_at", ""), reverse=True)
        return results

    def search_similar_notes(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.0,
        tags: Optional[List[str]] = None,
        task_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = str(query_text or "").strip()
        if not query:
            return []
        k = max(1, int(top_k))
        required_tags = set(self._to_unique_str_list(tags))

        query_embeddings = self._embed_texts([query])
        if not query_embeddings:
            # Fallback lexical retrieval when embedding endpoint is unavailable.
            lexical = self.search_notes(query)
            ranked: List[Dict[str, Any]] = []
            for row in lexical[:k]:
                row_tags = set(row.get("tags") or [])
                if required_tags and not required_tags.issubset(row_tags):
                    continue
                if task_type and str(row.get("task_type", "")) != str(task_type):
                    continue
                payload = dict(row)
                payload["semantic_score"] = 0.0
                payload["retrieval_mode"] = "lexical_fallback"
                ranked.append(payload)
            return ranked

        try:
            rows = self._collection.query(
                query_embeddings=query_embeddings,
                n_results=max(k, 10),
                include=["metadatas", "documents", "distances"],
            )
        except Exception as e:
            logger.warning("Chroma similarity query failed: %s", e)
            return []

        ids_groups = rows.get("ids") or [[]]
        metas_groups = rows.get("metadatas") or [[]]
        docs_groups = rows.get("documents") or [[]]
        dist_groups = rows.get("distances") or [[]]

        ids = ids_groups[0] if ids_groups else []
        metas = metas_groups[0] if metas_groups else []
        docs = docs_groups[0] if docs_groups else []
        dists = dist_groups[0] if dist_groups else []

        results: List[Dict[str, Any]] = []
        for idx, note_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
            doc = docs[idx] if idx < len(docs) else ""
            dist = dists[idx] if idx < len(dists) else 1.0
            note = self._decode_note(meta, str(doc) if doc is not None else "")
            similarity = max(0.0, 1.0 - float(dist))
            if similarity < float(min_similarity):
                continue

            note_tags = set(note.get("tags") or [])
            if required_tags and not required_tags.issubset(note_tags):
                continue
            if task_type and str(note.get("task_type", "")) != str(task_type):
                continue

            row = {
                "note_id": note_id,
                "semantic_score": similarity,
                "retrieval_mode": "vector_similarity",
            }
            row.update(
                {
                    "title": note.get("title"),
                    "summary": note.get("summary"),
                    "task_id": note.get("task_id"),
                    "node_id": note.get("node_id"),
                    "task_type": note.get("task_type"),
                    "status": note.get("status"),
                    "sources": note.get("sources", []),
                    "tags": note.get("tags", []),
                    "quality_score": note.get("quality_score"),
                    "created_at": note.get("created_at"),
                }
            )
            results.append(row)

        results.sort(key=lambda row: row.get("semantic_score", 0.0), reverse=True)
        return results[:k]

    def rerank_note_ids(
        self,
        note_ids: List[str],
        *,
        query_text: str,
        top_k: Optional[int] = None,
        semantic_weight: Optional[float] = None,
    ) -> List[str]:
        unique_ids = self._to_unique_str_list(note_ids)
        if not unique_ids:
            return []

        notes_map = self.load_notes_map()
        query = str(query_text or "").strip()
        top_k_val = top_k if isinstance(top_k, int) and top_k > 0 else len(unique_ids)
        sem_weight = semantic_weight
        if sem_weight is None:
            try:
                sem_weight = float(os.getenv("EVIDENCE_RERANK_SEMANTIC_WEIGHT", "0.7"))
            except Exception:
                sem_weight = 0.7
        sem_weight = max(0.0, min(1.0, float(sem_weight)))

        semantic_scores: Dict[str, float] = {}
        if query:
            query_vectors = self._embed_texts([query])
            if query_vectors:
                n_results = max(top_k_val, len(unique_ids))
                rows: Dict[str, Any] = {}
                try:
                    rows = self._collection.query(
                        query_embeddings=query_vectors,
                        n_results=n_results,
                        where={"note_id": {"$in": unique_ids}},
                        include=["distances"],
                    )
                except Exception:
                    # Fallback for Chroma backends that do not accept `$in` here.
                    try:
                        rows = self._collection.query(
                            query_embeddings=query_vectors,
                            n_results=max(n_results, min(1000, self._collection.count())),
                            include=["ids", "distances"],
                        )
                    except Exception as e:
                        logger.warning("Chroma rerank query failed: %s", e)
                        rows = {}

                ids_groups = rows.get("ids") or [[]]
                dist_groups = rows.get("distances") or [[]]
                ids = ids_groups[0] if ids_groups else []
                dists = dist_groups[0] if dist_groups else []
                candidate_set = set(unique_ids)
                for idx, note_id in enumerate(ids):
                    note_id_text = str(note_id)
                    if note_id_text not in candidate_set:
                        continue
                    dist = dists[idx] if idx < len(dists) else 1.0
                    similarity = max(0.0, 1.0 - float(dist))
                    prev = semantic_scores.get(note_id_text)
                    if prev is None or similarity > prev:
                        semantic_scores[note_id_text] = similarity

        scored: List[Tuple[str, float]] = []
        for note_id in unique_ids:
            note = notes_map.get(note_id) or {}
            quality = note.get("quality_score")
            try:
                quality_norm = max(0.0, min(1.0, float(quality) / 100.0))
            except (TypeError, ValueError):
                quality_norm = 0.0
            semantic_score = semantic_scores.get(note_id, 0.0)
            final_score = sem_weight * semantic_score + (1.0 - sem_weight) * quality_norm
            scored.append((note_id, final_score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [note_id for note_id, _ in scored[:top_k_val]]
