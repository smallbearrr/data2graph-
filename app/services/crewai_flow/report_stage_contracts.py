from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StageContract(BaseModel):
    model_config = ConfigDict(extra="allow")


class ResearchStagePayload(_StageContract):
    enabled: bool = False
    skipped: bool = False
    queries: List[str] = Field(default_factory=list)
    research_note_ids: List[str] = Field(default_factory=list)


class OutlineChapterPayload(_StageContract):
    chapter_id: int
    title: str = Field(min_length=1)
    goals: List[str] = Field(default_factory=list)
    candidate_evidence: List[str] = Field(default_factory=list)


class OutlineStagePayload(_StageContract):
    title: str = ""
    chapters: List[OutlineChapterPayload] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_chapters(self) -> "OutlineStagePayload":
        if not self.chapters:
            raise ValueError("Outline payload must contain at least one chapter")
        return self


class ChapterBundlePayload(_StageContract):
    chapter_id: int
    chapter_title: str = ""
    chapter_role: str = ""
    selected_evidence: List[str] = Field(default_factory=list)
    figure_candidates: List[str] = Field(default_factory=list)
    table_candidates: List[str] = Field(default_factory=list)


class ChapterDraftPayload(_StageContract):
    chapter_id: int
    chapter_title: str = ""
    chapter_role: str = ""
    content_markdown: str = Field(min_length=1)
    selected_evidence: List[str] = Field(default_factory=list)
    reranked_evidence: List[str] = Field(default_factory=list)
    cited_urls: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_evidence_subset(self) -> "ChapterDraftPayload":
        if not self.reranked_evidence or not self.selected_evidence:
            return self
        allowed = set(self.selected_evidence)
        invalid = [note_id for note_id in self.reranked_evidence if note_id not in allowed]
        if invalid:
            raise ValueError(f"reranked_evidence must be a subset of selected_evidence: {invalid}")
        return self


class FinalChapterPayload(_StageContract):
    chapter_id: int
    chapter_title: str = ""
    chapter_role: str = ""
    content_markdown: str = Field(min_length=1)
    selected_evidence: List[str] = Field(default_factory=list)
    reranked_evidence: List[str] = Field(default_factory=list)
    cited_urls: List[str] = Field(default_factory=list)
    judge_result: Dict[str, Any] = Field(default_factory=dict)
    judge_passed: bool = False

    @model_validator(mode="after")
    def _validate_final_payload(self) -> "FinalChapterPayload":
        if not self.judge_result:
            raise ValueError("Final chapter payload must include judge_result")
        if self.reranked_evidence and self.selected_evidence:
            allowed = set(self.selected_evidence)
            invalid = [note_id for note_id in self.reranked_evidence if note_id not in allowed]
            if invalid:
                raise ValueError(f"reranked_evidence must be a subset of selected_evidence: {invalid}")
        return self
