from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from ..shared.evidence_store import EvidenceStore
from .research_stage_runner import DeepResearchStageRunner


class DeepResearchAgent:
    """Backward-compatible facade for the deep research stage runner."""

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
        self._runner = DeepResearchStageRunner(
            output_dir=self.output_dir,
            evidence_store=self.evidence_store,
            llm_service=self.llm_service,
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
        return self._runner.run(
            task_title=task_title,
            task_description=task_description,
            readme_summary=readme_summary,
            existing_evidence=existing_evidence,
            generated_files=generated_files,
        )
