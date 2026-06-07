from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _status_text(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "value"):
        return str(getattr(value, "value") or "").strip().lower()
    return str(value).strip().lower()


@dataclass
class DagExecutionState:
    """Runtime-only execution state owned by the Flow layer."""

    plan_id: int
    node_order: List[int]
    node_status: Dict[int, Any] = field(default_factory=dict)
    node_records: Dict[int, Any] = field(default_factory=dict)
    all_generated_files: List[str] = field(default_factory=list)
    flow_phase: str = "initialized"
    current_node_id: Optional[int] = None
    ready_nodes: List[int] = field(default_factory=list)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    seeded_from_database: bool = False
    seeded_from_artifacts: bool = False
    seed_source: str = "empty"

    def pending_node_ids(self) -> List[int]:
        return [
            node_id
            for node_id in self.node_order
            if _status_text(self.node_status.get(node_id)) == "pending"
        ]

    def mark_ready_nodes(self, node_ids: List[int]) -> None:
        self.ready_nodes = [int(node_id) for node_id in node_ids]

    def clear_ready_nodes(self) -> None:
        self.ready_nodes = []

    def status_counts(self) -> Dict[str, int]:
        counts = {
            "pending": 0,
            "running": 0,
            "completed": 0,
            "failed": 0,
            "skipped": 0,
            "other": 0,
        }
        for value in self.node_status.values():
            key = _status_text(value)
            if key in counts:
                counts[key] += 1
            else:
                counts["other"] += 1
        return counts

    def unique_generated_files(self) -> List[str]:
        ordered: List[str] = []
        seen = set()

        def add_path(value: Any) -> None:
            text = str(value or "").strip()
            if not text or text in seen:
                return
            seen.add(text)
            ordered.append(text)

        for item in self.all_generated_files:
            add_path(item)

        for record in self.node_records.values():
            for item in list(getattr(record, "generated_files", []) or []):
                add_path(item)

        return ordered
