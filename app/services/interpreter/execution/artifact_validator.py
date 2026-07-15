"""Validation of artifacts an analysis task claims to have produced.

Extracted from TaskExecutorACPXMixin. These two checks own real state (the
output directory they resolve paths against), so they are a small injected
object rather than free functions.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List

from app.utils.text_utils import uniq_str_list

logger = logging.getLogger(__name__)


def normalize_path_text(path: str) -> str:
    """Strip quoting/backticks/angle brackets and normalize separators."""
    text = str(path or "").strip().strip("`").strip().strip('"').strip("'")
    if not text:
        return ""
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1].strip()
    return text.replace("\\", "/")


class ArtifactValidator:
    """Checks task-declared and agent-reported artifacts against the workspace."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir)

    def _validate_acpx_analysis_artifact_content(
        self,
        *,
        task_title: str,
        task_description: str,
        persisted_artifacts: List[str],
    ) -> List[str]:
        task_text = f"{task_title}\n{task_description}".lower()
        if not any(token in task_text for token in ("cna", "copy-number", "copy number", "copy_number", "seg.mean")):
            return []

        try:
            import pandas as pd
        except Exception as exc:
            logger.warning("_validate_acpx_analysis_artifact_content: suppressed error: %s", exc)
            return []

        output_dir = Path(self.output_dir)
        issues: List[str] = []
        coordinate_tokens = {
            "chrom",
            "chromosome",
            "chr",
            "start",
            "end",
            "bin_start",
            "bin_end",
            "loc.start",
            "loc.end",
            "num.mark",
            "num_mark",
            "position",
            "pos",
        }
        preferred_value_tokens = (
            "cna",
            "copy",
            "seg.mean",
            "seg_mean",
            "segment_mean",
            "average",
            "mean",
            "gain",
            "loss",
            "frac",
            "fraction",
            "frequency",
        )
        coordinate_only_numeric_tokens = coordinate_tokens | {
            "bin",
            "bin_idx",
            "bin_index",
            "bin_id",
            "idx",
            "index",
        }
        saw_cna_artifact = False
        saw_signal_table = False

        for artifact in persisted_artifacts:
            normalized = normalize_path_text(str(artifact))
            path = output_dir / normalized
            basename = path.name.lower()
            if path.suffix.lower() not in {".tsv", ".csv"}:
                continue
            if not any(token in basename for token in ("cna", "copy", "seg")):
                continue
            if not path.is_file():
                continue
            saw_cna_artifact = True

            try:
                frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
            except Exception as exc:
                issues.append(f"{normalized} could not be parsed for CNA content validation: {exc}")
                continue
            if frame.empty:
                issues.append(f"{normalized} is empty but was reported as a CNA/copy-number result.")
                continue

            value_columns = [
                column
                for column in frame.columns
                if any(token in str(column).lower() for token in preferred_value_tokens)
            ]
            if not value_columns:
                value_columns = [
                    column
                    for column in frame.select_dtypes(include="number").columns
                    if str(column).lower() not in coordinate_only_numeric_tokens
                ]
            if not value_columns:
                numeric_columns = list(frame.select_dtypes(include="number").columns)
                if numeric_columns and all(
                    str(column).lower() in coordinate_only_numeric_tokens
                    for column in numeric_columns
                ):
                    # Files such as cna_genomic_bins_1mb.tsv are coordinate scaffolds
                    # consumed by later signal tables. They are valid artifacts, but
                    # should not be treated as aggregate copy-number signal tables.
                    continue
                issues.append(f"{normalized} has no detectable numeric CNA/copy-number signal column.")
                continue

            saw_signal_table = True
            non_missing = 0
            for column in value_columns:
                series = pd.to_numeric(frame[column], errors="coerce")
                non_missing += int(series.notna().sum())
            if non_missing == 0:
                issues.append(
                    f"{normalized} has CNA/copy-number signal columns {value_columns} but all values are missing/NaN."
                )

        if saw_cna_artifact and not saw_signal_table:
            issues.append(
                "No reported CNA/copy-number artifact had a detectable non-coordinate signal column."
            )

        return uniq_str_list(issues)

    def _existing_task_declared_artifacts(
        self,
        *,
        task_title: str,
        task_description: str,
    ) -> List[str]:
        text = "\n".join([str(task_title or ""), str(task_description or "")])
        if not text:
            return []
        pattern = re.compile(
            r"(?<![\w./-])((?:results|scripts)/[A-Za-z0-9][A-Za-z0-9_./()+-]*"
            r"\.(?:png|jpg|jpeg|svg|pdf|csv|tsv|json|txt|bed|bedpe|gz|py))"
        )
        discovered: List[str] = []
        output_dir = Path(self.output_dir)
        for match in pattern.finditer(text):
            normalized = normalize_path_text(match.group(1))
            if not normalized:
                continue
            path = output_dir / normalized
            if path.exists() and path.is_file():
                discovered.append(normalized)
        return uniq_str_list(discovered)
