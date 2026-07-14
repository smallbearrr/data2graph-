#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


DATASET = "reactome_enrichment_b"
PLAN_ID = 1
REPORT_NODE_ID = 17
PLAN_TITLE = "Qwen Agent Benchmark: reactome_enrichment_b"
DATA_DIR = "test_data/reactome_enrichment_b"


@dataclass(frozen=True)
class VariantConfig:
    name: str
    paper_research_enabled: bool
    evidence_cap: int | None = None
    remove_report_eligible: bool = False
    remove_paper_or_deep_research: bool = False
    boundary_variant: bool = False
    env_overrides: dict[str, str] = field(default_factory=dict)
    experiment_group: str = ""
    reuse_from_variant: str | None = None


def coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return None


def normalize_tags(note: dict[str, Any]) -> set[str]:
    return {str(tag).strip().lower() for tag in (note.get("tags") or []) if str(tag).strip()}


def note_text_blob(note: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(note.get("title", "")),
            str(note.get("summary", "")),
            str(note.get("claim", "")),
            str(note.get("supports", "")),
            json.dumps(note.get("metadata") or {}, ensure_ascii=False, sort_keys=True),
            json.dumps(note.get("sources") or [], ensure_ascii=False, sort_keys=True),
        ]
    ).lower()


def is_report_eligible_note(note: dict[str, Any], *, min_quality: int = 25) -> bool:
    if not isinstance(note, dict):
        return False

    tags = normalize_tags(note)
    metadata = note.get("metadata") if isinstance(note.get("metadata"), dict) else {}
    task_type = str(note.get("task_type", "")).strip().lower()
    allow_report_seed = "seed:actual_data" in tags or coerce_bool(
        metadata.get("allow_report_seed")
    ) is True
    if task_type == "report" and not allow_report_seed:
        return False

    status = str(note.get("status", "")).strip().lower()
    if status and status != "completed":
        return False

    if coerce_bool(metadata.get("report_eligible")) is False:
        return False

    if "quality:report_excluded" in tags:
        return False
    if "quality:error_signal" in tags:
        return False
    if "quality:demo_signal" in tags:
        return False

    quality_value = note.get("quality_score")
    try:
        quality_score = int(quality_value)
    except (TypeError, ValueError):
        quality_score = None
    if quality_score is not None and quality_score < min_quality:
        return False

    text_blob = "\n".join(
        [
            str(note.get("title", "")),
            str(note.get("summary", "")),
            str(note.get("claim", "")),
            str(note.get("supports", "")),
        ]
    ).lower()
    text_blob_wo_error_bar = re.sub(r"\berror\s+bars?\b", " ", text_blob)
    error_patterns = [
        r"\btraceback\b",
        r"\bexception\b",
        r"\berror during processing\b",
        r"\bfilenotfounderror\b",
        r"\bno such file or directory\b",
        r"\bdata file not found\b",
        r"\bexecution failed\b",
        r"\bfailed to (load|read|parse|process|execute)\b",
    ]
    if any(re.search(pattern, text_blob_wo_error_bar) for pattern in error_patterns):
        return False

    demo_patterns = [
        r"\bdemo(nstration)?\b",
        r"\bexample\s+(?:ari|score|scores|result|results|value|values|metric|metrics)\b",
        r"\bfallback\b",
        r"\bplaceholder\b",
        r"\bsynthetic\b",
        r"\bmock\b",
    ]
    if any(re.search(pattern, text_blob) for pattern in demo_patterns):
        return False

    return True


def report_card_priority(tags: Iterable[Any]) -> int:
    normalized = {str(tag).strip().lower() for tag in tags or [] if str(tag).strip()}
    if "card:metric" in normalized:
        return 120
    if "card:metric_plan" in normalized:
        return 108
    if "card:method" in normalized:
        return 95
    if "card:finding" in normalized:
        return 85
    if "card:artifact" in normalized:
        return 70
    if "card:execution" in normalized:
        return 60
    if "card:glossary" in normalized:
        return 50
    return 40


def note_paths(note: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for raw in note.get("artifacts") or []:
        normalized = str(raw or "").replace("\\", "/").strip().rstrip(".,;:")
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            paths.append(normalized)
    for src in note.get("sources") or []:
        if not isinstance(src, dict):
            continue
        normalized = str(src.get("path") or "").replace("\\", "/").strip().rstrip(".,;:")
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            paths.append(normalized)
    return paths


def note_has_figure_evidence(note: dict[str, Any]) -> bool:
    return any(
        str(path).lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp"))
        for path in note_paths(note)
    )


def evidence_rank_key(note_id: str, note: dict[str, Any], order_idx: int) -> tuple[int, int, int, int, str]:
    try:
        quality_num = int(note.get("quality_score"))
    except (TypeError, ValueError):
        quality_num = -1
    priority = report_card_priority(note.get("tags") or [])
    if note_has_figure_evidence(note):
        priority += 8
    return (
        -priority,
        -int(note_has_figure_evidence(note)),
        -quality_num,
        int(order_idx),
        str(note_id),
    )


def is_paper_or_deep_research_note(note: dict[str, Any]) -> bool:
    tags = normalize_tags(note)
    if any(
        tag in tags
        for tag in {
            "agent:deep_research",
            "source:paper",
            "paper:primary",
            "paper:supporting",
            "card:paper",
        }
    ):
        return True
    if any("deep_research" in tag or tag.startswith("paper:") for tag in tags):
        return True

    for src in note.get("sources") or []:
        if not isinstance(src, dict):
            continue
        kind = str(src.get("kind") or src.get("source_kind") or "").strip().lower()
        tier = str(src.get("tier") or src.get("source_tier") or "").strip().lower()
        if kind == "paper" or tier == "paper":
            return True
        if any(str(src.get(field) or "").strip() for field in ("doi", "arxiv_id", "pdf_url")):
            return True

    text = note_text_blob(note)
    return any(
        needle in text
        for needle in (
            "agent:deep_research",
            "deep_research",
            '"kind": "paper"',
            '"source_kind": "paper"',
            '"source": "paper"',
            '"doi":',
            '"arxiv_id":',
            '"pdf_url":',
        )
    )


def build_cap_variants(baseline_total: int) -> dict[str, int]:
    total = max(0, int(baseline_total))
    return {
        "evidence_100": total,
        "evidence_50": int(math.ceil(total * 0.50)),
        "evidence_25": int(math.ceil(total * 0.25)),
        "evidence_0": 0,
    }


def build_dense_evidence_caps(baseline_total: int) -> dict[str, int]:
    total = max(0, int(baseline_total))
    return {
        "evidence_100": total,
        "evidence_75": int(math.ceil(total * 0.75)),
        "evidence_60": int(math.floor(total * 0.60)),
        "evidence_50": int(math.ceil(total * 0.50)),
        "evidence_375": int(math.ceil(total * 0.375)),
        "evidence_25": int(math.ceil(total * 0.25)),
        "evidence_125": int(math.ceil(total * 0.125)),
        "evidence_0": 0,
    }


def load_dotenv_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def apply_dotenv_to_env(values: dict[str, str]) -> None:
    for key, value in values.items():
        if key and value and key not in os.environ:
            os.environ[key] = value


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def is_artifact_stale(path: Path, output_dir: Path) -> bool:
    node_path = output_dir / f"node_{REPORT_NODE_ID}" / "node_output.json"
    if not path.exists() or not node_path.exists():
        return False
    try:
        return path.stat().st_mtime + 1.0 < node_path.stat().st_mtime
    except OSError:
        return False


def latest_report_markdown_path(output_dir: Path) -> Path | None:
    candidates: list[Path] = []
    candidates.extend(output_dir.glob(f"analysis_report_plan{PLAN_ID}_*.md"))
    for rel in ("report.md", "report/report.md"):
        path = output_dir / rel
        if path.exists():
            candidates.append(path)
    existing = [path for path in candidates if path.exists() and path.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def relative_path_or_none(path: Path | None, base: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def baseline_total_evidence(baseline_output: Path) -> int:
    meta_path = baseline_output / "report" / "report_pipeline_meta.json"
    if meta_path.exists():
        meta = load_json(meta_path)
        total = (
            ((meta.get("report_flow") or {}).get("outline_payload") or {}).get(
                "total_evidence"
            )
        )
        if total is not None:
            return int(total)

    node_path = baseline_output / f"node_{REPORT_NODE_ID}" / "node_output.json"
    node = load_json(node_path)
    total = (
        (
            ((node.get("execution_profile") or {}).get("backend_trace") or {}).get(
                "report_flow"
            )
            or {}
        ).get("outline_payload")
        or {}
    ).get("total_evidence")
    if total is None:
        raise RuntimeError(f"Cannot determine baseline total evidence from {baseline_output}")
    return int(total)


def import_evidence_store(repo_root: Path):
    sys.path.insert(0, str(repo_root))
    from app.services.interpreter.shared.evidence_store import EvidenceStore

    return EvidenceStore


def load_ordered_notes(store: Any) -> list[tuple[str, dict[str, Any], int]]:
    index = store.load_index()
    notes_map = store.load_notes_map()
    by_node = index.get("by_node_id", {}) if isinstance(index, dict) else {}
    ordered_ids: list[str] = []
    seen: set[str] = set()

    def append(note_id: Any) -> None:
        text = str(note_id or "").strip()
        if text and text not in seen:
            seen.add(text)
            ordered_ids.append(text)

    def node_sort_key(raw: Any) -> tuple[int, Any]:
        text = str(raw or "").strip()
        try:
            return (0, int(text))
        except ValueError:
            return (1, text)

    if isinstance(by_node, dict):
        for node_key in sorted(by_node.keys(), key=node_sort_key):
            bucket = by_node.get(node_key) or []
            if isinstance(bucket, list):
                for note_id in bucket:
                    append(note_id)

    for note_id in notes_map.keys():
        append(note_id)

    rows: list[tuple[str, dict[str, Any], int]] = []
    for idx, note_id in enumerate(ordered_ids):
        note = notes_map.get(note_id)
        if isinstance(note, dict):
            rows.append((note_id, note, idx))
    return rows


def select_report_eligible_ids(store: Any) -> list[str]:
    rows = [
        (note_id, note, order_idx)
        for note_id, note, order_idx in load_ordered_notes(store)
        if is_report_eligible_note(note)
    ]
    rows.sort(key=lambda row: evidence_rank_key(row[0], row[1], row[2]))
    return [note_id for note_id, _note, _idx in rows]


def select_paper_or_deep_research_ids(store: Any) -> list[str]:
    return [
        note_id
        for note_id, note, _idx in load_ordered_notes(store)
        if is_paper_or_deep_research_note(note)
    ]


def delete_note_ids(store: Any, ids: Iterable[str]) -> int:
    note_ids = [str(note_id).strip() for note_id in ids if str(note_id).strip()]
    if not note_ids:
        return 0
    collection = getattr(store, "_collection", None)
    if collection is None or not hasattr(collection, "delete"):
        raise RuntimeError("EvidenceStore Chroma collection does not expose delete().")
    collection.delete(ids=note_ids)
    return len(note_ids)


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_baseline(baseline_output: Path, baseline_runtime: Path, output_dir: Path, runtime_dir: Path) -> None:
    reset_dir(output_dir)
    reset_dir(runtime_dir)
    shutil.copytree(baseline_output, output_dir, dirs_exist_ok=True)
    shutil.copytree(baseline_runtime, runtime_dir, dirs_exist_ok=True)


def prepare_variant(
    *,
    repo_root: Path,
    baseline_output: Path,
    baseline_runtime: Path,
    variant_output: Path,
    variant_runtime: Path,
    variant: VariantConfig,
) -> dict[str, Any]:
    copy_baseline(baseline_output, baseline_runtime, variant_output, variant_runtime)
    EvidenceStore = import_evidence_store(repo_root)
    store = EvidenceStore(output_dir=variant_output)

    eligible_before = select_report_eligible_ids(store)
    paper_before = select_paper_or_deep_research_ids(store)
    delete_ids: set[str] = set()
    retained_cap_ids: list[str] = []

    if variant.remove_report_eligible:
        delete_ids.update(eligible_before)
    elif variant.evidence_cap is not None:
        cap = max(0, int(variant.evidence_cap))
        retained_cap_ids = eligible_before[:cap]
        delete_ids.update(eligible_before[cap:])

    if variant.remove_paper_or_deep_research:
        delete_ids.update(paper_before)

    deleted_count = delete_note_ids(store, sorted(delete_ids))

    # Re-open through the same object after deletion; Chroma-backed load_index reads current rows.
    eligible_after = select_report_eligible_ids(store)
    paper_after = select_paper_or_deep_research_ids(store)

    return {
        "variant": variant.name,
        "evidence_cap": variant.evidence_cap,
        "paper_research_enabled": variant.paper_research_enabled,
        "boundary_variant": variant.boundary_variant,
        "eligible_before": len(eligible_before),
        "eligible_after": len(eligible_after),
        "paper_or_deep_before": len(paper_before),
        "paper_or_deep_after": len(paper_after),
        "deleted_count": deleted_count,
        "retained_cap_ids": retained_cap_ids,
        "deleted_ids": sorted(delete_ids),
    }


def run_report_only_subprocess(
    *,
    repo_root: Path,
    variant_name: str,
    output_dir: Path,
    runtime_dir: Path,
    logs_dir: Path,
    paper_research_enabled: bool,
    evidence_cap: int | None,
    dotenv_values: dict[str, str],
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(repo_root),
            "DB_ROOT": str(runtime_dir / "databases"),
            "LLM_PROVIDER": "qwen",
            "PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED": "true",
            "PLAN_EXECUTOR_SKIP_LLM_COMPRESSION": "true",
            "REPORT_PAPER_RESEARCH_ENABLED": "true" if paper_research_enabled else "false",
            "OTEL_SDK_DISABLED": "true",
            "CREWAI_TRACING_ENABLED": "false",
            "HOME": str(runtime_dir / "home"),
            "XDG_DATA_HOME": str(runtime_dir / "xdg_data"),
            "XDG_CACHE_HOME": str(runtime_dir / "xdg_cache"),
            "MPLCONFIGDIR": str(output_dir / ".mpl"),
        }
    )
    if evidence_cap is not None and evidence_cap > 0:
        env["REPORT_MAX_EVIDENCE_CARDS"] = str(evidence_cap)
    else:
        env.pop("REPORT_MAX_EVIDENCE_CARDS", None)
    for key in (
        "QWEN_MODEL",
        "OPENCODE_MODEL",
        "ACPX_MODEL",
        "PLAN_EXECUTOR_MODEL",
        "PLAN_EXECUTOR_NON_CODE_MODEL",
        "PLAN_EXECUTOR_CODE_MODEL",
    ):
        if key not in env and dotenv_values.get(key):
            env[key] = dotenv_values[key]
    if env_overrides:
        env.update({str(key): str(value) for key, value in env_overrides.items()})

    for key in ("HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)

    code = f"""
from app.run_app import AppConfig, run_report_only

cfg = AppConfig(
    plan_title={PLAN_TITLE!r},
    data_dir={DATA_DIR!r},
    output_dir={str(output_dir)!r},
    llm_provider='qwen',
    interpreter_type='acpx',
    image_max_count=5,
    max_depth=2,
)
run_report_only(cfg, plan_id={PLAN_ID}, report_node_id={REPORT_NODE_ID}, force_rerun=True)
"""
    cmd = [str(repo_root / ".venv" / "bin" / "python"), "-c", code]
    stdout_path = logs_dir / f"{variant_name}.stdout.log"
    stderr_path = logs_dir / f"{variant_name}.stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        process = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            text=True,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
        returncode = process.wait()
    return subprocess.CompletedProcess(cmd, returncode, "", "")


def chapter_candidate_counts(outline_payload: dict[str, Any]) -> list[int]:
    chapters = outline_payload.get("chapters") or []
    counts: list[int] = []
    for chapter in chapters:
        if isinstance(chapter, dict):
            counts.append(len(chapter.get("candidate_evidence") or []))
    return counts


def is_no_evidence_boundary_variant(variant: VariantConfig) -> bool:
    return bool(variant.remove_report_eligible or (variant.boundary_variant and variant.evidence_cap == 0))


def average_numeric(values: Iterable[Any]) -> float | None:
    numbers: list[float] = []
    for value in values:
        if isinstance(value, (int, float)):
            numbers.append(float(value))
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def extract_judge_metrics(output_dir: Path, *, no_evidence: bool = False) -> dict[str, Any]:
    empty = {
        "judge_enabled": None,
        "judge_global_overall_score": None,
        "judge_global_pass": None,
        "judge_final_public_document_passed": None,
        "judge_document_passed_layered": None,
        "judge_chapter_passed": None,
        "judge_chapter_total": None,
        "judge_chapter_pass_rate": None,
        "judge_avg_chapter_score": None,
        "judge_citation_integrity": None,
        "judge_faithfulness": None,
        "judge_readability": None,
        "judge_structure_completeness": None,
        "judge_repair_rounds": None,
        "judge_repair_max_rounds": None,
        "judge_repair_exhausted": None,
    }
    if no_evidence:
        return empty
    judge_path = output_dir / "report" / "report_judge_summary.json"
    if is_artifact_stale(judge_path, output_dir):
        return empty
    judge = load_json(judge_path) if judge_path.exists() else {}
    global_judge = judge.get("global") or {}
    dimensions = global_judge.get("dimension_scores") or {}
    chapter_stats = judge.get("chapter_stats") or {}
    chapters = judge.get("chapters") or []
    repair = judge.get("public_report_repair") or {}
    return {
        "judge_enabled": judge.get("enabled"),
        "judge_generated_at": judge.get("generated_at"),
        "judge_global_overall_score": global_judge.get("overall_score"),
        "judge_global_pass": global_judge.get("pass"),
        "judge_final_public_document_passed": judge.get("final_public_document_passed"),
        "judge_document_passed_layered": judge.get("document_passed_layered"),
        "judge_chapter_passed": chapter_stats.get("passed"),
        "judge_chapter_total": chapter_stats.get("total"),
        "judge_chapter_pass_rate": chapter_stats.get("pass_rate"),
        "judge_avg_chapter_score": average_numeric(
            chapter.get("overall_score") for chapter in chapters if isinstance(chapter, dict)
        ),
        "judge_citation_integrity": dimensions.get("citation_integrity"),
        "judge_faithfulness": dimensions.get("faithfulness"),
        "judge_readability": dimensions.get("readability"),
        "judge_structure_completeness": dimensions.get("structure_completeness"),
        "judge_repair_rounds": repair.get("rounds"),
        "judge_repair_max_rounds": repair.get("max_rounds"),
        "judge_repair_exhausted": repair.get("repair_exhausted"),
    }


def extract_metrics(
    variant: VariantConfig,
    output_dir: Path,
    run_result: subprocess.CompletedProcess[str],
    *,
    dotenv_values: dict[str, str],
) -> dict[str, Any]:
    meta_path = output_dir / "report" / "report_pipeline_meta.json"
    node_path = output_dir / f"node_{REPORT_NODE_ID}" / "node_output.json"
    meta_is_stale = is_artifact_stale(meta_path, output_dir)
    meta = load_json(meta_path) if meta_path.exists() and not meta_is_stale else {}
    node = load_json(node_path) if node_path.exists() else {}

    report_flow = meta.get("report_flow") or {}
    if not report_flow:
        report_flow = (
            ((node.get("execution_profile") or {}).get("backend_trace") or {}).get(
                "report_flow"
            )
            or {}
        )

    outline = report_flow.get("outline_payload") or {}
    chapter_outputs = report_flow.get("chapter_outputs") or []
    research = meta.get("research") or report_flow.get("research_payload") or {}
    latest_report_path = latest_report_markdown_path(output_dir)
    node_duration = node.get("duration") if isinstance(node.get("duration"), dict) else {}

    row: dict[str, Any] = {
        "variant": variant.name,
        "returncode": run_result.returncode,
        "status": node.get("status"),
        "flow_phase": report_flow.get("flow_phase") or node.get("status"),
        "report_path": (
            relative_path_or_none(latest_report_path, output_dir)
            or (meta.get("paths") or {}).get("public_report")
        ),
        "paper_research_enabled": variant.paper_research_enabled,
        "evidence_cap": variant.evidence_cap,
        "boundary_variant": variant.boundary_variant,
        "outline_total_evidence": (
            int(variant.evidence_cap)
            if variant.evidence_cap is not None
            else outline.get("total_evidence")
        ),
        "outline_covered_evidence": outline.get("covered_evidence"),
        "outline_coverage_rate": outline.get("coverage_rate"),
        "chapter_count": len(chapter_outputs),
        "chapter_candidate_counts": chapter_candidate_counts(outline),
        "chapter_evidence_counts": [
            item.get("evidence_count") for item in chapter_outputs if isinstance(item, dict)
        ],
        "chapter_local_evidence_counts": [
            item.get("local_evidence_count")
            for item in chapter_outputs
            if isinstance(item, dict)
        ],
        "chapter_paper_evidence_counts": [
            item.get("paper_evidence_count")
            for item in chapter_outputs
            if isinstance(item, dict)
        ],
        "chapter_rewrite_rounds": [
            item.get("rewrite_rounds") for item in chapter_outputs if isinstance(item, dict)
        ],
        "chapter_judge_passed": [
            item.get("judge_passed") for item in chapter_outputs if isinstance(item, dict)
        ],
        "research_enabled_meta": research.get("enabled"),
        "research_skipped_meta": research.get("skipped"),
        "research_note_count": len(research.get("research_note_ids") or []),
        "qwen_model": os.getenv("QWEN_MODEL") or dotenv_values.get("QWEN_MODEL"),
        "opencode_model": os.getenv("OPENCODE_MODEL")
        or dotenv_values.get("OPENCODE_MODEL"),
        "pipeline_seconds": report_flow.get("pipeline_seconds") or node_duration.get("seconds"),
        "errors": report_flow.get("errors"),
        "stdout_log": f"logs/{variant.name}.stdout.log",
        "stderr_log": f"logs/{variant.name}.stderr.log",
        "report_meta_stale": meta_is_stale,
    }
    if is_no_evidence_boundary_variant(variant):
        row.update(
            {
                "flow_phase": "no_evidence",
                "report_path": None,
                "outline_total_evidence": 0,
                "outline_covered_evidence": 0,
                "outline_coverage_rate": 0.0,
                "chapter_count": 0,
                "chapter_candidate_counts": [],
                "chapter_evidence_counts": [],
                "chapter_local_evidence_counts": [],
                "chapter_paper_evidence_counts": [],
                "chapter_rewrite_rounds": [],
                "chapter_judge_passed": [],
                "research_enabled_meta": False,
                "research_skipped_meta": True,
                "research_note_count": 0,
                "pipeline_seconds": None,
                "errors": None,
            }
        )
    row.update(
        extract_judge_metrics(
            output_dir,
            no_evidence=bool(row.get("flow_phase") == "no_evidence"),
        )
    )
    return row


def write_summary(summary_rows: list[dict[str, Any]], summary_json: Path, summary_csv: Path) -> None:
    summary_json.write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fieldnames = [
        "variant",
        "returncode",
        "status",
        "flow_phase",
        "outline_total_evidence",
        "outline_covered_evidence",
        "outline_coverage_rate",
        "paper_research_enabled",
        "evidence_cap",
        "boundary_variant",
        "chapter_count",
        "chapter_candidate_counts",
        "chapter_evidence_counts",
        "chapter_local_evidence_counts",
        "chapter_paper_evidence_counts",
        "chapter_rewrite_rounds",
        "research_enabled_meta",
        "research_skipped_meta",
        "research_note_count",
        "qwen_model",
        "opencode_model",
        "pipeline_seconds",
        "report_path",
        "stdout_log",
        "stderr_log",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            csv_row = {}
            for field in fieldnames:
                value = row.get(field)
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                csv_row[field] = value
            writer.writerow(csv_row)


def write_records_json_csv(records: list[dict[str, Any]], json_path: Path, csv_path: Path) -> None:
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    preferred = [
        "experiment_group",
        "variant",
        "source_variant",
        "returncode",
        "status",
        "flow_phase",
        "outline_total_evidence",
        "paper_research_enabled",
        "evidence_cap",
        "repair_rounds_config",
        "judge_global_overall_score",
        "judge_global_pass",
        "judge_final_public_document_passed",
        "judge_chapter_passed",
        "judge_chapter_total",
        "judge_chapter_pass_rate",
        "judge_avg_chapter_score",
        "judge_citation_integrity",
        "judge_faithfulness",
        "judge_readability",
        "judge_structure_completeness",
        "judge_repair_rounds",
        "judge_repair_max_rounds",
        "judge_repair_exhausted",
        "qwen_model",
        "stdout_log",
        "stderr_log",
    ]
    all_keys: set[str] = set()
    for record in records:
        all_keys.update(record.keys())
    fieldnames = preferred + sorted(all_keys - set(preferred))
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row: dict[str, Any] = {}
            for field in fieldnames:
                value = record.get(field)
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                row[field] = value
            writer.writerow(row)


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def merge_variant_record(records: list[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    variant = str(record.get("variant") or "").strip()
    if not variant:
        return records + [record]
    return [item for item in records if str(item.get("variant") or "") != variant] + [record]


def repair_rounds_config(variant: VariantConfig) -> int | None:
    raw = variant.env_overrides.get("REPORT_JUDGE_MAX_REPAIR_ROUNDS")
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def annotate_extended_metrics(
    metrics: dict[str, Any],
    variant: VariantConfig,
    *,
    source_variant: str | None = None,
) -> dict[str, Any]:
    row = dict(metrics)
    row["variant"] = variant.name
    row["experiment_group"] = variant.experiment_group
    row["source_variant"] = source_variant or variant.reuse_from_variant
    row["repair_rounds_config"] = repair_rounds_config(variant)
    row["env_overrides"] = dict(variant.env_overrides)
    if variant.evidence_cap is not None:
        row["outline_total_evidence"] = int(variant.evidence_cap)
        row["ablation_evidence_count"] = int(variant.evidence_cap)
    return row


def extended_variant_output_dir(
    *,
    variant: VariantConfig,
    old_outputs_root: Path,
    outputs_root: Path,
) -> Path:
    if variant.reuse_from_variant:
        return old_outputs_root / variant.reuse_from_variant
    return outputs_root / variant.name


def read_report_markdown_for_judge(output_dir: Path) -> tuple[str, str | None]:
    report_path = output_dir / "report.md"
    if not report_path.exists() or not report_path.is_file():
        raise FileNotFoundError(f"Missing public report.md for group judge: {report_path}")
    text = report_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise ValueError(f"Empty public report.md for group judge: {report_path}")
    return text, relative_path_or_none(report_path, output_dir)


def truncate_middle(text: str, max_chars: int) -> str:
    clean = str(text or "")
    if len(clean) <= max_chars:
        return clean
    head = max_chars // 2
    tail = max_chars - head
    return (
        clean[:head]
        + "\n\n[... report truncated for group judge; middle omitted ...]\n\n"
        + clean[-tail:]
    )


def build_group_judge_prompt(
    *,
    experiment_group: str,
    records: list[dict[str, Any]],
    reports: dict[str, str],
    max_chars_per_report: int,
) -> str:
    manifest: list[dict[str, Any]] = []
    report_blocks: list[str] = []
    for row in records:
        variant = str(row.get("variant") or "")
        report_text = reports.get(variant) or ""
        manifest.append(
            {
                "variant": variant,
                "experiment_group": experiment_group,
                "evidence_count": row.get("ablation_evidence_count")
                if row.get("ablation_evidence_count") is not None
                else row.get("outline_total_evidence"),
                "repair_rounds_config": row.get("repair_rounds_config"),
                "paper_research_enabled": row.get("paper_research_enabled"),
                "flow_phase": row.get("flow_phase"),
                "has_report": bool(report_text.strip()),
            }
        )
        if not report_text.strip():
            continue
        report_blocks.append(
            "\n".join(
                [
                    f"### VARIANT: {variant}",
                    f"Experiment group: {experiment_group}",
                    f"Evidence count: {row.get('ablation_evidence_count', row.get('outline_total_evidence'))}",
                    f"Repair rounds config: {row.get('repair_rounds_config')}",
                    "Report markdown:",
                    truncate_middle(report_text, max_chars_per_report),
                ]
            )
        )

    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    reports_text = "\n\n---\n\n".join(report_blocks)
    return f"""You are a strict horizontal evaluator for a report ablation study.

Task title: {PLAN_TITLE}
Dataset: {DATASET}
Experiment group: {experiment_group}

You must judge all variants in this group together using one shared standard.
Do not score each variant as an isolated run. Calibrate scores across the variants in this prompt.
Only evaluate report quality: faithfulness to stated evidence, citation integrity, readability, and structure completeness.
Do not reward or punish a variant merely because its configured evidence count or repair-round count is higher; judge the resulting report.

Variant manifest:
{manifest_text}

Reports:
{reports_text}

Return STRICT JSON only with this schema:
{{
  "schema": "report_ablation.group_judge.v1",
  "experiment_group": "{experiment_group}",
  "variant_scores": [
    {{
      "variant": "variant name from manifest",
      "dimension_scores": {{
        "faithfulness": 0,
        "citation_integrity": 0,
        "readability": 0,
        "structure_completeness": 0
      }},
      "overall_score": 0,
      "pass": false,
      "key_issues": ["specific issue"],
      "relative_notes": "brief comparison-calibrated note",
      "confidence": 0.0
    }}
  ]
}}

Rules:
- Include exactly one score entry for every manifest variant.
- Every manifest variant should have has_report=true; if not, treat that as an input error.
- Use numeric scores in [0, 100].
- Keep the same scale across all variants in this group.
- Treat unresolved markers such as [Card ...] as citation-integrity issues.
- Treat unsupported numeric claims or contradictions as faithfulness issues.
- Do not output markdown/code fences or text outside the JSON object.
"""


def make_qwen_gateway(dotenv_values: dict[str, str]):
    apply_dotenv_to_env(dotenv_values)
    repo_root = str(repo_root_from_script())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from app.services.llm.llm_gateway import LLMGateway

    return LLMGateway(
        provider="qwen",
        api_key=os.getenv("QWEN_API_KEY") or dotenv_values.get("QWEN_API_KEY"),
        url=os.getenv("QWEN_API_URL") or dotenv_values.get("QWEN_API_URL"),
        model=os.getenv("QWEN_MODEL") or dotenv_values.get("QWEN_MODEL"),
        timeout=300,
        retries=2,
    )


def parse_group_judge_response(raw_text: str) -> dict[str, Any]:
    repo_root = str(repo_root_from_script())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from app.services.interpreter.report.report_json_contract import extract_json_object

    payload = extract_json_object(raw_text)
    if not isinstance(payload, dict):
        return {"schema": "report_ablation.group_judge.v1", "variant_scores": []}
    return payload


def compute_group_pass(dimensions: dict[str, Any], overall: Any) -> bool:
    try:
        overall_score = float(overall)
        values = [
            float(dimensions.get("faithfulness")),
            float(dimensions.get("citation_integrity")),
            float(dimensions.get("readability")),
            float(dimensions.get("structure_completeness")),
        ]
    except (TypeError, ValueError):
        return False
    return overall_score >= 75.0 and all(value >= 70.0 for value in values)


def apply_group_judge_payload(
    records: list[dict[str, Any]],
    *,
    experiment_group: str,
    payload: dict[str, Any],
    judge_path: Path,
) -> list[dict[str, Any]]:
    score_items = payload.get("variant_scores") or payload.get("scores") or []
    scores_by_variant: dict[str, dict[str, Any]] = {}
    if isinstance(score_items, list):
        for item in score_items:
            if not isinstance(item, dict):
                continue
            variant = str(item.get("variant") or "").strip()
            if variant:
                scores_by_variant[variant] = item

    updated: list[dict[str, Any]] = []
    for row in records:
        if row.get("experiment_group") != experiment_group:
            updated.append(row)
            continue
        next_row = dict(row)
        score = scores_by_variant.get(str(row.get("variant") or ""))
        if not score:
            if next_row.get("flow_phase") == "no_evidence":
                next_row["judge_evaluation_scope"] = "group_horizontal_no_report"
                next_row["judge_group"] = experiment_group
                next_row["judge_group_path"] = judge_path.as_posix()
            updated.append(next_row)
            continue
        dimensions = score.get("dimension_scores") if isinstance(score.get("dimension_scores"), dict) else {}
        overall = score.get("overall_score")
        passed = score.get("pass")
        if not isinstance(passed, bool):
            passed = compute_group_pass(dimensions, overall)
        next_row.update(
            {
                "judge_enabled": True,
                "judge_evaluation_scope": "group_horizontal",
                "judge_group": experiment_group,
                "judge_group_path": judge_path.as_posix(),
                "judge_global_overall_score": overall,
                "judge_global_pass": passed,
                "judge_final_public_document_passed": passed,
                "judge_document_passed_layered": passed,
                "judge_faithfulness": dimensions.get("faithfulness"),
                "judge_citation_integrity": dimensions.get("citation_integrity"),
                "judge_readability": dimensions.get("readability"),
                "judge_structure_completeness": dimensions.get("structure_completeness"),
                "judge_group_confidence": score.get("confidence"),
                "judge_group_key_issues": score.get("key_issues"),
                "judge_group_relative_notes": score.get("relative_notes"),
            }
        )
        updated.append(next_row)
    return updated


def apply_group_report_paths(
    records: list[dict[str, Any]],
    *,
    experiment_group: str,
    report_paths: dict[str, str | None],
) -> list[dict[str, Any]]:
    if not report_paths:
        return records
    updated: list[dict[str, Any]] = []
    for row in records:
        if row.get("experiment_group") != experiment_group:
            updated.append(row)
            continue
        variant = str(row.get("variant") or "")
        report_path = report_paths.get(variant)
        if not report_path:
            updated.append(row)
            continue
        next_row = dict(row)
        next_row["report_path"] = report_path
        next_row["judge_report_path"] = report_path
        updated.append(next_row)
    return updated


def score_group_existing_reports(
    *,
    records: list[dict[str, Any]],
    experiment_group: str,
    judge_dir: Path,
    dotenv_values: dict[str, str],
    force: bool,
    max_chars_per_report: int,
) -> list[dict[str, Any]]:
    group_rows = [
        row for row in records if row.get("experiment_group") == experiment_group
    ]
    if not group_rows:
        return records

    judge_dir.mkdir(parents=True, exist_ok=True)
    judge_path = judge_dir / f"{experiment_group}_group_judge.json"
    if judge_path.exists() and not force:
        cached = load_json(judge_path)
        payload = cached.get("parsed") or cached
        updated = apply_group_judge_payload(
            records,
            experiment_group=experiment_group,
            payload=payload,
            judge_path=judge_path,
        )
        return apply_group_report_paths(
            updated,
            experiment_group=experiment_group,
            report_paths=cached.get("report_paths") or {},
        )

    reports: dict[str, str] = {}
    report_paths: dict[str, str | None] = {}
    for row in group_rows:
        output_dir_text = str(row.get("output_dir") or "")
        if not output_dir_text:
            raise ValueError(
                f"Missing output_dir for group judge variant {row.get('variant')!r}"
            )
        text, report_path = read_report_markdown_for_judge(Path(output_dir_text))
        variant_name = str(row.get("variant") or "")
        reports[variant_name] = text
        report_paths[variant_name] = report_path

    prompt = build_group_judge_prompt(
        experiment_group=experiment_group,
        records=group_rows,
        reports=reports,
        max_chars_per_report=max_chars_per_report,
    )
    gateway = make_qwen_gateway(dotenv_values)
    raw_text = gateway.chat(prompt=prompt, temperature=0.1, timeout=300)
    parsed = parse_group_judge_response(raw_text)
    expected_variants = {str(row.get("variant") or "") for row in group_rows}
    scored_variants = {
        str(item.get("variant") or "")
        for item in (parsed.get("variant_scores") or [])
        if isinstance(item, dict)
    }
    missing_scores = sorted(expected_variants - scored_variants)
    if missing_scores:
        raise RuntimeError(
            "Group judge response missing scores for variants: "
            + ", ".join(missing_scores)
        )
    judge_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "experiment_group": experiment_group,
                "model": os.getenv("QWEN_MODEL") or dotenv_values.get("QWEN_MODEL"),
                "report_paths": report_paths,
                "prompt_chars": len(prompt),
                "raw_response_text": raw_text,
                "parsed": parsed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    updated = apply_group_judge_payload(
        records,
        experiment_group=experiment_group,
        payload=parsed,
        judge_path=judge_path,
    )
    return apply_group_report_paths(
        updated,
        experiment_group=experiment_group,
        report_paths=report_paths,
    )


def build_variants(selected: Iterable[str], baseline_total: int) -> list[VariantConfig]:
    caps = build_cap_variants(baseline_total)
    all_variants: dict[str, VariantConfig] = {
        "evidence_100": VariantConfig(
            name="evidence_100",
            paper_research_enabled=True,
            evidence_cap=caps["evidence_100"],
        ),
        "evidence_50": VariantConfig(
            name="evidence_50",
            paper_research_enabled=True,
            evidence_cap=caps["evidence_50"],
        ),
        "evidence_25": VariantConfig(
            name="evidence_25",
            paper_research_enabled=True,
            evidence_cap=caps["evidence_25"],
        ),
        "evidence_0": VariantConfig(
            name="evidence_0",
            paper_research_enabled=False,
            evidence_cap=0,
            remove_report_eligible=True,
            remove_paper_or_deep_research=True,
            boundary_variant=True,
        ),
        "no_paper_research": VariantConfig(
            name="no_paper_research",
            paper_research_enabled=False,
            remove_paper_or_deep_research=True,
        ),
    }
    selected_names = list(selected)
    if not selected_names or selected_names == ["all"]:
        selected_names = [
            "evidence_100",
            "evidence_50",
            "evidence_25",
            "evidence_0",
            "no_paper_research",
        ]
    unknown = [name for name in selected_names if name not in all_variants]
    if unknown:
        raise ValueError(f"Unknown variants: {', '.join(unknown)}")
    return [all_variants[name] for name in selected_names]


def build_extended_variants(selected_experiments: Iterable[str], baseline_total: int) -> list[VariantConfig]:
    selected = set(selected_experiments or [])
    if not selected or selected == {"all"}:
        selected = {"evidence_dense", "repair_dense"}

    variants: list[VariantConfig] = []
    if "evidence_dense" in selected:
        caps = build_dense_evidence_caps(baseline_total)
        for name in [
            "evidence_100",
            "evidence_75",
            "evidence_60",
            "evidence_50",
            "evidence_375",
            "evidence_25",
            "evidence_125",
            "evidence_0",
        ]:
            if name in {"evidence_100", "evidence_50", "evidence_25", "evidence_0"}:
                variants.append(
                    VariantConfig(
                        name=name,
                        paper_research_enabled=name != "evidence_0",
                        evidence_cap=caps[name],
                        remove_report_eligible=name == "evidence_0",
                        remove_paper_or_deep_research=name == "evidence_0",
                        boundary_variant=name == "evidence_0",
                        experiment_group="evidence_dense",
                        reuse_from_variant=name,
                    )
                )
            else:
                variants.append(
                    VariantConfig(
                        name=name,
                        paper_research_enabled=True,
                        evidence_cap=caps[name],
                        experiment_group="evidence_dense",
                    )
                )

    if "repair_dense" in selected:
        for rounds in [0, 1, 2, 3, 4, 5]:
            name = f"repair_{rounds}"
            if rounds == 4:
                variants.append(
                    VariantConfig(
                        name=name,
                        paper_research_enabled=True,
                        evidence_cap=baseline_total,
                        env_overrides={
                            "REPORT_JUDGE_MAX_REWRITE_ROUNDS": "4",
                            "REPORT_JUDGE_MAX_REPAIR_ROUNDS": "4",
                        },
                        experiment_group="repair_dense",
                        reuse_from_variant="evidence_100",
                    )
                )
                continue
            variants.append(
                VariantConfig(
                    name=name,
                    paper_research_enabled=True,
                    evidence_cap=baseline_total,
                    env_overrides={
                        "REPORT_JUDGE_MAX_REWRITE_ROUNDS": str(rounds),
                        "REPORT_JUDGE_MAX_REPAIR_ROUNDS": str(rounds),
                    },
                    experiment_group="repair_dense",
                )
            )

    unknown = selected - {"evidence_dense", "repair_dense"}
    if unknown:
        raise ValueError(f"Unknown extended experiments: {', '.join(sorted(unknown))}")
    return variants


def run_extended_variant_job(
    *,
    repo_root: Path,
    variant: VariantConfig,
    variant_output: Path,
    variant_runtime: Path,
    logs_dir: Path,
    dotenv_values: dict[str, str],
) -> dict[str, Any]:
    run_result = run_report_only_subprocess(
        repo_root=repo_root,
        variant_name=variant.name,
        output_dir=variant_output,
        runtime_dir=variant_runtime,
        logs_dir=logs_dir,
        paper_research_enabled=variant.paper_research_enabled,
        evidence_cap=variant.evidence_cap,
        dotenv_values=dotenv_values,
        env_overrides=variant.env_overrides,
    )
    metrics = extract_metrics(
        variant,
        variant_output,
        run_result,
        dotenv_values=dotenv_values,
    )
    metrics["stdout_log"] = f"extended_logs/{variant.name}.stdout.log"
    metrics["stderr_log"] = f"extended_logs/{variant.name}.stderr.log"
    return annotate_extended_metrics(metrics, variant)


def plot_extended_results(records: list[dict[str, Any]], plot_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)

    def numeric(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) else None

    def write_tsv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            handle.write("\t".join(fields) + "\n")
            for row in rows:
                handle.write("\t".join("" if row.get(field) is None else str(row.get(field)) for field in fields) + "\n")

    def evidence_tick_label(row: dict[str, Any]) -> str:
        count = int(row.get("ablation_evidence_count") or row.get("evidence_cap") or 0)
        variant = str(row.get("variant") or "")
        suffix = variant.removeprefix("evidence_")
        pct_map = {"100": "100%", "75": "75%", "60": "60%", "50": "50%", "375": "37.5%", "25": "25%", "125": "12.5%", "0": "0%"}
        return f"{count}\n{pct_map.get(suffix, suffix)}"

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 160,
        }
    )

    evidence_rows = [
        row for row in records if row.get("experiment_group") == "evidence_dense"
    ]
    evidence_rows.sort(key=lambda row: int(row.get("evidence_cap") or 0), reverse=True)
    evidence_fields = [
        "variant",
        "evidence_cap",
        "ablation_evidence_count",
        "flow_phase",
        "judge_evaluation_scope",
        "judge_global_overall_score",
        "judge_citation_integrity",
        "judge_faithfulness",
        "judge_readability",
        "judge_structure_completeness",
        "judge_final_public_document_passed",
    ]
    write_tsv(plot_dir / "evidence_dense_trend.tsv", evidence_rows, evidence_fields)
    if evidence_rows:
        x = list(range(len(evidence_rows)))
        labels = [evidence_tick_label(row) for row in evidence_rows]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        ax = axes[0]
        valid = [
            (idx, numeric(row.get("judge_global_overall_score")))
            for idx, row in enumerate(evidence_rows)
            if numeric(row.get("judge_global_overall_score")) is not None
        ]
        if valid:
            ax.plot([idx for idx, _ in valid], [score for _, score in valid], marker="o", linewidth=2, color="#2f6f9f")
            for idx, score in valid:
                row = evidence_rows[idx]
                color = "#287d3c" if row.get("judge_final_public_document_passed") else "#b23a32"
                ax.scatter([idx], [score], s=58, color=color, edgecolor="white", linewidth=0.8, zorder=3)
                ax.annotate(f"{score:.0f}", (idx, score), textcoords="offset points", xytext=(0, 8), ha="center")
        for idx, row in enumerate(evidence_rows):
            if row.get("flow_phase") == "no_evidence":
                ax.axvspan(idx - 0.45, idx + 0.45, color="#eeeeee", zorder=0)
                ax.text(idx, 52, "no\nevidence", ha="center", va="center", color="#666666", fontsize=8)
        ax.set_xticks(x, labels)
        ax.set_ylim(45, 100)
        ax.set_ylabel("Global score")
        ax.set_title("Evidence Quantity Trend")
        ax.grid(axis="y", color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)

        ax = axes[1]
        for key, label, color in [
            ("judge_citation_integrity", "Citation", "#7b3294"),
            ("judge_faithfulness", "Faithfulness", "#008837"),
            ("judge_readability", "Readability", "#c47f00"),
            ("judge_structure_completeness", "Structure", "#3564a8"),
        ]:
            points = [
                (idx, numeric(row.get(key)))
                for idx, row in enumerate(evidence_rows)
                if numeric(row.get(key)) is not None
            ]
            if points:
                ax.plot([idx for idx, _ in points], [score for _, score in points], marker="o", linewidth=1.7, label=label, color=color)
        ax.set_xticks(x, labels)
        ax.set_ylim(40, 100)
        ax.set_ylabel("Dimension score")
        ax.set_title("Evidence Quantity Dimensions")
        ax.grid(axis="y", color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.suptitle("Reactome Enrichment B Evidence Quantity Ablation", fontsize=12)
        fig.savefig(plot_dir / "evidence_dense_trend.png", bbox_inches="tight")
        fig.savefig(plot_dir / "evidence_dense_trend.pdf", bbox_inches="tight")
        plt.close(fig)

    repair_rows = [row for row in records if row.get("experiment_group") == "repair_dense"]
    repair_rows.sort(key=lambda row: int(row.get("repair_rounds_config") or 0))
    repair_fields = [
        "variant",
        "repair_rounds_config",
        "judge_evaluation_scope",
        "judge_global_overall_score",
        "judge_citation_integrity",
        "judge_faithfulness",
        "judge_readability",
        "judge_structure_completeness",
        "judge_final_public_document_passed",
        "judge_repair_rounds",
        "judge_repair_max_rounds",
    ]
    write_tsv(plot_dir / "repair_rounds_trend.tsv", repair_rows, repair_fields)
    if repair_rows:
        x = [int(row.get("repair_rounds_config") or 0) for row in repair_rows]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
        ax = axes[0]
        points = [
            (int(row.get("repair_rounds_config") or 0), numeric(row.get("judge_global_overall_score")), row)
            for row in repair_rows
            if numeric(row.get("judge_global_overall_score")) is not None
        ]
        if points:
            ax.plot(
                [xi for xi, _score, _row in points],
                [score for _xi, score, _row in points],
                marker="o",
                linewidth=2,
                color="#2f6f9f",
                label="Global score",
            )
        for xi, row in zip(x, repair_rows):
            score = numeric(row.get("judge_global_overall_score"))
            if score is None:
                continue
            color = "#287d3c" if row.get("judge_final_public_document_passed") else "#b23a32"
            ax.scatter([xi], [score], s=58, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(f"{score:.0f}", (xi, score), textcoords="offset points", xytext=(0, 8), ha="center")
        ax.set_xticks(x)
        ax.set_ylim(45, 100)
        ax.set_xlabel("Max repair rounds")
        ax.set_ylabel("Score")
        ax.set_title("Repair Rounds Trend")
        ax.grid(axis="y", color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)

        ax = axes[1]
        for key, label, color in [
            ("judge_citation_integrity", "Citation", "#7b3294"),
            ("judge_faithfulness", "Faithfulness", "#008837"),
            ("judge_readability", "Readability", "#c47f00"),
            ("judge_structure_completeness", "Structure", "#3564a8"),
        ]:
            dim_points = [
                (int(row.get("repair_rounds_config") or 0), numeric(row.get(key)))
                for row in repair_rows
                if numeric(row.get(key)) is not None
            ]
            if dim_points:
                ax.plot(
                    [xi for xi, _score in dim_points],
                    [score for _xi, score in dim_points],
                    marker="o",
                    linewidth=1.7,
                    label=label,
                    color=color,
                )
        ax.set_xticks(x)
        ax.set_ylim(40, 100)
        ax.set_xlabel("Max repair rounds")
        ax.set_ylabel("Dimension score")
        ax.set_title("Repair Dimensions")
        ax.grid(axis="y", color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.suptitle("Reactome Enrichment B Repair Ablation", fontsize=12)
        fig.savefig(plot_dir / "repair_rounds_trend.png", bbox_inches="tight")
        fig.savefig(plot_dir / "repair_rounds_trend.pdf", bbox_inches="tight")
        plt.close(fig)

    if evidence_rows and repair_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
        ax = axes[0]
        valid = [
            (idx, numeric(row.get("judge_global_overall_score")))
            for idx, row in enumerate(evidence_rows)
            if numeric(row.get("judge_global_overall_score")) is not None
        ]
        if valid:
            ax.plot([idx for idx, _ in valid], [score for _, score in valid], marker="o", linewidth=2, color="#2f6f9f")
        ax.set_xticks(
            list(range(len(evidence_rows))),
            [
                str(row.get("ablation_evidence_count") or row.get("evidence_cap"))
                for row in evidence_rows
            ],
        )
        ax.set_xlabel("Evidence cards")
        ax.set_ylabel("Global score")
        ax.set_ylim(45, 100)
        ax.set_title("Evidence Trend")
        ax.grid(axis="y", color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)

        ax = axes[1]
        ax.plot(
            [int(row.get("repair_rounds_config") or 0) for row in repair_rows],
            [numeric(row.get("judge_global_overall_score")) for row in repair_rows],
            marker="o",
            linewidth=2,
            color="#2f6f9f",
        )
        ax.set_xlabel("Max repair rounds")
        ax.set_ylabel("Global score")
        ax.set_ylim(45, 100)
        ax.set_title("Repair Trend")
        ax.grid(axis="y", color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Report Ablation Trend Dashboard", fontsize=12)
        fig.savefig(plot_dir / "report_ablation_trend_dashboard.png", bbox_inches="tight")
        fig.savefig(plot_dir / "report_ablation_trend_dashboard.pdf", bbox_inches="tight")
        plt.close(fig)


def rebuild_extended_records_from_existing(
    *,
    variants: list[VariantConfig],
    old_outputs_root: Path,
    outputs_root: Path,
    dotenv_values: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in variants:
        output_dir = extended_variant_output_dir(
            variant=variant,
            old_outputs_root=old_outputs_root,
            outputs_root=outputs_root,
        )
        if not output_dir.exists():
            row = annotate_extended_metrics(
                {
                    "variant": variant.name,
                    "returncode": 1,
                    "status": "missing_output",
                    "flow_phase": "missing_output",
                    "paper_research_enabled": variant.paper_research_enabled,
                    "evidence_cap": variant.evidence_cap,
                    "qwen_model": os.getenv("QWEN_MODEL") or dotenv_values.get("QWEN_MODEL"),
                    "errors": f"Missing output dir: {output_dir}",
                },
                variant,
                source_variant=variant.reuse_from_variant,
            )
        else:
            row = annotate_extended_metrics(
                extract_metrics(
                    variant,
                    output_dir,
                    subprocess.CompletedProcess([], 0),
                    dotenv_values=dotenv_values,
                ),
                variant,
                source_variant=variant.reuse_from_variant,
            )
        row["output_dir"] = str(output_dir)
        if variant.reuse_from_variant:
            row["stdout_log"] = f"logs/{variant.reuse_from_variant}.stdout.log"
            row["stderr_log"] = f"logs/{variant.reuse_from_variant}.stderr.log"
        else:
            row["stdout_log"] = f"extended_logs/{variant.name}.stdout.log"
            row["stderr_log"] = f"extended_logs/{variant.name}.stderr.log"
        rows = merge_variant_record(rows, row)
    return rows


def score_extended_groups(
    *,
    records: list[dict[str, Any]],
    experiments: Iterable[str],
    judge_dir: Path,
    dotenv_values: dict[str, str],
    force: bool,
    max_chars_per_report: int,
) -> list[dict[str, Any]]:
    selected = set(experiments or [])
    if not selected or selected == {"all"}:
        selected = {
            str(row.get("experiment_group"))
            for row in records
            if str(row.get("experiment_group") or "").strip()
        }
    for group in sorted(selected):
        records = score_group_existing_reports(
            records=records,
            experiment_group=group,
            judge_dir=judge_dir,
            dotenv_values=dotenv_values,
            force=force,
            max_chars_per_report=max_chars_per_report,
        )
    return records


def run_extended(args: argparse.Namespace) -> int:
    repo_root = repo_root_from_script()
    experiment_root = repo_root / "qwen_cli_rerun_parallel" / "report_ablation"
    old_outputs_root = experiment_root / "outputs" / DATASET
    outputs_root = experiment_root / "extended_outputs" / DATASET
    runtimes_root = experiment_root / "extended_runtime" / DATASET
    logs_dir = experiment_root / "extended_logs"
    plot_dir = experiment_root / "extended_plots"
    judge_dir = experiment_root / "extended_group_judge"
    baseline_output = repo_root / "qwen_cli_rerun_parallel" / "qwen_cli_analysis_results" / DATASET
    baseline_runtime = repo_root / "qwen_cli_rerun_parallel" / "runtime" / DATASET
    dotenv_values = load_dotenv_values(repo_root / ".env")
    summary_json = experiment_root / "extended_summary.json"
    summary_csv = experiment_root / "extended_summary.csv"
    prep_json = experiment_root / "extended_preparation.json"

    total_evidence = baseline_total_evidence(baseline_output)
    variants = build_extended_variants(args.experiments, total_evidence)
    print(f"Baseline report-visible evidence total: {total_evidence}")
    print("Extended variants:", ", ".join(variant.name for variant in variants))

    if args.refresh_existing or args.score_existing:
        summary_rows = rebuild_extended_records_from_existing(
            variants=variants,
            old_outputs_root=old_outputs_root,
            outputs_root=outputs_root,
            dotenv_values=dotenv_values,
        )
        if args.score_existing:
            summary_rows = score_extended_groups(
                records=summary_rows,
                experiments=args.experiments,
                judge_dir=judge_dir,
                dotenv_values=dotenv_values,
                force=args.force_score,
                max_chars_per_report=args.max_chars_per_report,
            )
        write_records_json_csv(summary_rows, summary_json, summary_csv)
        plot_extended_results(summary_rows, plot_dir)
        return 0

    prep_records: list[dict[str, Any]] = load_records(prep_json)
    summary_rows: list[dict[str, Any]] = load_records(summary_json)
    runnable: list[tuple[VariantConfig, Path, Path]] = []

    for variant in variants:
        if variant.reuse_from_variant:
            source_output = old_outputs_root / variant.reuse_from_variant
            metrics = extract_metrics(
                variant,
                source_output,
                subprocess.CompletedProcess([], 0),
                dotenv_values=dotenv_values,
            )
            metrics["stdout_log"] = f"logs/{variant.reuse_from_variant}.stdout.log"
            metrics["stderr_log"] = f"logs/{variant.reuse_from_variant}.stderr.log"
            summary_rows = merge_variant_record(
                summary_rows,
                annotate_extended_metrics(
                    metrics,
                    variant,
                    source_variant=variant.reuse_from_variant,
                ),
            )
            prep_records = merge_variant_record(
                prep_records,
                {
                    "variant": variant.name,
                    "source_variant": variant.reuse_from_variant,
                    "experiment_group": variant.experiment_group,
                    "reuse": True,
                    "output_dir": str(source_output),
                    "prepared_at": datetime.utcnow().isoformat() + "Z",
                },
            )
            continue

        variant_output = outputs_root / variant.name
        variant_runtime = runtimes_root / variant.name
        print(f"=== Preparing {variant.name} ===")
        prep = prepare_variant(
            repo_root=repo_root,
            baseline_output=baseline_output,
            baseline_runtime=baseline_runtime,
            variant_output=variant_output,
            variant_runtime=variant_runtime,
            variant=variant,
        )
        prep.update(
            {
                "experiment_group": variant.experiment_group,
                "env_overrides": dict(variant.env_overrides),
                "output_dir": str(variant_output),
                "runtime_dir": str(variant_runtime),
                "prepared_at": datetime.utcnow().isoformat() + "Z",
            }
        )
        prep_records = merge_variant_record(prep_records, prep)
        print(
            "eligible_before={eligible_before} eligible_after={eligible_after} "
            "paper_before={paper_or_deep_before} paper_after={paper_or_deep_after} "
            "deleted={deleted_count}".format(**prep)
        )
        runnable.append((variant, variant_output, variant_runtime))

    prep_json.write_text(json.dumps(prep_records, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.prepare_only:
        write_records_json_csv(summary_rows, summary_json, summary_csv)
        return 0

    failures: list[str] = []
    max_workers = max(1, int(args.max_workers or 1))
    print(f"Running {len(runnable)} new variants with max_workers={max_workers}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                run_extended_variant_job,
                repo_root=repo_root,
                variant=variant,
                variant_output=variant_output,
                variant_runtime=variant_runtime,
                logs_dir=logs_dir,
                dotenv_values=dotenv_values,
            ): variant
            for variant, variant_output, variant_runtime in runnable
        }
        for future in concurrent.futures.as_completed(future_map):
            variant = future_map[future]
            try:
                metrics = future.result()
            except Exception as exc:
                failures.append(variant.name)
                metrics = annotate_extended_metrics(
                    {
                        "variant": variant.name,
                        "returncode": 1,
                        "status": "exception",
                        "errors": str(exc),
                        "qwen_model": os.getenv("QWEN_MODEL") or dotenv_values.get("QWEN_MODEL"),
                    },
                    variant,
                )
            summary_rows = merge_variant_record(summary_rows, metrics)
            display_metrics = {
                "variant": metrics.get("variant"),
                "returncode": metrics.get("returncode"),
                "status": metrics.get("status"),
                "flow_phase": metrics.get("flow_phase"),
                "outline_total_evidence": metrics.get("outline_total_evidence"),
                "judge_global_overall_score": metrics.get("judge_global_overall_score"),
            }
            print(
                "variant={variant} returncode={returncode} status={status} "
                "flow_phase={flow_phase} outline_total={outline_total_evidence} "
                "score={judge_global_overall_score}".format(**display_metrics)
            )
            if metrics.get("returncode") != 0:
                failures.append(variant.name)
            write_records_json_csv(summary_rows, summary_json, summary_csv)

    write_records_json_csv(summary_rows, summary_json, summary_csv)
    plot_extended_results(summary_rows, plot_dir)
    if failures:
        print(f"Failed variants: {', '.join(sorted(set(failures)))}", file=sys.stderr)
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run report-only ablations for reactome_enrichment_b."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["all"],
        help="Variant names to run, or all. Choices: evidence_100 evidence_50 evidence_25 evidence_0 no_paper_research",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Copy/delete evidence stores and write preparation manifests without running report-only.",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Run dense evidence and repair ablation experiments with parallel workers.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        help="Extended experiment groups: evidence_dense repair_dense or all.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Maximum parallel report-only subprocesses for --extended.",
    )
    parser.add_argument(
        "--refresh-existing",
        action="store_true",
        help="For --extended, rebuild summary/plots from existing outputs without rerunning reports.",
    )
    parser.add_argument(
        "--score-existing",
        action="store_true",
        help="For --extended, run group-horizontal judging on existing reports, then refresh summary/plots.",
    )
    parser.add_argument(
        "--force-score",
        action="store_true",
        help="Re-run group-horizontal judging even when cached group judge JSON exists.",
    )
    parser.add_argument(
        "--max-chars-per-report",
        type=int,
        default=24000,
        help="Maximum characters per report included in each group-horizontal judge prompt.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.extended:
        return run_extended(args)
    repo_root = repo_root_from_script()
    experiment_root = repo_root / "qwen_cli_rerun_parallel" / "report_ablation"
    outputs_root = experiment_root / "outputs" / DATASET
    runtimes_root = experiment_root / "runtime" / DATASET
    logs_dir = experiment_root / "logs"
    baseline_output = repo_root / "qwen_cli_rerun_parallel" / "qwen_cli_analysis_results" / DATASET
    baseline_runtime = repo_root / "qwen_cli_rerun_parallel" / "runtime" / DATASET
    dotenv_values = load_dotenv_values(repo_root / ".env")
    summary_json = experiment_root / f"{DATASET}_summary.json"
    summary_csv = experiment_root / f"{DATASET}_summary.csv"
    prep_json = experiment_root / f"{DATASET}_preparation.json"

    if not baseline_output.exists():
        raise FileNotFoundError(f"Missing baseline output: {baseline_output}")
    if not baseline_runtime.exists():
        raise FileNotFoundError(f"Missing baseline runtime: {baseline_runtime}")

    total_evidence = baseline_total_evidence(baseline_output)
    variants = build_variants(args.variants, total_evidence)
    print(f"Baseline report-visible evidence total: {total_evidence}")
    print("Variants:", ", ".join(variant.name for variant in variants))

    prep_records: list[dict[str, Any]] = load_records(prep_json)
    summary_rows: list[dict[str, Any]] = load_records(summary_json)
    failures: list[str] = []

    for variant in variants:
        print(f"\n=== Preparing {variant.name} ===")
        variant_output = outputs_root / variant.name
        variant_runtime = runtimes_root / variant.name
        prep = prepare_variant(
            repo_root=repo_root,
            baseline_output=baseline_output,
            baseline_runtime=baseline_runtime,
            variant_output=variant_output,
            variant_runtime=variant_runtime,
            variant=variant,
        )
        prep["output_dir"] = str(variant_output)
        prep["runtime_dir"] = str(variant_runtime)
        prep["prepared_at"] = datetime.utcnow().isoformat() + "Z"
        prep_records = merge_variant_record(prep_records, prep)
        print(
            "eligible_before={eligible_before} eligible_after={eligible_after} "
            "paper_before={paper_or_deep_before} paper_after={paper_or_deep_after} "
            "deleted={deleted_count}".format(**prep)
        )

        if args.prepare_only:
            continue

        print(f"=== Running report-only {variant.name} ===")
        run_result = run_report_only_subprocess(
            repo_root=repo_root,
            variant_name=variant.name,
            output_dir=variant_output,
            runtime_dir=variant_runtime,
            logs_dir=logs_dir,
            paper_research_enabled=variant.paper_research_enabled,
            evidence_cap=variant.evidence_cap,
            dotenv_values=dotenv_values,
            env_overrides=variant.env_overrides,
        )
        metrics = extract_metrics(
            variant,
            variant_output,
            run_result,
            dotenv_values=dotenv_values,
        )
        metrics["preparation"] = {
            key: prep.get(key)
            for key in [
                "eligible_before",
                "eligible_after",
                "paper_or_deep_before",
                "paper_or_deep_after",
                "deleted_count",
            ]
        }
        summary_rows = merge_variant_record(summary_rows, metrics)
        print(
            "returncode={returncode} status={status} flow_phase={flow_phase} "
            "outline_total={outline_total_evidence}".format(**metrics)
        )
        if run_result.returncode != 0:
            failures.append(variant.name)

        write_summary(summary_rows, summary_json, summary_csv)
        prep_json.write_text(
            json.dumps(prep_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    prep_json.write_text(
        json.dumps(prep_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not args.prepare_only:
        write_summary(summary_rows, summary_json, summary_csv)

    if failures:
        print(f"Failed variants: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
