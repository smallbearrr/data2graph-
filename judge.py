from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import matplotlib
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageOps

try:
    from generate_comparison_plots import (
        DATASET_DESCRIPTIONS,
        DATASET_LABELS,
        DATASET_ORDER,
        METHOD_LABELS,
        METHOD_ORDER,
        COMPARE_ROOT,
        OUTPUT_DIR as OBJECTIVE_OUTPUT_DIR,
        ROOT,
        display_path,
        find_figure_paths,
        find_report_path,
        node_sort_key,
        prepare_dataset_roots,
        read_text,
    )
except ModuleNotFoundError:
    ROOT = Path(__file__).resolve().parent
    COMPARE_ROOT = ROOT
    OBJECTIVE_OUTPUT_DIR = ROOT / "comparison_outputs"
    DATASET_ORDER = [
        "01_deeppl",
        "02_rbp",
        "05_nature_nc",
        "clinvar_gene_a",
        "clinvar_gene_b",
        "geo_bulkrna_a",
        "geo_bulkrna_b",
        "gwas_trait_a",
        "gwas_trait_b",
        "reactome_enrichment_a",
        "reactome_enrichment_b",
    ]
    DATASET_LABELS = {dataset: dataset.replace("_", " ") for dataset in DATASET_ORDER}
    DATASET_DESCRIPTIONS = {dataset: "Scientific data-analysis benchmark task." for dataset in DATASET_ORDER}
    METHOD_ORDER = ["qwen_agent"]
    METHOD_LABELS = {"qwen_agent": "Qwen Agent"}

    def display_path(path: Path | str | None) -> str:
        if not path:
            return ""
        try:
            return str(Path(path).resolve().relative_to(ROOT))
        except Exception:
            return str(path)

    def read_text(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")

    def node_sort_key(path: Path) -> tuple[int, str]:
        match = re.search(r"node_(\d+)", path.name)
        return (int(match.group(1)) if match else 10**9, path.name)

    def find_report_path(dataset_root: Path) -> Path | None:
        candidates = [
            dataset_root / "report.md",
            dataset_root / "report" / "report.md",
            dataset_root / "analysis_report.md",
        ]
        candidates.extend(sorted(dataset_root.glob("analysis_report*.md")))
        return next((path for path in candidates if path.exists()), None)

    def find_figure_paths(method: str, dataset_root: Path) -> list[Path]:
        ignored_parts = {
            "debug",
            ".mpl",
            ".ipynb_checkpoints",
            "visual_audit_repair_history",
            "evidence",
            "__pycache__",
        }
        paths = []
        for path in sorted(dataset_root.glob("**/*.png")):
            if any(part in ignored_parts for part in path.parts):
                continue
            paths.append(path)
        return paths

    def prepare_dataset_roots() -> dict[str, dict[str, Path]]:
        raise RuntimeError("Comparison dataset-root discovery is unavailable without generate_comparison_plots.py.")

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT_DIR = COMPARE_ROOT / "llm_comparison_outputs"
RAW_DIR = OUTPUT_DIR / "raw_judgments"
MONTAGE_DIR = OUTPUT_DIR / "montages"
CACHE_VERSION = 2
FIGURE_CACHE_VERSION = 3

COMPARISON_METHOD_ORDER = ["ours", "opencode", "qwencoder", "codex"]
COMPARISON_METHOD_LABELS = {
    "ours": "Ours",
    "opencode": "OpenCode",
    "qwencoder": "QwenCoder",
    "codex": "Codex",
}
COMPARISON_DATASET_ORDER = [
    "02_rbp",
    "05_nature_nc",
    "geo_bulkrna_a",
    "geo_bulkrna_b",
    "reactome_enrichment_b",
]
COMPARISON_DATASET_LABELS = {
    "02_rbp": "RBP",
    "05_nature_nc": "Nature NC",
    "geo_bulkrna_a": "GEO Bulk RNA A",
    "geo_bulkrna_b": "GEO Bulk RNA B",
    "reactome_enrichment_b": "Reactome B",
}
COMPARISON_DATASET_DESCRIPTIONS = {
    "02_rbp": "RBP prediction study covering threshold performance, terminal ablation, feature-family importance, and reproducibility discussion.",
    "05_nature_nc": "Sequencing-platform comparison study for viral genome recovery, host-range clustering, and mobile genetic element analysis.",
    "geo_bulkrna_a": "Bulk RNA-seq differential expression and biological interpretation task.",
    "geo_bulkrna_b": "Bulk RNA-seq differential expression and condition-comparison task.",
    "reactome_enrichment_b": "Reactome pathway enrichment interpretation and pathway-cluster comparison.",
}

REPORT_DIMENSIONS = [
    "scientific_grounding",
    "coverage_completeness",
    "comparative_insight",
    "structural_coherence",
    "quantitative_specificity",
    "reference_discipline",
    "overall",
]
REPORT_DIMENSION_LABELS = {
    "scientific_grounding": "Scientific Grounding",
    "coverage_completeness": "Coverage & Completeness",
    "comparative_insight": "Comparative Insight",
    "structural_coherence": "Structural Coherence",
    "quantitative_specificity": "Quantitative Specificity",
    "reference_discipline": "Reference Discipline",
    "overall": "Overall",
}
FIGURE_DIMENSIONS = [
    "analysis_coverage",
    "claim_support",
    "non_redundancy",
    "chart_appropriateness",
    "interpretability",
    "visual_polish",
    "overall",
]
FIGURE_DIMENSION_LABELS = {
    "analysis_coverage": "Analysis Coverage",
    "claim_support": "Claim Support",
    "non_redundancy": "Non-Redundancy",
    "chart_appropriateness": "Chart Appropriateness",
    "interpretability": "Interpretability",
    "visual_polish": "Visual Polish",
    "overall": "Overall",
}
EVIDENCE_DIMENSIONS = [
    "coverage_completeness",
    "local_grounding_strength",
    "source_balance",
    "distribution_balance",
    "reuse_efficiency",
    "citation_discipline",
    "overall",
]
EVIDENCE_DIMENSION_LABELS = {
    "coverage_completeness": "Coverage Completeness",
    "local_grounding_strength": "Local Grounding Strength",
    "source_balance": "Source Balance",
    "distribution_balance": "Distribution Balance",
    "reuse_efficiency": "Reuse Efficiency",
    "citation_discipline": "Citation Discipline",
    "overall": "Overall",
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MONTAGE_DIR.mkdir(parents=True, exist_ok=True)
    OBJECTIVE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_environment() -> Path | None:
    for directory in (ROOT, *ROOT.parents):
        env_path = directory / ".env"
        if env_path.exists():
            load_dotenv(env_path)
            return env_path
    load_dotenv()
    return None


def comparison_dataset_order(requested_datasets: list[str] | None = None) -> list[str]:
    if requested_datasets:
        return list(dict.fromkeys(requested_datasets))
    return list(COMPARISON_DATASET_ORDER)


def prepare_comparison_root_dataset_roots(
    comparison_root: Path,
    requested_datasets: list[str] | None = None,
) -> dict[str, dict[str, Path]]:
    comparison_root = comparison_root.resolve()
    datasets = comparison_dataset_order(requested_datasets)
    dataset_roots: dict[str, dict[str, Path]] = {}
    missing: list[str] = []

    for dataset_key in datasets:
        method_roots: dict[str, Path] = {}
        for method in COMPARISON_METHOD_ORDER:
            method_root = comparison_root / dataset_key / method
            if not method_root.is_dir():
                missing.append(str(method_root))
                continue
            method_roots[method] = method_root
        dataset_roots[dataset_key] = method_roots

    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing comparison result directories:\n{formatted}")

    return dataset_roots


def configure_comparison_root_mode(comparison_root: Path, requested_datasets: list[str] | None = None) -> None:
    global COMPARE_ROOT, OBJECTIVE_OUTPUT_DIR, OUTPUT_DIR, RAW_DIR, MONTAGE_DIR
    global DATASET_ORDER, DATASET_LABELS, DATASET_DESCRIPTIONS, METHOD_ORDER, METHOD_LABELS

    COMPARE_ROOT = comparison_root.resolve()
    OBJECTIVE_OUTPUT_DIR = COMPARE_ROOT / "comparison_outputs"
    OUTPUT_DIR = COMPARE_ROOT / "llm_comparison_outputs"
    RAW_DIR = OUTPUT_DIR / "raw_judgments"
    MONTAGE_DIR = OUTPUT_DIR / "montages"

    DATASET_ORDER = comparison_dataset_order(requested_datasets)
    DATASET_LABELS = {
        dataset: COMPARISON_DATASET_LABELS.get(dataset, dataset.replace("_", " ").title())
        for dataset in DATASET_ORDER
    }
    DATASET_DESCRIPTIONS = {
        dataset: COMPARISON_DATASET_DESCRIPTIONS.get(dataset, "Scientific data-analysis benchmark task.")
        for dataset in DATASET_ORDER
    }
    METHOD_ORDER = list(COMPARISON_METHOD_ORDER)
    METHOD_LABELS = dict(COMPARISON_METHOD_LABELS)


def find_report_path(dataset_root: Path) -> Path | None:
    candidates = [
        dataset_root / "report.md",
        dataset_root / "REPORT.md",
        dataset_root / "report" / "report.md",
        dataset_root / "analysis_report.md",
    ]
    candidates.extend(sorted(dataset_root.glob("analysis_report*.md")))
    for candidate in candidates:
        if candidate.exists():
            return candidate

    for candidate in sorted(dataset_root.glob("*.md")):
        if "report" in candidate.name.lower():
            return candidate
    return None


def find_figure_paths(method: str, dataset_root: Path) -> list[Path]:
    ignored_parts = {
        "debug",
        ".mpl",
        ".ipynb_checkpoints",
        "visual_audit_repair_history",
        "evidence",
        "__pycache__",
    }
    if method == "ours":
        figure_root = dataset_root / "results"
        if figure_root.is_dir():
            figure_paths = sorted(
                path for path in figure_root.glob("*.png") if not any(part in ignored_parts for part in path.parts)
            )
            if figure_paths:
                return figure_paths

    direct_paths = sorted(path for path in dataset_root.glob("*.png") if not any(part in ignored_parts for part in path.parts))
    if direct_paths or method != "ours":
        return direct_paths

    return sorted(
        path
        for path in dataset_root.glob("**/*.png")
        if not any(part in ignored_parts for part in path.parts)
    )


def resolve_judge_model_config(args: argparse.Namespace) -> dict[str, str]:
    qwen_api_key = args.api_key or os.environ.get("QWEN_API_KEY", "")
    qwen_api_url = args.api_url or os.environ.get("QWEN_API_URL", "")
    qwen_model = args.text_model or os.environ.get("QWEN_MODEL", "")
    vision_key = args.vision_key or os.environ.get("VISION_KEY") or qwen_api_key
    vision_url = args.vision_url or os.environ.get("VISION_URL") or qwen_api_url
    vision_model = args.vision_model or os.environ.get("VISION_MODEL", "")
    return {
        "qwen_api_key": qwen_api_key,
        "qwen_api_url": qwen_api_url,
        "qwen_model": qwen_model,
        "vision_key": vision_key,
        "vision_url": vision_url,
        "vision_model": vision_model,
    }


def clean_text(text: str) -> str:
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    text = text.replace("鈥�", '"').replace("鈥攏", "-").replace("鈥攁", "-")
    text = text.replace("鈥攊", "-").replace("鈥攕", "-").replace("鈥攑", "-")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def maybe_truncate(text: str, limit: int = 12000) -> str:
    if len(text) <= limit:
        return text
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.25) :]
    return f"{head}\n\n[TRUNCATED FOR JUDGING]\n\n{tail}"


def derive_base_url(url: str) -> str:
    if not url:
        return ""
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def build_client(api_key: str, url: str) -> OpenAI:
    base_url = derive_base_url(url)
    return OpenAI(api_key=api_key, base_url=base_url)


def extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model response.")
    return json.loads(match.group(0))


def report_payload_for_method(method: str, dataset_key: str, dataset_root: Path) -> dict[str, Any]:
    report_path = find_report_path(dataset_root)
    figure_paths = find_figure_paths(method, dataset_root)
    payload = {
        "method": method,
        "method_label": METHOD_LABELS[method],
        "dataset": dataset_key,
        "dataset_label": DATASET_LABELS[dataset_key],
        "report_present": bool(report_path),
        "report_path": display_path(report_path),
        "figure_files": [path.name for path in figure_paths],
    }
    if report_path:
        report_text = clean_text(read_text(report_path))
        payload["report_text"] = report_text
        payload["report_char_count"] = len(report_text)
    else:
        payload["report_text"] = ""
        payload["report_char_count"] = 0
    return payload


def figure_report_context(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    context = []
    for payload in payloads:
        context.append(
            {
                "method": payload["method"],
                "method_label": payload["method_label"],
                "report_present": payload["report_present"],
                "report_path": payload["report_path"],
                "figure_files": payload["figure_files"],
                "report_excerpt": maybe_truncate(str(payload.get("report_text", "")), limit=7000),
            }
        )
    return context


def normalize_score_dict(scores: dict[str, Any], dimensions: list[str]) -> dict[str, float]:
    normalized = {}
    for dimension in dimensions:
        value = float(scores.get(dimension, 0.0))
        normalized[dimension] = max(0.0, min(100.0, value))
    return normalized


def zero_score_dict(dimensions: list[str]) -> dict[str, float]:
    return {dimension: 0.0 for dimension in dimensions}


def call_text_model_json(client: OpenAI, model: str, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=2200,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = response.choices[0].message.content or ""
    return extract_json_block(text), text


def encode_image(path: Path) -> str:
    image_bytes = path.read_bytes()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def call_vision_model_json(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_text: str,
    image_paths: list[Path],
) -> tuple[dict[str, Any], str]:
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for image_path in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image(image_path)},
            }
        )
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=2200,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    text = response.choices[0].message.content or ""
    return extract_json_block(text), text


def make_montage(dataset_key: str, method: str, figure_paths: list[Path]) -> Path:
    canvas_w = 1800
    padding = 24
    header_h = 80
    tile_w = (canvas_w - padding * 3) // 2
    thumb_h = 360

    images = []
    for figure_path in figure_paths:
        with Image.open(figure_path) as source:
            image = source.convert("RGB")
            thumb = ImageOps.contain(image, (tile_w, thumb_h))
        tile = Image.new("RGB", (tile_w, thumb_h + 56), "white")
        tile.paste(thumb, ((tile_w - thumb.width) // 2, 0))
        draw = ImageDraw.Draw(tile)
        draw.text((12, thumb_h + 14), figure_path.name, fill="#111111")
        images.append(tile)

    if not images:
        tile = Image.new("RGB", (tile_w, thumb_h + 56), "white")
        draw = ImageDraw.Draw(tile)
        draw.text((24, 24), "No figures available", fill="#111111")
        images = [tile]

    cols = 2
    rows = math.ceil(len(images) / cols)
    canvas_h = header_h + padding + rows * (thumb_h + 56 + padding)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#F6F4EF")
    draw = ImageDraw.Draw(canvas)
    title = f"{DATASET_LABELS[dataset_key]} | {METHOD_LABELS[method]} figure set"
    draw.text((padding, 22), title, fill="#111111")

    for index, tile in enumerate(images):
        row = index // cols
        col = index % cols
        x = padding + col * (tile_w + padding)
        y = header_h + row * (tile.height + padding)
        canvas.paste(tile, (x, y))

    montage_path = MONTAGE_DIR / f"{dataset_key}_{method}_montage.png"
    canvas.save(montage_path)
    return montage_path


def compute_evidence_stats(dataset_key: str, dataset_root: Path) -> dict[str, Any]:
    node_dirs = sorted([path for path in dataset_root.glob("node_*") if path.is_dir()], key=node_sort_key)
    final_node_path = node_dirs[-1] / "node_output.json"
    node_payload = json.loads(read_text(final_node_path))
    report_flow = node_payload["execution_profile"]["backend_trace"]["report_flow"]

    judge_summary_path = dataset_root / "report" / "report_judge_summary.json"
    judge_payload = json.loads(read_text(judge_summary_path))

    chapter_outputs = report_flow["chapter_outputs"]
    chapter_totals = [int(chapter["evidence_count"]) for chapter in chapter_outputs]
    local_slots = [int(chapter["local_evidence_count"]) for chapter in chapter_outputs]
    paper_slots = [int(chapter["paper_evidence_count"]) for chapter in chapter_outputs]

    total_slots = sum(chapter_totals)
    unique_cards = int(report_flow["outline_payload"]["total_evidence"])
    local_total = sum(local_slots)
    paper_total = sum(paper_slots)

    citation_totals = judge_payload["citation_totals"]
    core_total = int(citation_totals["core_total"])
    core_cited = int(citation_totals["core_cited"])

    return {
        "dataset": dataset_key,
        "dataset_label": DATASET_LABELS[dataset_key],
        "task_description": DATASET_DESCRIPTIONS[dataset_key],
        "node_path": display_path(final_node_path),
        "chapter_count": len(chapter_outputs),
        "unique_evidence_cards": unique_cards,
        "covered_evidence_cards": int(report_flow["outline_payload"]["covered_evidence"]),
        "coverage_rate": float(report_flow["outline_payload"]["coverage_rate"]),
        "total_evidence_slots": total_slots,
        "local_evidence_slots": local_total,
        "paper_evidence_slots": paper_total,
        "local_share": (100.0 * local_total / total_slots) if total_slots else 0.0,
        "paper_share": (100.0 * paper_total / total_slots) if total_slots else 0.0,
        "reuse_factor": (total_slots / unique_cards) if unique_cards else 0.0,
        "evidence_per_chapter_mean": mean(chapter_totals) if chapter_totals else 0.0,
        "evidence_per_chapter_std": pstdev(chapter_totals) if len(chapter_totals) > 1 else 0.0,
        "chapter_evidence_totals": chapter_totals,
        "chapter_local_slots": local_slots,
        "chapter_paper_slots": paper_slots,
        "core_citation_rate": (100.0 * core_cited / core_total) if core_total else 0.0,
        "citation_violations": int(citation_totals["total_violations"]),
        "document_passed": bool(judge_payload.get("document_passed", False)),
        "document_passed_layered": bool(judge_payload.get("document_passed_layered", False)),
    }


def judge_reports(
    client: OpenAI,
    model: str,
    dataset_key: str,
    payloads: list[dict[str, Any]],
) -> dict[str, Any]:
    system_prompt = (
        "You are a strict reviewer of scientific analysis reports. "
        "Evaluate only the supplied content. Do not use outside knowledge, and do not invent evidence. "
        "Return only valid JSON."
    )
    user_prompt = f"""
Dataset: {DATASET_LABELS[dataset_key]}
Dataset focus: {DATASET_DESCRIPTIONS[dataset_key]}

Score each method on a 0-100 scale using this rubric:
- scientific_grounding: claims stay close to observable results and avoid overreach.
- coverage_completeness: the report covers the major analytical scope and expected report components.
- comparative_insight: it interprets differences, trade-offs, or mechanisms instead of only restating numbers.
- structural_coherence: organization, flow, headings, readability, and narrative discipline.
- quantitative_specificity: concrete numbers, direct comparisons, and useful precision.
- reference_discipline: figures, tables, citations, or evidence cues are integrated responsibly.
- overall: holistic report quality for an analysis-comparison setting.

Scoring rules:
- Missing report files should receive 0 for every dimension.
- Be conservative and use the full scale.
- Judge the text that is actually provided, not the underlying science beyond the text.
- Do not penalize references solely because they are dated 2026 when they include a DOI, arXiv identifier, or URL; penalize references only when they are malformed, unverifiable from the supplied text, uncited, or domain-mismatched.

Return JSON with this schema:
{{
  "dataset": "{dataset_key}",
  "methods": {{
    "ours": {{"scores": {{"scientific_grounding": 0, "coverage_completeness": 0, "comparative_insight": 0, "structural_coherence": 0, "quantitative_specificity": 0, "reference_discipline": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}},
    "opencode": {{"scores": {{"scientific_grounding": 0, "coverage_completeness": 0, "comparative_insight": 0, "structural_coherence": 0, "quantitative_specificity": 0, "reference_discipline": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}},
    "qwencoder": {{"scores": {{"scientific_grounding": 0, "coverage_completeness": 0, "comparative_insight": 0, "structural_coherence": 0, "quantitative_specificity": 0, "reference_discipline": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}},
    "codex": {{"scores": {{"scientific_grounding": 0, "coverage_completeness": 0, "comparative_insight": 0, "structural_coherence": 0, "quantitative_specificity": 0, "reference_discipline": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}}
  }}
}}

Method payloads:
{json.dumps(payloads, indent=2, ensure_ascii=False)}
""".strip()
    parsed, raw_text = call_text_model_json(client, model, system_prompt, user_prompt)
    result = {"dataset": dataset_key, "raw_response_text": raw_text, "parsed": parsed}
    return normalize_report_judgment(result, payloads)


def judge_reports_for_methods(
    client: OpenAI,
    model: str,
    dataset_key: str,
    payloads: list[dict[str, Any]],
    methods_to_score: list[str],
) -> dict[str, Any]:
    method_schemas = {
        method: {
            "scores": {
                "scientific_grounding": 0,
                "coverage_completeness": 0,
                "comparative_insight": 0,
                "structural_coherence": 0,
                "quantitative_specificity": 0,
                "reference_discipline": 0,
                "overall": 0,
            },
            "strengths": ["..."],
            "weaknesses": ["..."],
            "confidence": 0.0,
        }
        for method in methods_to_score
    }
    method_labels = ", ".join(METHOD_LABELS[method] for method in methods_to_score)
    system_prompt = (
        "You are a strict reviewer of scientific analysis reports. "
        "Evaluate only the supplied content. Do not use outside knowledge, and do not invent evidence. "
        "Return only valid JSON."
    )
    user_prompt = f"""
Dataset: {DATASET_LABELS[dataset_key]}
Dataset focus: {DATASET_DESCRIPTIONS[dataset_key]}

Score only these methods: {method_labels}.
Use the other supplied method payloads only as comparison context. Do not re-score or return other methods.

Score each requested method on a 0-100 scale using this rubric:
- scientific_grounding: claims stay close to observable results and avoid overreach.
- coverage_completeness: the report covers the major analytical scope and expected report components.
- comparative_insight: it interprets differences, trade-offs, or mechanisms instead of only restating numbers.
- structural_coherence: organization, flow, headings, readability, and narrative discipline.
- quantitative_specificity: concrete numbers, direct comparisons, and useful precision.
- reference_discipline: figures, tables, citations, or evidence cues are integrated responsibly.
- overall: holistic report quality for an analysis-comparison setting.

Scoring rules:
- Missing report files should receive 0 for every dimension.
- Be conservative and use the full scale.
- Judge the text that is actually provided, not the underlying science beyond the text.
- Do not penalize references solely because they are dated 2026 when they include a DOI, arXiv identifier, or URL; penalize references only when they are malformed, unverifiable from the supplied text, uncited, or domain-mismatched.
- Return exactly the requested methods in the JSON.

Return JSON with this schema:
{{
  "dataset": "{dataset_key}",
  "methods": {json.dumps(method_schemas, ensure_ascii=False)}
}}

Method payloads:
{json.dumps(payloads, indent=2, ensure_ascii=False)}
""".strip()
    parsed, raw_text = call_text_model_json(client, model, system_prompt, user_prompt)
    result = {"dataset": dataset_key, "raw_response_text": raw_text, "parsed": parsed}
    return normalize_report_judgment_for_methods(result, payloads, methods_to_score)


def normalize_report_judgment(judgment: dict[str, Any], payloads: list[dict[str, Any]]) -> dict[str, Any]:
    parsed = judgment.setdefault("parsed", {})
    methods = parsed.setdefault("methods", {})
    payload_by_method = {payload["method"]: payload for payload in payloads}
    for method in METHOD_ORDER:
        entry = methods.setdefault(method, {"strengths": [], "weaknesses": [], "confidence": 0.0})
        if not payload_by_method[method]["report_present"]:
            entry["scores"] = zero_score_dict(REPORT_DIMENSIONS)
            entry["weaknesses"] = ["Missing report file."]
        else:
            entry["scores"] = normalize_score_dict(entry.get("scores", {}), REPORT_DIMENSIONS)
        entry.setdefault("strengths", [])
        entry.setdefault("weaknesses", [])
        entry.setdefault("confidence", 0.0)
    return judgment


def normalize_report_judgment_for_methods(
    judgment: dict[str, Any],
    payloads: list[dict[str, Any]],
    methods_to_score: list[str],
) -> dict[str, Any]:
    parsed = judgment.setdefault("parsed", {})
    methods = parsed.setdefault("methods", {})
    payload_by_method = {payload["method"]: payload for payload in payloads}
    for method in methods_to_score:
        entry = methods.setdefault(method, {"strengths": [], "weaknesses": [], "confidence": 0.0})
        if not payload_by_method[method]["report_present"]:
            entry["scores"] = zero_score_dict(REPORT_DIMENSIONS)
            entry["weaknesses"] = ["Missing report file."]
        else:
            entry["scores"] = normalize_score_dict(entry.get("scores", {}), REPORT_DIMENSIONS)
        entry.setdefault("strengths", [])
        entry.setdefault("weaknesses", [])
        entry.setdefault("confidence", 0.0)
    return judgment


def judge_figures(
    client: OpenAI,
    model: str,
    dataset_key: str,
    report_payloads: list[dict[str, Any]],
    montage_paths: dict[str, Path],
    figure_counts: dict[str, int],
) -> dict[str, Any]:
    system_prompt = (
        "You are a strict reviewer of scientific report figures. "
        "Judge whether each figure set works for a scientific analysis report. "
        "Use both the report excerpts and the montage images. "
        "Return only valid JSON."
    )
    user_text = f"""
Dataset: {DATASET_LABELS[dataset_key]}
Dataset focus: {DATASET_DESCRIPTIONS[dataset_key]}

You will receive four montage images in this order:
1. Ours
2. OpenCode
3. QwenCoder
4. Codex

Figure counts:
- Ours: {figure_counts['ours']}
- OpenCode: {figure_counts['opencode']}
- QwenCoder: {figure_counts['qwencoder']}
- Codex: {figure_counts['codex']}

Score each method on a 0-100 scale using this rubric:
- analysis_coverage: whether the figure set covers the main analysis angles needed for this dataset, such as distributions, comparisons, trends, differences, enrichment, associations, or networks when relevant.
- claim_support: whether the figures directly support the report's key conclusions. If a method has no report, score claim_support as 0.
- non_redundancy: whether figures are complementary rather than duplicated or near-duplicated. Repeated information with different titles should be penalized.
- chart_appropriateness: whether chart types and encodings fit the data and question, such as scatter, box, heatmap, network, ranked bar, or pathway plot when appropriate.
- interpretability: whether individual figures can be read independently, with clear titles, axes, labels, units, legends, groups, and annotations.
- visual_polish: visual attractiveness and professional finish: palette, typography, whitespace, alignment, line weights, layout stability, and report-ready appearance.
- overall: holistic figure-set quality. Prioritize scientific usefulness, then readability and visual polish.

Overall guidance:
- Suggested weighting: claim_support 25%, analysis_coverage 20%, non_redundancy 15%, chart_appropriateness 15%, interpretability 10%, visual_polish 15%.
- If claim_support < 40 or analysis_coverage < 40, overall should usually not exceed 70.
- If non_redundancy < 40, overall should usually not exceed 75.
- PNG count is context only. More figures are not automatically better.

Return JSON with this schema:
{{
  "dataset": "{dataset_key}",
  "methods": {{
    "ours": {{"scores": {{"analysis_coverage": 0, "claim_support": 0, "non_redundancy": 0, "chart_appropriateness": 0, "interpretability": 0, "visual_polish": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}},
    "opencode": {{"scores": {{"analysis_coverage": 0, "claim_support": 0, "non_redundancy": 0, "chart_appropriateness": 0, "interpretability": 0, "visual_polish": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}},
    "qwencoder": {{"scores": {{"analysis_coverage": 0, "claim_support": 0, "non_redundancy": 0, "chart_appropriateness": 0, "interpretability": 0, "visual_polish": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}},
    "codex": {{"scores": {{"analysis_coverage": 0, "claim_support": 0, "non_redundancy": 0, "chart_appropriateness": 0, "interpretability": 0, "visual_polish": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}}
  }}
}}

Report context:
{json.dumps(figure_report_context(report_payloads), indent=2, ensure_ascii=False)}
""".strip()

    ordered_paths = [
        montage_paths["ours"],
        montage_paths["opencode"],
        montage_paths["qwencoder"],
        montage_paths["codex"],
    ]
    parsed, raw_text = call_vision_model_json(client, model, system_prompt, user_text, ordered_paths)
    return normalize_figure_judgment(
        {"dataset": dataset_key, "raw_response_text": raw_text, "parsed": parsed},
        report_payloads,
        figure_counts,
    )


def judge_figures_for_methods(
    client: OpenAI,
    model: str,
    dataset_key: str,
    report_payloads: list[dict[str, Any]],
    montage_paths: dict[str, Path],
    figure_counts: dict[str, int],
    methods_to_score: list[str],
) -> dict[str, Any]:
    method_schemas = {
        method: {
            "scores": {
                "analysis_coverage": 0,
                "claim_support": 0,
                "non_redundancy": 0,
                "chart_appropriateness": 0,
                "interpretability": 0,
                "visual_polish": 0,
                "overall": 0,
            },
            "strengths": ["..."],
            "weaknesses": ["..."],
            "confidence": 0.0,
        }
        for method in methods_to_score
    }
    method_labels = ", ".join(METHOD_LABELS[method] for method in methods_to_score)
    system_prompt = (
        "You are a strict reviewer of scientific report figures. "
        "Judge whether each requested figure set works for a scientific analysis report. "
        "Use both the report excerpts and the montage images. "
        "Return only valid JSON."
    )
    user_text = f"""
Dataset: {DATASET_LABELS[dataset_key]}
Dataset focus: {DATASET_DESCRIPTIONS[dataset_key]}

You will receive four montage images in this order:
1. Ours
2. OpenCode
3. QwenCoder
4. Codex

Score only these methods: {method_labels}.
Use the other supplied montage images and report excerpts only as comparison context. Do not re-score or return other methods.

Figure counts:
- Ours: {figure_counts['ours']}
- OpenCode: {figure_counts['opencode']}
- QwenCoder: {figure_counts['qwencoder']}
- Codex: {figure_counts['codex']}

Score each requested method on a 0-100 scale using this rubric:
- analysis_coverage: whether the figure set covers the main analysis angles needed for this dataset, such as distributions, comparisons, trends, differences, enrichment, associations, or networks when relevant.
- claim_support: whether the figures directly support the report's key conclusions. If a method has no report, score claim_support as 0.
- non_redundancy: whether figures are complementary rather than duplicated or near-duplicated. Repeated information with different titles should be penalized.
- chart_appropriateness: whether chart types and encodings fit the data and question, such as scatter, box, heatmap, network, ranked bar, or pathway plot when appropriate.
- interpretability: whether individual figures can be read independently, with clear titles, axes, labels, units, legends, groups, and annotations.
- visual_polish: visual attractiveness and professional finish: palette, typography, whitespace, alignment, line weights, layout stability, and report-ready appearance.
- overall: holistic figure-set quality. Prioritize scientific usefulness, then readability and visual polish.

Overall guidance:
- Suggested weighting: claim_support 25%, analysis_coverage 20%, non_redundancy 15%, chart_appropriateness 15%, interpretability 10%, visual_polish 15%.
- If claim_support < 40 or analysis_coverage < 40, overall should usually not exceed 70.
- If non_redundancy < 40, overall should usually not exceed 75.
- PNG count is context only. More figures are not automatically better.
- Return exactly the requested methods in the JSON.

Return JSON with this schema:
{{
  "dataset": "{dataset_key}",
  "methods": {json.dumps(method_schemas, ensure_ascii=False)}
}}

Report context:
{json.dumps(figure_report_context(report_payloads), indent=2, ensure_ascii=False)}
""".strip()

    ordered_paths = [
        montage_paths["ours"],
        montage_paths["opencode"],
        montage_paths["qwencoder"],
        montage_paths["codex"],
    ]
    parsed, raw_text = call_vision_model_json(client, model, system_prompt, user_text, ordered_paths)
    return normalize_figure_judgment_for_methods(
        {"dataset": dataset_key, "raw_response_text": raw_text, "parsed": parsed},
        report_payloads,
        figure_counts,
        methods_to_score,
    )


def judge_evidence(client: OpenAI, model: str, evidence_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    system_prompt = (
        "You are a strict evaluator of evidence-consumption strategy in scientific report generation. "
        "Use only the provided structured statistics. Return only valid JSON."
    )
    user_prompt = f"""
We have internal evidence-flow statistics for {len(evidence_payloads)} datasets from the same report-generation system.

Score each dataset on a 0-100 scale using this rubric:
- coverage_completeness: whether the tracked evidence set is fully covered.
- local_grounding_strength: whether local experimental evidence plays a strong primary role.
- source_balance: whether local and paper evidence are mixed in a sensible way for analysis writing.
- distribution_balance: whether evidence use is spread across chapters rather than overly concentrated.
- reuse_efficiency: whether evidence reuse looks purposeful rather than underused or excessively repetitive.
- citation_discipline: whether citation-related signals suggest disciplined evidence usage.
- overall: holistic evidence-consumption quality.

Interpretation guidance:
- 100% coverage is strong but does not guarantee perfect discipline.
- Higher local_share is good when the task is empirical, but some paper support remains healthy.
- Very high evidence concentration in one chapter should reduce distribution_balance.
- Higher citation violations should reduce citation_discipline.
- Reuse_factor should be rewarded when moderate and penalized when it suggests either weak reuse or excessive repetition.

Return JSON with this schema:
{{
  "datasets": {{
    "<dataset_key>": {{"scores": {{"coverage_completeness": 0, "local_grounding_strength": 0, "source_balance": 0, "distribution_balance": 0, "reuse_efficiency": 0, "citation_discipline": 0, "overall": 0}}, "strengths": ["..."], "weaknesses": ["..."], "confidence": 0.0}}
  }}
}}

Evidence payloads:
{json.dumps(evidence_payloads, indent=2, ensure_ascii=False)}
""".strip()
    parsed, raw_text = call_text_model_json(client, model, system_prompt, user_prompt)
    return normalize_evidence_judgment({"raw_response_text": raw_text, "parsed": parsed})


def normalize_evidence_judgment(judgment: dict[str, Any]) -> dict[str, Any]:
    datasets = judgment.setdefault("parsed", {}).setdefault("datasets", {})
    for dataset_key in DATASET_ORDER:
        entry = datasets.setdefault(dataset_key, {"strengths": [], "weaknesses": [], "confidence": 0.0})
        entry["scores"] = normalize_score_dict(entry.get("scores", {}), EVIDENCE_DIMENSIONS)
        entry.setdefault("strengths", [])
        entry.setdefault("weaknesses", [])
        entry.setdefault("confidence", 0.0)
    return judgment


def normalize_method_judgment(judgment: dict[str, Any], dimensions: list[str]) -> dict[str, Any]:
    methods = judgment.setdefault("parsed", {}).setdefault("methods", {})
    for method in METHOD_ORDER:
        entry = methods.setdefault(method, {"strengths": [], "weaknesses": [], "confidence": 0.0})
        entry["scores"] = normalize_score_dict(entry.get("scores", {}), dimensions)
        entry.setdefault("strengths", [])
        entry.setdefault("weaknesses", [])
        entry.setdefault("confidence", 0.0)
    return judgment


def normalize_figure_judgment_for_methods(
    judgment: dict[str, Any],
    report_payloads: list[dict[str, Any]],
    figure_counts: dict[str, int],
    methods_to_score: list[str],
) -> dict[str, Any]:
    report_present = {payload["method"]: bool(payload["report_present"]) for payload in report_payloads}
    methods = judgment.setdefault("parsed", {}).setdefault("methods", {})
    for method in methods_to_score:
        entry = methods.setdefault(method, {"strengths": [], "weaknesses": [], "confidence": 0.0})
        entry["scores"] = normalize_score_dict(entry.get("scores", {}), FIGURE_DIMENSIONS)
        entry.setdefault("strengths", [])
        weaknesses = list(entry.get("weaknesses", []))

        if figure_counts.get(method, 0) == 0:
            entry["scores"] = zero_score_dict(FIGURE_DIMENSIONS)
            weaknesses.append("No figure files available.")
        else:
            scores = entry["scores"]
            if not report_present.get(method, False):
                scores["claim_support"] = 0.0
                weaknesses.append("Missing report file, so claim support cannot be established.")
            if scores["claim_support"] < 40.0 or scores["analysis_coverage"] < 40.0:
                scores["overall"] = min(scores["overall"], 70.0)
            if scores["non_redundancy"] < 40.0:
                scores["overall"] = min(scores["overall"], 75.0)

        entry["weaknesses"] = sorted(set(str(weakness) for weakness in weaknesses))
        entry.setdefault("confidence", 0.0)
    return judgment


def normalize_figure_judgment(
    judgment: dict[str, Any],
    report_payloads: list[dict[str, Any]],
    figure_counts: dict[str, int],
) -> dict[str, Any]:
    report_present = {payload["method"]: bool(payload["report_present"]) for payload in report_payloads}
    methods = judgment.setdefault("parsed", {}).setdefault("methods", {})
    for method in METHOD_ORDER:
        entry = methods.setdefault(method, {"strengths": [], "weaknesses": [], "confidence": 0.0})
        entry["scores"] = normalize_score_dict(entry.get("scores", {}), FIGURE_DIMENSIONS)
        entry.setdefault("strengths", [])
        weaknesses = list(entry.get("weaknesses", []))

        if figure_counts.get(method, 0) == 0:
            entry["scores"] = zero_score_dict(FIGURE_DIMENSIONS)
            weaknesses.append("No figure files available.")
        else:
            scores = entry["scores"]
            if not report_present.get(method, False):
                scores["claim_support"] = 0.0
                weaknesses.append("Missing report file, so claim support cannot be established.")
            if scores["claim_support"] < 40.0 or scores["analysis_coverage"] < 40.0:
                scores["overall"] = min(scores["overall"], 70.0)
            if scores["non_redundancy"] < 40.0:
                scores["overall"] = min(scores["overall"], 75.0)

        entry["weaknesses"] = sorted(set(str(weakness) for weakness in weaknesses))
        entry.setdefault("confidence", 0.0)
    return judgment


def save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_or_run(
    path: Path,
    force: bool,
    producer: Callable[[], dict[str, Any]],
    cache_version: int = CACHE_VERSION,
) -> dict[str, Any]:
    if path.exists() and not force:
        payload = load_json(path)
        if payload.get("cache_version") == cache_version:
            return payload
    payload = producer()
    payload["cache_version"] = cache_version
    save_json(path, payload)
    return payload


def merge_method_refresh(
    base: dict[str, Any],
    refreshed: dict[str, Any],
    methods_to_refresh: list[str],
    cache_version: int,
    refresh_kind: str,
) -> dict[str, Any]:
    base.setdefault("dataset", refreshed.get("dataset"))
    base_methods = base.setdefault("parsed", {}).setdefault("methods", {})
    refreshed_methods = refreshed.get("parsed", {}).get("methods", {})
    for method in methods_to_refresh:
        if method not in refreshed_methods:
            raise RuntimeError(f"Targeted {refresh_kind} refresh did not return method: {method}")
        base_methods[method] = refreshed_methods[method]

    refresh_entry = {
        "kind": refresh_kind,
        "methods": methods_to_refresh,
        "raw_response_text": refreshed.get("raw_response_text", ""),
    }
    base.setdefault("targeted_refreshes", []).append(refresh_entry)
    base["cache_version"] = cache_version
    return base


def load_or_refresh_methods(
    path: Path,
    force_full: bool,
    methods_to_refresh: list[str],
    full_producer: Callable[[], dict[str, Any]],
    refresh_producer: Callable[[], dict[str, Any]],
    cache_version: int,
    refresh_kind: str,
) -> dict[str, Any]:
    if not methods_to_refresh:
        return load_or_run(path, force_full, full_producer, cache_version=cache_version)

    if path.exists():
        base = load_json(path)
        if base.get("cache_version") != cache_version:
            base = full_producer()
            base["cache_version"] = cache_version
    else:
        base = full_producer()
        base["cache_version"] = cache_version

    refreshed = refresh_producer()
    merged = merge_method_refresh(base, refreshed, methods_to_refresh, cache_version, refresh_kind)
    save_json(path, merged)
    return merged


def aggregate_method_scores(judgment_rows: list[dict[str, Any]], dimensions: list[str]) -> dict[str, dict[str, float]]:
    aggregates = {method: {dimension: [] for dimension in dimensions} for method in METHOD_ORDER}
    for row in judgment_rows:
        payload = row["parsed"]["methods"]
        for method in METHOD_ORDER:
            scores = normalize_score_dict(payload[method]["scores"], dimensions)
            for dimension, value in scores.items():
                aggregates[method][dimension].append(value)
    return {
        method: {dimension: float(mean(values)) for dimension, values in dimension_map.items()}
        for method, dimension_map in aggregates.items()
    }


def aggregate_evidence_scores(judgment_payload: dict[str, Any], dimensions: list[str]) -> dict[str, dict[str, float]]:
    dataset_map = judgment_payload["parsed"]["datasets"]
    result = {}
    for dataset_key in DATASET_ORDER:
        result[dataset_key] = normalize_score_dict(dataset_map[dataset_key]["scores"], dimensions)
    return result


def method_judgment_rows(judgments: list[dict[str, Any]], dimensions: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for judgment in judgments:
        dataset_key = str(judgment["dataset"])
        methods = judgment["parsed"]["methods"]
        for method in METHOD_ORDER:
            scores = normalize_score_dict(methods[method]["scores"], dimensions)
            row: dict[str, Any] = {
                "dataset": dataset_key,
                "method": method,
                "method_label": METHOD_LABELS[method],
            }
            row.update(scores)
            rows.append(row)
    return rows


def evidence_judgment_rows(evidence_scores: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_key in DATASET_ORDER:
        row: dict[str, Any] = {
            "dataset": dataset_key,
            "dataset_label": DATASET_LABELS[dataset_key],
        }
        row.update(evidence_scores[dataset_key])
        rows.append(row)
    return rows


def compute_heatmap_limits(matrix: np.ndarray) -> tuple[float, float]:
    values = matrix[np.isfinite(matrix)]
    if values.size == 0:
        return 0.0, 100.0

    data_min = float(values.min())
    data_max = float(values.max())
    data_range = data_max - data_min

    if data_range < 1e-6:
        pad = 5.0
    else:
        pad = max(2.5, data_range * 0.12)

    vmin = max(0.0, math.floor((data_min - pad) / 5.0) * 5.0)
    vmax = min(100.0, math.ceil((data_max + pad) / 5.0) * 5.0)

    if vmax - vmin < 15.0:
        midpoint = (vmin + vmax) / 2.0
        half_span = 7.5
        vmin = max(0.0, math.floor((midpoint - half_span) / 5.0) * 5.0)
        vmax = min(100.0, math.ceil((midpoint + half_span) / 5.0) * 5.0)

    if vmax <= vmin:
        vmax = min(100.0, vmin + 15.0)
    return vmin, vmax


def plot_heatmap(
    score_map: dict[str, dict[str, float]],
    row_keys: list[str],
    row_label_map: dict[str, str],
    dimension_labels: dict[str, str],
    title: str,
    subtitle: str,
    output_name: str,
) -> Path:
    dimensions = list(next(iter(score_map.values())).keys())
    matrix = np.array([[score_map[row_key][dimension] for dimension in dimensions] for row_key in row_keys], dtype=float)
    vmin, vmax = compute_heatmap_limits(matrix)
    midpoint = (vmin + vmax) / 2.0

    height = 5.4 if len(row_keys) <= 4 else 7.2
    fig, ax = plt.subplots(figsize=(12.5, height))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(dimensions)))
    ax.set_xticklabels([dimension_labels[dimension] for dimension in dimensions], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(row_keys)))
    ax.set_yticklabels([row_label_map[row_key] for row_key in row_keys])
    ax.set_title(title, fontsize=14, fontweight="bold", pad=16)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            value = matrix[r, c]
            color = "white" if value >= midpoint else "#111111"
            ax.text(c, r, f"{value:.0f}", ha="center", va="center", color=color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label(f"LLM judge score ({vmin:.0f}-{vmax:.0f} color range)")
    fig.text(0.5, 0.02, subtitle, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    out_path = OUTPUT_DIR / output_name
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_combined_report(summary: dict[str, Any]) -> Path:
    objective_summary_path = OBJECTIVE_OUTPUT_DIR / "comparison_summary.json"
    objective = load_json(objective_summary_path) if objective_summary_path.exists() else {}

    lines = [
        "# Comparison Report",
        "",
        "## Inputs",
        "",
        f"- Datasets: {len(DATASET_ORDER)}",
        "- Methods: Ours, OpenCode, QwenCoder, Codex",
        f"- Objective metrics source: `{display_path(objective_summary_path)}`",
        f"- LLM judge source: `{display_path(OUTPUT_DIR / 'llm_judged_summary.json')}`",
        "",
    ]

    if objective:
        artifact_rows = objective.get("artifact_rows", [])
        report_rows = objective.get("report_rows", [])
        dataset_count = len(DATASET_ORDER)
        lines.extend(
            [
                "## Objective Summary",
                "",
                "| Method | Reports | PDFs | Total PNGs | Avg Words |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method in METHOD_ORDER:
            artifacts = [row for row in artifact_rows if row["method"] == method]
            reports = [row for row in report_rows if row["method"] == method]
            report_count = sum(int(row["report_present"]) for row in artifacts)
            pdf_count = sum(int(row["pdf_present"]) for row in artifacts)
            figure_count = sum(int(row["figure_count"]) for row in artifacts)
            avg_words = mean([float(row["word_count"]) for row in reports]) if reports else 0.0
            lines.append(
                f"| {METHOD_LABELS[method]} | {report_count}/{dataset_count} | {pdf_count}/{dataset_count} | {figure_count} | {avg_words:.0f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## LLM-Judged Quality",
            "",
            "| Method | Report Overall | Figure Overall |",
            "|---|---:|---:|",
        ]
    )
    report_scores = summary["report_scores_by_method"]
    figure_scores = summary["figure_scores_by_method"]
    for method in METHOD_ORDER:
        lines.append(
            f"| {METHOD_LABELS[method]} | {report_scores[method]['overall']:.1f} | {figure_scores[method]['overall']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Vision-LLM Figure Metrics",
            "",
            "Figure quality is judged from report excerpts plus figure montages. PNG count remains an artifact count, not a quality score.",
            "",
            "| Method | " + " | ".join(FIGURE_DIMENSION_LABELS[dimension] for dimension in FIGURE_DIMENSIONS) + " |",
            "|---" + "|---:" * len(FIGURE_DIMENSIONS) + "|",
        ]
    )
    for method in METHOD_ORDER:
        scores = figure_scores[method]
        values = [f"{float(scores[dimension]):.1f}" for dimension in FIGURE_DIMENSIONS]
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(values) + " |")

    evidence_scores = summary.get("evidence_scores_by_dataset")
    if evidence_scores:
        lines.extend(["", "## Evidence Quality For Ours", "", "| Dataset | Evidence Overall |", "|---|---:|"])
        for dataset_key in DATASET_ORDER:
            lines.append(f"| {DATASET_LABELS[dataset_key]} | {evidence_scores[dataset_key]['overall']:.1f} |")

    lines.extend(["", "## Generated Plots", ""])
    for path in objective.get("plots", []):
        lines.append(f"- `{path}`")
    for path in summary["plots"]:
        lines.append(f"- `{path}`")

    report_path = OBJECTIVE_OUTPUT_DIR / "COMPARISON_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def resolve_single_results_root(path: Path) -> Path:
    path = path.resolve()
    nested = path / "qwen_cli_analysis_results"
    if nested.is_dir():
        return nested
    return path


def single_output_root(results_root: Path, requested: str | None = None) -> Path:
    if requested:
        return Path(requested).resolve()
    parent = results_root.parent if results_root.name == "qwen_cli_analysis_results" else results_root
    return parent / "llm_judge_outputs"


def single_run_dirs(output_dir: Path) -> tuple[Path, Path]:
    raw_dir = output_dir / "raw_judgments"
    montage_dir = output_dir / "montages"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    montage_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir, montage_dir


def discover_single_dataset_roots(results_root: Path, requested_datasets: list[str]) -> dict[str, Path]:
    if requested_datasets:
        candidates = requested_datasets
    else:
        ordered = [dataset for dataset in DATASET_ORDER if (results_root / dataset).is_dir()]
        extras = sorted(
            path.name
            for path in results_root.iterdir()
            if path.is_dir() and path.name not in set(ordered)
        )
        candidates = ordered + extras
    return {dataset: results_root / dataset for dataset in candidates if (results_root / dataset).is_dir()}


def single_dataset_description(dataset_key: str, dataset_root: Path) -> str:
    prompt_path = dataset_root / "benchmark_prompt.txt"
    if prompt_path.exists():
        return maybe_truncate(clean_text(read_text(prompt_path)), limit=5000)
    return DATASET_DESCRIPTIONS.get(dataset_key, "Scientific data-analysis benchmark task.")


def single_report_path(dataset_root: Path) -> Path | None:
    candidates = [
        dataset_root / "report.md",
        dataset_root / "report" / "report.md",
        dataset_root / "analysis_report.md",
    ]
    candidates.extend(sorted(dataset_root.glob("analysis_report*.md")))
    return next((path for path in candidates if path.exists()), None)


def single_figure_paths(dataset_root: Path) -> list[Path]:
    ignored_parts = {
        "debug",
        ".mpl",
        ".ipynb_checkpoints",
        "visual_audit_repair_history",
        "evidence",
        "__pycache__",
    }
    paths = []
    for path in sorted(dataset_root.glob("**/*.png")):
        if any(part in ignored_parts for part in path.parts):
            continue
        paths.append(path)
    return paths


def referenced_figure_names(report_text: str) -> list[str]:
    names = []
    for match in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", report_text):
        target = match.group(1).strip().split("#", 1)[0].split("?", 1)[0]
        if target.lower().endswith(".png"):
            names.append(Path(target).name)
    return list(dict.fromkeys(names))


def select_montage_figures(
    report_text: str,
    figure_paths: list[Path],
    max_figures: int,
) -> list[Path]:
    if max_figures <= 0:
        return []
    by_name = {path.name: path for path in figure_paths}
    selected = [by_name[name] for name in referenced_figure_names(report_text) if name in by_name]
    selected_names = {path.name for path in selected}
    for path in figure_paths:
        if len(selected) >= max_figures:
            break
        if path.name not in selected_names:
            selected.append(path)
            selected_names.add(path.name)
    return selected[:max_figures]


def make_single_montage(
    dataset_key: str,
    figure_paths: list[Path],
    montage_dir: Path,
    total_count: int,
) -> Path:
    canvas_w = 1800
    padding = 24
    header_h = 96
    tile_w = (canvas_w - padding * 3) // 2
    thumb_h = 360

    images = []
    for figure_path in figure_paths:
        try:
            with Image.open(figure_path) as source:
                image = source.convert("RGB")
                thumb = ImageOps.contain(image, (tile_w, thumb_h))
        except Exception:
            continue
        tile = Image.new("RGB", (tile_w, thumb_h + 64), "white")
        tile.paste(thumb, ((tile_w - thumb.width) // 2, 0))
        draw = ImageDraw.Draw(tile)
        draw.text((12, thumb_h + 14), figure_path.name[:120], fill="#111111")
        images.append(tile)

    if not images:
        tile = Image.new("RGB", (tile_w, thumb_h + 64), "white")
        draw = ImageDraw.Draw(tile)
        draw.text((24, 24), "No figures available", fill="#111111")
        images = [tile]

    cols = 2
    rows = math.ceil(len(images) / cols)
    canvas_h = header_h + padding + rows * (thumb_h + 64 + padding)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#F6F4EF")
    draw = ImageDraw.Draw(canvas)
    draw.text((padding, 22), f"{DATASET_LABELS.get(dataset_key, dataset_key)} | Qwen run figures", fill="#111111")
    draw.text((padding, 54), f"Showing {len(figure_paths)} selected PNGs from {total_count} final PNG files", fill="#444444")

    for index, tile in enumerate(images):
        row = index // cols
        col = index % cols
        x = padding + col * (tile_w + padding)
        y = header_h + row * (tile.height + padding)
        canvas.paste(tile, (x, y))

    montage_path = montage_dir / f"{dataset_key}_qwen_agent_montage.png"
    canvas.save(montage_path)
    return montage_path


def single_payload(dataset_key: str, dataset_root: Path, max_figures: int, montage_dir: Path) -> dict[str, Any]:
    report_path = single_report_path(dataset_root)
    figure_paths = single_figure_paths(dataset_root)
    report_text = clean_text(read_text(report_path)) if report_path else ""
    selected_figures = select_montage_figures(report_text, figure_paths, max_figures)
    montage_path = make_single_montage(dataset_key, selected_figures, montage_dir, len(figure_paths))
    return {
        "dataset": dataset_key,
        "dataset_label": DATASET_LABELS.get(dataset_key, dataset_key),
        "dataset_description": single_dataset_description(dataset_key, dataset_root),
        "dataset_root": display_path(dataset_root),
        "report_present": bool(report_path),
        "report_path": display_path(report_path),
        "report_text": report_text,
        "report_char_count": len(report_text),
        "figure_count": len(figure_paths),
        "figure_files": [display_path(path) for path in figure_paths],
        "sampled_figure_files": [display_path(path) for path in selected_figures],
        "montage_path": display_path(montage_path),
        "_montage_path": montage_path,
    }


def normalize_single_entry(
    judgment: dict[str, Any],
    dimensions: list[str],
    *,
    zero: bool = False,
    zero_reason: str = "",
) -> dict[str, Any]:
    parsed = judgment.setdefault("parsed", {})
    if zero:
        parsed["scores"] = zero_score_dict(dimensions)
        parsed["weaknesses"] = [zero_reason] if zero_reason else []
    else:
        parsed["scores"] = normalize_score_dict(parsed.get("scores", {}), dimensions)
        parsed.setdefault("weaknesses", [])
    parsed.setdefault("strengths", [])
    parsed.setdefault("confidence", 0.0)
    return judgment


def judge_single_report(client: OpenAI, model: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("report_present"):
        return normalize_single_entry(
            {"dataset": payload["dataset"], "raw_response_text": "", "parsed": {}},
            REPORT_DIMENSIONS,
            zero=True,
            zero_reason="Missing report file.",
        )

    system_prompt = (
        "You are a strict reviewer of scientific analysis reports. "
        "Evaluate only the supplied content. Do not use outside knowledge, and do not invent evidence. "
        "Return only valid JSON."
    )
    user_prompt = f"""
Dataset: {payload['dataset_label']}
Dataset focus:
{payload['dataset_description']}

Score this report on a 0-100 scale using this rubric:
- scientific_grounding: claims stay close to observable results and avoid overreach.
- coverage_completeness: the report covers the major analytical scope and expected report components.
- comparative_insight: it interprets differences, trade-offs, or mechanisms instead of only restating numbers.
- structural_coherence: organization, flow, headings, readability, and narrative discipline.
- quantitative_specificity: concrete numbers, direct comparisons, and useful precision.
- reference_discipline: figures, tables, citations, or evidence cues are integrated responsibly.
- overall: holistic report quality for this scientific analysis task.

Scoring rules:
- Be conservative and use the full scale.
- Judge the text that is actually provided, not the underlying science beyond the text.
- Penalize missing final-report structure, unsupported claims, broken figure references, and vague qualitative statements.
- Do not penalize references solely because they are dated 2026 when they include a DOI, arXiv identifier, or URL; penalize references only when they are malformed, unverifiable from the supplied text, uncited, or domain-mismatched.

Return JSON with this schema:
{{
  "dataset": "{payload['dataset']}",
  "scores": {{"scientific_grounding": 0, "coverage_completeness": 0, "comparative_insight": 0, "structural_coherence": 0, "quantitative_specificity": 0, "reference_discipline": 0, "overall": 0}},
  "strengths": ["..."],
  "weaknesses": ["..."],
  "confidence": 0.0
}}

Report path: {payload['report_path']}
Figure files:
{json.dumps(payload['figure_files'], indent=2, ensure_ascii=False)}

Report text:
{payload['report_text']}
""".strip()
    parsed, raw_text = call_text_model_json(client, model, system_prompt, user_prompt)
    return normalize_single_entry(
        {"dataset": payload["dataset"], "raw_response_text": raw_text, "parsed": parsed},
        REPORT_DIMENSIONS,
    )


def judge_single_figures(client: OpenAI, model: str, payload: dict[str, Any]) -> dict[str, Any]:
    if int(payload.get("figure_count") or 0) <= 0:
        return normalize_single_entry(
            {"dataset": payload["dataset"], "raw_response_text": "", "parsed": {}},
            FIGURE_DIMENSIONS,
            zero=True,
            zero_reason="No figure files available.",
        )

    system_prompt = (
        "You are a strict reviewer of scientific report figures. "
        "Judge whether the figure set works for a scientific analysis report. "
        "Use the report excerpt, file list, and montage image. Return only valid JSON."
    )
    user_text = f"""
Dataset: {payload['dataset_label']}
Dataset focus:
{payload['dataset_description']}

The montage image contains up to {len(payload['sampled_figure_files'])} selected final PNG figures from this run.
Total final PNG files found: {payload['figure_count']}

Score the figure set on a 0-100 scale using this rubric:
- analysis_coverage: whether the figure set covers the main analysis angles needed for this dataset.
- claim_support: whether the figures directly support the report's key conclusions. If the report is missing, score claim_support as 0.
- non_redundancy: whether figures are complementary rather than duplicated or near-duplicated.
- chart_appropriateness: whether chart types and encodings fit the data and question.
- interpretability: whether figures can be read independently, with clear titles, axes, labels, units, legends, groups, and annotations.
- visual_polish: visual attractiveness and professional finish: palette, typography, whitespace, alignment, line weights, layout stability, and report-ready appearance.
- overall: holistic figure-set quality. Prioritize scientific usefulness, then readability and visual polish.

Overall guidance:
- Suggested weighting: claim_support 25%, analysis_coverage 20%, non_redundancy 15%, chart_appropriateness 15%, interpretability 10%, visual_polish 15%.
- If claim_support < 40 or analysis_coverage < 40, overall should usually not exceed 70.
- If non_redundancy < 40, overall should usually not exceed 75.
- PNG count is context only. More figures are not automatically better.
- When many figures exist, judge the sampled montage together with the full file list and report excerpt.

Return JSON with this schema:
{{
  "dataset": "{payload['dataset']}",
  "scores": {{"analysis_coverage": 0, "claim_support": 0, "non_redundancy": 0, "chart_appropriateness": 0, "interpretability": 0, "visual_polish": 0, "overall": 0}},
  "strengths": ["..."],
  "weaknesses": ["..."],
  "confidence": 0.0
}}

Report present: {payload['report_present']}
Report path: {payload['report_path']}
Sampled figure files:
{json.dumps(payload['sampled_figure_files'], indent=2, ensure_ascii=False)}
All final figure files:
{json.dumps(payload['figure_files'], indent=2, ensure_ascii=False)}

Report excerpt:
{maybe_truncate(str(payload.get('report_text', '')), limit=7000)}
""".strip()
    parsed, raw_text = call_vision_model_json(
        client,
        model,
        system_prompt,
        user_text,
        [Path(payload["_montage_path"])],
    )
    judgment = normalize_single_entry(
        {"dataset": payload["dataset"], "raw_response_text": raw_text, "parsed": parsed},
        FIGURE_DIMENSIONS,
    )
    scores = judgment["parsed"]["scores"]
    weaknesses = list(judgment["parsed"].get("weaknesses") or [])
    if not payload.get("report_present"):
        scores["claim_support"] = 0.0
        weaknesses.append("Missing report file, so claim support cannot be established.")
    if scores["claim_support"] < 40.0 or scores["analysis_coverage"] < 40.0:
        scores["overall"] = min(scores["overall"], 70.0)
    if scores["non_redundancy"] < 40.0:
        scores["overall"] = min(scores["overall"], 75.0)
    judgment["parsed"]["weaknesses"] = sorted(set(str(item) for item in weaknesses))
    return judgment


def single_score_rows(judgments: list[dict[str, Any]], dimensions: list[str]) -> list[dict[str, Any]]:
    rows = []
    for judgment in judgments:
        scores = normalize_score_dict(judgment["parsed"]["scores"], dimensions)
        row: dict[str, Any] = {"dataset": judgment["dataset"]}
        row.update(scores)
        rows.append(row)
    return rows


def run_single_root_judging(args: argparse.Namespace) -> None:
    env_path = load_environment()
    config = resolve_judge_model_config(args)
    qwen_api_key = config["qwen_api_key"]
    qwen_api_url = config["qwen_api_url"]
    qwen_model = config["qwen_model"]
    vision_key = config["vision_key"]
    vision_url = config["vision_url"]
    vision_model = config["vision_model"] or "qwen-vl-plus"

    if not (qwen_api_key and qwen_api_url and qwen_model):
        source = display_path(env_path) if env_path else "environment"
        raise RuntimeError(f"Missing QWEN_API_KEY / QWEN_API_URL / QWEN_MODEL from {source}.")
    if not (vision_key and vision_url and vision_model):
        source = display_path(env_path) if env_path else "environment"
        raise RuntimeError(f"Missing VISION_KEY / VISION_URL / VISION_MODEL from {source}.")

    results_root = resolve_single_results_root(Path(args.single_run_root))
    output_dir = single_output_root(results_root, args.single_output_dir)
    raw_dir, montage_dir = single_run_dirs(output_dir)
    dataset_roots = discover_single_dataset_roots(results_root, list(args.dataset or []))
    if not dataset_roots:
        raise RuntimeError(f"No dataset directories found under {display_path(results_root)}.")

    text_client = build_client(qwen_api_key, qwen_api_url)
    vision_client = build_client(vision_key, vision_url)
    report_judgments = []
    figure_judgments = []
    payloads = []

    for dataset_key, dataset_root in dataset_roots.items():
        print(f"[judge] scoring {dataset_key}", flush=True)
        payload = single_payload(dataset_key, dataset_root, int(args.max_figures), montage_dir)
        payload_for_json = {key: value for key, value in payload.items() if not key.startswith("_")}
        payloads.append(payload_for_json)

        report_path = raw_dir / f"single_report_judgment_{dataset_key}.json"
        report_judgment = load_or_run(
            report_path,
            bool(args.force),
            lambda payload=payload: judge_single_report(text_client, qwen_model, payload),
            cache_version=CACHE_VERSION,
        )
        report_judgment = normalize_single_entry(report_judgment, REPORT_DIMENSIONS)
        report_judgments.append(report_judgment)
        save_json(report_path, report_judgment)

        figure_path = raw_dir / f"single_figure_judgment_{dataset_key}.json"
        figure_judgment = load_or_run(
            figure_path,
            bool(args.force) or bool(args.force_figures),
            lambda payload=payload: judge_single_figures(vision_client, vision_model, payload),
            cache_version=FIGURE_CACHE_VERSION,
        )
        figure_judgment = normalize_single_entry(figure_judgment, FIGURE_DIMENSIONS)
        figure_judgments.append(figure_judgment)
        save_json(figure_path, figure_judgment)

    report_rows = single_score_rows(report_judgments, REPORT_DIMENSIONS)
    figure_rows = single_score_rows(figure_judgments, FIGURE_DIMENSIONS)
    write_csv(output_dir / "single_run_report_scores.csv", report_rows)
    write_csv(output_dir / "single_run_figure_scores.csv", figure_rows)

    combined_rows = []
    figure_by_dataset = {row["dataset"]: row for row in figure_rows}
    for report_row in report_rows:
        dataset_key = report_row["dataset"]
        figure_row = figure_by_dataset.get(dataset_key, {})
        report_overall = float(report_row.get("overall") or 0.0)
        figure_overall = float(figure_row.get("overall") or 0.0)
        combined_rows.append(
            {
                "dataset": dataset_key,
                "report_overall": report_overall,
                "figure_overall": figure_overall,
                "combined_overall": mean([report_overall, figure_overall]),
            }
        )
    write_csv(output_dir / "single_run_combined_scores.csv", combined_rows)

    summary = {
        "input_root": display_path(results_root),
        "output_dir": display_path(output_dir),
        "text_model": qwen_model,
        "vision_model": vision_model,
        "datasets": list(dataset_roots.keys()),
        "report_dimensions": REPORT_DIMENSIONS,
        "figure_dimensions": FIGURE_DIMENSIONS,
        "payloads": payloads,
        "report_judgments": report_judgments,
        "figure_judgments": figure_judgments,
        "report_scores_by_dataset": {row["dataset"]: {key: row[key] for key in REPORT_DIMENSIONS} for row in report_rows},
        "figure_scores_by_dataset": {row["dataset"]: {key: row[key] for key in FIGURE_DIMENSIONS} for row in figure_rows},
        "combined_scores_by_dataset": {row["dataset"]: row for row in combined_rows},
    }
    save_json(output_dir / "single_run_judged_summary.json", summary)

    print(f"Generated: {display_path(output_dir / 'single_run_report_scores.csv')}")
    print(f"Generated: {display_path(output_dir / 'single_run_figure_scores.csv')}")
    print(f"Generated: {display_path(output_dir / 'single_run_combined_scores.csv')}")
    print(f"Generated: {display_path(output_dir / 'single_run_judged_summary.json')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LLM-judged report and figure comparison outputs.")
    parser.add_argument("--force", action="store_true", help="Ignore cached raw judgments and call the models again.")
    parser.add_argument("--force-figures", action="store_true", help="Refresh only cached figure judgments.")
    parser.add_argument(
        "--single-run-root",
        default="",
        help="Score one run directory, for example qwen_cli_rerun or qwen_cli_rerun/qwen_cli_analysis_results.",
    )
    parser.add_argument(
        "--comparison-root",
        default="",
        help="Score a horizontal comparison directory laid out as {dataset}/{method}/results.",
    )
    parser.add_argument("--skip-evidence", action="store_true", help="Skip ours-only evidence judging.")
    parser.add_argument("--single-output-dir", default="", help="Output directory for --single-run-root judging.")
    parser.add_argument("--dataset", action="append", default=[], help="Limit --single-run-root judging to a dataset key.")
    parser.add_argument("--max-figures", type=int, default=12, help="Maximum final PNGs to include in each vision montage.")
    parser.add_argument("--api-key", default="", help="Override QWEN_API_KEY for judging.")
    parser.add_argument("--api-url", default="", help="Override QWEN_API_URL for judging.")
    parser.add_argument("--text-model", default="", help="Override QWEN_MODEL for report judging.")
    parser.add_argument("--vision-key", default="", help="Override VISION_KEY for figure judging.")
    parser.add_argument("--vision-url", default="", help="Override VISION_URL for figure judging.")
    parser.add_argument("--vision-model", default="", help="Override VISION_MODEL for figure judging.")
    parser.add_argument(
        "--refresh-method",
        action="append",
        choices=COMPARISON_METHOD_ORDER,
        default=[],
        help="Refresh only this method's report and figure judgments, preserving cached scores for other methods.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.single_run_root:
        run_single_root_judging(args)
        return

    env_path = load_environment()
    config = resolve_judge_model_config(args)

    qwen_api_key = config["qwen_api_key"]
    qwen_api_url = config["qwen_api_url"]
    qwen_model = config["qwen_model"]
    vision_key = config["vision_key"]
    vision_url = config["vision_url"]
    vision_model = config["vision_model"]

    if not (qwen_api_key and qwen_api_url and qwen_model):
        source = display_path(env_path) if env_path else "environment"
        raise RuntimeError(f"Missing QWEN_API_KEY / QWEN_API_URL / QWEN_MODEL from {source}.")
    if not (vision_key and vision_url and vision_model):
        source = display_path(env_path) if env_path else "environment"
        raise RuntimeError(f"Missing VISION_KEY / VISION_URL / VISION_MODEL from {source}.")

    requested_datasets = list(args.dataset or [])
    if args.comparison_root:
        comparison_root = Path(args.comparison_root)
        configure_comparison_root_mode(comparison_root, requested_datasets)
        dataset_roots = prepare_comparison_root_dataset_roots(comparison_root, requested_datasets)
    else:
        dataset_roots = prepare_dataset_roots()

    ensure_dirs()
    text_client = build_client(qwen_api_key, qwen_api_url)
    vision_client = build_client(vision_key, vision_url)
    refresh_methods = sorted(set(args.refresh_method), key=METHOD_ORDER.index)
    force_full = args.force and not refresh_methods

    report_judgments = []
    figure_judgments = []
    evidence_payloads = []
    montage_index: dict[str, dict[str, str]] = {}
    skip_evidence = bool(args.skip_evidence or args.comparison_root)
    dataset_count = len(DATASET_ORDER)

    for dataset_key in DATASET_ORDER:
        method_roots = dataset_roots[dataset_key]
        payloads = [report_payload_for_method(method, dataset_key, method_roots[method]) for method in METHOD_ORDER]

        report_judgment = load_or_refresh_methods(
            RAW_DIR / f"report_judgment_{dataset_key}.json",
            force_full,
            refresh_methods,
            lambda dataset_key=dataset_key, payloads=payloads: judge_reports(text_client, qwen_model, dataset_key, payloads),
            lambda dataset_key=dataset_key, payloads=payloads: judge_reports_for_methods(
                text_client,
                qwen_model,
                dataset_key,
                payloads,
                refresh_methods,
            ),
            cache_version=CACHE_VERSION,
            refresh_kind="report",
        )
        report_judgment = normalize_report_judgment(report_judgment, payloads)
        report_judgments.append(report_judgment)
        save_json(RAW_DIR / f"report_judgment_{dataset_key}.json", report_judgment)

        montage_paths = {}
        figure_counts = {}
        montage_index[dataset_key] = {}
        for method in METHOD_ORDER:
            figure_paths = find_figure_paths(method, method_roots[method])
            figure_counts[method] = len(figure_paths)
            montage_path = make_montage(dataset_key, method, figure_paths)
            montage_paths[method] = montage_path
            montage_index[dataset_key][method] = display_path(montage_path)

        figure_judgment = load_or_refresh_methods(
            RAW_DIR / f"figure_judgment_{dataset_key}.json",
            force_full or (args.force_figures and not refresh_methods),
            refresh_methods,
            lambda dataset_key=dataset_key, payloads=payloads, montage_paths=montage_paths, figure_counts=figure_counts: judge_figures(
                vision_client,
                vision_model,
                dataset_key,
                payloads,
                montage_paths,
                figure_counts,
            ),
            lambda dataset_key=dataset_key, payloads=payloads, montage_paths=montage_paths, figure_counts=figure_counts: judge_figures_for_methods(
                vision_client,
                vision_model,
                dataset_key,
                payloads,
                montage_paths,
                figure_counts,
                refresh_methods,
            ),
            cache_version=FIGURE_CACHE_VERSION,
            refresh_kind="figure",
        )
        figure_judgment = normalize_figure_judgment(figure_judgment, payloads, figure_counts)
        figure_judgments.append(figure_judgment)
        save_json(RAW_DIR / f"figure_judgment_{dataset_key}.json", figure_judgment)

        if not skip_evidence:
            evidence_payloads.append(compute_evidence_stats(dataset_key, method_roots["ours"]))

    evidence_judgment: dict[str, Any] | None = None
    evidence_scores: dict[str, dict[str, float]] | None = None
    if not skip_evidence:
        evidence_judgment = load_or_run(
            RAW_DIR / "evidence_judgment.json",
            force_full,
            lambda: judge_evidence(text_client, qwen_model, evidence_payloads),
        )
        evidence_judgment = normalize_evidence_judgment(evidence_judgment)
        save_json(RAW_DIR / "evidence_judgment.json", evidence_judgment)
        evidence_scores = aggregate_evidence_scores(evidence_judgment, EVIDENCE_DIMENSIONS)

    report_scores = aggregate_method_scores(report_judgments, REPORT_DIMENSIONS)
    figure_scores = aggregate_method_scores(figure_judgments, FIGURE_DIMENSIONS)

    write_csv(OUTPUT_DIR / "report_llm_metrics_by_dataset.csv", method_judgment_rows(report_judgments, REPORT_DIMENSIONS))
    write_csv(OUTPUT_DIR / "figure_llm_metrics_by_dataset.csv", method_judgment_rows(figure_judgments, FIGURE_DIMENSIONS))
    if evidence_scores:
        write_csv(OUTPUT_DIR / "ours_evidence_llm_metrics_by_dataset.csv", evidence_judgment_rows(evidence_scores))

    plot_paths = []
    if evidence_scores:
        plot_paths.append(
            plot_heatmap(
                evidence_scores,
                row_keys=DATASET_ORDER,
                row_label_map=DATASET_LABELS,
                dimension_labels=EVIDENCE_DIMENSION_LABELS,
                title="Ours: LLM-Judged Evidence Consumption Quality",
                subtitle="Scores are judged from internal evidence-flow and citation-discipline statistics.",
                output_name="ours_evidence_consumption_llm.png",
            )
        )
    plot_paths.extend(
        [
        plot_heatmap(
            report_scores,
            row_keys=METHOD_ORDER,
            row_label_map=METHOD_LABELS,
            dimension_labels=REPORT_DIMENSION_LABELS,
            title="LLM-Judged Report Quality Comparison",
            subtitle=f"Each score is averaged across {dataset_count} datasets after comparative judging within each dataset.",
            output_name="report_quality_llm_comparison.png",
        ),
        plot_heatmap(
            figure_scores,
            row_keys=METHOD_ORDER,
            row_label_map=METHOD_LABELS,
            dimension_labels=FIGURE_DIMENSION_LABELS,
            title="LLM-Judged Figure Quality Comparison",
            subtitle=f"Each score is averaged across {dataset_count} datasets after comparative vision judging within each dataset.",
            output_name="figure_quality_llm_comparison.png",
        ),
        ]
    )

    summary = {
        "datasets": DATASET_ORDER,
        "methods": METHOD_ORDER,
        "cache_version": CACHE_VERSION,
        "figure_cache_version": FIGURE_CACHE_VERSION,
        "refreshed_methods": refresh_methods,
        "report_dimensions": REPORT_DIMENSIONS,
        "figure_dimensions": FIGURE_DIMENSIONS,
        "evidence_dimensions": [] if skip_evidence else EVIDENCE_DIMENSIONS,
        "skip_evidence": skip_evidence,
        "figure_rubric_note": "Figure quality is judged from report excerpts plus figure montages using scientific usefulness, redundancy, interpretability, and visual polish dimensions.",
        "report_judgments": report_judgments,
        "figure_judgments": figure_judgments,
        "report_scores_by_method": report_scores,
        "figure_scores_by_method": figure_scores,
        "montages": montage_index,
        "plots": [display_path(path) for path in plot_paths],
    }
    if not skip_evidence:
        summary["evidence_payloads"] = evidence_payloads
        summary["evidence_judgment"] = evidence_judgment
        summary["evidence_scores_by_dataset"] = evidence_scores
    save_json(OUTPUT_DIR / "llm_judged_summary.json", summary)
    combined_report = write_combined_report(summary)

    for path in plot_paths:
        print(f"Generated: {display_path(path)}")
    print(f"Generated: {display_path(combined_report)}")


if __name__ == "__main__":
    main()
