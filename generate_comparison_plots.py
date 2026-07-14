from __future__ import annotations

import csv
import json
import math
import re
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_ROOT = Path(__file__).resolve().parent
COMPARE_ROOT = SCRIPT_ROOT if SCRIPT_ROOT.name == "compare" else SCRIPT_ROOT / "compare"
ROOT = SCRIPT_ROOT if (SCRIPT_ROOT / "final_reports").exists() else SCRIPT_ROOT.parent
INPUT_DIR = COMPARE_ROOT / "comparison_inputs"
OUTPUT_DIR = COMPARE_ROOT / "comparison_outputs"

METHOD_ORDER = ["ours", "opencode", "qwencoder", "codex"]
METHOD_LABELS = {
    "ours": "Ours",
    "opencode": "OpenCode",
    "qwencoder": "QwenCoder",
    "codex": "Codex",
}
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
DATASET_LABELS = {
    "01_deeppl": "DeepPL",
    "02_rbp": "RBP",
    "05_nature_nc": "Nature NC",
    "clinvar_gene_a": "ClinVar Gene A",
    "clinvar_gene_b": "ClinVar Gene B",
    "geo_bulkrna_a": "GEO Bulk RNA A",
    "geo_bulkrna_b": "GEO Bulk RNA B",
    "gwas_trait_a": "GWAS Trait A",
    "gwas_trait_b": "GWAS Trait B",
    "reactome_enrichment_a": "Reactome A",
    "reactome_enrichment_b": "Reactome B",
}
DATASET_DESCRIPTIONS = {
    "01_deeppl": "Phage lifestyle prediction disagreement analysis focused on DeepPL, PhageScope, and lysogeny-marker evidence.",
    "02_rbp": "RBP prediction study covering threshold performance, terminal ablation, feature-family importance, and reproducibility discussion.",
    "05_nature_nc": "Sequencing-platform comparison study for viral genome recovery, host-range clustering, and mobile genetic element analysis.",
    "clinvar_gene_a": "ClinVar gene-level variant interpretation and clinical significance comparison.",
    "clinvar_gene_b": "ClinVar gene-level variant interpretation and evidence-pattern comparison.",
    "geo_bulkrna_a": "Bulk RNA-seq differential expression and biological interpretation task.",
    "geo_bulkrna_b": "Bulk RNA-seq differential expression and condition-comparison task.",
    "gwas_trait_a": "GWAS trait association interpretation and locus-level evidence comparison.",
    "gwas_trait_b": "GWAS trait association interpretation and enrichment-pattern comparison.",
    "reactome_enrichment_a": "Reactome pathway enrichment interpretation and pathway-priority comparison.",
    "reactome_enrichment_b": "Reactome pathway enrichment interpretation and pathway-cluster comparison.",
}
ARCHIVE_SPECS = {
    "opencode": {
        "archive": COMPARE_ROOT / "opencode.tar.gz",
        "internal_root": "analysis_results_organized",
    },
    "qwencoder": {
        "archive": COMPARE_ROOT / "qwencoder.tar.gz",
        "internal_root": "qwen_analysis_results",
    },
    "codex": {
        "archive": COMPARE_ROOT / "codex.zip",
        "internal_root": "codex_analysis_results",
    },
}
EXPECTED_SECTIONS = {
    "Background": ("background", "introduction", "objective"),
    "Methods": ("methods", "materials", "data sources", "analysis approach", "data overview"),
    "Results": ("results", "findings", "performance", "analysis"),
    "Conclusion": ("conclusion", "discussion", "summary"),
}
HEATMAP_CMAP = "YlGnBu"


def read_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def display_path(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def archive_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}"


def extract_zip_safe(archive_path: Path, target_dir: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            destination = target_dir / member.filename
            if not is_inside(destination, target_dir):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
            archive.extract(member, target_dir)


def extract_tar_safe(archive_path: Path, target_dir: Path) -> None:
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                continue
            destination = target_dir / member.name
            if not is_inside(destination, target_dir):
                raise RuntimeError(f"Unsafe tar member path: {member.name}")
            try:
                archive.extract(member, target_dir, filter="data")
            except TypeError:
                archive.extract(member, target_dir)


def prepare_archive_method(method: str) -> Path:
    spec = ARCHIVE_SPECS[method]
    archive_path = Path(spec["archive"])
    internal_root = str(spec["internal_root"])
    if not archive_path.exists():
        raise FileNotFoundError(f"Missing comparison archive for {method}: {archive_path}")

    target_dir = INPUT_DIR / method
    marker_path = target_dir / ".source_signature"
    signature = archive_signature(archive_path)
    extracted_root = target_dir / internal_root
    if marker_path.exists() and marker_path.read_text(encoding="utf-8") == signature and extracted_root.exists():
        return extracted_root

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.suffix == ".zip":
        extract_zip_safe(archive_path, target_dir)
    else:
        extract_tar_safe(archive_path, target_dir)

    if not extracted_root.exists():
        raise RuntimeError(f"Archive {archive_path.name} did not contain expected root: {internal_root}")
    marker_path.write_text(signature, encoding="utf-8")
    return extracted_root


def prepare_dataset_roots() -> dict[str, dict[str, Path]]:
    ensure_output_dir()
    archive_roots = {method: prepare_archive_method(method) for method in ARCHIVE_SPECS}
    dataset_roots: dict[str, dict[str, Path]] = {}
    for dataset_key in DATASET_ORDER:
        dataset_roots[dataset_key] = {
            "ours": ROOT / "final_reports" / dataset_key,
            "opencode": archive_roots["opencode"] / dataset_key,
            "qwencoder": archive_roots["qwencoder"] / dataset_key,
            "codex": archive_roots["codex"] / dataset_key,
        }
    return dataset_roots


def find_report_path(dataset_root: Path) -> Path | None:
    candidates = [
        dataset_root / "report.md",
        dataset_root / "REPORT.md",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    markdown_candidates = sorted(dataset_root.glob("*.md"))
    for candidate in markdown_candidates:
        if "report" in candidate.name.lower():
            return candidate
    return None


def find_figure_paths(method: str, dataset_root: Path) -> list[Path]:
    if method == "ours":
        figure_root = dataset_root / "results"
        if figure_root.exists():
            return sorted(figure_root.glob("*.png"))
        return []
    return sorted(dataset_root.glob("*.png"))


def find_pdf_paths(dataset_root: Path) -> list[Path]:
    report_pdf = dataset_root / "report_latex" / "report.pdf"
    if report_pdf.exists():
        return [report_pdf]
    return sorted(dataset_root.rglob("*.pdf")) if dataset_root.exists() else []


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text))


def extract_headings(text: str) -> list[str]:
    headings = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            headings.append(re.sub(r"^#+\s*", "", stripped).strip().lower())
    return headings


def count_tables(text: str) -> int:
    markdown_headers = len(re.findall(r"(?m)^\|(?:[^|\n]+\|)+\s*$", text))
    separator_lines = len(re.findall(r"(?m)^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$", text))
    html_tables = len(re.findall(r"(?i)<table\b", text))
    return html_tables + min(markdown_headers, separator_lines)


def count_numbers(text: str) -> int:
    return len(re.findall(r"\b\d+(?:\.\d+)?%?\b", text))


def measure_section_coverage(text: str) -> float:
    headings = extract_headings(text)
    lower_text = text.lower()
    hits = 0
    for keywords in EXPECTED_SECTIONS.values():
        found = any(any(keyword in heading for keyword in keywords) for heading in headings)
        if not found:
            found = any(f"## {keyword}" in lower_text or f"### {keyword}" in lower_text for keyword in keywords)
        hits += int(found)
    return 100.0 * hits / len(EXPECTED_SECTIONS)


def measure_figure_integration(text: str, figure_paths: list[Path]) -> float:
    if not figure_paths:
        return 0.0
    lower_text = text.lower()
    referenced = 0
    for figure_path in figure_paths:
        name = figure_path.name.lower()
        stem = figure_path.stem.lower()
        if name in lower_text or stem in lower_text:
            referenced += 1
    return 100.0 * referenced / len(figure_paths)


def minmax_scale(metric_values: dict[str, float]) -> dict[str, float]:
    values = np.array(list(metric_values.values()), dtype=float)
    low = float(values.min())
    high = float(values.max())
    if math.isclose(low, high):
        return {key: 100.0 for key in metric_values}
    return {key: 100.0 * (value - low) / (high - low) for key, value in metric_values.items()}


def float_mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def node_sort_key(path: Path) -> int:
    match = re.search(r"(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def compute_artifact_metrics(method: str, dataset_key: str, dataset_root: Path) -> dict[str, float | int | str]:
    report_path = find_report_path(dataset_root)
    figure_paths = find_figure_paths(method, dataset_root)
    pdf_paths = find_pdf_paths(dataset_root)
    node_dirs = sorted([path for path in dataset_root.glob("node_*") if path.is_dir()], key=node_sort_key)
    json_count = len(list(dataset_root.rglob("*.json"))) if dataset_root.exists() else 0
    script_count = len(list(dataset_root.rglob("*.py"))) if dataset_root.exists() else 0
    return {
        "dataset": dataset_key,
        "method": method,
        "dataset_root": display_path(dataset_root),
        "report_present": int(report_path is not None),
        "report_path": display_path(report_path),
        "pdf_present": int(bool(pdf_paths)),
        "pdf_path": display_path(pdf_paths[0]) if pdf_paths else "",
        "figure_count": len(figure_paths),
        "node_count": len(node_dirs),
        "json_count": json_count,
        "script_count": script_count,
    }


def compute_report_metrics(method: str, dataset_key: str, dataset_root: Path) -> dict[str, float | int | str]:
    report_path = find_report_path(dataset_root)
    figure_paths = find_figure_paths(method, dataset_root)
    pdf_paths = find_pdf_paths(dataset_root)

    if report_path is None:
        return {
            "dataset": dataset_key,
            "method": method,
            "report_present": 0,
            "pdf_present": int(bool(pdf_paths)),
            "report_path": "",
            "figure_count": len(figure_paths),
            "word_count": 0,
            "section_coverage": 0.0,
            "numeric_density": 0.0,
            "table_density": 0.0,
            "figure_integration": 0.0,
        }

    text = read_text(report_path)
    word_count = count_words(text)
    numeric_density = (count_numbers(text) * 1000.0 / word_count) if word_count else 0.0
    table_density = (count_tables(text) * 1000.0 / word_count) if word_count else 0.0

    return {
        "dataset": dataset_key,
        "method": method,
        "report_present": 1,
        "pdf_present": int(bool(pdf_paths)),
        "report_path": display_path(report_path),
        "figure_count": len(figure_paths),
        "word_count": word_count,
        "section_coverage": measure_section_coverage(text),
        "numeric_density": numeric_density,
        "table_density": table_density,
        "figure_integration": measure_figure_integration(text, figure_paths),
    }


def load_ours_evidence_metrics(dataset_key: str, dataset_root: Path) -> dict[str, float | str]:
    default = {
        "dataset": dataset_key,
        "chapter_count": 0,
        "unique_evidence_cards": 0,
        "covered_evidence_cards": 0,
        "coverage_rate": 0.0,
        "local_evidence_slots": 0,
        "paper_evidence_slots": 0,
        "total_evidence_slots": 0,
        "local_share": 0.0,
        "reuse_factor": 0.0,
        "evidence_per_chapter": 0.0,
        "node_path": "",
    }
    node_dirs = sorted([path for path in dataset_root.glob("node_*") if path.is_dir()], key=node_sort_key)
    if not node_dirs:
        return default

    final_node_path = node_dirs[-1] / "node_output.json"
    if not final_node_path.exists():
        return default

    payload = json.loads(read_text(final_node_path))
    report_flow = payload.get("execution_profile", {}).get("backend_trace", {}).get("report_flow", {})
    chapter_outputs = report_flow.get("chapter_outputs", [])
    outline_payload = report_flow.get("outline_payload", {})

    local_slots = sum(int(chapter.get("local_evidence_count", 0)) for chapter in chapter_outputs)
    paper_slots = sum(int(chapter.get("paper_evidence_count", 0)) for chapter in chapter_outputs)
    total_slots = sum(int(chapter.get("evidence_count", 0)) for chapter in chapter_outputs)
    unique_evidence = int(outline_payload.get("total_evidence", 0))
    chapter_count = len(chapter_outputs)

    return {
        "dataset": dataset_key,
        "chapter_count": chapter_count,
        "unique_evidence_cards": unique_evidence,
        "covered_evidence_cards": int(outline_payload.get("covered_evidence", 0)),
        "coverage_rate": float(outline_payload.get("coverage_rate", 0.0)),
        "local_evidence_slots": local_slots,
        "paper_evidence_slots": paper_slots,
        "total_evidence_slots": total_slots,
        "local_share": (100.0 * local_slots / total_slots) if total_slots else 0.0,
        "reuse_factor": (total_slots / unique_evidence) if unique_evidence else 0.0,
        "evidence_per_chapter": (total_slots / chapter_count) if chapter_count else 0.0,
        "node_path": display_path(final_node_path),
    }


def aggregate_report_scores(report_rows: list[dict[str, float | int | str]]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    raw_scores: dict[str, dict[str, float]] = {}
    coverage_metric = {}
    section_metric = {}
    depth_metric = {}
    numeric_metric = {}
    table_metric = {}

    for method in METHOD_ORDER:
        method_rows = [row for row in report_rows if row["method"] == method]
        dataset_coverage = 100.0 * sum(int(row["report_present"]) for row in method_rows) / len(DATASET_ORDER)
        section_coverage = float_mean([float(row["section_coverage"]) for row in method_rows])
        narrative_depth = float_mean([float(row["word_count"]) for row in method_rows])
        quantitative_density = float_mean([float(row["numeric_density"]) for row in method_rows])
        table_support = float_mean([float(row["table_density"]) for row in method_rows])

        raw_scores[method] = {
            "Dataset Coverage": dataset_coverage,
            "Section Coverage": section_coverage,
            "Narrative Depth": narrative_depth,
            "Quantitative Density": quantitative_density,
            "Table Support": table_support,
        }

        coverage_metric[method] = dataset_coverage
        section_metric[method] = section_coverage
        depth_metric[method] = narrative_depth
        numeric_metric[method] = quantitative_density
        table_metric[method] = table_support

    scaled_scores = {
        method: {
            "Dataset Coverage": coverage_metric[method],
            "Section Coverage": section_metric[method],
            "Narrative Depth": minmax_scale(depth_metric)[method],
            "Quantitative Density": minmax_scale(numeric_metric)[method],
            "Table Support": minmax_scale(table_metric)[method],
        }
        for method in METHOD_ORDER
    }
    return raw_scores, scaled_scores


def aggregate_artifact_scores(artifact_rows: list[dict[str, float | int | str]]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    raw_scores: dict[str, dict[str, float]] = {}
    node_metric = {}

    for method in METHOD_ORDER:
        method_rows = [row for row in artifact_rows if row["method"] == method]
        report_coverage = 100.0 * sum(int(row["report_present"]) for row in method_rows) / len(DATASET_ORDER)
        pdf_coverage = 100.0 * sum(int(row["pdf_present"]) for row in method_rows) / len(DATASET_ORDER)
        avg_nodes = float_mean([float(row["node_count"]) for row in method_rows])
        raw_scores[method] = {
            "Report Coverage": report_coverage,
            "PDF Coverage": pdf_coverage,
            "Avg Nodes": avg_nodes,
        }
        node_metric[method] = avg_nodes

    scaled_scores = {
        method: {
            "Report Coverage": raw_scores[method]["Report Coverage"],
            "PDF Coverage": raw_scores[method]["PDF Coverage"],
            "Avg Nodes": minmax_scale(node_metric)[method],
        }
        for method in METHOD_ORDER
    }
    return raw_scores, scaled_scores


def plot_ours_evidence_profile(rows: list[dict[str, float | str]]) -> Path:
    dataset_names = [DATASET_LABELS[str(row["dataset"])] for row in rows]
    local_slots = [float(row["local_evidence_slots"]) for row in rows]
    paper_slots = [float(row["paper_evidence_slots"]) for row in rows]
    unique_cards = [float(row["unique_evidence_cards"]) for row in rows]
    reuse_factor = [float(row["reuse_factor"]) for row in rows]
    local_share = [float(row["local_share"]) for row in rows]
    x = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    axes[0].bar(x, local_slots, color="#2A9D8F", label="Local evidence slots")
    axes[0].bar(x, paper_slots, bottom=local_slots, color="#F4A261", label="Paper evidence slots")
    axes[0].set_title("A. Evidence Slot Consumption")
    axes[0].set_ylabel("Consumed evidence slots")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dataset_names, rotation=35, ha="right")
    axes[0].legend(frameon=False, loc="upper left")

    for idx, total in enumerate(np.array(local_slots) + np.array(paper_slots)):
        axes[0].text(idx, total + 0.6, f"{int(total)}", ha="center", va="bottom", fontsize=8)

    axes[1].bar(x, unique_cards, color="#457B9D", alpha=0.85, label="Unique evidence cards")
    axes[1].set_title("B. Unique Coverage and Reuse")
    axes[1].set_ylabel("Unique evidence cards")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dataset_names, rotation=35, ha="right")

    twin = axes[1].twinx()
    twin.plot(x, reuse_factor, color="#E76F51", marker="o", linewidth=2.0, label="Reuse factor")
    twin.plot(x, local_share, color="#6D597A", marker="s", linewidth=2.0, linestyle="--", label="Local share (%)")
    twin.set_ylabel("Reuse factor / local share")

    handles_left, labels_left = axes[1].get_legend_handles_labels()
    handles_right, labels_right = twin.get_legend_handles_labels()
    axes[1].legend(handles_left + handles_right, labels_left + labels_right, frameon=False, loc="upper left")

    fig.suptitle("Ours: Evidence Consumption Profile Across All Datasets", fontsize=15, fontweight="bold")
    fig.tight_layout()

    output_path = OUTPUT_DIR / "ours_evidence_consumption_profile.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_heatmap(
    score_rows: dict[str, dict[str, float]],
    title: str,
    subtitle: str,
    output_name: str,
) -> Path:
    metrics = list(next(iter(score_rows.values())).keys())
    matrix = np.array([[score_rows[method][metric] for metric in metrics] for method in METHOD_ORDER], dtype=float)
    row_labels = [METHOD_LABELS[method] for method in METHOD_ORDER]
    values = matrix[np.isfinite(matrix)]
    data_min = float(values.min()) if values.size else 0.0
    data_max = float(values.max()) if values.size else 100.0
    data_range = data_max - data_min
    pad = 5.0 if data_range < 1e-6 else max(2.5, data_range * 0.12)
    vmin = max(0.0, math.floor((data_min - pad) / 5.0) * 5.0)
    vmax = min(100.0, math.ceil((data_max + pad) / 5.0) * 5.0)
    if vmax - vmin < 15.0:
        midpoint = (vmin + vmax) / 2.0
        vmin = max(0.0, math.floor((midpoint - 7.5) / 5.0) * 5.0)
        vmax = min(100.0, math.ceil((midpoint + 7.5) / 5.0) * 5.0)
    if vmax <= vmin:
        vmax = min(100.0, vmin + 15.0)
    midpoint = (vmin + vmax) / 2.0

    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    im = ax.imshow(matrix, cmap=HEATMAP_CMAP, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=18)

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            text_color = "white" if value >= midpoint else "#1B1B1B"
            ax.text(col_index, row_index, f"{value:.0f}", ha="center", va="center", color=text_color, fontsize=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label(f"Comparison score ({vmin:.0f}-{vmax:.0f} color range)")
    fig.text(0.5, 0.02, subtitle, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    output_path = OUTPUT_DIR / output_name
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_grouped_bar(
    rows: list[dict[str, float | int | str]],
    metric: str,
    ylabel: str,
    title: str,
    output_name: str,
) -> Path:
    x = np.arange(len(DATASET_ORDER))
    width = 0.19
    fig, ax = plt.subplots(figsize=(18, 6.5))
    colors = {
        "ours": "#2A9D8F",
        "opencode": "#E76F51",
        "qwencoder": "#457B9D",
        "codex": "#F4A261",
    }

    for index, method in enumerate(METHOD_ORDER):
        values = [
            float(next(row[metric] for row in rows if row["dataset"] == dataset and row["method"] == method))
            for dataset in DATASET_ORDER
        ]
        offset = (index - (len(METHOD_ORDER) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, color=colors[method], label=METHOD_LABELS[method])

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[dataset] for dataset in DATASET_ORDER], rotation=35, ha="right")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    output_path = OUTPUT_DIR / output_name
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def summarize_method_rows(
    artifact_rows: list[dict[str, float | int | str]],
    report_rows: list[dict[str, float | int | str]],
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for method in METHOD_ORDER:
        artifacts = [row for row in artifact_rows if row["method"] == method]
        reports = [row for row in report_rows if row["method"] == method]
        summary[method] = {
            "reports": float(sum(int(row["report_present"]) for row in artifacts)),
            "pdfs": float(sum(int(row["pdf_present"]) for row in artifacts)),
            "total_figures": float(sum(int(row["figure_count"]) for row in artifacts)),
            "avg_words": float_mean([float(row["word_count"]) for row in reports]),
        }
    return summary


def write_comparison_report(
    artifact_rows: list[dict[str, float | int | str]],
    report_rows: list[dict[str, float | int | str]],
    plot_paths: list[Path],
) -> Path:
    method_summary = summarize_method_rows(artifact_rows, report_rows)
    missing_reports = [row for row in artifact_rows if int(row["report_present"]) == 0]
    missing_pdf_counts = {
        method: sum(
            1
            for row in artifact_rows
            if row["method"] == method and int(row["pdf_present"]) == 0
        )
        for method in METHOD_ORDER
    }

    lines = [
        "# Comparison Report",
        "",
        "## Inputs",
        "",
        f"- Datasets: {len(DATASET_ORDER)}",
        "- Methods: Ours, OpenCode, QwenCoder, Codex",
        "- Ours source: `final_reports/<dataset>`",
        f"- External sources: `{display_path(COMPARE_ROOT / 'opencode.tar.gz')}`, `{display_path(COMPARE_ROOT / 'qwencoder.tar.gz')}`, `{display_path(COMPARE_ROOT / 'codex.zip')}`",
        "",
        "## Objective Summary",
        "",
        "| Method | Reports | PDFs | Total PNGs | Avg Words |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHOD_ORDER:
        row = method_summary[method]
        lines.append(
            "| {label} | {reports:.0f}/11 | {pdfs:.0f}/11 | {figures:.0f} | {words:.0f} |".format(
                label=METHOD_LABELS[method],
                reports=row["reports"],
                pdfs=row["pdfs"],
                figures=row["total_figures"],
                words=row["avg_words"],
            )
        )

    lines.extend(["", "## Missing Or Notable Artifacts", ""])
    if missing_reports:
        for row in missing_reports:
            lines.append(f"- {METHOD_LABELS[str(row['method'])]} `{row['dataset']}`: missing report.")
    else:
        lines.append("- No missing report files detected.")
    for method in METHOD_ORDER:
        count = missing_pdf_counts[method]
        if count:
            lines.append(f"- {METHOD_LABELS[method]}: missing PDF for {count}/{len(DATASET_ORDER)} datasets.")
    if not missing_reports and not any(missing_pdf_counts.values()):
        lines.append("- No missing reports or PDFs detected.")

    lines.extend(["", "## Generated Plots", ""])
    for path in plot_paths:
        lines.append(f"- `{display_path(path)}`")

    llm_summary_path = COMPARE_ROOT / "llm_comparison_outputs" / "llm_judged_summary.json"
    lines.extend(["", "## LLM Judge", ""])
    if llm_summary_path.exists():
        llm_summary = json.loads(read_text(llm_summary_path))
        report_scores = llm_summary.get("report_scores_by_method", {})
        figure_scores = llm_summary.get("figure_scores_by_method", {})
        lines.extend(
            [
                "| Method | Report Overall | Figure Overall |",
                "|---|---:|---:|",
            ]
        )
        for method in METHOD_ORDER:
            report_overall = float(report_scores.get(method, {}).get("overall", 0.0))
            figure_overall = float(figure_scores.get(method, {}).get("overall", 0.0))
            lines.append(f"| {METHOD_LABELS[method]} | {report_overall:.1f} | {figure_overall:.1f} |")

        figure_dimension_labels = {
            "analysis_coverage": "Analysis Coverage",
            "claim_support": "Claim Support",
            "non_redundancy": "Non-Redundancy",
            "chart_appropriateness": "Chart Appropriateness",
            "interpretability": "Interpretability",
            "visual_polish": "Visual Polish",
            "readability": "Readability",
            "visual_hierarchy": "Visual Hierarchy",
            "comparative_expressiveness": "Comparative Expressiveness",
            "information_density": "Information Density",
            "publication_readiness": "Publication Readiness",
            "figure_set_coherence": "Figure-Set Coherence",
            "overall": "Overall",
        }
        figure_dimensions = [
            dimension
            for dimension in llm_summary.get("figure_dimensions", [])
            if dimension in figure_dimension_labels
        ]
        if figure_dimensions:
            lines.extend(
                [
                    "",
                    "## Vision-LLM Figure Metrics",
                    "",
                    "Figure quality is judged from report excerpts plus figure montages. PNG count remains an artifact count, not a quality score.",
                    "",
                    "| Method | " + " | ".join(figure_dimension_labels[dimension] for dimension in figure_dimensions) + " |",
                    "|---" + "|---:" * len(figure_dimensions) + "|",
                ]
            )
            for method in METHOD_ORDER:
                scores = figure_scores.get(method, {})
                values = [f"{float(scores.get(dimension, 0.0)):.1f}" for dimension in figure_dimensions]
                lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(values) + " |")

        evidence_scores = llm_summary.get("evidence_scores_by_dataset", {})
        if evidence_scores:
            lines.extend(["", "## Evidence Quality For Ours", "", "| Dataset | Evidence Overall |", "|---|---:|"])
            for dataset_key in DATASET_ORDER:
                evidence_overall = float(evidence_scores.get(dataset_key, {}).get("overall", 0.0))
                lines.append(f"| {DATASET_LABELS[dataset_key]} | {evidence_overall:.1f} |")
    else:
        lines.append("Run `uv run python generate_llm_judged_comparison.py` to add cached report and vision judge results.")
    lines.append("")

    report_path = OUTPUT_DIR / "COMPARISON_REPORT.md"
    write_text(report_path, "\n".join(lines))
    return report_path


def write_summary_json(
    evidence_rows: list[dict[str, float | str]],
    artifact_rows: list[dict[str, float | int | str]],
    report_rows: list[dict[str, float | int | str]],
    artifact_raw: dict[str, dict[str, float]],
    artifact_scaled: dict[str, dict[str, float]],
    report_raw: dict[str, dict[str, float]],
    report_scaled: dict[str, dict[str, float]],
    plot_paths: list[Path],
) -> None:
    payload = {
        "datasets": DATASET_ORDER,
        "methods": METHOD_ORDER,
        "evidence_rows": evidence_rows,
        "artifact_rows": artifact_rows,
        "report_rows": report_rows,
        "artifact_method_scores_raw": artifact_raw,
        "artifact_method_scores_scaled": artifact_scaled,
        "report_method_scores_raw": report_raw,
        "report_method_scores_scaled": report_scaled,
        "plots": [display_path(path) for path in plot_paths],
        "metric_notes": {
            "artifact_metrics": {
                "Report Coverage": "Share of datasets containing report.md or REPORT.md.",
                "PDF Coverage": "Share of datasets containing a PDF artifact.",
                "Avg Nodes": "Average execution node directory count per dataset, min-max scaled across methods.",
            },
            "report_metrics": {
                "Dataset Coverage": "Share of datasets that include a report file.",
                "Section Coverage": "Presence of expected report sections: background, methods, results, conclusion.",
                "Narrative Depth": "Average report word count, min-max scaled across methods.",
                "Quantitative Density": "Average count of numeric tokens per 1,000 words, min-max scaled across methods.",
                "Table Support": "Average table markers per 1,000 words, min-max scaled across methods.",
            },
        },
        "figure_quality_policy": "Figure quality is evaluated only by the vision-LLM outputs in compare/llm_comparison_outputs/llm_judged_summary.json.",
    }
    save_json(OUTPUT_DIR / "comparison_summary.json", payload)


def main() -> None:
    dataset_roots = prepare_dataset_roots()
    for stale_name in [
        "figure_metrics_by_dataset.csv",
        "figure_effect_comparison.png",
        "figure_count_by_dataset.png",
    ]:
        stale_path = OUTPUT_DIR / stale_name
        if stale_path.exists():
            stale_path.unlink()

    evidence_rows = [
        load_ours_evidence_metrics(dataset_key, dataset_roots[dataset_key]["ours"])
        for dataset_key in DATASET_ORDER
    ]

    artifact_rows = []
    report_rows = []
    for dataset_key in DATASET_ORDER:
        method_roots = dataset_roots[dataset_key]
        for method in METHOD_ORDER:
            dataset_root = method_roots[method]
            artifact_rows.append(compute_artifact_metrics(method, dataset_key, dataset_root))
            report_rows.append(compute_report_metrics(method, dataset_key, dataset_root))

    artifact_raw, artifact_scaled = aggregate_artifact_scores(artifact_rows)
    report_raw, report_scaled = aggregate_report_scores(report_rows)

    plot_paths = [
        plot_ours_evidence_profile(evidence_rows),
        plot_heatmap(
            artifact_scaled,
            "Artifact Completeness Comparison",
            "Coverage metrics are absolute percentages; figure and node counts are min-max scaled across methods.",
            "artifact_completeness_comparison.png",
        ),
        plot_heatmap(
            report_scaled,
            "Report Metric Comparison Across Ours, OpenCode, QwenCoder, and Codex",
            "Narrative depth, quantitative density, and table support are min-max scaled across methods.",
            "report_metric_comparison.png",
        ),
        plot_grouped_bar(
            report_rows,
            "word_count",
            "Report word count",
            "Report Length By Dataset",
            "report_word_count_by_dataset.png",
        ),
    ]

    write_csv(OUTPUT_DIR / "ours_evidence_metrics.csv", evidence_rows)
    write_csv(OUTPUT_DIR / "artifact_metrics_by_dataset.csv", artifact_rows)
    write_csv(OUTPUT_DIR / "report_metrics_by_dataset.csv", report_rows)

    write_summary_json(
        evidence_rows=evidence_rows,
        artifact_rows=artifact_rows,
        report_rows=report_rows,
        artifact_raw=artifact_raw,
        artifact_scaled=artifact_scaled,
        report_raw=report_raw,
        report_scaled=report_scaled,
        plot_paths=plot_paths,
    )
    report_path = write_comparison_report(artifact_rows, report_rows, plot_paths)

    for path in plot_paths:
        print(f"Generated: {display_path(path)}")
    print(f"Generated: {display_path(report_path)}")


if __name__ == "__main__":
    main()
