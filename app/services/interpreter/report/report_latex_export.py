from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class LatexExportPaths:
    output_dir: Path
    latex_dir: Path
    figures_dir: Path
    tables_dir: Path
    tex_path: Path
    pdf_path: Path
    compile_log_path: Path
    manifest_path: Path


def detect_tectonic_binary() -> Optional[str]:
    configured = str(os.getenv("TECTONIC_BIN", "") or "").strip()
    if configured:
        resolved = Path(configured).expanduser()
        if resolved.exists():
            return str(resolved)
    detected = shutil.which("tectonic")
    return str(detected) if detected else None


def export_report_to_latex(
    output_dir: str | Path,
    *,
    rebuild_pdf: bool = True,
) -> Dict[str, Any]:
    output_root = Path(output_dir).resolve()
    report_json_path = output_root / "report" / "report.json"
    if not report_json_path.exists():
        raise FileNotFoundError(f"Report JSON not found: {report_json_path}")

    payload = _read_json(report_json_path)
    paths = _prepare_paths(output_root)

    paths.latex_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)

    chapters_payload = _load_chapter_payloads(output_root, payload)
    staged_figures: Dict[str, Dict[str, str]] = {}
    staged_tables: List[Dict[str, Any]] = []
    rendered_sections: List[str] = []
    chapter_summaries: List[Dict[str, Any]] = []

    citation_map = {
        str(key): int(value)
        for key, value in dict(payload.get("citation_map") or {}).items()
        if str(key).strip()
    }

    for chapter_payload in chapters_payload:
        section_tex, section_meta = _render_chapter_section(
            chapter_payload=chapter_payload,
            citation_map=citation_map,
            output_root=output_root,
            paths=paths,
            staged_figures=staged_figures,
            staged_tables=staged_tables,
        )
        rendered_sections.append(section_tex)
        chapter_summaries.append(section_meta)

    appendix_figures = list(payload.get("appendix_figures") or [])
    appendix_tex, appendix_summary = _render_appendix_figures(
        appendix_figures=appendix_figures,
        output_root=output_root,
        paths=paths,
        staged_figures=staged_figures,
    )
    if appendix_tex:
        rendered_sections.append(appendix_tex)

    bibliography_entries = [
        dict(entry)
        for entry in (payload.get("bibliography_entries") or [])
        if isinstance(entry, dict)
    ]
    bibliography_tex = _render_bibliography(bibliography_entries)
    report_title = str(payload.get("title") or "Experimental Results").strip() or "Experimental Results"
    generated_at = str(payload.get("generated_at") or "").strip()

    tex_document = _render_document(
        title=report_title,
        generated_at=generated_at,
        sections=rendered_sections,
        bibliography_tex=bibliography_tex,
    )
    paths.tex_path.write_text(tex_document, encoding="utf-8")

    compile_status = "tex_only"
    compile_error = None
    compiler_path = detect_tectonic_binary()
    compile_stdout = ""
    if compiler_path and rebuild_pdf:
        compile_status, compile_stdout, compile_error = _compile_with_tectonic(paths, compiler_path)
    elif compiler_path:
        compile_status = "compiler_available_skipped"
        compile_stdout = "Tectonic detected but PDF build skipped."
    else:
        compile_status = "compiler_missing"
        compile_stdout = "Tectonic binary not found. Generated report.tex only."

    paths.compile_log_path.write_text(compile_stdout, encoding="utf-8")

    manifest = {
        "schema_version": "report_latex_manifest.v1",
        "generated_at": datetime.now().isoformat(),
        "status": compile_status,
        "compiler": {
            "requested": str(os.getenv("TECTONIC_BIN", "") or "").strip(),
            "detected": compiler_path,
            "available": bool(compiler_path),
        },
        "error": compile_error,
        "paths": {
            "report_json_path": report_json_path.relative_to(output_root).as_posix(),
            "tex_path": paths.tex_path.relative_to(output_root).as_posix(),
            "pdf_path": paths.pdf_path.relative_to(output_root).as_posix() if paths.pdf_path.exists() else "",
            "compile_log_path": paths.compile_log_path.relative_to(output_root).as_posix(),
            "manifest_path": paths.manifest_path.relative_to(output_root).as_posix(),
        },
        "chapters": chapter_summaries,
        "figures": list(staged_figures.values()),
        "tables": _dedupe_table_entries(staged_tables),
        "appendix": appendix_summary,
        "bibliography_count": len(bibliography_entries),
    }
    paths.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _read_bool_env(name: str, *, default: bool) -> bool:
    raw = str(os.getenv(name, "") or "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _prepare_paths(output_root: Path) -> LatexExportPaths:
    latex_dir = output_root / "report_latex"
    return LatexExportPaths(
        output_dir=output_root,
        latex_dir=latex_dir,
        figures_dir=latex_dir / "figures",
        tables_dir=latex_dir / "tables",
        tex_path=latex_dir / "report.tex",
        pdf_path=latex_dir / "report.pdf",
        compile_log_path=latex_dir / "compile.log",
        manifest_path=latex_dir / "manifest.json",
    )


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _load_chapter_payloads(output_root: Path, report_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    chapters: List[Dict[str, Any]] = []
    for chapter_ref in report_payload.get("chapters") or []:
        if not isinstance(chapter_ref, dict):
            continue
        chapter_id = int(chapter_ref.get("chapter_id") or 0)
        md_rel = str(chapter_ref.get("path") or "").strip()
        meta_rel = str(chapter_ref.get("meta_path") or "").strip()
        if not md_rel or not meta_rel:
            continue
        md_path = output_root / md_rel
        meta_path = output_root / meta_rel
        chapter_meta = _read_json(meta_path) if meta_path.exists() else {}
        chapter_markdown = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        chapters.append(
            {
                "chapter_id": chapter_id,
                "chapter_path": md_path,
                "chapter_meta_path": meta_path,
                "chapter_markdown": chapter_markdown,
                "chapter_meta": chapter_meta,
            }
        )
    chapters.sort(key=lambda row: int(row.get("chapter_id") or 0))
    return chapters


def _render_chapter_section(
    *,
    chapter_payload: Dict[str, Any],
    citation_map: Dict[str, int],
    output_root: Path,
    paths: LatexExportPaths,
    staged_figures: Dict[str, Dict[str, str]],
    staged_tables: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    chapter_meta = dict(chapter_payload.get("chapter_meta") or {})
    chapter_id = int(chapter_payload.get("chapter_id") or 0)
    chapter_title = str(chapter_meta.get("chapter_title") or f"Chapter {chapter_id}").strip() or f"Chapter {chapter_id}"
    chapter_markdown = _sanitize_markdown_artifact_mentions(
        str(chapter_payload.get("chapter_markdown") or ""),
        output_root=output_root,
    )
    figure_paths = [
        str(item).strip()
        for item in (chapter_meta.get("section_figures") or [])
        if str(item).strip()
    ]
    if not figure_paths and _read_bool_env("REPORT_LATEX_INFER_FIGURES_FROM_MARKDOWN", default=False):
        figure_paths = _infer_figure_paths_from_markdown(
            chapter_markdown,
            output_root=output_root,
            max_figures=3,
        )
    table_paths = [
        str(item).strip()
        for item in (chapter_meta.get("section_tables") or [])
        if str(item).strip()
    ]
    if not table_paths and _read_bool_env("REPORT_LATEX_INFER_TABLES_FROM_MARKDOWN", default=False):
        table_paths = _infer_table_paths_from_markdown(
            chapter_markdown,
            output_root=output_root,
            max_tables=3,
        )

    section_lines = [f"\\section{{{_escape_latex(chapter_title)}}}"]
    section_lines.extend(_markdown_to_latex_blocks(chapter_markdown, citation_map))

    staged_figure_rows: List[str] = []
    composite_path = str(chapter_meta.get("composite_figure") or "").strip()
    composite_caption = str(chapter_meta.get("composite_caption") or "").strip()
    for figure_path in figure_paths:
        caption_override = composite_caption if composite_path and figure_path == composite_path and composite_caption else None
        figure_tex, figure_meta = _stage_and_render_figure(
            figure_path=figure_path,
            output_root=output_root,
            paths=paths,
            staged_figures=staged_figures,
            caption_override=caption_override,
        )
        if figure_tex:
            staged_figure_rows.append(figure_tex)
        if figure_meta:
            staged_figures.setdefault(figure_path, figure_meta)
    if staged_figure_rows:
        section_lines.append("")
        section_lines.extend(staged_figure_rows)

    table_rows: List[str] = []
    for table_path in table_paths:
        table_tex, table_meta = _stage_and_render_table(
            table_path=table_path,
            output_root=output_root,
            paths=paths,
        )
        if table_tex:
            table_rows.append(table_tex)
        if table_meta:
            staged_tables.append(table_meta)
    if table_rows:
        section_lines.append("")
        section_lines.extend(table_rows)

    chapter_summary = {
        "chapter_id": chapter_id,
        "chapter_title": chapter_title,
        "role": str(chapter_meta.get("chapter_role") or "other"),
        "figure_mode": str(chapter_meta.get("figure_mode") or "").strip(),
        "figure_count": len(figure_paths),
        "table_count": len(table_paths),
        "citation_count": len(chapter_meta.get("citation_map") or {}),
    }
    return "\n".join(line for line in section_lines if line is not None).strip(), chapter_summary


def _render_appendix_figures(
    *,
    appendix_figures: List[str],
    output_root: Path,
    paths: LatexExportPaths,
    staged_figures: Dict[str, Dict[str, str]],
) -> Tuple[str, Dict[str, Any]]:
    rows: List[str] = []
    count = 0
    for figure_path in appendix_figures:
        if str(figure_path or "").strip() in staged_figures:
            continue
        figure_tex, figure_meta = _stage_and_render_figure(
            figure_path=str(figure_path),
            output_root=output_root,
            paths=paths,
            staged_figures=staged_figures,
            appendix_mode=True,
        )
        if figure_tex:
            if not rows:
                rows.append("\\appendix")
                rows.append("\\section{Figure Appendix}")
            rows.append(figure_tex)
            count += 1
        if figure_meta:
            staged_figures.setdefault(str(figure_path), figure_meta)
    return "\n".join(rows).strip(), {"figure_count": count}


def _infer_table_paths_from_markdown(
    markdown_text: str,
    *,
    output_root: Path,
    max_tables: int,
) -> List[str]:
    pattern = re.compile(r"(?P<path>[A-Za-z0-9_./\\-]+\.(?:csv|tsv))", flags=re.IGNORECASE)
    ordered: List[str] = []
    seen: set[str] = set()
    for match in pattern.finditer(str(markdown_text or "")):
        raw_path = str(match.group("path") or "").strip()
        normalized, source_path = _resolve_output_artifact_path(output_root, raw_path)
        if not normalized or source_path is None or not source_path.exists():
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(normalized)
        if len(ordered) >= max(1, int(max_tables)):
            break
    return ordered


def _stage_and_render_figure(
    *,
    figure_path: str,
    output_root: Path,
    paths: LatexExportPaths,
    staged_figures: Dict[str, Dict[str, str]],
    appendix_mode: bool = False,
    caption_override: Optional[str] = None,
) -> Tuple[str, Optional[Dict[str, str]]]:
    normalized, source_path = _resolve_output_artifact_path(output_root, figure_path)
    if not normalized or source_path is None:
        return "", None
    normalized, source_path = _prefer_latex_compatible_figure_variant(
        output_root=output_root,
        normalized=normalized,
        source_path=source_path,
    )
    existing = staged_figures.get(normalized)
    if existing:
        staged_rel = existing.get("staged_path", "")
        return _figure_environment(staged_rel, normalized, appendix_mode=appendix_mode, caption_override=caption_override), None

    if not source_path.exists() or not source_path.is_file():
        logger.warning("Skip missing figure during LaTeX export: %s", source_path)
        return "", {
            "source_path": normalized,
            "staged_path": "",
            "status": "missing",
        }

    target_name = _safe_stage_name(normalized)
    target_path = paths.figures_dir / target_name
    if source_path.resolve() != target_path.resolve():
        shutil.copy2(source_path, target_path)
    relative_path = target_path.relative_to(paths.latex_dir).as_posix()
    meta = {
        "source_path": normalized,
        "staged_path": relative_path,
        "status": "staged",
    }
    return _figure_environment(relative_path, normalized, appendix_mode=appendix_mode, caption_override=caption_override), meta


def _stage_and_render_table(
    *,
    table_path: str,
    output_root: Path,
    paths: LatexExportPaths,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    normalized, source_path = _resolve_output_artifact_path(output_root, table_path)
    if not normalized or source_path is None:
        return "", None
    meta: Dict[str, Any] = {
        "source_path": normalized,
        "status": "missing",
        "preview_rows": 0,
        "preview_cols": 0,
        "staged_path": "",
    }
    if not source_path.exists() or not source_path.is_file():
        return _table_path_fallback(normalized), meta

    suffix = source_path.suffix.lower()
    if suffix not in {".csv", ".tsv"}:
        meta["status"] = "path_only"
        return _table_path_fallback(normalized), meta

    delimiter = "," if suffix == ".csv" else "\t"
    preview = _read_table_preview(source_path, delimiter=delimiter, max_rows=5, max_cols=6)
    if not preview:
        meta["status"] = "path_only"
        return _table_path_fallback(normalized), meta

    meta["status"] = "preview"
    meta["preview_rows"] = max(len(preview) - 1, 0)
    meta["preview_cols"] = len(preview[0]) if preview else 0
    staged_path = paths.tables_dir / _safe_stage_name(normalized).replace(source_path.suffix, ".json")
    staged_path.write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["staged_path"] = staged_path.relative_to(paths.latex_dir).as_posix()
    return _table_environment(normalized, preview), meta


def _read_table_preview(
    path: Path,
    *,
    delimiter: str,
    max_rows: int,
    max_cols: int,
) -> List[List[str]]:
    rows: List[List[str]] = []
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            for row_index, row in enumerate(reader):
                clipped = [_normalize_table_preview_cell(cell) for cell in list(row)[:max_cols]]
                rows.append(clipped)
                if row_index >= max_rows:
                    break
    except UnicodeDecodeError:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            for row_index, row in enumerate(reader):
                clipped = [_normalize_table_preview_cell(cell) for cell in list(row)[:max_cols]]
                rows.append(clipped)
                if row_index >= max_rows:
                    break
    except Exception as exc:
        logger.warning("Failed to read table preview for %s: %s", path, exc)
        return []
    return [row for row in rows if row]


def _normalize_table_preview_cell(value: Any) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return ""
    numeric = _format_numeric_table_value(text)
    if numeric is not None:
        return numeric
    if len(text) > 44:
        return text[:41].rstrip() + "..."
    return text


def _format_numeric_table_value(text: str) -> Optional[str]:
    normalized = str(text or "").strip().replace(",", "")
    if not normalized:
        return None
    if normalized.lower() in {"nan", "inf", "+inf", "-inf"}:
        return normalized
    try:
        value = float(normalized)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return normalized
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude >= 1e4 or magnitude < 1e-3:
        return f"{value:.3e}"
    if magnitude >= 100:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if magnitude >= 1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _infer_table_column_kinds(rows: List[List[str]]) -> List[str]:
    if not rows:
        return []
    col_count = max(len(row) for row in rows if row)
    kinds: List[str] = []
    body_rows = rows[1:] if len(rows) > 1 else []
    for col_index in range(col_count):
        non_empty = 0
        numeric = 0
        for row in body_rows:
            if col_index >= len(row):
                continue
            cell = str(row[col_index] or "").strip()
            if not cell:
                continue
            non_empty += 1
            if _format_numeric_table_value(cell) is not None:
                numeric += 1
        kinds.append("numeric" if non_empty and numeric >= max(1, math.ceil(non_empty * 0.6)) else "text")
    return kinds


def _build_table_column_spec(col_count: int, column_kinds: List[str]) -> str:
    if col_count <= 0:
        return "p{0.92\\linewidth}"
    numeric_count = sum(1 for kind in column_kinds[:col_count] if kind == "numeric")
    text_count = max(col_count - numeric_count, 0)

    if text_count == 0:
        numeric_width = min(0.92 / max(col_count, 1), 0.2)
        return "".join(
            f">{{\\raggedleft\\arraybackslash}}p{{{numeric_width:.3f}\\linewidth}}"
            for _ in range(col_count)
        )

    numeric_width = 0.14 if col_count <= 4 else 0.12
    total_numeric = numeric_width * numeric_count
    remaining = max(0.92 - total_numeric, 0.18)
    text_width = max(min(remaining / text_count, 0.36), 0.12)

    specs: List[str] = []
    for index in range(col_count):
        kind = column_kinds[index] if index < len(column_kinds) else "text"
        if kind == "numeric":
            specs.append(f">{{\\raggedleft\\arraybackslash}}p{{{numeric_width:.3f}\\linewidth}}")
        else:
            specs.append(f">{{\\raggedright\\arraybackslash}}p{{{text_width:.3f}\\linewidth}}")
    return "".join(specs)


def _render_document(
    *,
    title: str,
    generated_at: str,
    sections: List[str],
    bibliography_tex: str,
) -> str:
    header_meta = []
    if generated_at:
        header_meta.append(f"Generated at: {_escape_latex(generated_at)}")
    header_block = "\\\\\n".join(header_meta)
    body = "\n\n".join(section for section in sections if section.strip())
    font_setup = "\n".join(
        [
            r"\defaultfontfeatures{Ligatures=TeX,Scale=MatchLowercase}",
            r"\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{}",
            r"\IfFontExistsTF{Arial}{\setsansfont{Arial}}{}",
            r"\IfFontExistsTF{Consolas}{\setmonofont{Consolas}}{}",
            r"\IfFontExistsTF{Noto Serif SC}{\setCJKmainfont{Noto Serif SC}}{"
            r"\IfFontExistsTF{SimSun}{\setCJKmainfont{SimSun}}{}}",
            r"\IfFontExistsTF{Microsoft YaHei}{\setCJKsansfont{Microsoft YaHei}}{}",
        ]
    )
    return (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[a4paper,margin=1in]{geometry}\n"
        "\\usepackage{fontspec}\n"
        "\\usepackage{xeCJK}\n"
        "\\usepackage{float}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{array}\n"
        "\\usepackage{hyperref}\n"
        "\\usepackage{caption}\n"
        "\\usepackage{parskip}\n"
        "\\usepackage{xcolor}\n"
        f"{font_setup}\n"
        "\\hypersetup{colorlinks=true,linkcolor=black,urlcolor=blue}\n"
        "\\emergencystretch=2em\n"
        "\\begin{document}\n"
        f"\\begin{{center}}\\LARGE\\textbf{{{_escape_latex(title)}}}\\\\[6pt]\n"
        f"\\normalsize {header_block or ''}\\end{{center}}\n\n"
        f"{body}\n\n"
        f"{bibliography_tex}\n"
        "\\end{document}\n"
    )


def _render_bibliography(entries: List[Dict[str, Any]]) -> str:
    if not entries:
        return ""
    rows = ["\\section*{References}", "\\begin{enumerate}"]
    for entry in entries:
        rows.append(f"\\item {_bibliography_entry_to_latex(entry)}")
    rows.append("\\end{enumerate}")
    return "\n".join(rows)


def _bibliography_entry_to_latex(entry: Dict[str, Any]) -> str:
    formatted = str(entry.get("formatted_text") or "").strip()
    if not formatted:
        formatted = _compose_reference_text(entry)
    url = str(entry.get("url") or "").strip()
    if not url:
        return _escape_latex(formatted)
    without_url = formatted.replace(url, "").strip().rstrip(".")
    prefix = _escape_latex(without_url) if without_url else ""
    url_tex = _render_breakable_url(url)
    return f"{prefix}.\\\\{url_tex}" if prefix else url_tex


def _compose_reference_text(entry: Dict[str, Any]) -> str:
    authors = ", ".join(str(x).strip() for x in (entry.get("authors") or []) if str(x).strip())
    title = str(entry.get("title") or "").strip()
    venue = str(entry.get("venue") or "").strip()
    year = str(entry.get("year") or "").strip()
    doi = str(entry.get("doi") or "").strip()
    url = str(entry.get("url") or "").strip()
    parts = [part for part in [authors, title, venue, year] if part]
    ref = ". ".join(parts)
    if doi:
        ref = f"{ref}. DOI: {doi}" if ref else f"DOI: {doi}"
    if url:
        ref = f"{ref}. {url}" if ref else url
    return ref


def _render_breakable_url(url: str) -> str:
    escaped = _escape_latex(url)
    escaped = re.sub(r"([/._:=?#&%-])", r"\1\\allowbreak{}", escaped)
    return "{\\raggedright\\ttfamily\\small\\hspace{0pt}" + escaped + "\\par}"


def _markdown_to_latex_blocks(markdown_text: str, citation_map: Dict[str, int]) -> List[str]:
    normalized = str(markdown_text or "").replace("\r\n", "\n").strip()
    if not normalized:
        return []
    blocks = [block.strip() for block in re.split(r"\n\s*\n", normalized) if block.strip()]
    return [_markdown_block_to_latex(block, citation_map) for block in blocks]


def _markdown_block_to_latex(block: str, citation_map: Dict[str, int]) -> str:
    stripped = block.strip()
    if stripped.startswith("#"):
        level = len(stripped) - len(stripped.lstrip("#"))
        title = stripped[level:].strip()
        commands = {1: "section", 2: "subsection", 3: "subsubsection"}
        command = commands.get(level, "paragraph")
        return f"\\{command}{{{_escape_latex(title)}}}"
    if all(line.lstrip().startswith(("- ", "* ")) for line in stripped.splitlines()):
        items = ["\\begin{itemize}"]
        for line in stripped.splitlines():
            item = line.lstrip()[2:].strip()
            items.append(f"\\item {_markdown_inline_to_latex(item, citation_map)}")
        items.append("\\end{itemize}")
        return "\n".join(items)
    paragraph = " ".join(line.strip() for line in stripped.splitlines())
    return _markdown_inline_to_latex(paragraph, citation_map)


def _markdown_inline_to_latex(text: str, citation_map: Dict[str, int]) -> str:
    placeholders: Dict[str, str] = {}

    def stash(value: str) -> str:
        token = f"__LATEX_TOKEN_{len(placeholders)}__"
        placeholders[token] = value
        return token

    converted = str(text or "")

    def replace_card(match: re.Match[str]) -> str:
        note_id = str(match.group(1) or "").strip()
        index = citation_map.get(note_id)
        if index is None:
            return ""
        return stash(f"[{index}]")

    converted = re.sub(r"\[Card\s+([A-Za-z0-9_]+)\]", replace_card, converted)
    converted = re.sub(r"\[(drp_[A-Za-z0-9]+)\]", replace_card, converted)

    def replace_code(match: re.Match[str]) -> str:
        value = str(match.group(1) or "")
        return stash(f"\\texttt{{{_escape_latex(value)}}}")

    converted = re.sub(r"`([^`]+)`", replace_code, converted)

    def replace_path(match: re.Match[str]) -> str:
        value = str(match.group(0) or "")
        return stash(f"\\texttt{{{_escape_latex(value)}}}")

    converted = re.sub(
        r"(?<!\w)(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:png|jpg|jpeg|csv|tsv|json|md|npy)(?!\w)",
        replace_path,
        converted,
    )

    converted = _escape_latex(converted)
    for token, value in placeholders.items():
        converted = converted.replace(_escape_latex(token), value)
    return converted


def _escape_latex(text: str) -> str:
    value = str(text or "")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def _escape_latex_table_cell(text: str) -> str:
    escaped = _escape_latex(text)
    if escaped.startswith("["):
        return "{}" + escaped
    return escaped


def _figure_environment(relative_path: str, source_label: str, *, appendix_mode: bool = False, caption_override: Optional[str] = None) -> str:
    caption_prefix = "Appendix figure" if appendix_mode else "Figure"
    label = _escape_latex(_prettify_figure_label(source_label))
    path = _escape_latex(relative_path)
    caption_text = _escape_latex(str(caption_override or "").strip()) if str(caption_override or "").strip() else f"{caption_prefix}: {label}"
    return (
        "\\begin{figure}[H]\n"
        "\\centering\n"
        f"\\includegraphics[width=0.92\\linewidth]{{{path}}}\n"
        f"\\caption*{{{caption_text}}}\n"
        "\\end{figure}"
    )


def _table_environment(source_label: str, rows: List[List[str]]) -> str:
    normalized_rows = [
        [_normalize_table_preview_cell(cell) for cell in row]
        for row in rows
    ]
    header = normalized_rows[0]
    body_rows = normalized_rows[1:]
    col_count = max(len(header), 1)
    column_kinds = _infer_table_column_kinds(normalized_rows)
    column_spec = _build_table_column_spec(col_count, column_kinds)
    rendered = [
        "\\begin{table}[H]",
        "\\centering",
        f"\\caption*{{Table preview: \\texttt{{{_escape_latex(source_label)}}}}}",
        "\\begingroup",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\renewcommand{\\arraystretch}{1.15}",
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        " & ".join(_escape_latex_table_cell(cell) for cell in header) + r" \\",
        "\\midrule",
    ]
    for row in body_rows:
        padded = row + [""] * (col_count - len(row))
        rendered.append(" & ".join(_escape_latex_table_cell(cell) for cell in padded[:col_count]) + r" \\")
    rendered.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\endgroup",
            "\\end{table}",
        ]
    )
    return "\n".join(rendered)


def _table_path_fallback(source_label: str) -> str:
    return "\\paragraph{}Table artifact: " + f"\\texttt{{{_escape_latex(source_label)}}}"


def _safe_stage_name(source_path: str) -> str:
    source = str(source_path or "").replace("\\", "/").strip()
    name = Path(source).name
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem).strip("._") or "artifact"
    suffix = Path(name).suffix or ".bin"
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{digest}{suffix}"


def _prettify_figure_label(path_text: str) -> str:
    stem = Path(str(path_text or "")).stem
    text = re.sub(r"[_\-]+", " ", stem).strip()
    text = re.sub(r"\s+", " ", text)
    return text.title() if text else "Figure"


def _infer_figure_paths_from_markdown(
    markdown_text: str,
    *,
    output_root: Path,
    max_figures: int = 3,
) -> List[str]:
    content_lower = str(markdown_text or "").lower()
    results_dir = output_root / "results"
    if not results_dir.exists():
        return []
    candidates = sorted(
        [
            path.relative_to(output_root).as_posix()
            for path in results_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp"}
        ]
    )
    ranked: List[Tuple[int, str]] = []
    stopwords = {"results", "result", "figure", "plot", "image", "chart", "output"}
    for rel_path in candidates:
        basename = Path(rel_path).name.lower()
        stem = Path(rel_path).stem.lower()
        direct_hits = [
            pos
            for pos in [
                content_lower.find(rel_path.lower()),
                content_lower.find(basename),
                content_lower.find(stem),
            ]
            if pos >= 0
        ]
        if direct_hits:
            ranked.append((min(direct_hits), rel_path))
            continue
        tokens = [tok for tok in re.split(r"[_\-\s]+", stem) if len(tok) >= 3 and tok not in stopwords]
        token_hits = sum(1 for tok in tokens if tok in content_lower)
        if token_hits > 0:
            ranked.append((10**9 - token_hits * 1000, rel_path))
    ranked.sort(key=lambda item: (item[0], item[1].lower()))
    ordered: List[str] = []
    seen: set[str] = set()
    for _, rel_path in ranked:
        key = rel_path.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(rel_path)
        if len(ordered) >= max_figures:
            break
    return ordered


def _sanitize_markdown_artifact_mentions(markdown_text: str, *, output_root: Path) -> str:
    text = str(markdown_text or "")
    if not text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        raw_path = match.group(0)
        normalized, resolved = _resolve_output_artifact_path(output_root, raw_path)
        if not normalized or resolved is None or not resolved.exists():
            return raw_path
        return _prettify_figure_label(normalized)

    pattern = re.compile(r"results/[A-Za-z0-9_.\-]+\.(?:png|jpg|jpeg|svg|pdf|webp)", flags=re.IGNORECASE)
    return pattern.sub(_replace, text)


def _resolve_output_artifact_path(output_root: Path, raw_path: str) -> Tuple[str, Optional[Path]]:
    normalized = str(raw_path or "").replace("\\", "/").strip()
    if not normalized:
        return "", None

    candidate = Path(normalized)
    if candidate.is_absolute():
        try:
            relative = candidate.resolve().relative_to(output_root.resolve()).as_posix()
            return relative, candidate.resolve()
        except Exception as exc:
            logger.debug("_resolve_output_artifact_path: suppressed error: %s", exc)
            return normalized, candidate.resolve()

    output_root_name = output_root.name.strip("/")
    prefixed = f"{output_root_name}/"
    if normalized.startswith(prefixed):
        normalized = normalized[len(prefixed) :]

    source_path = output_root / normalized
    if source_path.exists():
        return normalized, source_path

    # Some upstream metadata can include the full output-root-relative path,
    # e.g. "test_output_x/results/foo.tsv". Strip that prefix when present.
    for marker in ("/results/", "/report/", "/scripts/", "/evidence/", "/node_"):
        idx = normalized.find(marker)
        if idx > 0:
            trimmed = normalized[idx + 1 :]
            trimmed_path = output_root / trimmed
            if trimmed_path.exists():
                return trimmed, trimmed_path

    return normalized, source_path


def _dedupe_table_entries(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str, str]] = set()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        key = (
            str(row.get("source_path") or "").strip(),
            str(row.get("status") or "").strip(),
            str(row.get("staged_path") or "").strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(dict(row))
    return deduped


def _prefer_latex_compatible_figure_variant(
    *,
    output_root: Path,
    normalized: str,
    source_path: Path,
) -> Tuple[str, Path]:
    if source_path.suffix.lower() != ".svg":
        return normalized, source_path

    stem = source_path.with_suffix("")
    for suffix in (".pdf", ".png", ".jpg", ".jpeg", ".webp"):
        candidate = stem.with_suffix(suffix)
        if candidate.exists() and candidate.is_file():
            try:
                rel = candidate.relative_to(output_root).as_posix()
            except Exception:
                rel = candidate.as_posix()
            return rel, candidate
    return normalized, source_path


def _compile_with_tectonic(paths: LatexExportPaths, compiler_path: str) -> Tuple[str, str, Optional[str]]:
    command = [
        compiler_path,
        "--outdir",
        ".",
        paths.tex_path.name,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(paths.latex_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except Exception as exc:
        return "compile_failed", f"Failed to invoke tectonic: {exc}", str(exc)

    stdout = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
    if completed.returncode == 0 and paths.pdf_path.exists():
        return "compiled", stdout.strip(), None
    error = f"Tectonic exited with code {completed.returncode}"
    return "compile_failed", stdout.strip() or error, error
