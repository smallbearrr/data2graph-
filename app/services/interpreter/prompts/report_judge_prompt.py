"""Prompt templates for chapter/global report judge and rewrite."""

from __future__ import annotations

import json
from typing import Any, Dict, List


def _trim_text(value: str, max_chars: int) -> str:
    text = str(value or "")
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def _to_json_text(value: Any, max_chars: int) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2)
    except Exception:
        text = str(value)
    return _trim_text(text, max_chars=max_chars)


def build_chapter_judge_prompt(
    *,
    task_title: str,
    task_description: str,
    chapter_id: int,
    chapter_title: str,
    chapter_role: str,
    content_markdown: str,
    notes_content: List[Dict[str, Any]],
    citation_audit: Dict[str, Any],
    policy_violations: List[Dict[str, Any]],
    style_profile: Dict[str, Any],
) -> str:
    notes_json = _to_json_text(notes_content, max_chars=60000)
    citation_json = _to_json_text(citation_audit, max_chars=12000)
    policy_json = _to_json_text(policy_violations, max_chars=12000)
    style_json = _to_json_text(style_profile, max_chars=4000)
    chapter_text = _trim_text(content_markdown, max_chars=70000)

    return f"""You are a strict scientific report quality judge.

Task title: {task_title}
Task description: {task_description}

Current chapter:
- chapter_id: {chapter_id}
- chapter_title: {chapter_title}
- chapter_role: {chapter_role}

Style profile:
{style_json}

Allowed evidence cards for this chapter (JSON):
{notes_json}

Chapter markdown to evaluate:
{chapter_text}

Existing citation audit:
{citation_json}

Existing policy violations:
{policy_json}

Evaluate the chapter across exactly 4 dimensions (0-100):
1. faithfulness: whether claims are grounded in provided evidence and avoid hallucinations.
2. citation_integrity: whether quantitative and critical claims are properly cited.
3. readability: scientific clarity, concise expression, and narrative flow.
4. structure_completeness: chapter role fit and section-level completeness.

Return STRICT JSON only:
{{
  "dimension_scores": {{
    "faithfulness": 0,
    "citation_integrity": 0,
    "readability": 0,
    "structure_completeness": 0
  }},
  "overall_score": 0,
  "critical_issues": ["issue 1", "issue 2"],
  "rewrite_suggestions": ["suggestion 1", "suggestion 2"],
  "confidence": 0.0
}}

Rules:
- Do not output markdown/code fences.
- Do not include any keys outside this schema.
- Keep `critical_issues` and `rewrite_suggestions` actionable.
"""


def build_chapter_rewrite_prompt(
    *,
    task_title: str,
    task_description: str,
    chapter_title: str,
    chapter_role: str,
    current_content_markdown: str,
    critical_issues: List[str],
    rewrite_suggestions: List[str],
    policy_violations: List[Dict[str, Any]],
) -> str:
    issues_text = _to_json_text(critical_issues, max_chars=6000)
    suggestions_text = _to_json_text(rewrite_suggestions, max_chars=8000)
    policy_text = _to_json_text(policy_violations, max_chars=10000)
    current_text = _trim_text(current_content_markdown, max_chars=70000)

    return f"""You are revising one chapter of a scientific Experimental Results section.

Task title: {task_title}
Task description: {task_description}

Chapter:
- title: {chapter_title}
- role: {chapter_role}

Current chapter content:
{current_text}

Critical issues to fix:
{issues_text}

Rewrite suggestions:
{suggestions_text}

Existing policy violations:
{policy_text}

Return STRICT JSON only:
{{
  "content_markdown": "revised chapter markdown body only"
}}

Rules:
- Keep scientific and evidence-grounded tone.
- Do not add claims not supported by allowed evidence.
- Do not output code fences.
- Do not prepend chapter title heading.
"""


def build_global_judge_prompt(
    *,
    task_title: str,
    task_description: str,
    report_markdown: str,
    chapter_judge_results: List[Dict[str, Any]],
    citation_totals: Dict[str, Any],
    rhetoric_totals: Dict[str, Any],
    figure_usage: Dict[str, Any],
) -> str:
    report_text = _trim_text(report_markdown, max_chars=120000)
    chapter_json = _to_json_text(chapter_judge_results, max_chars=18000)
    citation_json = _to_json_text(citation_totals, max_chars=6000)
    rhetoric_json = _to_json_text(rhetoric_totals, max_chars=6000)
    figure_json = _to_json_text(figure_usage, max_chars=6000)

    return f"""You are a strict global judge for a scientific Experimental Results report.

Task title: {task_title}
Task description: {task_description}

Full report markdown:
{report_text}

Chapter-level judge results:
{chapter_json}

Citation audit totals:
{citation_json}

Rhetoric audit totals:
{rhetoric_json}

Figure usage summary:
{figure_json}

Evaluate the whole report across exactly 4 dimensions (0-100):
1. faithfulness
2. citation_integrity
3. readability
4. structure_completeness

Return STRICT JSON only:
{{
  "dimension_scores": {{
    "faithfulness": 0,
    "citation_integrity": 0,
    "readability": 0,
    "structure_completeness": 0
  }},
  "overall_score": 0,
  "document_level_issues": ["issue 1", "issue 2"],
  "priority_fix_order": ["fix 1", "fix 2"],
  "confidence": 0.0
}}

Rules:
- Do not output markdown/code fences.
- Do not include keys outside schema.
- Keep issues and fix order specific and actionable.
"""

