from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import logging

logger = logging.getLogger(__name__)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def jobs_root() -> Path:
    path = repo_root() / ".runtime" / "streamlit_jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_root() -> Path:
    path = repo_root() / "output"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_file(job_id: str) -> Path:
    return jobs_root() / f"{job_id}.json"


def job_log_file(job_id: str) -> Path:
    return jobs_root() / f"{job_id}.log"


def read_job(job_id: str) -> Dict[str, Any]:
    return _read_json(job_file(job_id))


def load_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for path in jobs_root().glob("*.json"):
        record = _read_json(path)
        if record:
            jobs.append(refresh_job_record(record))
    jobs.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
    return jobs


def discover_runs(root: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    base = Path(root).resolve() if root else output_root()
    if not base.exists():
        return []
    runs: List[Dict[str, Any]] = []
    for run_dir in sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        report_json = run_dir / "report" / "report.json"
        report_md = run_dir / "report.md"
        research_manifest = run_dir / "research" / "research_manifest.json"
        latex_manifest = run_dir / "report_latex" / "manifest.json"
        payload = _read_json(report_json) if report_json.exists() else {}
        latex_payload = _read_json(latex_manifest) if latex_manifest.exists() else {}
        report_binding = dict(payload.get("report_binding") or {}) if isinstance(payload, dict) else {}
        generated_at = str(payload.get("generated_at") or "").strip() if isinstance(payload, dict) else ""
        updated_at = generated_at or datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat()
        title = (
            str(payload.get("plan_title") or "").strip()
            or str(report_binding.get("plan_title") or "").strip()
            or str(payload.get("task_title") or "").strip()
            or str(report_binding.get("task_title") or "").strip()
            or str(payload.get("report_node_name") or "").strip()
            or str(report_binding.get("report_node_name") or "").strip()
            or run_dir.name
        )
        task_count = sum(1 for _ in run_dir.glob("node_*/node_output.json"))
        runs.append(
            {
                "name": run_dir.name,
                "path": str(run_dir),
                "title": title,
                "updated_at": updated_at,
                "generated_at": generated_at,
                "task_count": task_count,
                "plan_id": payload.get("plan_id") or report_binding.get("plan_id"),
                "plan_title": payload.get("plan_title") or report_binding.get("plan_title"),
                "task_title": payload.get("task_title") or report_binding.get("task_title"),
                "report_node_name": payload.get("report_node_name") or report_binding.get("report_node_name"),
                "has_report": report_json.exists(),
                "has_public_report": report_md.exists(),
                "has_research": research_manifest.exists(),
                "has_pdf": bool((run_dir / "report_latex" / "report.pdf").exists()),
                "chapter_count": len(payload.get("chapters") or []) if isinstance(payload, dict) else 0,
                "bibliography_count": len(payload.get("bibliography_entries") or []) if isinstance(payload, dict) else 0,
                "latex_status": str(latex_payload.get("status") or "") if isinstance(latex_payload, dict) else "",
            }
        )
    runs.sort(
        key=lambda row: (
            str(row.get("updated_at") or ""),
            str(row.get("name") or ""),
        ),
        reverse=True,
    )
    return runs


def load_run_workspace(run: str | Path | Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(run, dict):
        run_path = Path(str(run.get("path") or "")).resolve()
        run_summary = dict(run)
    else:
        run_path = Path(run).resolve()
        run_summary = {"name": run_path.name, "path": str(run_path)}
    report_json = _read_json(run_path / "report" / "report.json")
    pipeline_meta = _read_json(run_path / "report" / "report_pipeline_meta.json")
    research_manifest = _read_json(run_path / "research" / "research_manifest.json")
    latex_manifest = _read_json(run_path / "report_latex" / "manifest.json")
    tasks = _build_run_task_index(
        run_path=run_path,
        report_payload=report_json,
        pipeline_meta=pipeline_meta,
        research_manifest=research_manifest,
        latex_manifest=latex_manifest,
    )
    report_binding = _resolve_report_binding(
        report_payload=report_json,
        pipeline_meta=pipeline_meta,
        tasks=tasks,
    )
    report_task = next((task for task in tasks if task.get("is_report_task")), None)
    return {
        "run": run_summary,
        "run_path": str(run_path),
        "report": report_json,
        "report_pipeline_meta": pipeline_meta,
        "research_manifest": research_manifest,
        "latex_manifest": latex_manifest,
        "report_binding": report_binding,
        "report_task": report_task,
        "tasks": tasks,
    }


def launch_job(
    *,
    mode: str,
    plan_title: str,
    data_dir: str,
    output_dir: str,
    llm_provider: str,
    interpreter_type: str,
    readme_filenames: Optional[List[str]] = None,
    plan_id: Optional[int] = None,
    report_node_id: Optional[int] = None,
    force_rerun: bool = True,
) -> Dict[str, Any]:
    normalized_interpreter_type = str(interpreter_type or "crewai_code").strip() or "crewai_code"
    if normalized_interpreter_type.lower() in {"crewai", "crewai_code"}:
        normalized_interpreter_type = "crewai_code"
    job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    job_path = job_file(job_id)
    log_path = job_log_file(job_id)
    resolved_output_dir = Path(output_dir).resolve() if not Path(output_dir).is_absolute() else Path(output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    command = _build_job_command(
        mode=mode,
        job_path=job_path,
        plan_title=plan_title,
        data_dir=data_dir,
        output_dir=str(resolved_output_dir),
        llm_provider=llm_provider,
        interpreter_type=normalized_interpreter_type,
        readme_filenames=readme_filenames or [],
        plan_id=plan_id,
        report_node_id=report_node_id,
        force_rerun=force_rerun,
    )
    created_at = datetime.now().isoformat()
    record = {
        "job_id": job_id,
        "mode": mode,
        "status": "queued",
        "created_at": created_at,
        "updated_at": created_at,
        "command": command,
        "cwd": str(repo_root()),
        "log_path": str(log_path),
        "output_dir": str(resolved_output_dir),
        "params": {
            "plan_title": plan_title,
            "data_dir": data_dir,
            "llm_provider": llm_provider,
            "interpreter_type": normalized_interpreter_type,
            "readme_filenames": list(readme_filenames or []),
            "plan_id": plan_id,
            "report_node_id": report_node_id,
            "force_rerun": bool(force_rerun),
        },
    }
    _write_json(job_path, record)

    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    env = os.environ.copy()
    repo_root_str = str(repo_root())
    current_pythonpath = str(env.get("PYTHONPATH") or "").strip()
    pythonpath_parts = [part for part in current_pythonpath.split(os.pathsep) if part]
    if repo_root_str not in pythonpath_parts:
        env["PYTHONPATH"] = os.pathsep.join([repo_root_str, *pythonpath_parts]) if pythonpath_parts else repo_root_str
    with open(log_path, "a", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=str(repo_root()),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            env=env,
        )

    record["pid"] = process.pid
    record["status"] = "running"
    record["started_at"] = datetime.now().isoformat()
    record["updated_at"] = datetime.now().isoformat()
    _write_json(job_path, record)
    return record


def refresh_job_record(record: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    job_id = str(record.get("job_id") or "").strip()
    status = str(record.get("status") or "unknown").strip() or "unknown"
    pid = _coerce_int(record.get("pid"))
    if not pid and job_id:
        inferred_pid = _find_runner_pid(job_id)
        if inferred_pid:
            updated = dict(record)
            updated["pid"] = inferred_pid
            updated["status"] = "running"
            updated["updated_at"] = datetime.now().isoformat()
            _write_json(job_file(job_id), updated)
            record = updated
            status = "running"
            pid = inferred_pid
    if status in {"completed", "failed", "cancelled"}:
        return record
    alive = bool(pid and psutil.pid_exists(pid))
    if alive:
        return record
    output_dir = Path(str(record.get("output_dir") or "")).resolve()
    report_json = output_dir / "report" / "report.json"
    updated = dict(record)
    updated["updated_at"] = datetime.now().isoformat()
    if report_json.exists():
        updated["status"] = "completed"
        updated.setdefault("finished_at", datetime.now().isoformat())
    else:
        updated["status"] = "failed"
        updated.setdefault("finished_at", datetime.now().isoformat())
        updated.setdefault("error", "Job process exited before report artifacts were detected.")
    if job_id:
        _write_json(job_file(job_id), updated)
    return updated


def update_job_record(job_id: str, **changes: Any) -> Dict[str, Any]:
    current = read_job(job_id)
    current.update(changes)
    current["updated_at"] = datetime.now().isoformat()
    _write_json(job_file(job_id), current)
    return current


def read_job_log(job_id: str, *, max_chars: int = 50000) -> str:
    path = job_log_file(job_id)
    if not path.exists():
        return ""
    raw = path.read_text(encoding="utf-8", errors="replace")
    return raw[-max_chars:]


def _build_job_command(
    *,
    mode: str,
    job_path: Path,
    plan_title: str,
    data_dir: str,
    output_dir: str,
    llm_provider: str,
    interpreter_type: str,
    readme_filenames: List[str],
    plan_id: Optional[int],
    report_node_id: Optional[int],
    force_rerun: bool,
) -> List[str]:
    command = [
        sys.executable,
        "-u",
        str(repo_root() / "scripts" / "streamlit_job_runner.py"),
        mode,
        "--job-file",
        str(job_path),
        "--plan-title",
        str(plan_title),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--llm-provider",
        str(llm_provider),
        "--interpreter-type",
        str(interpreter_type),
    ]
    for filename in readme_filenames:
        if str(filename).strip():
            command.extend(["--readme-filename", str(filename).strip()])
    if mode == "report-only":
        command.extend(["--plan-id", str(int(plan_id or 0))])
        if report_node_id:
            command.extend(["--report-node-id", str(int(report_node_id))])
        command.extend(["--force-rerun", "1" if force_rerun else "0"])
    return command


def _build_run_task_index(
    *,
    run_path: Path,
    report_payload: Dict[str, Any],
    pipeline_meta: Dict[str, Any],
    research_manifest: Dict[str, Any],
    latex_manifest: Dict[str, Any],
) -> List[Dict[str, Any]]:
    report_binding = _resolve_report_binding(
        report_payload=report_payload,
        pipeline_meta=pipeline_meta,
        tasks=[],
    )
    report_node_id = _coerce_int(report_binding.get("report_node_id"))
    report_task_title = str(report_binding.get("report_node_name") or report_payload.get("task_title") or "").strip()
    tasks: List[Dict[str, Any]] = []
    seen_artifacts: set[str] = set()

    for node_output_path in sorted(run_path.glob("node_*/node_output.json")):
        payload = _read_json(node_output_path)
        if not payload:
            continue
        node_id = _coerce_int(payload.get("node_id")) or 0
        task_type = str(payload.get("task_type") or "").strip().lower()
        is_report_task = bool(
            task_type == "report"
            or (report_node_id is not None and node_id == report_node_id)
            or (report_task_title and str(payload.get("node_name") or "").strip() == report_task_title)
        )
        generated_files = [
            str(item).strip()
            for item in (payload.get("generated_files") or [])
            if str(item).strip()
        ]
        artifacts = _build_artifact_rows(run_path=run_path, relative_paths=generated_files)
        if is_report_task:
            report_extras = [
                "report.md",
                "report_internal.md",
                "report/report.json",
                "report/report_pipeline_meta.json",
                "research/research_manifest.json",
                "report_latex/report.tex",
                "report_latex/report.pdf",
                "report_latex/manifest.json",
                "report_latex/compile.log",
            ]
            composite_rel_paths = [
                path.relative_to(run_path).as_posix()
                for path in sorted((run_path / "report" / "composites").glob("*.png"))
                if path.is_file()
            ]
            artifacts.extend(_build_artifact_rows(run_path=run_path, relative_paths=report_extras + composite_rel_paths))
        deduped_artifacts: List[Dict[str, Any]] = []
        local_seen: set[str] = set()
        for artifact in artifacts:
            key = str(artifact.get("relative_path") or "").strip().lower()
            if not key or key in local_seen:
                continue
            local_seen.add(key)
            seen_artifacts.add(key)
            deduped_artifacts.append(artifact)
        output_summary = payload.get("output_summary") if isinstance(payload.get("output_summary"), dict) else {}
        summary_text = (
            str(output_summary.get("text_response_preview") or "").strip()
            or str(output_summary.get("visualization_analysis") or "").strip()
            or str(output_summary.get("code_description") or "").strip()
            or str(payload.get("node_name") or "").strip()
        )
        tasks.append(
            {
                "node_id": node_id,
                "node_name": str(payload.get("node_name") or "").strip(),
                "task_type": str(payload.get("task_type") or "").strip(),
                "status": str(payload.get("status") or "").strip(),
                "started_at": payload.get("started_at"),
                "completed_at": payload.get("completed_at"),
                "input_summary": payload.get("input_summary") if isinstance(payload.get("input_summary"), dict) else {},
                "output_summary": output_summary,
                "summary": summary_text,
                "generated_files": generated_files,
                "artifacts": deduped_artifacts,
                "artifact_count": len(deduped_artifacts),
                "node_output_path": str(node_output_path),
                "is_report_task": is_report_task,
            }
        )

    report_task = next((task for task in tasks if task.get("is_report_task")), None)
    if report_task:
        report_task["report"] = report_payload
        report_task["report_pipeline_meta"] = pipeline_meta
        report_task["research_manifest"] = research_manifest
        report_task["latex_manifest"] = latex_manifest

    tasks.sort(
        key=lambda row: (
            0 if row.get("is_report_task") else 1,
            int(row.get("node_id") or 0),
        )
    )
    return tasks


def _build_artifact_rows(*, run_path: Path, relative_paths: List[str]) -> List[Dict[str, Any]]:
    artifacts: List[Dict[str, Any]] = []
    for raw in relative_paths:
        rel = str(raw or "").strip()
        if not rel:
            continue
        absolute = run_path / rel
        if not absolute.exists() or not absolute.is_file():
            continue
        artifacts.append(
            {
                "label": absolute.name,
                "relative_path": rel.replace("\\", "/"),
                "path": str(absolute),
                "suffix": absolute.suffix.lower(),
                "size_bytes": int(absolute.stat().st_size),
            }
        )
    return artifacts


def _resolve_report_binding(
    *,
    report_payload: Dict[str, Any],
    pipeline_meta: Dict[str, Any],
    tasks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    payload = {
        "plan_id": report_payload.get("plan_id") or pipeline_meta.get("plan_id"),
        "plan_title": report_payload.get("plan_title"),
        "report_node_id": report_payload.get("report_node_id") or pipeline_meta.get("report_node_id"),
        "report_node_name": report_payload.get("report_node_name") or pipeline_meta.get("report_node_name"),
        "task_title": report_payload.get("task_title"),
        "upstream_node_ids": report_payload.get("upstream_node_ids") or pipeline_meta.get("upstream_node_ids") or [],
        "upstream_node_summaries": report_payload.get("upstream_node_summaries")
        or pipeline_meta.get("upstream_node_summaries")
        or [],
    }
    if isinstance(report_payload.get("report_binding"), dict):
        payload.update({key: value for key, value in dict(report_payload.get("report_binding") or {}).items() if value not in (None, "", [])})
    if isinstance(pipeline_meta.get("report_binding"), dict):
        payload.update({key: value for key, value in dict(pipeline_meta.get("report_binding") or {}).items() if value not in (None, "", [])})
    upstream_ids = [
        int(raw)
        for raw in (payload.get("upstream_node_ids") or [])
        if _coerce_int(raw) is not None
    ]
    existing_summaries = payload.get("upstream_node_summaries") if isinstance(payload.get("upstream_node_summaries"), list) else []
    if upstream_ids and not existing_summaries and tasks:
        task_map = {int(task.get("node_id") or 0): task for task in tasks}
        payload["upstream_node_summaries"] = [
            {
                "node_id": node_id,
                "node_name": str(task_map.get(node_id, {}).get("node_name") or "").strip(),
                "task_type": str(task_map.get(node_id, {}).get("task_type") or "").strip() or None,
                "status": str(task_map.get(node_id, {}).get("status") or "").strip() or None,
                "summary": str(task_map.get(node_id, {}).get("summary") or "").strip(),
                "generated_files": list(task_map.get(node_id, {}).get("generated_files") or []),
                "artifact_count": int(task_map.get(node_id, {}).get("artifact_count") or 0),
            }
            for node_id in upstream_ids
            if node_id in task_map
        ]
    payload["upstream_node_ids"] = upstream_ids
    return payload


def _coerce_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _find_runner_pid(job_id: str) -> Optional[int]:
    marker = str(job_id or "").strip()
    if not marker:
        return None
    try:
        for proc in psutil.process_iter(["pid", "cmdline", "name"]):
            cmdline = proc.info.get("cmdline") or []
            joined = " ".join(str(part) for part in cmdline if part)
            if "streamlit_job_runner.py" in joined and marker in joined:
                return int(proc.info["pid"])
    except Exception as exc:
        logger.debug("_find_runner_pid: suppressed error: %s", exc)
        return None
    return None


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
