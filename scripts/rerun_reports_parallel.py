from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ReportJob:
    run_root: Path
    dataset: str
    output_dir: Path
    db_root: Path
    plan_id: int
    plan_title: str
    report_node_id: int


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _query_plan_rows(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.exists():
        return []
    try:
        with sqlite3.connect(registry_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT id, title, plan_db_path FROM plans ORDER BY id").fetchall()
    except Exception:
        return []
    return [dict(row) for row in rows]


def _runtime_db_roots(run_root: Path, dataset: str) -> list[Path]:
    return [
        run_root / "runtime" / dataset / "databases",
        run_root / "runtime_report_resume" / dataset / "databases",
    ]


def _select_db_root(run_root: Path, dataset: str) -> Path | None:
    for db_root in _runtime_db_roots(run_root, dataset):
        if (db_root / "main" / "plan_registry.db").exists() and (db_root / "plans").exists():
            return db_root
    return None


def _select_plan(db_root: Path, preferred_plan_id: int | None) -> tuple[int, str] | None:
    rows = _query_plan_rows(db_root / "main" / "plan_registry.db")
    if not rows:
        return None
    if preferred_plan_id is not None:
        for row in rows:
            if int(row.get("id") or 0) == int(preferred_plan_id):
                plan_path = db_root / "plans" / str(row.get("plan_db_path") or f"plan_{preferred_plan_id}.sqlite")
                if plan_path.exists():
                    return int(preferred_plan_id), str(row.get("title") or "")
    for row in rows:
        plan_id = int(row.get("id") or 0)
        if plan_id <= 0:
            continue
        plan_path = db_root / "plans" / str(row.get("plan_db_path") or f"plan_{plan_id}.sqlite")
        if plan_path.exists():
            return plan_id, str(row.get("title") or "")
    return None


def _report_node_from_plan_db(plan_db_path: Path) -> int | None:
    if not plan_db_path.exists():
        return None
    try:
        with sqlite3.connect(plan_db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, layer_index, metadata FROM tasks ORDER BY layer_index, id"
            ).fetchall()
    except Exception:
        return None
    candidates: list[tuple[int, int]] = []
    for row in rows:
        try:
            metadata = json.loads(row["metadata"] or "{}")
        except Exception:
            metadata = {}
        if str(metadata.get("task_type") or "").strip().lower() == "report":
            candidates.append((int(row["layer_index"] or 0), int(row["id"] or 0)))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][1]


def _report_node_from_index(index: dict[str, Any]) -> int | None:
    candidates: list[int] = []
    for row in index.get("nodes") or []:
        if str(row.get("task_type") or "").strip().lower() == "report":
            try:
                candidates.append(int(row.get("node_id") or 0))
            except (TypeError, ValueError):
                continue
    return max(candidates) if candidates else None


def discover_report_jobs(run_root: Path | str, datasets: Iterable[str] | None = None) -> list[ReportJob]:
    run_root = Path(run_root).resolve()
    requested = {str(item).strip() for item in (datasets or []) if str(item).strip()}
    output_base = run_root / "qwen_cli_analysis_results"
    if not output_base.exists():
        return []
    jobs: list[ReportJob] = []
    for output_dir in sorted(path for path in output_base.iterdir() if path.is_dir()):
        dataset = output_dir.name
        if requested and dataset not in requested:
            continue
        index = _read_json(output_dir / "node_outputs_index.json")
        preferred_plan_id = None
        try:
            preferred_plan_id = int(index.get("plan_id") or 0) or None
        except (TypeError, ValueError):
            preferred_plan_id = None
        db_root = _select_db_root(run_root, dataset)
        if db_root is None:
            continue
        selected_plan = _select_plan(db_root, preferred_plan_id)
        if selected_plan is None:
            continue
        plan_id, plan_title = selected_plan
        report_node_id = _report_node_from_plan_db(db_root / "plans" / f"plan_{plan_id}.sqlite")
        if report_node_id is None:
            report_node_id = _report_node_from_index(index)
        if report_node_id is None:
            continue
        jobs.append(
            ReportJob(
                run_root=run_root,
                dataset=dataset,
                output_dir=output_dir.resolve(),
                db_root=db_root.resolve(),
                plan_id=plan_id,
                plan_title=plan_title or str(index.get("plan_title") or f"Qwen Agent Benchmark: {dataset}"),
                report_node_id=report_node_id,
            )
        )
    return jobs


def build_report_command(
    job: ReportJob,
    *,
    repo_root: Path,
    python_path: Path,
    threads: int = 4,
) -> tuple[list[str], dict[str, str]]:
    repo_root = Path(repo_root).resolve()
    python_path = Path(python_path)
    data_dir = repo_root / "test_data" / job.dataset
    code = (
        "from app.run_app import AppConfig, run_report_only\n"
        "cfg=AppConfig("
        f"plan_title={job.plan_title!r}, "
        f"data_dir={str(data_dir)!r}, "
        f"output_dir={str(job.output_dir)!r}, "
        "llm_provider='qwen', interpreter_type='acpx', image_max_count=5, max_depth=2"
        ")\n"
        f"run_report_only(cfg, plan_id={job.plan_id}, report_node_id={job.report_node_id}, force_rerun=True)\n"
    )
    output_dir = job.output_dir
    env = {
        "DB_ROOT": str(job.db_root),
        "DATABASE_URL": f"sqlite:///{job.db_root / 'main' / 'plan_registry.db'}",
        "PYTHONPATH": str(repo_root),
        "LLM_PROVIDER": "qwen",
        "ANALYSIS_EXECUTOR_BACKEND": "acpx",
        "FIGURE_VISUAL_AUDIT_ENABLED": "1",
        "PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED": "true",
        "PLAN_EXECUTOR_SKIP_LLM_COMPRESSION": "true",
        "REPORT_PAPER_RESEARCH_ENABLED": "true",
        "REPORT_JUDGE_ENABLED": "true",
        "REPORT_JUDGE_MAX_REPAIR_ROUNDS": "4",
        "OMP_NUM_THREADS": str(max(1, int(threads))),
        "OPENBLAS_NUM_THREADS": str(max(1, int(threads))),
        "MKL_NUM_THREADS": str(max(1, int(threads))),
        "NUMEXPR_NUM_THREADS": str(max(1, int(threads))),
        "OTEL_SDK_DISABLED": "true",
        "CREWAI_TRACING_ENABLED": "false",
        "CREWAI_DISABLE_TELEMETRY": "true",
        "CREWAI_DISABLE_TRACKING": "true",
        "HOME": str(output_dir / ".home"),
        "XDG_DATA_HOME": str(output_dir / ".local" / "share"),
        "XDG_CACHE_HOME": str(output_dir / ".cache"),
        "NPM_CONFIG_CACHE": str(output_dir / ".npm"),
        "CREWAI_STORAGE_DIR": str(output_dir / ".crewai"),
        "MPLCONFIGDIR": str(output_dir / ".mpl"),
    }
    return [str(python_path), "-u", "-c", code], env


def build_judge_command(
    *,
    run_root: Path,
    datasets: Iterable[str],
    repo_root: Path,
    python_path: Path,
    force: bool = True,
    output_name: str = "judge_after_report_rerun",
) -> tuple[list[str], dict[str, str], Path]:
    repo_root = Path(repo_root).resolve()
    run_root = Path(run_root).resolve()
    python_path = Path(python_path)
    output_dir = run_root / output_name
    command = [
        str(python_path),
        "-u",
        str(repo_root / "judge.py"),
        "--single-run-root",
        str(run_root / "qwen_cli_analysis_results"),
        "--single-output-dir",
        str(output_dir),
    ]
    for dataset in sorted({str(item).strip() for item in datasets if str(item).strip()}):
        command.extend(["--dataset", dataset])
    if force:
        command.append("--force")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = f"{repo_root}:{os.environ['PYTHONPATH']}"
    return command, env, output_dir


def _run_judge(
    *,
    run_root: Path,
    datasets: Iterable[str],
    repo_root: Path,
    python_path: Path,
    force: bool,
    output_name: str,
) -> dict[str, Any]:
    logs_dir = run_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = logs_dir / "judge_after_report_rerun.stdout.log"
    stderr_path = logs_dir / "judge_after_report_rerun.stderr.log"
    status_path = logs_dir / "judge_after_report_rerun.status.log"
    command, env, output_dir = build_judge_command(
        run_root=run_root,
        datasets=datasets,
        repo_root=repo_root,
        python_path=python_path,
        force=force,
        output_name=output_name,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.utcnow().isoformat() + "Z"
    status_path.write_text(f"[start] judge {started_at} datasets={','.join(sorted(datasets))}\n", encoding="utf-8")
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(command, cwd=repo_root, env=env, stdout=stdout, stderr=stderr, text=True)
    summary_path = output_dir / "single_run_judged_summary.json"
    state = "done" if proc.returncode == 0 and summary_path.exists() else "failed"
    finished_at = datetime.utcnow().isoformat() + "Z"
    with status_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{state}] judge rc={proc.returncode} {finished_at}\n")
    return {
        "run_root": str(run_root),
        "status": state,
        "returncode": proc.returncode,
        "datasets": sorted({str(item).strip() for item in datasets if str(item).strip()}),
        "output_dir": str(output_dir),
        "summary_path": str(summary_path),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "status_log": str(status_path),
    }


def _run_one(job: ReportJob, *, repo_root: Path, python_path: Path, threads: int) -> dict[str, Any]:
    logs_dir = job.run_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    status_path = logs_dir / f"{job.dataset}.report_rerun_parallel.status.log"
    stdout_path = logs_dir / f"{job.dataset}.report_rerun_parallel.stdout.log"
    stderr_path = logs_dir / f"{job.dataset}.report_rerun_parallel.stderr.log"
    command, overrides = build_report_command(job, repo_root=repo_root, python_path=python_path, threads=threads)
    for key in ("HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "NPM_CONFIG_CACHE", "CREWAI_STORAGE_DIR", "MPLCONFIGDIR"):
        Path(overrides[key]).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(overrides)
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = f"{overrides['PYTHONPATH']}:{os.environ['PYTHONPATH']}"

    started_at = datetime.utcnow().isoformat() + "Z"
    status_path.write_text(f"[start] {job.dataset} {started_at}\n", encoding="utf-8")
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(command, cwd=repo_root, env=env, stdout=stdout, stderr=stderr, text=True)
    finished_at = datetime.utcnow().isoformat() + "Z"
    report_exists = (job.output_dir / "report.md").exists()
    state = "done" if proc.returncode == 0 and report_exists else "failed"
    with status_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{state}] {job.dataset} rc={proc.returncode} {finished_at}\n")
    return {
        "dataset": job.dataset,
        "run_root": str(job.run_root),
        "status": state,
        "returncode": proc.returncode,
        "report_exists": report_exists,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "status_log": str(status_path),
        "job": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(job).items()},
    }


def _skipped_rows(run_root: Path, datasets: Iterable[str] | None, jobs: list[ReportJob]) -> list[dict[str, Any]]:
    requested = {str(item).strip() for item in (datasets or []) if str(item).strip()}
    output_base = run_root / "qwen_cli_analysis_results"
    if not output_base.exists():
        return [{"run_root": str(run_root), "dataset": "", "status": "skipped", "reason": "missing_output_root"}]
    job_keys = {job.dataset for job in jobs}
    rows: list[dict[str, Any]] = []
    for output_dir in sorted(path for path in output_base.iterdir() if path.is_dir()):
        dataset = output_dir.name
        if requested and dataset not in requested:
            continue
        if dataset in job_keys:
            continue
        rows.append(
            {
                "run_root": str(run_root),
                "dataset": dataset,
                "status": "skipped",
                "reason": "missing_runtime_db_or_report_node",
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel report-only rerun for benchmark run roots.")
    parser.add_argument("--run-root", action="append", required=True, help="Run root such as qwen_cli_rerun_parallel.")
    parser.add_argument("--dataset", action="append", default=[], help="Optional dataset key filter.")
    parser.add_argument("--jobs", type=int, default=4, help="Maximum parallel report reruns.")
    parser.add_argument("--threads", type=int, default=4, help="BLAS/OpenMP threads per report process.")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]), help="Repository root.")
    parser.add_argument("--python", default="", help="Python executable. Defaults to .venv/bin/python when present.")
    parser.add_argument("--skip-judge", action="store_true", help="Do not run judge.py after report reruns finish.")
    parser.add_argument("--judge-output-name", default="judge_after_report_rerun", help="Output directory name under each run root for judge.py results.")
    parser.add_argument("--no-judge-force", action="store_true", help="Do not pass --force to judge.py.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned jobs without running them.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    python_path = Path(args.python) if args.python else repo_root / ".venv" / "bin" / "python"
    if not python_path.exists():
        python_path = Path(sys.executable)
    all_jobs: list[ReportJob] = []
    skipped: list[dict[str, Any]] = []
    for raw_root in args.run_root:
        run_root = Path(raw_root).resolve()
        jobs = discover_report_jobs(run_root, datasets=args.dataset)
        all_jobs.extend(jobs)
        skipped.extend(_skipped_rows(run_root, args.dataset, jobs))

    if args.dry_run:
        judge_commands = []
        for run_root in sorted({job.run_root for job in all_jobs}):
            datasets = [job.dataset for job in all_jobs if job.run_root == run_root]
            command, _, output_dir = build_judge_command(
                run_root=run_root,
                datasets=datasets,
                repo_root=repo_root,
                python_path=python_path,
                force=not bool(args.no_judge_force),
                output_name=str(args.judge_output_name),
            )
            judge_commands.append(
                {
                    "run_root": str(run_root),
                    "datasets": sorted(datasets),
                    "output_dir": str(output_dir),
                    "command": command,
                    "enabled": not bool(args.skip_judge),
                }
            )
        payload = {
            "jobs": [
                {key: str(value) if isinstance(value, Path) else value for key, value in asdict(job).items()}
                for job in all_jobs
            ],
            "skipped": skipped,
            "judge": judge_commands,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    results: list[dict[str, Any]] = []
    max_workers = max(1, int(args.jobs or 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_run_one, job, repo_root=repo_root, python_path=python_path, threads=max(1, int(args.threads or 1)))
            for job in all_jobs
        ]
        for future in as_completed(futures):
            results.append(future.result())
    results.extend(skipped)
    successful_by_root: dict[Path, list[str]] = {}
    for row in results:
        if row.get("status") != "done":
            continue
        run_root = Path(str(row.get("run_root") or "")).resolve()
        dataset = str(row.get("dataset") or "").strip()
        if run_root and dataset:
            successful_by_root.setdefault(run_root, []).append(dataset)
    judge_results: list[dict[str, Any]] = []
    if not bool(args.skip_judge):
        for run_root, datasets in sorted(successful_by_root.items(), key=lambda item: str(item[0])):
            judge_results.append(
                _run_judge(
                    run_root=run_root,
                    datasets=datasets,
                    repo_root=repo_root,
                    python_path=python_path,
                    force=not bool(args.no_judge_force),
                    output_name=str(args.judge_output_name),
                )
            )
    by_root: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        root = str(row.get("run_root") or "")
        by_root.setdefault(root, []).append(row)
    for root, rows in by_root.items():
        summary_path = Path(root) / "report_rerun_parallel_summary.json"
        root_judges = [row for row in judge_results if str(row.get("run_root") or "") == root]
        summary_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.utcnow().isoformat() + "Z",
                    "results": rows,
                    "judge_results": root_judges,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Generated: {summary_path}")
    failed = [row for row in results if row.get("status") == "failed"]
    failed_judges = [row for row in judge_results if row.get("status") == "failed"]
    return 1 if failed or failed_judges else 0


if __name__ == "__main__":
    raise SystemExit(main())
