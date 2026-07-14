from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmark_cli_common import (
    DATASETS,
    REPO_ROOT,
    SCRIPT_ROOT,
    TEST_DATA_ROOT,
    load_summary_rows,
    upsert_row,
    write_summary,
)


RUN_ROOT = SCRIPT_ROOT / "qwen_cli_rerun"
OUTPUT_ROOT = RUN_ROOT / "qwen_cli_analysis_results"
LOG_ROOT = RUN_ROOT / "logs"
SUMMARY_PATH = RUN_ROOT / "summary.json"


def build_agent_benchmark_note(dataset: str, data_dir: Path, output_dir: Path) -> str:
    return f"""
This benchmark run uses the full data2graph agent pipeline, not the direct Qwen CLI baseline.

Dataset:
{dataset}

Input dataset directory:
{data_dir}

Output directory:
{output_dir}

Expected pipeline behavior:
- Build an analysis plan from the dataset files and README/metadata.
- Execute analysis and visualization nodes through the configured agent backend.
- Run the built-in figure critic / visual audit / repair loop for generated figures.
- Produce the final report through the normal report-generation stage.
""".strip()


def agent_python() -> str:
    venv_python = SCRIPT_ROOT / ".venv" / "bin" / "python"
    return str(venv_python if venv_python.exists() else Path(sys.executable))


def build_agent_command(dataset: str, data_dir: str, output_dir: str, interpreter_type: str) -> list[str]:
    code = """
from app.run_app import AppConfig, run_app

cfg = AppConfig(
    plan_title="Qwen Agent Benchmark: {dataset}",
    data_dir={data_dir!r},
    output_dir={output_dir!r},
    llm_provider="qwen",
    interpreter_type={interpreter_type!r},
    image_max_count=5,
    max_depth=2,
)
run_app(cfg)
""".format(dataset=dataset, data_dir=data_dir, output_dir=output_dir, interpreter_type=interpreter_type)
    return [agent_python(), "-u", "-c", code]


def find_report_path(output_dir: Path) -> Path | None:
    candidates = [
        output_dir / "report.md",
        output_dir / "report" / "report.md",
        output_dir / "analysis_report.md",
    ]
    candidates.extend(sorted(output_dir.glob("analysis_report_plan*.md")))
    return next((path for path in candidates if path.exists()), None)


def find_public_report_path(output_dir: Path) -> Path | None:
    candidates = [
        output_dir / "report.md",
        output_dir / "report" / "report.md",
    ]
    return next((path for path in candidates if path.exists()), None)


def build_agent_env(interpreter_type: str, output_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    runtime_root = (SCRIPT_ROOT / ".runtime").resolve()
    env["HOME"] = str((runtime_root / "home").resolve())
    env["XDG_DATA_HOME"] = str((runtime_root / "xdg").resolve())
    env["XDG_CACHE_HOME"] = str((runtime_root / "cache").resolve())
    env["NPM_CONFIG_CACHE"] = str((runtime_root / "cache" / "npm").resolve())
    env["CREWAI_STORAGE_DIR"] = str((runtime_root / "crewai").resolve())
    env["MPLCONFIGDIR"] = str((output_dir / ".mpl").resolve())
    env["LLM_PROVIDER"] = "qwen"
    env["ANALYSIS_EXECUTOR_BACKEND"] = interpreter_type
    env["FIGURE_VISUAL_AUDIT_ENABLED"] = "1"
    env["PLAN_EXECUTOR_EVIDENCE_PERSIST_ENABLED"] = "true"
    env["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"] = "true"
    env["REPORT_PAPER_RESEARCH_ENABLED"] = "true"
    env.setdefault("OTEL_SDK_DISABLED", "true")
    env.setdefault("CREWAI_TRACING_ENABLED", "false")
    env.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    env.setdefault("CREWAI_DISABLE_TRACKING", "true")
    pythonpath = [str(REPO_ROOT)]
    current_pythonpath = str(env.get("PYTHONPATH") or "").strip()
    if current_pythonpath:
        pythonpath.extend(part for part in current_pythonpath.split(os.pathsep) if part)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pythonpath))
    for path in (
        Path(env["HOME"]),
        Path(env["XDG_DATA_HOME"]),
        Path(env["XDG_CACHE_HOME"]),
        Path(env["NPM_CONFIG_CACHE"]),
        Path(env["CREWAI_STORAGE_DIR"]),
        Path(env["MPLCONFIGDIR"]),
    ):
        path.mkdir(parents=True, exist_ok=True)
    return env


def run_one(dataset: str, *, force: bool, timeout_sec: int, interpreter_type: str) -> dict[str, object]:
    data_dir = TEST_DATA_ROOT / dataset
    output_dir = OUTPUT_ROOT / dataset
    log_path = LOG_ROOT / f"{dataset}.stdout.log"
    err_path = LOG_ROOT / f"{dataset}.stderr.log"

    if not data_dir.exists():
        return {"dataset": dataset, "success": False, "status": "missing_data", "data_dir": str(data_dir)}

    public_report_before = find_public_report_path(output_dir)
    if public_report_before and not force:
        return {
            "dataset": dataset,
            "success": True,
            "status": "skipped_existing",
            "report": str(public_report_before),
            "public_report": str(public_report_before),
            "has_public_report": True,
            "png_count": len(list(output_dir.glob("**/*.png"))),
            "visual_repair_history_count": len(list(output_dir.glob("visual_audit_repair_history/**/repair_history.json"))),
        }

    if force and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    prompt = build_agent_benchmark_note(dataset, data_dir.resolve(), output_dir.resolve())
    (output_dir / "benchmark_prompt.txt").write_text(prompt, encoding="utf-8")
    command = build_agent_command(
        dataset=dataset,
        data_dir=str(data_dir.resolve()),
        output_dir=str(output_dir.resolve()),
        interpreter_type=interpreter_type,
    )
    env = build_agent_env(interpreter_type, output_dir)

    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        status = "ok" if completed.returncode == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        completed = subprocess.CompletedProcess(
            args=command,
            returncode=124,
            stdout=exc.stdout or "",
            stderr=(exc.stderr or "") + f"\n[TIMEOUT] exceeded {timeout_sec}s\n",
        )
        status = "timeout"
    duration = round(time.perf_counter() - start, 2)

    log_path.write_text(str(completed.stdout or ""), encoding="utf-8")
    err_path.write_text(str(completed.stderr or ""), encoding="utf-8")

    existing_report = find_report_path(output_dir)
    public_report = find_public_report_path(output_dir)
    png_count = len(list(output_dir.glob("**/*.png")))
    repair_history_count = len(list(output_dir.glob("visual_audit_repair_history/**/repair_history.json")))
    success = completed.returncode == 0 and public_report is not None
    return {
        "dataset": dataset,
        "success": success,
        "status": status if success else ("missing_public_report" if status == "ok" else status),
        "duration_seconds": duration,
        "return_code": int(completed.returncode),
        "report": str(existing_report) if existing_report else "",
        "public_report": str(public_report) if public_report else "",
        "has_public_report": public_report is not None,
        "png_count": png_count,
        "visual_repair_history_count": repair_history_count,
        "output_dir": str(output_dir),
        "stdout_log": str(log_path),
        "stderr_log": str(err_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen-backed full-agent benchmark.")
    parser.add_argument("datasets", nargs="*", default=DATASETS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=43200)
    parser.add_argument("--interpreter-type", default=os.environ.get("ANALYSIS_EXECUTOR_BACKEND") or "acpx")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_summary_rows(SUMMARY_PATH)
    current_run_rows = []
    for dataset in args.datasets:
        print(f"[qwen-agent-benchmark] start {dataset}", flush=True)
        row = run_one(
            dataset,
            force=bool(args.force),
            timeout_sec=int(args.timeout_sec),
            interpreter_type=str(args.interpreter_type).strip() or "acpx",
        )
        current_run_rows.append(row)
        rows = upsert_row(rows, row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        write_summary(RUN_ROOT, OUTPUT_ROOT, rows)
    return 0 if all(row.get("success") is True for row in current_run_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
