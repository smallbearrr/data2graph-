from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from benchmark_cli_common import DATASETS, REPO_ROOT, SCRIPT_ROOT, TEST_DATA_ROOT, build_prompt, write_summary


OUTPUT_ROOT = SCRIPT_ROOT / "codex_cli_rerun" / "codex_analysis_results"
LOG_ROOT = SCRIPT_ROOT / "codex_cli_rerun" / "logs"


def run_one(dataset: str, *, force: bool, timeout_sec: int, model: str | None) -> dict[str, object]:
    data_dir = TEST_DATA_ROOT / dataset
    output_dir = OUTPUT_ROOT / dataset
    log_path = LOG_ROOT / f"{dataset}.stdout.log"
    err_path = LOG_ROOT / f"{dataset}.stderr.log"
    last_message_path = LOG_ROOT / f"{dataset}.last_message.md"

    if not data_dir.exists():
        return {"dataset": dataset, "success": False, "status": "missing_data", "data_dir": str(data_dir)}

    report_path = output_dir / "report.md"
    if report_path.exists() and not force:
        return {
            "dataset": dataset,
            "success": True,
            "status": "skipped_existing",
            "report": str(report_path),
            "png_count": len(list(output_dir.glob("*.png"))),
        }

    if force and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    prompt = build_prompt(dataset, data_dir.resolve(), output_dir.resolve())
    command = [
        "codex",
        "exec",
        "--cd",
        str(REPO_ROOT),
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "--output-last-message",
        str(last_message_path),
    ]
    if model:
        command.extend(["--model", model])
    command.append(prompt)

    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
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

    png_count = len(list(output_dir.glob("*.png")))
    success = completed.returncode == 0 and report_path.exists()
    return {
        "dataset": dataset,
        "success": success,
        "status": status if success else ("missing_report" if status == "ok" else status),
        "duration_seconds": duration,
        "return_code": int(completed.returncode),
        "report": str(report_path) if report_path.exists() else "",
        "png_count": png_count,
        "output_dir": str(output_dir),
        "stdout_log": str(log_path),
        "stderr_log": str(err_path),
        "last_message": str(last_message_path),
    }
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct Codex CLI benchmark baseline.")
    parser.add_argument("datasets", nargs="*", default=DATASETS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--model", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for dataset in args.datasets:
        print(f"[codex-cli-benchmark] start {dataset}", flush=True)
        row = run_one(
            dataset,
            force=bool(args.force),
            timeout_sec=int(args.timeout_sec),
            model=str(args.model).strip() or None,
        )
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        write_summary(SCRIPT_ROOT / "codex_cli_rerun", OUTPUT_ROOT, rows)
    return 0 if all(row.get("success") is True for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
