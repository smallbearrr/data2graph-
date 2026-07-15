from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path


class RerunReportsParallelTests(unittest.TestCase):
    def _write_dataset(self, run_root: Path, dataset: str = "02_rbp") -> Path:
        output_dir = run_root / "qwen_cli_analysis_results" / dataset
        output_dir.mkdir(parents=True)
        (output_dir / "node_outputs_index.json").write_text(
            json.dumps(
                {
                    "plan_id": 1,
                    "plan_title": f"Qwen Agent Benchmark: {dataset}",
                    "nodes": [
                        {"node_id": 1, "task_type": "analysis", "status": "completed"},
                        {
                            "node_id": 6,
                            "node_name": "Write Experimental Results Section",
                            "task_type": "report",
                            "status": "completed",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        db_root = run_root / "runtime" / dataset / "databases"
        (db_root / "main").mkdir(parents=True)
        (db_root / "plans").mkdir(parents=True)
        sqlite3.connect(db_root / "plans" / "plan_1.sqlite").close()
        with sqlite3.connect(db_root / "main" / "plan_registry.db") as conn:
            conn.execute(
                "CREATE TABLE plans (id INTEGER PRIMARY KEY, title TEXT, owner TEXT, "
                "description TEXT, metadata TEXT, plan_db_path TEXT, created_at TEXT, updated_at TEXT)"
            )
            conn.execute(
                "INSERT INTO plans (id, title, plan_db_path) VALUES (?, ?, ?)",
                (1, f"Qwen Agent Benchmark: {dataset}", "plan_1.sqlite"),
            )
        return output_dir

    def test_discovers_report_job_from_run_root(self):
        from scripts.rerun_reports_parallel import discover_report_jobs

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            run_root = Path(tmp) / "qwen_cli_rerun_parallel"
            output_dir = self._write_dataset(run_root)

            jobs = discover_report_jobs(run_root, datasets=["02_rbp"])

        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].dataset, "02_rbp")
        self.assertEqual(jobs[0].plan_id, 1)
        self.assertEqual(jobs[0].report_node_id, 6)
        self.assertEqual(jobs[0].output_dir, output_dir)
        self.assertTrue(jobs[0].db_root.as_posix().endswith("runtime/02_rbp/databases"))

    def test_build_report_command_sets_skip_compression_and_dataset_db_root(self):
        from scripts.rerun_reports_parallel import build_report_command, discover_report_jobs

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            run_root = root / "qwen_cli_rerun_parallel"
            self._write_dataset(run_root)
            job = discover_report_jobs(run_root, datasets=["02_rbp"])[0]

            command, env = build_report_command(job, repo_root=root, python_path=root / ".venv/bin/python")

        command_text = " ".join(command)
        self.assertIn("run_report_only", command_text)
        self.assertIn("report_node_id=6", command_text)
        self.assertEqual(env["PLAN_EXECUTOR_SKIP_LLM_COMPRESSION"], "true")
        self.assertEqual(env["DB_ROOT"], str(job.db_root))
        self.assertEqual(
            env["DATABASE_URL"],
            f"sqlite:///{job.db_root / 'main' / 'plan_registry.db'}",
        )

    def test_build_judge_command_scores_only_successful_datasets_into_run_root_output(self):
        from scripts.rerun_reports_parallel import build_judge_command

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            run_root = root / "qwen_cli_rerun_parallel"
            (run_root / "qwen_cli_analysis_results" / "02_rbp").mkdir(parents=True)

            command, env, output_dir = build_judge_command(
                run_root=run_root,
                datasets=["02_rbp"],
                repo_root=root,
                python_path=root / ".venv/bin/python",
                force=True,
            )

        self.assertEqual(output_dir, run_root / "judge_after_report_rerun")
        self.assertEqual(env["PYTHONPATH"], str(root))
        command_text = " ".join(command)
        self.assertIn("judge.py", command_text)
        self.assertIn("--single-run-root", command)
        self.assertIn(str(run_root / "qwen_cli_analysis_results"), command)
        self.assertIn("--single-output-dir", command)
        self.assertIn(str(run_root / "judge_after_report_rerun"), command)
        self.assertIn("--dataset", command)
        self.assertIn("02_rbp", command)
        self.assertIn("--force", command)


if __name__ == "__main__":
    unittest.main()
