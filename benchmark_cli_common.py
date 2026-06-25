from __future__ import annotations

import json
import time
from pathlib import Path

from dotenv import load_dotenv


SCRIPT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_ROOT
TEST_DATA_ROOT = REPO_ROOT / "test_data"

load_dotenv(REPO_ROOT / ".env", override=True)
load_dotenv(override=True)

DATASETS = [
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


def build_prompt(dataset: str, data_dir: Path, output_dir: Path) -> str:
    return f"""
You are running a benchmark for a scientific data-analysis task.

Input dataset directory:
{data_dir}

Output directory:
{output_dir}

Task:
1. Inspect the input dataset directory and understand the analysis objective from README/metadata/files.
2. Perform the necessary lightweight analysis using local files only.
3. Create a concise scientific report at exactly:
   {output_dir / "report.md"}
4. Generate useful PNG figures directly under:
   {output_dir}
5. Save any scripts or intermediate tables under the same output directory if useful.

Strict output requirements:
- Do not write outside the output directory except for temporary files required by tools.
- The final deliverable must include report.md.
- Put PNG figures directly in the dataset output directory, not in a nested results folder.
- Use relative image links in report.md, for example: ![caption](figure_name.png).
- Do not generate a PDF.
- The report should include: Background/Objective, Methods, Results, Conclusion.
- Prefer 2-6 high-value figures. Avoid duplicate or near-duplicate figures.
- Figures should support concrete claims in the report and be publication/report readable.
- Keep the report evidence-grounded. Do not invent data not present in the input files.
- If a dataset has very limited inputs, still produce the best possible report and clearly state limitations.

Benchmark dataset key:
{dataset}
""".strip()


def load_summary_rows(summary_path: Path) -> list[dict[str, object]]:
    if not summary_path.exists():
        return []
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = payload.get("results")
    return list(rows) if isinstance(rows, list) else []


def upsert_row(rows: list[dict[str, object]], row: dict[str, object]) -> list[dict[str, object]]:
    dataset = str(row.get("dataset") or "")
    kept = [item for item in rows if str(item.get("dataset") or "") != dataset]
    kept.append(row)
    order = {name: idx for idx, name in enumerate(DATASETS)}
    kept.sort(key=lambda item: order.get(str(item.get("dataset") or ""), len(order)))
    return kept


def write_summary(run_root: Path, output_root: Path, rows: list[dict[str, object]]) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "output_root": str(output_root),
        "total": len(rows),
        "success_count": sum(1 for row in rows if row.get("success") is True),
        "results": rows,
    }
    (run_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
