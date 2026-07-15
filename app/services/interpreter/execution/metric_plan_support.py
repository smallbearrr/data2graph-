"""Metric-name extraction and metric-plan reuse helpers.

Pure functions extracted from TaskExecutorCoreMixin.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Set

logger = logging.getLogger(__name__)

def _extract_metric_names(task_title: str, task_description: str) -> List[str]:
    text = f"{task_title}\n{task_description}".lower()
    token_map = {
        "ari": r"\bari\b|adjusted rand",
        "nmi": r"\bnmi\b|normalized mutual",
        "auc": r"\bauc\b|roc[-\s]?auc",
        "f1": r"\bf1\b|f1[-\s]?score",
        "accuracy": r"\baccuracy\b",
        "precision": r"\bprecision\b",
        "recall": r"\brecall\b",
        "silhouette": r"\bsilhouette\b",
        "mse": r"\bmse\b|mean squared error",
        "rmse": r"\brmse\b|root mean squared error",
        "mae": r"\bmae\b|mean absolute error",
        "r2": r"\br2\b|r-squared|r squared",
        "pearson": r"\bpearson\b",
        "spearman": r"\bspearman\b",
        "logloss": r"\blog[-\s]?loss\b",
    }
    names: List[str] = []
    seen: Set[str] = set()
    for metric_name, pattern in token_map.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            if metric_name not in seen:
                seen.add(metric_name)
                names.append(metric_name)

    generic_stop = {
        "score",
        "scores",
        "metric",
        "metrics",
        "result",
        "results",
        "value",
        "values",
        "comparison",
        "baseline",
    }
    for match in re.finditer(r"\b([a-z][a-z0-9_]{2,24})\s*(?:score|metric)s?\b", text):
        token = str(match.group(1) or "").strip().lower()
        if not token or token in generic_stop:
            continue
        if token not in seen:
            seen.add(token)
            names.append(token)

    if not names and re.search(r"\b(metric|score|evaluate|evaluation)\b", text):
        names.append("metric")
    return names[:6]

def _is_metric_task_generic(task_title: str, task_description: str) -> bool:
    return len(_extract_metric_names(task_title, task_description)) > 0

def _infer_metric_family(metric_names: List[str]) -> str:
    names = {str(x or "").strip().lower() for x in (metric_names or [])}
    if names.intersection({"ari", "nmi", "silhouette"}):
        return "clustering"
    if names.intersection({"auc", "f1", "accuracy", "precision", "recall", "logloss"}):
        return "classification"
    if names.intersection({"mse", "rmse", "mae", "r2", "pearson", "spearman"}):
        return "regression"
    return "other"

def _build_metric_input_signature(metric_names: List[str], input_paths: List[str]) -> str:
    seed_obj = {
        "metric_names": sorted({str(x).strip().lower() for x in (metric_names or []) if str(x).strip()}),
        "input_paths": sorted(
            {
                str(path).strip().replace("\\", "/").lower()
                for path in (input_paths or [])
                if str(path).strip()
            }
        ),
    }
    seed_text = json.dumps(seed_obj, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:16]

def _metric_plan_to_prompt_block(metric_plan: Dict[str, Any]) -> str:
    if not isinstance(metric_plan, dict) or not metric_plan:
        return ""
    try:
        plan_json = json.dumps(metric_plan, ensure_ascii=False, indent=2)
    except Exception:
        plan_json = str(metric_plan)
    return (
        "## Metric Plan (Reuse First)\n"
        "A previous metric pipeline is available. Prefer reusing it for consistency.\n"
        "If you intentionally change any preprocessing/reduction/clustering/score parameters, "
        "you MUST explain the change in code comments and ensure outputs remain reproducible.\n\n"
        f"{plan_json}"
    )

def _code_contains_metric_recompute_signal(code: str) -> bool:
    text = str(code or "").lower()
    if not text.strip():
        return False
    patterns = [
        r"\badjusted_rand_score\b",
        r"\bnormalized_mutual_info_score\b",
        r"\bsilhouette_score\b",
        r"\bkmeans\b",
        r"\bdbscan\b",
        r"\bagglomerativeclustering\b",
        r"\bspectralclustering\b",
        r"\bmini_batch_kmeans\b",
        r"\bpca\s*\(",
        r"\bfit_predict\s*\(",
    ]
    return any(re.search(pattern, text) for pattern in patterns)
