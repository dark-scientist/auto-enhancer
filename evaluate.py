"""
evaluate.py — Fixed evaluation harness. DO NOT MODIFY.
Equivalent to prepare.py in karpathy/autoresearch.

Loads ground_truth.json, runs extraction on all test PDFs via prompt.py,
computes field-level accuracy, and saves results.json.
"""

import json
import os
import sys
import time
import importlib
from pathlib import Path
from datetime import datetime, timezone

# Fields that are scored (Page is excluded — it's a document-level identifier)
SCORED_FIELDS = [
    "Employee Name", "Employee #", "Date",
    "Time In", "Time Out",
    "Lunch In", "Lunch Out",
    "Time In 1", "Time Out 1",
    "Time In 2", "Time Out 2",
    "Time In 3", "Time Out 3",
    "Drive Hours", "Regular Time",
    "Overtime", "Hours Total"
]

GROUND_TRUTH_PATH = Path("ground_truth.json")
TEST_PDFS_DIR = Path("test_pdfs")
RESULTS_PATH = Path("results.json")


def load_ground_truth() -> list[dict]:
    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            f"ground_truth.json not found. "
            "Create it with manually verified extractions before running experiments."
        )
    with open(GROUND_TRUTH_PATH) as f:
        return json.load(f)


def _normalise(value) -> str | None:
    """Normalise a field value for comparison: strip whitespace, lowercase."""
    if value is None:
        return None
    return str(value).strip().lower()


def score(predicted: list[dict], ground_truth: list[dict]) -> float:
    """
    Field-level accuracy: (correct fields / total expected fields) * 100.

    Matching strategy:
      - Match predicted rows to ground truth rows by (Page, Date, Employee Name/Employee #).
      - For each matched pair, compare each SCORED_FIELD.
      - null prediction on null GT = correct.
      - Unmatched GT rows count as 0 correct for all their fields.

    Returns a float 0–100 (higher is better).
    """
    if not ground_truth:
        return 0.0

    # Index predicted rows by (Page, Date, Employee) — take last match if duplicated
    pred_index: dict[tuple, dict] = {}
    for row in predicted:
        # Try both Employee Name and Employee # for matching
        employee = _normalise(row.get("Employee Name")) or _normalise(row.get("Employee #"))
        key = (_normalise(row.get("Page")), _normalise(row.get("Date")), employee)
        pred_index[key] = row

    total_fields = 0
    correct_fields = 0

    for gt_row in ground_truth:
        # Try both Employee Name and Employee # for matching
        employee = _normalise(gt_row.get("Employee Name")) or _normalise(gt_row.get("Employee #"))
        key = (_normalise(gt_row.get("Page")), _normalise(gt_row.get("Date")), employee)
        pred_row = pred_index.get(key, {})

        for field in SCORED_FIELDS:
            gt_val = _normalise(gt_row.get(field))
            pred_val = _normalise(pred_row.get(field))
            total_fields += 1
            # Score as correct if both are null or both match
            if gt_val == pred_val:
                correct_fields += 1

    if total_fields == 0:
        return 0.0

    return round((correct_fields / total_fields) * 100, 4)


def run_experiment() -> float:
    """
    Full experiment run:
      1. (Re)loads prompt module so the agent's latest edits are picked up.
      2. Loops over all PDFs in test_pdfs/.
      3. Calls run_extraction() on each.
      4. Scores predictions against ground_truth.json.
      5. Prints SCORE: XX.XX and appends to results.json.

    Returns the overall score.
    """
    # Dynamically reload prompt.py so the agent's edits are always picked up
    if "prompt" in sys.modules:
        importlib.reload(sys.modules["prompt"])
    else:
        import prompt  # noqa: F401 — side-effect: registers in sys.modules

    prompt_module = sys.modules["prompt"]
    run_extraction = prompt_module.run_extraction
    extraction_prompt = prompt_module.EXTRACTION_PROMPT

    ground_truth = load_ground_truth()

    pdfs = sorted(TEST_PDFS_DIR.glob("*.pdf"))
    if not pdfs:
        print("ERROR: No PDFs found in test_pdfs/")
        return 0.0

    all_predictions: list[dict] = []
    per_pdf_results: list[dict] = []
    errors: list[dict] = []

    print(f"Running evaluation on {len(pdfs)} PDF(s)…")
    for pdf_path in pdfs:
        print(f"  Processing: {pdf_path.name}")
        try:
            preds = run_extraction(str(pdf_path))

            # Score this PDF individually
            gt_for_pdf = [
                row for row in ground_truth
                # Match by source file if _source_file is present, else use all GT
            ]
            pdf_score = score(preds, gt_for_pdf)
            per_pdf_results.append({
                "pdf": pdf_path.name,
                "rows_extracted": len(preds),
                "score": pdf_score,
            })
            all_predictions.extend(preds)
            print(f"    → {len(preds)} rows extracted")
            time.sleep(1)  # Be gentle with the API
        except Exception as e:
            print(f"    → ERROR: {e}")
            errors.append({"pdf": pdf_path.name, "error": str(e)})

    overall = score(all_predictions, ground_truth)

    print()
    print(f"SCORE: {overall:.2f}")
    print(f"Total rows extracted: {len(all_predictions)}")
    if errors:
        print(f"Errors on {len(errors)} PDF(s): {[e['pdf'] for e in errors]}")

    # Append to results.json
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "score": overall,
        "total_rows": len(all_predictions),
        "per_pdf": per_pdf_results,
        "errors": errors,
        "prompt_snapshot": extraction_prompt[:500] + ("…" if len(extraction_prompt) > 500 else ""),
    }

    history: list[dict] = []
    if RESULTS_PATH.exists():
        try:
            with open(RESULTS_PATH) as f:
                history = json.load(f)
        except json.JSONDecodeError:
            history = []

    history.append(record)
    with open(RESULTS_PATH, "w") as f:
        json.dump(history, f, indent=2)

    return overall


if __name__ == "__main__":
    run_experiment()
