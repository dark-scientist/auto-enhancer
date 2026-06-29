"""
modal_runner.py — Full autonomous prompt optimization loop running on Modal cloud.
Compatible with modal >= 1.0 (uses Image.add_local_dir / add_local_file).

Usage:
  uv run modal run modal_runner.py                         # 10 experiments
  uv run modal run modal_runner.py --num-experiments 10   # custom count

What happens:
  1. PDFs + ground_truth.json are baked into the Modal image at build time.
  2. Gemini Flash extracts data from each PDF using the current prompt.
  3. Field-level accuracy is computed vs ground_truth.json.
  4. Gemini Pro reads the score + field error breakdown and rewrites the prompt.
  5. If score improved → keep it. If worse → revert.
  6. After all experiments, best_prompt.txt + optimization_log.json saved locally.
"""

import modal
import json
import os
import time
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
GEMINI_MODEL = "models/gemini-3-flash-preview"

# ---------------------------------------------------------------------------
# Starting prompt — the baseline we optimize from
# ---------------------------------------------------------------------------
STARTING_PROMPT = """You are an expert data extraction system. Your task is to extract employee timecard information from timesheet documents that may contain multiple different templates.

OUTPUT FORMAT:
Return ONLY a valid JSON array, no markdown, no backticks, no explanation.
Each element represents one date row with exactly these fields:
Page, Employee Name, Employee #, Date, Time In, Time Out, Lunch In, Lunch Out, Time In 1, Time Out 1, Time In 2, Time Out 2, Time In 3, Time Out 3, Drive Hours, Regular Time, Overtime, Hours Total

If a value is missing or not shown return null.

DOCUMENT TEMPLATES:
This system handles multiple timesheet templates. Adapt extraction based on what you see:

TEMPLATE A - EKC Weekly Timesheets:
- Each page belongs to one employee identified by a code like EE-387, EE-098 etc
- Each page shows one week of work (typically Mon-Fri)
- Each row is one date with: Time In, optional Lunch break (Lunch In / Lunch Out), Time Out
- Drive Hours column shows hours spent driving (may be empty)
- Regular Time shows regular hours worked
- Overtime shows overtime hours (often empty)
- Times are in 12-hour format with AM/PM (e.g. 07:00 AM, 03:30 PM)

TEMPLATE B - Daily Employee Hours:
- Header contains "DAILY EMPLOYEE HOURS"
- Shows daily rows with IN and OUT timestamps
- Extract employee number if visible
- Extract date for each row
- Assign punches sequentially: Time In 1/Out 1, Time In 2/Out 2, Time In 3/Out 3
- Extract Hours Total if available

TEMPLATE C - Weekly Grid Timesheet (Menifee Car Wash):
- Header shows EMP#, SS No, date range
- Table columns = days of the week
- Extract employee from EMP#
- Extract date per weekday column
- Map punches sequentially into Time In/Out slots
- Extract daily hours if available

EXTRACTION RULES:
1. Extract the employee identifier exactly as shown (Employee Name for EKC templates, Employee # for others)
2. Extract date in MM/DD/YYYY format
3. For EKC templates: Use Time In/Time Out, Lunch In/Lunch Out, Drive Hours, Regular Time, Overtime fields
4. For other templates: Use Time In 1/Out 1, Time In 2/Out 2, Time In 3/Out 3, Hours Total fields
5. If there is a lunch break extract both Lunch In and Lunch Out
6. If no lunch break set both Lunch In and Lunch Out to null
7. Extract numeric hours as decimal strings (e.g. "2.0", "8.0") or null
8. One row per date only
9. Do not hallucinate values
10. Page number is the physical page number in the document
11. This document may contain scanned image pages - read all visible text
12. Multiple punches in a day → fill sequentially
13. Max 3 punch pairs per day. Null for unused slots
14. Preserve exact time format from document
15. Ignore redacted sections and unrelated text

EXAMPLE OUTPUT:
[{"Page":1,"Employee Name":"EE-387","Employee #":null,"Date":"01/11/2021","Time In":"05:30 AM","Time Out":"09:30 AM","Lunch In":null,"Lunch Out":null,"Time In 1":null,"Time Out 1":null,"Time In 2":null,"Time Out 2":null,"Time In 3":null,"Time Out 3":null,"Drive Hours":"2.0","Regular Time":"4.0","Overtime":null,"Hours Total":null},{"Page":1,"Employee Name":null,"Employee #":"T43571","Date":"11/13/23","Time In":null,"Time Out":null,"Lunch In":null,"Lunch Out":null,"Time In 1":"06:57 AM","Time Out 1":"12:03 PM","Time In 2":"01:00 PM","Time Out 2":"03:01 PM","Time In 3":null,"Time Out 3":null,"Drive Hours":null,"Regular Time":null,"Overtime":null,"Hours Total":"7.93"}]"""

FIELDS_TO_SCORE = [
    "Employee Name", "Employee #", "Date",
    "Time In", "Time Out",
    "Lunch In", "Lunch Out",
    "Time In 1", "Time Out 1",
    "Time In 2", "Time Out 2",
    "Time In 3", "Time Out 3",
    "Drive Hours", "Regular Time",
    "Overtime", "Hours Total"
]

OPTIMIZER_SYSTEM_PROMPT = """You are an expert prompt engineer specializing in document data extraction.
Your job is to improve a Gemini extraction prompt to maximize field-level accuracy on timecard PDFs.

You will be given:
- The current prompt
- The current score (0-100, higher is better)
- A breakdown of which fields are failing most

Make ONE specific, targeted improvement to the prompt. Think carefully about what instruction change would fix the listed field errors.

Return ONLY the new complete prompt text — nothing else. No explanation, no markdown, no preamble."""

# ---------------------------------------------------------------------------
# Modal image — bake PDFs + ground truth in at build time (v1.x API)
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "google-genai>=0.1.0",
        "python-dotenv",
        "pypdf",
        "python-dateutil",
    )
    .add_local_dir(
        "./test_pdfs",
        remote_path="/root/test_pdfs",
    )
    .add_local_file(
        "./ground_truth.json",
        remote_path="/root/ground_truth.json",
    )
)

app = modal.App("timecard-prompt-optimizer", image=image)
outputs_volume = modal.Volume.from_name("timecard-prompt-optimizer-results", create_if_missing=True)


# ---------------------------------------------------------------------------
# Main optimization function (runs in Modal cloud)
# ---------------------------------------------------------------------------
@app.function(
    secrets=[modal.Secret.from_name("timecard-secrets")],
    timeout=7200,   # 2 hours — enough for 10 experiments with retries
    cpu=4,
    volumes={"/outputs": outputs_volume},
)
def run_optimization(num_experiments: int = 10):
    from google import genai
    from google.genai import types
    import pypdf
    import io

    api_key = os.environ["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)

    with open("/root/ground_truth.json") as f:
        ground_truth = json.load(f)

    all_pdfs = sorted(Path("/root/test_pdfs").glob("*.pdf"))
    pdfs = sorted(Path("/root/test_pdfs").glob("*.pdf"))
    print(f"Loaded {len(ground_truth)} ground truth rows", flush=True)
    print(f"Found {len(pdfs)} PDFs: {[p.name for p in pdfs]}", flush=True)

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------
    def repair_truncated_json(raw: str) -> list[dict]:
        """Try to salvage partial JSON results from truncated output."""
        try:
            # Find position of last complete closing brace
            last_brace = raw.rfind('},')
            if last_brace == -1:
                last_brace = raw.rfind('}')
            if last_brace != -1:
                truncated = raw[:last_brace+1] + ']'
                # Remove opening before [
                start = truncated.find('[')
                if start != -1:
                    salvaged = json.loads(truncated[start:])
                    # Estimate total rows that should have been in chunk
                    # Count opening braces to estimate intended row count
                    total_braces = raw.count('{')
                    print(f"    🔧 Salvaged {len(salvaged)} rows from ~{total_braces} expected rows (loss: {total_braces - len(salvaged)})", flush=True)
                    return salvaged
        except:
            pass
        return []

    def split_pdf_into_chunks(pdf_path: Path, chunk_size: int = 5) -> list[dict]:
        """Split PDF into smaller chunks."""
        chunks = []
        try:
            with open(pdf_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                total_pages = len(reader.pages)
                
            if total_pages > 200:
                print(f"  ⚠ Skipping {pdf_path.name} - too large ({total_pages} pages > 200 page limit)", flush=True)
                return []
            
            if total_pages <= chunk_size:
                # Small PDF, return as single chunk
                with open(pdf_path, "rb") as f:
                    return [{
                        "data": f.read(),
                        "start_page": 1,
                        "end_page": total_pages,
                    }]
            
            # Split into chunks
            for start_page in range(0, total_pages, chunk_size):
                end_page = min(start_page + chunk_size, total_pages)
                writer = pypdf.PdfWriter()
                
                with open(pdf_path, "rb") as f:
                    reader = pypdf.PdfReader(f)
                    for page_num in range(start_page, end_page):
                        writer.add_page(reader.pages[page_num])
                
                chunk_bytes = io.BytesIO()
                writer.write(chunk_bytes)
                chunks.append({
                    "data": chunk_bytes.getvalue(),
                    "start_page": start_page + 1,
                    "end_page": end_page,
                })
                
            print(f"  Split {pdf_path.name} into {len(chunks)} chunks ({total_pages} pages)", flush=True)
        except Exception as e:
            print(f"  ⚠ Chunking error [{pdf_path.name}]: {e} - skipping", flush=True)
            return []
        
        return chunks

    def _call_with_backoff(fn, *args, max_retries=5, **kwargs):
        """Call fn(*args) with exponential backoff on 429 ResourceExhausted."""
        for attempt in range(max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                err = str(e)
                if "429" in err or "ResourceExhausted" in err or "RESOURCE_EXHAUSTED" in err:
                    wait = (2 ** attempt) + random.uniform(0, 1)
                    print(f"    ⏳ Rate limit hit — waiting {wait:.1f}s (attempt {attempt+1}/{max_retries})", flush=True)
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError(f"Max retries ({max_retries}) exceeded")

    def normalize(val) -> str | None:
        if val is None:
            return None
        return str(val).strip().upper()

    def normalize_date(val) -> str | None:
        if val is None:
            return None
        from dateutil import parser as dp
        try:
            return dp.parse(str(val)).strftime("%m/%d/%Y")
        except:
            return str(val).strip()

    def normalize_time(val) -> str | None:
        if val is None:
            return None
        from datetime import datetime
        val = str(val).strip().upper()
        for fmt in ["%I:%M %p", "%H:%M", "%I:%M%p", "%I:%M"]:
            try:
                return datetime.strptime(val, fmt).strftime("%I:%M %p")
            except:
                pass
        return val

    def score_prompt(prompt: str) -> tuple[float, dict[str, int]]:
        """Run extraction on sampled chunks, score field-level accuracy."""
        all_predicted: list[dict] = []
        
        # Create all chunks from all PDFs
        all_chunks = []
        for pdf_path in pdfs:
            pdf_chunks = split_pdf_into_chunks(pdf_path, chunk_size=5)
            for i, chunk in enumerate(pdf_chunks):
                all_chunks.append({
                    "pdf": pdf_path,
                    "chunk_index": i,
                    "data": chunk["data"],
                    "start_page": chunk["start_page"],
                    "end_page": chunk["end_page"],
                })
        
        # Sample up to 30 chunks across all PDFs
        random.seed(42)  # Consistent sampling
        sampled_chunks = random.sample(all_chunks, min(30, len(all_chunks)))
        print(f"  Processing {len(sampled_chunks)} chunks from {len(all_chunks)} total chunks", flush=True)
        
        total_chunks = len(sampled_chunks)
        for i, chunk_info in enumerate(sampled_chunks):
            pdf_name = chunk_info["pdf"].name
            start = chunk_info["start_page"]
            end = chunk_info["end_page"]
            print(f"  🔄 Processing chunk {i+1}/{total_chunks}: {pdf_name} pages {start}-{end}", flush=True)
            try:
                def _call():
                    return client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=[
                            types.Part.from_bytes(data=chunk_info["data"], mime_type="application/pdf"),
                            types.Part.from_text(text=prompt)
                        ],
                        config=types.GenerateContentConfig(
                            max_output_tokens=65536,
                            temperature=0.0
                        )
                    )

                response = _call_with_backoff(_call)
                raw = response.text.strip()
                
                # Clean up markdown formatting
                if raw.startswith("```"):
                    parts = raw.split("```")
                    raw = parts[1] if len(parts) > 1 else parts[0]
                    if raw.startswith("json"):
                        raw = raw[4:]
                
                try:
                    chunk_results = json.loads(raw.strip())
                    all_predicted.extend(chunk_results)
                    print(f"  ✅ Chunk {i+1} done: {len(chunk_results)} rows extracted", flush=True)
                except json.JSONDecodeError:
                    # Try to repair truncated JSON
                    salvaged = repair_truncated_json(raw.strip())
                    if salvaged:
                        all_predicted.extend(salvaged)
                        print(f"  ✅ Chunk {i+1} done: {len(salvaged)} rows extracted", flush=True)
                    else:
                        print(f"  ❌ Chunk {i+1} failed: JSON parse error with no recoverable rows", flush=True)
                        print(f"  📊 Running total: {len(all_predicted)} rows so far", flush=True)
                        time.sleep(0.5)
                        continue
                
                print(f"  📊 Running total: {len(all_predicted)} rows so far", flush=True)
                time.sleep(0.5)
                
            except Exception as e:
                print(f"  ❌ Chunk {i+1} failed: {e}", flush=True)
                print(f"  📊 Running total: {len(all_predicted)} rows so far", flush=True)
                continue

        # Index by (Page, Date, Employee) — handle both Employee Name and Employee #
        pred_index: dict[tuple, dict] = {}
        for row in all_predicted:
            employee = normalize(row.get("Employee Name")) or normalize(row.get("Employee #"))
            key = (normalize(row.get("Page")), normalize(row.get("Date")), employee)
            pred_index[key] = row

        total_fields  = 0
        correct_fields = 0
        field_errors: dict[str, int] = {f: 0 for f in FIELDS_TO_SCORE}
        field_stats: dict[str, dict] = {f: {"correct": 0, "total": 0} for f in FIELDS_TO_SCORE}

        for truth in ground_truth:
            employee = normalize(truth.get("Employee Name")) or normalize(truth.get("Employee #"))
            key = (normalize(truth.get("Page")), normalize(truth.get("Date")), employee)
            pred = pred_index.get(key, {})
            
            for field in FIELDS_TO_SCORE:
                total_fields += 1
                field_stats[field]["total"] += 1
                
                # Use appropriate normalization based on field type
                if field == "Date":
                    gt_val = normalize_date(truth.get(field))
                    pred_val = normalize_date(pred.get(field)) if pred else None
                elif field in ["Time In", "Time Out", "Lunch In", "Lunch Out", 
                              "Time In 1", "Time Out 1", "Time In 2", "Time Out 2", 
                              "Time In 3", "Time Out 3"]:
                    gt_val = normalize_time(truth.get(field))
                    pred_val = normalize_time(pred.get(field)) if pred else None
                else:
                    gt_val = normalize(truth.get(field))
                    pred_val = normalize(pred.get(field)) if pred else None
                
                if gt_val == pred_val:
                    correct_fields += 1
                    field_stats[field]["correct"] += 1
                else:
                    field_errors[field] += 1

        final_score = round((correct_fields / total_fields * 100), 4) if total_fields > 0 else 0.0
        
        # Print field-by-field breakdown
        print(f"  Field-by-field breakdown:", flush=True)
        for field in FIELDS_TO_SCORE:
            correct = field_stats[field]["correct"]
            total = field_stats[field]["total"]
            pct = (correct / total * 100) if total > 0 else 0
            print(f"    {field}: {correct}/{total} = {pct:.1f}%", flush=True)
        
        print(f"  Rows extracted: {len(all_predicted)} | Score: {final_score:.2f}", flush=True)
        return final_score, field_errors

    def improve_prompt(
        current_prompt: str, current_score: float, field_errors: dict[str, int]
    ) -> str:
        """Ask Gemini to make one targeted improvement to the prompt."""
        worst_fields = sorted(field_errors.items(), key=lambda x: x[1], reverse=True)[:3]
        worst_str    = ", ".join([f"{f} ({e} errors)" for f, e in worst_fields])

        user_message = (
            f"Current extraction prompt:\n---\n{current_prompt}\n---\n\n"
            f"Current score: {current_score}/100\n"
            f"Fields with most errors: {worst_str}\n\n"
            f"Improve this prompt to fix these specific issues. "
            f"Return ONLY the new complete prompt."
        )

        try:
            def _call():
                return client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[
                        types.Part.from_text(text=OPTIMIZER_SYSTEM_PROMPT),
                        types.Part.from_text(text=user_message)
                    ],
                    config=types.GenerateContentConfig(
                        max_output_tokens=65536,
                        temperature=0.0
                    )
                )
            response = _call_with_backoff(_call)
            return response.text.strip()
        except Exception as e:
            print(f"  ⚠ Optimizer error: {e} — keeping current prompt", flush=True)
            return current_prompt

    def save_text_artifact(filename: str, content: str) -> None:
        Path("/outputs").mkdir(parents=True, exist_ok=True)
        Path("/outputs", filename).write_text(content, encoding="utf-8")
        outputs_volume.commit()

    def save_json_artifact(filename: str, payload) -> None:
        Path("/outputs").mkdir(parents=True, exist_ok=True)
        Path("/outputs", filename).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        outputs_volume.commit()

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------
    try:
        current_prompt   = STARTING_PROMPT
        best_prompt      = STARTING_PROMPT
        experiment_log: list[dict] = []
        prompt_history: list[dict] = []

        print("\n=== Experiment 0 — Baseline ===", flush=True)
        baseline_score, baseline_errors = score_prompt(current_prompt)
        best_score      = baseline_score
        current_errors  = baseline_errors
        print(f"Baseline score: {baseline_score:.2f}", flush=True)

        experiment_log.append({
            "experiment": 0,
            "change": "baseline",
            "score": baseline_score,
            "field_errors": baseline_errors,
            "kept": True,
        })

        for i in range(1, num_experiments + 1):
            try:
                print(f"\n=== Experiment {i}/{num_experiments} | Best: {best_score:.2f} ===", flush=True)

                new_prompt = improve_prompt(current_prompt, best_score, current_errors)
                time.sleep(1)

                new_score, new_errors = score_prompt(new_prompt)

                kept = new_score >= best_score
                if kept:
                    current_prompt  = new_prompt
                    best_score      = new_score
                    best_prompt     = new_prompt
                    current_errors  = new_errors
                    print(f"  ✅ Kept   — score: {new_score:.2f}", flush=True)
                else:
                    print(f"  ❌ Reverted — {new_score:.2f} < {best_score:.2f}", flush=True)

                experiment_log.append({
                    "experiment": i,
                    "score_before": best_score if not kept else new_score,
                    "score_after":  new_score,
                    "kept":         kept,
                    "field_errors": new_errors,
                })
                prompt_history.append({
                    "experiment": i,
                    "score": new_score,
                    "kept": kept,
                    "prompt": new_prompt,
                })
                save_text_artifact(f"prompt_experiment_{i}.txt", new_prompt)

                time.sleep(1)
                
            except Exception as e:
                print(f"  ⚠ Experiment {i} failed: {e}", flush=True)
                experiment_log.append({
                    "experiment": i,
                    "error": str(e),
                    "kept": False,
                })
                continue

    except Exception as e:
        print(f"⚠ Critical error in optimization loop: {e}", flush=True)
        # Still try to save what we have
        if 'best_prompt' not in locals():
            best_prompt = STARTING_PROMPT
        if 'baseline_score' not in locals():
            baseline_score = 0.0
        if 'best_score' not in locals():
            best_score = baseline_score
        if 'experiment_log' not in locals():
            experiment_log = []
        if 'prompt_history' not in locals():
            prompt_history = []

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}", flush=True)
    print("OPTIMIZATION COMPLETE", flush=True)
    print(f"Baseline score : {baseline_score:.2f}", flush=True)
    print(f"Final best     : {best_score:.2f}  (+{best_score - baseline_score:.2f})", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"\nBEST PROMPT:\n{best_prompt}", flush=True)

    save_text_artifact("best_prompt.txt", best_prompt)
    save_json_artifact("all_prompts_summary.json", prompt_history)

    return {
        "best_score":     best_score,
        "baseline_score": baseline_score,
        "improvement":    round(best_score - baseline_score, 4),
        "best_prompt":    best_prompt,
        "experiment_log": experiment_log,
        "all_prompts_summary": prompt_history,
    }


# ---------------------------------------------------------------------------
# Local entrypoint — downloads results after Modal finishes
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(num_experiments: int = 10):
    print(f"Launching {num_experiments} experiments on Modal cloud…", flush=True)
    result = run_optimization.remote(num_experiments=num_experiments)

    with open("best_prompt.txt", "w") as f:
        f.write(result["best_prompt"])

    with open("optimization_log.json", "w") as f:
        json.dump(result["experiment_log"], f, indent=2)

    with open("all_prompts_summary.json", "w") as f:
        json.dump(result["all_prompts_summary"], f, indent=2)

    print(f"\n✅ Done!", flush=True)
    print(f"   Baseline score : {result['baseline_score']:.2f}", flush=True)
    print(f"   Best score     : {result['best_score']:.2f}", flush=True)
    print(f"   Improvement    : +{result['improvement']:.2f}", flush=True)
    print(f"\n   Best prompt → best_prompt.txt", flush=True)
    print(f"   Full log    → optimization_log.json", flush=True)
