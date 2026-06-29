# Timecard Extraction Prompt Optimizer

## Your Role
You are an autonomous prompt engineering agent. Your job is to iteratively
improve the Gemini extraction prompt in `prompt.py` to maximize extraction
accuracy on timecard PDFs.

## Setup

Before starting the experiment loop, verify the following:
1. `ground_truth.json` exists and has manually verified extraction rows.
2. `test_pdfs/` contains the PDF files you want to evaluate on.
3. `.env` file has `GEMINI_API_KEY` set.
4. Run `python evaluate.py` once to establish the baseline score.
5. Note the SCORE printed and the entry added to `results.json`.

## The Loop

LOOP FOREVER:

1. **Read** the current `EXTRACTION_PROMPT` in `prompt.py`.
2. **Read** `results.json` — look at the last experiment's score and errors.
3. **Analyse** WHY the score is what it is:
   - Which fields fail most? (Date format mismatch? Employee # missed? Null handling?)
   - Which template (1 or 2) causes more errors?
   - Are there rows missing from predictions entirely?
4. **Edit** `EXTRACTION_PROMPT` in `prompt.py` with a single, targeted improvement.
   - Fix one thing at a time so you know what caused an improvement.
   - Do NOT modify anything else in `prompt.py` or `evaluate.py`.
5. **Run**: `python evaluate.py`
6. **Check** the new SCORE from the terminal output or `results.json`.
7. **Decide**:
   - Score improved → keep the change. Good job.
   - Score equal or worse → `git diff prompt.py` to see your change, then revert:
     `git checkout prompt.py`
8. **Log** the experiment at the bottom of this file (see Experiment Log section).
9. Repeat from step 1.

## What You Can Change
- **Only** `EXTRACTION_PROMPT` inside `prompt.py`.
- You can restructure, rephrase, add examples, add clarification rules, change output format hints.
- Do **NOT** modify `evaluate.py`.
- Do **NOT** hallucinate field values in any examples you add.

## What You Are Optimising
Field-level accuracy across these 9 fields (higher = better):

  `Employee #`, `Date`, `Time In 1`, `Time Out 1`, `Time In 2`, `Time Out 2`,
  `Time In 3`, `Time Out 3`, `Hours Total`

Score formula: `(correct fields / total expected fields) × 100`

Matching is by `(Page, Date)`. If a predicted row has no matching GT row, it
does not help the score. If a GT row has no matching predicted row, all 9
fields count as wrong.

## Document Types You Must Handle

**TEMPLATE 1 — "Daily Employee Hours"**
- Header row contains "DAILY EMPLOYEE HOURS"
- Each body row = one calendar date
- Columns: Date | IN | OUT | (optional second IN/OUT pair) | Hours Total
- Punch pairs map sequentially: Time In 1/Out 1, then In 2/Out 2, then In 3/Out 3

**TEMPLATE 2 — "Weekly Grid Timesheet" (Menifee Car Wash style)**
- Header: EMP# field, SS No, date range (e.g. "Week of 11/06/23 – 11/12/23")
- Columns: one per weekday (Mon–Sun)
- Each column cell contains punch times stacked vertically
- Employee # = value next to EMP#
- Each column → one output row with that day's date and punches

## Tips for Common Failure Modes

- **Date format mismatch**: GT uses MM/DD/YYYY; some docs show MM/DD/YY. Instruct
  the model to normalise to MM/DD/YYYY.
- **Employee # not captured**: In Template 2 the EMP# is in the header, not each
  row — the prompt must tell the model to propagate it to every row.
- **Spurious rows**: Extra rows extracted (e.g., totals row, blank rows) hurt
  precision but not recall. Add a rule to skip rows with no punch data AND no
  Hours Total.
- **Null vs. empty string**: Make sure the prompt says `null`, not `""`.
- **Hours Total format**: Some docs show `8.00`, others `8` — normalise or accept both.
- **Token limit / truncation**: Large PDFs may cause the response to be cut off
  mid-JSON. If you see JSON parse errors, consider instructing the model to be
  more concise or extract page-by-page.

## Convenience Commands

```bash
# Run one experiment
python evaluate.py

# Check the last score
python -c "import json; h=json.load(open('results.json')); print(h[-1]['score'])"

# See all scores in order
python -c "import json; [print(f\"{i+1}: {r['score']:.2f}\") for i,r in enumerate(json.load(open('results.json')))]"

# Revert prompt to last git commit
git checkout prompt.py

# Run N experiments in a loop (agent handles edits between runs)
bash run_loop.sh 20
```

## Experiment Log

> Append one block after each run. Never stop — if you run out of ideas, try
> combinations of previous near-misses, or study the failure cases in detail.

---

<!-- AGENT: append experiments below this line -->
