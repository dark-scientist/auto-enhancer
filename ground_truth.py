import google.generativeai as genai
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-3-flash-preview")

PROMPT = """You are an expert data extraction system. Your task is to extract employee timecard information from a timesheet page. The document may contain TWO DIFFERENT TEMPLATES but the output format must always be the same.

OUTPUT FORMAT:
Return ONLY a valid JSON array, no other text, no markdown, no backticks. Each element represents one date row with exactly these fields:
Page, Employee #, Date, Time In 1, Time Out 1, Time In 2, Time Out 2, Time In 3, Time Out 3, Hours Total

If a value is missing return null.

TEMPLATE 1 - Daily Employee Hours:
- Header contains "DAILY EMPLOYEE HOURS"
- Each row is one date with IN and OUT punch times
- Extract punches sequentially: Time In 1 / Time Out 1, then Time In 2 / Time Out 2, then Time In 3 / Time Out 3
- Extract Hours Total if shown at the end of the row

TEMPLATE 2 - Weekly Grid Timesheet (Menifee Car Wash style):
- Header shows EMP#, SS No, and date range
- Table columns represent days of the week
- Punch times appear inside each day column
- Extract employee number from EMP#
- Map each day to its date and extract punches sequentially

RULES:
1. Always return one row per date
2. Maximum 3 punch pairs per day - return null for unused slots
3. Preserve exact time format as shown in the document (e.g. 09:00 AM)
4. Do not hallucinate values - only extract what is explicitly visible
5. If Hours Total is not explicitly shown return null
6. Ignore redacted sections and unrelated text
7. Page number refers to the page within the document

EXAMPLE OUTPUT:
[{"Page":1,"Employee #":"T43571","Date":"11/13/23","Time In 1":"06:57 AM","Time Out 1":"12:03 PM","Time In 2":"01:00 PM","Time Out 2":"03:01 PM","Time In 3":null,"Time Out 3":null,"Hours Total":"7.93"}]"""

all_results = []
errors = []
pdf_folder = Path("test_pdfs")
pdfs = sorted(pdf_folder.glob("*.pdf"))

if not pdfs:
    print("No PDFs found in test_pdfs/ folder!")
    exit()

print(f"Found {len(pdfs)} PDFs. Starting extraction...\n")

for i, pdf_path in enumerate(pdfs, 1):
    print(f"[{i}/{len(pdfs)}] Processing: {pdf_path.name}")
    try:
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        response = model.generate_content([
            {"mime_type": "application/pdf", "data": pdf_bytes},
            PROMPT
        ])

        raw = response.text.strip()
        # Clean up in case Gemini adds backticks anyway
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        extracted = json.loads(raw)

        # Tag each row with the source filename
        for row in extracted:
            row["_source_file"] = pdf_path.name

        all_results.extend(extracted)
        print(f"    -> {len(extracted)} rows extracted")
        time.sleep(1)  # be gentle with the API

    except json.JSONDecodeError as e:
        print(f"    -> JSON PARSE ERROR: {e}")
        print(f"    -> Raw response: {response.text[:200]}")
        errors.append({"file": pdf_path.name, "error": str(e), "raw": response.text[:500]})
    except Exception as e:
        print(f"    -> ERROR: {e}")
        errors.append({"file": pdf_path.name, "error": str(e)})

# Save ground truth draft
with open("ground_truth_draft.json", "w") as f:
    json.dump(all_results, f, indent=2)

# Save clean version without _source_file for actual eval use
clean = [{k: v for k, v in row.items() if k != "_source_file"} for row in all_results]
with open("ground_truth.json", "w") as f:
    json.dump(clean, f, indent=2)

# Save errors if any
if errors:
    with open("extraction_errors.json", "w") as f:
        json.dump(errors, f, indent=2)
    print(f"\nWarning: {len(errors)} files had errors — check extraction_errors.json")

print(f"\nDone!")
print(f"Total rows extracted: {len(all_results)}")
print(f"ground_truth_draft.json — includes _source_file for your review")
print(f"ground_truth.json       — clean version ready for eval")
print(f"\nNow open ground_truth_draft.json, spot-check a few rows per PDF, fix any obvious mistakes, then copy it over ground_truth.json")
