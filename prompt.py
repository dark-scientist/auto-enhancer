"""
prompt.py — The file the agent edits.
Contains EXTRACTION_PROMPT and run_extraction(pdf_path).
Only EXTRACTION_PROMPT should be modified by the agent.
"""

import google.generativeai as genai
import json
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
_model = genai.GenerativeModel("gemini-3-flash-preview")

# ===========================================================================
# EXTRACTION_PROMPT — this is the only thing the agent should edit
# ===========================================================================

EXTRACTION_PROMPT = """You are an expert data extraction system. Your task is to extract employee timecard information from a time sheet page. The document may contain TWO DIFFERENT TEMPLATES but the output format must always be the same.
-------------------------
OUTPUT FORMAT
-------------------------
Return the result as a JSON array with the following fields:
Page, Employee #, Date, Time In 1, Time Out 1, Time In 2, Time Out 2, Time In 3, Time Out 3, Hours Total
If a value is missing return null.
Return ONLY valid JSON. No markdown, no backticks, no explanation.
-------------------------
TEMPLATE TYPES
-------------------------
TEMPLATE 1 – "Daily Employee Hours"
Characteristics:
- Header contains "DAILY EMPLOYEE HOURS"
- Contains week range
- Shows daily rows with IN and OUT timestamps
- May show rounding adjusted totals at bottom
Extraction Rules:
- Extract employee number if visible
- Extract date for each row
- Extract IN and OUT punch times
- Assign them sequentially: Time In 1 / Time Out 1, Time In 2 / Time Out 2, Time In 3 / Time Out 3
- Extract total hours worked for that date if available

TEMPLATE 2 – "Weekly Grid Timesheet"
Characteristics:
- Header shows "Menifee Car Wash"
- Shows EMP#, SS No, and date range
- Table columns represent days of the week
- Punch times appear inside each day's column
Extraction Rules:
- Extract employee number from EMP#
- Extract date corresponding to each weekday
- Capture punch times in order they appear
- Map them sequentially: Time In 1 / Time Out 1, Time In 2 / Time Out 2, Time In 3 / Time Out 3
- Extract daily hours if available
-------------------------
GENERAL RULES
-------------------------
1. Always return one row per date.
2. If there are multiple punches in a day, fill them sequentially.
3. Maximum punches allowed per day = 3.
4. If fewer punches exist, return null for remaining fields.
5. Preserve the exact time format as shown in the document.
6. Ignore redacted sections and unrelated text.
7. Do not hallucinate values.
8. If hours total is not explicitly visible return null.
-------------------------
FINAL OUTPUT EXAMPLE
-------------------------
[{"Page":1,"Employee #":"T43571","Date":"11/13/23","Time In 1":"06:57 AM","Time Out 1":"12:03 PM","Time In 2":"01:00 PM","Time Out 2":"03:01 PM","Time In 3":null,"Time Out 3":null,"Hours Total":"7.93"}]"""

# ===========================================================================
# run_extraction — fixed interface, do not modify
# ===========================================================================

def run_extraction(pdf_path: str) -> list[dict]:
    """
    Send the PDF at pdf_path to Gemini with EXTRACTION_PROMPT.
    Returns a list of dicts, one per date row.
    Raises on API or JSON parse failure.
    """
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    response = _model.generate_content([
        {"mime_type": "application/pdf", "data": pdf_bytes},
        EXTRACTION_PROMPT
    ])

    raw = response.text.strip()
    # Defensive cleanup in case the model wraps output in markdown fences
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else parts[0]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)
