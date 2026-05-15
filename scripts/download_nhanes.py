# -*- coding: utf-8 -*-
"""
download_nhanes.py
-------------------
Downloads NHANES 1999-2002 XPT files from CDC's public server.

Files:
  - TELO_A, TELO_B          telomere length (T/S ratio) — main target
  - DEMO, DEMO_B             demographics (age, sex, race, education, income)
  - MCQ, MCQ_B               medical conditions (autoimmune flags)
  - BMX, BMX_B               body measurements (BMI as allostatic load proxy)
  - SMQ, SMQ_B               smoking status
  - ALQ, ALQ_B               alcohol use
  - HSQ, HSQ_B               health status (self-rated, stress proxy)

All files free + public domain (US government NHANES).
Output: raw_data/*.XPT
"""
import urllib.request
from pathlib import Path
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = Path(__file__).parent.parent
OUT = ROOT / "raw_data"
OUT.mkdir(exist_ok=True)

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"

# (cycle_year, filename, description)
# URL pattern: {BASE}/{year}/DataFiles/{filename}
FILES = [
    # ===== Cycle A: 1999-2000 (year = 1999) =====
    ("1999", "TELO_A.xpt",  "Telomere length, cycle A"),
    ("1999", "DEMO.xpt",    "Demographics, cycle A"),
    ("1999", "MCQ.xpt",     "Medical conditions, cycle A"),
    ("1999", "BMX.xpt",     "Body measurements, cycle A"),
    ("1999", "SMQ.xpt",     "Smoking, cycle A"),
    ("1999", "ALQ.xpt",     "Alcohol, cycle A"),
    ("1999", "HSQ.xpt",     "Health status, cycle A"),
    ("1999", "DIQ.xpt",     "Diabetes questionnaire, cycle A"),
    # ===== Cycle B: 2001-2002 (year = 2001) =====
    ("2001", "TELO_B.xpt",  "Telomere length, cycle B"),
    ("2001", "DEMO_B.xpt",  "Demographics, cycle B"),
    ("2001", "MCQ_B.xpt",   "Medical conditions, cycle B"),
    ("2001", "BMX_B.xpt",   "Body measurements, cycle B"),
    ("2001", "SMQ_B.xpt",   "Smoking, cycle B"),
    ("2001", "ALQ_B.xpt",   "Alcohol, cycle B"),
    ("2001", "HSQ_B.xpt",   "Health status, cycle B"),
    ("2001", "DIQ_B.xpt",   "Diabetes questionnaire, cycle B"),
]


def download(year, fname, desc):
    """Download one XPT file from CDC."""
    url = f"{BASE}/{year}/DataFiles/{fname}"
    dest = OUT / fname

    if dest.exists() and dest.stat().st_size > 0:
        size_kb = dest.stat().st_size / 1024
        print(f"  ✓ Already exists: {fname} ({size_kb:.0f} KB)")
        return True

    print(f"  Downloading {fname} ... ", end="", flush=True)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (research)'})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
        dest.write_bytes(data)
        size_kb = len(data) / 1024
        print(f"OK ({size_kb:.0f} KB)")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def main():
    print("=" * 60)
    print("Downloading NHANES files from CDC public server")
    print(f"Output: {OUT}")
    print("=" * 60)

    success_count = 0
    failed = []

    for cycle, fname, desc in FILES:
        if download(cycle, fname, desc):
            success_count += 1
        else:
            failed.append(fname)

    print("\n" + "=" * 60)
    print(f"Done: {success_count}/{len(FILES)} files downloaded successfully")
    if failed:
        print(f"Failed: {failed}")
        return 1
    print("All files ready in raw_data/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
