"""Clean `merged_S_CK_v3.csv` into `cleaned_S_CK_v3.csv` for analysis.

- Add canonical `signup_date` + `signup_source` (CK wins only if strictly >1
  day earlier than Substack `Start date`; otherwise Substack).
- Coalesce `country`/`state` with CK preference; Substack wins on conflicts.
- Drop audit/duplicate columns (see DROP set).

Run:  python3 clean_merged.py
"""
import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "merged_S_CK_v3.csv"
OUT = ROOT / "cleaned_S_CK_v3.csv"

DROP = {
    "Email",
    "Start date", "Country", "State/Province",
    "sel_created_at", "sel_expiry", "sel_first_payment_at",
    "ck_created_at", "ck_status", "ck_city", "ck_country", "ck_state",
    "ck_utm_source", "ck_utm_medium", "ck_utm_campaign",
    "ck_utm_term", "ck_utm_content",
}
NEW_FRONT = ["email", "signup_date", "signup_source", "country", "state"]


def parse_dt(s):
    if not s:
        return None
    s = s.strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def resolve_signup(row):
    sd_raw = row.get("Start date", "")
    ck_raw = row.get("ck_created_at", "")
    sd = parse_dt(sd_raw)
    ck = parse_dt(ck_raw)
    if ck and sd and (sd - ck).total_seconds() > 86400:
        return ck_raw, "convertkit"
    return sd_raw, "substack"


def main():
    with open(SRC, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        src_fields = reader.fieldnames
        rows = list(reader)

    country_conflicts = 0
    state_conflicts = 0
    for r in rows:
        ck_c, s_c = (r.get("ck_country") or "").strip(), (r.get("Country") or "").strip()
        ck_s, s_s = (r.get("ck_state") or "").strip(), (r.get("State/Province") or "").strip()
        if ck_c and s_c and ck_c != s_c:
            country_conflicts += 1
        if ck_s and s_s and ck_s != s_s:
            state_conflicts += 1

    print(f"Rows: {len(rows)}")
    print(f"Country conflicts (Substack wins): {country_conflicts}")
    print(f"State conflicts   (Substack wins): {state_conflicts}")

    kept = [c for c in src_fields if c not in DROP and c != "email"]
    out_fields = NEW_FRONT + kept

    counts = {"convertkit": 0, "substack": 0}
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        for r in rows:
            signup_date, signup_source = resolve_signup(r)
            counts[signup_source] += 1

            ck_c = (r.get("ck_country") or "").strip()
            s_c = (r.get("Country") or "").strip()
            country = s_c if (ck_c and s_c and ck_c != s_c) else (ck_c or s_c)

            ck_s = (r.get("ck_state") or "").strip()
            s_s = (r.get("State/Province") or "").strip()
            state = s_s if (ck_s and s_s and ck_s != s_s) else (ck_s or s_s)

            out = {"email": r["email"],
                   "signup_date": signup_date,
                   "signup_source": signup_source,
                   "country": country,
                   "state": state}
            for k in kept:
                out[k] = r.get(k, "")
            w.writerow(out)

    print(f"signup_source=convertkit: {counts['convertkit']}")
    print(f"signup_source=substack:   {counts['substack']}")
    print(f"Wrote: {OUT.name}  ({len(out_fields)} cols, {len(rows)} rows)")


if __name__ == "__main__":
    main()
