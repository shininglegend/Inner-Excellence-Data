"""Merge ConvertKit subscriber data into the Substack subscriber data.

Base: S_subscriber-export-2026-05-05-23-48-16.csv (richest Substack row, one per email).
Augment: S_email_list (sel_* prefix) for fields the big export lacks
         (active_subscription, email_disabled, precise created_at, etc.).
Augment: CK_sub_export (ck_* prefix) for tags, UTM attribution, CK status.

Left join on lowercased email. CK emails not present in Substack are dropped.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).parent
S_BIG = ROOT / "S_subscriber-export-2026-05-05-23-48-16.csv"
S_LIST = ROOT / "S_email_list.innerexcellence.csv"
CK = ROOT / "CK_sub_export.csv"
OUT = ROOT / "merged_S_CK_v3.csv"

SEL_FIELDS = ["active_subscription", "expiry", "plan", "email_disabled",
              "created_at", "first_payment_at"]
CK_FIELDS = ["first_name", "created_at", "status", "tags", "city", "state",
             "country", "referrer", "utm_source", "utm_medium", "utm_campaign",
             "utm_term", "utm_content"]


def load_by_email(path, key):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = {}
        for row in reader:
            e = (row.get(key) or "").strip().lower()
            if e:
                rows[e] = row
        return fieldnames, rows


def main():
    s_big_fields, s_big = load_by_email(S_BIG, "Email")
    _, s_list = load_by_email(S_LIST, "email")
    _, ck = load_by_email(CK, "email")

    out_fields = (["email"] + list(s_big_fields)
                  + [f"sel_{k}" for k in SEL_FIELDS]
                  + [f"ck_{k}" for k in CK_FIELDS])

    matched_ck = 0
    matched_sel = 0
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        for email, row in s_big.items():
            out = {"email": email}
            out.update(row)
            sel = s_list.get(email)
            if sel:
                matched_sel += 1
                for k in SEL_FIELDS:
                    out[f"sel_{k}"] = sel.get(k, "")
            else:
                for k in SEL_FIELDS:
                    out[f"sel_{k}"] = ""
            c = ck.get(email)
            if c:
                matched_ck += 1
                for k in CK_FIELDS:
                    out[f"ck_{k}"] = c.get(k, "")
            else:
                for k in CK_FIELDS:
                    out[f"ck_{k}"] = ""
            w.writerow(out)

    print(f"Base S rows:            {len(s_big)}")
    print(f"Matched S_email_list:   {matched_sel}  (missing: {len(s_big)-matched_sel})")
    print(f"Matched ConvertKit:     {matched_ck}  (missing: {len(s_big)-matched_ck})")
    print(f"CK emails not in S (dropped): {len(set(ck) - set(s_big))}")
    print(f"S_email_list emails not in S_subscriber-export: {len(set(s_list) - set(s_big))}")
    print(f"Wrote: {OUT.name}  ({len(out_fields)} cols)")


if __name__ == "__main__":
    main()
