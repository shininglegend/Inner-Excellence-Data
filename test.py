import csv

data = []
with open("cleaned_S_CK.csv", "r") as f:
    reader = csv.DictReader(f)
    [data.append(row) for row in reader]

# Drop the following cols
# ck_utm_content	10749	100.0
# ck_utm_term	10749	100.0
# ck_utm_source	10749	100.0
# ck_utm_medium	10749	100.0
# ck_utm_campaign 10749	100.0
to_drop = [
    "Email",
    "ck_utm_content",
    "ck_utm_term",
    "ck_utm_source",
    "ck_utm_medium",
    "ck_utm_campaign",
]

[print(i) for i in data[0]]

for row in data:
    # print(row)
    for i in to_drop:
        row.pop(i, None)

print()
[print(i) for i in data[0]]

with open("cleaned_S_CK_v2.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)

