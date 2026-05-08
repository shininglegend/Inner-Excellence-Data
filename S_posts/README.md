# S_posts/

Per-post exports from Substack for the 7 published posts in `S_posts.csv`. Used by the ML model to reconstruct **pre-conversion** engagement (see `ML_PLAN.md`).

## Files per post

For each `<post_id>`:

- `<post_id>.<slug>.html` — rendered HTML (4 unpublished/paid-only posts have *only* this file)
- `<post_id>.delivers.csv` — every email send for the post
- `<post_id>.opens.csv` — every recorded open

## Schemas

**`delivers.csv`** — 6 cols:
`post_id, timestamp, email, post_type, post_audience, active_subscription`

**`opens.csv`** — `delivers` + 7 client cols:
`country, city, region, device_type, client_os, client_type, user_agent`

`timestamp` is ISO-8601 UTC. `active_subscription` is the subscriber's status **at event time** (so paid users may show True even if they later cancelled). All events to date are `post_audience = "everyone"` and `post_type = "newsletter"`.

## Coverage

| Metric | delivers | opens |
| --- | --- | --- |
| Events | 73,987 | 78,652 |
| Unique post_ids | 7 | 7 |
| Unique emails | 11,350 | 8,965 |
| Time range | 2026-02-02 → 2026-03-31 | 2026-02-02 → 2026-04-02 |
| % emails matching `cleaned_S_CK_v3.csv` | 96.1% | 94.8% |

The 4–6% of emails not matching are subscribers who unsubscribed between the post send and the 2026-05-05 export refresh.

## Posts covered (with events)

| post_id | date | title |
| --- | --- | --- |
| 186453291 | 2026-02-02 | The End |
| 187144155 | 2026-02-09 | What to Do When Disaster Strikes |
| 189213686 | 2026-02-26 | My Two-Week Lesson |
| 189320842 | 2026-02-27 | Q&A with Jim Murphy |
| 190464094 | 2026-03-11 | My Table-For-One Life |
| 190531380 | 2026-03-12 | Q&A with Jim Murphy (a46) |
| 192553575 | 2026-03-30 | My Strange Life |

## Why this matters for the ML model

All 98 paid users converted between 2026-02-02 and 2026-05-01 — so their `First paid date` falls *during* the post window. By filtering events to `timestamp < First paid date` (paid) or `timestamp < 2026-05-05` (free), we get a strictly **pre-conversion** engagement signal, free of the leakage that contaminates the cumulative counters in `cleaned_S_CK_v3.csv`.

## Caveats

- **Window-length asymmetry**: paid users have median 7.6 days of pre-conversion window vs 92 days for free users. Raw counts and per-day rates therefore leak — only ratio features insensitive to window length (e.g. opens / delivers) are safe.
- **Sparse for fast converters**: 67/98 paid users converted in Feb 2026, the same month as the first 2 posts, so most positives have only 0–2 pre-conversion posts in their window.
- **Newsletter-only**: no paid-only post events here. Cannot model engagement with the paid tier itself.
