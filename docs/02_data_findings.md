# Data findings

Numbers: `reports/data_checks.json`. All counts on the Kaggle page were reproduced exactly:
2,756,101 events (2,664,312 views, 69,332 add-to-carts, 22,457 transactions), 1,407,580
visitors, 20,275,902 property rows and 1,669 category rows.

## Facts

- **Period:** 3 May 2015 03:00 to 18 September 2015 03:00 (UTC as read from Unix milliseconds;
  the shop's time zone is not stated, and the first event at 03:00 suggests an offset). Every
  hour has events. The first and last weeks are partial.
- **460 exact duplicate rows** (same time, visitor, event, item and transaction): removed.
- **Transactions:** 22,457 rows share 17,672 transaction ids (one row per item); 11,719 buyers.
  Only transactions carry an id.
- **71% of visitors (1,001,560) have one event**; the median is 1, the 99th percentile 13.
  405,989 visitors have two or more events and 143,769 are active on two or more days.
- **Items:** 235,061 in events. The property files describe 417,053 items, but only 185,246
  (79%) of the items seen in events have a category. 235k is small against 417k, so many items
  in the catalogue were never seen.
- **Hashing:** all property values except category and availability are hashed; only those two
  properties are used.

## Behaviour

- Weekly volume is steady: about 3,500 add-to-carts and 1,100 transaction rows a week.
- **73% of add-to-carts follow a view of the same item by the same visitor**, so "what the
  visitor looked at" is a strong baseline.
- Views are concentrated: the top 1% of items have 23% of views.

## Possible abnormal traffic

- **30 visitors have more than 1,000 events** (up to 7,757). Together they account for 61,183
  events, including 4,418 add-to-carts and 3,386 transaction rows, about **15% of all
  transaction rows**. These may be bots, resellers or shared devices; the data cannot say.
- Heavy visitors are handled by a fixed rule (over 300 events in the 30 days before a cutoff)
  and all results are shown with and without them.

## Decisions

- Duplicates removed; timestamps used as UTC; sorted by time.
- Only category and availability properties used.
- The task and splits are defined in `docs/01_project_plan.md`.

## Limits

- No item names or prices; identifiers are hashed.
- The time zone and the meaning of a "view" (page load, impression) are unknown.
- Whether transactions from heavy visitors are real purchases is unknown.
