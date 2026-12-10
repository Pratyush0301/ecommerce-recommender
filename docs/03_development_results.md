# Development results (week from 10 August 2015)

Produced by `scripts/run_dev.py`; numbers in `reports/dev_results.json` (base settings) and
`reports/dev_results_wider.json` (experiment). The final cutoff (7 September) has not been used.
These results guided design choices, so they are not the final evaluation.

## Setup

- Ranker trained on 27 cutoffs, every 2 days from 8 June to 31 July (7,669 visitor-weeks,
  621,202 candidates, 4,975 positives). Target weeks overlap between cutoffs, so these are
  not independent samples.
- Evaluated at 10 August on the **233 visitors** who had history in the previous 30 days and
  added to cart or bought in the following 7 days (465 relevant items). Heavy visitors
  (over 300 events in the history window; 27 visitors) excluded; results with them included
  are in the JSON and differ little.
- Metrics at 20 items. Intervals are 95% bootstrap over visitors.

## Results

| Method | Recall@20 | NDCG@20 |
|---|---|---|
| Popularity (last 7 days) | 0.033 | 0.014 |
| Popular items in the visitor's categories | 0.242 | 0.136 |
| Similar items (co-visitation) only | 0.247 | 0.118 |
| Recently viewed items | 0.323 | 0.273 |
| **Two-stage ranker** | **0.403** (0.344 to 0.462) | **0.300** |

- **Ranker minus recently viewed, per visitor:** recall +0.081 (0.048 to 0.116), NDCG +0.027
  (0.010 to 0.046), MAP +0.011 (-0.008 to 0.028). The recall gain is clear; the ordering gain is
  small, and for MAP it is not distinguishable from zero.
- **Candidate stage ceiling:** 44% of a visitor's target items (on average) were among their
  candidates (34% of all pairs). Recently viewed alone reaches 31%, similar items 29%, category
  popularity 25%, plain popularity 4%. Only 8.6% of target items were never seen before the
  cutoff, so most missing items were seen by someone but not proposed.
- **By history size** (visitors with 1 to 2, 3 to 9, 10 or more events): ranker recall 0.33,
  0.50, 0.38; recently viewed 0.23, 0.39, 0.36. The ranker helps most with thin histories and
  least with long ones.
- **Most useful features** (drop in average precision when shuffled): how recently the item was
  viewed, how many items the visitor touched, share of the visitor's events in the item's
  category, the visitor's event count, the item's recent add-to-cart count.

## Experiment: wider retrieval (not adopted)

Doubling the similar-item candidates (100), raising recent items to 50 and using a 60-day
history did not raise candidate recall (0.438 against 0.445; the evaluated visitors differ, as
the longer history adds visitors) and ranker recall was 0.386 against 0.403. The base settings
were kept and frozen.

## What to take from this

- "What the visitor just looked at" is a strong baseline: 73% of add-to-carts follow a view of
  the same item. The two-stage ranker beats it mainly by adding candidates (similar and
  category items) and ordering them, not by a large ordering gain.
- Plain popularity is nearly useless here (recall 3%).
- With about 230 visitors a week, intervals are wide (about 0.06 either side).

## Limits

- The evaluation population is conditioned on the visitor buying or adding to cart in the target
  week, so absolute numbers are optimistic.
- Offline logged data: items the old site showed are over-represented in what was clicked.
- The training weeks overlap; the ranker has about 5,000 positives.
- I tried one retrieval variant (and none for the ranker's settings).
