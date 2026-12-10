# Final evaluation (week from 7 September 2015)

Produced once by `scripts/run_final.py`; numbers in `reports/final_results.json`. Settings were
frozen by the development run: the ranker was trained at the same 27 cutoffs (8 June to 31 July)
and nothing was retuned. Popularity, similarities and item statistics were rebuilt from the 30
days before 7 September. The script refuses a second run without `--force`.

Evaluated on **230 visitors** (481 relevant items) who had history in the previous 30 days and
added to cart or bought during the week; 27 heavy visitors excluded. Intervals are 95% bootstrap
over visitors.

| Method | Recall@20 | NDCG@20 |
|---|---|---|
| Popularity (last 7 days) | 0.032 (0.013 to 0.054) | 0.016 |
| Popular items in the visitor's categories | 0.229 (0.182 to 0.282) | 0.139 |
| Similar items (co-visitation) only | 0.228 (0.183 to 0.279) | 0.106 |
| Recently viewed items | 0.348 (0.295 to 0.410) | 0.293 |
| **Two-stage ranker** | **0.382** (0.327 to 0.447) | **0.312** |

**Ranker minus recently viewed, per visitor:** recall **+0.034** (0.007 to 0.063), NDCG +0.019
(0.002 to 0.036), MAP +0.012 (-0.008 to 0.031). With the 27 heavy visitors included: recall
+0.031 (0.005 to 0.061), NDCG +0.018 (-0.000 to 0.036); the conclusion does not change.

## What to take from this

- **The ranker is better than the strongest baseline, but only by about 3 recall points**, and
  the interval for the gain starts close to zero. In development the gain was 8 points; the
  smaller final gain is the more trustworthy estimate, since development choices were made on
  that week.
- **"Recently viewed" does most of the work.** It reaches 0.35; the two-stage ranker adds a
  little by mixing in similar and category items and ordering them.
- **Plain popularity is nearly useless** (0.03), and similar items or category popularity alone
  are far below recently viewed (0.23).
- **Candidate ceiling about 42%:** more than half of the items visitors went on to add or buy
  were not among the candidates. In this week **21% of target items had never been seen before
  the cutoff** (8.6% in the development week), which collaborative sources cannot propose.
- **The advantage did not hold up for thin histories:** by history size (1 to 2, 3 to 9, 10 or
  more events) the ranker's recall was 0.39, 0.39 and 0.37 against 0.35, 0.33 and 0.36 for
  recently viewed. Each group has 62 to 90 visitors, so these differences are within noise.
- Heavy visitors changed little.

## Limits

- One test week, 230 visitors; the interval on the gain is about 0.03 either side.
- Evaluated only on visitors who added to cart or bought in the target week (optimistic in
  absolute terms; fair for comparing methods).
- Offline logged data: no test of what happens when recommendations are shown.
- No item content, price or text: identifiers are hashed.
- The development experiment on retrieval (wider candidates, 60-day history) was the only
  alternative tried and was not adopted; the ranker's settings were not tuned.
