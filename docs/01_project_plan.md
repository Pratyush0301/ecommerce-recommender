# Project plan

## Business question

An online shop wants to show each visitor a short list of products they are likely to add to
their cart or buy in the following week (for example in an email or on the home page). Which
products should be shown, and how much better is a two-stage recommender than showing
bestsellers or the products the visitor just looked at?

## Data

Retailrocket e-commerce dataset (Kaggle): 2.76 million events (views, add-to-carts,
transactions) from 1.4 million visitors over 4.5 months in 2015, plus item properties and a
category tree. All identifiers and property values are hashed. Licence: CC BY-NC-SA 4.0, so the
data is not redistributed and the project is for non-commercial use. See
`docs/02_data_findings.md`.

## Task definition

- At a **cutoff time**, the system knows everything before it. For each visitor it must rank
  items; the **target** is the items the visitor adds to cart or buys in the **next 7 days**.
- Evaluated on visitors with some activity in the 30 days before the cutoff and at least one
  add-to-cart or purchase in the target week. This conditions on the future (a live system
  would also serve visitors who do nothing), so absolute scores are optimistic; comparisons
  between methods are what matters.
- Metrics: recall@20, NDCG@20, MAP@20, plus the share of target items the candidate stage
  contained (the ceiling for the ranker).

## Method

1. **Candidate retrieval (stage 1):** several cheap sources, each proposing items per visitor:
   recently viewed items, items similar to what the visitor viewed (item-item co-visitation),
   popular items overall and in the visitor's favourite categories.
2. **Ranking (stage 2):** a gradient-boosted classifier scores each candidate from features such
   as which sources proposed it, how recently and how often the visitor looked at it, its
   popularity and category match.
3. **Baselines** (must be beaten): popularity, recently viewed, and each retrieval source alone.

## Evaluation design

- **Time order only.** Co-visitation and popularity are rebuilt from events before each cutoff.
- Ranker trained on several earlier weekly cutoffs; tuned on one later cutoff (development);
  the last full week of data is the final test, run once with everything frozen.
- Results with and without **heavy visitors** (possible bots; 30 visitors have over 1,000
  events), since the dataset's own description warns about abnormal traffic.
- Bootstrap intervals over visitors, since evaluation is by visitor.

## Risks and limits

- Offline metrics on logged data reward what the old system already showed; no randomised test.
- Hashed data: no item names, prices or text, so no content understanding.
- 71% of visitors have a single event: personalisation is only possible for the rest.
- New items cannot be recommended by collaborative sources; their share is measured.
- One shop, 4.5 months, one test week.

## Roadmap

1. Setup and data checks (done) 2. Exploration 3. Splits and metrics 4. Baselines and retrieval
5. Ranker 6. Development results 7. One-time final test 8. Tests, README, GitHub 9. Interview guide
