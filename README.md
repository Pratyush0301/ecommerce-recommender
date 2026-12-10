# Two-Stage Product Recommender

An online shop wants to show each visitor a short list of products they are likely to add to
their cart or buy in the following week. This project builds a **two-stage recommender**
(cheap candidate sources first, then a gradient-boosted ranker) on real browsing data, and asks
honestly how much better it is than simply showing what the visitor just looked at.

## Headline results

Final test: one week (from 7 September 2015), 230 visitors who had history and added to cart or
bought that week, settings frozen on earlier weeks, run once. Top 20 items per visitor.

| Method | Recall@20 | NDCG@20 |
|---|---|---|
| Popular items | 0.032 | 0.016 |
| Popular items in the visitor's categories | 0.229 | 0.139 |
| Similar items (co-visitation) | 0.228 | 0.106 |
| Recently viewed items | 0.348 | 0.293 |
| **Two-stage ranker** | **0.382** | **0.312** |

![Recall@20 by method](reports/figures/recall_by_method.png)

- The ranker beat the strongest baseline by **0.034 recall (95% interval 0.007 to 0.063)**:
  a real but small gain. In development the gain was larger (0.081), so the smaller final
  figure is the better estimate.
- **"What the visitor looked at" does most of the work**; 73% of add-to-carts follow a view of
  the same item. Plain popularity is almost useless.
- **More than half of the items visitors went on to buy were not among the candidates**, and
  21% had never been seen before the cutoff.
- Only 230 visitors per week: intervals are wide, and the MAP difference is not distinguishable
  from zero.

## Data

[Retailrocket e-commerce dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
on Kaggle: 2.76 million events (views, add-to-carts, transactions) from 1.4 million visitors
over 4.5 months in 2015, plus item properties and a category tree. All identifiers and most
values are hashed. Licence: **CC BY-NC-SA 4.0 (non-commercial, share-alike)**, so the data is not
included here and the project is for non-commercial use. A Kaggle login is needed to download it.

Checks reproduced every count stated on the page, and found 460 duplicate rows, a very uneven
visitor population (71% have a single event) and **30 visitors with more than 1,000 events**
(about 15% of transactions), possibly bots ([details](docs/02_data_findings.md)).

## Method

```mermaid
flowchart LR
    A[Events before<br/>a cutoff] --> B[Candidate sources]
    B --> C[Features]
    C --> D[Gradient-boosted<br/>ranker]
    D --> E[Top 20 items]
    E --> F[Compare with next<br/>7 days]
```

- **Task:** at a cutoff, rank items per visitor; relevant items are those added to cart or
  bought in the next 7 days. Visitors with history in the last 30 days.
- **Stage 1, candidates:** recently viewed items, similar items (cosine similarity from who else
  touched the same items), popular items, and popular items in the visitor's favourite
  categories (about 80 candidates per visitor).
- **Stage 2, ranker:** `HistGradientBoostingClassifier` on 24 features (sources, how recently
  and how often the visitor touched the item, popularity, category share, availability, visitor
  activity).
- **Time order:** everything is rebuilt from events before the cutoff; a test checks that adding
  future events changes no feature. The ranker is trained at 27 cutoffs (8 June to 31 July,
  overlapping target weeks), tuned on the week of 10 August and tested once on 7 September.
- **Heavy visitors** (over 300 events in the window) are excluded from shared statistics and
  evaluation, and results with them are in the reports.

## Limitations

- **Offline evaluation on logged data**; no randomised test, so effects of showing the
  recommendations are unknown.
- **Evaluated only on visitors who added to cart or bought in the target week**, so absolute
  numbers are optimistic. Comparisons between methods are what matter.
- **One shop, 4.5 months, one test week.**
- No item names, prices or text (hashed), so no content-based recommendation.
- The ranker's settings were not tuned, and only one retrieval variant was tried.
- The time zone is not stated.

## Setup and reproduction

Python 3.12 is required. Download the Kaggle zip, and place `events.csv`, `category_tree.csv`,
`item_properties_part1.csv` and `item_properties_part2.csv` in `data/raw/`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts/check_env.py
python scripts/prepare_data.py   # verifies checksums, cleans, writes parquet
python scripts/run_dev.py        # development run (about 10 minutes)
python scripts/run_final.py      # final test, once (about 10 minutes)
python scripts/make_figures.py
pytest
```

Settings are in `configs/config.yaml`; every random choice uses the seed in it.

## Project layout

```
configs/       settings
docs/          plan, data findings, development and final results
scripts/       runnable steps
src/recsys/    data, split, retrieval, candidates, ranker, metrics, evaluation, pipeline
tests/         unit tests (including a leakage test)
```

## Licence

Code: MIT, see [LICENSE](LICENSE). Data: CC BY-NC-SA 4.0 (Retailrocket), not redistributed.
