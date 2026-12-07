# Campaign simulation

Model: XGBoost / initial. Selection ID: 735bc3e296964271a42d9ee000f4556c.

Select 200 of 3,300 historical contact records in descending score order. Ties are resolved by source row ID. The ranking uses a fixed capacity.

- Observed subscriptions: **115** versus **22.5** expected from random selection.
- Precision@200: **57.5%**. Recall@200: **30.9%**. Lift@200: **5.10x**.
- Records at or above the classification threshold within the top 200: **200**.
- Random selection central 95% reference range: **14–32** subscriptions, estimated with 20,000 draws without replacement from the same pool.

The sensitivity scenarios express subscription value in units of one call cost. They assume the same cost for every call and equal value per subscription. No bank costs or revenue were supplied.

| Subscription value per call cost | Ranked net units | Random expected net units |
|---:|---:|---:|
| 1 | -85.0 | -177.5 |
| 2 | 30.0 | -154.9 |
| 5 | 375.0 | -87.3 |
| 10 | 950.0 | 25.5 |

This is a retrospective ranking of records collected across historical campaigns. There is no customer ID to deduplicate contacts, and the data do not identify the incremental effect of making a call. The pooled budget assumes all ranked records are available as a single pool.
