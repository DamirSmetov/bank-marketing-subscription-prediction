# Outlier Treatment

Method: **quantile** capping. Thresholds are learned on the train part and then applied
to the test part. No rows are dropped: values beyond a threshold are set to the threshold.

For this report the data (after removing duplicates) is split by time: the first 80% of rows
are train (32940 rows) and the last 20% are test (8236 rows). The final split
is set in the modeling part.

## Thresholds

| column | lower | upper | capped in train | capped in test |
|---|---|---|---|---|
| campaign | None | 16.0 | 304 | 0 |

## Decisions by column

| Column | Decision | Reason |
|---|---|---|
| `campaign` | cap at the 99th percentile of train | long right tail (max 56); only 1.6% of clients above the threshold subscribe, so the extreme values add nothing |
| `age` | **not capped** | every value from 17 to 98 is a real client; see the time shift below |
| `previous` | not capped | small counter from 0 to 7 |
| `pdays` | not capped | 999 is handled as a flag in the cleaning step |
| `duration` | not used in the main model | known only after the call |
| macro indicators | not capped | one value per month, no errors |

## Why `age` is not capped

The 99th percentile of `age` in train is **60**.

| Part | Clients older than 60 | Subscription rate among them |
|---|---|---|
| train | 0.43% | 40.6% |
| test | 9.3% | 46.5% |

In the later period the bank called many more older clients, and they subscribed often.
Capping `age` at the train threshold would turn all of them into the same age and remove this signal.
