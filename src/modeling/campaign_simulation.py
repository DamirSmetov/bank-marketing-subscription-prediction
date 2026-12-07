"""Compare model top-200 with random selection of historical contacts."""

import numpy as np
import pandas as pd

from src.modeling.final_evaluation import CALL_CAPACITY, top_k_metrics
from src.modeling.models import RANDOM_STATE
from src.modeling.post_evaluation import FINDINGS, TABLES, load_final_run, write_csv, write_report


def main() -> None:
    """Evaluate a fixed call budget using the frozen test scores."""
    run = load_final_run()
    pool = run.predictions
    k = CALL_CAPACITY
    ranking = top_k_metrics(pool, k=k)
    ranked = pool.sort_values(["score", "row_id"], ascending=[False, True]).head(k)
    observed = int(ranking["top_k_observed_positives"])
    expected = float(ranking["random_expected_positives_at_k"])
    positives = int(pool["actual"].sum())
    rng = np.random.default_rng(RANDOM_STATE)
    random_outcomes = rng.hypergeometric(positives, len(pool) - positives, k, size=20_000)
    lower, upper = np.quantile(random_outcomes, [0.025, 0.975]).astype(int)
    above_threshold = int(ranked["score"].ge(run.threshold).sum())

    summary = pd.DataFrame([{
        "selection_id": run.selection_id,
        "candidate": run.candidate,
        "pool_size": len(pool),
        "pool_positives": positives,
        "pool_positive_rate": positives / len(pool),
        "validation_threshold": run.threshold,
        "top_k_above_threshold": above_threshold,
        "random_subscriptions_p025": lower,
        "random_subscriptions_p975": upper,
        **ranking,
    }])
    write_csv(TABLES / run.selection_id / "campaign_simulation.csv", summary)

    sensitivity = pd.DataFrame([
        {
            "selection_id": run.selection_id,
            "subscription_value_in_call_costs": ratio,
            "model_net_call_cost_units": observed * ratio - k,
            "random_expected_net_call_cost_units": expected * ratio - k,
        }
        for ratio in (1, 2, 5, 10)
    ])
    write_csv(TABLES / run.selection_id / "campaign_sensitivity.csv", sensitivity)

    lines = [
        "# Campaign simulation",
        "",
        f"Model: {run.candidate}. Selection ID: {run.selection_id}.",
        "",
        f"Select {k} of {len(pool):,} historical contact records in descending score order. "
        "Ties are resolved by source row ID. The ranking uses a fixed capacity.",
        "",
        f"- Observed subscriptions: **{observed}** versus **{expected:.1f}** expected from random selection.",
        f"- Precision@{k}: **{ranking['precision_at_k']:.1%}**. Recall@{k}: **{ranking['recall_at_k']:.1%}**. "
        f"Lift@{k}: **{ranking['lift_at_k']:.2f}x**.",
        f"- Records at or above the classification threshold within the top {k}: **{above_threshold}**.",
        f"- Random selection central 95% reference range: **{lower}–{upper}** subscriptions, "
        "estimated with 20,000 draws without replacement from the same pool.",
        "",
        "The sensitivity scenarios express subscription value in units of one call cost. "
        "They assume the same cost for every call and equal value per subscription. No bank "
        "costs or revenue were supplied.",
        "",
        "| Subscription value per call cost | Ranked net units | Random expected net units |",
        "|---:|---:|---:|",
    ]
    for row in sensitivity.itertuples(index=False):
        lines.append(
            f"| {row.subscription_value_in_call_costs} | {row.model_net_call_cost_units:.1f} "
            f"| {row.random_expected_net_call_cost_units:.1f} |"
        )
    lines.extend([
        "",
        "This is a retrospective ranking of records collected across historical campaigns. "
        "There is no customer ID to deduplicate contacts, and the data do not identify the "
        "incremental effect of making a call. The pooled budget assumes all ranked records "
        "are available as a single pool.",
    ])
    write_report(FINDINGS / run.selection_id / "business_simulation.md", "\n".join(lines) + "\n")
    print(f"Top {k}: {observed} observed subscriptions; random expectation: {expected:.1f}.")


if __name__ == "__main__":
    main()
