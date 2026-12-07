# Model explainability

Model: XGBoost / initial. Selection ID: 735bc3e296964271a42d9ee000f4556c.

Global SHAP uses 700 randomly sampled held-out records. The largest mean absolute contributions are nr.employed, emp.var.rate, contact_telephone, euribor3m, cons.conf.idx. Macro features ordered by mean absolute SHAP: nr.employed, emp.var.rate, euribor3m, cons.conf.idx, cons.price.idx.

The three largest average training split gains are nr.employed, poutcome_success, emp.var.rate. Gain measures average objective improvement for tree splits using a feature. SHAP instead measures contribution to individual prediction scores.

## Local examples

Examples are the highest-scored observed positive and negative records. For XGBoost, contributions sum to the raw log-odds margin; displayed feature values come from the fitted preprocessor.

- Row 40173, actual 0, score 0.8525: largest absolute contribution nr.employed (+1.4903).
- Row 40117, actual 1, score 0.9230: largest absolute contribution nr.employed (+1.5684).

## Availability and interpretation

Client and prior-campaign fields can be used if available at scoring. Current contact channel and timing require a scheduled call, and the attempt number requires the current campaign history. Macro data must match the values published by the scoring date. The dataset does not record publication timestamps. Call duration is only known after the call. Gain and SHAP describe associations learned by the model; correlated macro indicators can share attribution and proxy for the campaign period.
