"""Финальная проверка preprocessing pipeline (EPIC 2, #17).

Запуск:  python -m src.preprocessing.validate
Результат: reports/findings/pipeline_validation.md (таблица PASS / FAIL).
Если хотя бы одна проверка не прошла — скрипт завершается с кодом 1.

Проверки:
  - в выходе нет утечки (duration, y);
  - выход train и test имеет одинаковые колонки, без NaN / inf, только числа;
  - pipeline не использует y (fit с y и без y даёт одно и то же);
  - transform строки не зависит от других строк (по одной и пачкой — одинаково);
  - воспроизводимость: два независимых запуска дают одинаковый результат;
  - сохранение и загрузка через joblib дают тот же результат;
  - на перемешанных метках модель не лучше случайной (нет скрытой утечки target);
  - все варианты конфигурации собираются и работают.
"""
import copy
import sys
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, load_config
from src.data.load import load_raw, split_xy
from src.preprocessing.cleaning import drop_duplicates
from src.preprocessing.pipeline import build_preprocessor

TRAIN_END, VAL_END = 0.7, 0.8      # последние 20% (будущий test) не используются


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and np.allclose(a.to_numpy(float), b.to_numpy(float))


def check_no_leakage(out: pd.DataFrame, data_cfg: dict) -> tuple[bool, str]:
    banned = set(data_cfg["leakage_columns"]) | {data_cfg["target"]}
    found = [c for c in out.columns if c in banned or any(c.startswith(f"{b}_") for b in banned)]
    return not found, f"forbidden columns: {found}" if found else "duration and y are not in the output"


def check_schema(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[bool, str]:
    problems = []
    if list(tr.columns) != list(te.columns):
        problems.append("train/test columns differ")
    for name, d in (("train", tr), ("test", te)):
        if not all(pd.api.types.is_numeric_dtype(t) for t in d.dtypes):
            problems.append(f"non-numeric columns in {name}")
        elif not np.isfinite(d.to_numpy(float)).all():
            problems.append(f"NaN or inf in {name}")
    return not problems, "; ".join(problems) or f"{tr.shape[1]} numeric columns, no NaN/inf"


def check_ignores_target(X_tr, y_tr, cfg) -> tuple[bool, str]:
    a = build_preprocessor(cfg).fit(X_tr).transform(X_tr)
    b = build_preprocessor(cfg).fit(X_tr, y_tr).transform(X_tr)
    ok = _same(a, b)
    return ok, "fit(X) and fit(X, y) give the same result" if ok else "pipeline output depends on y"


def check_row_independence(pre, X_va, n_rows=200) -> tuple[bool, str]:
    sample = X_va.iloc[:n_rows]
    batch = pre.transform(sample)
    single = pd.concat([pre.transform(sample.iloc[[i]]) for i in range(len(sample))])
    shuffled = pre.transform(sample.sample(frac=1, random_state=0)).loc[sample.index]
    ok = _same(batch, single) and _same(batch, shuffled)
    return ok, ("row-by-row, batch and shuffled transforms are identical" if ok
                else "transform of a row depends on other rows")


def check_reproducible(X_tr, X_va, cfg) -> tuple[bool, str]:
    a = build_preprocessor(cfg).fit(X_tr).transform(X_va)
    b = build_preprocessor(cfg).fit(X_tr).transform(X_va)
    ok = _same(a, b)
    return ok, "two independent runs give identical output" if ok else "runs differ"


def check_save_load(pre, X_va) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pre.joblib"
        joblib.dump(pre, path)
        loaded = joblib.load(path)
    ok = _same(pre.transform(X_va), loaded.transform(X_va))
    return ok, "joblib save/load gives identical output" if ok else "loaded pipeline differs"


def check_permuted_labels(X_tr, y_tr, X_va, y_va, cfg, n_repeats=10, tol=0.05) -> tuple[bool, str]:
    """Если модель угадывает перемешанные метки — значит target где-то просачивается в признаки.

    Одна перестановка может случайно дать AUC 0.4 или 0.6: валидационное окно короткое,
    и в нём сильно влияют макро-признаки. Поэтому берём среднее по n_repeats перестановкам.
    """
    pre = build_preprocessor(cfg).fit(X_tr)
    Z_tr, Z_va = pre.transform(X_tr), pre.transform(X_va)
    rng = np.random.default_rng(42)
    aucs = []
    for _ in range(n_repeats):
        y_perm = rng.permutation(y_tr.to_numpy())
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Z_tr, y_perm)
        aucs.append(roc_auc_score(y_va, clf.predict_proba(Z_va)[:, 1]))
    real = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Z_tr, y_tr)
    real_auc = roc_auc_score(y_va, real.predict_proba(Z_va)[:, 1])
    mean = float(np.mean(aucs))
    ok = abs(mean - 0.5) < tol
    return ok, (f"mean ROC-AUC with shuffled labels = {mean:.3f} over {n_repeats} runs "
                f"(min {min(aucs):.3f}, max {max(aucs):.3f}); real labels: {real_auc:.3f}")


CONFIG_VARIANTS = {
    "onehot + standard (default)": {},
    "ordinal + no scaling (trees)": {"encoding": {"method": "ordinal"}, "scaling": {"method": "none"}},
    "unknown -> mode": {"unknown_strategy": "mode"},
    "unknown -> nan": {"unknown_strategy": "nan"},
    "all new features + cyclic month": {"features": {"month_encoding": "cyclic",
                                                     "add": ["campaign_log", "age_60_plus",
                                                             "previously_contacted", "has_any_loan"]}},
    "without macro": {"features": {"use_macro": False}},
    "PCA 95%": {"pca": {"enabled": True, "n_components": 0.95}},
    "robust scaler": {"scaling": {"method": "robust"}},
}


def merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in update.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def check_config_variants(X_tr, X_va, cfg) -> tuple[bool, str]:
    failed, sizes = [], []
    for name, upd in CONFIG_VARIANTS.items():
        try:
            out = build_preprocessor(merge(cfg, upd)).fit(X_tr).transform(X_va)
            if not np.isfinite(out.to_numpy(float)).all():
                raise ValueError("NaN/inf")
            sizes.append(f"{name}: {out.shape[1]}")
        except Exception as e:  # noqa: BLE001
            failed.append(f"{name} ({e})")
    return not failed, ("; ".join(sizes) if not failed else "failed: " + "; ".join(failed))


def run_all(X: pd.DataFrame, y: pd.Series, cfg: dict, data_cfg: dict) -> pd.DataFrame:
    n = len(X)
    i_tr, i_va = int(TRAIN_END * n), int(VAL_END * n)
    X_tr, y_tr = X.iloc[:i_tr], y.iloc[:i_tr]
    X_va, y_va = X.iloc[i_tr:i_va], y.iloc[i_tr:i_va]

    pre = build_preprocessor(cfg).fit(X_tr)
    out_tr, out_va = pre.transform(X_tr), pre.transform(X_va)

    checks = {
        "No leakage columns": lambda: check_no_leakage(out_tr, data_cfg),
        "Output schema": lambda: check_schema(out_tr, out_va),
        "Pipeline ignores y": lambda: check_ignores_target(X_tr, y_tr, cfg),
        "Row independence": lambda: check_row_independence(pre, X_va),
        "Reproducibility": lambda: check_reproducible(X_tr, X_va, cfg),
        "Save / load": lambda: check_save_load(pre, X_va),
        "Shuffled-label test": lambda: check_permuted_labels(X_tr, y_tr, X_va, y_va, cfg),
        "Config variants": lambda: check_config_variants(X_tr, X_va, cfg),
    }
    rows = []
    for name, check in checks.items():
        ok, details = check()
        rows.append({"check": name, "status": "PASS" if ok else "FAIL", "details": details})
    return pd.DataFrame(rows)


def build_report(results: pd.DataFrame, n_rows: int) -> str:
    table = "\n".join(
        ["| Check | Status | Details |", "|---|---|---|"]
        + [f"| {r.check} | {'✅' if r.status == 'PASS' else '❌'} {r.status} | {r.details} |"
           for r in results.itertuples()]
    )
    passed = (results["status"] == "PASS").sum()
    return f"""# Pipeline Validation

Data: `bank-additional-full.csv` after removing duplicates ({n_rows} rows).
Pipeline is fitted on the first {TRAIN_END:.0%} of rows and checked on rows {TRAIN_END:.0%}–{VAL_END:.0%}.
The last {1 - VAL_END:.0%} (future test set) is not used.

**Result: {passed} / {len(results)} checks passed.**

{table}

Run again with `python -m src.preprocessing.validate`.
"""


def main() -> pd.DataFrame:
    warnings.filterwarnings("ignore", message="Found unknown categories")
    cfg, data_cfg = load_config("preprocessing.yaml"), load_config()
    df, _ = drop_duplicates(load_raw())
    X, y = split_xy(df)

    results = run_all(X, y, cfg, data_cfg)
    out = PROJECT_ROOT / "reports" / "findings" / "pipeline_validation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(results, len(df)), encoding="utf-8")

    for r in results.itertuples():
        print(f"[{r.status}] {r.check}: {r.details}")
    print(f"Saved: {out}")
    if (results["status"] == "FAIL").any():
        sys.exit(1)
    return results


if __name__ == "__main__":
    main()
