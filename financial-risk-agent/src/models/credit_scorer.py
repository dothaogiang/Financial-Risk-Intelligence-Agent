import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH     = ROOT / "data/raw/cs-training.csv"
MODEL_PATH    = ROOT / "data/processed/credit_model.joblib"
SCALER_PATH   = ROOT / "data/processed/scaler.joblib"
METADATA_PATH = ROOT / "data/processed/model_metadata.json"

FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio",
    "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate", "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents",
    "total_late_payments", "debt_to_income",
    "credit_utilization_per_line", "has_real_estate",
]
TARGET = "SeriousDlqin2yrs"

# Best params từ Optuna
BEST_PARAMS = {
    "n_estimators"    : 376,
    "max_depth"       : 4,
    "learning_rate"   : 0.0246,
    "subsample"       : 0.6757,
    "colsample_bytree": 0.6182,
    "min_child_weight": 6,
    "eval_metric"     : "auc",
    "random_state"    : 42,
    "verbosity"       : 0,
}
BEST_THRESHOLD = 0.7368


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, index_col=0)
    df["MonthlyIncome"]      = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1)
    df["DebtRatio"] = df["DebtRatio"].clip(0, 10)
    df["age"]       = df["age"].clip(18, 100)

    # Feature engineering
    df["total_late_payments"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"] +
        df["NumberOfTime60-89DaysPastDueNotWorse"] +
        df["NumberOfTimes90DaysLate"]
    )
    df["debt_to_income"] = df["DebtRatio"] * df["MonthlyIncome"]
    df["credit_utilization_per_line"] = (
        df["RevolvingUtilizationOfUnsecuredLines"] /
        (df["NumberOfOpenCreditLinesAndLoans"] + 1)
    )
    df["has_real_estate"] = (df["NumberRealEstateLoansOrLines"] > 0).astype(int)
    return df


def train():
    print("📊 Loading data...")
    df = load_and_clean()
    print(f"   Shape: {df.shape} | Default rate: {df[TARGET].mean():.2%}")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print("🚀 Training best model (Optuna-tuned XGBoost)...")
    model = xgb.XGBClassifier(
        **BEST_PARAMS,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    )
    model.fit(X_train_sc, y_train)

    y_proba = model.predict_proba(X_test_sc)[:, 1]
    y_pred  = (y_proba >= BEST_THRESHOLD).astype(int)

    print(f"\n✅ ROC-AUC      : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"✅ Avg Precision: {average_precision_score(y_test, y_proba):.4f}")
    print(f"✅ Threshold    : {BEST_THRESHOLD}")
    print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))

    (ROOT / "data/processed").mkdir(exist_ok=True)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"💾 Saved → {MODEL_PATH}")

    return model, scaler


def predict(input_data: dict) -> dict:
    """Dùng cho LangGraph tool — Phase 4"""
    model    = joblib.load(MODEL_PATH)
    scaler   = joblib.load(SCALER_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    threshold = metadata.get("best_threshold", BEST_THRESHOLD)

    # Feature engineering cho input
    d = dict(input_data)
    d["total_late_payments"] = (
        d.get("NumberOfTime30-59DaysPastDueNotWorse", 0) +
        d.get("NumberOfTime60-89DaysPastDueNotWorse", 0) +
        d.get("NumberOfTimes90DaysLate", 0)
    )
    d["debt_to_income"] = d.get("DebtRatio", 0) * d.get("MonthlyIncome", 0)
    d["credit_utilization_per_line"] = (
        d.get("RevolvingUtilizationOfUnsecuredLines", 0) /
        (d.get("NumberOfOpenCreditLinesAndLoans", 1) + 1)
    )
    d["has_real_estate"] = int(d.get("NumberRealEstateLoansOrLines", 0) > 0)

    df    = pd.DataFrame([d])[FEATURES]
    df_sc = scaler.transform(df)

    proba      = model.predict_proba(df_sc)[0][1]
    is_default = proba >= threshold
    risk_level = "HIGH" if proba > 0.7 else "MEDIUM" if proba > 0.3 else "LOW"

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df_sc)
    top_factors = sorted(
        zip(FEATURES, shap_values[0]),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:3]

    return {
        "default_probability": round(float(proba), 4),
        "is_default"         : bool(is_default),
        "risk_level"         : risk_level,
        "top_risk_factors"   : [
            {"feature": f, "impact": round(float(v), 4)}
            for f, v in top_factors
        ],
    }


if __name__ == "__main__":
    train()