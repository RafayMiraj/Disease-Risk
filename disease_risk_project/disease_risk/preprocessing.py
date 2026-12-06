"""Shared preprocessing code (used by train.py AND app.py so the saved pipeline can be unpickled)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "disease"
NUMERIC_BASE = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
ENGINEERED = ["hr_reserve_pct", "high_bp", "high_chol", "age_x_oldpeak"]
RAW_FEATURES = NUMERIC_BASE + CATEGORICAL

# Human-readable labels for the UI / charts
LABELS = {
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)", "fbs": "Fasting blood sugar > 120 mg/dl", "restecg": "Resting ECG result",
    "thalach": "Max heart rate achieved", "exang": "Exercise-induced angina", "oldpeak": "ST depression (oldpeak)",
    "slope": "Slope of peak-exercise ST segment", "ca": "Major vessels coloured by fluoroscopy",
    "thal": "Thalassemia (thal) result",
    "hr_reserve_pct": "Heart-rate reserve used (%)", "high_bp": "High BP flag (>=140)",
    "high_chol": "High cholesterol flag (>=240)", "age_x_oldpeak": "Age x ST depression",
}
CATEGORY_NAMES = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
    "fbs": {0: "No (<=120)", 1: "Yes (>120)"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
}


def load_and_clean(path="data/heart.csv", verbose=False):
    """Load raw data, fix label direction, remove duplicates, flag invalid codes as missing."""
    df = pd.read_csv(path)
    # In this Cleveland copy target=1 means 'no disease' -> recode so 1 == heart disease present
    df[TARGET] = 1 - df.pop("target")
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    # Invalid categorical codes (documented in UCI description) -> NaN, imputed later in the pipeline
    df["ca"] = df["ca"].where(df["ca"].between(0, 3))
    df["thal"] = df["thal"].where(df["thal"].between(1, 3))
    if verbose:
        print(f"Rows: {n0} -> {len(df)} after removing {n0 - len(df)} duplicate(s)")
        print("Missing values after flagging invalid codes:\n", df.isna().sum()[lambda s: s > 0])
    return df


def detect_outliers_iqr(df, cols=NUMERIC_BASE, k=1.5):
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        rows.append({"feature": c, "lower_bound": lo, "upper_bound": hi,
                     "n_outliers": int(((df[c] < lo) | (df[c] > hi)).sum())})
    return pd.DataFrame(rows)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns to [Q1-k*IQR, Q3+k*IQR]; bounds learned on training data only."""
    def __init__(self, cols=None, k=1.5):
        self.cols, self.k = cols, k

    def fit(self, X, y=None):
        self.bounds_ = {}
        for c in self.cols:
            q1, q3 = X[c].quantile([.25, .75]); iqr = q3 - q1
            self.bounds_[c] = (q1 - self.k * iqr, q3 + self.k * iqr)
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds clinically-motivated features. Works on the raw DataFrame."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        max_hr_pred = (220 - X["age"]).clip(lower=1)
        X["hr_reserve_pct"] = X["thalach"] / max_hr_pred * 100      # % of age-predicted max HR reached
        X["high_bp"] = (X["trestbps"] >= 140).astype(int)
        X["high_chol"] = (X["chol"] >= 240).astype(int)
        X["age_x_oldpeak"] = X["age"] * X["oldpeak"]
        return X


def build_preprocessor():
    num_cols = NUMERIC_BASE + ["hr_reserve_pct", "age_x_oldpeak"]
    cat_cols = CATEGORICAL + ["high_bp", "high_chol"]
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    ct = ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])
    return Pipeline([("clip", IQRClipper(cols=NUMERIC_BASE)), ("fe", FeatureEngineer()), ("ct", ct)])
