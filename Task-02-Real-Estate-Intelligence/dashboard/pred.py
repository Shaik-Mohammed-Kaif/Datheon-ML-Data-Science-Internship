from __future__ import annotations

"""
DATHEON Prediction Studio
Standalone Streamlit app for California Housing block-group median value estimation.

Run:
    pip install -r requirements.txt
    streamlit run datheon_prediction_studio.py

This application trains and compares models only when the user requests it.
The target is a census block-group median value (USD), not an individual property appraisal.
"""

from pathlib import Path
from datetime import datetime, timezone
import io
import json
import uuid
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.svm import LinearSVR
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, GroupShuffleSplit
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="DATHEON | Prediction Studio",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    APP_DIR / "data" / "processed" / "housing_feature_engineered.csv",
    APP_DIR / "data" / "housing_feature_engineered.csv",
    APP_DIR.parent / "data" / "processed" / "housing_feature_engineered.csv",
    APP_DIR.parent / "data" / "housing_feature_engineered.csv",
    APP_DIR / "housing_feature_engineered.csv",
    APP_DIR / "housing_feature_engineered(1).csv",
    Path("/mnt/data/housing_feature_engineered(1).csv"),
    Path("/mnt/data/housing_feature_engineered.csv"),
]

RAW_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity",
]
NUMERIC_FEATURES = RAW_FEATURES[:-1]
CATEGORICAL_FEATURES = ["ocean_proximity"]
TARGET = "median_house_value"
OCEAN_OPTIONS = ["INLAND", "NEAR BAY", "<1H OCEAN", "NEAR OCEAN", "ISLAND"]

MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "datheon_housing_value_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
HISTORY_DIR = APP_DIR / "data"
HISTORY_PATH = HISTORY_DIR / "prediction_history.csv"

NAVY = "#20384B"
NAVY2 = "#2D4A60"
GOLD = "#B99158"
TEAL = "#527C78"
BLUE = "#6D8EAA"
CORAL = "#C47D68"
PURPLE = "#8C7FA3"
PAPER = "#F4F1EA"
WHITE = "#FFFFFF"
INK = "#263746"
MUTED = "#75838A"
LINE = "#E5DED2"
PALETTE = [GOLD, TEAL, BLUE, CORAL, PURPLE]

# ---------------------------------------------------------------------
# STYLE
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
    :root{--navy:#20384B;--gold:#B99158;--paper:#F4F1EA;--ink:#263746;--line:#BDB5A8;}
    html{scroll-behavior:smooth;scroll-padding-top:5rem;}
    body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#F4F1EA!important;color:#263746!important;}
    [data-testid="stAppViewContainer"]{overflow-x:clip!important;}
    [data-testid="stHeader"]{background:rgba(244,241,234,.96)!important;backdrop-filter:blur(10px);}
    [data-testid="stMainBlockContainer"]{max-width:1500px!important;padding:2.2rem clamp(1.15rem,2.6vw,2.7rem) 4rem!important;}
    [data-testid="stVerticalBlock"]{gap:1.05rem!important;}
    [data-testid="stHorizontalBlock"]{gap:1rem!important;align-items:stretch!important;}
    [data-testid="stElementContainer"]{scroll-margin-top:5rem;}
    [data-testid="stExpander"],[data-testid="stForm"],[data-testid="stDataFrame"],.stPlotlyChart{margin-bottom:.35rem!important;}
    h1,h2,h3,.serif{font-family:'Playfair Display',serif!important;color:#20384B!important;}
    p,div,span,label{font-family:'DM Sans',sans-serif;}
    .brand{background:#fff;border:2px solid #BDB5A8;border-radius:17px;padding:17px 22px;
      display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:16px;
      box-shadow:0 5px 20px rgba(32,56,75,.045);}
    .brand-name{font:700 28px 'Playfair Display',serif;letter-spacing:2px;color:#20384B;}
    .brand-sub{font-size:10px;letter-spacing:2px;color:#9B8057;text-transform:uppercase;margin-top:3px;}
    .brand-mark{width:46px;height:46px;border-radius:13px;background:#20384B;color:#F4EBDD;
      display:grid;place-items:center;font:600 25px 'Playfair Display',serif;box-shadow:0 5px 15px #20384B33;}
    .hero{background:linear-gradient(115deg,#1D3548 0%,#294B60 62%,#496675 100%);
      color:#fff;border-radius:19px;padding:29px 32px;margin:12px 0 20px;position:relative;overflow:hidden;}
    .hero:after{content:'';position:absolute;width:290px;height:290px;border:1px solid #ffffff22;
      border-radius:50%;right:-85px;top:-160px;box-shadow:0 0 0 25px #ffffff08,0 0 0 55px #ffffff06;}
    .hero-kicker{font-size:10px;letter-spacing:2.5px;text-transform:uppercase;color:#E7D4B2;margin-bottom:12px;}
    .hero-title{font:600 clamp(27px,3.2vw,42px) 'Playfair Display',serif;color:#fff!important;line-height:1.18;}
    .hero-desc{color:#E0E8E9;font-size:13px;margin-top:9px;max-width:760px;}
    .eyebrow{font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#9B8057;font-weight:700;}
    .card{background:#fff;border:2px solid #BDB5A8;border-radius:15px;padding:17px 18px;
      box-shadow:0 5px 18px rgba(32,56,75,.035);height:100%;}
    .kpi-label{font-size:10px;letter-spacing:1.4px;text-transform:uppercase;color:#75838A;font-weight:700;}
    .kpi-value{font:600 29px 'Playfair Display',serif;color:#20384B;margin:9px 0 3px;}
    .kpi-foot{font-size:11px;color:#879196;}
    .notice{background:#F9F6EF;border:1px solid #E7DCC8;border-left:4px solid #B99158;
      padding:13px 16px;border-radius:11px;color:#42535C;font-size:12px;line-height:1.6;}
    .success-note{background:#EDF5EF;border:1px solid #CFE2D3;border-left:4px solid #43865E;
      padding:13px 16px;border-radius:11px;color:#315C42;font-size:12px;line-height:1.6;}
    .danger-note{background:#FBEEEE;border:1px solid #EBD0CD;border-left:4px solid #B94E4A;
      padding:13px 16px;border-radius:11px;color:#783E3B;font-size:12px;line-height:1.6;}
    .stButton>button,.stDownloadButton>button{border-radius:9px!important;border:1px solid #20384B!important;
      background:#20384B!important;color:#fff!important;font-weight:600!important;min-height:38px;padding:.45rem .8rem!important;}
    [data-testid="stVerticalBlock"]{gap:.8rem;}
    [data-testid="stHorizontalBlock"]{gap:.85rem;}
    div[data-testid="stForm"]{border:2px solid #BDB5A8;border-radius:14px;padding:16px;background:#fff;}
    div[data-testid="stMetric"]{background:#fff;border:2px solid #BDB5A8;border-radius:12px;padding:12px 14px;}
    [data-testid="stDataFrame"]{border:2px solid #BDB5A8!important;border-radius:13px!important;overflow:hidden!important;background:#fff!important;}
    [data-testid="stDataFrame"] [role="grid"]{font-size:12px!important;}
    [data-testid="stDataFrame"] [role="columnheader"]{background:#20384B!important;color:#fff!important;font-weight:700!important;}
    [data-testid="stDataFrame"] [role="gridcell"]{border-color:#C8C0B4!important;}
    .section-kicker{font-size:10px;letter-spacing:.13em;text-transform:uppercase;color:#A17B48;font-weight:700;margin-bottom:5px;}
    .section-heading{font-family:'Playfair Display',serif;color:#20384B;font-size:23px;font-weight:600;margin:0 0 5px;}
    .section-subtitle{font-size:12px;color:#75838A;margin:0 0 14px;line-height:1.55;}
    .insight-card{background:#fff;border:2px solid #BDB5A8;border-radius:14px;padding:14px 16px;min-height:92px;box-shadow:0 3px 12px rgba(32,56,75,.035);}
    .insight-label{font-size:10px;letter-spacing:.08em;color:#75838A;text-transform:uppercase;font-weight:700;}
    .insight-value{font-size:24px;line-height:1.2;font-weight:700;color:#20384B;margin-top:7px;}
    .insight-foot{font-size:10px;color:#75838A;margin-top:4px;}
    .visual-panel{background:#fff;border:2px solid #BDB5A8;border-radius:15px;padding:12px 14px 8px;margin-bottom:12px;}
    .stPlotlyChart{background:#fff!important;border:2px solid #BDB5A8;border-radius:15px;padding:8px 10px 2px;} hr{border-top:2px solid #BDB5A8!important;margin:1.35rem 0!important;}
    @media(max-width:850px){[data-testid="stMainBlockContainer"]{padding:1rem .8rem 2rem!important;}.section-heading{font-size:20px;}}

    .stButton>button:hover,.stDownloadButton>button:hover{background:#2D4A60!important;border-color:#2D4A60!important;}
    div[data-baseweb="input"]>div,div[data-baseweb="select"]>div{border-radius:9px!important;background:#fff!important;}
    [data-testid="stDataFrame"]{border:2px solid #BDB5A8;border-radius:12px;overflow:hidden;}
    [data-testid="stSegmentedControl"]{background:#E9E4DA;border:1px solid #DDD5C9;border-radius:12px;padding:4px;}
    [data-testid="stSegmentedControl"] button{font-size:12px!important;font-weight:600!important;}
    [data-testid="stSegmentedControl"] button[aria-pressed="true"]{background:#20384B!important;color:#fff!important;}
    hr{border-color:#E5DED2!important;}
    .small-muted{font-size:11px;color:#7C898F;}
    /* Full-value KPI presentation: never abbreviate or clip long values. */
    .kpi-value,.insight-value{font-variant-numeric:tabular-nums;white-space:normal!important;
      overflow-wrap:anywhere;word-break:normal;line-height:1.18;max-width:100%;}
    .kpi-value{font-size:clamp(21px,2vw,29px)!important;}
    .insight-value{font-size:clamp(19px,1.8vw,25px)!important;}
    div[data-testid="stMetric"]{min-width:0;min-height:92px;padding:14px 16px!important;overflow:visible!important;}
    div[data-testid="stMetric"] [data-testid="stMetricValue"]{font-size:clamp(20px,2vw,29px)!important;
      white-space:normal!important;overflow-wrap:anywhere;line-height:1.2;}
    div[data-testid="stMetric"] [data-testid="stMetricLabel"]{white-space:normal!important;}
    .card,.insight-card,.visual-panel{min-width:0;margin-bottom:.35rem;}
    [data-testid="stPlotlyChart"]{max-width:100%;min-width:0;overflow:hidden!important;}\n    [data-testid="stDataFrame"]{max-width:100%;min-width:0;overflow:auto!important;}
    [data-testid="stDataFrame"] [role="grid"]{border-collapse:separate!important;}
    @media(prefers-reduced-motion:reduce){html{scroll-behavior:auto!important;}}
    @media(max-width:760px){[data-testid="stMainBlockContainer"]{padding:1rem .8rem 2rem!important;}
      .brand{padding:13px}.hero{padding:22px}.brand-name{font-size:22px}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# DATA AND ARTIFACT HELPERS
# ---------------------------------------------------------------------

def find_dataset() -> Path | None:
    for path in DATA_CANDIDATES:
        if path.is_file():
            return path
    # Search likely parent data folders without walking the entire drive.
    for base in [APP_DIR, *APP_DIR.parents[:3]]:
        for folder in (base / "data" / "processed", base / "data"):
            if folder.is_dir():
                for candidate in folder.glob("*.csv"):
                    try:
                        cols = set(pd.read_csv(candidate, nrows=0).columns)
                        if set(RAW_FEATURES + [TARGET]).issubset(cols):
                            return candidate
                    except Exception:
                        continue
    return None


@st.cache_data(show_spinner="Loading housing dataset…")
def load_dataset(path_text: str, modified_time: float) -> pd.DataFrame:
    frame = pd.read_csv(path_text)
    required = set(RAW_FEATURES + [TARGET])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return frame


def data_profile(frame: pd.DataFrame) -> dict:
    numeric = frame.select_dtypes(include=np.number)
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing": int(frame.isna().sum().sum()),
        "duplicates": int(frame.duplicated().sum()),
        "target_min": float(frame[TARGET].min()),
        "target_median": float(frame[TARGET].median()),
        "target_mean": float(frame[TARGET].mean()),
        "target_max": float(frame[TARGET].max()),
        "cap_count": int((frame[TARGET] >= 500001).sum()),
        "infinite": int((~np.isfinite(numeric)).sum().sum()),
    }


def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def model_candidates() -> dict:
    """Scikit-learn regression candidates with CPU-conscious defaults."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=9, min_samples_leaf=12, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=70, max_depth=18, min_samples_leaf=3, max_features=0.85, n_jobs=-1, random_state=42),
        "Support Vector Machine (LinearSVR)": LinearSVR(C=0.8, epsilon=0.1, max_iter=2500, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=65, min_samples_leaf=3, max_features=0.85, n_jobs=-1, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=90, learning_rate=0.10, max_leaf_nodes=20, l2_regularization=1.0, random_state=42),
        "Dummy baseline": DummyRegressor(strategy="median"),
    }


def make_model_pipeline(estimator, model_name: str) -> Pipeline:
    # HistGradientBoosting needs dense input; ColumnTransformer output is small
    # (9 raw features plus a few one-hot columns), so dense is safe here.
    preprocessor = make_preprocessor(scale_numeric=model_name in {
        "Linear Regression", "Ridge Regression", "Lasso", "Support Vector Machine (LinearSVR)"
    })
    preprocessor.set_params(sparse_threshold=0.0)
    return Pipeline([("preprocessor", preprocessor), ("model", clone(estimator))])


def income_strata(income: pd.Series, bins: int = 8) -> pd.Series:
    ranks = income.rank(method="first")
    return pd.qcut(ranks, q=bins, labels=False, duplicates="drop")


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_compare_models(frame: pd.DataFrame, progress=None, preferred_model: str = "Best CV model"):
    clean = frame[RAW_FEATURES + [TARGET]].copy()
    clean[TARGET] = pd.to_numeric(clean[TARGET], errors="coerce")
    clean = clean.dropna(subset=[TARGET])
    clean = clean[np.isfinite(clean[TARGET])]
    if len(clean) < 100:
        raise ValueError("At least 100 valid target rows are required.")

    X = clean[RAW_FEATURES].copy()
    y = clean[TARGET].astype(float).copy()
    strata = income_strata(X["median_income"], bins=5)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=strata
    )

    train_strata = income_strata(X_train["median_income"], bins=5)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    candidates = model_candidates()
    rows = []
    for index, (name, estimator) in enumerate(candidates.items(), start=1):
        if progress:
            progress.progress((index - 1) / (len(candidates) + 1),
                              text=f"Quick CV · {name} ({index}/{len(candidates)})")
        pipeline = make_model_pipeline(estimator, name)
        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=cv.split(X_train, train_strata),
            scoring=scoring, n_jobs=1, return_train_score=False,
            error_score="raise",
        )
        rows.append({
            "Model": name,
            "CV MAE (USD)": -float(np.mean(scores["test_mae"])),
            "CV RMSE (USD)": -float(np.mean(scores["test_rmse"])),
            "CV R²": float(np.mean(scores["test_r2"])),
            "CV RMSE SD": float(np.std(-scores["test_rmse"])),
        })

    comparison = pd.DataFrame(rows).sort_values("CV RMSE (USD)").reset_index(drop=True)
    cv_winner = str(comparison.iloc[0]["Model"])
    selected_name = cv_winner if preferred_model == "Best CV model" else preferred_model
    if selected_name not in candidates:
        raise ValueError(f"Unknown model selection: {selected_name}")

    if progress:
        progress.progress(0.82, text=f"Fitting final {selected_name} pipeline…")
    pipeline = make_model_pipeline(candidates[selected_name], selected_name)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = regression_metrics(y_test, predictions)

    # Geographic stress test is reported separately and does not select the model.
    geo_metrics = {}
    try:
        groups = X["latitude"].round(1).astype(str) + "_" + X["longitude"].round(1).astype(str)
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        tr_idx, te_idx = next(splitter.split(X, y, groups=groups))
        geo_pipe = make_model_pipeline(candidates[selected_name], selected_name)
        geo_pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        geo_metrics = regression_metrics(y.iloc[te_idx], geo_pipe.predict(X.iloc[te_idx]))
    except Exception as exc:
        geo_metrics = {"warning": str(exc)}

    diagnostics = pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": predictions,
        "Residual": y_test.to_numpy() - predictions,
    })
    metadata = {
        "model_version": "1.1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": selected_name,
        "feature_columns": RAW_FEATURES,
        "target_column": TARGET,
        "target_description": "California census block-group median house value in USD",
        "source_rows_used": int(len(clean)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": 42,
        "cv_strategy": "2-fold stratified CV on training partition; fixed 80/20 holdout",
        "selection_metric": "lowest mean CV RMSE" if preferred_model == "Best CV model" else "user-selected model",
        "cv_winner_model": cv_winner,
        "selection_preference": preferred_model,
        "comparison": comparison.to_dict(orient="records"),
        "random_holdout_metrics": metrics,
        "geographic_holdout_metrics": geo_metrics,
        "target_cap_value": 500001,
        "target_cap_records": int((y >= 500001).sum()),
        "target_cap_share": float((y >= 500001).mean()),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if progress:
        progress.progress(0.96, text="Saving model, metrics and holdout diagnostics…")
    joblib.dump(pipeline, MODEL_PATH, compress=2)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    diagnostics_path = MODEL_DIR / "holdout_diagnostics.csv"
    diagnostics.to_csv(diagnostics_path, index=False)
    if progress:
        progress.progress(1.0, text="Training complete.")
    return metadata, comparison, diagnostics, metrics


def load_saved_model():
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return model, metadata
    except Exception:
        return None, None


def validate_inputs(values: dict) -> tuple[bool, str]:
    for name in NUMERIC_FEATURES:
        try:
            value = float(values[name])
        except (TypeError, ValueError):
            return False, f"{name} must be numeric."
        if not np.isfinite(value):
            return False, f"{name} must be a finite number."
    if not (-124.5 <= float(values["longitude"]) <= -113.0):
        return False, "Longitude should be within the California source-data range (approximately -124.5 to -113.0)."
    if not (32.0 <= float(values["latitude"]) <= 42.5):
        return False, "Latitude should be within the California source-data range (approximately 32.0 to 42.5)."
    for name in ["total_rooms", "total_bedrooms", "population", "households"]:
        if float(values[name]) <= 0:
            return False, f"{name.replace('_', ' ').title()} must be greater than zero."
    if float(values["housing_median_age"]) <= 0 or float(values["median_income"]) <= 0:
        return False, "Housing age and median income must be greater than zero."
    if float(values["total_bedrooms"]) > float(values["total_rooms"]):
        return False, "Total bedrooms cannot exceed total rooms."
    if values["ocean_proximity"] not in OCEAN_OPTIONS:
        return False, "Choose a valid ocean proximity category."
    return True, ""


def append_history(records: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        records.to_csv(path, mode="a", header=False, index=False)
    else:
        records.to_csv(path, index=False)


def make_prediction_record(values: dict, prediction: float, metadata: dict, mode: str,
                           batch_id: str = "", source_row: int | None = None) -> dict:
    record = {
        "prediction_id": str(uuid.uuid4()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_id": batch_id,
        "source_row": source_row,
        "input_mode": mode,
        **{k: values[k] for k in RAW_FEATURES},
        "predicted_median_house_value": float(prediction),
        "model_version": metadata.get("model_version", "unknown"),
        "selected_model": metadata.get("selected_model", "unknown"),
    }
    return record


def money(value: float) -> str:
    return f"${value:,.0f}"


def plot_theme(fig, height=340, legend=False):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color=INK, size=11),
        margin=dict(l=48, r=20, t=25, b=55),
        showlegend=legend,
        hoverlabel=dict(bgcolor=NAVY, font=dict(color="#fff")),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#ECE7DE", zeroline=False, automargin=True)
    return fig


# ---------------------------------------------------------------------
# LOAD DATA AND MODEL
# ---------------------------------------------------------------------

dataset_path = find_dataset()
if dataset_path is None:
    st.error(
        "California Housing dataset not found. Place `housing_feature_engineered.csv` "
        "inside `data/processed/` next to this Python file, or in a parent project's data/processed folder."
    )
    st.code(
        "DATHEON_Prediction_Studio/\n"
        "├── datheon_prediction_studio.py\n"
        "└── data/\n"
        "    └── processed/\n"
        "        └── housing_feature_engineered.csv"
    )
    st.stop()

try:
    housing_df = load_dataset(str(dataset_path), dataset_path.stat().st_mtime)
except Exception as exc:
    st.error(f"Dataset loading error: {exc}")
    st.stop()

profile = data_profile(housing_df)
saved_model, model_metadata = load_saved_model()

# ---------------------------------------------------------------------
# HEADER AND NAVIGATION
# ---------------------------------------------------------------------

st.markdown(
    """
    <div class="brand">
      <div style="display:flex;align-items:center;gap:13px">
        <div class="brand-mark">D</div>
        <div><div class="brand-name">DATHEON</div>
        <div class="brand-sub">Housing Intelligence · Prediction Studio</div></div>
      </div>
      <div class="eyebrow">California · Machine Learning Workspace</div>
    </div>
    """,
    unsafe_allow_html=True,
)

pages = ["Overview", "Prediction", "Model Training", "Model Performance", "Decision Tree Lab", "Prediction History"]
# Streamlit warning fix: a keyed widget gets its initial value from Session State.
# Do not pass `default=` at the same time.
if "active_page" not in st.session_state:
    st.session_state["active_page"] = pages[0]
selected_page = st.segmented_control(
    "Prediction Studio pages",
    options=pages,
    key="active_page",
    selection_mode="single",
    label_visibility="collapsed",
    width="stretch",
)
if selected_page is None:
    selected_page = pages[0]

# Top-level source/model status strip.
status1, status2, status3 = st.columns(3)
with status1:
    st.markdown(f'<div class="small-muted">DATASET · {profile["rows"]:,} records · {profile["columns"]} columns</div>', unsafe_allow_html=True)
with status2:
    status_text = f"MODEL · {model_metadata['selected_model']}" if model_metadata else "MODEL · Not trained yet"
    st.markdown(f'<div class="small-muted">{status_text}</div>', unsafe_allow_html=True)
with status3:
    st.markdown(f'<div class="small-muted">HISTORY · {"Available" if HISTORY_PATH.exists() else "No saved predictions yet"}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# ---------------------------------------------------------------------

if selected_page == "Overview":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">DATHEON / HOUSING INTELLIGENCE</div>'
        '<div class="hero-title">A focused workspace for housing value estimation.</div>'
        '<div class="hero-desc">Explore the dataset, train and evaluate regression models, generate a single block-group estimate, and audit every saved prediction.</div></div>',
        unsafe_allow_html=True,
    )
    saved_count = 0
    if HISTORY_PATH.exists():
        try:
            saved_count = len(pd.read_csv(HISTORY_PATH))
        except Exception:
            saved_count = 0
    avg_target = profile["target_mean"]
    o1, o2, o3, o4 = st.columns(4)
    with o1:
        st.markdown(f'<div class="card"><div class="kpi-label">DATASET RECORDS</div><div class="kpi-value">{profile["rows"]:,}</div><div class="kpi-foot">California census block groups</div></div>', unsafe_allow_html=True)
    with o2:
        st.markdown(f'<div class="card"><div class="kpi-label">INPUT FEATURES</div><div class="kpi-value">{len(RAW_FEATURES)}</div><div class="kpi-foot">9 raw model inputs</div></div>', unsafe_allow_html=True)
    with o3:
        st.markdown(f'<div class="card"><div class="kpi-label">SAVED PREDICTIONS</div><div class="kpi-value">{saved_count:,}</div><div class="kpi-foot">Single-record prediction · local CSV audit history</div></div>', unsafe_allow_html=True)
    with o4:
        model_label = model_metadata["selected_model"] if model_metadata else "Not trained"
        st.markdown(f'<div class="card"><div class="kpi-label">ACTIVE MODEL</div><div class="kpi-value" style="font-size:20px">{model_label}</div><div class="kpi-foot">Saved pipeline status</div></div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown("#### Dataset snapshot")
        st.caption("Target: median_house_value · USD · block-group median, not individual listing price")
        fig = px.histogram(housing_df, x=TARGET, nbins=40, color_discrete_sequence=[GOLD],
                           title="Distribution of observed block-group median values")
        plot_theme(fig, 330, False)
        fig.update_layout(xaxis_tickprefix="$", yaxis_title="Number of records")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    with right:
        st.markdown("#### Workspace")
        st.markdown(
            '<div class="card"><b>01 · Prediction</b><br><span class="small-muted">Enter one block-group profile and estimate its median value.</span><hr>'
            '<b>02 · Model Training</b><br><span class="small-muted">Compare candidate models using quick cross-validation, then inspect the separate performance dashboard.</span><hr>'
            '<b>05 · Prediction History</b><br><span class="small-muted">Filter, analyze, inspect and export saved prediction records.</span></div>',
            unsafe_allow_html=True,
        )
        if model_metadata:
            test_metrics = model_metadata.get("random_holdout_metrics", {})
            st.markdown("#### Latest holdout evaluation")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("MAE", money(test_metrics.get("MAE", 0)))
            with m2:
                st.metric("RMSE", money(test_metrics.get("RMSE", 0)))
            with m3:
                st.metric("R²", f'{test_metrics.get("R2", 0):.3f}')
        else:
            st.info("No trained model yet. Open Model Training to compare and train candidate models.")

    st.markdown('<div class="notice">Important: the California Housing target is capped at $500,001 and represents a census block-group median. It is not an individual property valuation or a guaranteed sale price.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# PAGE 2 — SINGLE RECORD PREDICTION

# ---------------------------------------------------------------------

if selected_page == "Prediction":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">02 / 06 · Individual inference</div>'
        '<div class="hero-title">Estimate a housing market value.</div>'
        '<div class="hero-desc">Enter census block-group characteristics to estimate its median value, then explore the estimate against the observed value distribution, feature profile and California geography.</div></div>',
        unsafe_allow_html=True,
    )

    if saved_model is None:
        st.markdown('<div class="notice"><b>No trained model is available.</b> Train/evaluate models first in Model Training.</div>', unsafe_allow_html=True)

    available_models = [row.get("Model") for row in (model_metadata or {}).get("comparison", []) if row.get("Model")]
    if model_metadata and model_metadata.get("selected_model") not in available_models:
        available_models.insert(0, model_metadata["selected_model"])
    if not available_models:
        available_models = [model_metadata.get("selected_model", "No model trained")] if model_metadata else ["No model trained"]
    active_name = model_metadata.get("selected_model") if model_metadata else available_models[0]
    chosen_index = available_models.index(active_name) if active_name in available_models else 0
    prediction_model_choice = st.selectbox(
        "Choose ML model for this prediction", available_models, index=chosen_index,
        key="prediction_model_choice",
        help="Choose a model evaluated in Model Training. A different choice is fitted on the available labeled dataset before inference."
    )

    with st.form("single_prediction_form", clear_on_submit=False):
        st.markdown("#### Location and housing characteristics")
        col1, col2, col3 = st.columns(3)
        with col1:
            longitude = st.number_input("Longitude", min_value=-124.5, max_value=-113.0, value=-122.23, step=0.01, format="%.4f")
            latitude = st.number_input("Latitude", min_value=32.0, max_value=42.5, value=37.88, step=0.01, format="%.4f")
            ocean = st.selectbox("Ocean proximity", OCEAN_OPTIONS, index=2)
        with col2:
            age = st.number_input("Housing median age · years", min_value=1.0, max_value=60.0, value=30.0, step=1.0)
            income = st.number_input("Median income · source units ($10,000)", min_value=0.1, max_value=20.0, value=4.0, step=0.1)
            households = st.number_input("Households", min_value=1, max_value=100000, value=500, step=10)
        with col3:
            rooms = st.number_input("Total rooms", min_value=1, max_value=200000, value=2500, step=50)
            bedrooms = st.number_input("Total bedrooms", min_value=1, max_value=50000, value=500, step=10)
            population = st.number_input("Population", min_value=1, max_value=200000, value=1200, step=25)

        submitted = st.form_submit_button("Estimate median house value", width="stretch")

    if submitted:
        values = {
            "longitude": float(longitude),
            "latitude": float(latitude),
            "housing_median_age": float(age),
            "total_rooms": float(rooms),
            "total_bedrooms": float(bedrooms),
            "population": float(population),
            "households": float(households),
            "median_income": float(income),
            "ocean_proximity": ocean,
        }
        valid, message = validate_inputs(values)
        if not valid:
            st.error(message)
        elif saved_model is None:
            st.warning("Train and save a model from Model Training before requesting predictions.")
        else:
            if prediction_model_choice != model_metadata.get("selected_model"):
                try:
                    candidate = model_candidates()[prediction_model_choice]
                    fit_frame = housing_df[RAW_FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
                    deploy_pipeline = make_model_pipeline(candidate, prediction_model_choice)
                    deploy_pipeline.fit(fit_frame[RAW_FEATURES], fit_frame[TARGET].astype(float))
                    joblib.dump(deploy_pipeline, MODEL_PATH, compress=2)
                    model_metadata = dict(model_metadata)
                    model_metadata["selected_model"] = prediction_model_choice
                    model_metadata["model_version"] = "2.0.0"
                    model_metadata["deployed_for_prediction_at_utc"] = datetime.now(timezone.utc).isoformat()
                    METADATA_PATH.write_text(json.dumps(model_metadata, indent=2, default=str), encoding="utf-8")
                    saved_model = deploy_pipeline
                    st.success(f"{prediction_model_choice} fitted and activated.")
                except Exception as exc:
                    st.error(f"Could not fit selected model: {exc}")
                    st.stop()
            input_frame = pd.DataFrame([values], columns=RAW_FEATURES)
            estimate = float(saved_model.predict(input_frame)[0])
            # The source target is capped; clamp output to its observed target support.
            estimate = float(np.clip(estimate, profile["target_min"], 500001))
            record = make_prediction_record(values, estimate, model_metadata, "single")
            try:
                append_history(pd.DataFrame([record]), HISTORY_PATH)
                record["saved_to_csv"] = True
            except Exception as exc:
                record["saved_to_csv"] = False
                record["save_error"] = str(exc)
            st.session_state["last_prediction"] = record
            st.session_state["last_prediction_inputs"] = values

    result = st.session_state.get("last_prediction")
    if result:
        st.markdown("---")
        st.markdown("### Prediction result")
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(f'<div class="card"><div class="kpi-label">ESTIMATED BLOCK-GROUP MEDIAN</div><div class="kpi-value">{money(result["predicted_median_house_value"])}</div><div class="kpi-foot">USD · model estimate</div></div>', unsafe_allow_html=True)
        with k2:
            st.markdown(f'<div class="card"><div class="kpi-label">SELECTED MODEL</div><div class="kpi-value" style="font-size:21px">{result["selected_model"]}</div><div class="kpi-foot">Validated model pipeline</div></div>', unsafe_allow_html=True)
        with k3:
            st.markdown(f'<div class="card"><div class="kpi-label">MODEL VERSION</div><div class="kpi-value">{result["model_version"]}</div><div class="kpi-foot">Saved artifact version</div></div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="notice">This estimate represents a <b>census block-group median</b>, not an individual property appraisal or guaranteed sale price. Source values are capped at $500,001.</div>',
            unsafe_allow_html=True,
        )
        if result.get("saved_to_csv"):
            st.success(f"Prediction automatically saved to `{HISTORY_PATH}`.")
        elif result.get("save_error"):
            st.error(f"Prediction was generated but CSV auto-save failed: {result['save_error']}")

        # Prediction interpretation and supporting visuals.
        st.markdown("---")
        st.markdown(
            '<div class="section-kicker">INTERPRETATION / 01</div>'
            '<div class="section-heading">Prediction insights</div>'
            '<div class="section-subtitle">Compare this estimate with observed California block-group records. These visuals are descriptive context, not prediction confidence intervals.</div>',
            unsafe_allow_html=True,
        )

        predicted_value = float(result["predicted_median_house_value"])
        target_series = pd.to_numeric(housing_df[TARGET], errors="coerce").dropna()
        target_percentile = float((target_series <= predicted_value).mean() * 100) if len(target_series) else np.nan
        target_median = float(target_series.median()) if len(target_series) else np.nan
        target_mean = float(target_series.mean()) if len(target_series) else np.nan
        cap_share = float((target_series >= 500001).mean() * 100) if len(target_series) else 0.0
        median_gap = predicted_value - target_median if np.isfinite(target_median) else np.nan

        metric_cols = st.columns(4, gap="medium")
        metric_specs = [
            ("DATASET PERCENTILE", f"{target_percentile:.1f}th" if np.isfinite(target_percentile) else "—",
             "Share of observed values at or below estimate"),
            ("DATASET MEDIAN", money(target_median) if np.isfinite(target_median) else "—",
             f"{money(median_gap)} vs estimate" if np.isfinite(median_gap) else "Observed target median"),
            ("DATASET MEAN", money(target_mean) if np.isfinite(target_mean) else "—",
             "Mean observed block-group median"),
            ("TARGET CAP SHARE", f"{cap_share:.2f}%", "Records at the $500,001 ceiling"),
        ]
        for col, (label, value, foot) in zip(metric_cols, metric_specs):
            with col:
                st.markdown(
                    f'<div class="insight-card"><div class="insight-label">{label}</div>'
                    f'<div class="insight-value">{value}</div><div class="insight-foot">{foot}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="section-kicker" style="margin-top:22px">DISTRIBUTION / 02</div><div class="section-heading">Where does this estimate sit?</div><div class="section-subtitle">The vertical marker identifies your prediction; the dashed marker shows the dataset median.</div>', unsafe_allow_html=True)
        hist = px.histogram(
            target_series.to_frame(name=TARGET), x=TARGET, nbins=48,
            color_discrete_sequence=[BLUE],
        )
        hist.add_vline(x=predicted_value, line_color=CORAL, line_width=3,
                       annotation_text=f"Estimate · {money(predicted_value)}",
                       annotation_position="top")
        if np.isfinite(target_median):
            hist.add_vline(x=target_median, line_color=GOLD, line_dash="dash", line_width=2,
                           annotation_text=f"Median · {money(target_median)}",
                           annotation_position="bottom")
        plot_theme(hist, 360, False)
        hist.update_layout(xaxis_title="Observed median house value (USD)", yaxis_title="Block groups",
                           xaxis_tickprefix="$", bargap=.06)
        st.plotly_chart(hist, width="stretch", config={"displayModeBar": False, "responsive": True})

        st.markdown('<div class="section-kicker" style="margin-top:16px">FEATURE CONTEXT / 03</div><div class="section-heading">Your inputs vs dataset typical</div><div class="section-subtitle">Numeric inputs are normalized against each feature median. A value of 1.0 means equal to the dataset median; this is not a feature-importance chart.</div>', unsafe_allow_html=True)
        profile_rows = []
        for feature in NUMERIC_FEATURES:
            series = pd.to_numeric(housing_df[feature], errors="coerce").dropna()
            entered = float(result[feature])
            median_value = float(series.median()) if len(series) else np.nan
            if np.isfinite(median_value) and median_value != 0:
                profile_rows.append({
                    "Feature": feature.replace("_", " ").title(),
                    "Entered / dataset median": entered / median_value,
                    "Entered value": entered,
                    "Dataset median": median_value,
                })
        if profile_rows:
            profile_plot = pd.DataFrame(profile_rows).sort_values("Entered / dataset median")
            bar = px.bar(
                profile_plot, x="Entered / dataset median", y="Feature",
                orientation="h", color="Entered / dataset median",
                color_continuous_scale=["#D9E4E8", "#B99158", "#527C78"],
                hover_data={"Entered value":":,.2f", "Dataset median":":,.2f",
                            "Entered / dataset median":":.2f"},
            )
            bar.add_vline(x=1.0, line_color=NAVY, line_dash="dash", line_width=2,
                          annotation_text="Dataset median", annotation_position="top")
            plot_theme(bar, 360, False)
            bar.update_layout(xaxis_title="Multiple of dataset median", yaxis_title="",
                              coloraxis_showscale=False, showlegend=False)
            st.plotly_chart(bar, width="stretch", config={"displayModeBar": False, "responsive": True})

        st.markdown('<div class="section-kicker" style="margin-top:16px">GEOGRAPHIC CONTEXT / 04</div><div class="section-heading">California housing geography</div><div class="section-subtitle">Observed census block groups are colored by recorded median value. The star marks the input coordinates.</div>', unsafe_allow_html=True)
        geo_cols = {"longitude", "latitude", TARGET}
        if geo_cols.issubset(housing_df.columns):
            geo_data = housing_df[list(geo_cols)].dropna().copy()
            if len(geo_data) > 2200:
                geo_data = geo_data.sample(2200, random_state=42)
            geo_fig = px.scatter(
                geo_data, x="longitude", y="latitude", color=TARGET,
                color_continuous_scale=["#D8E2E7", "#6D8EAA", "#B99158", "#C47D68"],
                opacity=.62, hover_data={TARGET:":$,.0f"},
            )
            geo_fig.add_trace(go.Scatter(
                x=[float(result["longitude"])], y=[float(result["latitude"])],
                mode="markers+text", text=["YOUR INPUT"], textposition="top center",
                marker=dict(size=17, color=CORAL, symbol="star",
                            line=dict(color="#FFFFFF", width=2)),
                name="Prediction location",
                hovertemplate="Input location<br>Longitude %{x:.3f}<br>Latitude %{y:.3f}<extra></extra>",
            ))
            plot_theme(geo_fig, 430, True)
            geo_fig.update_layout(xaxis_title="Longitude", yaxis_title="Latitude",
                                  coloraxis_colorbar_title="Observed<br>USD",
                                  legend_title="")
            st.plotly_chart(geo_fig, width="stretch", config={"displayModeBar": False, "responsive": True})

        st.markdown('<div class="section-kicker" style="margin-top:16px">INPUT AUDIT / 05</div><div class="section-heading">Entered housing profile</div><div class="section-subtitle">Color coding highlights values above, near or below the dataset median. Ocean proximity is categorical and is not ranked.</div>', unsafe_allow_html=True)
        audit_rows = []
        for feature in NUMERIC_FEATURES:
            feature_series = pd.to_numeric(housing_df[feature], errors="coerce").dropna()
            feature_median = float(feature_series.median()) if len(feature_series) else np.nan
            entered = float(result[feature])
            ratio = entered / feature_median if np.isfinite(feature_median) and feature_median != 0 else np.nan
            if np.isfinite(ratio):
                status = "Above typical" if ratio > 1.10 else ("Below typical" if ratio < 0.90 else "Near typical")
            else:
                status = "Not available"
            audit_rows.append({
                "Feature": feature.replace("_", " ").title(),
                "Entered value": entered,
                "Dataset median": feature_median,
                "Relative to median": ratio,
                "Comparison": status,
            })
        audit_rows.append({
            "Feature": "Ocean Proximity",
            "Entered value": str(result["ocean_proximity"]),
            "Dataset median": "—",
            "Relative to median": np.nan,
            "Comparison": "Categorical",
        })
        audit_df = pd.DataFrame(audit_rows)

        def style_input_audit(frame):
            def comparison_style(value):
                if value == "Above typical":
                    return "background-color:#E5F1EC;color:#27634D;font-weight:600"
                if value == "Below typical":
                    return "background-color:#FBEAE6;color:#9B5144;font-weight:600"
                if value == "Near typical":
                    return "background-color:#F7F0DE;color:#87672F;font-weight:600"
                return "background-color:#EEF0F2;color:#59636D;font-weight:600"
            styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
            styles["Comparison"] = frame["Comparison"].map(comparison_style)
            return styles

        # Keep display columns Arrow-safe: a column must not mix floats and strings.
        audit_display = audit_df.copy()
        audit_display["Entered value"] = audit_display["Entered value"].map(
            lambda x: f"{x:,.2f}" if isinstance(x, (int, float, np.number)) and pd.notna(x) else str(x)
        ).astype("string")
        audit_display["Dataset median"] = audit_display["Dataset median"].map(
            lambda x: f"{x:,.2f}" if isinstance(x, (int, float, np.number)) and pd.notna(x) else str(x)
        ).astype("string")
        audit_display["Relative to median"] = audit_display["Relative to median"].map(
            lambda x: f"{x:.2f}×" if pd.notna(x) else "—"
        ).astype("string")
        styled_audit = audit_display.style.apply(style_input_audit, axis=None)
        st.dataframe(styled_audit, width="stretch", hide_index=True, height=360)

        st.markdown(
            '<div class="notice"><b>Interpretation:</b> the percentile describes the estimate’s position in the observed target distribution. The feature comparison is a descriptive median benchmark, not model feature importance. Neither provides prediction uncertainty. Use the holdout MAE/RMSE on Model Performance to understand typical model error.</div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------
# PAGE 3 — MODEL INSIGHTS AND TRAINING
# ---------------------------------------------------------------------

elif selected_page == "Model Training":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">03 / 06 · Model training</div>'
        '<div class="hero-title">Compare, validate and select.</div>'
        '<div class="hero-desc">Train candidate regression pipelines, compare cross-validation metrics and evaluate the selected model on held-out records.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="notice"><b>Leakage safeguards:</b> preprocessing is fitted inside each model pipeline. Candidate selection uses training-only cross-validation. The random holdout is evaluated only after the winning model is selected. A separate geographic holdout is reported as a stress test.</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="card"><div class="kpi-label">SOURCE RECORDS</div><div class="kpi-value">{profile["rows"]:,}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="card"><div class="kpi-label">RAW INPUT FEATURES</div><div class="kpi-value">{len(RAW_FEATURES)}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="card"><div class="kpi-label">TARGET CAP SHARE</div><div class="kpi-value">{profile["cap_count"]/profile["rows"]*100:.2f}%</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="card"><div class="kpi-label">MISSING CELLS</div><div class="kpi-value">{profile["missing"]:,}</div></div>', unsafe_allow_html=True)

    if saved_model and model_metadata:
        st.markdown(
            f'<div class="success-note"><b>Saved model available:</b> {model_metadata["selected_model"]} · version {model_metadata["model_version"]} · trained {model_metadata["created_at_utc"]}</div>',
            unsafe_allow_html=True,
        )
        test = model_metadata.get("random_holdout_metrics", {})
        if test:
            q1, q2, q3 = st.columns(3)
            with q1:
                st.markdown(f'<div class="card"><div class="kpi-label">TEST MAE</div><div class="kpi-value">{money(test.get("MAE",0))}</div></div>', unsafe_allow_html=True)
            with q2:
                st.markdown(f'<div class="card"><div class="kpi-label">TEST RMSE</div><div class="kpi-value">{money(test.get("RMSE",0))}</div></div>', unsafe_allow_html=True)
            with q3:
                st.markdown(f'<div class="card"><div class="kpi-label">TEST R²</div><div class="kpi-value">{test.get("R2",0):.3f}</div></div>', unsafe_allow_html=True)

    st.markdown("#### Quick train, compare and select")
    st.caption("Candidate selection is based on quick 2-fold cross-validation on the training partition. The untouched random holdout is evaluated only after model selection.")
    candidate_names = list(model_candidates().keys())
    preferred_model = st.selectbox(
        "Select final model",
        ["Best CV model"] + candidate_names,
        index=0,
        help="Best CV model selects the lowest mean cross-validation RMSE. Choose a named estimator to evaluate that model instead.",
        key="preferred_model_choice",
    )
    if st.button("Quick train + evaluate selected model", width="stretch", type="primary"):
        progress = st.progress(0, text="Preparing leakage-safe training workflow…")
        try:
            metadata, comparison, diagnostics, test_metrics = train_compare_models(
                housing_df, progress=progress, preferred_model=preferred_model
            )
            st.session_state["training_comparison"] = comparison
            st.session_state["training_diagnostics"] = diagnostics
            st.session_state["training_metadata"] = metadata
            st.success(f"Training complete. Selected model: {metadata['selected_model']}")
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.exception(exc)

    comparison = st.session_state.get("training_comparison")
    diagnostics = st.session_state.get("training_diagnostics")
    current_metadata = st.session_state.get("training_metadata", model_metadata)
    if comparison is not None:
        st.markdown("#### Cross-validation model comparison")
        display = comparison.copy()
        st.dataframe(
            display.style.background_gradient(
                cmap="GnBu", subset=["CV MAE (USD)", "CV RMSE (USD)", "CV R²"]
            ).format({
                "CV MAE (USD)": "${:,.0f}",
                "CV RMSE (USD)": "${:,.0f}",
                "CV R²": "{:.4f}",
                "CV RMSE SD": "${:,.0f}",
            }),
            width="stretch",
            hide_index=True,
        )
        chart = px.bar(
            comparison.sort_values("CV RMSE (USD)", ascending=True),
            x="CV RMSE (USD)", y="Model", orientation="h",
            color="CV RMSE (USD)", color_continuous_scale=["#D7E7DF", "#B99158", "#20384B"],
            title="Training-only cross-validation RMSE · lower is better",
        )
        plot_theme(chart, 360, False)
        chart.update_layout(coloraxis_showscale=False, xaxis_tickprefix="$")
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False, "responsive": True})

        if current_metadata:
            st.markdown(f'<div class="success-note"><b>Selected:</b> {current_metadata["selected_model"]} · selected using the configured strategy; see CV table for comparison.</div>', unsafe_allow_html=True)
            test_metrics = current_metadata.get("random_holdout_metrics", {})
            geo_metrics = current_metadata.get("geographic_holdout_metrics", {})
            st.markdown("#### Untouched random holdout")
            a, b, c = st.columns(3)
            with a:
                st.markdown(f'<div class="card"><div class="kpi-label">MAE</div><div class="kpi-value">{money(test_metrics.get("MAE",0))}</div></div>', unsafe_allow_html=True)
            with b:
                st.markdown(f'<div class="card"><div class="kpi-label">RMSE</div><div class="kpi-value">{money(test_metrics.get("RMSE",0))}</div></div>', unsafe_allow_html=True)
            with c:
                st.markdown(f'<div class="card"><div class="kpi-label">R²</div><div class="kpi-value">{test_metrics.get("R2",0):.3f}</div></div>', unsafe_allow_html=True)

            if "MAE" in geo_metrics:
                st.markdown("#### Geographic holdout stress test")
                ga, gb, gc = st.columns(3)
                with ga:
                    st.markdown(f'<div class="card"><div class="kpi-label">GEOGRAPHIC MAE</div><div class="kpi-value">{money(geo_metrics["MAE"])}</div></div>', unsafe_allow_html=True)
                with gb:
                    st.markdown(f'<div class="card"><div class="kpi-label">GEOGRAPHIC RMSE</div><div class="kpi-value">{money(geo_metrics["RMSE"])}</div></div>', unsafe_allow_html=True)
                with gc:
                    st.markdown(f'<div class="card"><div class="kpi-label">GEOGRAPHIC R²</div><div class="kpi-value">{geo_metrics["R2"]:.3f}</div></div>', unsafe_allow_html=True)
            elif "warning" in geo_metrics:
                st.warning(f"Geographic stress test unavailable: {geo_metrics['warning']}")

        if diagnostics is not None:
            st.markdown("#### Holdout diagnostics")
            d1, d2 = st.columns(2)
            with d1:
                fig = px.scatter(
                    diagnostics, x="Actual", y="Predicted",
                    opacity=.45, color="Residual",
                    color_continuous_scale=["#527C78", "#E2C58E", "#C47D68"],
                    title="Actual vs predicted",
                )
                low = min(diagnostics["Actual"].min(), diagnostics["Predicted"].min())
                high = max(diagnostics["Actual"].max(), diagnostics["Predicted"].max())
                fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                                         name="Ideal fit", line=dict(color=NAVY, dash="dash")))
                plot_theme(fig, 360, True)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
            with d2:
                fig = px.histogram(
                    diagnostics, x="Residual", nbins=45,
                    color_discrete_sequence=[TEAL], title="Holdout residual distribution",
                )
                fig.add_vline(x=0, line_dash="dash", line_color=GOLD, line_width=2)
                plot_theme(fig, 360, False)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})

    st.markdown("---")
    st.markdown("#### Model artifact")
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as file:
            st.download_button(
                "Download trained model pipeline",
                file.read(),
                file_name="datheon_housing_value_pipeline.joblib",
                mime="application/octet-stream",
                width="stretch",
            )
        st.download_button(
            "Download model metadata",
            METADATA_PATH.read_bytes(),
            file_name="model_metadata.json",
            mime="application/json",
            width="stretch",
        )
    else:
        st.caption("No model artifact exists yet. Run model comparison above to create it.")

# ---------------------------------------------------------------------
# PAGE 4 — MODEL PERFORMANCE DASHBOARD
# ---------------------------------------------------------------------

elif selected_page == "Model Performance":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">04 / 06 · MODEL PERFORMANCE</div>'
        '<div class="hero-title">Understand model quality, not just its score.</div>'
        '<div class="hero-desc">Review validation accuracy, compare candidate models, inspect holdout errors and understand where the selected model performs better or worse.</div></div>',
        unsafe_allow_html=True,
    )
    if not model_metadata:
        st.info("No saved model metrics yet. Open Model Training and run the quick training workflow first.")
    else:
        meta = model_metadata
        metrics = meta.get("random_holdout_metrics", {})
        geo = meta.get("geographic_holdout_metrics", {})
        st.markdown(f'<div class="success-note"><b>Selected model:</b> {meta.get("selected_model","—")} · version {meta.get("model_version","—")} · trained {meta.get("created_at_utc","—")}</div>', unsafe_allow_html=True)

        a, b, c, d = st.columns(4)
        with a:
            st.metric("Holdout R²", f'{metrics.get("R2", 0):.3f}', help="R² is not classification accuracy; it measures explained variance.")
        with b:
            st.metric("Holdout MAE", money(metrics.get("MAE", 0)))
        with c:
            st.metric("Holdout RMSE", money(metrics.get("RMSE", 0)))
        with d:
            st.metric("Holdout records", f'{meta.get("test_rows", 0):,}')

        st.caption("Regression task: do not interpret R² as classification accuracy. Lower MAE/RMSE and higher R² are generally preferred.")
        comparison_records = meta.get("comparison", [])
        if comparison_records:
            comp = pd.DataFrame(comparison_records).sort_values("CV RMSE (USD)")
            st.markdown("#### Candidate model leaderboard")
            chart = px.bar(
                comp.sort_values("CV RMSE (USD)", ascending=True),
                x="CV RMSE (USD)", y="Model", orientation="h",
                color="Model", color_discrete_sequence=PALETTE,
                title="Cross-validation RMSE · lower is better",
            )
            plot_theme(chart, 330, False)
            chart.update_layout(showlegend=False, xaxis_tickprefix="$")
            st.plotly_chart(chart, width="stretch", config={"displayModeBar": False, "responsive": True})
            st.dataframe(
                comp.style.format({
                    "CV MAE (USD)": "${:,.0f}",
                    "CV RMSE (USD)": "${:,.0f}",
                    "CV R²": "{:.3f}",
                    "CV RMSE SD": "${:,.0f}",
                }),
                width="stretch", hide_index=True,
            )

        if geo and "MAE" in geo:
            st.markdown("#### Generalization stress test")
            g1, g2, g3 = st.columns(3)
            with g1:
                st.metric("Geographic MAE", money(geo["MAE"]))
            with g2:
                st.metric("Geographic RMSE", money(geo["RMSE"]))
            with g3:
                st.metric("Geographic R²", f'{geo["R2"]:.3f}')
            st.caption("Geographic split groups nearby rounded latitude/longitude cells. It is a stress test, not a second tuning set.")

        diag_path = MODEL_DIR / "holdout_diagnostics.csv"
        if diag_path.exists():
            diag = pd.read_csv(diag_path)
            if {"Actual", "Predicted", "Residual"}.issubset(diag.columns):
                st.markdown("#### Holdout diagnostic charts")
                x1, x2 = st.columns(2)
                with x1:
                    fig = px.scatter(diag, x="Actual", y="Predicted", opacity=.4,
                                     color="Residual", color_continuous_scale=["#527C78", "#E2C58E", "#C47D68"],
                                     title="Actual vs predicted · closer to diagonal is better")
                    lo = float(min(diag["Actual"].min(), diag["Predicted"].min()))
                    hi = float(max(diag["Actual"].max(), diag["Predicted"].max()))
                    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                             name="Ideal", line=dict(color=NAVY, dash="dash")))
                    plot_theme(fig, 350, True)
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
                with x2:
                    fig = px.histogram(diag, x="Residual", nbins=40,
                                       color_discrete_sequence=[TEAL],
                                       title="Residual distribution · centered near zero is preferred")
                    fig.add_vline(x=0, line_dash="dash", line_color=GOLD)
                    plot_theme(fig, 350, False)
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
                st.markdown("#### Error summary")
                e1, e2, e3 = st.columns(3)
                with e1:
                    st.metric("Mean residual", money(diag["Residual"].mean()))
                with e2:
                    st.metric("Median absolute error", money(diag["Residual"].abs().median()))
                with e3:
                    st.metric("90th percentile absolute error", money(diag["Residual"].abs().quantile(.90)))
                st.download_button(
                    "Download holdout diagnostics CSV",
                    diag.to_csv(index=False).encode("utf-8"),
                    "datheon_holdout_diagnostics.csv", "text/csv",
                    width="stretch",
                )
        else:
            st.warning("Holdout diagnostic file is missing. Retrain from Model Training to regenerate it.")

# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# PAGE 5 — DECISION TREE LAB
# ---------------------------------------------------------------------

elif selected_page == "Decision Tree Lab":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">05 / 06 · MODEL EXPLAINABILITY</div>'
        '<div class="hero-title">Explore the decision tree.</div>'
        '<div class="hero-desc">Build an interpretable regression tree to inspect feature thresholds, branching rules and leaf-level estimates. The diagram and path update when you rebuild the tree or change the selected sample.</div></div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        depth = st.slider("Maximum depth", 2, 5, 3, key="dt_depth")
    with c2:
        min_leaf = st.slider("Minimum records per leaf", 20, 250, 80, step=10, key="dt_leaf")
    with c3:
        sample_size = st.select_slider("Training sample", [3000, 5000, 8000, 12000, 16000], value=8000, key="dt_sample")

    if st.button("Build decision tree", type="primary", width="stretch"):
        try:
            dt_frame = housing_df[RAW_FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
            if len(dt_frame) > sample_size:
                dt_frame = dt_frame.sample(sample_size, random_state=42)
            dt_pipe = make_model_pipeline(
                DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=42),
                "Decision Tree"
            )
            dt_pipe.fit(dt_frame[RAW_FEATURES], dt_frame[TARGET].astype(float))
            st.session_state["dt_pipe"] = dt_pipe
            st.session_state["dt_frame"] = dt_frame
            st.session_state["dt_rows"] = len(dt_frame)
            st.session_state["dt_depth_built"] = depth
        except Exception as exc:
            st.error(f"Tree build failed: {exc}")

    dt_pipe = st.session_state.get("dt_pipe")
    dt_frame = st.session_state.get("dt_frame")
    if dt_pipe is not None and dt_frame is not None:
        dt_model = dt_pipe.named_steps["model"]
        pre = dt_pipe.named_steps["preprocessor"]
        names = list(pre.get_feature_names_out())
        tree_structure = dt_model.tree_

        st.markdown("#### Example decision path")
        row_idx = st.slider("Training sample row", 0, len(dt_frame) - 1, 0, key="dt_path_row")
        sample_x = dt_frame[RAW_FEATURES].iloc[[row_idx]]
        transformed = pre.transform(sample_x)
        path = dt_model.decision_path(transformed)
        leaf = int(dt_model.apply(transformed)[0])
        node_ids = path.indices[path.indptr[0]:path.indptr[1]]
        leaf_prediction = float(dt_pipe.predict(sample_x)[0])
        st.metric("Leaf prediction", money(leaf_prediction))

        path_data = []
        for node in node_ids:
            left_child = int(tree_structure.children_left[node])
            right_child = int(tree_structure.children_right[node])
            if left_child != right_child:
                feature_idx = int(tree_structure.feature[node])
                threshold = float(tree_structure.threshold[node])
                path_data.append({
                    "Node": int(node),
                    "Feature": names[feature_idx],
                    "Threshold": threshold,
                    "Branch": "Left (≤)" if transformed[0, feature_idx] <= threshold else "Right (>)"
                })

        st.markdown("#### Interactive decision tree")
        st.caption("Hover over a node to inspect its split rule, sample count and estimated value. Gold nodes show the selected sample's route.")

        # Calculate a tidy top-down layout for the browser-native Plotly tree.
        node_x, node_y, node_custom = {}, {}, {}
        edge_x, edge_y = [], []

        def _layout_tree(node_id, depth=0, left=0.0, right=1.0):
            midpoint = (left + right) / 2.0
            node_x[node_id] = midpoint
            node_y[node_id] = -depth
            left_child = int(tree_structure.children_left[node_id])
            right_child = int(tree_structure.children_right[node_id])
            if left_child != right_child:
                _layout_tree(left_child, depth + 1, left, midpoint)
                _layout_tree(right_child, depth + 1, midpoint, right)

        _layout_tree(0)

        for node_id in range(tree_structure.node_count):
            left_child = int(tree_structure.children_left[node_id])
            right_child = int(tree_structure.children_right[node_id])
            if left_child != right_child:
                for child_id in (left_child, right_child):
                    edge_x.extend([node_x[node_id], node_x[child_id], None])
                    edge_y.extend([node_y[node_id], node_y[child_id], None])

        path_set = set(int(node) for node in node_ids)
        node_colors = []
        for node_id in range(tree_structure.node_count):
            left_child = int(tree_structure.children_left[node_id])
            right_child = int(tree_structure.children_right[node_id])
            samples = int(tree_structure.n_node_samples[node_id])
            estimate = float(tree_structure.value[node_id].reshape(-1)[0])
            if left_child == right_child:
                rule = "Leaf"
            else:
                feature_idx = int(tree_structure.feature[node_id])
                rule = f"{names[feature_idx]} ≤ {tree_structure.threshold[node_id]:,.3f}"
            node_custom[node_id] = [node_id, rule, samples, estimate]
            node_colors.append("#D6A84F" if node_id in path_set else
                               ("#35566B" if left_child == right_child else "#8FA3AA"))

        import plotly.graph_objects as go
        tree_fig = go.Figure()
        tree_fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(color="rgba(95,112,119,0.55)", width=2),
            hoverinfo="skip", showlegend=False
        ))
        tree_fig.add_trace(go.Scatter(
            x=[node_x[i] for i in range(tree_structure.node_count)],
            y=[node_y[i] for i in range(tree_structure.node_count)],
            mode="markers+text",
            text=[str(i) for i in range(tree_structure.node_count)],
            textposition="middle center",
            textfont=dict(color="#FFFFFF", size=10),
            marker=dict(size=30, color=node_colors, line=dict(color="#263746", width=1.2)),
            customdata=[node_custom[i] for i in range(tree_structure.node_count)],
            hovertemplate=(
                "<b>Node %{customdata[0]}</b><br>%{customdata[1]}"
                "<br>Rows: %{customdata[2]:,}"
                "<br>Estimated value: $%{customdata[3]:,.0f}<extra></extra>"
            ),
            showlegend=False
        ))
        tree_fig.update_layout(
            height=max(430, min(760, 180 + 112 * (max(node_y.values()) * -1 + 1))),
            margin=dict(l=12, r=12, t=18, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, fixedrange=True),
            yaxis=dict(visible=False, fixedrange=True),
            hoverlabel=dict(bgcolor="#263746", font_color="#FFFFFF"),
            dragmode=False
        )
        st.plotly_chart(tree_fig, width="stretch",
                        config={"displayModeBar": False, "responsive": True})
        st.caption("Gold = selected decision path · Blue = leaf · Slate = split node")

        st.markdown("#### Feature importance")
        importance = pd.DataFrame({
            "Feature": names,
            "Importance": dt_model.feature_importances_
        })
        importance = importance[importance["Importance"] > 0].sort_values(
            "Importance", ascending=True
        ).tail(12)
        if not importance.empty:
            importance_fig = go.Figure(go.Bar(
                x=importance["Importance"],
                y=importance["Feature"],
                orientation="h",
                marker=dict(color="#C79A45", line=dict(color="#263746", width=0.8)),
                hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>"
            ))
            importance_fig.update_layout(
                height=max(300, 34 * len(importance)),
                margin=dict(l=12, r=18, t=12, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Feature importance",
                           gridcolor="rgba(95,112,119,0.18)", zeroline=False),
                yaxis=dict(title=None, automargin=True),
                showlegend=False
            )
            st.plotly_chart(importance_fig, width="stretch",
                            config={"displayModeBar": False, "responsive": True})

        if path_data:
            st.markdown("#### Decision rules for selected row")
            path_df = pd.DataFrame(path_data)
            path_df["Threshold"] = path_df["Threshold"].map(lambda value: f"{value:,.3f}")
            st.dataframe(path_df, width="stretch", hide_index=True)
    else:
        st.info("Choose settings and build the tree to view its diagram and decision path.")

# PAGE 4 — PREDICTION HISTORY AND ANALYTICS
# ---------------------------------------------------------------------

elif selected_page == "Prediction History":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">PREDICTION AUDIT / CSV LEDGER</div>'
        '<div class="hero-title">Analyze saved prediction activity.</div>'
        '<div class="hero-desc">Every saved single prediction is appended to one local CSV ledger with timestamp, input features, model name and version, and estimated value.</div></div>',
        unsafe_allow_html=True,
    )
    if not HISTORY_PATH.exists():
        st.info("No prediction history yet. Generate a prediction; successful predictions are saved automatically to CSV.")
    else:
        try:
            history = pd.read_csv(HISTORY_PATH)
            required_history_cols = {"prediction_id", "created_at_utc", "predicted_median_house_value", "selected_model"}
            missing_history_cols = required_history_cols - set(history.columns)
            if missing_history_cols:
                st.error(f"History CSV is missing expected columns: {sorted(missing_history_cols)}")
            elif history.empty:
                st.info("The history CSV exists but contains no records.")
            else:
                history["created_at_utc"] = pd.to_datetime(history["created_at_utc"], errors="coerce", utc=True)
                history["predicted_median_house_value"] = pd.to_numeric(history["predicted_median_house_value"], errors="coerce")
                filtered = history.copy()

                f1, f2, f3 = st.columns(3)
                with f1:
                    models = sorted(filtered["selected_model"].dropna().astype(str).unique().tolist())
                    chosen_models = st.multiselect("Filter by model", models, default=models)
                with f2:
                    modes = sorted(filtered["input_mode"].dropna().astype(str).unique().tolist()) if "input_mode" in filtered else []
                    chosen_modes = st.multiselect("Prediction type", modes, default=modes)
                with f3:
                    min_est = float(filtered["predicted_median_house_value"].min())
                    max_est = float(filtered["predicted_median_house_value"].max())
                    if min_est == max_est:
                        value_range = (min_est, max_est)
                        st.caption(f"Estimate: {money(min_est)}")
                    else:
                        value_range = st.slider("Estimated value range · USD", min_est, max_est, (min_est, max_est), step=max(1.0, (max_est-min_est)/100), format="$%d")

                filtered = filtered[filtered["selected_model"].astype(str).isin(chosen_models)]
                if "input_mode" in filtered and chosen_modes:
                    filtered = filtered[filtered["input_mode"].astype(str).isin(chosen_modes)]
                elif "input_mode" in filtered and not chosen_modes:
                    filtered = filtered.iloc[0:0]
                filtered = filtered[filtered["predicted_median_house_value"].between(value_range[0], value_range[1])]

                p1, p2, p3, p4 = st.columns(4)
                with p1:
                    st.metric("Filtered predictions", f"{len(filtered):,}")
                with p2:
                    st.metric("Average estimate", money(filtered["predicted_median_house_value"].mean()) if len(filtered) else "—")
                with p3:
                    st.metric("Median estimate", money(filtered["predicted_median_house_value"].median()) if len(filtered) else "—")
                with p4:
                    st.metric("Models represented", f'{filtered["selected_model"].nunique() if len(filtered) else 0}')

                if len(filtered):
                    chart_data = filtered.dropna(subset=["created_at_utc"]).copy()
                    if len(chart_data):
                        daily = chart_data.set_index("created_at_utc").resample("D")["predicted_median_house_value"].agg(["count", "mean"]).reset_index()
                        c1, c2 = st.columns(2)
                        with c1:
                            fig = px.line(daily, x="created_at_utc", y="count", markers=True,
                                          title="Saved predictions over time", color_discrete_sequence=[TEAL])
                            plot_theme(fig, 300, False)
                            fig.update_layout(yaxis_title="Prediction count", xaxis_title="")
                            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
                        with c2:
                            fig = px.histogram(filtered, x="predicted_median_house_value", color="selected_model",
                                               nbins=30, barmode="overlay", opacity=.75,
                                               title="Distribution of saved estimates",
                                               color_discrete_sequence=PALETTE)
                            plot_theme(fig, 300, True)
                            fig.update_layout(xaxis_tickprefix="$", xaxis_title="Estimated block-group median")
                            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})

                    st.markdown("#### Saved records")
                    display_history = filtered.sort_values("created_at_utc", ascending=False).copy()
                    st.dataframe(display_history, width="stretch", height=380, hide_index=True)
                    st.download_button(
                        "Export filtered history CSV",
                        display_history.to_csv(index=False).encode("utf-8"),
                        "datheon_prediction_history_filtered.csv",
                        "text/csv",
                        width="stretch",
                    )
                else:
                    st.warning("No history rows match the selected filters.")

                with st.expander("CSV storage details"):
                    st.code(str(HISTORY_PATH), language="text")
                    st.caption("The app appends each saved prediction to this CSV. Keep a backup before manually editing or deleting rows.")
                    st.download_button(
                        "Download complete history CSV",
                        history.to_csv(index=False).encode("utf-8"),
                        "datheon_prediction_history_all.csv",
                        "text/csv",
                        width="stretch",
                    )
        except Exception as exc:
            st.error(f"Could not read prediction history: {exc}")

# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------

st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">'
    '<span class="eyebrow">DATHEON · HOUSING INTELLIGENCE</span>'
    '<span class="small-muted">California Housing · Descriptive ML estimation · Single-record prediction · local CSV audit history</span>'
    '</div>',
    unsafe_allow_html=True,
)
