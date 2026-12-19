"""
DATHEON — Customer Churn Intelligence
Single-file Streamlit ML application.

Expected artifacts (auto-discovered):
07_Trained_Models/
    best_churn_model.joblib
    preprocessing_pipeline.joblib          # if preprocessing is separate
    model_metadata.json
    feature_names.json
    feature_columns.json
    ml_preparation_metadata.json

The app supports:
1) A combined sklearn Pipeline saved as the classifier artifact.
2) A separate fitted preprocessing_pipeline.joblib + classifier artifact.

Important:
- This app does not retrain or modify the saved model.
- It will stop with a clear diagnostic if artifact/schema compatibility fails.
- joblib files must come from a trusted source.
"""

from __future__ import annotations

import json
import os
import sqlite3
import hashlib
import warnings
from datetime import datetime, timezone
from pathlib import Path
from sklearn.base import clone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------
# APP CONFIG + THEME
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="DATHEON | Churn Analytics Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_NAME = "DATHEON"
DEFAULT_THRESHOLD = 0.50
TARGET = "Churn"

THEMES = {
    "Obsidian Dark": {
        "bg": "#050608", "panel": "rgba(13, 16, 22, 0.98)", "panel2": "rgba(19, 24, 32, 0.99)",
        "text": "#F7FAFC", "muted": "#B3BEC9", "accent": "#39E6C2", "accent2": "#63B8FF",
        "border": "rgba(104, 220, 202, 0.42)", "danger": "#FF7185", "warning": "#F2C66D", "success": "#55D6A5",
    },
    "Cream Luxury": {
        "bg": "#F2EBDD", "panel": "rgba(255, 251, 242, 0.96)", "panel2": "rgba(246, 237, 220, 0.98)",
        "text": "#241D16", "muted": "#625342", "accent": "#94652D", "accent2": "#B88645",
        "border": "rgba(112, 78, 37, 0.42)", "danger": "#A93636", "warning": "#805515", "success": "#236344",
    },
    "Ivory White": {
        "bg": "#F7F8FA", "panel": "rgba(255, 255, 255, 0.97)", "panel2": "rgba(239, 243, 248, 0.98)",
        "text": "#1C2735", "muted": "#68778A", "accent": "#315F9D", "accent2": "#5A91C9",
        "border": "rgba(49, 95, 157, 0.20)", "danger": "#C34D61", "warning": "#A87527", "success": "#25805B",
    },
}

# ---------------------------------------------------------------------
# PATH DISCOVERY
# ---------------------------------------------------------------------
def discover_project_root() -> Path:
    env_root = os.getenv("DATHEON_PROJECT_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root).resolve()

    here = Path(__file__).resolve().parent
    candidates = [here, *here.parents]
    for candidate in candidates:
        if (candidate / "07_Trained_Models").exists():
            return candidate
        if (candidate / "01_Dataset").exists() and (candidate / "06_Streamlit_Applications").exists():
            return candidate
    return here


PROJECT_ROOT = discover_project_root()
MODEL_DIR_CANDIDATES = [
    PROJECT_ROOT / "07_Trained_Models",
    PROJECT_ROOT / "07_Trained_Models" / "Supervised" / "best_model",
    PROJECT_ROOT / "07_Trained_Models" / "supervised" / "best_model",
    PROJECT_ROOT / "07_Trained_Models" / "Best_Model",
]
DATA_CANDIDATES = [
    PROJECT_ROOT / "01_Dataset" / "Raw" / "Telco-Customer-Churn.csv",
    PROJECT_ROOT / "01_Dataset" / "Raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    PROJECT_ROOT / "01_Dataset" / "Telco-Customer-Churn.csv",
    PROJECT_ROOT / "02_Data_Preparation" / "Processed" / "cleaned_telco_churn.csv",
    PROJECT_ROOT / "02_Data_Preparation" / "Processed" / "ml_feature_engineered.csv",
]


def find_file(names: list[str], directories: list[Path]) -> Path | None:
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    # Search project tree as a fallback, but avoid expensive hidden folders.
    try:
        for name in names:
            matches = list(PROJECT_ROOT.glob(f"**/{name}"))
            matches = [p for p in matches if ".venv" not in str(p) and "site-packages" not in str(p)]
            if matches:
                return matches[0]
    except Exception:
        pass
    return None


MODEL_PATH = find_file(
    ["best_churn_model.joblib", "best_model.joblib", "selected_churn_model.joblib"],
    MODEL_DIR_CANDIDATES,
)
PREPROCESSOR_PATH = find_file(
    ["preprocessing_pipeline.joblib", "preprocessor.joblib"],
    MODEL_DIR_CANDIDATES,
)
MODEL_META_PATH = find_file(["model_metadata.json"], MODEL_DIR_CANDIDATES)
FEATURE_NAMES_PATH = find_file(["feature_names.json"], MODEL_DIR_CANDIDATES)
FEATURE_COLUMNS_PATH = find_file(["feature_columns.json"], MODEL_DIR_CANDIDATES)
ML_PREP_META_PATH = find_file(["ml_preparation_metadata.json"], MODEL_DIR_CANDIDATES)

# ---------------------------------------------------------------------
# STYLE
# ---------------------------------------------------------------------
def apply_theme(theme_name: str) -> dict:
    t = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
        .stApp {{
            background:{t['bg']};
            color:{t['text']};
        }}
        [data-testid="stSidebar"], [data-testid="stSidebarNav"] {{display:none;}}
        [data-testid="stHeader"] {{background:transparent;}}
        .stApp, .stApp p, .stApp label, .stApp li, .stApp span, .stApp small,
        .stApp [data-testid="stMarkdownContainer"], .stApp h1, .stApp h2, .stApp h3,
        .stApp h4, .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"] {{color:{t['text']} !important;}}
        .stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stCaptionContainer"] p {{color:{t['text']} !important;}}
        .stApp input, .stApp textarea, .stApp [data-baseweb="select"] *,
        .stApp [data-baseweb="input"] *, .stApp [data-baseweb="textarea"] * {{
            color:{t['text']} !important; -webkit-text-fill-color:{t['text']} !important;
        }}
        .stApp [data-testid="stDataFrame"] *, .stApp [data-testid="stTable"] * {{color:{t['text']} !important;}}
        .stApp [data-testid="stAlert"] {{background:{t['panel2']} !important; border:2px solid {t['border']} !important;}}
        .stApp [data-testid="stAlert"] *, .stApp [data-testid="stAlert"] p {{color:{t['text']} !important; -webkit-text-fill-color:{t['text']} !important;}}
        .stApp [data-testid="stExpander"] {{background:{t['panel']} !important; border:2px solid {t['border']} !important; border-radius:14px !important;}}
        .stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary *,
        .stApp [data-testid="stTab"], .stApp [data-testid="stTab"] * {{color:{t['text']} !important; -webkit-text-fill-color:{t['text']} !important;}}
        .stApp [data-testid="stExpander"] summary {{background:{t['panel2']} !important;}}
        .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *,
        .stApp .stCaption, .stApp footer, .stApp footer * {{color:{t['muted']} !important; -webkit-text-fill-color:{t['muted']} !important;}}
        .stApp [data-testid="stMarkdownContainer"] small {{color:{t['muted']} !important;}}
        .stApp [data-testid="stSlider"] *, .stApp [data-testid="stNumberInput"] *,
        .stApp [data-testid="stSelectbox"] *, .stApp [data-testid="stMultiSelect"] * {{color:{t['text']} !important;}}
        .stTextInput input, .stNumberInput input, .stTextArea textarea,
        .stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div,
        .stDateInput input, .stTimeInput input {{background:{t['panel2']} !important; color:{t['text']} !important;
            border:1.5px solid {t['border']} !important; border-radius:10px !important;}}
        [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {{background:{t['panel2']} !important;}}
        [role="option"], [data-baseweb="menu"] * {{color:{t['text']} !important;}}
        div[data-testid="stForm"] button[kind="primary"], .stButton button[kind="primary"] {{
            background:linear-gradient(110deg,{t['accent']} 0%,{t['accent2']} 100%) !important;
            color:#04110F !important; border:1.5px solid {t['accent']} !important; font-weight:900 !important;}}
        div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stTabs"],
        div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"],
        div[data-testid="stMetric"] {{border:2px solid {t['border']} !important; border-radius:14px !important;}}
        .stApp [data-testid="stMarkdownContainer"] a {{color:{t['accent']} !important;}}
        .stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {{color:{t['text']} !important;}}
        .stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {{color:{t['text']} !important;}}
        .stApp [data-testid="stCaptionContainer"] p {{font-weight:500 !important;}}
        .stApp [data-baseweb="select"] [aria-selected="true"] {{background:{t['accent']}22 !important;}}
        div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {{border:2px solid {t['border']} !important; border-radius:15px !important; overflow:hidden;}}
        div[data-testid="stPlotlyChart"] iframe {{background:{t['panel']} !important;}}
        .stApp [data-testid="stMarkdownContainer"] .footer-line {{color:{t['muted']} !important;}}
        .st-key-datheon-theme-orbit {{display:flex; align-items:center; justify-content:center;}}
        .st-key-datheon-theme-orbit div[data-testid="stButton"] {{width:48px;}}
        .st-key-datheon-theme-orbit div[data-testid="stButton"] button {{
            width:46px; height:46px; min-height:46px; padding:0; border-radius:50%;
            color:{t['accent']}; font-size:25px; font-weight:900;
            border:1px solid {t['accent']};
            background:radial-gradient(circle at 35% 30%, {t['accent']}38, {t['panel2']} 72%);
            box-shadow:0 0 0 4px {t['accent']}12, 0 0 22px {t['accent']}35, inset 0 1px 5px rgba(255,255,255,.14);
            transition:transform .25s ease, box-shadow .25s ease, filter .25s ease;
        }}
        .st-key-datheon-theme-orbit div[data-testid="stButton"] button:hover {{
            transform:rotate(35deg) scale(1.07); filter:brightness(1.14);
            box-shadow:0 0 0 6px {t['accent']}18, 0 0 30px {t['accent']}55;
        }}
        .theme-current {{text-align:left; color:{t['text']}; font-size:10px; font-weight:900; letter-spacing:1.1px; white-space:nowrap; padding-left:2px;}}
        .theme-dot {{display:inline-block; width:8px; height:8px; margin-right:7px; border-radius:50%; background:{t['accent']}; box-shadow:0 0 10px {t['accent']}; vertical-align:middle;}}
        .block-container {{padding-top:.8rem; padding-bottom:2.2rem; max-width:1680px;}}
        div[role="radiogroup"] {{gap:7px; flex-wrap:wrap;}}
        div[role="radiogroup"] label {{
            background:{t['panel']}; border:1px solid {t['border']}; border-radius:12px;
            padding:9px 13px; min-height:40px; transition:all .2s ease;
            backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
        }}
        div[role="radiogroup"] label:hover {{border-color:{t['accent']}; transform:translateY(-2px); box-shadow:0 8px 22px {t['accent']}20;}}
        div[role="radiogroup"] label[data-checked="true"] {{
            background:linear-gradient(120deg,{t['accent']}24,{t['accent2']}20);
            border-color:{t['accent']}; box-shadow:0 0 0 1px {t['accent']}20, 0 8px 24px {t['accent']}14;
        }}
        div[role="radiogroup"] label p {{font-size:12px; font-weight:700;}}
        div[data-testid="stButton"] > button[kind="secondary"] {{
            border:1px solid {t['accent']}; border-radius:13px; color:{t['text']};
            background:linear-gradient(120deg,{t['accent']}25,{t['accent2']}22);
            font-weight:800; min-height:42px; padding:0 14px;
            box-shadow:0 0 18px {t['accent']}18; transition:all .22s ease;
        }}
        div[data-testid="stButton"] > button[kind="secondary"]:hover {{
            border-color:{t['accent2']}; transform:translateY(-2px);
            box-shadow:0 0 24px {t['accent']}35;
        }}
        /* Centered luxury brand header with cyclic theme control. */
        .st-key-datheon-header {{
            background:linear-gradient(115deg,{t['panel']},{t['panel2']});
            border:1.6px solid {t['border']}; border-radius:19px;
            padding:12px 18px; margin:2px 0 12px;
            box-shadow:0 12px 30px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.10);
            backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
        }}
        .st-key-datheon-header > div[data-testid="stHorizontalBlock"] {{align-items:center; gap:14px;}}
        .st-key-datheon-header .stColumn {{display:flex; align-items:center; justify-content:center;}}
        .top-brand {{display:flex; align-items:center; justify-content:center; text-align:center; min-height:76px; width:100%;}}
        .brand-name {{color:{t['text']}; font-weight:900; letter-spacing:3px; font-size:clamp(28px,3.2vw,38px); line-height:1.15;}}
        .brand-sub {{color:{t['muted']}; font-size:11px; letter-spacing:2px; margin-top:7px; font-weight:700;}}
        .status-pill {{display:inline-block; border:1px solid {t['border']}; color:{t['muted']}; background:{t['panel2']};
            border-radius:999px; padding:7px 11px; font-size:10px; font-weight:800;}}
        .hero {{
            background:linear-gradient(115deg,{t['panel']},{t['panel2']}); border:1px solid {t['border']};
            border-radius:20px; padding:23px 27px; margin:10px 0 17px; position:relative; overflow:hidden;
            box-shadow:0 14px 34px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.09);
            backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
        }}
        .hero:after {{content:""; position:absolute; width:260px; height:260px; right:-90px; top:-130px;
            border-radius:50%; border:1px solid {t['accent']}66; box-shadow:0 0 0 28px {t['accent']}10, 0 0 0 58px {t['accent']}08;}}
        .eyebrow {{color:{t['accent']}; letter-spacing:2px; font-size:10px; font-weight:800;}}
        .hero h1 {{color:{t['text']}; font-size:clamp(25px,3vw,34px); margin:7px 0 4px; font-weight:800;}}
        .hero p {{color:{t['muted']}; margin:0; font-size:13px;}}
        .metric-card {{
            background:linear-gradient(145deg,{t['panel']},{t['panel2']}); border:1px solid {t['border']};
            border-radius:16px; padding:16px 17px; min-height:112px;
            box-shadow:0 9px 24px rgba(0,0,0,.09), inset 0 1px 0 rgba(255,255,255,.08);
            backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px); transition:all .2s ease;
        }}
        .metric-card:hover {{transform:translateY(-3px); border-color:{t['accent']}; box-shadow:0 14px 30px {t['accent']}16;}}
        .metric-label {{color:{t['muted']}; font-size:10px; font-weight:800; letter-spacing:1px;}}
        .metric-value {{color:{t['text']}; font-size:27px; font-weight:800; margin-top:8px;}}
        .metric-foot {{color:{t['muted']}; font-size:10px; margin-top:3px;}}
        .section-title {{font-size:17px; font-weight:800; color:{t['text']}; margin:15px 0 9px;}}
        .info-card {{background:linear-gradient(145deg,{t['panel']},{t['panel2']}); border:1px solid {t['border']};
            border-radius:16px; padding:18px 18px; height:190px; min-height:190px; box-sizing:border-box;
            display:flex; flex-direction:column; justify-content:flex-start; gap:14px; overflow:hidden;
            box-shadow:0 8px 22px rgba(0,0,0,.08), inset 0 1px 0 rgba(255,255,255,.08);
            backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px); transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease;}}
        .info-card:hover {{transform:translateY(-3px); border-color:{t['accent']}; box-shadow:0 13px 28px {t['accent']}18;}}
        .info-card .insight-copy {{color:{t['text']}; font-size:15px; line-height:1.55; font-weight:700; display:block;}}
        div[data-testid="stHorizontalBlock"]:has(.info-card) {{align-items:stretch;}}
        div[data-testid="stHorizontalBlock"]:has(.info-card) > div {{display:flex;}}
        div[data-testid="stHorizontalBlock"]:has(.info-card) > div > div {{width:100%;}}
        .small-muted {{color:{t['muted']}; font-size:11px;}}
        div[data-testid="stForm"] {{background:{t['panel']}; border:1px solid {t['border']}; padding:18px; border-radius:16px;}}
        .stButton>button, .stDownloadButton>button {{border-radius:11px; font-weight:750; border:1px solid {t['border']}; transition:all .18s ease;}}
        .stButton>button:hover, .stDownloadButton>button:hover {{border-color:{t['accent']}; transform:translateY(-1px); box-shadow:0 7px 18px {t['accent']}18;}}
        div[data-testid="stDataFrame"] {{border:1px solid {t['border']}; border-radius:12px; overflow:hidden;}}
        div[data-testid="stPlotlyChart"] {{border:1px solid {t['border']}; border-radius:16px; padding:7px;
            background:linear-gradient(145deg,{t['panel']}88,{t['panel2']}55); box-shadow:0 8px 24px rgba(0,0,0,.08);}}
        div[data-testid="stRadio"] > label {{color:{t['muted']}; font-weight:800;}}
        div[data-testid="stRadio"] div[role="radiogroup"] {{display:flex; flex-wrap:wrap; gap:7px;}}
        div[data-testid="stRadio"] div[role="radiogroup"] label {{
            background:{t['panel']}; border:1px solid {t['border']}; border-radius:999px;
            padding:7px 12px; min-height:34px; transition:all .2s ease;}}
        div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
            border-color:{t['accent']}; background:linear-gradient(120deg,{t['accent']}28,{t['accent2']}24);
            box-shadow:0 0 0 1px {t['accent']}25, 0 5px 18px {t['accent']}18;}}
        div[data-testid="stRadio"] div[role="radiogroup"] label p {{color:{t['text']}; font-size:11px; font-weight:800;}}
        div[data-testid="stMetric"], div[data-testid="stExpander"], div[data-testid="stTabs"] {{
            border-color:{t['border']};}}
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
            border:1px solid {t['border']}; border-radius:14px; overflow:hidden;
            background:{t['panel']}; box-shadow:0 8px 22px rgba(0,0,0,.07);}}
        div[data-testid="stVerticalBlock"] > div:has(> div > .metric-card) {{height:100%;}}
        .metric-card {{height:100%; min-height:124px; display:flex; flex-direction:column; justify-content:flex-start;}}
        /* Business Story insight cards: enforce identical dimensions in every row. */
        div[data-testid="stHorizontalBlock"]:has(.info-card) {{align-items:stretch !important;}}
        div[data-testid="stHorizontalBlock"]:has(.info-card) > div {{display:flex !important; align-items:stretch !important;}}
        div[data-testid="stHorizontalBlock"]:has(.info-card) > div > div {{width:100% !important; display:flex !important;}}
        .info-card {{width:100%; height:190px !important; min-height:190px !important; max-height:190px !important;
            box-sizing:border-box; display:flex; flex-direction:column; justify-content:flex-start; gap:14px; overflow:hidden;}}
        .info-card .insight-copy {{overflow-wrap:anywhere;}}
        div[data-testid="stForm"] {{box-shadow:0 10px 28px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.06);}}
        div[data-testid="stTabs"] button[role="tab"] {{border-radius:10px 10px 0 0; font-weight:750;}}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            border-bottom:2px solid {t['accent']}; color:{t['accent']};}}
        /* Stronger consistent panel edges and fixed Plotly canvas sizing. */
        div[data-testid="stPlotlyChart"] {{ border:1px solid {t['border']}; border-radius:15px; padding:5px; overflow:hidden; background:{t['panel']}; }}
        div[data-testid="stPlotlyChart"] iframe {{ height:360px !important; overflow:hidden !important; }}
        div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stTabs"] {{ border:1.5px solid {t['border']}; border-radius:15px; }}
        .metric-card, .info-card, .hero, .st-key-datheon-header {{ border-width:1.6px; }}
        /* Theme contrast hardening: controls, markdown, footer and table chrome. */
        .stApp, .stApp [data-testid="stAppViewContainer"], .stApp [data-testid="stMain"] {{ color:{t['text']} !important; }}
        .stApp [data-testid="stMarkdownContainer"] *, .stApp [data-testid="stCaptionContainer"] *,
        .stApp [data-testid="stWidgetLabel"] *, .stApp [data-testid="stExpander"] *,
        .stApp [data-testid="stTab"] *, .stApp [data-testid="stMetric"] * {{
            color:{t['text']} !important; -webkit-text-fill-color:{t['text']} !important;
        }}
        .stApp [data-testid="stCaptionContainer"] *, .stApp .small-muted,
        .stApp .metric-foot, .stApp .brand-sub {{ color:{t['muted']} !important; -webkit-text-fill-color:{t['muted']} !important; }}
        .stApp input, .stApp textarea, .stApp [role="combobox"], .stApp [data-baseweb="select"] div,
        .stApp [data-baseweb="input"] input {{ background:{t['panel2']} !important; color:{t['text']} !important; -webkit-text-fill-color:{t['text']} !important; }}
        .stApp input::placeholder, .stApp textarea::placeholder {{ color:{t['muted']} !important; -webkit-text-fill-color:{t['muted']} !important; opacity:1 !important; }}
        .stApp button, .stApp [role="button"] {{ color:{t['text']} !important; }}
        .stApp [data-testid="stDataFrame"], .stApp [data-testid="stTable"] {{ background:{t['panel']} !important; color:{t['text']} !important; }}
        .stApp [data-testid="stDataFrame"] canvas {{ filter:none !important; }}
        footer, [data-testid="stFooter"] {{ color:{t['muted']} !important; background:{t['bg']} !important; }}
        footer *, [data-testid="stFooter"] * {{ color:{t['muted']} !important; }}
        .datheon-footer {{ margin-top:26px; padding:13px 16px; border-top:2px solid {t['border']};
            color:{t['muted']} !important; font-size:10px; letter-spacing:.5px; text-align:center; }}
        .datheon-footer * {{ color:{t['muted']} !important; }}
        .tree-note {{ color:{t['muted']} !important; font-size:12px; }}

        /* FINAL THEME OVERRIDES — keep native Streamlit status messages readable
           in Cream Luxury, Ivory White and Obsidian Dark on every page. */
        .stApp [data-testid="stAlert"],
        .stApp [data-testid="stAlert"] > div,
        .stApp [data-testid="stAlert"] [role="alert"],
        .stApp [data-testid="stAlert"] [data-baseweb="notification"] {{
            background:{t['panel2']} !important;
            background-color:{t['panel2']} !important;
            border:1.5px solid {t['border']} !important;
            border-radius:12px !important;
            box-shadow:0 5px 16px rgba(0,0,0,.06) !important;
        }}
        .stApp [data-testid="stAlert"] *,
        .stApp [data-testid="stAlert"] p,
        .stApp [data-testid="stAlert"] span,
        .stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {{
            color:{t['text']} !important;
            -webkit-text-fill-color:{t['text']} !important;
            opacity:1 !important;
            text-shadow:none !important;
        }}
        .stApp [data-testid="stAlert"] svg {{fill:{t['accent']} !important; color:{t['accent']} !important;}}
        .stApp [data-testid="stAlert"] a {{color:{t['accent']} !important; -webkit-text-fill-color:{t['accent']} !important;}}
        /* Streamlit status variants sometimes paint their own inner surface. */
        .stApp div[data-testid="stAlert"] [class*="stAlert"],
        .stApp div[data-testid="stAlert"] [class*="alert"] {{background-color:transparent !important;}}
        /* Keep helper text muted but never low-contrast against the cream panel. */
        .stApp [data-testid="stCaptionContainer"] p,
        .stApp [data-testid="stCaptionContainer"] span {{color:{t['muted']} !important; -webkit-text-fill-color:{t['muted']} !important; opacity:1 !important;}}
        /* Native buttons, select controls and disabled widgets must remain legible. */
        .stApp button:disabled, .stApp input:disabled, .stApp textarea:disabled {{
            color:{t['muted']} !important; -webkit-text-fill-color:{t['muted']} !important; opacity:.82 !important;
        }}
        @media(max-width:800px) {{.block-container {{padding-left:.8rem; padding-right:.8rem;}}}}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return t


# ---------------------------------------------------------------------
# SAFE ARTIFACT + DATA HELPERS
# ---------------------------------------------------------------------
def read_json(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {"items": value}
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return {}


@st.cache_resource(show_spinner="Loading saved churn model...")
def load_artifacts(model_path_str: str, preprocessor_path_str: str | None):
    model = joblib.load(model_path_str)
    # A combined sklearn Pipeline already owns preprocessing; never apply a
    # second standalone transformer to it.
    is_combined_pipeline = hasattr(model, "steps") and hasattr(model, "named_steps")
    preprocessor = (None if is_combined_pipeline else
                    joblib.load(preprocessor_path_str) if preprocessor_path_str else None)
    return model, preprocessor


def load_dataset() -> pd.DataFrame | None:
    env_data = os.getenv("DATHEON_DATA_PATH")
    candidates = ([Path(env_data)] if env_data else []) + DATA_CANDIDATES
    for path in candidates:
        if path and path.is_file():
            try:
                return pd.read_csv(path)
            except Exception:
                continue
    return None


def clean_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw Telco fields while retaining the original feature names."""
    x = frame.copy()
    x.columns = [str(c).strip() for c in x.columns]

    # Remove identifiers and target from model inputs.
    x = x.drop(columns=[c for c in x.columns if c.lower() in {"customerid", "customer_id", "churn"}], errors="ignore")

    for col in x.select_dtypes(include=["object", "string"]).columns:
        x[col] = x[col].astype("string").str.strip()
        x[col] = x[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")

    # The feature engineering notebook documents these three derived features.
    if "tenure" in x.columns and "TenureGroup" not in x.columns:
        x["TenureGroup"] = pd.cut(
            x["tenure"],
            bins=[-1, 12, 24, 48, 60, np.inf],
            labels=["0-12 months", "13-24 months", "25-48 months", "49-60 months", "60+ months"],
            include_lowest=True,
        ).astype("string")

    service_columns = [
        c for c in [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        ] if c in x.columns
    ]
    if service_columns and "ServicesCount" not in x.columns:
        x["ServicesCount"] = x[service_columns].apply(
            lambda row: sum(str(v).strip().lower() == "yes" for v in row), axis=1
        )

    if "InternetService" in x.columns and "HasInternetService" not in x.columns:
        x["HasInternetService"] = x["InternetService"].astype("string").str.strip().ne("No").astype("int8")

    return x


def align_raw_features(frame: pd.DataFrame, feature_columns: dict) -> pd.DataFrame:
    x = clean_raw_frame(frame)
    numeric = feature_columns.get("numeric_features", [])
    categorical = feature_columns.get("categorical_features", [])
    expected = list(numeric) + list(categorical)
    if not expected:
        return x
    missing = [c for c in expected if c not in x.columns]
    if missing:
        raise ValueError(
            "Required raw feature columns are missing: "
            + ", ".join(missing[:20])
            + (f" (+{len(missing)-20} more)" if len(missing) > 20 else "")
        )
    return x[expected].copy()



def positive_class_probability(estimator: Any, features: Any, positive_label: Any = 1) -> np.ndarray:
    """Return probabilities for the churn class, independent of class ordering."""
    probabilities = np.asarray(estimator.predict_proba(features))
    classes = list(getattr(estimator, "classes_", []))
    if positive_label not in classes:
        # Telco target may be encoded as text in some externally trained artifacts.
        alternatives = [c for c in classes if str(c).strip().lower() in {"yes", "churn", "1", "true"}]
        if not alternatives:
            raise ValueError(f"Cannot identify positive churn class in model classes: {classes}")
        positive_label = alternatives[0]
    return probabilities[:, classes.index(positive_label)]

def predict_frame(raw_frame: pd.DataFrame, model: Any, preprocessor: Any,
                  feature_columns: dict, threshold: float):
    x_raw = align_raw_features(raw_frame, feature_columns)
    if preprocessor is not None:
        x_model = preprocessor.transform(x_raw)
    else:
        x_model = x_raw

    # Preserve the exact fitted feature order/names when the estimator was trained
    # with a pandas DataFrame. This avoids sklearn's feature-name warning without
    # changing values, order, or the fitted model.
    fitted_names = getattr(model, "feature_names_in_", None)
    if fitted_names is not None and not hasattr(x_model, "toarray"):
        fitted_names = list(fitted_names)
        if getattr(x_model, "ndim", 0) == 2 and x_model.shape[1] == len(fitted_names):
            x_model = pd.DataFrame(x_model, columns=fitted_names, index=x_raw.index)

    if hasattr(x_model, "toarray"):
        # Keep sparse matrices sparse unless the estimator explicitly requires dense.
        pass

    if hasattr(model, "predict_proba"):
        scores = positive_class_probability(model, x_model)
        predictions = (scores >= threshold).astype(int)
    elif hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(x_model)).reshape(-1)
        # Decision scores are not calibrated probabilities. Convert only for a display score.
        scores = 1 / (1 + np.exp(-np.clip(decision, -30, 30)))
        predictions = (scores >= threshold).astype(int)
    else:
        predictions = np.asarray(model.predict(x_model)).astype(int)
        scores = predictions.astype(float)

    return predictions, scores, x_model


def metric_value(meta: dict, keys: list[str], default="—"):
    for key in keys:
        if key in meta and meta[key] is not None:
            value = meta[key]
            if isinstance(value, (float, np.floating)):
                return f"{value:.3f}"
            return str(value)
    return default


def save_history(rows: pd.DataFrame, db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        rows.to_sql("prediction_history", conn, if_exists="append", index=False)


def get_history(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql_query(
                "SELECT * FROM prediction_history ORDER BY created_at DESC LIMIT 1000", conn
            )
    except Exception:
        return pd.DataFrame()


def metric_card(label: str, value: str, foot: str = ""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-foot">{foot}</div></div>""",
        unsafe_allow_html=True,
    )


def plot_layout(fig, theme: dict, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme["text"], family="DM Sans"),
        margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor=theme["border"], zerolinecolor=theme["border"])
    fig.update_yaxes(gridcolor=theme["border"], zerolinecolor=theme["border"])
    return fig


# ---------------------------------------------------------------------
# HORIZONTAL NAVIGATION + APP HEADER + RELIABLE THEME CONTROL
# ---------------------------------------------------------------------
NAV_ITEMS = [
    "Executive Overview",
    "Model Selection & Evaluation",
    "Decision Tree Lab",
    "Predict Customer",
    "Prediction History",
    "Data Explorer",
]

theme_names = list(THEMES.keys())
if "datheon_theme_choice" not in st.session_state:
    st.session_state.datheon_theme_choice = theme_names[0]

# Streamlit invokes on_click callbacks BEFORE rebuilding widgets. This avoids
# StreamlitWidgetAlreadyInstantiatedError when the theme is changed.
def _cycle_datheon_theme():
    current = st.session_state.get("datheon_theme_choice", theme_names[0])
    try:
        current_index = theme_names.index(current)
    except ValueError:
        current_index = 0
    st.session_state.datheon_theme_choice = theme_names[(current_index + 1) % len(theme_names)]

# Centered brand title; remove the unwanted LOCAL INFERENCE pill.
# Theme cycle remains on the right side of the same header.
with st.container(key="datheon-header"):
    head_spacer, head_brand, head_theme = st.columns([1.0, 6.0, 2.0], vertical_alignment="center")
    with head_brand:
        st.markdown(
            "<div class='top-brand'><div><div class='brand-name'>◈ DATHEON</div>"
            "<div class='brand-sub'>CUSTOMER CHURN INTELLIGENCE · MACHINE LEARNING WORKSPACE</div></div></div>",
            unsafe_allow_html=True,
        )
    with head_theme:
        theme_icon_col, theme_label_col = st.columns([0.62, 1.55], vertical_alignment="center")
        with theme_icon_col:
            # One circular click target cycles Dark -> Cream -> Ivory -> Dark.
            with st.container(key="datheon-theme-orbit"):
                st.button(
                    "◐", key="datheon_cycle_theme",
                    help="Cycle theme: Obsidian Dark → Cream Luxury → Ivory White",
                    on_click=_cycle_datheon_theme,
                )
        with theme_label_col:
            st.markdown(
                f"<div class='theme-current'><span class='theme-dot'></span>{st.session_state.datheon_theme_choice.upper()}</div>",
                unsafe_allow_html=True,
            )

theme_name = st.session_state.datheon_theme_choice
theme = apply_theme(theme_name)
page = st.radio(
    "WORKSPACE NAVIGATION", NAV_ITEMS, horizontal=True,
    label_visibility="collapsed", key="datheon_horizontal_navigation",
)

status_left, status_mid, status_right = st.columns([1, 1, 2])
with status_left:
    if MODEL_PATH:
        st.markdown("<span class='status-pill'>● CLASSIFIER FOUND</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='status-pill'>● CLASSIFIER MISSING</span>", unsafe_allow_html=True)
with status_mid:
    if PREPROCESSOR_PATH:
        st.markdown("<span class='status-pill'>● PREPROCESSOR FOUND</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='status-pill'>● NO SEPARATE PREPROCESSOR</span>", unsafe_allow_html=True)
with status_right:
    active_label = st.session_state.get("datheon_active_model_label", "Saved trained classifier")
    st.caption(f"Active model: {active_label} · Saved artifact: {MODEL_PATH.name if MODEL_PATH else 'Not detected'}")

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">DATHEON / CUSTOMER ANALYTICS / PREDICTIVE INTELLIGENCE</div>
      <h1>Customer Churn Intelligence</h1>
      <p>Explore customer behaviour, understand churn patterns, score customers and translate verified data into retention intelligence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# LOAD MODEL + METADATA
# ---------------------------------------------------------------------
model_meta = read_json(MODEL_META_PATH)
feature_meta = read_json(FEATURE_COLUMNS_PATH)
prep_meta = read_json(ML_PREP_META_PATH)
feature_names_meta = read_json(FEATURE_NAMES_PATH)

if not MODEL_PATH:
    st.error(
        "The trained classifier was not found. Place best_churn_model.joblib inside "
        "07_Trained_Models (or its supervised/best_model subfolder), then restart the app."
    )
    st.code(
        "07_Trained_Models/\n"
        "├── best_churn_model.joblib\n"
        "├── preprocessing_pipeline.joblib  # if separate\n"
        "├── model_metadata.json\n"
        "├── feature_names.json\n"
        "└── feature_columns.json"
    )
    st.stop()

try:
    model, preprocessor = load_artifacts(
        str(MODEL_PATH), str(PREPROCESSOR_PATH) if PREPROCESSOR_PATH else None
    )
except Exception as exc:
    st.error(f"Could not load model artifact: {exc}")
    st.info("The model artifact could not be deserialized. Confirm scikit-learn==1.7.2 in this environment and restart Streamlit. If the error persists, inspect the saved estimator and NumPy/SciPy/joblib versions before changing or retraining anything.")
    st.stop()

# Some exports store feature columns in a nested metadata file.
if not feature_meta:
    feature_meta = prep_meta

threshold_from_meta = model_meta.get(
    "decision_threshold",
    model_meta.get("selected_threshold", model_meta.get("threshold", DEFAULT_THRESHOLD)),
)
try:
    threshold_from_meta = float(threshold_from_meta)
except Exception:
    threshold_from_meta = DEFAULT_THRESHOLD

# ---------------------------------------------------------------------
# ANALYTICS HELPERS — DATA-DRIVEN, NO SYNTHETIC METRICS
# ---------------------------------------------------------------------
def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def _churn_labels(df: pd.DataFrame) -> pd.Series | None:
    col = _find_col(df, ["Churn"])
    if not col:
        return None
    return df[col].astype("string").str.strip().str.lower().map(
        {"yes": "Churned", "no": "Retained", "1": "Churned", "0": "Retained"}
    )


def _rate_by(df: pd.DataFrame, dimension: str, churn_col: str) -> pd.DataFrame:
    temp = df[[dimension]].copy()
    temp["_churn"] = churn_col
    temp = temp.dropna(subset=[dimension, "_churn"])
    if temp.empty:
        return pd.DataFrame()
    out = temp.groupby(dimension, dropna=False).agg(
        customers=("_churn", "size"),
        churned=("_churn", lambda x: int((x == "Churned").sum())),
    ).reset_index()
    out["churn_rate"] = np.where(out["customers"] > 0, out["churned"] / out["customers"], 0)
    return out.sort_values("churn_rate", ascending=False)


def _plot_theme(fig, theme: dict, height: int = 320):
    # Explicit template + all text colors: Plotly's inherited default template
    # otherwise leaves pale/white axis labels on the Cream Luxury background.
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor=theme["panel"],
        plot_bgcolor=theme["panel"],
        font=dict(color=theme["text"], family="DM Sans, Arial, sans-serif", size=12),
        title=dict(font=dict(color=theme["text"], size=16)),
        margin=dict(l=58, r=28, t=58, b=58),
        legend=dict(orientation="h", y=-0.22, font=dict(color=theme["text"], size=11)),
        hoverlabel=dict(bgcolor=theme["panel2"], bordercolor=theme["border"],
                        font=dict(color=theme["text"], size=12)),
        coloraxis_colorbar=dict(tickfont=dict(color=theme["text"]),
                                title_font=dict(color=theme["text"])),
    )
    fig.update_xaxes(
        gridcolor=theme["border"], zerolinecolor=theme["border"],
        tickfont=dict(color=theme["text"]), title_font=dict(color=theme["text"]),
        linecolor=theme["border"], mirror=True
    )
    fig.update_yaxes(
        gridcolor=theme["border"], zerolinecolor=theme["border"],
        tickfont=dict(color=theme["text"]), title_font=dict(color=theme["text"]),
        linecolor=theme["border"], mirror=True
    )
    return fig


def _metric(label: str, value: str, foot: str, icon: str = "•"):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{icon} &nbsp; {label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-foot">{foot}</div></div>""",
        unsafe_allow_html=True,
    )


def _safe_pct(value):
    return f"{value:.1%}" if pd.notna(value) else "—"


def _dataset_overview(df: pd.DataFrame):
    churn = _churn_labels(df)
    customer_id = _find_col(df, ["customerID", "customer_id"])
    total = int(df[customer_id].nunique()) if customer_id else int(len(df))
    if churn is not None:
        valid = churn.notna()
        churned = int((churn[valid] == "Churned").sum())
        retained = int((churn[valid] == "Retained").sum())
        base = churned + retained
        rate = churned / base if base else np.nan
    else:
        churned, retained, rate = 0, 0, np.nan
    monthly = _find_col(df, ["MonthlyCharges"])
    avg_monthly = pd.to_numeric(df[monthly], errors="coerce").mean() if monthly else np.nan
    return {
        "total": total, "churned": churned, "retained": retained,
        "rate": rate, "retention": 1-rate if pd.notna(rate) else np.nan,
        "avg_monthly": avg_monthly, "churn_series": churn,
    }


def _story_insights(df: pd.DataFrame, churn: pd.Series | None) -> list[str]:
    insights = []
    if churn is None:
        return ["The dataset does not contain a recognised Churn target column; churn narratives are unavailable."]
    valid = churn.notna()
    if not valid.any():
        return ["The Churn target contains no recognised Yes/No values."]
    base = df.loc[valid].copy()
    base["_churn_label"] = churn.loc[valid]
    overall = (base["_churn_label"] == "Churned").mean()
    insights.append(f"Overall observed churn is {_safe_pct(overall)} across {len(base):,} records with recognised target values.")
    for candidates, label in [
        (["Contract"], "Contract"),
        (["InternetService"], "Internet service"),
        (["PaymentMethod"], "Payment method"),
        (["gender"], "Gender"),
    ]:
        col = _find_col(base, candidates)
        if col:
            rates = _rate_by(base, col, base["_churn_label"])
            if len(rates):
                top = rates.iloc[0]
                insights.append(
                    f"{label}: {top[col]} has the highest observed churn rate ({_safe_pct(top['churn_rate'])}; {int(top['customers']):,} customers)."
                )
    tenure = _find_col(base, ["tenure"])
    if tenure:
        base[tenure] = pd.to_numeric(base[tenure], errors="coerce")
        short = base[base[tenure] <= 12]
        long = base[base[tenure] > 60]
        if len(short) and len(long):
            short_rate = (short["_churn_label"] == "Churned").mean()
            long_rate = (long["_churn_label"] == "Churned").mean()
            insights.append(
                f"Tenure comparison: customers with 0–12 months tenure churn at {_safe_pct(short_rate)} versus {_safe_pct(long_rate)} for customers above 60 months."
            )
    return insights[:5]


# Load reference dataset once for the workspace pages.
dataset = load_dataset()
dataset_stats = _dataset_overview(dataset) if dataset is not None else None

# ---------------------------------------------------------------------
# PAGE 1 — EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------
if page == "Executive Overview":
    st.markdown('<div class="section-title">Executive performance snapshot</div>', unsafe_allow_html=True)
    if dataset is None:
        st.warning("Reference dataset not found. Add the project CSV or set DATHEON_DATA_PATH to enable dataset analytics.")
        st.stop()

    # Global page filters are deliberately applied before KPI and chart calculations.
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1])
    filter_map = [
        ("Contract", ["Contract"]),
        ("Gender", ["gender"]),
        ("Internet service", ["InternetService"]),
        ("Payment method", ["PaymentMethod"]),
    ]
    filters = {}
    filter_cols = [f1, f2, f3, f4]
    for container, (label, candidates) in zip(filter_cols, filter_map):
        col = _find_col(dataset, candidates)
        if col:
            options = ["All"] + sorted(dataset[col].dropna().astype(str).unique().tolist())
            with container:
                filters[col] = st.selectbox(label, options, key=f"overview_filter_{col}")
    view = dataset.copy()
    for col, selected in filters.items():
        if selected != "All":
            view = view[view[col].astype(str) == selected]

    stats = _dataset_overview(view)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1: _metric("TOTAL CUSTOMERS", f"{stats['total']:,}", "Distinct customer records", "◉")
    with k2: _metric("CHURNED CUSTOMERS", f"{stats['churned']:,}", "Observed target = Yes", "↗")
    with k3: _metric("CHURN RATE", _safe_pct(stats["rate"]), "Churned / valid target records", "%")
    with k4: _metric("RETENTION RATE", _safe_pct(stats["retention"]), "Retained / valid target records", "✓")
    with k5: _metric("AVG. MONTHLY CHARGES", f"${stats['avg_monthly']:,.2f}" if pd.notna(stats["avg_monthly"]) else "—", "Mean MonthlyCharges", "$")

    churn = _churn_labels(view)
    if churn is None:
        st.error("Churn target column not found. Check the loaded CSV schema.")
        st.stop()
    left, mid, right = st.columns([1.0, 1.25, 1.0])
    with left:
        st.markdown('<div class="section-title">Churn distribution</div>', unsafe_allow_html=True)
        dist = churn.dropna().value_counts().rename_axis("Customer status").reset_index(name="Customers")
        if not dist.empty:
            fig = px.pie(dist, names="Customer status", values="Customers", hole=.68,
                         color="Customer status", color_discrete_map={"Churned": theme["danger"], "Retained": theme["accent2"]})
            fig.update_traces(textposition="inside", textinfo="percent", marker=dict(line=dict(color=theme["panel"], width=3)))
            fig.add_annotation(text=f"<b>{stats['churned']:,}</b><br>Churned", showarrow=False, font=dict(size=15, color=theme["text"]))
            st.plotly_chart(_plot_theme(fig, theme, 300), width="stretch")
    with mid:
        st.markdown('<div class="section-title">Customer churn by contract</div>', unsafe_allow_html=True)
        col = _find_col(view, ["Contract"])
        if col:
            rates = _rate_by(view, col, churn)
            if not rates.empty:
                fig = px.bar(rates.sort_values("churn_rate"), x="churn_rate", y=col, orientation="h",
                             text=rates.sort_values("churn_rate")["churn_rate"].map(lambda x: f"{x:.1%}"),
                             color="churn_rate", color_continuous_scale=["#8BB5FF", "#2459D3"])
                fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%")
                st.plotly_chart(_plot_theme(fig, theme, 300), width="stretch")
        else:
            st.info("Contract column not present.")
    with right:
        st.markdown('<div class="section-title">Churn by internet service</div>', unsafe_allow_html=True)
        col = _find_col(view, ["InternetService"])
        if col:
            rates = _rate_by(view, col, churn)
            if not rates.empty:
                fig = px.bar(rates.sort_values("churn_rate"), x="churn_rate", y=col, orientation="h",
                             text=rates.sort_values("churn_rate")["churn_rate"].map(lambda x: f"{x:.1%}"),
                             color="churn_rate", color_continuous_scale=["#9CC7FF", "#2459D3"])
                fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%")
                st.plotly_chart(_plot_theme(fig, theme, 300), width="stretch")
        else:
            st.info("InternetService column not present.")

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown('<div class="section-title">Tenure and churn relationship</div>', unsafe_allow_html=True)
        tenure_col = _find_col(view, ["tenure"])
        if tenure_col:
            temp = view[[tenure_col]].copy()
            temp["_status"] = churn
            temp[tenure_col] = pd.to_numeric(temp[tenure_col], errors="coerce")
            temp = temp.dropna()
            if not temp.empty:
                temp["Tenure band"] = pd.cut(temp[tenure_col], bins=[-1, 12, 24, 48, 60, np.inf],
                                             labels=["0–12", "13–24", "25–48", "49–60", "60+"])
                agg = temp.groupby("Tenure band", observed=False).agg(
                    Customers=("_status", "size"),
                    Churned=("_status", lambda x: int((x == "Churned").sum()))
                ).reset_index()
                agg["Churn rate"] = agg["Churned"] / agg["Customers"].replace(0, np.nan)
                fig = go.Figure()
                fig.add_bar(x=agg["Tenure band"].astype(str), y=agg["Customers"], name="Customers", marker_color=theme["accent2"])
                fig.add_scatter(x=agg["Tenure band"].astype(str), y=agg["Churn rate"]*100, name="Churn rate (%)",
                                mode="lines+markers+text", text=agg["Churn rate"].map(_safe_pct),
                                textposition="top center", yaxis="y2", line=dict(color=theme["danger"], width=3))
                fig.update_layout(yaxis=dict(title="Customers"), yaxis2=dict(title="Churn rate (%)", overlaying="y", side="right", ticksuffix="%"))
                st.plotly_chart(_plot_theme(fig, theme, 330), width="stretch")
        else:
            st.info("Tenure column not present.")
    with c2:
        st.markdown('<div class="section-title">Customer gender distribution</div>', unsafe_allow_html=True)
        gender_col = _find_col(view, ["gender"])
        if gender_col:
            gender_data = view.assign(_status=churn).groupby([gender_col, "_status"]).size().reset_index(name="Customers")
            fig = px.bar(gender_data, x=gender_col, y="Customers", color="_status", barmode="group",
                         color_discrete_map={"Churned": theme["danger"], "Retained": theme["accent2"]})
            st.plotly_chart(_plot_theme(fig, theme, 330), width="stretch")
        else:
            st.info("Gender column not present.")

    st.markdown('<div class="section-title">Business story — what the filtered data says</div>', unsafe_allow_html=True)
    insights = _story_insights(view, churn)
    # First row: three equal cards. Second row: two equal cards centered
    # with a balanced outer gutter, rather than leaving an empty right column.
    def _render_story_card(index: int, insight: str) -> None:
        st.markdown(
            f'<div class="info-card"><div class="small-muted">DATA-DERIVED INSIGHT {index+1:02d}</div>'
            f'<div class="insight-copy">{insight}</div></div>',
            unsafe_allow_html=True,
        )

    first_row = st.columns(3, gap="large")
    for i, insight in enumerate(insights[:3]):
        with first_row[i]:
            _render_story_card(i, insight)

    remaining = insights[3:]
    if remaining:
        centered_row = st.columns([0.5, 1, 1, 0.5], gap="large")
        for j, insight in enumerate(remaining[:2]):
            with centered_row[j + 1]:
                _render_story_card(j + 3, insight)
        # If future insight logic returns more than five cards, continue in
        # regular three-column rows without dropping any insights.
        overflow = remaining[2:]
        for offset in range(0, len(overflow), 3):
            extra_row = st.columns(3, gap="large")
            for k, insight in enumerate(overflow[offset:offset + 3]):
                with extra_row[k]:
                    _render_story_card(offset + k + 5, insight)
    st.caption("Insights describe associations in this dataset. They do not establish causation or prove that an intervention will reduce churn.")

# ---------------------------------------------------------------------
# PAGE 2 — SINGLE CUSTOMER PREDICTION
# ---------------------------------------------------------------------
elif page == "Predict Customer":
    st.markdown('<div class="section-title">Individual customer assessment</div>', unsafe_allow_html=True)
    trained_pipelines = st.session_state.get("datheon_model_pipelines", {})
    saved_model_label = "Saved trained classifier"
    available_models = ([saved_model_label] if MODEL_PATH else []) + list(trained_pipelines.keys())
    if not available_models:
        available_models = ["No model available"]
    default_model = st.session_state.get("datheon_active_model_label", st.session_state.get("datheon_best_model_label", saved_model_label))
    if default_model not in available_models:
        default_model = st.session_state.get("datheon_best_model_label", available_models[0])
        if default_model not in available_models:
            default_model = available_models[0]
    chosen_model = st.selectbox("Choose model for this customer prediction", available_models,
                                index=available_models.index(default_model), key="datheon_prediction_model_choice",
                                help="Trained candidates appear here after Model Selection & Evaluation completes.")
    st.session_state["datheon_active_model_label"] = chosen_model
    if chosen_model == saved_model_label:
        st.caption("Using the original saved classifier and its separate preprocessing artifact, if present.")
    elif chosen_model in trained_pipelines:
        st.caption(f"Using evaluated **{chosen_model}** fitted pipeline from this session.")
    else:
        st.warning("No trained model is available. Train candidates first or restore the saved model artifact.")
    st.caption("Enter customer attributes. Inputs are passed through the selected fitted pipeline; no retraining occurs during prediction.")
    with st.form("single_prediction_form"):
        a, b, c = st.columns(3)
        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
        with b:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        with c:
            tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        d, e = st.columns(2)
        with d:
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=10000.0, value=70.0, step=1.0)
        with e:
            total = st.number_input("Total charges", min_value=0.0, max_value=1000000.0, value=float(tenure * monthly), step=10.0)
        submitted = st.form_submit_button("Run churn prediction", type="primary", width="stretch")

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }])
        try:
            evaluated_pipeline = (st.session_state.get("datheon_model_pipelines", {}).get(chosen_model)
                                  if chosen_model and chosen_model != saved_model_label else None)
            if chosen_model == "No model available":
                raise RuntimeError("No trained classifier is available. Train a candidate or restore the saved artifact.")
            if evaluated_pipeline is not None:
                inference_frame = clean_raw_frame(customer)
                expected = list(st.session_state.get("datheon_training_columns", []))
                if expected:
                    inference_frame = inference_frame.reindex(columns=expected)
                score = float(positive_class_probability(evaluated_pipeline, inference_frame)[0])
                is_churn = int(score >= float(st.session_state.get("datheon_eval_threshold", 0.50)))
                predictions, scores, transformed = np.array([is_churn]), np.array([score]), inference_frame
                active_threshold = float(st.session_state.get("datheon_eval_threshold", 0.50))
                active_model_name = chosen_model or st.session_state.get("datheon_active_model_label", "Evaluated model")
            else:
                predictions, scores, transformed = predict_frame(customer, model, preprocessor, feature_meta, threshold_from_meta)
                score = float(scores[0])
                active_threshold = threshold_from_meta
                active_model_name = model_meta.get("selected_model", type(model).__name__)
            score = float(scores[0])
            is_churn = int(predictions[0])
            created = datetime.now(timezone.utc).isoformat()
            st.session_state["last_single_result"] = {"prediction": is_churn, "score": score, "created_at": created}
            st.markdown('<div class="section-title">Prediction result</div>', unsafe_allow_html=True)
            result_cols = st.columns([1.05, 1.2, 1.0])
            with result_cols[0]:
                _metric("PREDICTED OUTCOME", "CHURN" if is_churn else "NO CHURN", "Selected classifier output", "◆")
                st.markdown(f"**Decision:** {'Above' if score >= active_threshold else 'Below'} active threshold ({active_threshold:.2f}) · {active_model_name}")
            with result_cols[1]:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=max(0, min(100, score*100)),
                    number={"suffix": "%", "font": {"size": 34}},
                    title={"text": "Model score", "font": {"size": 15}},
                    gauge={"axis": {"range": [0, 100], "ticksuffix": "%"},
                           "bar": {"color": theme["danger"] if is_churn else theme["success"], "thickness": .28},
                           "bgcolor": "rgba(0,0,0,0)", "borderwidth": 1, "bordercolor": theme["border"],
                           "steps": [{"range": [0, active_threshold*100], "color": theme["panel2"]},
                                     {"range": [active_threshold*100, 100], "color": theme["border"]}],
                           "threshold": {"line": {"color": theme["accent"], "width": 4}, "thickness": .8, "value": active_threshold*100}}
                ))
                gauge.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)", font_color=theme["text"], margin=dict(t=55,b=8,l=25,r=25))
                st.plotly_chart(gauge, width="stretch")
            with result_cols[2]:
                _metric("ACTIVE THRESHOLD", f"{active_threshold:.2f}", "Evaluated or saved threshold", "⊙")
                _metric("MODEL OUTPUT", f"{score:.3f}", "Raw probability or display score", "∑")
            st.markdown('<div class="section-title">Customer profile analysis</div>', unsafe_allow_html=True)
            p1, p2, p3 = st.columns(3)
            with p1:
                _metric("TENURE", f"{tenure} months", "Customer tenure input", "◷")
            with p2:
                _metric("MONTHLY CHARGES", f"${monthly:,.2f}", "Customer monthly charge input", "$")
            with p3:
                _metric("CONTRACT", contract, "Selected customer contract", "▤")
            profile_rows = [
                {"Attribute": "Tenure", "Customer value": tenure, "Context": "Months"},
                {"Attribute": "Monthly charges", "Customer value": monthly, "Context": "Currency as supplied by source"},
                {"Attribute": "Total charges", "Customer value": total, "Context": "Currency as supplied by source"},
                {"Attribute": "Contract", "Customer value": contract, "Context": "Selected input"},
                {"Attribute": "Internet service", "Customer value": internet, "Context": "Selected input"},
                {"Attribute": "Payment method", "Customer value": payment, "Context": "Selected input"},
            ]
            profile_display = pd.DataFrame(profile_rows).astype("string")
            st.dataframe(profile_display, width="stretch", hide_index=True)
            history_row = pd.DataFrame([{
                "created_at": created, "source": "single", "prediction": is_churn, "score": score,
                "threshold": active_threshold, "customer_payload": json.dumps(customer.iloc[0].to_dict(), default=str),
            }])
            save_history(history_row, PROJECT_ROOT / "09_Outputs" / "prediction_history.db")
            st.success("Prediction saved to local history.")
            st.caption("The score is a model output, not a guarantee of churn or a calibrated customer-level probability. No causal explanation is inferred from this single prediction.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            st.info("Check that the customer form fields, feature engineering and fitted preprocessing schema match the training notebook.")

# ---------------------------------------------------------------------
# PAGE 3 — MODEL SELECTION & EVALUATION (NO BATCH PREDICTION)
# ---------------------------------------------------------------------
elif page == "Model Selection & Evaluation":
    st.markdown('<div class="section-title">Model training, comparison & performance evaluation</div>', unsafe_allow_html=True)
    st.caption("Train candidate classifiers on the labelled reference dataset, compare them on one stratified holdout set, and select the strongest model by F1-score. This does not overwrite your saved production artifact.")
    if dataset is None or _find_col(dataset, ["Churn"]) is None:
        st.error("A labelled dataset with a Churn target is required for model evaluation.")
        st.stop()

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, confusion_matrix, roc_curve)
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                                  GradientBoostingClassifier, HistGradientBoostingClassifier,
                                  AdaBoostClassifier, RandomForestRegressor,
                                  VotingClassifier, StackingClassifier)

    target_col = _find_col(dataset, ["Churn"])
    y = dataset[target_col].astype("string").str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    valid_mask = y.notna()
    raw_x = dataset.loc[valid_mask].drop(columns=[target_col]).copy()
    X = clean_raw_frame(raw_x)
    y = y.loc[valid_mask].astype(int)
    # Keep only columns with at least one observed value.
    X = X.loc[:, X.notna().any(axis=0)]
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    if len(X) < 50 or y.nunique() != 2:
        st.error("Not enough valid labelled rows or the target does not contain both classes.")
        st.stop()

    e1, e2, e3 = st.columns(3)
    with e1: _metric("LABELLED RECORDS", f"{len(X):,}", "Recognised Yes/No target rows", "▤")
    with e2: _metric("PREDICTOR FEATURES", f"{X.shape[1]:,}", "After documented feature engineering", "▦")
    with e3: _metric("OBSERVED CHURN", _safe_pct(float(y.mean())), "Positive class prevalence", "%")

    candidate_names = ["Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees",
                       "Gradient Boosting", "Hist Gradient Boosting", "AdaBoost", "Support Vector Machine"]
    optional_installed = []
    for package_name, display_name in [("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("catboost", "CatBoost")]:
        try:
            __import__(package_name)
            candidate_names.append(display_name)
            optional_installed.append(display_name)
        except Exception:
            pass
    st.markdown("#### Available classification algorithms")
    st.caption("Select the classifiers to train. All selected models use the same stratified train/test split and preprocessing pipeline.")
    default_candidates = [n for n in candidate_names if n in {"Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting", "Support Vector Machine"}]
    selected_candidates = st.multiselect("Choose models for training and evaluation", candidate_names,
                                         default=default_candidates, key="datheon_candidate_selection")
    model_cols = st.columns(4)
    for idx, name in enumerate(candidate_names):
        with model_cols[idx % 4]:
            st.markdown(f"<div class='metric-card' style='min-height:66px;padding:12px'><b>{'✓ ' if name in selected_candidates else '○ '}{name}</b><br><span style='font-size:11px;color:var(--text-muted)'>Available classifier</span></div>", unsafe_allow_html=True)
    with st.expander("Evaluation configuration", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            test_size = st.selectbox("Holdout test size", [0.20, 0.25, 0.30], index=0, format_func=lambda v: f"{int(v*100)}%")
            random_state = st.number_input("Random seed", min_value=1, max_value=9999, value=42, step=1)
        with c2:
            threshold = st.slider("Decision threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
            st.caption("F1-score selects the winner; ROC-AUC is reported separately. Metrics are holdout estimates.")

    if st.button("▶  TRAIN & EVALUATE SELECTED MODELS", type="primary", width="stretch", key="run_model_evaluation"):
        if not selected_candidates:
            st.error("Select at least one model before training.")
            st.stop()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=float(test_size), random_state=int(random_state), stratify=y
        )
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                     ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        pre = ColumnTransformer([("numeric", numeric_pipe, numeric_cols),
                                 ("categorical", categorical_pipe, categorical_cols)],
                               remainder="drop")
        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=int(random_state)),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=8, class_weight="balanced", random_state=int(random_state)),
            "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=int(random_state)),
            "Extra Trees": ExtraTreesClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced",
                                                n_jobs=-1, random_state=int(random_state)),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                                              random_state=int(random_state)),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                                                       random_state=int(random_state)),
            "Support Vector Machine": SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced",
                                           random_state=int(random_state)),
            "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.05, random_state=int(random_state)),
        }
        optional_models = []
        try:
            from xgboost import XGBClassifier
            candidates["XGBoost"] = XGBClassifier(n_estimators=220, max_depth=4, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
                random_state=int(random_state), n_jobs=-1)
            optional_models.append("XGBoost")
        except Exception:
            pass
        try:
            from lightgbm import LGBMClassifier
            candidates["LightGBM"] = LGBMClassifier(n_estimators=220, learning_rate=0.05, class_weight="balanced",
                                                     verbosity=-1, random_state=int(random_state), n_jobs=-1)
            optional_models.append("LightGBM")
        except Exception:
            pass
        try:
            from catboost import CatBoostClassifier
            candidates["CatBoost"] = CatBoostClassifier(iterations=220, depth=5, learning_rate=0.05,
                verbose=False, random_seed=int(random_state), allow_writing_files=False)
            optional_models.append("CatBoost")
        except Exception:
            pass
        candidates = {name: estimator for name, estimator in candidates.items() if name in selected_candidates}
        st.caption("Optional installed models detected: " + (", ".join(optional_models) if optional_models else "None. Install XGBoost, LightGBM or CatBoost separately if required."))

        rows, fitted, curves, matrices = [], {}, {}, {}
        progress = st.progress(0, text="Preparing model comparison...")
        for idx, (name, estimator) in enumerate(candidates.items(), start=1):
            pipe = Pipeline([("preprocessor", clone(pre)), ("classifier", estimator)])
            try:
                pipe.fit(X_train, y_train)
                prob = positive_class_probability(pipe, X_test)
                pred = (prob >= float(threshold)).astype(int)
                auc = roc_auc_score(y_test, prob)
                rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                    "Precision": precision_score(y_test, pred, zero_division=0),
                    "Recall": recall_score(y_test, pred, zero_division=0),
                    "F1-score": f1_score(y_test, pred, zero_division=0), "ROC-AUC": auc})
                fitted[name] = pipe
                curves[name] = roc_curve(y_test, prob)
                matrices[name] = confusion_matrix(y_test, pred, labels=[0, 1])
            except Exception as exc:
                st.warning(f"{name} could not be evaluated: {exc}")
            progress.progress(idx / len(candidates), text=f"Evaluated {name}")
        progress.empty()
        if not rows:
            st.error("No candidate model completed evaluation. Check the dataset and installed packages.")
        else:
            results = pd.DataFrame(rows).sort_values(["F1-score", "ROC-AUC"], ascending=False).reset_index(drop=True)
            winner = str(results.iloc[0]["Model"])
            st.session_state["datheon_model_results"] = results
            st.session_state["datheon_model_pipelines"] = fitted
            st.session_state["datheon_model_curves"] = curves
            st.session_state["datheon_model_matrices"] = matrices
            st.session_state["datheon_model_y_test"] = y_test.to_numpy()
            st.session_state["datheon_best_pipeline"] = fitted[winner]
            st.session_state["datheon_best_model_label"] = winner
            st.session_state["datheon_active_model_label"] = winner
            st.session_state["datheon_training_columns"] = X.columns.tolist()
            st.session_state["datheon_eval_threshold"] = float(threshold)
            st.session_state["datheon_eval_split"] = f"{int((1-test_size)*100)}/{int(test_size*100)} stratified train/test"
            st.success(f"Evaluation complete. Best model by holdout F1-score: {winner}. It is now active for individual predictions in this session.")

    results = st.session_state.get("datheon_model_results")
    if isinstance(results, pd.DataFrame) and not results.empty:
        winner = st.session_state.get("datheon_best_model_label", str(results.iloc[0]["Model"]))
        st.markdown('<div class="section-title">Holdout performance comparison</div>', unsafe_allow_html=True)
        st.caption(f"Split: {st.session_state.get('datheon_eval_split', '—')} · threshold: {st.session_state.get('datheon_eval_threshold', .5):.2f} · winner: {winner}")
        display_metrics = results.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
            display_metrics[col] = display_metrics[col].map(lambda v: f"{v:.3f}")
        st.dataframe(display_metrics, width="stretch", hide_index=True)
        chart_left, chart_right = st.columns(2)
        with chart_left:
            fig = px.bar(results.melt(id_vars="Model", var_name="Metric", value_name="Score"),
                         x="Model", y="Score", color="Metric", barmode="group",
                         title="Candidate model metrics", range_y=[0, 1])
            st.plotly_chart(_plot_theme(fig, theme, 360), width="stretch")
        with chart_right:
            fig = go.Figure()
            for name, (fpr, tpr, _) in st.session_state.get("datheon_model_curves", {}).items():
                auc = float(results.loc[results["Model"] == name, "ROC-AUC"].iloc[0])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} · AUC {auc:.3f}"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
            fig.update_layout(title="ROC comparison", xaxis_title="False positive rate", yaxis_title="True positive rate")
            st.plotly_chart(_plot_theme(fig, theme, 360), width="stretch")
        st.markdown('<div class="section-title">Best model confusion matrix</div>', unsafe_allow_html=True)
        cm = st.session_state["datheon_model_matrices"][winner]
        cm_fig = px.imshow(cm, text_auto=True, x=["Predicted retained", "Predicted churn"],
                           y=["Actual retained", "Actual churn"], color_continuous_scale="Blues",
                           title=f"{winner} · confusion matrix")
        st.plotly_chart(_plot_theme(cm_fig, theme, 330), width="stretch")
        st.info("The selected candidate is active for single-customer predictions until this Streamlit session ends. The saved best_churn_model.joblib is not overwritten. Evaluation metrics are holdout results from this run, not the old metadata metrics.")
    else:
        st.info("Choose the evaluation settings, then click TRAIN & EVALUATE CANDIDATE MODELS. No candidate model is trained automatically on page load.")

# ---------------------------------------------------------------------
# PAGE — DECISION TREE LAB
# ---------------------------------------------------------------------
elif page == "Decision Tree Lab":
    st.markdown('<div class="section-title">Decision Tree Lab · real dataset attributes</div>', unsafe_allow_html=True)
    st.caption("Choose actual columns from the loaded customer dataset, inspect grouped numeric summaries, then train a Decision Tree on the selected row-level attributes to predict the existing Churn target.")
    if dataset is None or _find_col(dataset, ["Churn"]) is None:
        st.error("A labelled dataset containing the Churn target is required for this lab.")
        st.stop()

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

    target_col = _find_col(dataset, ["Churn"])
    target_values = dataset[target_col].astype("string").str.strip().str.lower()
    y_all = target_values.map({"yes": 1, "no": 0, "1": 1, "0": 0})
    valid_mask = y_all.notna()
    source = dataset.loc[valid_mask].copy()
    y_dt = y_all.loc[valid_mask].astype(int)

    # Real source attributes only; identifiers are excluded from model predictors.
    id_col = _find_col(source, ["customerID", "customer_id", "id"])
    candidate_columns = [c for c in source.columns if c != target_col and c != id_col]
    numeric_candidates = [c for c in candidate_columns if pd.api.types.is_numeric_dtype(source[c]) and not pd.api.types.is_bool_dtype(source[c])]
    categorical_candidates = [c for c in candidate_columns if c not in numeric_candidates]

    st.markdown("### 1 · Select real dataset attributes")
    st.caption(f"Target: **{target_col}** · {len(source):,} labelled records · {len(candidate_columns)} available predictor attributes. Customer identifiers are excluded.")
    default_features = [c for c in ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService", "OnlineSecurity", "TechSupport", "PaymentMethod"] if c in candidate_columns]
    if not default_features:
        default_features = candidate_columns[:min(8, len(candidate_columns))]
    selected_features = st.multiselect("Attributes used by the Decision Tree", candidate_columns,
                                       default=default_features, key="dt_real_attributes",
                                       help="These are the actual columns in your loaded dataset. Choose numeric and categorical attributes.")
    if not selected_features:
        st.warning("Select at least one dataset attribute before training the tree.")

    st.markdown("### 2 · Group-by numeric summary")
    st.caption("This is a descriptive aggregation of the same real dataset. Select one grouping column and up to four numeric measures; the resulting summary is not used as fabricated training data.")
    g1, g2, g3 = st.columns([1, 2, 1])
    with g1:
        group_options = [c for c in categorical_candidates if source[c].nunique(dropna=True) <= 100]
        group_field = st.selectbox("Group rows by", group_options if group_options else candidate_columns, key="dt_group_field")
    with g2:
        summary_options = numeric_candidates[:]
        default_measures = [c for c in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"] if c in summary_options][:4]
        if not default_measures:
            default_measures = summary_options[:4]
        summary_fields = st.multiselect("Numeric columns (maximum 4)", summary_options, default=default_measures,
                                        max_selections=4, key="dt_summary_fields")
    with g3:
        summary_agg = st.selectbox("Aggregation", ["mean", "sum", "median", "min", "max", "count"], index=0, key="dt_summary_agg")
    if summary_fields:
        try:
            grouped_source = source[[group_field] + summary_fields].copy()
            grouped_summary = grouped_source.groupby(group_field, dropna=False)[summary_fields].agg(summary_agg).reset_index()
            st.dataframe(grouped_summary, width="stretch", hide_index=True, height=260)
            numeric_summary_long = grouped_summary.melt(id_vars=[group_field], var_name="Numeric attribute", value_name="Aggregated value")
            summary_fig = px.bar(numeric_summary_long, x=group_field, y="Aggregated value", color="Numeric attribute",
                                 barmode="group", title=f"{summary_agg.title()} of selected numeric attributes by {group_field}")
            st.plotly_chart(_plot_theme(summary_fig, theme, 340), width="stretch",
                            config={"displayModeBar": False, "scrollZoom": False})
            st.download_button("Download grouped numeric summary", grouped_summary.to_csv(index=False).encode("utf-8"),
                               "datheon_dt_grouped_numeric_summary.csv", "text/csv", width="stretch")
        except Exception as exc:
            st.error(f"Could not create grouped summary: {exc}")
    else:
        st.info("Select one or more numeric columns to create the grouped summary.")

    st.markdown("### 3 · Configure and train the Decision Tree")
    p1, p2, p3, p4 = st.columns(4)
    with p1: depth = st.slider("Maximum tree depth", 2, 12, 4, key="dt_depth_real")
    with p2: leaf = st.slider("Minimum samples per leaf", 1, 40, 10, key="dt_leaf_real")
    with p3: criterion = st.selectbox("Split criterion", ["gini", "entropy", "log_loss"], key="dt_criterion_real")
    with p4: dt_test = st.selectbox("Holdout test size", [0.20, 0.25, 0.30], index=0, format_func=lambda v: f"{int(v*100)}%", key="dt_test_real")
    dt_threshold = st.slider("Churn decision threshold", 0.10, 0.90, 0.50, 0.05, key="dt_threshold_real")

    if st.button("TRAIN DECISION TREE ON SELECTED ATTRIBUTES", type="primary", width="stretch", key="build_dt_lab_real"):
        if not selected_features:
            st.error("Select at least one real dataset attribute first.")
        else:
            try:
                X_dt = clean_raw_frame(source[selected_features].copy())
                X_dt = X_dt.loc[:, X_dt.notna().any(axis=0)]
                num_dt = [c for c in X_dt.columns if pd.api.types.is_numeric_dtype(X_dt[c]) and not pd.api.types.is_bool_dtype(X_dt[c])]
                cat_dt = [c for c in X_dt.columns if c not in num_dt]
                if not X_dt.columns.tolist():
                    raise ValueError("Selected attributes contain no usable values.")
                Xtr, Xte, ytr, yte = train_test_split(X_dt, y_dt, test_size=float(dt_test), random_state=42, stratify=y_dt)
                transformers = []
                if num_dt:
                    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
                    transformers.append(("numeric", numeric_pipe, num_dt))
                if cat_dt:
                    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
                    transformers.append(("categorical", categorical_pipe, cat_dt))
                prep_dt = ColumnTransformer(transformers, remainder="drop")
                dt_pipe = Pipeline([("preprocessor", prep_dt),
                                    ("classifier", DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                     criterion=criterion, class_weight="balanced", random_state=42))])
                dt_pipe.fit(Xtr, ytr)
                classifier = dt_pipe.named_steps["classifier"]
                pred_dt = dt_pipe.predict(Xte)
                probability_dt = positive_class_probability(dt_pipe, Xte) if hasattr(classifier, "predict_proba") else None
                if probability_dt is not None:
                    pred_dt = (probability_dt >= float(dt_threshold)).astype(int)
                metrics_dt = {"Accuracy": accuracy_score(yte, pred_dt),
                              "Precision": precision_score(yte, pred_dt, zero_division=0),
                              "Recall": recall_score(yte, pred_dt, zero_division=0),
                              "F1-score": f1_score(yte, pred_dt, zero_division=0)}
                if probability_dt is not None and len(np.unique(yte)) == 2:
                    metrics_dt["ROC-AUC"] = roc_auc_score(yte, probability_dt)
                st.session_state["datheon_dt_lab_pipeline"] = dt_pipe
                st.session_state["datheon_dt_lab_columns"] = X_dt.columns.tolist()
                st.session_state["datheon_dt_lab_features"] = list(selected_features)
                st.session_state["datheon_dt_lab_rules"] = export_text(classifier, feature_names=list(prep_dt.get_feature_names_out()), max_depth=depth)
                st.session_state["datheon_dt_lab_metrics"] = metrics_dt
                st.session_state["datheon_dt_lab_cm"] = confusion_matrix(yte, pred_dt, labels=[0, 1])
                st.session_state["datheon_dt_lab_y_test"] = yte.to_numpy()
                st.session_state["datheon_dt_lab_probabilities"] = probability_dt
                st.success("Decision Tree trained on the selected real dataset attributes. Holdout results are displayed below.")
            except Exception as exc:
                st.error(f"Decision Tree training failed: {exc}")

    dt_metrics = st.session_state.get("datheon_dt_lab_metrics")
    if dt_metrics and "datheon_dt_lab_pipeline" in st.session_state:
        st.markdown("### 4 · Decision Tree performance and interpretation")
        st.caption("Trained attributes: " + ", ".join(st.session_state.get("datheon_dt_lab_features", [])))
        metric_cols = st.columns(len(dt_metrics))
        for col, (name, value) in zip(metric_cols, dt_metrics.items()):
            with col: _metric(name.upper(), f"{value:.3f}", "Selected-attribute holdout result", "◇")
        cm_dt = st.session_state["datheon_dt_lab_cm"]
        cm_fig = px.imshow(cm_dt, text_auto=True, x=["Predicted No", "Predicted Yes"], y=["Actual No", "Actual Yes"],
                           color_continuous_scale="Tealgrn", title="Decision Tree confusion matrix", aspect="auto")
        cm_fig.update_traces(textfont=dict(color=theme["text"], size=15))
        st.plotly_chart(_plot_theme(cm_fig, theme, 330), width="stretch", config={"displayModeBar": False, "scrollZoom": False})

        dt_model = st.session_state["datheon_dt_lab_pipeline"].named_steps["classifier"]
        dt_names = st.session_state["datheon_dt_lab_pipeline"].named_steps["preprocessor"].get_feature_names_out()
        importance = pd.DataFrame({"Feature": dt_names, "Importance": dt_model.feature_importances_}).sort_values("Importance", ascending=False).head(20)
        imp_fig = px.bar(importance.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                         title="Feature importance from selected real attributes", color="Importance", color_continuous_scale="Tealgrn")
        st.plotly_chart(_plot_theme(imp_fig, theme, 420), width="stretch", config={"displayModeBar": False, "scrollZoom": False})
        st.markdown("#### Decision rules")
        st.code(st.session_state.get("datheon_dt_lab_rules", ""), language="text")

        # Animated diagram built from the fitted sklearn tree structure.
        st.markdown("#### Animated decision-tree diagram")
        tree_est = dt_model.tree_
        node_limit = min(int(tree_est.node_count), 63)
        left_children, right_children = tree_est.children_left, tree_est.children_right
        positions, leaf_counter = {}, [0]
        def _layout_tree(node_id, depth_level=0):
            if node_id < 0 or node_id >= node_limit: return 0.0
            if left_children[node_id] == right_children[node_id]:
                x_pos = float(leaf_counter[0]); leaf_counter[0] += 1
            else:
                lx = _layout_tree(int(left_children[node_id]), depth_level + 1)
                rx = _layout_tree(int(right_children[node_id]), depth_level + 1)
                x_pos = (lx + rx) / 2
            positions[node_id] = (x_pos, -float(depth_level))
            return x_pos
        _layout_tree(0)
        node_ids = list(positions)
        edge_x, edge_y = [], []
        for nid, (nx, ny) in positions.items():
            for child in (int(left_children[nid]), int(right_children[nid])):
                if child in positions:
                    cx, cy = positions[child]
                    edge_x.extend([nx, cx, None]); edge_y.extend([ny, cy, None])
        node_text, feature_labels = [], list(dt_names)
        for nid in node_ids:
            feat_idx = int(tree_est.feature[nid])
            rule = f"{str(feature_labels[feat_idx]).replace('_', ' ')} ≤ {tree_est.threshold[nid]:.3f}" if 0 <= feat_idx < len(feature_labels) else "Leaf node"
            node_text.append(f"Node {nid}<br>{rule}<br>Samples: {int(tree_est.n_node_samples[nid])}<br>Class counts: {tree_est.value[nid][0].tolist()}")
        tree_fig = go.Figure()
        tree_fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color=theme["border"], width=2), hoverinfo="skip", name="Branches"))
        tree_fig.add_trace(go.Scatter(x=[positions[n][0] for n in node_ids], y=[positions[n][1] for n in node_ids],
            mode="markers+text", text=[str(n) for n in node_ids], textposition="middle center", customdata=node_text,
            hovertemplate="%{customdata}<extra></extra>", marker=dict(size=28,
            color=[theme["accent"] if left_children[n] != right_children[n] else theme["success"] for n in node_ids],
            line=dict(color=theme["text"], width=1.3)), textfont=dict(color=theme["text"], size=11), name="Tree nodes"))
        frames = []
        max_depth_seen = max(int(-y) for _, y in positions.values()) if positions else 0
        for level in range(max_depth_seen + 1):
            visible = [i for i, n in enumerate(node_ids) if -positions[n][1] <= level]
            visible_ids = {node_ids[i] for i in visible}
            ex, ey = [], []
            for nid in visible_ids:
                for child in (int(left_children[nid]), int(right_children[nid])):
                    if child in visible_ids:
                        ex.extend([positions[nid][0], positions[child][0], None]); ey.extend([positions[nid][1], positions[child][1], None])
            frames.append(go.Frame(name=f"Level {level}", data=[
                go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=theme["border"], width=2)),
                go.Scatter(x=[positions[node_ids[i]][0] for i in visible], y=[positions[node_ids[i]][1] for i in visible],
                    mode="markers+text", text=[str(node_ids[i]) for i in visible], textposition="middle center",
                    customdata=[node_text[i] for i in visible], hovertemplate="%{customdata}<extra></extra>",
                    marker=dict(size=28, color=[theme["accent"] if left_children[node_ids[i]] != right_children[node_ids[i]] else theme["success"] for i in visible],
                                line=dict(color=theme["text"], width=1.3)), textfont=dict(color=theme["text"], size=11))]))
        tree_fig.frames = frames
        tree_fig.update_layout(height=540, showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False, autorange="reversed"),
            updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=1.12,
                buttons=[dict(label="▶ Play", method="animate", args=[None, {"frame": {"duration": 650, "redraw": True}, "fromcurrent": True}]),
                         dict(label="Ⅱ Pause", method="animate", args=[[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}])])],
            sliders=[dict(active=0, x=0.18, y=1.12, len=0.78, steps=[dict(method="animate", label=f"L{i}", args=[[f.name], {"mode": "immediate", "frame": {"duration": 350, "redraw": True}}]) for i, f in enumerate(frames)])])
        st.plotly_chart(_plot_theme(tree_fig, theme, 540), width="stretch", config={"displayModeBar": False, "scrollZoom": False})
        st.download_button("Download decision rules", st.session_state["datheon_dt_lab_rules"], "datheon_decision_tree_rules.txt", mime="text/plain", width="stretch")
    else:
        st.info("Select real dataset attributes, review the grouped numeric summary, then train the Decision Tree.")

# ---------------------------------------------------------------------
# PAGE 5 — PREDICTION HISTORY
# ---------------------------------------------------------------------
elif page == "Prediction History":
    st.markdown('<div class="section-title">Prediction activity & historical analysis</div>', unsafe_allow_html=True)
    history = get_history(PROJECT_ROOT / "09_Outputs" / "prediction_history.db")
    if history.empty:
        st.info("No prediction history yet. Run an individual customer prediction and save it to history.")
    else:
        history["created_at"] = pd.to_datetime(history["created_at"], errors="coerce", utc=True)
        history["score"] = pd.to_numeric(history["score"], errors="coerce")
        history["prediction"] = pd.to_numeric(history["prediction"], errors="coerce")
        h1, h2, h3, h4 = st.columns(4)
        with h1: _metric("RECORDED PREDICTIONS", f"{len(history):,}", "Loaded history rows", "◎")
        with h2: _metric("PREDICTED CHURN", f"{int((history['prediction'] == 1).sum()):,}", "Saved model outputs", "↗")
        with h3: _metric("PREDICTED CHURN SHARE", _safe_pct(float((history["prediction"] == 1).mean())), "Share of history rows", "%")
        with h4: _metric("AVERAGE SCORE", f"{history['score'].mean():.1%}" if history["score"].notna().any() else "—", "Not necessarily calibrated", "∑")
        hleft, hright = st.columns(2)
        with hleft:
            score_data = history.dropna(subset=["score"]).copy()
            if not score_data.empty:
                fig = px.histogram(score_data, x="score", color=score_data["prediction"].map({0:"No churn",1:"Churn"}),
                                   nbins=22, barmode="overlay", title="Historical model-score distribution",
                                   color_discrete_map={"Churn": theme["danger"], "No churn": theme["accent2"]})
                st.plotly_chart(_plot_theme(fig, theme, 330), width="stretch")
        with hright:
            by_source = history.groupby("source").agg(
                Predictions=("prediction", "size"),
                Predicted_Churn=("prediction", lambda x: int((x == 1).sum()))
            ).reset_index()
            fig = px.bar(by_source, x="source", y=["Predictions", "Predicted_Churn"], barmode="group",
                         title="Prediction activity by source")
            st.plotly_chart(_plot_theme(fig, theme, 330), width="stretch")
        st.markdown('<div class="section-title">Prediction records</div>', unsafe_allow_html=True)
        display = history.drop(columns=["customer_payload"], errors="ignore").sort_values("created_at", ascending=False)
        st.dataframe(display, width="stretch", height=400)
        st.download_button("Download prediction history CSV", display.to_csv(index=False).encode("utf-8"),
                           "datheon_prediction_history.csv", "text/csv", width="stretch")

# ---------------------------------------------------------------------
# PAGE 6 — DATA EXPLORER (REPLACES DATA & SYSTEM AUDIT)
# ---------------------------------------------------------------------
elif page == "Data Explorer":
    st.markdown('<div class="section-title">Dataset explorer & data quality intelligence</div>', unsafe_allow_html=True)
    if dataset is None:
        st.error("No source dataset found. Set DATHEON_DATA_PATH or place the CSV in one of the configured project data folders.")
        st.stop()
    data = dataset.copy()
    rows, cols = data.shape
    id_col = _find_col(data, ["customerID", "customer_id"])
    target_col = _find_col(data, ["Churn"])
    duplicate_rows = int(data.duplicated().sum())
    duplicate_ids = int(data[id_col].duplicated().sum()) if id_col else None
    missing_cells = int(data.isna().sum().sum())
    total_cells = int(rows * cols)
    missing_pct = missing_cells / total_cells if total_cells else 0
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1: _metric("ROWS", f"{rows:,}", "Source records", "▤")
    with d2: _metric("COLUMNS", f"{cols:,}", "Source fields", "▦")
    with d3: _metric("DUPLICATE ROWS", f"{duplicate_rows:,}", "Exact row duplicates", "⧉")
    with d4: _metric("MISSING CELLS", f"{missing_cells:,}", f"{missing_pct:.2%} of all cells", "!")
    with d5: _metric("DUPLICATE IDS", f"{duplicate_ids:,}" if duplicate_ids is not None else "N/A", "Customer identifier duplicates", "◎")

    tab_summary, tab_profile, tab_pivot, tab_table, tab_quality = st.tabs(["Data Summary", "Column Profiles", "Pivot Analysis", "Data Table", "Quality Checks"])
    with tab_summary:
        st.markdown("#### Dataset structure")
        summary = pd.DataFrame({
            "Property": ["Rows", "Columns", "Memory usage (MB)", "Customer ID field", "Target field", "Numeric columns", "Categorical columns"],
            "Value": [
                f"{rows:,}", f"{cols:,}", f"{data.memory_usage(deep=True).sum()/1024**2:.2f}",
                id_col or "Not detected", target_col or "Not detected",
                str(int(len(data.select_dtypes(include=np.number).columns))),
                str(int(len(data.select_dtypes(exclude=np.number).columns))),
            ]
        })
        st.dataframe(summary, width="stretch", hide_index=True)
        if target_col:
            target_counts = data[target_col].astype(str).value_counts().rename_axis("Target value").reset_index(name="Records")
            fig = px.pie(target_counts, names="Target value", values="Records", hole=.62, title="Target distribution")
            st.plotly_chart(_plot_theme(fig, theme, 310), width="stretch")
        st.markdown("#### Descriptive statistics")
        try:
            descriptive = data.describe(include="all").transpose().reset_index()
            descriptive = descriptive.rename(columns={descriptive.columns[0]: "Column"})
            # Arrow can fail on mixed object columns; normalize only the display copy.
            for col in descriptive.columns:
                if descriptive[col].dtype == "object":
                    descriptive[col] = descriptive[col].map(lambda value: str(value) if pd.notna(value) else "—")
            st.dataframe(descriptive, width="stretch", height=380, hide_index=True)
        except Exception as exc:
            st.warning(f"Descriptive statistics could not be rendered: {exc}")

    with tab_profile:
        profile = pd.DataFrame({
            "Column": data.columns.astype(str),
            "Data type": [str(data[c].dtype) for c in data.columns],
            "Non-null": [int(data[c].notna().sum()) for c in data.columns],
            "Missing": [int(data[c].isna().sum()) for c in data.columns],
            "Missing %": [float(data[c].isna().mean()*100) for c in data.columns],
            "Unique": [int(data[c].nunique(dropna=True)) for c in data.columns],
        })
        st.dataframe(profile, width="stretch", height=450,
                     column_config={"Missing %": st.column_config.NumberColumn("Missing %", format="%.2f%%")},
                     hide_index=True)
        selected_col = st.selectbox("Inspect column", data.columns.tolist(), key="explorer_profile_column")
        series = data[selected_col]
        st.write(f"**{selected_col}** · {series.dtype} · {series.nunique(dropna=True):,} distinct values")
        if pd.api.types.is_numeric_dtype(series):
            fig = px.histogram(data, x=selected_col, nbins=30, title=f"Distribution of {selected_col}")
            st.plotly_chart(_plot_theme(fig, theme, 300), width="stretch")
        else:
            counts = series.astype("string").fillna("(Missing)").value_counts().head(20).rename_axis(selected_col).reset_index(name="Count")
            fig = px.bar(counts, x="Count", y=selected_col, orientation="h", title=f"Top values in {selected_col}")
            st.plotly_chart(_plot_theme(fig, theme, 300), width="stretch")

    with tab_pivot:
        st.markdown("#### Interactive pivot-table aggregation")
        st.caption("Aggregate the source dataset by selected dimensions. This is descriptive analysis, not a causal or predictive result.")
        dimensions = [
            col for col in data.columns
            if (
                pd.api.types.is_object_dtype(data[col].dtype)
                or pd.api.types.is_string_dtype(data[col].dtype)
                or pd.api.types.is_categorical_dtype(data[col].dtype)
                or pd.api.types.is_bool_dtype(data[col].dtype)
            )
        ]
        numeric_fields = data.select_dtypes(include=np.number).columns.tolist()
        if not dimensions:
            st.info("No categorical dimensions are available for pivot analysis.")
        else:
            pc1, pc2, pc3, pc4 = st.columns(4)
            with pc1:
                row_field = st.selectbox("Rows / group", dimensions, key="pivot_rows")
            with pc2:
                col_options = ["(None)"] + [c for c in dimensions if c != row_field]
                col_field = st.selectbox("Columns / split", col_options, key="pivot_columns")
            with pc3:
                value_options = ["(Record count)"] + numeric_fields
                value_field = st.selectbox("Measure", value_options, key="pivot_measure")
            with pc4:
                agg_options = ["count"] if value_field == "(Record count)" else ["mean", "sum", "median", "min", "max", "count"]
                agg_method = st.selectbox("Aggregation", agg_options, key="pivot_aggregation")
            pivot_source = data.copy()
            if value_field == "(Record count)":
                pivot_source["__record_count__"] = 1
                measure = "__record_count__"
            else:
                measure = value_field
            try:
                if col_field == "(None)":
                    pivot_result = pivot_source.groupby(row_field, dropna=False)[measure].agg(agg_method).reset_index(name="Value")
                else:
                    pivot_result = pd.pivot_table(pivot_source, index=row_field, columns=col_field,
                        values=measure, aggfunc=agg_method, fill_value=0, dropna=False).reset_index()
                st.dataframe(pivot_result, width="stretch", height=360,
                             column_config={c: st.column_config.NumberColumn(c, format="%.2f") for c in pivot_result.columns if pd.api.types.is_numeric_dtype(pivot_result[c])},
                             hide_index=True)
                if col_field == "(None)":
                    plot_data = pivot_result.sort_values("Value", ascending=False).head(30)
                    pivot_fig = px.bar(plot_data, x=row_field, y="Value", color="Value", color_continuous_scale="Tealgrn",
                                       title=f"{agg_method.title()} {value_field} by {row_field}")
                else:
                    heat = pivot_result.set_index(row_field)
                    numeric_heat = heat.select_dtypes(include=np.number)
                    if numeric_heat.size and numeric_heat.shape[0] <= 60 and numeric_heat.shape[1] <= 30:
                        pivot_fig = px.imshow(numeric_heat, aspect="auto", color_continuous_scale="Tealgrn",
                                              title=f"{agg_method.title()} {value_field} · {row_field} × {col_field}")
                    else:
                        long_data = heat.reset_index().melt(id_vars=row_field, var_name=col_field, value_name="Value")
                        pivot_fig = px.bar(long_data, x=row_field, y="Value", color=col_field, barmode="group",
                                           title=f"{agg_method.title()} {value_field} by {row_field} and {col_field}")
                st.plotly_chart(_plot_theme(pivot_fig, theme, 390), width="stretch", config={"displayModeBar": False, "scrollZoom": False})
                st.download_button("Download pivot result CSV", pivot_result.to_csv(index=False).encode("utf-8"),
                                   "datheon_pivot_analysis.csv", "text/csv", width="stretch")
            except Exception as exc:
                st.error(f"Pivot analysis could not be created: {exc}")

    with tab_table:
        st.markdown("#### Filter and inspect source records")
        t1, t2, t3 = st.columns([1, 1, 1])
        with t1:
            search_text = st.text_input("Search text across rows", placeholder="Enter customer ID or value")
        with t2:
            table_column = st.selectbox("Filter column", ["(None)"] + data.columns.tolist())
        with t3:
            filter_value = st.text_input("Exact value contains", placeholder="Optional value filter")
        filtered = data.copy()
        if search_text:
            mask = filtered.astype("string").apply(lambda c: c.str.contains(search_text, case=False, na=False)).any(axis=1)
            filtered = filtered[mask]
        if table_column != "(None)" and filter_value:
            filtered = filtered[filtered[table_column].astype("string").str.contains(filter_value, case=False, na=False)]
        st.caption(f"Showing {len(filtered):,} matching rows of {len(data):,}")
        st.dataframe(filtered.head(5000), width="stretch", height=500)
        st.download_button("Download filtered data CSV", filtered.to_csv(index=False).encode("utf-8"),
                           "datheon_filtered_dataset.csv", "text/csv", width="stretch")

    with tab_quality:
        quality = pd.DataFrame({
            "Column": data.columns.astype(str),
            "Data type": [str(data[c].dtype) for c in data.columns],
            "Missing values": [int(data[c].isna().sum()) for c in data.columns],
            "Missing %": [float(data[c].isna().mean()*100) for c in data.columns],
            "Unique values": [int(data[c].nunique(dropna=True)) for c in data.columns],
        })
        st.dataframe(quality, width="stretch", height=450,
                     column_config={"Missing %": st.column_config.NumberColumn("Missing %", format="%.2f%%")},
                     hide_index=True)
        st.markdown("#### Automatic checks")
        checks = [
            ("Dataset loaded", True, f"{rows:,} rows × {cols:,} columns"),
            ("Target column detected", bool(target_col), target_col or "No Churn column detected"),
            ("Customer ID detected", bool(id_col), id_col or "No customer identifier detected"),
            ("Duplicate rows absent", duplicate_rows == 0, f"{duplicate_rows:,} duplicate rows"),
            ("Missing values absent", missing_cells == 0, f"{missing_cells:,} missing cells"),
            ("Duplicate customer IDs absent", duplicate_ids == 0 if duplicate_ids is not None else False,
             f"{duplicate_ids:,} duplicate IDs" if duplicate_ids is not None else "Identifier unavailable"),
        ]
        for label, passed, detail in checks:
            st.markdown(f"{'🟢' if passed else '🟠'} **{label}** — {detail}")
        st.caption("These are descriptive data checks. A warning does not automatically mean the source data is invalid; investigate before cleaning or dropping records.")



# Persistent application footer
st.markdown(
    f"<div class='datheon-footer'>DATHEON · CUSTOMER CHURN INTELLIGENCE &nbsp;|&nbsp; {theme_name.upper()} THEME &nbsp;|&nbsp; LOCAL MODEL INFERENCE · RESULTS ARE DATA-DEPENDENT</div>",
    unsafe_allow_html=True,
)
