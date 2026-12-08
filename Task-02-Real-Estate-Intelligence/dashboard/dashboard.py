from __future__ import annotations

from pathlib import Path
import base64
import io
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------
# DATHEON | California Housing Market Intelligence
# Premium Streamlit dashboard — visualization only, no model training.
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

def locate_dataset() -> Path | None:
    """
    Find the California Housing CSV without requiring it to live beside app.py.

    Supported layouts include:
      project/dashboard/app.py
      project/data/processed/housing_feature_engineered.csv

    Also checks the bundled project data folder as a fallback.
    """
    preferred_names = [
        "housing_feature_engineered.csv",
        "housing_feature_engineered(1).csv",
        "california_housing.csv",
        "housing.csv",
        "housing_cleaned.csv",
    ]

    search_dirs = []
    for base in [ROOT, *ROOT.parents]:
        search_dirs.extend([
            base / "data" / "processed",
            base / "data",
            base / "processed",
        ])
    search_dirs.append(ROOT / "data")

    # Preserve order and remove duplicates.
    unique_dirs = []
    seen = set()
    for folder in search_dirs:
        key = str(folder.resolve()) if folder.exists() else str(folder)
        if key not in seen:
            seen.add(key)
            unique_dirs.append(folder)

    # First try known filenames in the expected processed/data folders.
    for folder in unique_dirs:
        if folder.is_dir():
            for filename in preferred_names:
                candidate = folder / filename
                if candidate.is_file():
                    return candidate

    # Then inspect CSVs in processed folders and select one with the
    # required California Housing columns.
    required = {
        "longitude", "latitude", "housing_median_age", "total_rooms",
        "total_bedrooms", "population", "households", "median_income",
        "median_house_value", "ocean_proximity",
    }
    for folder in unique_dirs:
        if folder.is_dir():
            for candidate in sorted(folder.glob("*.csv")):
                try:
                    columns = set(pd.read_csv(candidate, nrows=0).columns)
                    if required.issubset(columns):
                        return candidate
                except Exception:
                    continue
    return None

DATA_PATH = locate_dataset()
st.set_page_config(
    page_title="DATHEON | California Housing Intelligence",
    page_icon="assets/datheon_icon.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAVY = "#20384B"
NAVY_2 = "#2D4A60"
GOLD = "#B99158"
GOLD_LIGHT = "#E7D4B2"
PAPER = "#F4F1EA"
WHITE = "#FFFFFF"
INK = "#27323A"
MUTED = "#7E898E"
LINE = "#E7E1D7"
TEAL = "#7B9B94"
BLUE = "#7994AD"
CORAL = "#C98675"
LILAC = "#A69AB8"
PALETTE = ["#A9793F", "#527C78", "#6D8EAA", "#C47D68", "#8C7FA3", "#9B9A82"]

# ---------- Embedded HTML/CSS: premium shell, cards, sidebar, motion ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');
:root {
  --navy:#20384B; --navy2:#2D4A60; --gold:#B99158; --paper:#F5F2EC;
  --white:#FFFEFC; --ink:#263746; --muted:#7E898E; --line:#E7E1D7;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif; color:var(--ink);}
.stApp {background:var(--paper);}
[data-testid="stHeader"] {background:rgba(245,242,236,.88); backdrop-filter:blur(12px);}
[data-testid="stToolbar"] {right:1rem;}
.block-container {padding-top:1.25rem; padding-bottom:2rem; max-width:1600px;}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#20384B 0%,#182D3E 100%); border-right:1px solid rgba(231,212,178,.24);}
section[data-testid="stSidebar"] * {color:#F5F0E7;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#D7DDE0;}
section[data-testid="stSidebar"] .stSelectbox label, section[data-testid="stSidebar"] .stSlider label {color:#E9D8B9!important;font-size:.76rem;font-weight:600;letter-spacing:.04em;}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {background:#29465B;border:1px solid #52697A;border-radius:10px;}
section[data-testid="stSidebar"] [data-testid="stButton"] button {background:#B99158;color:#1F3547;border:0;border-radius:10px;font-weight:700;}
.brand-lockup {display:flex;align-items:center;gap:12px;padding:5px 2px 20px;border-bottom:1px solid rgba(231,212,178,.22);margin-bottom:18px;}
.brand-symbol {width:43px;height:43px;border:1px solid #B99158;border-radius:13px;display:grid;place-items:center;color:#E7D4B2;font-family:'Playfair Display',serif;font-size:25px;background:linear-gradient(145deg,#2D4A60,#182D3E);box-shadow:0 7px 20px #0a1b2a55;}
.brand-name {font:600 20px 'Playfair Display',serif;letter-spacing:.08em;color:#FFF9EE;}
.brand-tag {font-size:9px;letter-spacing:.18em;color:#D9BD8D;margin-top:3px;text-transform:uppercase;}
.side-caption {font-size:9px;letter-spacing:.16em;color:#C7A875;text-transform:uppercase;margin:22px 0 8px;}
.hero {position:relative;overflow:hidden;border-radius:20px;padding:26px 30px;background:linear-gradient(105deg,#1B3042 0%,#29475B 58%,#526B78 100%);color:#FFF9EF;border:1px solid #B9915866;box-shadow:0 12px 30px rgba(32,56,75,.12);margin-bottom:18px;}
.hero:after {content:'';position:absolute;width:330px;height:330px;right:-70px;top:-180px;border:1px solid #E7D4B244;border-radius:50%;box-shadow:0 0 0 35px #E7D4B211,0 0 0 70px #E7D4B20A;}
.hero-kicker {font-size:9px;letter-spacing:.24em;color:#E7D4B2;text-transform:uppercase;margin-bottom:8px;}
.hero-title {font:500 clamp(27px,3vw,42px)/1.08 'Playfair Display',serif;color:#FFF9EF;margin:0;}
.hero-sub {font-size:12px;color:#DCE3E4;margin-top:9px;max-width:720px;}
.hero-meta {position:absolute;right:26px;bottom:22px;color:#E7D4B2;font:12px 'Playfair Display',serif;letter-spacing:.08em;}
.section-head {display:flex;align-items:end;justify-content:space-between;gap:12px;margin:20px 0 11px;}
.section-title {font:600 20px 'Playfair Display',serif;color:var(--navy);}
.section-note {font-size:10px;color:var(--muted);letter-spacing:.05em;}
.kpi-card {background:#FFFFFF;border:1px solid #E2E4E8;border-radius:16px;padding:16px 17px 14px;min-height:132px;box-shadow:0 3px 12px rgba(24,39,58,.035);transition:transform .18s ease,box-shadow .18s ease;display:flex;flex-direction:column;justify-content:space-between;overflow:hidden;}
.kpi-card:hover {transform:translateY(-2px);box-shadow:0 9px 22px rgba(24,39,58,.075);border-color:#D5D9E0;}
.kpi-top {display:flex;align-items:center;gap:7px;min-width:0;}
.kpi-icon {font-size:16px;line-height:1;color:#283747;flex:0 0 auto;}
.kpi-label {font-size:12px;letter-spacing:.005em;text-transform:none;color:#343A43;font-weight:500;line-height:1.25;white-space:normal;}
.kpi-help {margin-left:auto;color:#8A9099;font-size:12px;flex:0 0 auto;}
.kpi-value {font:650 clamp(24px,2.1vw,31px)/1.12 'Inter',sans-serif;color:#171B24;margin-top:10px;white-space:nowrap;letter-spacing:-.045em;}
.kpi-bottom {display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:8px;}
.kpi-foot {font-size:10px;color:#727985;line-height:1.35;}
.kpi-context {display:inline-flex;align-items:center;padding:4px 8px;border-radius:99px;background:#F1F3F5;color:#59616C;font-size:10px;font-weight:600;line-height:1.1;}
@media(max-width:800px){.kpi-card{min-height:116px;padding:13px 14px}.kpi-value{font-size:23px}.kpi-label{font-size:11px}}
.panel {background:var(--white);border:1px solid var(--line);border-radius:16px;padding:14px 15px 8px;box-shadow:0 5px 18px rgba(34,48,59,.035);height:100%;}
.panel-title {font:600 16px 'Playfair Display',serif;color:var(--navy);}
.panel-sub {font-size:10px;color:var(--muted);margin-top:3px;margin-bottom:5px;}
.insight-box {background:#F7F3EB;border:1px solid #E9DFCE;border-left:3px solid var(--gold);border-radius:11px;padding:12px 14px;font-size:11px;color:#59666D;line-height:1.6;}
.pill {display:inline-block;padding:5px 9px;border-radius:99px;background:#F4EBDD;color:#8B6A3D;font-size:9px;letter-spacing:.08em;text-transform:uppercase;border:1px solid #E8D9C0;}
.footer {border-top:1px solid var(--line);margin-top:22px;padding-top:12px;color:#8C9698;font-size:9px;display:flex;justify-content:space-between;gap:10px;}
div[data-testid="stPlotlyChart"] {border-radius:12px;}
.stButton button, .stDownloadButton button {border-radius:10px!important;transition:all .18s ease!important;}
.stButton button:hover, .stDownloadButton button:hover {transform:translateY(-1px);box-shadow:0 7px 16px #20384B18;}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:12px;overflow:hidden;}
hr {border-color:var(--line)!important;}
@media(max-width:800px) {
 .hero {padding:22px 20px;} .hero-meta {display:none;}
 .kpi-value {font-size:21px;} .section-title {font-size:18px;}
}
/* Native segmented navigation: one active page, no wrapping or radio overlap */
[data-testid="stSegmentedControl"]{
 width:100%!important;margin:8px 0 16px!important;
 background:#E9E4DA!important;border:1px solid #DCD5C9!important;
 border-radius:13px!important;padding:5px!important;box-sizing:border-box!important;
}
[data-testid="stSegmentedControl"] [role="radiogroup"]{
 display:grid!important;grid-template-columns:repeat(5,minmax(0,1fr))!important;
 gap:5px!important;width:100%!important;
}
[data-testid="stSegmentedControl"] button{
 min-width:0!important;white-space:normal!important;line-height:1.2!important;
 min-height:42px!important;border-radius:9px!important;
 color:#344A58!important;font-size:12px!important;font-weight:600!important;
}
[data-testid="stSegmentedControl"] button[aria-pressed="true"]{
 background:#20384B!important;color:#FFFFFF!important;
 box-shadow:0 3px 9px rgba(32,56,75,.18)!important;
}
[data-testid="stSegmentedControl"] button[aria-pressed="true"] *{color:#FFFFFF!important;}
@media(max-width:900px){
 [data-testid="stSegmentedControl"] [role="radiogroup"]{grid-template-columns:repeat(2,minmax(0,1fr))!important;}
}
</style>

<style>
/* DATHEON 2.0 — light cream / white BI canvas */
:root{--paper:#F4F1EA;--white:#FFFFFF;--ink:#27323A;--muted:#77818A;--line:#E6E1D8;--gold:#B99158;}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#F4F1EA!important;color:#27323A!important;}
[data-testid="stSidebar"]{display:none!important;width:0!important;}
.block-container{max-width:100%!important;padding:4.15rem clamp(1rem,2.2vw,2.25rem) 2.5rem!important;}
[data-testid="stHeader"]{background:rgba(244,241,234,.92)!important;}
.brand-lockup{background:#FFFFFF;border:1px solid #E6E1D8;border-radius:15px;padding:16px 20px;min-height:88px;box-sizing:border-box;display:flex;align-items:center;gap:14px;overflow:visible;margin:0 0 22px;box-shadow:0 4px 16px rgba(32,56,75,.035);}
.brand-symbol{background:#20384B;color:#F2E7D4;}
.brand-name{color:#20384B;} .brand-tag{color:#9A784A;}
.top-nav [data-testid="stRadio"]>div{gap:8px;flex-direction:row!important;flex-wrap:wrap;}
.top-nav [role="radiogroup"] label{background:#FFFFFF;border:1px solid #E6E1D8;border-radius:10px;padding:8px 13px;margin:0!important;}
.top-nav [role="radiogroup"] label:has(input:checked){background:#20384B;border-color:#20384B;color:#FFFFFF;}
.slicer-shell{background:#FFFFFF;border:1px solid #E6E1D8;border-radius:16px;padding:12px 16px 4px;margin:10px 0 18px;box-shadow:0 5px 18px rgba(34,48,59,.035);}
.slicer-shell [data-testid="stWidgetLabel"] p{font-size:10px!important;font-weight:700!important;letter-spacing:.06em;text-transform:uppercase;color:#66737B!important;}
[data-baseweb="select"]>div,[data-testid="stSlider"]{border-radius:10px!important;}
.hero{border-radius:17px;margin-bottom:15px;box-shadow:0 8px 24px rgba(32,56,75,.09);}
.section-head{margin:18px 0 10px;}
.kpi-card,.panel{background:#FFFFFF;border-color:#E6E1D8;box-shadow:0 4px 15px rgba(34,48,59,.035);}
.panel{min-width:0;overflow:visible;}
[data-testid="stPlotlyChart"]{width:100%!important;min-width:0!important;overflow:visible!important;}
[data-testid="stPlotlyChart"]>div{width:100%!important;}
.compact-legend{
 display:grid;grid-template-columns:repeat(var(--legend-columns),minmax(0,1fr));
 gap:8px 10px;align-items:center;min-height:48px;padding:7px 10px;margin-top:2px;
 background:rgba(255,255,255,.78);border:1px solid #E9E3D9;border-radius:10px;
 box-sizing:border-box;
}
.legend-item{display:flex;align-items:center;gap:7px;min-width:0;
 font:500 10px "DM Sans",sans-serif;color:#344A58;white-space:nowrap;}
.legend-item i{display:inline-block;flex:0 0 9px;width:9px;height:9px;border-radius:50%;}
.chart-equalizer{height:48px;}
[data-testid="stPlotlyChart"]{overflow:visible!important;}

[data-testid="stHorizontalBlock"]{gap:14px!important;align-items:stretch!important;width:100%!important;}\n[data-testid="stHorizontalBlock"]>div{min-width:0!important;}
[data-testid="stVerticalBlockBorderWrapper"]{height:100%;}
[data-testid="stDataFrame"]{background:#FFFFFF;}
.stButton button,.stDownloadButton button{background:#20384B;color:#FFFFFF;border:1px solid #20384B;}
.stButton button:hover,.stDownloadButton button:hover{background:#2D4A60;color:#FFFFFF;}
@media(max-width:900px){.block-container{padding:3.65rem 12px 2rem!important;}.brand-lockup{min-height:78px;padding:13px!important;}.hero{padding:20px;}.hero-meta{display:none;}}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* DATHEON · premium analytics visual system */
:root {
  --dt-navy:#20384B;
  --dt-navy-deep:#172C3D;
  --dt-gold:#B99158;
  --dt-paper:#F4F1EA;
  --dt-line:#D8CDBB;
  --dt-ink:#27323A;
}

/* Canvas rhythm and section spacing */
html { scroll-behavior:smooth; scroll-padding-top:5.5rem; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background:var(--dt-paper)!important;
  overflow-x:clip!important;
}
.block-container {
  max-width:1680px!important;
  padding:2.15rem clamp(1.1rem,2.25vw,2.4rem) 3.2rem!important;
}
[data-testid="stVerticalBlock"] { gap:1.05rem!important; }
[data-testid="stHorizontalBlock"] {
  gap:1.1rem!important;
  align-items:stretch!important;
}
[data-testid="stElementContainer"] { min-width:0!important; scroll-margin-top:5rem; }
[data-testid="stVerticalBlockBorderWrapper"] {
  height:100%;
  border:2px solid #D8CDBB!important;
  border-radius:18px!important;
  background:#FFFEFC!important;
  box-shadow:0 7px 22px rgba(32,56,75,.065)!important;
  padding:8px!important;
  transition:border-color .18s ease, box-shadow .18s ease, transform .18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color:#B99158!important;
  box-shadow:0 11px 28px rgba(32,56,75,.095)!important;
}

/* Stronger hero / header hierarchy */
.hero {
  border:2px solid rgba(185,145,88,.72)!important;
  border-radius:22px!important;
  padding:32px 36px!important;
  min-height:170px;
  box-shadow:0 14px 34px rgba(32,56,75,.14)!important;
  margin-bottom:24px!important;
}
.hero-title { font-size:clamp(31px,3.25vw,48px)!important; }
.hero-sub { font-size:13px!important; line-height:1.65!important; }
.section-head { margin:27px 0 14px!important; }
.section-title { font-size:22px!important; font-weight:650!important; }
.section-note { font-size:11px!important; }

/* Bold KPI cards: larger type, thicker border, full-value display */
.kpi-card {
  min-height:158px!important;
  padding:20px 20px 17px!important;
  border:2px solid #D5C8B3!important;
  border-radius:18px!important;
  background:linear-gradient(150deg,#FFFFFF 0%,#FFFEFC 72%,#F8F3EA 100%)!important;
  box-shadow:0 7px 20px rgba(32,56,75,.075)!important;
  position:relative;
  overflow:visible!important;
}
.kpi-card:before {
  content:"";
  position:absolute;
  left:0; top:16px; bottom:16px;
  width:4px;
  border-radius:0 5px 5px 0;
  background:linear-gradient(180deg,#B99158,#DCC69F);
}
.kpi-card:hover {
  transform:translateY(-3px)!important;
  border-color:#B99158!important;
  box-shadow:0 13px 28px rgba(32,56,75,.12)!important;
}
.kpi-top { gap:9px!important; }
.kpi-icon {
  width:29px;height:29px;
  display:grid;place-items:center;
  border-radius:9px;
  background:#F2E9DA;
  color:#8C693B!important;
  font-size:17px!important;
}
.kpi-label {
  font-size:12px!important;
  font-weight:700!important;
  color:#58636A!important;
  letter-spacing:.025em!important;
}
.kpi-value {
  font-family:'DM Sans',sans-serif!important;
  font-size:clamp(26px,2.15vw,35px)!important;
  font-weight:800!important;
  letter-spacing:-.045em!important;
  line-height:1.16!important;
  color:#172C3D!important;
  white-space:normal!important;
  overflow-wrap:anywhere!important;
  word-break:normal!important;
  margin-top:14px!important;
}
.kpi-bottom { margin-top:11px!important; gap:7px!important; }
.kpi-context {
  border:1px solid #E3D5BF!important;
  background:#F6EFE4!important;
  color:#80613A!important;
  font-size:9px!important;
  font-weight:700!important;
}
.kpi-foot { font-size:10px!important; color:#68757B!important; }

/* Chart containers: larger and clean, with no nested chart scrolling */
.panel {
  border:2px solid #D8CDBB!important;
  border-radius:18px!important;
  padding:18px 18px 12px!important;
  background:#FFFEFC!important;
  box-shadow:0 7px 22px rgba(32,56,75,.065)!important;
  overflow:visible!important;
}
.panel-title { font-size:18px!important; font-weight:650!important; }
.panel-sub { font-size:11px!important; line-height:1.5!important; margin-bottom:9px!important; }
[data-testid="stPlotlyChart"] {
  width:100%!important;
  max-width:100%!important;
  min-width:0!important;
  overflow:hidden!important;
  border:1px solid #E8E0D3!important;
  border-radius:13px!important;
  background:#FFFEFC!important;
  padding:3px!important;
  box-sizing:border-box!important;
}
[data-testid="stPlotlyChart"] > div {
  width:100%!important;
  max-width:100%!important;
}
.js-plotly-plot, .plot-container, .svg-container {
  max-width:100%!important;
}
.compact-legend {
  border:1px solid #DCD1C0!important;
  border-radius:12px!important;
  background:#F9F6F0!important;
  padding:10px 12px!important;
  min-height:52px!important;
}
.insight-box {
  border:1.5px solid #D9C8AC!important;
  border-left:5px solid #B99158!important;
  border-radius:14px!important;
  padding:16px 18px!important;
  font-size:12px!important;
  background:linear-gradient(120deg,#FAF6EF,#F4EEE3)!important;
}

/* Tables are the only components that retain internal scrolling */
[data-testid="stDataFrame"] {
  border:2px solid #D8CDBB!important;
  border-radius:13px!important;
  overflow:auto!important;
  background:#FFFFFF!important;
}
[data-testid="stDataFrame"] [role="grid"] {
  border-radius:11px!important;
}
[data-testid="stTable"] {
  border:2px solid #D8CDBB!important;
  border-radius:13px!important;
  overflow:auto!important;
}

/* Inputs, tabs/navigation and buttons */
[data-baseweb="select"] > div,
[data-testid="stSlider"] [data-baseweb="slider"] {
  border-radius:11px!important;
}
.stButton button, .stDownloadButton button {
  min-height:42px!important;
  border-radius:11px!important;
  font-weight:700!important;
  border:1.5px solid #20384B!important;
  box-shadow:0 4px 12px rgba(32,56,75,.10)!important;
}
.stButton button:hover, .stDownloadButton button:hover {
  transform:translateY(-2px)!important;
  box-shadow:0 8px 18px rgba(32,56,75,.16)!important;
}
[data-testid="stExpander"] {
  border:1.5px solid #D8CDBB!important;
  border-radius:14px!important;
  background:#FFFEFC!important;
}
hr { border-color:#D8CDBB!important; }
.footer {
  border-top:2px solid #D8CDBB!important;
  margin-top:32px!important;
  padding-top:16px!important;
}

/* Responsive sizing */
@media(max-width:1050px) {
  .kpi-card { min-height:145px!important; padding:16px!important; }
  .kpi-value { font-size:clamp(23px,3vw,30px)!important; }
  .hero { padding:25px!important; }
}
@media(max-width:700px) {
  .block-container { padding:1.25rem 12px 2rem!important; }
  .hero { min-height:0; padding:22px 18px!important; }
  .hero-title { font-size:29px!important; }
  .section-title { font-size:19px!important; }
  .kpi-card { min-height:132px!important; padding:15px!important; }
  .kpi-value { font-size:24px!important; }
  [data-testid="stHorizontalBlock"] { gap:10px!important; }
}
@media(prefers-reduced-motion:reduce) {
  html { scroll-behavior:auto!important; }
  * { transition:none!important; }
}
</style>
""", unsafe_allow_html=True)


# ---------- Utility functions ----------
def money(v: float, compact: bool = False) -> str:
    if pd.isna(v): return "—"
    if compact:
        if abs(v) >= 1_000_000: return f"${v/1_000_000:.2f}M"
        if abs(v) >= 1_000: return f"${v/1_000:.0f}K"
    return f"${v:,.0f}"

def num(v: float) -> str:
    return "—" if pd.isna(v) else f"{v:,.0f}"

def median_income_label(v: float) -> str:
    # California Housing source expresses median_income in units of $10,000.
    return f"${v*10_000:,.0f}"

def add_age_group(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "housing_age_group" not in out.columns:
        bins = [-np.inf, 10, 20, 30, 40, np.inf]
        labels = ["0–10 years", "11–20 years", "21–30 years", "31–40 years", "40+ years"]
        out["housing_age_group"] = pd.cut(out["housing_median_age"], bins=bins, labels=labels)
    return out

def add_income_group(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "income_segment" in out.columns:
        out["income_group_display"] = out["income_segment"].astype(str)
    elif "income_group" in out.columns:
        out["income_group_display"] = out["income_group"].astype(str)
    else:
        # Quantile-based labels are created only when no segment column exists.
        out["income_group_display"] = pd.qcut(
            out["median_income"], q=5,
            labels=["Very Low", "Low", "Medium", "High", "Very High"],
            duplicates="drop"
        ).astype(str)
    return out

@st.cache_data(show_spinner="Loading California Housing dataset…")
def load_data() -> pd.DataFrame:
    if DATA_PATH is None or not DATA_PATH.exists():
            st.error(
                "California Housing dataset not found. I searched the project "
                "and parent folders for data/processed/*.csv and data/*.csv. "
                "Expected layout: <project-root>/data/processed/housing_feature_engineered.csv"
            )
            st.info(
                "Your app.py can stay inside the dashboard folder. Keep the dataset "
                "inside the sibling data/processed folder; no need to copy it into dashboard/data."
            )
            st.stop()
    frame = pd.read_csv(DATA_PATH)
    required = {
        "longitude", "latitude", "housing_median_age", "total_rooms",
        "total_bedrooms", "population", "households", "median_income",
        "median_house_value", "ocean_proximity"
    }
    missing = required.difference(frame.columns)
    if missing:
        st.error("Dataset is missing required columns: " + ", ".join(sorted(missing)))
        st.stop()
    frame = add_age_group(add_income_group(frame))
    return frame



@st.cache_data(show_spinner=False)
def build_quality_profile(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Cache expensive column cardinality and duplicate checks."""
    quality = pd.DataFrame({
        "Column": frame.columns,
        "Data type": [str(x) for x in frame.dtypes],
        "Missing values": frame.isna().sum().astype(int).values,
        "Unique values": frame.nunique(dropna=True).astype(int).values,
    })
    duplicates = int(frame.duplicated().sum())
    return quality, duplicates


@st.cache_data(show_spinner=False)
def make_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def make_xlsx_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Filtered Data")
        frame.describe(include="all").transpose().to_excel(writer, sheet_name="Data Profile")
    return buffer.getvalue()


def style_table(frame: pd.DataFrame):
    """Apply restrained conditional formatting to numeric columns in BI tables."""
    numeric_cols = frame.select_dtypes(include=[np.number]).columns.tolist()
    styler = frame.style
    if numeric_cols:
        styler = styler.background_gradient(cmap="YlGnBu", subset=numeric_cols, axis=0)
        styler = styler.format(precision=2, na_rep="—")
    return styler.set_table_styles([
        {"selector": "th", "props": [
            ("background-color", "#20384B"), ("color", "#FFFFFF"),
            ("font-weight", "600"), ("border-color", "#D9D2C6")
        ]},
        {"selector": "td", "props": [
            ("color", "#263746"), ("border-color", "#E7E1D7"),
            ("padding", "7px 9px"), ("font-size", "12px")
        ]}
    ])


def plot_theme(fig, height=340, showlegend=True):
    """Consistent Plotly styling with a reserved legend footer."""
    fig.update_layout(
        height=max(int(height), 360), autosize=True,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#263746", size=11),
        margin=dict(l=22, r=18, t=42, b=112 if showlegend else 52),
        legend=dict(
            orientation="h", yanchor="top", y=-0.34, xanchor="left", x=0,
            font=dict(size=9, color="#314653"),
            bgcolor="rgba(255,255,255,0.88)", bordercolor="#E7E1D7",
            borderwidth=0, entrywidth=96, entrywidthmode="pixels", title_text=""
        ),
        showlegend=showlegend,
        hoverlabel=dict(bgcolor="#20384B", font=dict(color="#FFFFFF", family="DM Sans", size=11))
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, tickfont=dict(size=9), automargin=True)
    fig.update_yaxes(gridcolor="#E9E5DD", zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(size=9), automargin=True)
    return fig

def render_compact_legend(items, columns=3):
    """Render a compact HTML legend outside Plotly so it never overlaps axes."""
    cells = []
    for label, color in items:
        cells.append(
            f'<span class="legend-item"><i style="background:{color}"></i>{label}</span>'
        )
    st.markdown(
        f'<div class="compact-legend" style="--legend-columns:{columns}">'
        + "".join(cells) + '</div>',
        unsafe_allow_html=True
    )


def panel_header(title, subtitle="", tag=None):
    c1, c2 = st.columns([4, 1])
    with c1:
        st.markdown(f'<div class="panel-title">{title}</div><div class="panel-sub">{subtitle}</div>', unsafe_allow_html=True)
    if tag:
        with c2:
            st.markdown(f'<div style="text-align:right"><span class="pill">{tag}</span></div>', unsafe_allow_html=True)

def kpi(label, value, foot=""):
    """Compact KPI tile inspired by the supplied reference; uses only real dataset metrics."""
    label_text = str(label)
    label_lower = label_text.lower()
    if any(term in label_lower for term in ("record", "row", "block group")):
        icon = "▤"
    elif any(term in label_lower for term in ("income", "correlation")):
        icon = "↗"
    elif any(term in label_lower for term in ("age", "year")):
        icon = "◷"
    elif any(term in label_lower for term in ("value", "price", "rmse", "range")):
        icon = "$"
    elif any(term in label_lower for term in ("ocean", "coastal", "inland")):
        icon = "⌁"
    elif any(term in label_lower for term in ("duplicate", "quality", "cap")):
        icon = "◇"
    elif any(term in label_lower for term in ("room", "bedroom")):
        icon = "⌂"
    else:
        icon = "◈"

    # Footnotes describe the metric; they are not presented as fabricated growth/delta data.
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-top"><span class="kpi-icon">{icon}</span>'
        f'<span class="kpi-label">{label_text}</span>'
        f'<span class="kpi-help" title="Calculated from the currently filtered dataset">ⓘ</span></div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-bottom"><span class="kpi-context">Filtered data</span>'
        f'<span class="kpi-foot">{foot}</span></div></div>',
        unsafe_allow_html=True
    )

def section(title, note=""):
    st.markdown(
        f'<div class="section-head"><div class="section-title">{title}</div>'
        f'<div class="section-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def chart_empty(message="No observations match the current filters."):
    st.info(message)

def get_filtered_data(data: pd.DataFrame, ocean, income, age, value_range):
    d = data
    if ocean != "All": d = d[d["ocean_proximity"].astype(str) == ocean]
    if income != "All": d = d[d["income_group_display"].astype(str) == income]
    if age != "All": d = d[d["housing_age_group"].astype(str) == age]
    d = d[d["median_house_value"].between(value_range[0], value_range[1])]
    return d

def make_hero(kicker, title, subtitle, page):
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<h1 class="hero-title">{title}</h1><div class="hero-sub">{subtitle}</div>'
        f'<div class="hero-meta">0{page} / 05 &nbsp; • &nbsp; DATHEON</div></div>',
        unsafe_allow_html=True
    )

def make_downloads(frame):
    st.caption("Exports are prepared only when requested to keep page navigation fast.")
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        if st.button("Prepare CSV export", key="prepare_csv", width="stretch"):
            with st.spinner("Preparing CSV…"):
                st.session_state["datheon_csv_export"] = make_csv_bytes(frame)
                st.session_state["datheon_csv_signature"] = (len(frame), int(frame["median_house_value"].sum()))
    with export_col2:
        if st.button("Prepare Excel report", key="prepare_xlsx", width="stretch"):
            with st.spinner("Preparing Excel report…"):
                try:
                    st.session_state["datheon_xlsx_export"] = make_xlsx_bytes(frame)
                    st.session_state["datheon_xlsx_signature"] = (len(frame), int(frame["median_house_value"].sum()))
                except Exception as exc:
                    st.error(f"Excel export could not be prepared: {exc}")

    signature = (len(frame), int(frame["median_house_value"].sum()))
    if st.session_state.get("datheon_csv_signature") == signature:
        st.download_button(
            "Download prepared CSV", st.session_state["datheon_csv_export"],
            "california_housing_filtered.csv", "text/csv",
            key="download_csv_ready", width="stretch"
        )
    if st.session_state.get("datheon_xlsx_signature") == signature:
        st.download_button(
            "Download prepared Excel", st.session_state["datheon_xlsx_export"],
            "california_housing_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_xlsx_ready", width="stretch"
        )

# ---------- Load data ----------
df = load_data()
ocean_values = ["All"] + sorted(df["ocean_proximity"].dropna().astype(str).unique().tolist())
income_values = ["All"] + [x for x in ["Very Low", "Low", "Medium", "High", "Very High"]
                            if x in df["income_group_display"].astype(str).unique()]
if len(income_values) == 1:
    income_values += sorted(df["income_group_display"].dropna().astype(str).unique().tolist())
age_values = ["All", "0–10 years", "11–20 years", "21–30 years", "31–40 years", "40+ years"]

# ---------- Horizontal workspace navigation + global slicers ----------
st.markdown(
    '<div class="brand-lockup"><div class="brand-symbol">D</div><div>'
    '<div class="brand-name">DATHEON</div><div class="brand-tag">HOUSING INTELLIGENCE · ANALYTICS WORKSPACE</div></div></div>',
    unsafe_allow_html=True
)
page_names = ["Executive Overview", "Geographic Analysis", "Feature Insights",
              "Price & Value Analysis", "Model & Forecasting"]
# Let Streamlit own the widget state. Do not pre-populate
# st.session_state["active_page"] when this widget also has a default.
# This avoids the "default value and Session State API" warning.
page = st.segmented_control(
    "Workspace pages",
    options=page_names,
    default=page_names[0],
    key="active_page",
    selection_mode="single",
    label_visibility="collapsed",
    width="stretch",
)
if page is None:
    page = page_names[0]

# Initialize the slider state before creating the widget. The slider itself
# intentionally has no `value=` argument because Reset updates this key
# through the Session State API in its callback.
value_min = float(max(0, df["median_house_value"].min()))
value_max = float(df["median_house_value"].max())
if "slicer_value_range" not in st.session_state:
    st.session_state["slicer_value_range"] = (value_min, value_max)

s1, s2, s3, s4, s5 = st.columns([1.0, 1.0, 1.0, 1.8, 0.65])
with s1:
    ocean = st.selectbox("Ocean proximity", ocean_values, index=0, key="slicer_ocean")
with s2:
    income = st.selectbox("Income segment", income_values, index=0, key="slicer_income")
with s3:
    age = st.selectbox("Housing age", age_values, index=0, key="slicer_age")
with s4:
    value_range = st.slider("Median house value · USD", min_value=value_min, max_value=value_max,
                            step=10000.0, format="$%d",
                            key="slicer_value_range")
with s5:
    st.markdown('<div style="height:27px"></div>', unsafe_allow_html=True)
    def _reset_slicers():
        st.session_state["slicer_ocean"] = "All"
        st.session_state["slicer_income"] = "All"
        st.session_state["slicer_age"] = "All"
        st.session_state["slicer_value_range"] = (value_min, value_max)
    st.button("Reset", width="stretch", help="Reset all global slicers", on_click=_reset_slicers)
st.caption(f"{len(df):,} census block-group records · source: {DATA_PATH.name if DATA_PATH else 'dataset not found'}")

filtered = get_filtered_data(df, ocean, income, age, value_range)
if filtered.empty:
    st.warning("No records match these slicers. Widen the filters to continue.")
    st.stop()

# Build a bounded sample only on pages that render point-heavy plots.
# KPIs and all summary statistics continue to use the complete filtered dataset.
sample = None
if page in {"Executive Overview", "Geographic Analysis", "Feature Insights"}:
    sample = filtered.sample(min(1200, len(filtered)), random_state=42) if len(filtered) > 2500 else filtered

avg_value = filtered["median_house_value"].mean()
median_value = filtered["median_house_value"].median()
avg_income = filtered["median_income"].mean()
avg_age = filtered["housing_median_age"].mean()
cap_share = (filtered["median_house_value"] >= 500001).mean() * 100

# ---------- Page 1: Executive Overview ----------
if page == "Executive Overview":
    make_hero("California real estate insights", "California Housing Market",
              "Market overview · key trends · value drivers · spatial intelligence", 1)
    section("Market snapshot", f"{len(filtered):,} records in current selection")
    cols = st.columns(5)
    with cols[0]: kpi("Block groups", num(len(filtered)), "Census geography records")
    with cols[1]: kpi("Average median value", money(avg_value), "Block-group median · USD")
    with cols[2]: kpi("Median household income", median_income_label(avg_income), "Source unit × $10,000")
    with cols[3]: kpi("Average housing age", f"{avg_age:.1f} yrs", "Median age of housing stock")
    with cols[4]: kpi("At source value cap", f"{cap_share:.1f}%", "Records at $500,001 ceiling")

    section("Market composition", "Interactive visuals respond to all global slicers")
    c1, c2, c3 = st.columns(3, gap="medium")
    ocean_colors = {
        "INLAND": "#A9793F",
        "NEAR BAY": "#527C78",
        "<1H OCEAN": "#6D8EAA",
        "NEAR OCEAN": "#C47D68",
        "ISLAND": "#8C7FA3",
    }
    legend_items = [(k, ocean_colors[k]) for k in ["INLAND", "NEAR BAY", "<1H OCEAN", "NEAR OCEAN", "ISLAND"]
                    if k in set(filtered["ocean_proximity"].astype(str))]

    with c1:
        with st.container(border=True):
            panel_header("Records by ocean proximity", "Share of census block groups", "MIX")
            g = filtered.groupby("ocean_proximity", observed=False).size().reset_index(name="records")
            fig = px.pie(
                g, names="ocean_proximity", values="records", hole=.66,
                color="ocean_proximity", color_discrete_map=ocean_colors,
                category_orders={"ocean_proximity": ["INLAND", "NEAR BAY", "<1H OCEAN", "NEAR OCEAN", "ISLAND"]}
            )
            fig.update_traces(
                textposition="inside", textinfo="percent",
                marker=dict(line=dict(color=WHITE, width=2)),
                showlegend=False, sort=False
            )
            plot_theme(fig, 320, False)
            fig.update_layout(margin=dict(l=8, r=8, t=8, b=8), showlegend=False)
            st.plotly_chart(fig, width="stretch",
                            config={"displayModeBar": False, "responsive": True, "scrollZoom": False})
            render_compact_legend(legend_items, columns=2)

    with c2:
        with st.container(border=True):
            panel_header("Average value by ocean", "Average block-group median · USD", "VALUE")
            g = filtered.groupby("ocean_proximity", observed=False)["median_house_value"].mean().sort_values().reset_index()
            fig = px.bar(
                g, x="median_house_value", y="ocean_proximity", orientation="h",
                color="ocean_proximity", color_discrete_map=ocean_colors,
                category_orders={"ocean_proximity": ["INLAND", "<1H OCEAN", "NEAR OCEAN", "NEAR BAY", "ISLAND"]}
            )
            fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="USD")
            fig.update_xaxes(tickprefix="$", tickformat="~s")
            plot_theme(fig, 320, False)
            fig.update_layout(margin=dict(l=58, r=12, t=8, b=42))
            st.plotly_chart(fig, width="stretch",
                            config={"displayModeBar": False, "responsive": True, "scrollZoom": False})
            st.markdown('<div class="chart-equalizer"></div>', unsafe_allow_html=True)

    with c3:
        with st.container(border=True):
            panel_header("Income vs house value", "Each point represents a block group", "RELATIONSHIP")
            plot_sample = sample
            fig = px.scatter(
                plot_sample, x="median_income", y="median_house_value",
                color="ocean_proximity", opacity=.56,
                color_discrete_map=ocean_colors,
                category_orders={"ocean_proximity": ["INLAND", "NEAR BAY", "<1H OCEAN", "NEAR OCEAN", "ISLAND"]},
                hover_data=["housing_median_age", "population", "households"]
            )
            fig.update_traces(marker=dict(size=5, line=dict(width=0)))
            fig.update_xaxes(title="Median income · $10,000 units", title_standoff=10, tickfont=dict(size=9))
            fig.update_yaxes(title="Median value · USD", tickprefix="$", tickformat="~s",
                             title_standoff=8, tickfont=dict(size=9))
            plot_theme(fig, 320, False)
            fig.update_layout(margin=dict(l=58, r=12, t=8, b=52), showlegend=False)
            st.plotly_chart(fig, width="stretch",
                            config={"displayModeBar": False, "responsive": True, "scrollZoom": False})
            render_compact_legend(legend_items, columns=2)

    c4,c5=st.columns(2)
    with c4:
        with st.container(border=True):
            panel_header("House value distribution", "Frequency across median value bands", "DISTRIBUTION")
            fig=px.histogram(filtered,x="median_house_value",nbins=28,
                             color_discrete_sequence=[GOLD])
            fig.update_xaxes(title="Median house value",tickprefix="$",tickformat="~s")
            fig.update_yaxes(title="Block groups")
            plot_theme(fig,270,False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    with c5:
        with st.container(border=True):
            panel_header("Executive reading", "What the selected data says")
            top_ocean=filtered.groupby("ocean_proximity")["median_house_value"].mean().sort_values(ascending=False)
            top_income=filtered.groupby("income_group_display")["median_house_value"].mean().sort_values(ascending=False)
            st.markdown(
                f'<div class="insight-box">The selected records show an average block-group median value of '
                f'<b>{money(avg_value)}</b>. The highest average ocean-proximity segment is '
                f'<b>{top_ocean.index[0]}</b> ({money(top_ocean.iloc[0])}). '
                f'The highest average income tier is <b>{top_income.index[0]}</b> '
                f'({money(top_income.iloc[0])}). These are descriptive comparisons, not causal effects.</div>',
                unsafe_allow_html=True
            )
            st.markdown("<br>",unsafe_allow_html=True)
            st.caption("Reading note")
            st.write("Each observation represents a California census block group. Median house value is not an individual home transaction price. Median income is recorded in units of $10,000.")
    section("Ocean segment summary", "Live comparison · sorted by average median value")
    summary=filtered.groupby("ocean_proximity").agg(
        Block_groups=("median_house_value","size"),
        Share=("median_house_value",lambda x:len(x)/len(filtered)*100),
        Average_value=("median_house_value","mean"),
        Median_value=("median_house_value","median")
    ).sort_values("Average_value",ascending=False).reset_index()
    summary["Share"]=summary["Share"].map(lambda x:f"{x:.1f}%")
    summary["Average_value"]=summary["Average_value"].map(money)
    summary["Median_value"]=summary["Median_value"].map(money)
    st.dataframe(summary.rename(columns={"ocean_proximity":"Ocean segment"}),hide_index=True,width="stretch")

# ---------- Page 2: Geographic Analysis ----------
elif page == "Geographic Analysis":
    make_hero("Location patterns · regional comparison", "Geographic Analysis",
              "Explore the spatial distribution of housing values across California", 2)
    coastal=filtered[filtered["ocean_proximity"].astype(str).str.contains("NEAR|<1H",regex=True)]
    inland=filtered[filtered["ocean_proximity"].astype(str)=="INLAND"]
    uplift=((coastal["median_house_value"].mean()/inland["median_house_value"].mean())-1)*100 if len(coastal) and len(inland) and inland["median_house_value"].mean() else np.nan
    highest=filtered.groupby("ocean_proximity")["median_house_value"].mean().idxmax()
    lowest=filtered.groupby("ocean_proximity")["median_house_value"].mean().idxmin()
    section("Regional indicators", "Calculated from current selection")
    cols=st.columns(4)
    with cols[0]: kpi("Ocean categories",str(filtered["ocean_proximity"].nunique()),"Visible in selected records")
    with cols[1]: kpi("Highest avg. value",money(filtered.groupby("ocean_proximity")["median_house_value"].mean().max()),highest)
    with cols[2]: kpi("Lowest avg. value",money(filtered.groupby("ocean_proximity")["median_house_value"].mean().min()),lowest)
    with cols[3]: kpi("Coastal vs inland",f"{uplift:+.1f}%" if pd.notna(uplift) else "N/A","Descriptive average-value difference")
    section("California spatial view","Longitude / latitude · point color represents block-group median value")
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            panel_header("California housing value plot","Observed census-block-group coordinates · sampled for responsiveness","SPATIAL")
            fig=px.scatter_map(sample,lat="latitude",lon="longitude",color="median_house_value",
                                  color_continuous_scale=["#D8C9AA","#B99158","#20384B"],
                                  size_max=7,zoom=4,opacity=.58,
                                  hover_data={"latitude":":.3f","longitude":":.3f","median_house_value":":$,.0f","median_income":":.2f","ocean_proximity":True})
            fig.update_layout(map=dict(style="carto-positron",center={"lat":37.2,"lon":-119.7},zoom=4),
                              margin=dict(l=0,r=0,t=0,b=0),height=430,
                              coloraxis_colorbar=dict(title="Median<br>value",tickprefix="$",tickformat="~s"))
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    with right:
        with st.container(border=True):
            panel_header("Average value by ocean proximity","Compare location categories","LOCATION")
            g=filtered.groupby("ocean_proximity")["median_house_value"].mean().sort_values().reset_index()
            fig=px.bar(g,x="median_house_value",y="ocean_proximity",orientation="h",
                       color="median_house_value",color_continuous_scale=["#D8C9AA",GOLD])
            fig.update_layout(coloraxis_showscale=False,yaxis_title="",xaxis_title="USD")
            fig.update_xaxes(tickprefix="$",tickformat="~s")
            plot_theme(fig,390,False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            panel_header("House value by latitude","Observed records and linear trend","LATITUDE")
            fig=px.scatter(sample,x="latitude",y="median_house_value",color="ocean_proximity",
                           opacity=.35,color_discrete_sequence=PALETTE)
            z=np.polyfit(filtered["latitude"],filtered["median_house_value"],1) if len(filtered)>1 else [0,avg_value]
            xline=np.linspace(filtered["latitude"].min(),filtered["latitude"].max(),80)
            fig.add_trace(go.Scatter(x=xline,y=np.polyval(z,xline),mode="lines",name="OLS trend",line=dict(color=NAVY,width=2)))
            fig.update_yaxes(title="Median value",tickprefix="$",tickformat="~s")
            fig.update_xaxes(title="Latitude")
            plot_theme(fig,300)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    with c2:
        with st.container(border=True):
            panel_header("Population per household by latitude","Analytical latitude bands · not official regions","PEOPLE / HH")
            tmp=filtered.copy()
            tmp["latitude_zone"]=pd.cut(tmp["latitude"],bins=6,duplicates="drop")
            col="population_per_household" if "population_per_household" in tmp else None
            if col:
                g=tmp.groupby("latitude_zone",observed=True)[col].mean().reset_index()
                g["latitude_zone"]=g["latitude_zone"].astype(str)
                fig=px.line(g,x="latitude_zone",y=col,markers=True,color_discrete_sequence=[GOLD])
                fig.update_xaxes(title="Latitude zone",tickangle=-20)
                fig.update_yaxes(title="People per household")
                plot_theme(fig,300,False)
                st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
            else: chart_empty("Population-per-household feature is not available.")
    section("Regional segment summary","Sorted by average value")
    g=filtered.groupby("ocean_proximity").agg(records=("median_house_value","size"),
        share=("median_house_value",lambda x:len(x)/len(filtered)*100),
        avg_value=("median_house_value","mean"),median_value=("median_house_value","median")).reset_index()
    g["share"]=g["share"].map(lambda x:f"{x:.1f}%")
    g["avg_value"]=g["avg_value"].map(money);g["median_value"]=g["median_value"].map(money)
    st.dataframe(g.rename(columns={"ocean_proximity":"Ocean segment","records":"Block groups","share":"Share","avg_value":"Average median value","median_value":"Median value"}),hide_index=True,width="stretch")

# ---------- Page 3: Feature Insights ----------
elif page == "Feature Insights":
    make_hero("Feature drivers · household composition", "Feature Insights",
              "Understand how income, household structure and housing age relate to value", 3)
    rooms_col="rooms_per_household" if "rooms_per_household" in filtered else None
    bedroom_col="bedrooms_per_room" if "bedrooms_per_room" in filtered else None
    pop_col="population_per_household" if "population_per_household" in filtered else None
    corr=filtered["median_income"].corr(filtered["median_house_value"]) if len(filtered)>1 else np.nan
    section("Feature snapshot","Current filter context")
    cols=st.columns(4)
    with cols[0]: kpi("Filtered block groups",num(len(filtered)),"Selected census records")
    with cols[1]: kpi("Avg. rooms / household",f"{filtered[rooms_col].mean():.2f}" if rooms_col else "N/A","Rooms divided by households")
    with cols[2]: kpi("Avg. bedrooms / room",f"{filtered[bedroom_col].mean():.3f}" if bedroom_col else "N/A","Bedroom share of total rooms")
    with cols[3]: kpi("Income–value correlation",f"{corr:.2f}" if pd.notna(corr) else "N/A","Pearson correlation · descriptive")
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            panel_header("Rooms per household vs house value","Each point is one census block group","HOUSEHOLD SIZE")
            if rooms_col:
                fig=px.scatter(sample,x=rooms_col,y="median_house_value",color="income_group_display",
                               opacity=.45,color_discrete_sequence=PALETTE)
                fig.update_yaxes(title="Median house value",tickprefix="$",tickformat="~s")
                fig.update_xaxes(title="Rooms per household")
                plot_theme(fig,330)
                st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
            else: chart_empty()
    with c2:
        with st.container(border=True):
            panel_header("Bedrooms per room vs house value","Bedroom-to-room ratio","ROOM MIX")
            if bedroom_col:
                fig=px.scatter(sample,x=bedroom_col,y="median_house_value",color="ocean_proximity",
                               opacity=.4,color_discrete_sequence=PALETTE)
                fig.update_yaxes(title="Median house value",tickprefix="$",tickformat="~s")
                fig.update_xaxes(title="Bedrooms per room")
                plot_theme(fig,330)
                st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
            else: chart_empty()
    c3,c4=st.columns(2)
    with c3:
        with st.container(border=True):
            panel_header("Average value by housing age","Comparison across housing-age bands","HOUSING AGE")
            g=filtered.groupby("housing_age_group",observed=False)["median_house_value"].mean().dropna().reset_index()
            g["housing_age_group"]=g["housing_age_group"].astype(str)
            fig=px.bar(g,x="housing_age_group",y="median_house_value",color="housing_age_group",
                       color_discrete_sequence=["#A9793F","#527C78","#6D8EAA","#C47D68","#8C7FA3"])
            fig.update_xaxes(title="Housing age group",tickangle=-15)
            fig.update_yaxes(title="Average median value",tickprefix="$",tickformat="~s")
            plot_theme(fig,300,False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    with c4:
        with st.container(border=True):
            panel_header("Average value by income segment","Income tiers based on median household income","INCOME TIER")
            g=filtered.groupby("income_group_display")["median_house_value"].mean().reset_index()
            order=["Very Low","Low","Medium","High","Very High"]
            g["_order"]=g["income_group_display"].apply(lambda x:order.index(x) if x in order else 99)
            g=g.sort_values("_order")
            fig=px.bar(g,x="income_group_display",y="median_house_value",color="income_group_display",
                       color_discrete_sequence=["#A9793F","#527C78","#6D8EAA","#C47D68","#8C7FA3"])
            fig.update_xaxes(title="Income segment")
            fig.update_yaxes(title="Average median value",tickprefix="$",tickformat="~s")
            plot_theme(fig,300,False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    section("Feature correlation matrix","Pearson correlation across selected numeric variables")
    numeric_candidates=["median_house_value","median_income","housing_median_age","total_rooms","total_bedrooms",
                        "population","households","rooms_per_household","bedrooms_per_room","population_per_household"]
    numeric=[c for c in numeric_candidates if c in filtered.columns and filtered[c].nunique()>1]
    corr_matrix=filtered[numeric].corr()
    fig=px.imshow(corr_matrix,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale=["#C98675","#F8F5EF","#477B79"],aspect="auto")
    fig.update_layout(height=430,margin=dict(l=8,r=8,t=20,b=8),font=dict(size=10))
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    st.markdown('<div class="insight-box">Correlation describes linear association in the selected records. It does not establish causation, and the income feature is measured in $10,000 units.</div>',unsafe_allow_html=True)

# ---------- Page 4: Price & Value Analysis ----------
elif page == "Price & Value Analysis":
    make_hero("California housing · value distribution", "Price & Value Analysis",
              "Explore the shape, spread and composition of block-group median values", 4)
    q1=filtered["median_house_value"].quantile(.25)
    q3=filtered["median_house_value"].quantile(.75)
    section("Value indicators","Calculated from current selection")
    cols=st.columns(4)
    with cols[0]: kpi("Average median value",money(avg_value),"Mean across selected block groups")
    with cols[1]: kpi("Median block-group value",money(median_value),"50th percentile")
    with cols[2]: kpi("Interquartile range",money(q3-q1),"75th percentile less 25th percentile")
    with cols[3]: kpi("At $500,001 cap",f"{cap_share:.1f}%","Share at source dataset ceiling")
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            panel_header("Median house value distribution","Block-group median values in $25K intervals","DISTRIBUTION")
            fig=px.histogram(filtered,x="median_house_value",nbins=max(10,min(45,int((value_range[1]-value_range[0])/25000))),
                             color="ocean_proximity",color_discrete_map={
                                 "INLAND":"#A9793F","NEAR BAY":"#527C78","<1H OCEAN":"#6D8EAA",
                                 "NEAR OCEAN":"#C47D68","ISLAND":"#8C7FA3"})
            fig.update_xaxes(title="Median house value",tickprefix="$",tickformat="~s")
            fig.update_yaxes(title="Number of block groups")
            plot_theme(fig,340,False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    with c2:
        with st.container(border=True):
            panel_header("Value bands composition","Calculated from displayed thresholds","VALUE MIX")
            bins=[0,100000,200000,300000,400000,np.inf]
            labels=["Under $100K","$100K–$200K","$200K–$300K","$300K–$400K","$400K+"]
            band=pd.cut(filtered["median_house_value"],bins=bins,labels=labels,right=False)
            g=band.value_counts(sort=False).rename_axis("Value band").reset_index(name="Records")
            fig=px.pie(g,names="Value band",values="Records",hole=.62,color_discrete_sequence=PALETTE)
            fig.update_traces(textposition="inside",textinfo="percent")
            plot_theme(fig,340)
            fig.update_layout(legend=dict(orientation="h",y=-.14,x=0,font=dict(size=8)))
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    c3,c4=st.columns(2)
    with c3:
        with st.container(border=True):
            panel_header("Value by income segment","25th percentile, median and 75th percentile","INCOME SEGMENT")
            order=["Very Low","Low","Medium","High","Very High"]
            g=filtered.groupby("income_group_display")["median_house_value"].agg(q25=lambda x:x.quantile(.25),median="median",q75=lambda x:x.quantile(.75)).reset_index()
            g["_order"]=g["income_group_display"].apply(lambda x:order.index(x) if x in order else 99)
            g=g.sort_values("_order")
            fig=go.Figure()
            for col,color,label in [("q25",BLUE,"25th percentile"),("median",GOLD,"Median"),("q75",TEAL,"75th percentile")]:
                fig.add_trace(go.Scatter(x=g["income_group_display"],y=g[col],mode="lines+markers",name=label,line=dict(color=color,width=2)))
            fig.update_yaxes(title="Median house value",tickprefix="$",tickformat="~s")
            fig.update_xaxes(title="Income segment")
            plot_theme(fig,310)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    with c4:
        with st.container(border=True):
            panel_header("Average value by ocean proximity","Average block-group median value","LOCATION")
            g=filtered.groupby("ocean_proximity")["median_house_value"].mean().sort_values().reset_index()
            fig=px.bar(g,x="ocean_proximity",y="median_house_value",color="median_house_value",
                       color_continuous_scale=["#D8C9AA",GOLD])
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(title="Ocean proximity",tickangle=-15)
            fig.update_yaxes(title="Average value",tickprefix="$",tickformat="~s")
            plot_theme(fig,310,False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False,"responsive":True,"scrollZoom":False})
    section("Value takeaways","Descriptive statistics, not transaction-price estimates")
    st.markdown(
        f'<div class="insight-box">The selected sample has a median block-group value of <b>{money(median_value)}</b> '
        f'and an interquartile range of <b>{money(q3-q1)}</b>. '
        f'<b>{cap_share:.1f}%</b> of records are at the $500,001 source cap. '
        'Values at the cap are right-censored in the source dataset; their underlying values may be higher.</div>',
        unsafe_allow_html=True
    )

# ---------- Page 5: Model & Forecasting — descriptive trend diagnostics ----------
elif page == "Model & Forecasting":
    make_hero("Trend analysis · relationship diagnostics", "Model & Forecasting",
              "Observed income-to-value trend, fitted reference line and model diagnostics", 5)

    st.markdown(
        '<div class="insight-box"><b>Interpretation:</b> This page fits a simple linear trend to the currently filtered, '
        'cross-sectional census block-group records. It is a descriptive relationship line, not a time-series forecast '
        'or a prediction of future property prices. The source contains no observation dates.</div>',
        unsafe_allow_html=True
    )

    model_data = filtered[["median_income", "median_house_value", "ocean_proximity"]].dropna().copy()
    model_data = model_data[
        np.isfinite(model_data["median_income"]) &
        np.isfinite(model_data["median_house_value"])
    ]

    if len(model_data) >= 3 and model_data["median_income"].nunique() >= 2:
        # Fit a simple OLS line on the selected observations; do not extrapolate beyond observed income.
        x = model_data["median_income"].to_numpy(dtype=float)
        y = model_data["median_house_value"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        residuals = y - fitted
        ss_total = float(np.sum((y - y.mean()) ** 2))
        ss_resid = float(np.sum(residuals ** 2))
        r_squared = 1 - ss_resid / ss_total if ss_total > 0 else np.nan
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        correlation = float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else np.nan

        section("Selected-sample trend indicators", "Calculated from the current global slicers")
        metric_cols = st.columns(4)
        with metric_cols[0]: kpi("Records used", num(len(model_data)), "Filtered block groups")
        with metric_cols[1]: kpi("Linear fit R²", f"{r_squared:.3f}" if pd.notna(r_squared) else "N/A", "In-sample descriptive fit")
        with metric_cols[2]: kpi("RMSE", money(rmse), "In-sample residual scale")
        with metric_cols[3]: kpi("Income / value correlation", f"{correlation:.3f}" if pd.notna(correlation) else "N/A", "Pearson correlation")

        chart_left, chart_right = st.columns(2)
        with chart_left:
            with st.container(border=True):
                panel_header("Observed values with fitted trend", "Colour indicates ocean proximity · line is fitted only within observed income range", "OLS TREND")
                ocean_color_map = {
                    "INLAND": "#A9793F", "NEAR BAY": "#527C78",
                    "<1H OCEAN": "#6D8EAA", "NEAR OCEAN": "#C47D68",
                    "ISLAND": "#8C7FA3",
                }
                plot_sample = model_data.sample(min(1500, len(model_data)), random_state=42) if len(model_data) > 3500 else model_data
                trend_fig = px.scatter(
                    plot_sample, x="median_income", y="median_house_value",
                    color="ocean_proximity", opacity=.48,
                    color_discrete_map=ocean_color_map,
                    hover_data=["ocean_proximity"]
                )
                trend_x = np.linspace(float(x.min()), float(x.max()), 120)
                trend_fig.add_trace(go.Scatter(
                    x=trend_x, y=slope * trend_x + intercept,
                    mode="lines", name="Linear trend",
                    line=dict(color="#172F43", width=3)
                ))
                trend_fig.update_xaxes(title="Median household income · $10,000 units", title_standoff=12)
                trend_fig.update_yaxes(title="Median house value · USD", tickprefix="$", tickformat="~s")
                trend_fig.update_traces(selector=dict(type="scatter"), marker=dict(size=5, line=dict(width=0)))
                trend_fig.update_traces(selector=dict(name="Linear trend"),
                                        line=dict(color="#172F43", width=3))
                plot_theme(trend_fig, 380, False)
                trend_fig.update_layout(margin=dict(l=60, r=16, t=22, b=52), showlegend=False)
                st.plotly_chart(trend_fig, width="stretch",
                                config={"displayModeBar": False, "responsive": True, "scrollZoom": False})
                render_compact_legend(
                    [(k, ocean_color_map.get(k, "#777777")) for k in ["INLAND","NEAR BAY","<1H OCEAN","NEAR OCEAN","ISLAND"]]
                    + [("Linear trend", "#172F43")], columns=3
                )

        with chart_right:
            with st.container(border=True):
                panel_header("Income-band observed trend", "Median value by income decile · no future extrapolation", "DECILE TREND")
                deciles = pd.qcut(model_data["median_income"], q=10, duplicates="drop")
                decile_view = model_data.assign(income_band=deciles).groupby("income_band", observed=True).agg(
                    median_income=("median_income", "median"),
                    median_value=("median_house_value", "median"),
                    lower_quartile=("median_house_value", lambda v: v.quantile(.25)),
                    upper_quartile=("median_house_value", lambda v: v.quantile(.75)),
                    records=("median_house_value", "size")
                ).reset_index(drop=True)
                band_fig = go.Figure()
                band_fig.add_trace(go.Scatter(
                    x=decile_view["median_income"], y=decile_view["upper_quartile"],
                    mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"
                ))
                band_fig.add_trace(go.Scatter(
                    x=decile_view["median_income"], y=decile_view["lower_quartile"],
                    mode="lines", fill="tonexty", fillcolor="rgba(82,124,120,.16)",
                    line=dict(width=0), name="25th–75th percentile"
                ))
                band_fig.add_trace(go.Scatter(
                    x=decile_view["median_income"], y=decile_view["median_value"],
                    mode="lines+markers", name="Observed median",
                    line=dict(color="#A9793F", width=3),
                    marker=dict(size=8, color="#A9793F")
                ))
                band_fig.update_xaxes(title="Median income · $10,000 units")
                band_fig.update_yaxes(title="Median house value · USD", tickprefix="$", tickformat="~s")
                plot_theme(band_fig, 430, True)
                band_fig.update_layout(margin=dict(l=55, r=18, t=35, b=105))
                st.plotly_chart(band_fig, width="stretch",
                                config={"displayModeBar": False, "responsive": True, "scrollZoom": False})

        section("Residual diagnostics", "Observed value minus fitted linear trend")
        residual_left, residual_right = st.columns(2)
        with residual_left:
            with st.container(border=True):
                panel_header("Residual distribution", "Check the spread of deviations around the fitted line", "RESIDUALS")
                residual_fig = px.histogram(
                    x=residuals, nbins=35,
                    labels={"x": "Residual · USD", "count": "Block groups"},
                    color_discrete_sequence=["#527C78"]
                )
                residual_fig.add_vline(x=0, line_dash="dash", line_color="#A9793F", line_width=2)
                residual_fig.update_xaxes(title="Residual · USD", tickprefix="$", tickformat="~s")
                residual_fig.update_yaxes(title="Block groups")
                plot_theme(residual_fig, 330, False)
                st.plotly_chart(residual_fig, width="stretch",
                                config={"displayModeBar": False, "responsive": True, "scrollZoom": False})
        with residual_right:
            with st.container(border=True):
                panel_header("Residuals against fitted values", "A visual check for changing error spread", "FIT CHECK")
                residual_fig2 = px.scatter(
                    x=fitted, y=residuals,
                    labels={"x": "Fitted median value · USD", "y": "Residual · USD"},
                    color=np.abs(residuals), color_continuous_scale=["#D8C9AA", "#A9793F", "#20384B"],
                    opacity=.5
                )
                residual_fig2.add_hline(y=0, line_dash="dash", line_color="#A9793F", line_width=2)
                residual_fig2.update_xaxes(title="Fitted median value · USD", tickprefix="$", tickformat="~s")
                residual_fig2.update_yaxes(title="Residual · USD", tickprefix="$", tickformat="~s")
                residual_fig2.update_layout(coloraxis_colorbar=dict(title="Absolute<br>residual", tickprefix="$", tickformat="~s"))
                plot_theme(residual_fig2, 330, False)
                st.plotly_chart(residual_fig2, width="stretch",
                                config={"displayModeBar": False, "responsive": True, "scrollZoom": False})

        st.markdown(
            f'<div class="insight-box">Fitted relationship: <b>value = {slope:,.0f} × income + {intercept:,.0f}</b>, '
            f'where income is measured in $10,000 units. The fitted R² is <b>{r_squared:.3f}</b>. '
            'This is an in-sample descriptive fit and should not be interpreted as causal evidence or a future price forecast. '
            'The target is a census block-group median and is capped at $500,001.</div>',
            unsafe_allow_html=True
        )
    else:
        chart_empty("At least three records with two or more distinct income values are required for a trend fit.")

    section("Dataset feature inventory", "Fields available to support future, separately validated modelling")
    feature_groups = {
        "Location": ["longitude", "latitude", "ocean_proximity"],
        "Housing stock": ["housing_median_age", "total_rooms", "total_bedrooms", "households"],
        "Population": ["population", "population_per_household"],
        "Income & value": ["median_income", "median_house_value", "income_segment"],
        "Derived household features": ["rooms_per_household", "bedrooms_per_room", "bedrooms_per_household",
                                       "households_per_room", "rooms_per_person", "bedrooms_per_person"],
        "Engineered transformations": ["income_x_rooms", "income_x_age", "latitude_squared", "longitude_squared",
                                       "latitude_longitude_interaction", "log_total_rooms", "log_total_bedrooms",
                                       "log_population", "log_households"],
    }
    cards = st.columns(3)
    for i, (title, features) in enumerate(feature_groups.items()):
        with cards[i % 3]:
            available = [f for f in features if f in df.columns]
            st.markdown(
                f'<div class="kpi-card" style="min-height:150px"><div class="kpi-label">{title}</div>'
                f'<div style="font:600 24px Playfair Display;color:{NAVY};margin:8px 0">{len(available)} fields</div>'
                f'<div style="font-size:10px;color:#77858A;line-height:1.7">{", ".join(available) or "Not available"}</div></div>',
                unsafe_allow_html=True
            )
    st.caption("This dashboard currently provides descriptive trend diagnostics only. A production forecasting model would require a validated target, leakage-safe train/test design, and independent out-of-sample evaluation.")

# ---------- Common data explorer + export ----------
with st.expander("Explore filtered records & export", expanded=False):
    st.caption(f"Showing {min(500,len(filtered)):,} of {len(filtered):,} filtered records.")
    st.dataframe(filtered.head(250),width="stretch",height=300)
    make_downloads(filtered)

with st.expander("Data quality profile", expanded=False):
    quality, duplicate_count = build_quality_profile(df)
    q1,q2,q3=st.columns(3)
    with q1: kpi("Rows",num(len(df)),"Loaded source records")
    with q2: kpi("Columns",num(df.shape[1]),"Available source fields")
    with q3: kpi("Exact duplicates",num(duplicate_count),"Full-row duplicates")
    st.dataframe(style_table(quality),hide_index=True,width="stretch")

st.markdown(
    '<div class="footer"><span>DATHEON · CALIFORNIA HOUSING MARKET INTELLIGENCE</span>'
    '<span>Source: California Housing dataset · descriptive analytics only</span></div>',
    unsafe_allow_html=True
)
