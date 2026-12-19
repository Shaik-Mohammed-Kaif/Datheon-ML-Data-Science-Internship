from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# DATHEON | Customer Intelligence
# Single-file Streamlit BI application.
# Reads a local project CSV automatically. No upload control.
# ============================================================

st.set_page_config(
    page_title="DATHEON | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Local data source ----------
# Preferred clean file. Keep your cleaned CSV here:
# 01_Dataset/processed/clean_customer_churn.csv
# If it does not exist, the original IBM Telco CSV is used.
APP_DIR = Path(__file__).resolve().parent

# Find the actual project root from the script's location. This supports both:
#   project/06_Streamlit_Applications/DATHEON_Analytics.py
#   project/06_Streamlit_Applications/Analytics_Dashboard/DATHEON_Analytics.py
PROJECT_DIR = next(
    (parent for parent in APP_DIR.parents if (parent / "01_Dataset").is_dir()),
    APP_DIR.parent,
)

DATA_CANDIDATES = [
    Path(os.getenv("DATHEON_DATA_PATH")).expanduser() if os.getenv("DATHEON_DATA_PATH") else None,
    PROJECT_DIR / "01_Dataset" / "processed" / "cleaned_data.csv",
    PROJECT_DIR / "01_Dataset" / "processed" / "clean_customer_churn.csv",
    PROJECT_DIR / "01_Dataset" / "processed" / "telco_customer_churn_cleaned.csv",
    PROJECT_DIR / "01_Dataset" / "processed" / "telco_customer_churn.csv",
    PROJECT_DIR / "01_Dataset" / "Telco-Customer-Churn.csv",
    PROJECT_DIR / "01_Dataset" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    PROJECT_DIR / "01_Dataset" / "raw" / "Telco-Customer-Churn.csv",
    PROJECT_DIR / "01_Dataset" / "processed" / "ml_feature_engineered.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p is not None and p.is_file()), None)

# ---------- Three-mode theme control ----------
THEMES = ["Ivory", "Dark", "Cream"]
st.session_state.setdefault("datheon_theme", "Ivory")
def cycle_theme():
    current = st.session_state.get("datheon_theme", "Ivory")
    st.session_state["datheon_theme"] = THEMES[(THEMES.index(current) + 1) % len(THEMES)]

THEME = st.session_state["datheon_theme"]

# ---------- Luxury visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{
 --canvas:#f3f0e9;--paper:#fbfaf6;--paper2:#f7f5ef;--ink:#202b27;
 --muted:#7e8981;--line:#e2dfd5;--forest:#24483d;--forest2:#315e50;
 --sage:#8da99a;--gold:#b39a68;--rose:#b87970;--blue:#8B9A69;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:var(--canvas)}
[data-testid="stHeader"]{background:rgba(243,240,233,.92)}
[data-testid="stMainBlockContainer"]{max-width:1720px;width:100%;padding:1.1rem clamp(.8rem,2.1vw,2.1rem) 2.3rem;overflow-x:hidden}
h1,h2,h3{font-family:'Manrope',sans-serif!important;letter-spacing:-.04em;color:var(--ink)}
h1{font-size:1.65rem!important} h2{font-size:1.15rem!important}
.dh-top{display:flex;align-items:center;gap:14px;padding:5px 0 17px;border-bottom:1px solid var(--line)}
.dh-mark{height:43px;width:43px;border-radius:13px;background:var(--forest);color:#f5f1e7;
 display:flex;align-items:center;justify-content:center;font:800 23px Manrope;box-shadow:0 7px 18px #24483d20}
.dh-word{font:800 1.38rem Manrope;letter-spacing:.17em;color:var(--forest)}
.dh-kicker{font-size:.61rem;letter-spacing:.19em;color:var(--muted);margin-top:2px}
.dh-topright{margin-left:auto;text-align:right;color:var(--muted);font-size:.68rem;letter-spacing:.08em}
.dh-live{color:var(--forest);font-weight:700}
.dh-hero{padding:24px 0 16px}
.dh-eyebrow{font-size:.65rem;letter-spacing:.2em;color:var(--gold);font-weight:700}
.dh-title{font:750 1.9rem Manrope;letter-spacing:-.06em;color:var(--ink);margin-top:5px}
.dh-sub{color:var(--muted);font-size:.82rem;margin-top:4px}
.dh-rule{height:1px;background:var(--line);margin:12px 0 17px}
.dh-kpi{background:var(--paper);border:1.5px solid var(--line);border-radius:15px;padding:15px 17px;min-height:150px;
 box-shadow:0 7px 20px rgba(44,55,48,.055);position:relative;overflow:hidden}
.dh-kpi-premium:before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--kpi-accent)}
.dh-kpi-top{display:flex;align-items:center;gap:9px}
.dh-kpi-icon{width:27px;height:27px;display:grid;place-items:center;border-radius:8px;background:color-mix(in srgb,var(--kpi-accent) 13%,transparent);color:var(--kpi-accent);font-size:17px;font-weight:800}
.dh-kpi-value{font:800 1.8rem Manrope;color:var(--kpi-accent);margin-top:12px;letter-spacing:-.05em;line-height:1.1}
.dh-kpi-note{font-size:.7rem;color:var(--muted);margin-top:6px}
.dh-kpi-bottom{display:flex;align-items:end;justify-content:space-between;margin-top:14px;gap:8px}
.dh-kpi-spark{height:37px;display:flex;align-items:end;gap:5px;flex:1}
.dh-kpi-spark span{display:block;flex:1;min-width:5px;border-radius:4px 4px 1px 1px}
.dh-kpi-foot{font-size:.52rem;letter-spacing:.13em;color:var(--muted);white-space:nowrap}
.dh-panel{border:1.5px solid var(--line);border-radius:15px}
div[data-testid="stPlotlyChart"]{background:var(--paper);border:1.5px solid var(--line);border-radius:15px;padding:6px;max-width:100%;overflow:hidden;box-shadow:0 6px 18px rgba(40,55,46,.035)}
.dh-kpi-label{font-size:.66rem;letter-spacing:.105em;color:var(--muted);font-weight:700}
.dh-kpi-value{font:800 1.8rem Manrope;color:var(--kpi-accent,var(--forest))!important;margin-top:12px;letter-spacing:-.05em;line-height:1.1}
.dh-kpi-note{font-size:.66rem;color:#929990;margin-top:4px}
.dh-section{display:flex;align-items:center;gap:10px;margin:22px 0 10px;color:var(--forest);
 font:750 .79rem Manrope;letter-spacing:.12em}
.dh-section:after{content:'';height:1px;background:var(--line);flex:1}
.dh-panel{background:var(--paper);border:1px solid var(--line);border-radius:13px;padding:9px 10px 4px}
.dh-insight{background:#e9eee8;border:1px solid #d8e1d8;border-left:3px solid var(--forest2);
 border-radius:9px;padding:12px 14px;min-height:77px}
.dh-insight b{font:700 .75rem Manrope;color:var(--forest)}
.dh-insight p{font-size:.73rem;color:#5e6c63;line-height:1.45;margin:5px 0 0}
.dh-foot{border-top:1px solid var(--line);margin-top:28px;padding:13px 0;color:#9a9e94;
 font-size:.61rem;letter-spacing:.16em;text-align:center}
div[data-testid="stPlotlyChart"]{background:var(--paper);border:1px solid var(--line);border-radius:13px;padding:5px;max-width:100%;overflow:hidden}
[data-testid="stVerticalBlockBorderWrapper"]{border:1.5px solid var(--line)!important;border-radius:15px!important;background:var(--paper)}
[data-testid="stHorizontalBlock"]{min-width:0}
[data-testid="column"]{min-width:0}
div[data-testid="stMetric"]{background:var(--paper);border:1.5px solid var(--line);border-radius:14px;padding:12px}
[data-testid="stMetricLabel"]{color:var(--muted)!important}
[data-testid="stMetricValue"]{color:var(--forest)!important;font-family:Manrope!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px}
div[role="radiogroup"]{gap:7px;flex-wrap:wrap;padding:10px 0 12px;border-bottom:1px solid var(--line)}
div[role="radiogroup"] label{background:#ebe8df;border:1px solid #dedace;border-radius:9px;padding:7px 13px}
div[role="radiogroup"] label:has(input:checked){background:var(--forest);border-color:var(--forest);color:white}
div[role="radiogroup"] label p{font-size:.74rem;font-weight:650}
[data-testid="stExpander"]{background:var(--paper);border:1px solid var(--line);border-radius:10px}
.stButton button,.stDownloadButton button{background:var(--forest);color:#fff;border:0;border-radius:8px}
@media(max-width:850px){[data-testid="stMainBlockContainer"]{padding:1rem}.dh-title{font-size:1.5rem}}
</style>
""", unsafe_allow_html=True)

# Theme tokens are shared by Streamlit surfaces and Plotly charts.
_THEME_CSS = {
    "Ivory": """
      :root{--canvas:#f3f0e9;--paper:#fbfaf6;--paper2:#f7f5ef;--ink:#202b27;--muted:#7e8981;--line:#e2dfd5;--forest:#24483d;--forest2:#315e50;--sage:#8da99a;--gold:#b39a68;--rose:#b87970;--blue:#8B9A69;}
      .stApp{background:var(--canvas)!important;color:var(--ink)!important}
      [data-testid="stHeader"]{background:rgba(243,240,233,.94)!important}
    """,
    "Dark": """
      :root{--canvas:#101713;--paper:#18231d;--paper2:#202d25;--ink:#edf2eb;--muted:#a4b1a7;--line:#34443a;--forest:#a8c7b3;--forest2:#83aa93;--sage:#719782;--gold:#d0b77f;--rose:#d18c83;--blue:#8B9A69;}
      .stApp{background:var(--canvas)!important;color:var(--ink)!important}
      [data-testid="stHeader"]{background:rgba(16,23,19,.96)!important}
      [data-testid="stMainBlockContainer"]{color:var(--ink)!important}
      h1,h2,h3,p,label,[data-testid="stMarkdownContainer"]{color:var(--ink)}
      .dh-mark{background:#a8c7b3;color:#132018}
      .dh-word,.dh-section,.dh-kpi-value{color:#a8c7b3!important}
      .dh-insight{background:#22352a;border-color:#3c5946}
      .dh-insight b{color:#c1d8c7}.dh-insight p{color:#c0ccc2}
      div[role="radiogroup"] label{background:#202d25;border-color:#3a4a40;color:#e8eee8}
      div[role="radiogroup"] label:has(input:checked){background:#315e50;border-color:#83aa93;color:#fff}
      .stButton button,.stDownloadButton button{background:#315e50;color:#fff}
      [data-testid="stExpander"]{background:#18231d;border-color:#34443a}
    """,
    "Cream": """
      :root{--canvas:#fffdf8;--paper:#ffffff;--paper2:#f8f5ed;--ink:#28332d;--muted:#778078;--line:#e8e2d5;--forest:#294f41;--forest2:#3e6c59;--sage:#9bb5a5;--gold:#b59a62;--rose:#bd8076;--blue:#7f9fa5;}
      .stApp{background:var(--canvas)!important;color:var(--ink)!important}
      [data-testid="stHeader"]{background:rgba(255,253,248,.96)!important}
      .dh-mark{background:#294f41}
    """,
}
st.markdown(f"<style>{_THEME_CSS[THEME]}</style>", unsafe_allow_html=True)

st.markdown("""
<style>
/* DATHEON unified design system — applied to every page */\n/* Consistent chart rhythm on pages 2–4 */
[data-testid="stHorizontalBlock"]{align-items:stretch!important;gap:1.15rem!important}
[data-testid="column"]{min-width:0!important}
div[data-testid="stPlotlyChart"]{width:100%!important;min-width:0!important}
div[data-testid="stPlotlyChart"] .js-plotly-plot,
div[data-testid="stPlotlyChart"] .plot-container{width:100%!important}

:root{--dh-accent:#278B78;--dh-accent-soft:rgba(39,139,120,.10)}
.dh-hero{padding:26px 0 18px!important}
.dh-title{font-size:clamp(1.65rem,2.3vw,2.35rem)!important;line-height:1.14!important;letter-spacing:-.055em!important}
.dh-sub{max-width:900px;font-size:.86rem!important;line-height:1.55}
.dh-kpi{min-height:142px!important;padding:17px 18px!important;border-radius:17px!important;
 background:var(--paper)!important;border:1px solid var(--line)!important;
 box-shadow:0 8px 24px rgba(25,48,40,.055)!important}
.dh-kpi-premium{position:relative;overflow:hidden;animation:dh-card-in .55s ease both;
 transition:transform .24s ease,border-color .24s ease,box-shadow .24s ease}
.dh-kpi-premium:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--kpi-accent)}
.dh-kpi-premium:after{content:"";position:absolute;width:125px;height:125px;right:-58px;top:-66px;
 border-radius:50%;background:var(--kpi-accent);opacity:.055}
.dh-kpi-premium:hover{transform:translateY(-4px);border-color:var(--kpi-accent)!important;
 box-shadow:0 15px 32px color-mix(in srgb,var(--kpi-accent) 14%,transparent)!important}
.dh-kpi-top{display:flex;align-items:center;justify-content:space-between;gap:8px}
.dh-kpi-label{font-size:.64rem!important;letter-spacing:.12em!important;font-weight:800!important}
.dh-kpi-status{font-size:.48rem;letter-spacing:.12em;color:var(--muted);white-space:nowrap}
.dh-kpi-value{font-size:clamp(1.55rem,2vw,2.05rem)!important;margin-top:15px!important;
 color:var(--kpi-accent,var(--forest))!important}
.dh-kpi-note{font-size:.68rem!important;line-height:1.4;margin-top:5px!important}
.dh-kpi-track{height:3px;background:var(--line);border-radius:9px;margin-top:15px;overflow:hidden}
.dh-kpi-track span{display:block;width:58%;height:100%;border-radius:9px;opacity:.78}
.dh-section{margin:25px 0 12px!important;font-size:.68rem!important;letter-spacing:.16em!important}
div[data-testid="stPlotlyChart"]{background:var(--paper)!important;border:1px solid var(--line)!important;
 border-radius:17px!important;padding:8px!important;box-shadow:0 8px 24px rgba(25,48,40,.045)!important;
 transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease!important}
div[data-testid="stPlotlyChart"]:hover{transform:translateY(-2px);border-color:#80aa9b!important;
 box-shadow:0 13px 28px rgba(39,139,120,.10)!important}
[data-testid="stVerticalBlockBorderWrapper"]{border:1px solid var(--line)!important;border-radius:17px!important;
 background:var(--paper)!important;box-shadow:0 7px 20px rgba(25,48,40,.035)!important}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] p{line-height:1.45}
.dh-insight-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0 8px}
.dh-insight-card{background:var(--paper);border:1px solid var(--line);border-top:3px solid var(--insight-accent,#278B78);
 border-radius:13px;padding:14px 15px;min-height:112px;box-shadow:0 5px 16px rgba(25,48,40,.035)}
.dh-insight-card small{display:block;color:var(--muted);font-size:.55rem;letter-spacing:.13em;font-weight:800;margin-bottom:8px}
.dh-insight-card b{display:block;color:var(--ink);font:750 .86rem Manrope}
.dh-insight-card p{margin:6px 0 0;color:var(--muted);font-size:.7rem;line-height:1.48}
.dh-narrative{background:linear-gradient(110deg,var(--paper2),var(--paper));border:1px solid var(--line);
 border-left:4px solid var(--forest2);border-radius:12px;padding:14px 17px;margin:13px 0 6px}
.dh-narrative strong{display:block;font:750 .68rem Manrope;letter-spacing:.1em;color:var(--forest2);margin-bottom:5px}
.dh-narrative p{margin:0;color:var(--muted);font-size:.75rem;line-height:1.55}
div[role="radiogroup"]{gap:8px!important;border:0!important;padding:14px 0 13px!important}
div[role="radiogroup"] label{border-radius:999px!important;padding:8px 15px!important;
 background:var(--paper)!important;border:1px solid var(--line)!important;transition:all .2s ease}
div[role="radiogroup"] label:has(input:checked){background:var(--forest)!important;border-color:var(--forest)!important;
 box-shadow:0 5px 14px rgba(36,72,61,.18)}
div[role="radiogroup"] label:has(input:checked) p{color:#fff!important}
.stButton button,.stDownloadButton button{border-radius:999px!important;padding:.55rem 1rem!important;
 font-weight:700!important;transition:transform .2s ease,box-shadow .2s ease}
.stButton button:hover,.stDownloadButton button:hover{transform:translateY(-1px);box-shadow:0 7px 17px rgba(36,72,61,.18)}
[data-testid="stDataFrame"]{border:1px solid var(--line)!important;border-radius:13px!important;overflow:hidden}
.dh-foot{margin-top:34px!important;padding:16px 0!important}
@keyframes dh-card-in{from{opacity:0;transform:translateY(9px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:900px){.dh-insight-grid{grid-template-columns:1fr 1fr}}
@media(max-width:600px){.dh-insight-grid{grid-template-columns:1fr}.dh-kpi{min-height:125px!important}}
@media(prefers-reduced-motion:reduce){.dh-kpi-premium,div[data-testid="stPlotlyChart"]{animation:none!important;transition:none!important}}
</style>
""", unsafe_allow_html=True)


# ---------- Data loading / validation ----------
@st.cache_data(show_spinner="Preparing customer intelligence...")
def load_customer_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        key = c.replace(" ", "").lower()
        if key == "customerid": rename[c] = "customerID"
        elif key == "monthlycharges": rename[c] = "MonthlyCharges"
        elif key == "totalcharges": rename[c] = "TotalCharges"
        elif key == "seniorcitizen": rename[c] = "SeniorCitizen"
    df = df.rename(columns=rename)
    required = {"customerID", "Churn", "tenure", "MonthlyCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required fields: {', '.join(sorted(missing))}")
    for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if c in df:
            df[c] = pd.to_numeric(df[c].replace(r"^\\s*$", np.nan, regex=True), errors="coerce")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype("string").str.strip().replace("", pd.NA)
    df["Churn"] = df["Churn"].astype(str).str.strip().str.title()
    df = df.drop_duplicates(subset="customerID").copy()
    df = df[df["Churn"].isin(["Yes", "No"])].copy()
    for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if c in df and df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    if "SeniorCitizen" in df:
        df["SeniorCitizen"] = df["SeniorCitizen"].replace({1:"Yes", 0:"No", "1":"Yes", "0":"No"})
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(df["tenure"], [-1,12,24,48,60,1000],
        labels=["0–12 months","13–24 months","25–48 months","49–60 months","60+ months"]).astype(str)
    df["ChargeBand"] = pd.cut(df["MonthlyCharges"], [-np.inf,30,60,90,np.inf],
        labels=["Low","Moderate","High","Very high"]).astype(str)
    services = [c for c in ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup",
        "DeviceProtection","TechSupport","StreamingTV","StreamingMovies"] if c in df]
    df["ServicesCount"] = df[services].apply(
        lambda row: sum(str(v).strip().lower() == "yes" for v in row), axis=1
    ) if services else 0
    return df.reset_index(drop=True)

def money(v): return f"${v:,.0f}"
def pct(v): return f"{v:.1%}"
def churn_summary(df, field):
    if field not in df or df.empty: return pd.DataFrame()
    return df.groupby(field, dropna=False).agg(
        Customers=("customerID","nunique"),
        Churned=("ChurnFlag","sum"),
        ChurnRate=("ChurnFlag","mean")
    ).reset_index()

def chart(fig, height=320):
    """Apply consistent responsive Plotly styling for the active theme."""
    palettes = {
        "Ivory": {"paper":"#fbfaf6","plot":"#fbfaf6","font":"#35433b","grid":"#eeece5","line":"#e2dfd5", "colors":["#347A5B","#C28B3C","#C45F45","#B18A3D","#81734D","#79A99A"],"hover":"#ffffff"},
        "Dark": {"paper":"#18231d","plot":"#18231d","font":"#e7eee7","grid":"#2d3c32","line":"#435449", "colors":["#58C6A9","#D8A85C","#D77B61","#D0B078","#A99A70","#8B9A69"],"hover":"#26362c"},
        "Cream": {"paper":"#ffffff","plot":"#ffffff","font":"#344139","grid":"#eee9de","line":"#e4ddcf", "colors":["#347A5B","#C28B3C","#C45F45","#B18A3D","#81734D","#79A99A"],"hover":"#fffdf8"},
    }
    t=palettes[THEME]
    fig.update_layout(
        template="plotly_dark" if THEME=="Dark" else "plotly_white",
        height=height, autosize=True,
        paper_bgcolor=t["paper"], plot_bgcolor=t["plot"],
        font=dict(family="DM Sans, sans-serif", color=t["font"], size=11),
        colorway=t["colors"],
        margin=dict(l=34,r=34,t=58,b=52),
        legend=dict(orientation="h",yanchor="bottom",y=-0.23,xanchor="left",x=0,
                    title_text="",font=dict(size=10,color=t["font"]),
                    bgcolor="rgba(0,0,0,0)",itemsizing="constant"),
        title=dict(font=dict(family="Manrope, sans-serif",size=14,color=t["font"]),x=0.02,xanchor="left"),
        hovermode="closest",
        hoverlabel=dict(bgcolor=t["hover"],font=dict(color=t["font"],family="DM Sans",size=11),bordercolor=t["line"]),
        dragmode="pan",
    )
    # Clean editorial canvas: no distracting gridlines; cursor guides remain available.
    fig.update_xaxes(showgrid=False,zeroline=False,showline=False,ticks="outside",tickcolor=t["line"],
                     showspikes=True,spikemode="across",spikesnap="cursor",spikethickness=1.1,spikecolor=t["line"])
    fig.update_yaxes(showgrid=False,zeroline=False,showline=False,
                     showspikes=True,spikemode="across",spikesnap="cursor",spikethickness=1.1,spikecolor=t["line"])
    fig.update_layout(transition=dict(duration=520,easing="cubic-in-out"),
                      uirevision="datheon-page-chart")
    return fig

def show(fig, height=330):
    if fig is not None:
        st.plotly_chart(chart(fig,height),width="stretch",
            config={"displaylogo":False,"responsive":True,"scrollZoom":True,
                    "displayModeBar":"hover","modeBarButtonsToRemove":["lasso2d","select2d"]},
            theme=None)

def kpi(label, value, note):
    """Shared premium KPI tile used consistently on every dashboard page."""
    palette = {
        "CHURN": "#D66B67", "EXPOSURE": "#C08C55",
        "CHARGE": "#4F9485", "REVENUE": "#4F9485",
        "TENURE": "#4E9A82", "CUSTOMER": "#4E9A82",
        "RECORD": "#4E9A82", "FIELD": "#81734D",
        "MISSING": "#C08C55", "DUPLICATE": "#8C7BB8",
    }
    key = str(label).upper()
    accent = next((v for k, v in palette.items() if k in key), "#4E9A82")
    safe_label = str(label).replace("<", "&lt;").replace(">", "&gt;")
    safe_value = str(value).replace("<", "&lt;").replace(">", "&gt;")
    safe_note = str(note).replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f'<div class="dh-kpi dh-kpi-premium" style="--kpi-accent:{accent}">'
        f'<div class="dh-kpi-top"><span class="dh-kpi-label">{safe_label}</span>'
        f'<span class="dh-kpi-status">LIVE SELECTION</span></div>'
        f'<div class="dh-kpi-value">{safe_value}</div>'
        f'<div class="dh-kpi-note">{safe_note}</div>'
        f'<div class="dh-kpi-track"><span style="background:{accent}"></span></div></div>',
        unsafe_allow_html=True)

def kpis(items, ncols=4):
    cols=st.columns(ncols)
    for i,item in enumerate(items):
        with cols[i]: kpi(*item)

def heading(kicker,title,subtitle):
    st.markdown(f'<div class="dh-hero"><div class="dh-eyebrow">{kicker}</div>'
        f'<div class="dh-title">{title}</div><div class="dh-sub">{subtitle}</div></div>',
        unsafe_allow_html=True)

def section(text):
    st.markdown(f'<div class="dh-section">{text}</div>',unsafe_allow_html=True)

def churn_bar(df, field, title):
    """Horizontal, category-coloured churn bars with readable labels."""
    d = churn_summary(df, field)
    if d.empty:
        return None
    d = d.sort_values("ChurnRate", ascending=True).copy()
    palette = ["#E7D8B5", "#B9A06A", "#8D9A62", "#4F9485",
               "#C28B3C", "#C45F45", "#8B6F4E", "#347A5B"]
    categories = d[field].astype(str).tolist()
    color_map = {category: palette[i % len(palette)]
                 for i, category in enumerate(categories)}
    d["_Category"] = d[field].astype(str)
    d["_Label"] = d["ChurnRate"].map(lambda value: f"{value:.1%}")
    fig = px.bar(
        d, x="ChurnRate", y="_Category", orientation="h",
        color="_Category", color_discrete_map=color_map,
        text="_Label",
        hover_data={"Customers": True, "Churned": True,
                    "ChurnRate": ":.1%", "_Category": False,
                    "_Label": False},
        title=title
    )
    fig.update_traces(
        textposition="outside", cliponaxis=False,
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>Churn rate: %{x:.1%}<br>"
                      "Customers: %{customdata[0]:,}<br>"
                      "Churned: %{customdata[1]:,}<extra></extra>"
    )
    fig.update_xaxes(tickformat=".0%", title_text="Churn rate",
                     range=[0, min(1.0, max(float(d["ChurnRate"].max()) * 1.22, .12))])
    fig.update_yaxes(title_text="", automargin=True)
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                      margin=dict(l=18, r=54, t=58, b=34),
                      bargap=.34)
    return fig

def insight_cards(items):
    """Render concise evidence-led insights in a consistent three-card layout."""
    cards=[]
    for label, title, body, accent in items[:3]:
        cards.append(
            f'<article class="dh-insight-card" style="--insight-accent:{accent}">'
            f'<small>{label}</small><b>{title}</b><p>{body}</p></article>')
    if cards:
        st.markdown('<div class="dh-insight-grid">' + ''.join(cards) + '</div>',
                    unsafe_allow_html=True)

def narrative(title, body):
    st.markdown(f'<div class="dh-narrative"><strong>{title}</strong><p>{body}</p></div>',
                unsafe_allow_html=True)

def insights(df):
    if df.empty:return
    cards=[]
    for field,label in [("Contract","Contract"),("TenureGroup","Tenure segment"),("PaymentMethod","Payment method")]:
        d=churn_summary(df,field)
        if not d.empty:
            r=d.sort_values("ChurnRate",ascending=False).iloc[0]
            cards.append((f"Highest churn · {label}",f"{r[field]} records the highest observed churn rate at {r.ChurnRate:.1%} ({int(r.Customers):,} customers)."))
    if cards:
        cols=st.columns(min(3,len(cards)))
        for i,(t,b) in enumerate(cards[:3]):
            with cols[i]:
                st.markdown(f'<div class="dh-insight"><b>{t}</b><p>{b}</p></div>',unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("""
<div class="dh-top">
 <div class="dh-mark">D</div>
 <div><div class="dh-word">DATHEON</div><div class="dh-kicker">CUSTOMER INTELLIGENCE · BUSINESS ANALYTICS</div></div>
 <div class="dh-topright"><span class="dh-live">● DATA CONNECTED</span><br>IBM TELCO · CUSTOMER SNAPSHOT</div>
</div>
""", unsafe_allow_html=True)

# One-click cyclic theme switch: Ivory → Dark → Cream → Ivory.
_theme_left, _theme_right = st.columns([7, 1])
with _theme_right:
    st.button(f"◐  {THEME} theme", key="datheon_theme_cycle", on_click=cycle_theme,
              help="Click to cycle Ivory, Dark and Cream themes", width="stretch")

if DATA_PATH is None:
    st.error("DATHEON cannot find its local customer CSV.")
    st.markdown("Expected clean file: `01_Dataset/processed/cleaned_data.csv` (your current project filename).")
    st.markdown("The app also checks `01_Dataset/Telco-Customer-Churn.csv` and the supported `raw/` locations.")
    st.caption(f"Detected project root: `{PROJECT_DIR}`")
    st.caption(f"Dashboard script folder: `{APP_DIR}`")
    st.stop()

try:
    data = load_customer_data(str(DATA_PATH))
except Exception as exc:
    st.error(f"Dataset connection failed: {exc}")
    st.stop()

# ---------- Navigation and global filters ----------
pages=["Executive Overview","Customer & Churn","Revenue & Services","Customer Explorer"]
page=st.radio("Dashboard pages",pages,horizontal=True,label_visibility="collapsed",key="datheon_page")

with st.expander("FILTER THE CUSTOMER BASE", expanded=False):
    filter_fields=[("Contract","Contract"),("Gender","gender"),("Internet service","InternetService"),
        ("Payment method","PaymentMethod"),("Tenure segment","TenureGroup"),("Churn status","Churn")]
    selected={}
    filter_cols=st.columns(3)
    for i,(label,field) in enumerate(filter_fields):
        if field in data:
            vals=sorted(data[field].dropna().astype(str).unique().tolist())
            with filter_cols[i%3]:
                selected[field]=st.multiselect(label,vals,key=f"flt_{field}",placeholder="All customers")
    if st.button("Reset filters"):
        for _,field in filter_fields:
            st.session_state[f"flt_{field}"]=[]
        st.rerun()

df=data.copy()
for field,vals in selected.items():
    if vals: df=df[df[field].astype(str).isin(vals)]
st.caption(f"Showing {len(df):,} of {len(data):,} customers  ·  Source: {DATA_PATH.name}  ·  Snapshot-based analytics")

if df.empty:
    st.warning("No customers match the selected filters. Reset or widen the filters.")
    st.stop()

# ============================================================
# PAGE 1 — EXECUTIVE OVERVIEW (layout-first, parallel card loading)
# ============================================================
if page=="Executive Overview":
    st.markdown("""
    <style>
    @keyframes dh-rise-in{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
    @keyframes dh-soft-glow{0%,100%{box-shadow:0 7px 22px rgba(35,134,91,.07)}50%{box-shadow:0 10px 28px rgba(52,127,196,.16)}}
    .dh-kpi-premium{animation:dh-rise-in .55s ease both,dh-soft-glow 5.5s ease-in-out infinite;
      transition:transform .28s ease,border-color .28s ease,box-shadow .28s ease}
    .dh-kpi-premium:hover{transform:translateY(-5px);border-color:var(--kpi-accent);
      box-shadow:0 14px 34px color-mix(in srgb,var(--kpi-accent) 22%,transparent)}
    .dh-kpi-premium .dh-kpi-spark span{animation:dh-rise-in .75s cubic-bezier(.2,.8,.2,1) both}
    div[data-testid="stPlotlyChart"]{border:1.5px solid var(--line)!important;border-radius:17px!important;
      box-shadow:0 8px 22px rgba(35,55,45,.055);transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease}
    div[data-testid="stPlotlyChart"]:hover{transform:translateY(-2px);border-color:#8aa997!important;
      box-shadow:0 13px 30px rgba(35,134,91,.13)}
    [data-testid="stVerticalBlockBorderWrapper"]{border-width:1.5px!important;transition:border-color .25s ease,box-shadow .25s ease}
    [data-testid="stVerticalBlockBorderWrapper"]:hover{border-color:#8aa997!important;box-shadow:0 10px 24px rgba(35,134,91,.08)}
    @media(prefers-reduced-motion:reduce){.dh-kpi-premium,div[data-testid="stPlotlyChart"]{animation:none!important;transition:none!important}}
    </style>
    """,unsafe_allow_html=True)
    KPI_HEIGHT = 142
    CHART_HEIGHT = 330
    TABLE_HEIGHT = 300

    heading("EXECUTIVE BRIEFING  /  01", "Customer Intelligence Overview",
        "A focused view of customer health, churn pressure and recurring charge exposure.")

    # Each card is rendered independently. Streamlit can run these fragments
    # concurrently, while the main script paints the complete page structure first.
    def overview_kpi(frame, metric):
        """Premium KPI tile with a colored, data-derived segment sparkline."""
        n = len(frame)
        churned = int(frame["ChurnFlag"].sum())
        metrics = {
            "customers": {
                "label": "CUSTOMER BASE", "value": f"{n:,}",
                "note": "Customers in current selection", "color": "#347A5B",
                "icon": "◉", "group": "TenureGroup", "measure": "customerID",
                "agg": "nunique", "help": "Customer count distributed across tenure segments."
            },
            "churn": {
                "label": "OBSERVED CHURN RATE", "value": pct(churned / n) if n else "—",
                "note": f"{churned:,} customers marked churned", "color": "#C45F45",
                "icon": "↗", "group": "Contract", "measure": "ChurnFlag",
                "agg": "mean", "help": "Observed churn rate by contract category."
            },
            "charges": {
                "label": "MONTHLY CHARGE BASE", "value": money(frame["MonthlyCharges"].sum()),
                "note": "Sum of current monthly customer charges", "color": "#C28B3C",
                "icon": "▤", "group": "InternetService", "measure": "MonthlyCharges",
                "agg": "sum", "help": "Monthly charges distributed across internet service types; not recognized revenue."
            },
            "exposure": {
                "label": "CHURN CHARGE EXPOSURE", "value": money(frame.loc[frame.ChurnFlag.eq(1), "MonthlyCharges"].sum()),
                "note": "Monthly charges linked to churned accounts", "color": "#B18A3D",
                "icon": "⌁", "group": "TenureGroup", "measure": "MonthlyCharges",
                "agg": "sum", "help": "Monthly charge exposure for churned customers, not verified revenue loss."
            },
        }
        m = metrics[metric]
        base = frame if metric != "exposure" else frame.loc[frame.ChurnFlag.eq(1)]
        if m["group"] in base and not base.empty:
            series = base.groupby(m["group"], dropna=False)[m["measure"]].agg(m["agg"])
            spark_items = [(str(label), float(value) if pd.notna(value) else 0.0)
                           for label, value in series.items()]
        else:
            spark_items = [("No segment data", 0.0)]
        spark_items = spark_items or [("No segment data", 0.0)]
        vmax = max((value for _, value in spark_items), default=0) or 1
        bars = "".join(
            f'<span title="{label}: {value:,.2f}" aria-label="{label}: {value:,.2f}" '
            f'style="height:{max(8, int((value/vmax)*34))}px;'
            f'background:{m["color"]};opacity:{0.48 + 0.5*(i+1)/len(spark_items):.2f};'
            f'cursor:help"></span>'
            for i, (label, value) in enumerate(spark_items)
        )
        st.markdown(
            f'<div class="dh-kpi dh-kpi-premium" style="--kpi-accent:{m["color"]}">'
            f'<div class="dh-kpi-top"><span class="dh-kpi-icon">{m["icon"]}</span>'
            f'<span class="dh-kpi-label">{m["label"]}</span><span class="dh-kpi-dot"></span></div>'
            f'<div class="dh-kpi-value">{m["value"]}</div>'
            f'<div class="dh-kpi-note">{m["note"]}</div>'
            f'<div class="dh-kpi-bottom"><div class="dh-kpi-spark">{bars}</div>'
            f'<span class="dh-kpi-foot">SEGMENT MIX</span></div></div>',
            unsafe_allow_html=True
        )
        st.caption(m["help"])

    @st.fragment(parallel=True)
    def status_mix_card(frame):
        status = frame["Churn"].value_counts().rename_axis("Status").reset_index(name="Customers")
        status["Segment"] = status["Status"].map({"No":"Retained","Yes":"Churned"})
        total = int(status["Customers"].sum())
        churn_count = int(status.loc[status["Status"].eq("Yes"), "Customers"].sum())
        churn_rate = (churn_count / total * 100) if total else 0
        palette = {"Retained":"#347A5B","Churned":"#C45F45"}
        fig = go.Figure(go.Pie(
            labels=status["Segment"], values=status["Customers"], hole=.54,
            sort=False, direction="clockwise", rotation=270,
            marker=dict(colors=[palette[x] for x in status["Segment"]],
                        line=dict(color="#FFFFFF",width=5)),
            pull=[0.035 if x=="Churned" else 0 for x in status["Segment"]],
            textinfo="label+percent", textposition="outside",
            insidetextorientation="radial",
            customdata=status["Customers"],
            hovertemplate="<b>%{label}</b><br>%{customdata:,} customers<br>%{percent}<extra></extra>"
        ))
        fig.add_annotation(x=.5,y=.56,text=f"<b>{total:,}</b>",showarrow=False,
                           font=dict(size=27,color="#26352D",family="Manrope"))
        fig.add_annotation(x=.5,y=.43,text=f"<span style='font-size:11px'>CUSTOMERS</span><br><b>{churn_rate:.1f}% CHURN</b>",
                           showarrow=False,font=dict(size=11,color="#C45F45",family="DM Sans"))
        fig.update_layout(title="Customer status mix",showlegend=True,
                          legend=dict(orientation="h",y=-.08,x=.5,xanchor="center"),
                          margin=dict(l=28,r=28,t=58,b=48))
        show(fig, CHART_HEIGHT)

    @st.fragment(parallel=True)
    def contract_churn_card(frame):
        show(churn_bar(frame, "Contract", "Churn rate by contract"), CHART_HEIGHT)

    @st.fragment(parallel=True)
    def tenure_card(frame):
        fig = px.histogram(frame, x="tenure", color="Churn", nbins=24,
                           barmode="overlay", opacity=.78,
                           color_discrete_map={"No":"#347A5B", "Yes":"#C45F45"},
                           title="Customer tenure distribution")
        fig.update_layout(bargap=.08)
        show(fig, CHART_HEIGHT)

    @st.fragment(parallel=True)
    def charges_card(frame):
        fig = px.histogram(frame, x="MonthlyCharges", color="Churn", nbins=24,
                           barmode="overlay", opacity=.78,
                           color_discrete_map={"No":"#347A5B", "Yes":"#C45F45"},
                           title="Monthly charge distribution")
        fig.update_layout(bargap=.08)
        show(fig, CHART_HEIGHT)

    @st.fragment(parallel=True)
    def service_adoption_card(frame):
        service_fields = [c for c in ["PhoneService", "MultipleLines", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] if c in frame]
        rows = [{"Service": c.replace("Service", ""),
                 "Adoption rate": frame[c].astype(str).str.strip().str.lower().eq("yes").mean()}
                for c in service_fields]
        adoption = pd.DataFrame(rows)
        if adoption.empty:
            st.info("No service columns are available in this dataset.")
        else:
            adoption = adoption.sort_values("Adoption rate").reset_index(drop=True)
            service_colors = ["#347A5B", "#C28B3C", "#C45F45", "#B18A3D",
                              "#81734D", "#4F9485", "#786B55", "#8B9A69"]
            fig = px.bar(adoption, x="Adoption rate", y="Service",
                         orientation="h", title="Service adoption rate",
                         text=adoption["Adoption rate"].map(lambda x:f"{x:.0%}"),
                         color="Service", color_discrete_sequence=service_colors,
                         hover_data={"Adoption rate":":.1%"})
            fig.update_xaxes(tickformat=".0%", range=[0,1])
            fig.update_layout(showlegend=False)
            show(fig, CHART_HEIGHT)

    def render_interactive_churn_heatmap(matrix, counts):
        """Canvas heatmap with a pointer-reactive Fewer→More legend."""
        values = (matrix.fillna(0).to_numpy(dtype=float) * 100).tolist()
        customer_counts = counts.fillna(0).to_numpy(dtype=int).tolist()
        x_labels = [str(value) for value in matrix.columns.tolist()]
        y_labels = [str(value) for value in matrix.index.astype(str).tolist()]
        payload = json.dumps({
            "values": values, "counts": customer_counts,
            "x": x_labels, "y": y_labels
        }, ensure_ascii=False).replace("</", "<\\/")

        html = r"""
        <div id="dh-heat-wrap">
          <div id="dh-heat-title">Churn intensity · contract × tenure</div>
          <div id="dh-heat-chart">
            <div id="dh-ylabels"></div>
            <canvas id="dh-heat"></canvas>
            <div id="dh-xlabels"></div>
            <div id="dh-tip"></div>
          </div>
          <div id="dh-legend-row">
            <span>Fewer</span>
            <div id="dh-legend" role="slider" aria-label="Interactive churn intensity colour legend"
                 aria-valuemin="0" aria-valuemax="100" tabindex="0">
              <div id="dh-legend-glow"></div>
              <div id="dh-legend-knob"></div>
            </div>
            <span>More</span>
          </div>
          <div id="dh-legend-hint">Move your cursor across the colour scale to animate the heatmap</div>
        </div>
        <style>
          *{box-sizing:border-box}
          #dh-heat-wrap{font-family:Arial,sans-serif;color:__TEXT__;width:100%;position:relative;padding:4px 8px 2px}
          #dh-heat-title{font-weight:700;font-size:14px;margin:0 0 18px 2px;color:__TEXT__}
          #dh-heat-chart{position:relative;display:grid;grid-template-columns:92px minmax(0,1fr);grid-template-rows:auto 27px;gap:0 8px}
          #dh-ylabels{grid-column:1;grid-row:1;display:grid;align-items:center;text-align:right;padding-right:5px;color:__MUTED__;font-size:12px}
          #dh-heat{grid-column:2;grid-row:1;width:100%;height:__CANVAS_HEIGHT__px;display:block;overflow:visible}
          #dh-xlabels{grid-column:2;grid-row:2;display:grid;align-items:start;text-align:center;color:__MUTED__;font-size:11px}
          #dh-legend-row{display:flex;align-items:center;justify-content:center;gap:14px;margin:22px auto 0;font-size:12px;font-weight:600;color:__TEXT__}
          #dh-legend{width:min(340px,48vw);height:16px;border-radius:4px;position:relative;cursor:ew-resize;
            background:linear-gradient(90deg,#305B43 0%,#6F8B4C 35%,#CD9D48 68%,#BE5B39 100%);
            box-shadow:0 0 0 1px rgba(130,130,190,.25);outline:none}
          #dh-legend:focus-visible{box-shadow:0 0 0 3px rgba(205,157,72,.35)}
          #dh-legend-glow{position:absolute;inset:-7px;border-radius:10px;pointer-events:none;opacity:.2;
            background:inherit;filter:blur(10px);transition:opacity .15s}
          #dh-legend-knob{position:absolute;left:50%;top:50%;width:12px;height:24px;border-radius:5px;
            background:#f2f0ff;border:2px solid #CD9D48;transform:translate(-50%,-50%);
            box-shadow:0 0 10px 3px rgba(205,157,72,.45);pointer-events:none;transition:left .06s linear}
          #dh-legend-hint{text-align:center;color:__MUTED__;font-size:10px;margin-top:9px;opacity:.8}
          #dh-tip{position:absolute;display:none;z-index:5;pointer-events:none;padding:8px 10px;border-radius:7px;
            background:__TIP_BG__;border:1px solid __TIP_BORDER__;color:__TEXT__;font-size:11px;line-height:1.5;
            box-shadow:0 5px 18px rgba(0,0,0,.18);white-space:nowrap}
          @media(max-width:600px){#dh-heat-chart{grid-template-columns:68px minmax(0,1fr)}
            #dh-xlabels{font-size:9px}#dh-ylabels{font-size:10px}#dh-legend-row{gap:8px}}
        </style>
        <script>
        (() => {
          const D = __DATA__;
          const canvas = document.getElementById("dh-heat");
          const ctx = canvas.getContext("2d");
          const tip = document.getElementById("dh-tip");
          const legend = document.getElementById("dh-legend");
          const knob = document.getElementById("dh-legend-knob");
          const glow = document.getElementById("dh-legend-glow");
          const xBox = document.getElementById("dh-xlabels");
          const yBox = document.getElementById("dh-ylabels");
          const rows = D.y.length, cols = D.x.length;
          const cellGap = 2;
          let intensityShift = 0.5, targetShift = 0.5, raf = 0;
          let geom = null;

          yBox.style.gridTemplateRows = `repeat(${rows},1fr)`;
          D.y.forEach(v => { const e=document.createElement("div"); e.textContent=v; yBox.appendChild(e); });
          xBox.style.gridTemplateColumns = `repeat(${cols},1fr)`;
          D.x.forEach(v => { const e=document.createElement("div"); e.textContent=v; xBox.appendChild(e); });

          const stops = [
            [48,91,67], [111,139,76], [205,157,72], [190,91,57]
          ];
          function colorAt(t) {
            const q = Math.max(0,Math.min(1,t))*(stops.length-1);
            const i = Math.min(stops.length-2,Math.floor(q)), f=q-i;
            return stops[i].map((v,k)=>Math.round(v+(stops[i+1][k]-v)*f));
          }
          function mix(a,b,t){return a.map((v,i)=>Math.round(v+(b[i]-v)*t))}
          function draw() {
            const rect=canvas.getBoundingClientRect();
            const dpr=window.devicePixelRatio||1;
            const w=Math.max(1,rect.width), h=Math.max(1,rect.height);
            canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
            ctx.setTransform(dpr,0,0,dpr,0,0);
            const cw=w/cols, ch=h/rows;
            geom={w,h,cw,ch};
            for(let r=0;r<rows;r++){
              for(let c=0;c<cols;c++){
                const raw=(D.values[r]||[])[c];
                const v=Number.isFinite(raw)?raw:0;
                // The legend position shifts the full palette smoothly while
                // preserving the relative intensity ordering of all cells.
                const normalized=Math.max(0,Math.min(1,v/100));
                const shifted=Math.max(0,Math.min(1,normalized*(0.68+intensityShift*0.64)+(intensityShift-0.5)*0.12));
                const base=colorAt(shifted);
                const rgb=mix(base,[180,178,255],Math.max(0,(intensityShift-0.5)*0.13));
                ctx.fillStyle=`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
                const x=c*cw+cellGap/2, y=r*ch+cellGap/2;
                const radius= Math.min(5,Math.max(1,ch*.12));
                ctx.beginPath();
                ctx.roundRect(x,y,Math.max(1,cw-cellGap),Math.max(1,ch-cellGap),radius);
                ctx.fill();
              }
            }
          }
          function animate(){
            intensityShift += (targetShift-intensityShift)*0.18;
            draw();
            if(Math.abs(targetShift-intensityShift)>.001) raf=requestAnimationFrame(animate);
            else raf=0;
          }
          function setLegend(ev){
            const r=legend.getBoundingClientRect();
            targetShift=Math.max(0,Math.min(1,(ev.clientX-r.left)/r.width));
            knob.style.left=(targetShift*100)+"%";
            glow.style.opacity=(0.25+Math.abs(targetShift-.5)*.8).toFixed(2);
            legend.setAttribute("aria-valuenow",Math.round(targetShift*100));
            if(!raf) raf=requestAnimationFrame(animate);
          }
          legend.addEventListener("pointermove",setLegend);
          legend.addEventListener("pointerdown",e=>{legend.setPointerCapture(e.pointerId);setLegend(e)});
          legend.addEventListener("keydown",e=>{
            if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
              e.preventDefault(); targetShift=Math.max(0,Math.min(1,targetShift+(e.key==="ArrowRight"?.04:-.04)));
              knob.style.left=(targetShift*100)+"%"; if(!raf)raf=requestAnimationFrame(animate);
            }
          });
          canvas.addEventListener("pointermove",e=>{
            if(!geom)return;
            const r=canvas.getBoundingClientRect();
            const c=Math.max(0,Math.min(cols-1,Math.floor((e.clientX-r.left)/geom.cw)));
            const row=Math.max(0,Math.min(rows-1,Math.floor((e.clientY-r.top)/geom.ch)));
            const value=(D.values[row]||[])[c]||0, count=(D.counts[row]||[])[c]||0;
            tip.style.display="block";
            tip.style.left=Math.min(e.clientX-r.left+12,r.width-175)+"px";
            tip.style.top=Math.max(0,e.clientY-r.top-48)+"px";
            tip.innerHTML=`<b>${D.y[row]}</b><br>Tenure: ${D.x[c]}<br>Churn rate: ${Number(value).toFixed(1)}%<br>Customers: ${Number(count).toLocaleString()}`;
          });
          canvas.addEventListener("pointerleave",()=>tip.style.display="none");
          const ro=new ResizeObserver(draw); ro.observe(canvas);
          draw();
        })();
        </script>
        </div>
        """
        palette = {
            "Dark": ("#e7eee7", "#a4b1a7", "#18231d", "#435449"),
            "Cream": ("#344139", "#778078", "#ffffff", "#e4ddcf"),
            "Ivory": ("#35433b", "#7e8981", "#fbfaf6", "#e2dfd5"),
        }
        text_color, muted_color, tip_bg, tip_border = palette[THEME]
        canvas_height = max(190, min(330, 48 * max(1, len(y_labels))))
        html = (html.replace("__DATA__", payload)
                    .replace("__TEXT__", text_color)
                    .replace("__MUTED__", muted_color)
                    .replace("__TIP_BG__", tip_bg)
                    .replace("__TIP_BORDER__", tip_border)
                    .replace("__CANVAS_HEIGHT__", str(canvas_height)))
        st.iframe(html, height=canvas_height + 150, width="stretch", alt="Interactive churn intensity heatmap")

    @st.fragment(parallel=True)
    def churn_matrix_card(frame):
        # Real Telco feature dimensions, not synthetic calendar/time activity.
        if not {"Contract", "TenureGroup", "ChurnFlag"}.issubset(frame.columns):
            st.info("Contract, tenure segment and churn fields are required for this matrix.")
            return
        matrix = frame.pivot_table(index="Contract", columns="TenureGroup",
            values="ChurnFlag", aggfunc="mean", observed=False)
        counts = frame.pivot_table(index="Contract", columns="TenureGroup",
            values="customerID", aggfunc="nunique", observed=False)
        ordered = [c for c in ["0–12 months","13–24 months","25–48 months","49–60 months","60+ months"] if c in matrix.columns]
        matrix = matrix.reindex(columns=ordered)
        counts = counts.reindex(index=matrix.index, columns=ordered).fillna(0)
        render_interactive_churn_heatmap(matrix, counts)

    @st.fragment(parallel=True)
    def scorecard_card(frame):
        # Replace the static table with an interactive customer-profile comparison.
        score = frame.groupby("Churn").agg(
            Customers=("customerID", "nunique"),
            AvgTenure=("tenure", "mean"),
            AvgMonthlyCharge=("MonthlyCharges", "mean"),
        ).reindex(["No", "Yes"]).reset_index()
        score["Status"] = score["Churn"].map({"No":"Retained", "Yes":"Churned"})
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=score["Status"], y=score["Customers"],
            name="Customers", marker_color=["#347A5B", "#C45F45"],
            customdata=np.column_stack([score["AvgTenure"],score["AvgMonthlyCharge"]]),
            hovertemplate="%{x}<br>Customers: %{y:,}<br>Avg. tenure: %{customdata[0]:.1f} months<br>Avg. monthly charge: $%{customdata[1]:.2f}<extra></extra>"
        ))
        fig.update_layout(title="Retained vs churned customer profile",showlegend=False,
                          yaxis_title="Customers",xaxis_title="",bargap=.48)
        show(fig, CHART_HEIGHT)

    # Layout first: all section labels, card frames, titles and skeletons are
    # placed before any card starts loading its data/visualization.
    section("CUSTOMER HEALTH AT A GLANCE")
    kpi_cols = st.columns(4, gap="medium")
    for col, metric in zip(kpi_cols, ["customers", "churn", "charges", "exposure"]):
        with col:
            overview_kpi(df, metric)

    section("CHURN PERFORMANCE")
    left, right = st.columns([1, 1], gap="medium")
    with left.container(border=True, height="stretch"):
        st.markdown("**Customer status mix**")
        st.caption("Share of customers marked churned or retained")
        with st.skeleton(height=CHART_HEIGHT):
            status_mix_card(df)
    with right.container(border=True, height="stretch"):
        st.markdown("**Contract risk profile**")
        st.caption("Observed churn rate within each contract category")
        with st.skeleton(height=CHART_HEIGHT):
            contract_churn_card(df)

    section("CUSTOMER DISTRIBUTION")
    left, right = st.columns(2, gap="medium")
    with left.container(border=True, height="stretch"):
        st.markdown("**Tenure distribution**")
        st.caption("Customer relationship length, split by churn status")
        with st.skeleton(height=CHART_HEIGHT):
            tenure_card(df)
    with right.container(border=True, height="stretch"):
        st.markdown("**Monthly charge distribution**")
        st.caption("Monthly charges across retained and churned customers")
        with st.skeleton(height=CHART_HEIGHT):
            charges_card(df)

    section("CHURN RISK MATRIX")
    with st.container(border=True):
        st.markdown("**Where contract and tenure intersect**")
        st.caption("Observed churn percentage by actual Telco contract and tenure segments. Hover any cell for customer count.")
        with st.skeleton(height=CHART_HEIGHT + 35):
            churn_matrix_card(df)

    section("SERVICE ADOPTION & CUSTOMER SCORECARD")
    left, right = st.columns([1, 1], gap="medium")
    with left.container(border=True, height="stretch"):
        st.markdown("**Service adoption**")
        st.caption("Share of selected customers subscribed to each service")
        with st.skeleton(height=CHART_HEIGHT):
            service_adoption_card(df)
    with right.container(border=True, height="stretch"):
        st.markdown("**Customer status comparison**")
        st.caption("Interactive comparison with tenure and monthly charge details on hover")
        with st.skeleton(height=CHART_HEIGHT):
            scorecard_card(df)

    st.caption("Snapshot-based analytics: this dataset does not contain monthly customer history. Churned-customer charges are exposure associated with churned accounts, not verified revenue loss. Filters apply consistently across every card.")

# ============================================================
# PAGE 2 — CUSTOMER & CHURN
# ============================================================
elif page=="Customer & Churn":
    heading("CUSTOMER ANALYSIS  /  02","Customer & Churn Intelligence",
        "Identify customer groups with elevated churn and compare their tenure, service and profile patterns.")
    n=len(df); churned=int(df.ChurnFlag.sum())
    kpis([
        ("CHURNED CUSTOMERS",f"{churned:,}","Current selection"),
        ("CHURN RATE",pct(churned/n),"Observed churn share"),
        ("AVG. CHURNED TENURE",f"{df.loc[df.ChurnFlag.eq(1),'tenure'].mean():.1f} mo" if churned else "—","Among churned customers"),
        ("AVG. RETAINED TENURE",f"{df.loc[df.ChurnFlag.eq(0),'tenure'].mean():.1f} mo" if churned<n else "—","Among retained customers"),
    ],4)
    a,b=st.columns(2,gap="medium")
    with a: show(churn_bar(df,"Contract","Churn rate by contract"),330)
    with b: show(churn_bar(df,"TenureGroup","Churn rate by tenure segment"),330)
    a,b=st.columns(2,gap="medium")
    with a: show(churn_bar(df,"PaymentMethod","Churn rate by payment method"),330)
    with b: show(churn_bar(df,"InternetService","Churn rate by internet service"),330)
    a,b=st.columns(2,gap="medium")
    with a: show(churn_bar(df,"ChargeBand","Churn rate by monthly charge band"),330)
    with b: show(churn_bar(df,"SeniorCitizen","Churn rate by senior citizen status"),330)
    a,b=st.columns(2,gap="medium")
    with a: show(px.box(df,x="Churn",y="tenure",color="Churn",title="Tenure: churned vs retained"),330)
    with b: show(px.box(df,x="Churn",y="MonthlyCharges",color="Churn",title="Monthly charges: churned vs retained"),330)
    section("CUSTOMER PROFILE")
    profile=[c for c in ["gender","Partner","Dependents","PaperlessBilling"] if c in df]
    cols=st.columns(2)
    for i,field in enumerate(profile):
        with cols[i%2]: show(churn_bar(df,field,f"Churn rate by {field}"),330)

    section("KEY CUSTOMER INSIGHTS")
    contract_summary = churn_summary(df, "Contract")
    tenure_summary = churn_summary(df, "TenureGroup")
    payment_summary = churn_summary(df, "PaymentMethod")
    insight_items=[]
    if not contract_summary.empty:
        r=contract_summary.sort_values("ChurnRate",ascending=False).iloc[0]
        insight_items.append(("CONTRACT SIGNAL",f"{r['Contract']} · {r['ChurnRate']:.1%} churn",
            f"{int(r['Customers']):,} customers are in this contract group. Treat this as a priority cohort for a controlled retention test.","#C45F45"))
    if not tenure_summary.empty:
        r=tenure_summary.sort_values("ChurnRate",ascending=False).iloc[0]
        insight_items.append(("TENURE SIGNAL",f"{r['TenureGroup']} · {r['ChurnRate']:.1%} churn",
            f"This is the highest-churn tenure band in the current selection ({int(r['Customers']):,} customers). Strengthen early-life support.","#C08C55"))
    if not payment_summary.empty:
        r=payment_summary.sort_values("ChurnRate",ascending=False).iloc[0]
        insight_items.append(("PAYMENT SIGNAL",f"{r['PaymentMethod']} · {r['ChurnRate']:.1%} churn",
            f"{int(r['Customers']):,} customers use this payment method. Investigate payment friction before assuming causality.","#4F9485"))
    insight_cards(insight_items)
    narrative("HOW TO READ THIS PAGE",
        "These are observed associations within the selected customer snapshot. They identify cohorts worth investigating; they do not prove that contract, tenure or payment method causes churn.")

# ============================================================
# PAGE 3 — REVENUE & SERVICES
# ============================================================
elif page=="Revenue & Services":
    heading("REVENUE ANALYSIS  /  03","Revenue & Services Intelligence",
        "Explore monthly charge composition, service adoption and the customer groups behind charge exposure.")
    total=float(df.MonthlyCharges.sum()); churn_total=float(df.loc[df.ChurnFlag.eq(1),"MonthlyCharges"].sum())
    n=len(df)
    services=[c for c in ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"] if c in df]
    kpis([
        ("MONTHLY CHARGES",money(total),"Sum of monthly customer charges"),
        ("AVG. REVENUE / CUSTOMER",f"${total/n:,.2f}" if n else "—","Average monthly charge"),
        ("CHURN CHARGE EXPOSURE",money(churn_total),"Charges linked to churned customers"),
        ("EXPOSURE SHARE",pct(churn_total/total) if total else "—","Share of monthly charge base"),
    ],4)
    a,b=st.columns(2,gap="medium")
    with a:
        rev=df.groupby("Contract",as_index=False).MonthlyCharges.sum()
        show(px.bar(rev,x="Contract",y="MonthlyCharges",title="Monthly charges by contract"),330)
    with b:
        if "InternetService" in df:
            rev=df.groupby("InternetService",as_index=False).MonthlyCharges.sum()
            show(px.bar(rev,x="InternetService",y="MonthlyCharges",title="Monthly charges by internet service"),330)
    a,b=st.columns(2,gap="medium")
    with a:
        if "TotalCharges" in df:
            show(px.scatter(df,x="MonthlyCharges",y="TotalCharges",color="Churn",opacity=.62,
                render_mode="webgl",title="Monthly vs accumulated charges"),330)
    with b:
        adoption=[]
        for field in services:
            count=int(df[field].astype(str).str.lower().eq("yes").sum())
            adoption.append({"Service":field,"Adoption rate":count/n})
        ad=pd.DataFrame(adoption).sort_values("Adoption rate") if adoption else pd.DataFrame()
        show(px.bar(ad,x="Adoption rate",y="Service",orientation="h",title="Service adoption rate") if not ad.empty else None,320)
    show(churn_bar(df,"InternetService","Churn rate by internet service"),330)
    st.caption("TotalCharges represents accumulated historical billing. Churn charge exposure is not verified future revenue loss.")

    section("COMMERCIAL READOUT")
    internet_summary=churn_summary(df,"InternetService")
    service_insights=[]
    if not internet_summary.empty:
        r=internet_summary.sort_values("ChurnRate",ascending=False).iloc[0]
        service_insights.append(("SERVICE RISK",f"{r['InternetService']} · {r['ChurnRate']:.1%} churn",
            f"{int(r['Customers']):,} customers belong to this service group. Review service quality and support journeys.","#C45F45"))
    service_insights.append(("CHARGE EXPOSURE",money(churn_total),
        "Monthly charges associated with churned accounts in the current selection; this is not confirmed revenue loss.","#C08C55"))
    service_insights.append(("PORTFOLIO CONTEXT",f"{len(services)} service fields",
        "Adoption rates show service mix, not customer satisfaction or product profitability.","#4F9485"))
    insight_cards(service_insights)
    narrative("DECISION GUIDANCE",
        "Use charge and service patterns to prioritize customer research and retention experiments. Validate outcomes against future customer behaviour before claiming recovered revenue or ROI.")

# ============================================================
# PAGE 4 — CUSTOMER EXPLORER
# ============================================================
else:
    heading("CUSTOMER DETAIL  /  04","Customer Explorer",
        "Search individual records, inspect descriptive segments and export the current selection.")
    kpis([
        ("CUSTOMER RECORDS",f"{len(df):,}","Filtered rows"),
        ("AVAILABLE FIELDS",f"{df.shape[1]}","Columns"),
        ("MISSING CELLS",f"{int(df.isna().sum().sum()):,}","After data preparation"),
        ("DUPLICATE CUSTOMER IDS",f"{int(df.customerID.duplicated().sum()):,}","Within loaded records"),
    ],4)
    section("DESCRIPTIVE SEGMENTS")
    a,b=st.columns(2,gap="medium")
    with a:
        seg=df.groupby("TenureGroup",observed=False).agg(Customers=("customerID","nunique"),ChurnRate=("ChurnFlag","mean")).reset_index()
        show(px.bar(seg,x="TenureGroup",y="Customers",title="Customers by tenure segment"),330)
    with b:
        seg2=df.groupby("ChargeBand",observed=False).agg(Customers=("customerID","nunique"),ChurnRate=("ChurnFlag","mean")).reset_index()
        show(px.bar(seg2,x="ChargeBand",y="Customers",title="Customers by monthly charge band"),330)
    search=st.text_input("Search customer ID",placeholder="Type a customer ID")
    view=df[df.customerID.astype(str).str.contains(search,case=False,na=False)] if search else df
    columns=[c for c in ["customerID","Churn","tenure","TenureGroup","Contract","MonthlyCharges","TotalCharges","InternetService","PaymentMethod","ServicesCount"] if c in view]
    st.dataframe(view[columns],width="stretch",hide_index=True,height=390)
    st.download_button("Download current customer extract",view.to_csv(index=False).encode("utf-8"),
        file_name="datheon_customer_extract.csv",mime="text/csv")

    section("EXPLORER SUMMARY")
    churn_share=float(view["ChurnFlag"].mean()) if len(view) else 0
    insight_cards([
        ("CURRENT VIEW",f"{len(view):,} matching records","Search narrows the visible customer table; global filters still apply.","#4E9A82"),
        ("OBSERVED CHURN",pct(churn_share),f"{int(view['ChurnFlag'].sum()):,} churned records in this customer view.","#C45F45"),
        ("DATA COMPLETENESS",f"{int(view.isna().sum().sum()):,} missing cells","Missing-value count across the currently displayed records.","#C08C55")
    ])
    narrative("CUSTOMER-LEVEL USE",
        "Use this view to inspect individual records and export the filtered extract for follow-up analysis. Customer IDs are identifiers, not predictive features.")
    with st.expander("Data quality detail"):
        quality=pd.DataFrame({"Field":df.columns,"Data type":[str(df[c].dtype) for c in df.columns],
            "Missing values":[int(df[c].isna().sum()) for c in df.columns]})
        st.dataframe(quality,width="stretch",hide_index=True)
        st.download_button("Download data quality report",quality.to_csv(index=False).encode("utf-8"),
            file_name="datheon_data_quality.csv",mime="text/csv")

st.markdown('<div class="dh-foot">DATHEON  ·  CUSTOMER INTELLIGENCE  ·  PRIVATE ANALYTICS WORKSPACE</div>',unsafe_allow_html=True)
