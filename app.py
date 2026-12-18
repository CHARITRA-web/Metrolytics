"""
Metrolytics Dashboard - Chennai Metro Analytics
------------------------------------------------------------------------------------------------------
Run (dono tarike chalenge):

    streamlit run app.py               # TransitPulse folder ke andar se
    streamlit run TransitPulse/app.py  # TransitPulse ke bahar wale folder se

Requirements: streamlit, pandas, numpy, plotly, scikit-learn, joblib
Theme: sidebar me Dark / Light toggle (+ .streamlit/config.toml)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths + project imports (project me `from TransitPulse....` style use hua hai)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR.parent))

from TransitPulse.analysis.data_cleaning import clean_data  # noqa: E402
from TransitPulse.analysis.data_validation import validate_data  # noqa: E402
from TransitPulse.ml.feature_engineering import create_features  # noqa: E402

HOURLY_PATH = PROJECT_DIR / "dataset" / "cmrl_hourly_ridership.csv"
STATION_DAILY_PATH = PROJECT_DIR / "dataset" / "cmrl_stationflow_daily.csv"
STATION_SUMMARY_PATH = PROJECT_DIR / "dataset" / "cmrl_station_summary.csv"
MODEL_PATH = PROJECT_DIR / "ml" / "passenger_model.pkl"

# ---------------------------------------------------------------------------
# Theme: "Midnight Navy" (dark) + "Clean Slate" (light)
# ---------------------------------------------------------------------------
# Dono modes me same rehne wale colors
PRIMARY = "#3b82f6"   # blue
ACCENT = "#f59e0b"    # amber
TEAL = "#14b8a6"
VIOLET = "#8b5cf6"
RED = "#ef4444"
GREEN = "#10b981"

CROWD_COLORS = {"Low": GREEN, "Medium": ACCENT, "High": RED}
COLORWAY = [PRIMARY, ACCENT, TEAL, VIOLET, "#ec4899", "#22d3ee"]

# Mode ke hisaab se badalne wale colors
THEMES = {
    "dark": {
        "bg": "#0b1220",
        "surface": "#131c31",
        "surface2": "#1a2540",
        "border": "#25314d",
        "text": "#e2e8f0",
        "muted": "#94a3b8",
        "grid": "rgba(148,163,184,0.10)",
        "template": "plotly_dark",
        "shadow": "rgba(0,0,0,0.28)",
        "scale_blue": ["#1e3a8a", "#2563eb", "#60a5fa", "#bfdbfe"],
        "scale_heat": ["#0f1b3d", "#1d4ed8", "#14b8a6", "#fbbf24", "#ef4444"],
        "scale_diverge": ["#f59e0b", "#94a3b8", "#3b82f6"],
    },
    "light": {
        "bg": "#f4f6fb",
        "surface": "#ffffff",
        "surface2": "#eef2f9",
        "border": "#dbe2ef",
        "text": "#0f172a",
        "muted": "#64748b",
        "grid": "rgba(15,23,42,0.08)",
        "template": "plotly_white",
        "shadow": "rgba(15,23,42,0.08)",
        "scale_blue": ["#bfdbfe", "#60a5fa", "#2563eb", "#1e3a8a"],
        "scale_heat": ["#eff6ff", "#60a5fa", "#14b8a6", "#f59e0b", "#ef4444"],
        "scale_diverge": ["#f59e0b", "#cbd5e1", "#3b82f6"],
    },
}

# Active theme (main() me apply_theme() se set hota hai)
T = dict(THEMES["dark"])
T["mode"] = "dark"


def apply_theme(mode: str):
    T.clear()
    T.update(THEMES[mode])
    T["mode"] = mode


TIME_SLOT_BINS = [0, 6, 10, 16, 20, 24]
TIME_SLOT_LABELS = ["Late Night", "Morning", "Afternoon", "Evening", "Night"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fmt_hour(h) -> str:
    """7 -> '7 AM', 0 -> '12 AM', 13 -> '1 PM'"""
    h = int(h)
    suffix = "AM" if h < 12 else "PM"
    return f"{(h % 12) or 12} {suffix}"


def fmt_int(x) -> str:
    return f"{int(round(x)):,}"


def fmt_compact(x) -> str:
    """12345678 -> '12.35 M', 245300 -> '245.3 K', 850 -> '850'"""
    x = float(x)
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.2f} M"
    if abs(x) >= 10_000:
        return f"{x / 1_000:.1f} K"
    return fmt_int(x)


def show(obj, kind: str = "chart"):
    """Streamlit ke naye/purane dono versions me width ka issue na aaye."""
    fn = st.plotly_chart if kind == "chart" else st.dataframe
    try:
        fn(obj, width="stretch")
    except TypeError:
        fn(obj, use_container_width=True)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_hourly() -> pd.DataFrame:
    raw = pd.read_csv(HOURLY_PATH)
    raw = validate_data(raw)
    df = clean_data(raw)  # partial records remove + datetime
    df = df.sort_values(["date", "hour"]).reset_index(drop=True)
    df["day_name"] = df["date"].dt.day_name()
    df["day_type"] = np.where(df["date"].dt.dayofweek >= 5, "Weekend", "Weekday")
    df["time_slot"] = pd.cut(
        df["hour"], bins=TIME_SLOT_BINS, labels=TIME_SLOT_LABELS, right=False
    ).astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_station_daily() -> pd.DataFrame:
    df = pd.read_csv(STATION_DAILY_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["is_partial"] == False].copy()  # noqa: E712
    summary = pd.read_csv(STATION_SUMMARY_PATH)[["cmrl_name", "canonical_station_name"]]
    df = df.merge(summary, on="cmrl_name", how="left")
    df["station"] = df["canonical_station_name"].fillna(df["cmrl_name"])
    df["day_type"] = np.where(df["date"].dt.dayofweek >= 5, "Weekend", "Weekday")
    return df


@st.cache_data(show_spinner=False)
def load_station_summary() -> pd.DataFrame:
    return pd.read_csv(STATION_SUMMARY_PATH)


@st.cache_resource(show_spinner=False)
def load_model():
    import joblib

    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------
def crowd_thresholds(df: pd.DataFrame):
    """Project jaisi hi classification: 33rd aur 66th percentile."""
    return df["boardings"].quantile(0.33), df["boardings"].quantile(0.66)


def add_crowd_level(df: pd.DataFrame, low: float, high: float) -> pd.DataFrame:
    out = df.copy()
    out["crowd_level"] = np.where(
        out["boardings"] <= low, "Low", np.where(out["boardings"] <= high, "Medium", "High")
    )
    return out


def iqr_outliers(df: pd.DataFrame):
    q1, q3 = df["boardings"].quantile(0.25), df["boardings"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (df["boardings"] < lower) | (df["boardings"] > upper)
    return df[mask], q1, q3, lower, upper


def predict_for_date(model, date, hours):
    future = pd.DataFrame(
        {
            "date": [pd.to_datetime(date)] * len(hours),
            "hour": list(hours),
            "boardings": [0] * len(hours),
            "is_partial": [False] * len(hours),
        }
    )
    X, _ = create_features(future)
    preds = np.clip(model.predict(X), 0, None).round().astype(int)
    return pd.DataFrame({"hour": list(hours), "predicted_passengers": preds})


# ---------------------------------------------------------------------------
# UI pieces
# ---------------------------------------------------------------------------
def inject_css():
    bg, surface, surface2 = T["bg"], T["surface"], T["surface2"]
    border, text, muted, shadow = T["border"], T["text"], T["muted"], T["shadow"]

    # Light mode me dataframe (canvas) dark rehta hai, isliye invert karte hain
    df_filter = (
        "filter: invert(0.93) hue-rotate(180deg);" if T["mode"] == "light" else ""
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

        /* ---------- Base colors (dark / light dono ke liye) ---------- */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background: {bg}; color: {text};
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
        .stApp p, .stApp li, .stApp span, .stApp label, .stApp small, .stApp summary,
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"] *,
        .stApp div[role="radiogroup"] *,
        .stApp div[data-baseweb="select"] *,
        .stApp div[data-baseweb="input"] *,
        .stApp div[data-testid="stAlert"] *,
        .stApp div[data-testid="stExpander"] * {{ color: {text}; }}

        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stCaptionContainer"] * {{ color: {muted}; }}
        .stApp div[data-testid="stMetricLabel"] * {{ color: {muted}; }}
        .stApp div[data-testid="stMetricValue"] * {{ color: {text}; }}

        /* Multiselect tags (blue bg) aur slider values */
        .stApp span[data-baseweb="tag"], .stApp span[data-baseweb="tag"] * {{ color: #ffffff !important; }}
        .stApp [data-testid="stSliderThumbValue"] {{ color: {PRIMARY} !important; }}
        .stApp [data-testid="stTickBarMin"], .stApp [data-testid="stTickBarMax"] {{ color: {muted} !important; }}

        /* Top bar (Deploy button, menu icons) */
        [data-testid="stHeader"] *, [data-testid="stToolbar"] * {{ color: {text} !important; }}
        [data-testid="stHeader"] svg {{ fill: {text}; }}

        .block-container {{padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}}

        /* ---------- Title ---------- */
        .brand-title {{
            font-size: 2.4rem; font-weight: 700; letter-spacing: -0.5px;
            margin: 0 0 4px 0; line-height: 1.25; color: {text};
        }}
        .brand-title .grad {{
            background: linear-gradient(90deg, {PRIMARY}, {TEAL});
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            color: transparent;
        }}
        h2, h3 {{ font-weight: 600 !important; letter-spacing: -0.2px; }}

        /* ---------- KPI cards ---------- */
        div[data-testid="stMetric"] {{
            background: {surface};
            border: 1px solid {border};
            border-left: 4px solid {PRIMARY};
            padding: 14px 18px;
            border-radius: 12px;
            box-shadow: 0 6px 20px {shadow};
            transition: transform .15s ease, border-color .15s ease;
        }}
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: {PRIMARY};
        }}
        div[data-testid="stMetricLabel"] p {{
            font-size: 0.78rem; color: {muted};
            text-transform: uppercase; letter-spacing: 0.6px; font-weight: 600;
        }}
        div[data-testid="stMetricValue"] {{ font-weight: 700; color: {text}; font-size: 1.8rem; }}
        div[data-testid="stMetricValue"] > div {{
            overflow: visible; text-overflow: clip; white-space: nowrap;
        }}

        /* ---------- Tabs ---------- */
        div[data-baseweb="tab-list"] {{
            gap: 6px; border-bottom: 1px solid {border};
        }}
        button[data-baseweb="tab"] {{
            font-weight: 600; border-radius: 8px 8px 0 0; padding: 10px 16px;
        }}
        button[data-baseweb="tab"] p {{ color: {muted}; }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background: rgba(59,130,246,0.12);
        }}
        button[data-baseweb="tab"][aria-selected="true"] p {{ color: {text}; }}

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {{
            background: {surface};
            border-right: 1px solid {border};
        }}
        section[data-testid="stSidebar"] h1 {{ font-size: 1.5rem; }}

        /* ---------- Inputs / dropdowns ---------- */
        .stApp div[data-baseweb="input"] > div,
        .stApp div[data-baseweb="select"] > div,
        .stApp div[data-baseweb="base-input"] {{
            background: {surface2}; border-color: {border}; color: {text};
        }}
        .stApp input {{ color: {text}; }}
        div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul,
        div[data-baseweb="calendar"] {{ background: {surface}; color: {text}; }}
        div[data-baseweb="popover"] *, div[data-baseweb="calendar"] * {{ color: {text}; }}
        div[data-baseweb="popover"] li:hover {{ background: {surface2}; }}
        div[data-baseweb="calendar"] [aria-selected="true"],
        div[data-baseweb="calendar"] [aria-selected="true"] * {{ color: #ffffff !important; }}

        /* ---------- Alerts, tables, expanders ---------- */
        div[data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid {border}; }}
        div[data-testid="stExpander"] {{
            border: 1px solid {border}; border-radius: 10px; background: {surface};
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {border}; border-radius: 10px; overflow: hidden;
            {df_filter}
        }}
        hr {{ border-color: {border} !important; }}

        /* ---------- Chart cards ---------- */
        div[data-testid="stPlotlyChart"] {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 6px;
        }}

        /* ---------- Theme toggle: top-right (Deploy button ke side) ---------- */
        .st-key-theme_switch {{
            position: fixed; top: 0.5rem; right: 9.5rem; z-index: 1000002;
            width: auto !important;
            background: {surface}; border: 1px solid {border};
            border-radius: 999px; padding: 2px 14px;
        }}
        .st-key-theme_switch label p {{ font-size: 0.85rem; font-weight: 600; }}

        /* Default Streamlit menu / footer chhupao */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def layout(fig, height=380, **kw):
    fig.update_layout(
        template=T["template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=T["text"], size=12),
        title_font=dict(size=16, color=T["text"]),
        colorway=COLORWAY,
        height=height,
        margin=dict(l=14, r=14, t=56, b=14),
        hoverlabel=dict(bgcolor=T["surface"], bordercolor=T["border"], font_color=T["text"]),
        **kw,
    )
    fig.update_xaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    fig.update_yaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    return fig


# overview
def tab_overview(df):
    daily = df.groupby("date")["boardings"].sum().reset_index()
    daily["7-day avg"] = daily["boardings"].rolling(7, min_periods=1).mean()

    fig = go.Figure()
    fig.add_bar(x=daily["date"], y=daily["boardings"], name="Daily boardings", marker_color=PRIMARY, opacity=0.55)
    fig.add_scatter(x=daily["date"], y=daily["7-day avg"], name="7-day average", line=dict(color=ACCENT, width=3))
    fig.update_layout(title="Daily Passenger Traffic", xaxis_title="Date", yaxis_title="Total passengers")
    show(layout(fig, 400, legend=dict(orientation="h", y=1.12)))

    c1, c2 = st.columns(2)
    with c1:
        dow = (
            df.groupby(["date", "day_name"])["boardings"].sum().reset_index()
            .groupby("day_name")["boardings"].mean().reindex(DAY_ORDER).dropna().reset_index()
        )
        fig = px.bar(dow, x="day_name", y="boardings", title="Average Daily Boardings by Day of Week",
                     color="boardings", color_continuous_scale=T["scale_blue"])
        fig.update_layout(xaxis_title="", yaxis_title="Avg passengers", coloraxis_showscale=False)
        show(layout(fig))
    with c2:
        slot = (
            df.groupby("time_slot")["boardings"].sum()
            .reindex(TIME_SLOT_LABELS).dropna().reset_index()
        )
        fig = px.pie(slot, names="time_slot", values="boardings", hole=0.55,
                     title="Share of Passengers by Time Slot",
                     category_orders={"time_slot": TIME_SLOT_LABELS})
        fig.update_traces(marker=dict(line=dict(color=T["surface"], width=2)))
        show(layout(fig))


def tab_hourly(df):
    hourly = df.groupby("hour")["boardings"].agg(["mean", "max", "min", "sum"]).reset_index()
    peak_hour = int(hourly.loc[hourly["sum"].idxmax(), "hour"])
    hourly["is_peak"] = np.where(hourly["hour"] == peak_hour, "Peak hour", "Other hours")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(hourly, x="hour", y="sum", color="is_peak",
                     color_discrete_map={"Peak hour": ACCENT, "Other hours": PRIMARY},
                     title="Total Passengers by Hour")
        fig.update_layout(xaxis=dict(dtick=1, title="Hour of day"), yaxis_title="Total passengers",
                          legend_title_text="")
        show(layout(fig))
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=hourly["hour"], y=hourly["max"], name="Max", line=dict(color=RED, dash="dot"))
        fig.add_scatter(x=hourly["hour"], y=hourly["mean"], name="Average", line=dict(color=PRIMARY, width=3),
                        fill="tonexty", fillcolor="rgba(59,130,246,0.14)")
        fig.add_scatter(x=hourly["hour"], y=hourly["min"], name="Min", line=dict(color=GREEN, dash="dot"))
        fig.update_layout(title="Hourly Boardings: Min / Average / Max",
                          xaxis=dict(dtick=1, title="Hour of day"), yaxis_title="Passengers",
                          legend=dict(orientation="h", y=1.12))
        show(layout(fig))

    st.caption(f"Peak hour: **{fmt_hour(peak_hour)}** - total {fmt_int(hourly['sum'].max())} boardings in selected range.")

    slot = (
        df.groupby("time_slot")["boardings"].agg(["mean", "max", "sum"])
        .reindex(TIME_SLOT_LABELS).dropna().reset_index()
    )
    fig = px.bar(slot, x="time_slot", y="mean", color="mean", color_continuous_scale=T["scale_heat"],
                 title="Rush Hour Analysis - Average Boardings per Hour by Time Slot", text_auto=".0f")
    fig.update_layout(xaxis_title="", yaxis_title="Avg boardings", coloraxis_showscale=False)
    show(layout(fig, 340))


def tab_weekday_weekend(df):
    comp = df.groupby("day_type")["boardings"].agg(["mean", "max", "min", "sum"]).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(comp, x="day_type", y="mean", color="day_type",
                     color_discrete_map={"Weekday": PRIMARY, "Weekend": ACCENT},
                     title="Average Boardings per Hour", text_auto=".0f")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Avg boardings")
        show(layout(fig))
    with c2:
        prof = df.groupby(["day_type", "hour"])["boardings"].mean().reset_index()
        fig = px.line(prof, x="hour", y="boardings", color="day_type", markers=True,
                      color_discrete_map={"Weekday": PRIMARY, "Weekend": ACCENT},
                      title="Hourly Profile: Weekday vs Weekend")
        fig.update_layout(xaxis=dict(dtick=1, title="Hour of day"), yaxis_title="Avg boardings",
                          legend_title_text="")
        show(layout(fig))

    st.subheader("Summary table")
    table = comp.rename(columns={"day_type": "Day type", "mean": "Average", "max": "Max", "min": "Min", "sum": "Total"})
    show(table.round(2), kind="table")

    if {"Weekday", "Weekend"} <= set(comp["day_type"]):
        wd = comp.set_index("day_type").loc["Weekday", "mean"]
        we = comp.set_index("day_type").loc["Weekend", "mean"]
        if wd > 0:
            st.info(f"Weekend demand is **{we / wd * 100:.1f}%** of weekday demand "
                    f"(Weekday avg {wd:,.0f} vs Weekend avg {we:,.0f}).")


def tab_heatmap(df):
    pivot = df.pivot_table(index="date", columns="hour", values="boardings", aggfunc="sum")
    pivot = pivot.reindex(columns=range(24))
    pivot.index = pivot.index.strftime("%d %b (%a)")
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale=T["scale_heat"],
                    labels=dict(x="Hour of day", y="Date", color="Boardings"),
                    title="Passenger Traffic Heatmap (Date x Hour)")
    fig.update_xaxes(dtick=1)
    show(layout(fig, max(420, 22 * len(pivot) + 120)))


def tab_crowd_outliers(df, low, high):
    lvl = add_crowd_level(df, low, high)
    counts = lvl["crowd_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).reset_index()
    counts.columns = ["crowd_level", "records"]

    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(counts, names="crowd_level", values="records", hole=0.55,
                     color="crowd_level", color_discrete_map=CROWD_COLORS,
                     title="Crowd Level Distribution")
        fig.update_traces(marker=dict(line=dict(color=T["surface"], width=2)))
        show(layout(fig))
    with c2:
        mix = lvl.groupby(["hour", "crowd_level"]).size().reset_index(name="records")
        fig = px.bar(mix, x="hour", y="records", color="crowd_level", color_discrete_map=CROWD_COLORS,
                     category_orders={"crowd_level": ["Low", "Medium", "High"]},
                     title="Crowd Level by Hour")
        fig.update_layout(xaxis=dict(dtick=1, title="Hour of day"), yaxis_title="Records", legend_title_text="")
        show(layout(fig))
    st.caption(f"Thresholds (33rd / 66th percentile of full dataset): Low <= {low:,.0f}, "
               f"Medium <= {high:,.0f}, High > {high:,.0f}")

    st.divider()
    st.subheader("Outlier Detection (IQR method)")
    out, q1, q3, lo, up = iqr_outliers(df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Outliers found", len(out))
    m2.metric("Q1", fmt_int(q1))
    m3.metric("Q3", fmt_int(q3))
    m4.metric("Upper limit", fmt_int(up))

    fig = px.box(df, x="boardings", points="outliers", title="Boardings Distribution & Outliers")
    fig.update_traces(marker_color=PRIMARY, line_color=PRIMARY)
    fig.update_layout(xaxis_title="Boardings per hour")
    show(layout(fig, 280))

    if len(out):
        tbl = out[["date", "hour", "boardings", "day_name"]].copy()
        tbl["date"] = tbl["date"].dt.date
        tbl = tbl.sort_values("boardings", ascending=False).rename(
            columns={"date": "Date", "hour": "Hour", "boardings": "Boardings", "day_name": "Day"})
        show(tbl, kind="table")


def tab_stations(sdf, summary, selected_range):
    start, end = selected_range
    sdf = sdf[(sdf["date"] >= start) & (sdf["date"] <= end)]
    if sdf.empty:
        st.warning("Selected date range me station data nahi mila.")
        return

    lines = sorted(sdf["line"].unique())
    pick = st.multiselect("Metro Line", lines, default=lines, format_func=lambda x: f"Line {x}")
    sdf = sdf[sdf["line"].isin(pick)]
    if sdf.empty:
        st.info("Kam se kam ek line select kijiye.")
        return

    avg = sdf.groupby("station")["boardings"].mean().sort_values(ascending=False)
    max_n = min(25, len(avg))
    if max_n > 5:
        top_n = st.slider("Top N stations", 5, max_n, min(10, max_n))
    else:
        top_n = max_n

    c1, c2 = st.columns(2)
    with c1:
        top = avg.head(top_n).sort_values().reset_index()
        top.columns = ["station", "avg_boardings"]
        fig = px.bar(top, x="avg_boardings", y="station", orientation="h",
                     color="avg_boardings", color_continuous_scale=T["scale_blue"],
                     title=f"Top {top_n} Busiest Stations (avg daily boardings)")
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Avg daily boardings", yaxis_title="")
        show(layout(fig, 60 + 34 * top_n))
    with c2:
        wk = sdf.groupby(["station", "day_type"])["boardings"].mean().unstack()
        if {"Weekday", "Weekend"} <= set(wk.columns):
            wk["ratio"] = wk["Weekend"] / wk["Weekday"]
            wk = wk.loc[avg.head(top_n).index].sort_values("ratio").reset_index()
            fig = px.bar(wk, x="ratio", y="station", orientation="h",
                         title="Weekend / Weekday Ratio (top stations)",
                         color="ratio", color_continuous_scale=T["scale_diverge"])
            fig.add_vline(x=1, line_dash="dash", line_color=T["muted"])
            fig.update_layout(coloraxis_showscale=False, xaxis_title="Ratio (1 = same demand)", yaxis_title="")
            show(layout(fig, 60 + 34 * top_n))
        else:
            st.info("Weekday/weekend comparison ke liye date range me dono type ke din chahiye.")

    st.subheader("Station trend")
    chosen = st.multiselect("Stations compare karein", list(avg.index), default=list(avg.index[:3]))
    if chosen:
        trend = sdf[sdf["station"].isin(chosen)].groupby(["date", "station"])["boardings"].sum().reset_index()
        fig = px.line(trend, x="date", y="boardings", color="station", markers=True,
                      title="Daily Boardings by Station")
        fig.update_layout(xaxis_title="Date", yaxis_title="Boardings", legend_title_text="")
        show(layout(fig, 400))

    with st.expander("Station summary table"):
        cols = ["canonical_station_name", "boardings_weekday", "boardings_weekend", "weekend_ratio", "days_observed"]
        tbl = summary[cols].rename(columns={
            "canonical_station_name": "Station", "boardings_weekday": "Weekday avg",
            "boardings_weekend": "Weekend avg", "weekend_ratio": "Weekend ratio",
            "days_observed": "Days observed"}).round(2)
        show(tbl.sort_values("Weekday avg", ascending=False), kind="table")


def tab_prediction(df):
    st.markdown("Trained **Random Forest** model - predict hourly passenger demand for any selected date.")
    if not MODEL_PATH.exists():
        st.error(f"Model file nahi mili: `{MODEL_PATH}`. Pehle `ml/train_model.py` chalakar model train kijiye.")
        return

    default = df["date"].max() + pd.Timedelta(days=1)
    date = st.date_input("Prediction date", value=default.date())

    try:
        model = load_model()
        hours = sorted(df["hour"].unique())
        res = predict_for_date(model, date, hours)
    except Exception as exc:  # version mismatch, corrupt pkl, etc.
        st.error(f"Prediction fail hua: {exc}")
        st.caption("Agar scikit-learn version alag hai to `python -m TransitPulse.ml.train_model` se model dubara train karein.")
        return

    pk = res.loc[res["predicted_passengers"].idxmax()]
    m1, m2, m3 = st.columns(3)
    pred_total = res["predicted_passengers"].sum()
    m1.metric("Total predicted passengers", fmt_compact(pred_total),
              help=f"Exact total: {fmt_int(pred_total)} passengers")
    m2.metric("Predicted peak hour", fmt_hour(pk["hour"]))
    m3.metric("Peak hour passengers", fmt_int(pk["predicted_passengers"]))

    fig = px.bar(res, x="hour", y="predicted_passengers", title=f"Predicted Hourly Passengers - {date:%d %b %Y}",
                 color="predicted_passengers", color_continuous_scale=T["scale_blue"])
    fig.update_layout(xaxis=dict(dtick=1, title="Hour of day"), yaxis_title="Predicted passengers",
                      coloraxis_showscale=False)
    show(layout(fig))

    with st.expander("Prediction table"):
        show(res.rename(columns={"hour": "Hour", "predicted_passengers": "Predicted passengers"}), kind="table")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Metrolytics Dashboard", page_icon="🚇", layout="wide")

    # ----- Sidebar: brand + theme toggle (sabse pehle, taaki CSS sahi mode me lage) -----
    st.sidebar.title("🚇 Metrolytics")
    st.sidebar.caption("Turning Metro Data into Future Insights.")

    # Theme toggle top-right me (CSS se fixed position, Deploy button ke side)
    try:
        holder = st.container(key="theme_switch")
    except TypeError:  # purane Streamlit me container key support nahi
        holder = st.container()
    with holder:
        is_dark = st.toggle("🌙 Dark mode", value=True, key="theme_dark")
    apply_theme("dark" if is_dark else "light")
    inject_css()

    try:
        full = load_hourly()
    except Exception as exc:
        st.error(f"Dataset load nahi ho paya: {exc}")
        st.stop()

    low, high = crowd_thresholds(full)  # poore dataset se fixed thresholds

    # ----- Sidebar filters -----
    st.sidebar.divider()
    st.sidebar.header("Filters")

    dmin, dmax = full["date"].min().date(), full["date"].max().date()
    dr = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    if isinstance(dr, (tuple, list)):
        if len(dr) == 2:
            start, end = pd.to_datetime(dr[0]), pd.to_datetime(dr[1])
        elif len(dr) == 1:
            start = end = pd.to_datetime(dr[0])
        else:
            start, end = pd.to_datetime(dmin), pd.to_datetime(dmax)
    else:
        start = end = pd.to_datetime(dr)

    day_type = st.sidebar.radio("Day type", ["All", "Weekday", "Weekend"], horizontal=True)
    h_lo, h_hi = st.sidebar.slider("Hour range", 0, 23, (0, 23))

    df = full[(full["date"] >= start) & (full["date"] <= end) & full["hour"].between(h_lo, h_hi)]
    if day_type != "All":
        df = df[df["day_type"] == day_type]

    st.sidebar.divider()
    st.sidebar.caption(f"Records: {len(df):,} / {len(full):,}")
    st.sidebar.caption("Data: CMRL Hourly Ridership (partial records removed)")

    # ----- Header (emoji gradient ke bahar, taaki dikhe) -----
    st.markdown(
        '<div class="brand-title">🚇 <span class="grad">Metrolytics Dashboard</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Chennai Metro Intelligence – Analyze Demand, Monitor Crowd Levels & Predict Passenger Flow")

    if df.empty:
        st.warning("Selected filters ke liye koi data nahi mila. Filters badal kar dekhein.")
        st.stop()

    # ----- KPIs -----
    daily = df.groupby("date")["boardings"].sum()
    hourly_total = df.groupby("hour")["boardings"].sum()
    busiest = daily.idxmax()
    lowest = daily.idxmin()
    k1, k2, k3, k4, k5 = st.columns(5)
    total_pax = df["boardings"].sum()
    k1.metric("Total passengers", fmt_compact(total_pax),
              help=f"Exact total: {fmt_int(total_pax)} passengers")
    k2.metric("Avg boardings / hour", fmt_int(df["boardings"].mean()))
    k3.metric("Peak hour", fmt_hour(hourly_total.idxmax()))
    k4.metric("Busiest day", f"{busiest:%d %b}", f"{fmt_int(daily.max())} pax", delta_color="off")
    k5.metric("Quietest day", f"{lowest:%d %b}", f"{fmt_int(daily.min())} pax", delta_color="off")

    st.write("")

    # ----- Tabs -----
    tabs = st.tabs([
        "⬢ Overview", "◷ Hourly & Peak", "◫ Weekday vs Weekend",
        "▦ Heatmap", "◈ Crowd & Outliers", "◉ Stations", "📡 Prediction",
    ])
    with tabs[0]:
        tab_overview(df)
    with tabs[1]:
        tab_hourly(df)
    with tabs[2]:
        tab_weekday_weekend(df)
    with tabs[3]:
        tab_heatmap(df)
    with tabs[4]:
        tab_crowd_outliers(df, low, high)
    with tabs[5]:
        try:
            tab_stations(load_station_daily(), load_station_summary(), (start, end))
        except FileNotFoundError as exc:
            st.error(f"Station dataset nahi mila: {exc}")
    with tabs[6]:
        tab_prediction(full)

    st.divider()
    st.caption("Built with Streamlit | Metrolytics Dashboard by Charitra Yogi")


if __name__ == "__main__":
    main()
