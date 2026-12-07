"""
Data Science Salaries Dashboard
--------------------------------
Single-screen Streamlit app: header, KPI strip and six charts, no scrolling
on a standard desktop display. Filters live in the sidebar.

Run with:  streamlit run app.py
"""

import html
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# CONFIG
# =============================================================================
CSV_FILE = "Latest_Data_Science_Salaries_CLEANED.csv"
TOP_N = 8                      # rows shown in the "top N" bar charts
MIN_RECORDS = 10               # minimum sample size for a group to be ranked
DEFAULT_CHART_HEIGHT = 245     # px; adjustable from the sidebar slider

EXP_ORDER = ["Entry", "Mid", "Senior", "Executive"]
SIZE_ORDER = ["Small", "Medium", "Large"]

# Palette
BG, CARD, BORDER, GRID = "#0B0F17", "#121A27", "#223049", "#1E2A3D"
TEXT, MUTED = "#E6EDF3", "#8FA3BF"
BLUE, SKY, TEAL, AMBER, INDIGO = "#4F9DFF", "#38BDF8", "#2DD4BF", "#F5B544", "#818CF8"
EXP_COLORS = {"Entry": "#5EEAD4", "Mid": SKY, "Senior": INDIGO, "Executive": AMBER}
FONT = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Classic diverging heatmap scale: cool blue = negative, light = zero, warm red = positive
HEAT_SCALE = [
    [0.00, "#2166AC"], [0.25, "#67A9CF"], [0.50, "#E8EDF3"],
    [0.75, "#F4A582"], [1.00, "#B2182B"],
]

st.set_page_config(
    page_title="Data Science Salaries Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# STYLING
# =============================================================================
STATIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: radial-gradient(1100px 520px at 12% -8%, #15233D 0%, #0B0F17 58%);
    font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}

/* Strip Streamlit chrome so everything fits on one screen */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { padding: 1.1rem 1.6rem 0.5rem 1.6rem; max-width: 100%; }
.block-container [data-testid="stVerticalBlock"] { gap: 0.65rem; }
div[data-testid="stHorizontalBlock"] { gap: 0.7rem; }
.stMarkdown p { margin: 0; }

/* Streamlit gives markdown blocks a negative bottom margin; this cancels it */
.top-wrap { padding-bottom: 1rem; }

/* Header */
.hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.7rem; }
.hdr-title { font-size: 1.65rem; font-weight: 800; color: #F1F5F9; letter-spacing: -0.02em; line-height: 1.15; }
.hdr-sub { font-size: 0.8rem; color: #8FA3BF; margin-top: 3px; }
.hdr-chip { display: flex; align-items: center; gap: 0.5rem; font-size: 0.78rem; color: #CBD5E1;
            background: #121A27; border: 1px solid #223049; border-radius: 999px; padding: 0.38rem 0.85rem; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #34D399; box-shadow: 0 0 8px #34D399; }

/* KPI strip */
.kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.7rem; }
.kpi { background: linear-gradient(180deg, #16202F 0%, #121A27 100%); border: 1px solid #223049;
       border-left: 3px solid var(--accent); border-radius: 14px; padding: 0.6rem 1rem; min-width: 0; }
.kpi-l { font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #8FA3BF; }
.kpi-v { font-size: 1.5rem; font-weight: 700; color: #F8FAFC; line-height: 1.25; white-space: nowrap;
         overflow: hidden; text-overflow: ellipsis; }
.kpi-s { font-size: 0.72rem; color: #8FA3BF; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Chart cards */
div[data-testid="stPlotlyChart"] { background: #121A27; border: 1px solid #223049; border-radius: 14px;
                                    padding: 6px 4px 2px 4px; box-shadow: 0 4px 18px rgba(0,0,0,0.25); }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0F1623; border-right: 1px solid #1B2638; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.7rem; }
[data-testid="stSidebarHeader"] { padding: 0.6rem 1rem 0 1rem; height: 2.4rem; }
[data-testid="stSidebarUserContent"] { padding-top: 0.4rem; }
.sb-title { font-size: 0.95rem; font-weight: 700; color: #F1F5F9; }
.sb-note { font-size: 0.72rem; color: #8FA3BF; }
span[data-baseweb="tag"] { background-color: #1E3A5F !important; color: #D6E8FF !important; border-radius: 6px !important; }
</style>
"""

# =============================================================================
# DATA
# =============================================================================
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    path = Path(__file__).resolve().parent / CSV_FILE
    if not path.exists():
        path = Path(CSV_FILE)
    data = pd.read_csv(path)
    for col in ["Salary in USD", "Salary (Local Currency)", "Year"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Salary in USD", "Year"]).copy()
    data["Year"] = data["Year"].astype(int)
    return data


def ordered(values, preferred):
    """Known categories in their natural order first, any extras after."""
    present = set(values)
    return [v for v in preferred if v in present] + sorted(present - set(preferred))


df = load_data()

# =============================================================================
# SIDEBAR FILTERS  (an empty selection means "All")
# =============================================================================
FILTERS = {
    "f_year": "Year",
    "f_exp": "Experience Level",
    "f_size": "Company Size",
    "f_loc": "Company Location",
}
for _key in FILTERS:
    st.session_state.setdefault(_key, [])


def reset_filters():
    for key in FILTERS:
        st.session_state[key] = []


with st.sidebar:
    st.markdown('<div class="sb-title">Filters</div>', unsafe_allow_html=True)
    st.multiselect("Year", sorted(df["Year"].unique().tolist()), key="f_year", placeholder="All years")
    st.multiselect("Experience level", ordered(df["Experience Level"], EXP_ORDER),
                   key="f_exp", placeholder="All levels")
    st.multiselect("Company size", ordered(df["Company Size"], SIZE_ORDER),
                   key="f_size", placeholder="All sizes")
    st.multiselect("Company location", sorted(df["Company Location"].dropna().unique()),
                   key="f_loc", placeholder="All locations")
    st.button("Reset filters", on_click=reset_filters)
    st.markdown('<div class="sb-title" style="margin-top:.4rem">Display</div>', unsafe_allow_html=True)
    chart_h = st.slider(
        "Chart height (px)", 200, 360, DEFAULT_CHART_HEIGHT, step=5, key="f_height",
        help="Lower it if you see a scrollbar, raise it if there is empty space at the bottom.",
    )

mask = pd.Series(True, index=df.index)
for key, col in FILTERS.items():
    if st.session_state[key]:
        mask &= df[col].isin(st.session_state[key])
fdf = df[mask]

with st.sidebar:
    st.download_button(
        "Download filtered data",
        data=fdf.to_csv(index=False).encode("utf-8"),
        file_name="salaries_filtered.csv",
        mime="text/csv",
    )
    st.markdown(
        f'<div class="sb-note">Source: Latest Data Science Salaries (cleaned)<br>'
        f'{len(df):,} records · all salaries in USD</div>',
        unsafe_allow_html=True,
    )

# =============================================================================
# HEADER + KPI STRIP
# =============================================================================
def usd(v: float) -> str:
    return f"${v:,.0f}"


def usd_k(v: float) -> str:
    return f"${v / 1000:,.0f}k"


def kpi(label: str, value: str, sub: str, accent: str) -> str:
    return (
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-l">{html.escape(label)}</div>'
        f'<div class="kpi-v">{html.escape(value)}</div>'
        f'<div class="kpi-s">{html.escape(sub)}</div></div>'
    )


def page_top(body_html: str) -> None:
    """Styles + header (+ KPIs) in ONE markdown block so no extra gap is added."""
    st.markdown(
        STATIC_CSS + "\n" + '<div class="top-wrap">' + body_html + "</div>",
        unsafe_allow_html=True,
    )


header_html = (
    '<div class="hdr"><div>'
    '<div class="hdr-title">Data Science Salaries</div>'
    f'<div class="hdr-sub">Global salary analysis · {df["Year"].min()}–{df["Year"].max()} · Data Analytics Project</div>'
    '</div>'
    f'<div class="hdr-chip"><span class="dot"></span>Showing {len(fdf):,} of {len(df):,} records</div>'
    '</div>'
)

if fdf.empty:
    page_top(header_html)
    st.warning("No records match the selected filters. Try widening them or press Reset filters.")
    st.stop()

salary = fdf["Salary in USD"]
top_row = fdf.loc[salary.idxmax()]
role_counts = fdf["Job Title"].value_counts()

kpi_html = '<div class="kpis">' + "".join([
    kpi("Total records", f"{len(fdf):,}",
        f"{fdf['Company Location'].nunique()} countries · {fdf['Job Title'].nunique()} job titles", BLUE),
    kpi("Average salary", usd(salary.mean()), "USD per year", TEAL),
    kpi("Median salary", usd(salary.median()), "Typical salary (50th percentile)", SKY),
    kpi("Highest salary", usd(salary.max()), f"{top_row['Job Title']} · {top_row['Company Location']}", AMBER),
    kpi("Most common role", str(role_counts.index[0]),
        f"{role_counts.iloc[0] / len(fdf):.0%} of records", INDIGO),
]) + "</div>"

page_top(header_html + kpi_html)

# =============================================================================
# CHART HELPERS
# =============================================================================
PLOT_CONFIG = {"displayModeBar": False}
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig: go.Figure, key: str) -> None:
    """Render a Plotly figure full-width (works on old and new Streamlit)."""
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", key=key, theme=None, config=PLOT_CONFIG)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None, config=PLOT_CONFIG)


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, title: str, subtitle: str = "") -> go.Figure:
    """Apply the shared dark, card-friendly look to a figure."""
    sub = f"<br><span style='font-size:11px;color:{MUTED}'>{subtitle}</span>" if subtitle else ""
    fig.update_layout(
        template="plotly_dark",
        autosize=True,
        height=chart_h,
        margin=dict(l=10, r=14, t=62 if subtitle else 44, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=11),
        title=dict(text=f"<b>{title}</b>{sub}", x=0.02, xanchor="left", y=0.95, yanchor="top",
                   font=dict(size=14, color=TEXT)),
        hoverlabel=dict(bgcolor=BG, bordercolor=BORDER, font=dict(family=FONT, size=12, color=TEXT)),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    return fig


def short_label(name: str, limit: int = 26) -> str:
    """Compact axis label; the full name stays in the hover."""
    for long, abbr in (("Machine Learning", "ML"), ("Business Intelligence", "BI"),
                       ("Artificial Intelligence", "AI")):
        name = name.replace(long, abbr)
    return name if len(name) <= limit else name[: limit - 1] + "…"


def top_by_mean(data: pd.DataFrame, group_col: str, n: int, min_n: int):
    """Top-n groups by average salary among groups with enough records.
    Returned ascending so a horizontal bar chart shows the highest on top."""
    g = data.groupby(group_col)["Salary in USD"].agg(mean="mean", count="count").reset_index()
    pool = g[g["count"] >= min_n]
    used = min_n
    if pool.empty:           # heavy filtering: fall back to whatever is left
        pool, used = g, 1
    top = pool.sort_values("mean", ascending=False).head(n).sort_values("mean")
    return top, used


def ranked_bar(d: pd.DataFrame, group_col: str, c_low: str, c_high: str) -> go.Figure:
    names = d[group_col].tolist()
    fig = go.Figure(go.Bar(
        x=d["mean"], y=names, orientation="h",
        marker=dict(color=d["mean"], colorscale=[[0, c_low], [1, c_high]], cmin=0, line=dict(width=0)),
        text=[usd_k(v) for v in d["mean"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=TEXT, size=11),
        customdata=[[n, f"{c:,}"] for n, c in zip(names, d["count"])],
        hovertemplate="<b>%{customdata[0]}</b><br>Average salary: $%{x:,.0f}"
                      "<br>Records: %{customdata[1]}<extra></extra>",
    ))
    fig.update_xaxes(visible=False, range=[0, d["mean"].max() * 1.32])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11), tickmode="array",
                     tickvals=names, ticktext=[short_label(n) for n in names])
    return fig


# =============================================================================
# CHARTS
# =============================================================================
# 1. Average salary by job title ---------------------------------------------
jobs, jobs_min = top_by_mean(fdf, "Job Title", TOP_N, MIN_RECORDS)
fig_jobs = ranked_bar(jobs, "Job Title", "#2563EB", SKY)
style(fig_jobs, "Average Salary by Job Title", f"Top {len(jobs)} roles · min {jobs_min} records")

# 2. Salary trend by year ------------------------------------------------------
yr = fdf.groupby("Year")["Salary in USD"].agg(avg="mean", med="median", n="count").reset_index()
year_labels = [f"{y}<br>n={n:,}" for y, n in zip(yr["Year"], yr["n"])]
fig_year = go.Figure()
fig_year.add_trace(go.Scatter(
    x=year_labels, y=yr["avg"], name="Average", mode="lines+markers+text",
    line=dict(color=BLUE, width=3),
    marker=dict(size=9, color=BLUE, line=dict(color=CARD, width=2)),
    text=[usd_k(v) for v in yr["avg"]], textposition="top center", textfont=dict(color=TEXT, size=11),
    hovertemplate="Average: $%{y:,.0f}<extra></extra>"))
fig_year.add_trace(go.Scatter(
    x=year_labels, y=yr["med"], name="Median", mode="lines+markers",
    line=dict(color=TEAL, width=2, dash="dot"), marker=dict(size=6, color=TEAL),
    hovertemplate="Median: $%{y:,.0f}<extra></extra>"))
style(fig_year, "Salary Trend by Year",
      f"<span style='color:{BLUE}'>●</span> Average &nbsp; <span style='color:{TEAL}'>●</span> Median · n = records")
fig_year.update_xaxes(type="category", showgrid=False)
fig_year.update_yaxes(range=[min(yr["avg"].min(), yr["med"].min()) * 0.8, yr["avg"].max() * 1.14],
                      tickprefix="$", tickformat="~s")
fig_year.update_layout(hovermode="x unified")

# 3. Average salary by experience level --------------------------------------
levels = ordered(fdf["Experience Level"], EXP_ORDER)
exp = (fdf.groupby("Experience Level")["Salary in USD"]
         .agg(mean="mean", n="count").reindex(levels).reset_index())
fig_exp = go.Figure(go.Bar(
    x=[f"{lvl}<br>n={n:,}" for lvl, n in zip(exp["Experience Level"], exp["n"])],
    y=exp["mean"],
    marker=dict(color=[EXP_COLORS.get(lvl, BLUE) for lvl in exp["Experience Level"]], line=dict(width=0)),
    text=[usd_k(v) for v in exp["mean"]], textposition="outside", cliponaxis=False,
    textfont=dict(color=TEXT, size=12),
    customdata=[[lvl, f"{n:,}"] for lvl, n in zip(exp["Experience Level"], exp["n"])],
    hovertemplate="<b>%{customdata[0]}</b><br>Average salary: $%{y:,.0f}"
                  "<br>Records: %{customdata[1]}<extra></extra>",
    width=0.55,
))
style(fig_exp, "Average Salary by Experience Level", "Average annual salary · n = records")
fig_exp.update_xaxes(showgrid=False, type="category")
fig_exp.update_yaxes(range=[0, exp["mean"].max() * 1.2], tickprefix="$", tickformat="~s")

# 4. Salary distribution --------------------------------------------------------
BIN = 12500
median_salary = salary.median()
x_end = int(np.ceil((salary.max() + 1) / BIN) * BIN)
counts, _ = np.histogram(salary, bins=np.arange(0, x_end + BIN, BIN))
tick_step = 100_000 if x_end > 250_000 else 50_000
tick_vals = list(range(tick_step, x_end + 1, tick_step))

fig_dist = go.Figure(go.Histogram(
    x=salary, xbins=dict(start=0, end=x_end, size=BIN),
    marker=dict(color=BLUE, line=dict(color=CARD, width=0.8)), opacity=0.95,
    hovertemplate="Salary: %{x}<br>Records: %{y:,}<extra></extra>"))
fig_dist.add_vline(
    x=median_salary, line=dict(color=AMBER, width=2, dash="dash"),
    annotation_text=f"Median {usd_k(median_salary)}", annotation_position="top right",
    annotation_font=dict(color=AMBER, size=11))
style(fig_dist, "Salary Distribution", "Number of records by annual salary (USD)")
fig_dist.update_layout(bargap=0.04)
fig_dist.update_xaxes(range=[0, x_end], showgrid=False, tickmode="array",
                      tickvals=tick_vals, ticktext=[usd_k(v) for v in tick_vals])
fig_dist.update_yaxes(range=[0, max(counts.max(), 1) * 1.25])

# 5. Average salary by company location -----------------------------------------
locs, locs_min = top_by_mean(fdf, "Company Location", TOP_N, MIN_RECORDS)
fig_loc = ranked_bar(locs, "Company Location", "#0D9488", "#5EEAD4")
style(fig_loc, "Average Salary by Company Location", f"Top {len(locs)} countries · min {locs_min} records")

# 6. Correlation heatmap ---------------------------------------------------------
corr_src = pd.DataFrame({
    "Salary": fdf["Salary in USD"],
    "Experience": fdf["Experience Level"].map({"Entry": 1, "Mid": 2, "Senior": 3, "Executive": 4}),
    "Size": fdf["Company Size"].map({"Small": 1, "Medium": 2, "Large": 3}),
    "Year": fdf["Year"],
})
corr = corr_src.corr(method="spearman")
names = corr.columns.tolist()
fig_corr = go.Figure(go.Heatmap(
    z=corr.values, x=names, y=names, colorscale=HEAT_SCALE, zmin=-1, zmax=1,
    xgap=2, ygap=2, hoverongaps=False,
    colorbar=dict(thickness=9, len=0.85, outlinewidth=0, tickvals=[-1, 0, 1],
                  tickfont=dict(size=10, color=MUTED)),
    hovertemplate="%{y} × %{x}<br>Spearman ρ = %{z:.2f}<extra></extra>"))
for i, row_name in enumerate(names):          # per-cell label, dark on light tiles, white on strong tiles
    for j, col_name in enumerate(names):
        v = corr.iat[i, j]
        if np.isnan(v):
            label, font_color = "–", MUTED
        else:
            label, font_color = f"{v:.2f}", ("#FFFFFF" if abs(v) >= 0.6 else "#0B0F17")
        fig_corr.add_annotation(x=col_name, y=row_name, text=label, showarrow=False,
                                font=dict(size=12, color=font_color, family=FONT))
style(fig_corr, "Correlation Heatmap", "Spearman ρ · blue = negative, red = positive")
fig_corr.update_xaxes(showgrid=False, side="bottom")
fig_corr.update_yaxes(showgrid=False, autorange="reversed")

# =============================================================================
# LAYOUT: 3 x 2 grid
# =============================================================================
row1 = st.columns(3)
row2 = st.columns(3)

with row1[0]:
    show(fig_jobs, "chart_jobs")
with row1[1]:
    show(fig_year, "chart_year")
with row1[2]:
    show(fig_exp, "chart_experience")
with row2[0]:
    show(fig_dist, "chart_distribution")
with row2[1]:
    show(fig_loc, "chart_location")
with row2[2]:
    show(fig_corr, "chart_correlation")
