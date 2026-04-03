import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="India Electricity Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_XLSX = Path(__file__).resolve().parent / "india_electricity_industry dataset.xlsx"
_EXCEL_KW = {"engine": "openpyxl"}

# --- Visual theme (Plotly) ---
CHART_COLORS = px.colors.qualitative.Bold + px.colors.qualitative.Vivid
SUNSET = px.colors.sequential.Sunset
VIRIDIS = px.colors.sequential.Viridis


def _chart_layout(fig, title=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.92)",
        plot_bgcolor="rgba(30, 41, 59, 0.55)",
        font=dict(color="#e2e8f0", size=13),
        title=dict(text=title, font=dict(size=18, color="#f8fafc")) if title else None,
        margin=dict(l=48, r=24, t=56 if title else 24, b=48),
        hoverlabel=dict(bgcolor="#1e293b", font_size=13),
        colorway=CHART_COLORS,
    )
    return fig


# ==========================================
# Data loading
# ==========================================
@st.cache_data
def load_data():
    df_yearly = pd.read_excel(
        DATA_XLSX, sheet_name="Year-wise Totals", skiprows=1, **_EXCEL_KW
    )
    df_source_ind = pd.read_excel(
        DATA_XLSX, sheet_name="Source x Industry 2024", skiprows=1, **_EXCEL_KW
    )
    df_summary = pd.read_excel(
        DATA_XLSX, sheet_name="Industry Summary 2024", skiprows=1, **_EXCEL_KW
    )
    df_raw = pd.read_excel(
        DATA_XLSX, sheet_name="Raw Dataset", skiprows=3, **_EXCEL_KW
    )
    for d in (df_yearly, df_source_ind, df_summary, df_raw):
        d.columns = d.columns.str.strip()
    df_yearly["Year"] = pd.to_numeric(df_yearly["Year"], errors="coerce")
    df_raw["Year"] = pd.to_numeric(df_raw["Year"], errors="coerce")
    return df_yearly, df_source_ind, df_summary, df_raw


df_yearly, df_source_ind, df_summary, df_raw = load_data()

SRC_COLS = [
    "Coal (BU)",
    "Hydro (BU)",
    "Natural Gas (BU)",
    "Nuclear (BU)",
    "Solar (BU)",
    "Wind (BU)",
    "Biomass (BU)",
    "Oil (BU)",
]
SRC_COLS_YEARLY = [c for c in SRC_COLS if c in df_yearly.columns]


def industry_bu_columns(df):
    skip = {"Total (BU)", "Total Consumption (BU)", "Total Industry (BU)"}
    return [
        c
        for c in df.columns
        if c.endswith("(BU)") and c not in skip and c not in SRC_COLS
    ]


IND_COLS_SUMMARY = industry_bu_columns(df_summary)
IDX_SOURCE_INDUSTRY = "Energy Source \\ Industry"


# ==========================================
# ML (national yearly)
# ==========================================
def run_ml_prediction(df):
    if "Type" not in df.columns or "Total (BU)" not in df.columns:
        return np.full(len(df), np.nan)
    df_hist = df[df["Type"].astype(str).str.strip().str.casefold() == "historical"].copy()
    if len(df_hist) < 2:
        return np.full(len(df), np.nan)
    X = torch.tensor(df_hist[["Year"]].values.astype(np.float32))
    y = torch.tensor(df_hist[["Total (BU)"]].values.astype(np.float32))
    X_mean, X_std = X.mean(), torch.clamp(X.std(), min=1e-6)
    y_mean, y_std = y.mean(), torch.clamp(y.std(), min=1e-6)
    X_n, y_n = (X - X_mean) / X_std, (y - y_mean) / y_std
    model = nn.Sequential(nn.Linear(1, 15), nn.ReLU(), nn.Linear(15, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    crit = nn.MSELoss()
    for _ in range(500):
        opt.zero_grad()
        crit(model(X_n), y_n).backward()
        opt.step()
    with torch.no_grad():
        X_all = torch.tensor(df[["Year"]].values.astype(np.float32))
        pred_n = model((X_all - X_mean) / X_std)
        return (pred_n * y_std + y_mean).numpy()


df_yearly = df_yearly.copy()
df_yearly["ML_Pred"] = np.asarray(run_ml_prediction(df_yearly)).ravel()


# ==========================================
# UI: global styles
# ==========================================
st.markdown(
    """
<style>
    .hero-box {
        background: linear-gradient(115deg, #0369a1 0%, #4f46e5 45%, #7c3aed 100%);
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 32px rgba(15, 23, 42, 0.35);
    }
    .hero-box h1 { margin: 0; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; }
    .hero-box p { margin: 0.5rem 0 0 0; opacity: 0.95; font-size: 1rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30,41,59,0.9), rgba(15,23,42,0.95));
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
    }
</style>
<div class="hero-box">
  <h1>India electricity analytics</h1>
  <p>Explore national, regional, state, industry, and energy-source views with interactive charts (BU = billion units).</p>
</div>
""",
    unsafe_allow_html=True,
)

# ==========================================
# Sidebar: view + filters
# ==========================================
VIEW_OPTIONS = {
    "Year-wise (national)": "year",
    "Industry-wise (by state)": "industry",
    "Energy source / sector": "sector",
    "State-wise profile": "state",
    "Region-wise comparison": "region",
    "National trends & ML forecast": "ml",
    "Source × industry matrix": "matrix",
}

view_label = st.sidebar.selectbox("Analysis view", list(VIEW_OPTIONS.keys()))
view_key = VIEW_OPTIONS[view_label]

STATE_ALL = "All states"
REGION_ALL = "All regions"

st.sidebar.markdown("---")
st.sidebar.caption("Filters narrow every view that supports them. Use “All” to see full comparisons.")

year_list = sorted(df_yearly["Year"].dropna().unique().astype(int).tolist())
default_year = 2024 if 2024 in year_list else year_list[-1]

sel_year = st.sidebar.select_slider(
    "Year (where applicable)",
    options=year_list,
    value=default_year,
)

states = sorted(df_summary["State"].dropna().astype(str).unique().tolist())
regions = sorted(df_summary["Region"].dropna().astype(str).unique().tolist())

sel_state = st.sidebar.selectbox(
    "State — show data for",
    [STATE_ALL] + states,
    index=0,
    help="Pick one state to restrict charts to that state only, or All states.",
)

sel_region = st.sidebar.selectbox(
    "Region — show data for",
    [REGION_ALL] + regions,
    index=0,
    help="Pick one region to restrict to those states, or All regions.",
)

sel_industry = st.sidebar.selectbox(
    "Industry — focus column",
    IND_COLS_SUMMARY,
    index=min(5, len(IND_COLS_SUMMARY) - 1),
    help="Primary industry metric for industry rankings and highlights elsewhere.",
)

_src_opts = [c for c in SRC_COLS_YEARLY if c in df_yearly.columns] or [
    c for c in SRC_COLS if c in df_raw.columns
]
sel_source_metric = st.sidebar.selectbox(
    "Energy source — focus metric",
    _src_opts or SRC_COLS,
    index=0,
    help="Primary source (BU) for time-series and highlights in sector/year views.",
)


def apply_summary_filters(df, state_sel, region_sel):
    """Restrict Industry Summary rows by state and/or region."""
    out = df.copy()
    if region_sel != REGION_ALL and "Region" in out.columns:
        out = out[out["Region"].astype(str) == region_sel]
    if state_sel != STATE_ALL and "State" in out.columns:
        out = out[out["State"].astype(str) == state_sel]
    return out


def apply_raw_filters(raw, state_sel, region_sel):
    """Restrict Raw Dataset rows by state and/or region."""
    out = raw.copy()
    if region_sel != REGION_ALL and "Region" in out.columns:
        out = out[out["Region"].astype(str) == region_sel]
    if state_sel != STATE_ALL and "State" in out.columns:
        out = out[out["State"].astype(str) == state_sel]
    return out


df_sum_f = apply_summary_filters(df_summary, sel_state, sel_region)
df_raw_f = apply_raw_filters(df_raw, sel_state, sel_region)

geo_active = sel_state != STATE_ALL or sel_region != REGION_ALL

color_scale = st.sidebar.selectbox(
    "Chart color scale",
    ["Sunset", "Viridis", "Plasma", "Turbo", "Blues"],
)


def scale_name():
    return {
        "Sunset": SUNSET,
        "Viridis": VIRIDIS,
        "Plasma": px.colors.sequential.Plasma,
        "Turbo": px.colors.sequential.Turbo,
        "Blues": px.colors.sequential.Blues,
    }[color_scale]


# ==========================================
# Main content by view
# ==========================================
def row_for_year(df, year):
    y = pd.to_numeric(df["Year"], errors="coerce")
    m = np.isclose(y, float(year), rtol=0, atol=0.51)
    sub = df.loc[m]
    if sub.empty and y.notna().any():
        sub = df.loc[y == y.max()]
    return sub


y_row = row_for_year(df_yearly, sel_year)

_filter_desc_parts = []
if sel_state != STATE_ALL:
    _filter_desc_parts.append(f"state **{sel_state}**")
if sel_region != REGION_ALL:
    _filter_desc_parts.append(f"region **{sel_region}**")
filter_desc = " · ".join(_filter_desc_parts) if _filter_desc_parts else "India (national / all areas)"


def raw_yearly_totals(raw_f):
    if raw_f.empty or "Year" not in raw_f.columns:
        return pd.DataFrame()
    col = "Total Consumption (BU)" if "Total Consumption (BU)" in raw_f.columns else None
    if not col:
        return pd.DataFrame()
    g = raw_f.groupby("Year", as_index=False)[col].sum()
    g = g.rename(columns={col: "Total (BU)"})
    return g.sort_values("Year")


def raw_source_mix_for_year(raw_f, year):
    use = [c for c in SRC_COLS if c in raw_f.columns]
    if raw_f.empty or not use:
        return None, []
    y = pd.to_numeric(raw_f["Year"], errors="coerce")
    sub = raw_f[np.isclose(y, float(year), rtol=0, atol=0.51)]
    if sub.empty:
        return None, use
    # DataFrame: pd.to_numeric does not accept multi-column frames; apply per column then sum rows
    vals = sub[use].apply(pd.to_numeric, errors="coerce").sum(axis=0)
    return vals, use


if view_key == "year":
    st.subheader("Year-wise picture")
    st.write(
        f"**Scope:** {filter_desc}. "
        f"Industry focus: **{sel_industry.replace(' (BU)', '')}**. "
        f"Source focus: **{sel_source_metric.replace(' (BU)', '')}**."
    )

    if geo_active:
        ts = raw_yearly_totals(df_raw_f)
        c1, c2, c3, c4 = st.columns(4)
        if not ts.empty:
            c1.metric("Years in filtered series", len(ts))
            last = ts.iloc[-1]
            c2.metric(f"Total ({int(last['Year'])})", f"{float(last['Total (BU)']):,.0f} BU")
        else:
            c1.metric("Filtered rows", len(df_raw_f))
        c3.metric("Selected year", str(sel_year))
        c4.metric("Focus source", sel_source_metric.replace(" (BU)", ""))

        tab1, tab2 = st.tabs(["Trend: total consumption (filtered)", f"Energy mix — {sel_year} (filtered)"])
        with tab1:
            if ts.empty:
                st.warning("No time series in Raw Dataset for this state/region filter.")
            else:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=ts["Year"],
                        y=ts["Total (BU)"],
                        name="Total (filtered)",
                        mode="lines+markers",
                        line=dict(color="#38bdf8", width=2),
                    )
                )
                if sel_source_metric in df_raw_f.columns:
                    by_y = df_raw_f.groupby("Year", as_index=False)[sel_source_metric].sum()
                    fig.add_trace(
                        go.Scatter(
                            x=by_y["Year"],
                            y=by_y[sel_source_metric],
                            name=sel_source_metric.replace(" (BU)", ""),
                            mode="lines+markers",
                            line=dict(color="#fbbf24", width=2, dash="dot"),
                            yaxis="y2",
                        )
                    )
                    fig.update_layout(
                        yaxis2=dict(
                            title=sel_source_metric,
                            overlaying="y",
                            side="right",
                            showgrid=False,
                        )
                    )
                _chart_layout(fig, "Totals from Raw Dataset (filtered area)")
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            vals, use_cols = raw_source_mix_for_year(df_raw_f, sel_year)
            if vals is None or not use_cols:
                st.warning("No source breakdown for this year / filter.")
            else:
                labels = [c.replace(" (BU)", "") for c in use_cols]
                cmap = {
                    lab: ("#f472b6" if use_cols[i] == sel_source_metric else px.colors.sequential.Sunset_r[i % 9])
                    for i, lab in enumerate(labels)
                }
                fig = px.bar(
                    x=vals.values,
                    y=labels,
                    orientation="h",
                    color=labels,
                    color_discrete_map=cmap,
                    labels={"x": "BU", "y": "Source"},
                )
                _chart_layout(fig, f"Energy sources — {sel_year} (highlight: {sel_source_metric})")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("National sheet (Year-wise Totals). Add a state or region filter to switch to Raw Dataset totals.")
        c1, c2, c3, c4 = st.columns(4)
        if not y_row.empty and "Total (BU)" in y_row.columns:
            tot = float(pd.to_numeric(y_row["Total (BU)"], errors="coerce").iloc[0])
            c1.metric("Total (national)", f"{tot:,.0f} BU")
        if not y_row.empty and "Renewable (%)" in y_row.columns:
            c2.metric("Renewable share", f"{float(y_row['Renewable (%)'].iloc[0]):.1f}%")
        if not y_row.empty and "Coal (%)" in y_row.columns:
            c3.metric("Coal share", f"{float(y_row['Coal (%)'].iloc[0]):.1f}%")
        c4.metric("Years in series", len(df_yearly))

        tab1, tab2 = st.tabs(["Trend: total consumption", f"Energy mix ({sel_year})"])
        with tab1:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_yearly["Year"],
                    y=df_yearly["Total (BU)"],
                    name="Actual / projected",
                    mode="lines+markers",
                    line=dict(color="#38bdf8", width=2),
                )
            )
            if df_yearly["ML_Pred"].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=df_yearly["Year"],
                        y=np.asarray(df_yearly["ML_Pred"]).ravel(),
                        name="ML fit",
                        line=dict(color="#f472b6", width=2, dash="dot"),
                    )
                )
            if sel_source_metric in df_yearly.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_yearly["Year"],
                        y=df_yearly[sel_source_metric],
                        name=sel_source_metric.replace(" (BU)", ""),
                        mode="lines+markers",
                        line=dict(color="#fbbf24", width=2, dash="dot"),
                        yaxis="y2",
                    )
                )
                fig.update_layout(
                    yaxis2=dict(
                        title=sel_source_metric,
                        overlaying="y",
                        side="right",
                        showgrid=False,
                    )
                )
            fig.add_vline(x=2024, line_dash="dash", line_color="#94a3b8", annotation_text="2024")
            _chart_layout(fig, "National total (BU) over time")
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            use_cols = [c for c in SRC_COLS_YEARLY if c in y_row.columns]
            if y_row.empty or not use_cols:
                st.warning("No source breakdown for this year.")
            else:
                vals = y_row[use_cols].iloc[0]
                labels = [c.replace(" (BU)", "") for c in use_cols]
                cmap = {
                    lab: ("#f472b6" if use_cols[i] == sel_source_metric else px.colors.sequential.Sunset_r[i % 9])
                    for i, lab in enumerate(labels)
                }
                fig = px.bar(
                    x=vals.values,
                    y=labels,
                    orientation="h",
                    color=labels,
                    color_discrete_map=cmap,
                    labels={"x": "BU", "y": "Source"},
                )
                _chart_layout(fig, f"Energy sources — {int(y_row['Year'].iloc[0])} (highlight: {sel_source_metric})")
                st.plotly_chart(fig, use_container_width=True)

elif view_key == "industry":
    st.subheader("Industry-wise comparison (filtered)")
    st.write(
        f"**Scope:** {filter_desc}. **Metric:** {sel_industry} (Industry Summary 2024)."
    )
    if df_sum_f.empty:
        st.warning("No rows match the current state + region filters.")
    else:
        sub = df_sum_f[["State", "Region", sel_industry]].copy()
        sub[sel_industry] = pd.to_numeric(sub[sel_industry], errors="coerce")
        sub = sub.dropna(subset=[sel_industry])
        sub = sub.sort_values(sel_industry, ascending=True)
        if len(sub) == 1:
            r = sub.iloc[0]
            m1, m2, m3 = st.columns(3)
            m1.metric("State", str(r["State"]))
            m2.metric("Region", str(r["Region"]))
            m3.metric(sel_industry.replace(" (BU)", ""), f"{float(r[sel_industry]):,.2f} BU")
        fig = px.bar(
            sub,
            x=sel_industry,
            y="State",
            color="Region",
            orientation="h",
            height=max(420, 14 * len(sub)),
        )
        _chart_layout(fig, f"{sel_industry.replace(' (BU)', '')} — states in current filter")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("Table (filtered)"):
            st.dataframe(
                sub.sort_values(sel_industry, ascending=False).reset_index(drop=True),
                use_container_width=True,
            )

elif view_key == "sector":
    st.subheader("Energy source / sector analytics")
    st.write(f"**Scope:** {filter_desc}. **Focus source:** {sel_source_metric}.")

    t1, t2 = st.tabs(
        [f"{sel_source_metric.replace(' (BU)', '')} over time", f"All sources — {sel_year}"]
    )
    with t1:
        if geo_active:
            if sel_source_metric not in df_raw_f.columns or df_raw_f.empty:
                st.warning("No data for this source under the current state/region filter.")
            else:
                by_y = df_raw_f.groupby("Year", as_index=False)[sel_source_metric].sum()
                fig = px.area(
                    by_y,
                    x="Year",
                    y=sel_source_metric,
                    color_discrete_sequence=["#22d3ee"],
                )
                _chart_layout(fig, sel_source_metric.replace(" (BU)", " — filtered trend"))
                st.plotly_chart(fig, use_container_width=True)
        else:
            fig = px.area(
                df_yearly,
                x="Year",
                y=sel_source_metric,
                color_discrete_sequence=["#22d3ee"],
            )
            _chart_layout(fig, sel_source_metric.replace(" (BU)", " — national trend"))
            st.plotly_chart(fig, use_container_width=True)
    with t2:
        if geo_active:
            vals, use_cols = raw_source_mix_for_year(df_raw_f, sel_year)
            if vals is None or not use_cols:
                st.warning("No source mix for this year / filter.")
            else:
                names = [c.replace(" (BU)", "") for c in use_cols]
                pull = [0.12 if c == sel_source_metric else 0 for c in use_cols]
                fig = px.pie(
                    values=vals.values,
                    names=names,
                    hole=0.45,
                    color_discrete_sequence=CHART_COLORS,
                )
                fig.update_traces(pull=pull, textposition="inside", textinfo="percent+label")
                _chart_layout(fig, f"Share by source (highlight pull: {sel_source_metric})")
                st.plotly_chart(fig, use_container_width=True)
        else:
            if y_row.empty:
                st.warning("No row for selected year.")
            else:
                use_cols = [c for c in SRC_COLS_YEARLY if c in y_row.columns]
                vals = y_row[use_cols].iloc[0]
                names = [c.replace(" (BU)", "") for c in use_cols]
                pull = [0.12 if c == sel_source_metric else 0 for c in use_cols]
                fig = px.pie(
                    values=vals.values,
                    names=names,
                    hole=0.45,
                    color_discrete_sequence=CHART_COLORS,
                )
                fig.update_traces(pull=pull, textposition="inside", textinfo="percent+label")
                _chart_layout(fig, "Share by source")
                st.plotly_chart(fig, use_container_width=True)

elif view_key == "state":
    st.subheader("State-wise profile")
    st.write(f"**Scope:** {filter_desc}. **Industry focus:** {sel_industry.replace(' (BU)', '')}.")

    if sel_state == STATE_ALL:
        st.info(
            "Choose **one state** in the sidebar (not “All states”) to see a full state profile. "
            "Below is the **filtered state list** matching your region filter."
        )
        show_cols = ["State", "Region", "Total (BU)", sel_industry]
        show_cols = [c for c in show_cols if c in df_sum_f.columns]
        if df_sum_f.empty:
            st.warning("No states match the current region filter.")
        else:
            disp = df_sum_f[show_cols].copy()
            if sel_industry in disp.columns:
                disp[sel_industry] = pd.to_numeric(disp[sel_industry], errors="coerce")
            if "Total (BU)" in disp.columns:
                disp["Total (BU)"] = pd.to_numeric(disp["Total (BU)"], errors="coerce")
            disp = disp.sort_values("Total (BU)", ascending=False, na_position="last")
            st.dataframe(
                disp,
                use_container_width=True,
                height=min(420, 40 + 28 * len(disp)),
            )
    else:
        row_df = df_sum_f[df_sum_f["State"].astype(str) == sel_state]
        if row_df.empty:
            st.error(
                f"No data for **{sel_state}** with the current region filter. "
                "Set region to “All regions” or pick a state inside that region."
            )
        else:
            row = row_df.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total (BU)", f"{float(pd.to_numeric(row.get('Total (BU)', 0), errors='coerce')):,.1f}")
            m2.metric("Renewable share", f"{float(pd.to_numeric(row.get('Renewable Share (%)', 0), errors='coerce')):.1f}%")
            m3.metric("Region", str(row.get("Region", "—")))
            if sel_industry in row.index:
                m4.metric(
                    sel_industry.replace(" (BU)", ""),
                    f"{float(pd.to_numeric(row[sel_industry], errors='coerce')):,.2f} BU",
                )

            inds = [c for c in IND_COLS_SUMMARY if c in row.index]
            vals = pd.to_numeric(row[inds], errors="coerce").sort_values(ascending=True)
            ylab = [v.replace(" (BU)", "") for v in vals.index]
            cmap = {
                lab: ("#f472b6" if inds[i] == sel_industry else px.colors.sequential.Viridis_r[i % 9])
                for i, lab in enumerate(ylab)
            }
            fig = px.bar(
                x=vals.values,
                y=ylab,
                orientation="h",
                color=ylab,
                color_discrete_map=cmap,
                labels={"x": "BU", "y": "Industry"},
            )
            _chart_layout(fig, f"Industries — {sel_state} (highlight: {sel_industry})")
            st.plotly_chart(fig, use_container_width=True)

            if "Total Consumption (BU)" in df_raw.columns and "Year" in df_raw.columns:
                ts = (
                    df_raw_f[df_raw_f["State"].astype(str) == sel_state]
                    .groupby("Year", as_index=False)["Total Consumption (BU)"]
                    .sum()
                )
                ts = ts.dropna(subset=["Year"])
                if not ts.empty:
                    fig_ts = px.line(
                        ts,
                        x="Year",
                        y="Total Consumption (BU)",
                        markers=True,
                        color_discrete_sequence=["#c084fc"],
                    )
                    _chart_layout(fig_ts, f"{sel_state}: total consumption (filtered raw records)")
                    st.plotly_chart(fig_ts, use_container_width=True)

elif view_key == "region":
    st.subheader("Region-wise comparison")
    st.write(
        f"**Scope:** {filter_desc}. Charts use **Industry Summary** rows after your state/region filters."
    )
    d = df_sum_f.copy()
    if d.empty:
        st.warning("No rows match the current state + region filters.")
    else:
        reg = d.groupby("Region", as_index=False)["Total (BU)"].sum()
        reg["Total (BU)"] = pd.to_numeric(reg["Total (BU)"], errors="coerce")
        fig = px.bar(
            reg.sort_values("Total (BU)", ascending=True),
            x="Total (BU)",
            y="Region",
            orientation="h",
            color="Total (BU)",
            color_continuous_scale=scale_name(),
        )
        _chart_layout(fig, "Total consumption by region (filtered)")
        st.plotly_chart(fig, use_container_width=True)

        if sel_region != REGION_ALL and not d.empty:
            st.write(f"States in **{sel_region}** (filtered)")
            rs = d[d["Region"] == sel_region].sort_values("Total (BU)", ascending=False)
            fig2 = px.treemap(
                rs,
                path=["Region", "State"],
                values="Total (BU)",
                color="Renewable Share (%)",
                color_continuous_scale=scale_name(),
            )
            _chart_layout(fig2)
            st.plotly_chart(fig2, use_container_width=True)
        elif sel_region == REGION_ALL and sel_state == STATE_ALL and len(reg) > 1:
            fig3 = px.treemap(
                d,
                path=["Region", "State"],
                values="Total (BU)",
                color="Renewable Share (%)",
                color_continuous_scale=scale_name(),
            )
            _chart_layout(fig3, "Region → state (filtered)")
            st.plotly_chart(fig3, use_container_width=True)

elif view_key == "ml":
    st.subheader("Trends & ML forecast")
    st.write(f"**Scope:** {filter_desc}.")

    if geo_active:
        ts = raw_yearly_totals(df_raw_f)
        st.caption(
            "ML training is **national** only (Year-wise Totals). Below is your **filtered** total from Raw Dataset."
        )
        if ts.empty:
            st.warning("No yearly totals for this filter in Raw Dataset.")
        else:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=ts["Year"],
                    y=ts["Total (BU)"],
                    name="Filtered total",
                    mode="lines+markers",
                    line=dict(color="#38bdf8", width=2),
                )
            )
            _chart_layout(fig, "Total (BU) over time — filtered area")
            st.plotly_chart(fig, use_container_width=True)

        if (
            not df_raw_f.empty
            and "Renewable Share (%)" in df_raw_f.columns
            and "Coal Share (%)" in df_raw_f.columns
        ):
            g = df_raw_f.groupby("Year", as_index=False).agg(
                {"Coal Share (%)": "mean", "Renewable Share (%)": "mean"}
            )
            fig2 = px.line(
                g,
                x="Year",
                y=["Coal Share (%)", "Renewable Share (%)"],
                color_discrete_map={"Coal Share (%)": "#fb923c", "Renewable Share (%)": "#4ade80"},
            )
            _chart_layout(fig2, "Mean coal vs renewable share (%) — filtered")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.write("Historical and projected **national** totals; ML fit uses **Historical** rows only.")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_yearly["Year"],
                y=df_yearly["Total (BU)"],
                name="Series",
                mode="markers",
                marker=dict(size=8, color="#38bdf8"),
            )
        )
        if df_yearly["ML_Pred"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df_yearly["Year"],
                    y=np.asarray(df_yearly["ML_Pred"]).ravel(),
                    name="ML prediction",
                    mode="lines",
                    line=dict(color="#f472b6", width=3),
                )
            )
        fig.add_vline(x=2024, line_dash="dash", line_color="#94a3b8")
        _chart_layout(fig, "National total (BU) vs ML overlay")
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.line(
            df_yearly,
            x="Year",
            y=["Coal (%)", "Renewable (%)"],
            color_discrete_map={"Coal (%)": "#fb923c", "Renewable (%)": "#4ade80"},
        )
        _chart_layout(fig2, "Coal vs renewable share (%) — national")
        st.plotly_chart(fig2, use_container_width=True)

else:  # matrix
    st.subheader("Source × industry matrix")
    st.write(
        f"**Industry focus:** {sel_industry.replace(' (BU)', '')} — matrix column is narrowed when the name matches the sheet."
    )
    if IDX_SOURCE_INDUSTRY not in df_source_ind.columns:
        st.error("Missing source/industry index column in workbook.")
    else:
        hm = df_source_ind.set_index(IDX_SOURCE_INDUSTRY).drop(
            "Total Source (BU)", axis=1, errors="ignore"
        )
        hm = hm.apply(pd.to_numeric, errors="coerce")
        ind_key = sel_industry.replace(" (BU)", "").strip()
        if ind_key in hm.columns:
            hm = hm[[ind_key]]
            fig = px.imshow(
                hm.T,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale=scale_name(),
                labels=dict(x="Energy source", y="Industry", color="BU"),
            )
            _chart_layout(fig, f"Sources × {ind_key} only")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Showing only the selected industry column. Pick another industry in the sidebar to switch.")
        else:
            st.caption(f"No column named “{ind_key}” in the matrix — showing full heatmap.")
            fig = px.imshow(
                hm,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale=scale_name(),
                labels=dict(x="Industry", y="Energy source", color="BU"),
            )
            _chart_layout(fig, "Cross-matrix (2024 sheet)")
            st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption(
    "Data: workbook sheets *Year-wise Totals*, *Industry Summary 2024*, *Source x Industry 2024*, and *Raw Dataset* (loaded for future filters). "
    "ML uses PyTorch on national historical rows."
)
