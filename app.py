"""BDM capstone dashboard - furniture retail, 2025 (sample-data build).

An interactive view of the capstone analysis: revenue concentration (Pareto,
Lorenz, Gini), inventory (EOQ), delivery pricing and a Holt forecast.

This build ships with a synthetic sample dataset instead of the real capstone
workbook, so the dashboard runs and demos without the retailer's figures.

Run it with:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path(__file__).parent / "data" / "sample_sales_data.xlsx"

NAVY = "#1B2A4A"
GOLD = "#C79A3D"
TEAL = "#2E6E6E"
BURGUNDY = "#7A1F2B"
GRAY = "#6B7280"
GREEN = "#2E7D32"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# EOQ assumptions carried over from the capstone report: Rs 1,000 per order,
# holding cost 25% of unit cost, unit costs estimated per SKU.
ORDERING_COST = 1000.0
HOLDING_RATE = 0.25
UNIT_COST = {
    "Double Bed (Teak Wood)": 24128,
    "Dining Table (6-Seater)": 21906,
    "Sofa Set (5-Seater)": 18000,
    "Wardrobe (3-Door)": 15000,
    "Double Bed Mattress (Orthopedic)": 8000,
    "Dressing Table": 5828,
    "Center Table": 4000,
}
FREE_DELIVERY_KM = 40


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH, sheet_name="Cleaned_Sales_Data")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Payment_Clean"] = df["Payment_Method"].replace({"GPay": "UPI"})
    return df


def lakhs(x: float) -> str:
    return f"Rs {x / 100000:,.1f}L"


def gini(values: np.ndarray) -> float:
    v = np.sort(values)
    n = len(v)
    return float((2 * np.sum(np.arange(1, n + 1) * v) - (n + 1) * np.sum(v)) / (n * np.sum(v)))


def holt(y: np.ndarray, alpha: float = 0.35, beta: float = 0.15, steps: int = 6):
    """Holt's linear trend, the same parameters used in the capstone notebook."""
    level = y[0]
    trend = y[1] - y[0]
    for t in range(1, len(y)):
        last_level = level
        level = alpha * y[t] + (1 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1 - beta) * trend
    forecast = np.array([level + (h + 1) * trend for h in range(steps)])
    se = np.std(y - np.mean(y)) * 1.2
    band = np.array([1.96 * se * np.sqrt(h + 1) * 0.4 for h in range(steps)])
    return forecast, np.maximum(forecast - band, 0), forecast + band


def style(fig: go.Figure, height: int = 400, legend: bool = True, right_pad: int = 10) -> go.Figure:
    """Shared look: white panel, quiet grid, legend above the plot area."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=right_pad, t=72, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Helvetica, Arial, sans-serif", size=12),
        title=dict(y=0.97, x=0, xanchor="left"),
        showlegend=legend,
    )
    if legend:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#E5E7EB", zeroline=False)
    return fig


st.set_page_config(page_title="BDM capstone dashboard (sample data)", layout="wide")

st.info(
    "**Sample data.** Every row in the shipped workbook is synthetic, generated to demonstrate "
    "this dashboard. It is not the retailer's data and not the capstone dataset, so these figures "
    "will not match the capstone report. Place names are invented.",
    icon="\u2139\ufe0f",
)

df_all = load_data()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Furniture retail")
st.sidebar.caption("Synthetic sample data, Jan-Dec 2025. BDM capstone dashboard.")

categories = st.sidebar.multiselect(
    "Product category", sorted(df_all["Product_Category"].unique()), default=sorted(df_all["Product_Category"].unique())
)
locations = st.sidebar.multiselect("Location", sorted(df_all["Location"].unique()), default=[])
month_range = st.sidebar.slider("Months", 1, 12, (1, 12), format="%d")
payments = st.sidebar.multiselect(
    "Payment method", sorted(df_all["Payment_Clean"].unique()), default=sorted(df_all["Payment_Clean"].unique())
)

df = df_all[
    df_all["Product_Category"].isin(categories)
    & df_all["Payment_Clean"].isin(payments)
    & df_all["Month"].between(month_range[0], month_range[1])
]
if locations:
    df = df[df["Location"].isin(locations)]

if df.empty:
    st.warning("No transactions match those filters.")
    st.stop()

# ---------------------------------------------------------------- headline
st.title("Where the revenue comes from")
st.caption(
    f"{len(df):,} line items | {df['Transaction_ID'].nunique():,} transactions | "
    f"{df['Product_Name'].nunique()} products | {df['Location'].nunique()} locations"
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Revenue", lakhs(df["Total_Amount"].sum()))
c2.metric("Transactions", f"{df['Transaction_ID'].nunique():,}")
c3.metric("Units sold", f"{int(df['Quantity'].sum()):,}")
c4.metric("Average bill", f"Rs {df.groupby('Transaction_ID')['Bill_Amount_INR'].first().mean():,.0f}")
c5.metric("Avg delivery", f"{df['Delivery_Distance_km'].mean():.0f} km")

tab_rev, tab_conc, tab_inv, tab_del, tab_fc, tab_pay, tab_loyal = st.tabs(
    ["Revenue", "Concentration", "Products & inventory", "Delivery", "Forecast", "Payments", "Loyalty test"]
)

# ---------------------------------------------------------------- revenue
with tab_rev:
    cat = df.groupby("Product_Category")["Total_Amount"].sum().sort_values(ascending=False)
    cat_pct = cat / cat.sum() * 100
    cum_pct = cat_pct.cumsum()

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_bar(x=cat.index, y=cat.values / 100000, marker_color=NAVY, name="Revenue (Rs lakh)",
                    text=[f"{v/100000:.0f}L" for v in cat.values], textposition="outside")
        fig.add_scatter(
            x=cat.index, y=cum_pct.values, yaxis="y2", mode="lines+markers",
            line=dict(color=GOLD, width=2.5), marker=dict(size=8), name="Cumulative share",
        )
        style(fig, 400)
        fig.update_layout(
            title="Revenue by category, with cumulative share",
            yaxis=dict(title="Revenue (Rs lakh)"),
            yaxis2=dict(title="Cumulative %", overlaying="y", side="right",
                        range=[0, 110], tickvals=[0, 25, 50, 75, 100]),
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        monthly = df.groupby("Month")["Total_Amount"].sum() / 100000
        fig = go.Figure()
        fig.add_bar(x=[MONTHS[m - 1] for m in monthly.index], y=monthly.values,
                    marker_color=BURGUNDY, name="Revenue (Rs lakh)")
        fig.add_hline(y=monthly.mean(), line_dash="dash", line_color=NAVY)
        style(fig, 400)
        fig.update_layout(title="Monthly revenue, 2025", yaxis_title="Revenue (Rs lakh)")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Dashed line is the monthly average, {lakhs(monthly.mean() * 100000)}.")

    dow = df.groupby("DayOfWeek")["Total_Amount"].sum().reindex(DAYS).fillna(0) / 100000
    fig = go.Figure()
    fig.add_bar(
        x=DAYS, y=dow.values,
        marker_color=[BURGUNDY if d in ("Saturday", "Sunday") else TEAL for d in DAYS],
        name="Revenue (Rs lakh)",
    )
    style(fig, 380, legend=False)
    fig.update_layout(title="Revenue by day of week", yaxis_title="Revenue (Rs lakh)")
    st.plotly_chart(fig, width="stretch")
    weekend = dow[["Saturday", "Sunday"]].sum() / dow.sum() * 100
    st.caption(
        f"Saturday and Sunday carry {weekend:.0f}% of revenue in this selection. "
        "That gap is what the weekday loyalty offer is aimed at."
    )

# ---------------------------------------------------------------- concentration
with tab_conc:
    prod = df.groupby("Product_Name")["Total_Amount"].sum().sort_values(ascending=False)
    top5 = prod.head(5)
    share5 = top5.sum() / prod.sum() * 100
    g = gini(prod.values)

    left, right = st.columns([1, 1])
    with left:
        fig = go.Figure(
            go.Pie(
                labels=[f"{n} - {v/100000:.1f}L" for n, v in zip(top5.index, top5.values)],
                values=top5.values, hole=0.55, sort=False,
                marker=dict(colors=[NAVY, BURGUNDY, GOLD, TEAL, GRAY]),
                textinfo="percent", textposition="inside", insidetextorientation="horizontal",
            )
        )
        style(fig, 430)
        fig.update_layout(
            title=f"Top 5 products: {share5:.0f}% of revenue",
            legend=dict(orientation="v", x=1.0, xanchor="left", y=0.5, yanchor="middle",
                        font=dict(size=10), itemsizing="constant"),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Share of the filtered revenue, not of the top five.")

    with right:
        v = np.sort(prod.values)
        cum = np.insert(np.cumsum(v) / v.sum() * 100, 0, 0)
        x = np.linspace(0, 100, len(v) + 1)
        fig = go.Figure()
        fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash", color=GRAY),
                        name="Perfect equality")
        fig.add_scatter(x=x, y=cum, mode="lines", line=dict(color=BURGUNDY, width=2.5),
                        fill="tozeroy", fillcolor="rgba(122,31,43,0.12)", name="Lorenz curve")
        style(fig, 430)
        fig.update_layout(
            title=f"Lorenz curve of product revenue (Gini {g:.2f})",
            xaxis_title="Cumulative % of products, lowest to highest",
            yaxis_title="Cumulative % of revenue",
            xaxis=dict(range=[0, 100]),
            yaxis=dict(range=[0, 105]),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Across {df['Product_Name'].nunique()} products in view.")

    st.caption(
        f"The top 5 bring {share5:.0f}% of revenue and the Gini is {g:.2f}, so the catalogue is heavily "
        "concentrated. Stocking decisions on the long tail cost more than they earn."
    )
    st.dataframe(
        pd.DataFrame({
            "Revenue (Rs lakh)": (prod / 100000).round(2),
            "% of total": (prod / prod.sum() * 100).round(1),
        }),
        width="stretch",
    )

# ---------------------------------------------------------------- products
with tab_inv:
    agg = df.groupby("Product_Name").agg(
        Units=("Quantity", "sum"), Revenue=("Total_Amount", "sum"), Avg_Price=("Unit_Price", "mean")
    )
    vol = agg.sort_values("Units", ascending=False).head(10).reset_index()

    left, right = st.columns(2)
    with left:
        v = vol.iloc[::-1].copy()
        v["Label"] = v["Product_Name"].str.slice(0, 24).str.strip() + "..."
        fig = go.Figure()
        fig.add_bar(
            y=v["Label"], x=v["Units"], orientation="h", marker_color=NAVY,
            text=[f"Rs {r/100000:.1f}L revenue" for r in v["Revenue"]],
            textposition="outside", cliponaxis=False, name="Units sold",
        )
        style(fig, 430, legend=False, right_pad=110)
        fig.update_layout(
            title="Top 10 sellers by units, with the revenue each brings",
            xaxis_title="Units sold", xaxis=dict(range=[0, v["Units"].max() * 1.5]),
            margin=dict(l=210, r=110, t=72, b=10),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("High volume with low revenue is a footfall item; it earns its shelf space only if it pulls the bigger baskets.")

    with right:
        top7 = agg.sort_values("Revenue", ascending=False).head(7).reset_index()
        rows = []
        for r in top7.itertuples():
            cost = UNIT_COST.get(r.Product_Name, 10000)
            eoq = int(round(np.sqrt((2 * r.Units * ORDERING_COST) / (HOLDING_RATE * cost))))
            rows.append({
                "Product": r.Product_Name,
                "Annual units": int(r.Units),
                "EOQ (units)": eoq,
                "Orders / year": int(round(r.Units / max(1, eoq))),
            })
        st.markdown("**Economic order quantity, top 7 revenue SKUs**")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Rs 1,000 per order, 25% annual holding cost on the estimated unit cost. "
                   "Unit costs are assumptions from the capstone report, not supplier invoices.")

# ---------------------------------------------------------------- delivery
with tab_del:
    txn = df.groupby("Transaction_ID").agg(
        Distance=("Delivery_Distance_km", "first"), Bill=("Bill_Amount_INR", "first"), Location=("Location", "first")
    )
    bins = [0, 20, 40, 60, 80, 100, 150, 200, 260]
    labels = ["0-20", "20-40", "40-60", "60-80", "80-100", "100-150", "150-200", "200-260"]
    dist = pd.cut(txn["Distance"], bins=bins, labels=labels).value_counts().reindex(labels).fillna(0)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_bar(x=labels, y=dist.values, name="Transactions",
                    marker_color=[TEAL if i < 2 else BURGUNDY for i in range(len(labels))])
        fig.add_vline(x=1.5, line_dash="dash", line_color=GRAY,
                      annotation_text=f"{FREE_DELIVERY_KM} km free-delivery line", annotation_position="top right")
        style(fig, 420, legend=False)
        fig.update_layout(title="Transactions by delivery distance",
                          xaxis_title="km", yaxis_title="Transactions")
        st.plotly_chart(fig, width="stretch")

    with right:
        r = txn["Distance"].corr(txn["Bill"])
        fig = px.scatter(txn, x="Distance", y="Bill", opacity=0.45, color_discrete_sequence=[NAVY])
        m, b = np.polyfit(txn["Distance"], txn["Bill"], 1)
        xs = np.array([0, txn["Distance"].max()])
        fig.add_scatter(x=xs, y=m * xs + b, mode="lines", line=dict(color=BURGUNDY, width=2.5), name="Trend")
        style(fig, 420)
        fig.update_layout(
            title=f"Delivery distance against bill value (r = {r:.2f})",
            xaxis_title="Delivery distance (km)", yaxis_title="Bill amount (Rs)",
            legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(f"r = {r:.2f}. Distance does not predict a bigger basket, so the cost sits in the trip.")

    loc = df.groupby("Location").agg(Revenue=("Total_Amount", "sum"), AvgDist=("Delivery_Distance_km", "mean"))
    loc = loc.sort_values("Revenue", ascending=False).head(15).iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=loc.index, x=loc["Revenue"] / 100000, orientation="h", marker_color=NAVY,
                text=[f"{v/100000:.1f}L (avg {d:.0f} km)" for v, d in zip(loc["Revenue"], loc["AvgDist"])],
                textposition="outside", cliponaxis=False, name="Revenue (Rs lakh)")
    style(fig, 520, legend=False, right_pad=120)
    fig.update_layout(title="Top 15 locations by revenue, with average delivery distance",
                      xaxis_title="Revenue (Rs lakh)",
                      xaxis=dict(range=[0, loc["Revenue"].max() / 100000 * 1.45]))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Proposed tiered delivery pricing**")
    bands = ["40-80 km", "80-150 km", "150-260 km"]
    fig = go.Figure()
    fig.add_bar(x=bands, y=[15, 15, 15], name="Current (Rs/km beyond 40 km)", marker_color=GRAY)
    fig.add_bar(x=bands, y=[15, 18, 18], name="Proposed (Rs/km beyond 40 km)", marker_color=BURGUNDY)
    style(fig, 340)
    fig.update_layout(barmode="group", yaxis_title="Rs per km beyond 40 km")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- forecast
with tab_fc:
    monthly = (df.groupby("Month")["Total_Amount"].sum() / 100000).reindex(range(1, 13)).dropna()
    if len(monthly) < 3:
        st.info("Pick at least three months to fit the forecast.")
    else:
        fc, lo, hi = holt(monthly.values)
        hist_x = [MONTHS[m - 1] for m in monthly.index]
        fut_x = ["Jan 26", "Feb 26", "Mar 26", "Apr 26", "May 26", "Jun 26"]
        fig = go.Figure()
        fig.add_scatter(x=hist_x, y=monthly.values, mode="lines+markers",
                        line=dict(color=NAVY, width=2.2), name="Actual 2025")
        fig.add_scatter(x=[hist_x[-1]] + fut_x, y=[monthly.values[-1]] + list(fc), mode="lines+markers",
                        line=dict(color=BURGUNDY, width=2.2, dash="dash"), name="Holt forecast")
        fig.add_scatter(x=fut_x + fut_x[::-1], y=list(hi) + list(lo[::-1]), fill="toself", mode="lines",
                        fillcolor="rgba(122,31,43,0.15)", line=dict(width=0), name="95% band")
        style(fig, 440)
        fig.update_layout(title="Holt linear trend, H1 2026 projection", yaxis_title="Revenue (Rs lakh)")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Jan-Jun 2026 lands between {lakhs(lo[0]*100000)} and {lakhs(hi[-1]*100000)} a month. "
            "Alpha 0.35, beta 0.15, the same settings as the capstone notebook, and the band widens with the "
            "horizon because the model has one year of history."
        )

# ---------------------------------------------------------------- payments
with tab_pay:
    pay = df.groupby("Payment_Clean")["Total_Amount"].sum()
    cnt = df.groupby("Payment_Clean").size()
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Pie(labels=pay.index, values=pay.values, hole=0.5, sort=False,
                               marker=dict(colors=[NAVY, GOLD, TEAL, GRAY]),
                               textinfo="percent+label"))
        style(fig, 380, legend=False)
        fig.update_layout(title="Revenue by payment method (GPay counted as UPI)")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.dataframe(
            pd.DataFrame({
                "Transactions": cnt,
                "Revenue (Rs lakh)": (pay / 100000).round(2),
                "% of revenue": (pay / pay.sum() * 100).round(1),
            }),
            width="stretch",
        )

# ---------------------------------------------------------------- loyalty
with tab_loyal:
    weekday = df[df["DayOfWeek"].isin(DAYS[:5]) & (df["Payment_Clean"] == "UPI")]
    base = weekday["Total_Amount"].sum()
    enrolled = base * 0.50
    uplift = enrolled * 0.12
    reward = (enrolled + uplift) * 0.03
    margins = [0.25, 0.28, 0.317, 0.35, 0.40]
    net = [(uplift * m) - reward for m in margins]

    st.markdown("**UPI weekday loyalty offer: what it would have to clear**")
    k1, k2, k3 = st.columns(3)
    k1.metric("Weekday UPI revenue", lakhs(base))
    k2.metric("Incremental at 12% uplift, 50% uptake", lakhs(uplift))
    k3.metric("Reward cost at 3%", lakhs(reward))

    fig = go.Figure()
    fig.add_bar(x=[f"{m*100:.0f}% margin" for m in margins], y=net,
                marker_color=[BURGUNDY if v < 0 else GREEN for v in net], name="Year-1 net benefit",
                text=[f"{v/1000:+,.1f}k" for v in net], textposition="outside", cliponaxis=False)
    fig.add_hline(y=0, line_color="black", line_width=1)
    style(fig, 380, legend=False)
    fig.update_layout(title="Year-1 net benefit against gross margin assumption",
                      yaxis_title="Rs")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The offer only pays for itself above roughly a 30% blended gross margin, and that margin is "
        "unverified. That is the caveat the capstone report ends on."
      )
