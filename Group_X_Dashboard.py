"""
Group X: Olist E-Commerce Dashboard (Plotly Dash)
Run:  pip install -r requirements.txt
      python Group_X_Dashboard.py     ->  open http://127.0.0.1:8050
Loads Group_X_Dataset.csv or builds it from Olist source CSVs in archive/ or olist_data/.
"""
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    APP_DIR / "Group_X_Dataset.csv",
    APP_DIR / "olist_customers_dataset.csv" / "Group_X_Dataset.csv",
]
RAW_DATA_DIRS = [APP_DIR / "olist_data", APP_DIR / "archive"]
REQUIRED_COLUMNS = {
    "order_purchase_timestamp", "purchase_month", "order_status", "customer_state",
    "product_category", "price", "payment_type", "order_id", "review_score",
    "delivery_days", "customer_city", "freight_value",
}
RAW_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "product_category_name_translation.csv",
]

def build_from_raw_data(folder):
    dates = [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]
    orders = pd.read_csv(folder / "olist_orders_dataset.csv", parse_dates=dates)
    items = pd.read_csv(folder / "olist_order_items_dataset.csv")
    customers = pd.read_csv(folder / "olist_customers_dataset.csv")
    products = pd.read_csv(folder / "olist_products_dataset.csv")
    payments = pd.read_csv(folder / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(folder / "olist_order_reviews_dataset.csv")
    translations = pd.read_csv(folder / "product_category_name_translation.csv")

    payments = payments.groupby("order_id").agg(
        payment_type=("payment_type", lambda values: values.mode().iat[0]),
        payment_installments=("payment_installments", "max"),
        payment_value=("payment_value", "sum"),
    ).reset_index()
    reviews = reviews.groupby("order_id").agg(
        review_score=("review_score", "mean")
    ).reset_index()

    frame = (items.merge(orders, on="order_id", how="left")
             .merge(customers, on="customer_id", how="left")
             .merge(products, on="product_id", how="left")
             .merge(translations, on="product_category_name", how="left")
             .merge(payments, on="order_id", how="left")
             .merge(reviews, on="order_id", how="left"))
    frame["product_category"] = frame["product_category_name_english"].fillna(
        frame["product_category_name"]
    )
    frame["delivery_days"] = (
        frame["order_delivered_customer_date"] - frame["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    frame["purchase_month"] = (
        frame["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    )
    return frame.drop(columns=["product_category_name_english"])

df = None
DATA_ERROR = None
DATA = None
for data_path in DATA_CANDIDATES:
    if not data_path.is_file():
        continue
    try:
        candidate = pd.read_csv(data_path)
    except pd.errors.ParserError as exc:
        DATA_ERROR = f"Could not read {data_path}: {exc}"
        continue
    missing_columns = sorted(REQUIRED_COLUMNS.difference(candidate.columns))
    if not missing_columns:
        df = candidate
        DATA = data_path
        break
    DATA_ERROR = (
        f"{data_path} is not the merged dashboard dataset; it is missing required "
        f"columns: {', '.join(missing_columns)}."
    )

if df is None:
    for data_dir in RAW_DATA_DIRS:
        missing_files = [name for name in RAW_FILES if not (data_dir / name).is_file()]
        if missing_files:
            continue
        df = build_from_raw_data(data_dir)
        DATA = data_dir
        DATA_ERROR = None
        break

if df is None:
    if DATA_ERROR is None:
        DATA_ERROR = (
            "Dashboard data is missing. Add Group_X_Dataset.csv beside this script, "
            "or place all seven original Olist CSVs in archive/ or olist_data/."
        )
    df = pd.DataFrame(columns=[
        "order_purchase_timestamp", "purchase_month", "order_status", "customer_state",
        "product_category", "price", "payment_type", "order_id", "review_score",
        "delivery_days", "customer_city", "year",
    ])
else:
    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"], errors="coerce"
    )
    df["purchase_month"] = pd.to_datetime(df["purchase_month"], errors="coerce")
    df = df[~df.order_status.isin(["canceled", "unavailable"])].copy()
    df["year"] = df.order_purchase_timestamp.dt.year

STATES = sorted(df.customer_state.dropna().unique())
CATS = df.groupby("product_category").price.sum().nlargest(30).index.tolist() if not df.empty else []
PAYS = sorted(df.payment_type.dropna().unique())
YEARS = sorted(df.year.dropna().unique().astype(int))

def filter_df(years, states, cats, pays):
    d = df
    if years: d = d[d.year.isin(years)]
    if states: d = d[d.customer_state.isin(states)]
    if cats: d = d[d.product_category.isin(cats)]
    if pays: d = d[d.payment_type.isin(pays)]
    return d

def empty(title):
    f = go.Figure(); f.update_layout(title=title, template="plotly_white",
        annotations=[dict(text="No data for the selected filters", showarrow=False)])
    return f

def build_figures(d):
    if d.empty:
        return ["0", "0", "0", "n/a"] + [
            empty(f"Q{i}") for i in range(1, 8)
        ]
    # KPIs
    k_rev = f"{d.price.sum():,.0f} BRL"; k_ord = f"{d.order_id.nunique():,}"
    k_aov = f"{d.price.sum()/d.order_id.nunique():,.0f} BRL"
    k_rev_score = f"{d.review_score.mean():.2f} / 5" if d.review_score.notna().any() else "n/a"

    # Q2 trend
    m = d.groupby("purchase_month").agg(revenue=("price", "sum"), orders=("order_id", "nunique"))
    m = m[m.orders >= 30]
    f2 = px.line(m.reset_index(), x="purchase_month", y="revenue", markers=True,
                 title="Q2: Monthly revenue trend",
                 labels={"purchase_month": "Month", "revenue": "Revenue (BRL)"}, template="plotly_white")

    # Q3 category x state heatmap (column %)
    tc = d.product_category.value_counts().head(10).index; ts = d.customer_state.value_counts().head(10).index
    sub = d[d.product_category.isin(tc) & d.customer_state.isin(ts)]
    if sub.empty: f3 = empty("Q3: Category mix by state")
    else:
        ct = pd.crosstab(sub.product_category, sub.customer_state); ct = ct.div(ct.sum(axis=0), axis=1) * 100
        f3 = px.imshow(ct.round(1), text_auto=".0f", aspect="auto", color_continuous_scale="YlGnBu",
                       title="Q3: Category mix by state (% of state's items)",
                       labels={"x": "Customer state", "y": "Product category", "color": "% of items"})

    # Q4 treemap drill-down
    lvl = d.groupby(["customer_state", "customer_city", "product_category"], as_index=False).price.sum()
    st_top = d.groupby("customer_state").price.sum().nlargest(6).index
    lvl = lvl[lvl.customer_state.isin(st_top)]
    city_top = (lvl.groupby(["customer_state", "customer_city"]).price.sum().reset_index()
                .sort_values("price", ascending=False).groupby("customer_state").head(4))
    lvl = lvl.merge(city_top[["customer_state", "customer_city"]], on=["customer_state", "customer_city"])
    lvl = lvl.sort_values("price", ascending=False).groupby(["customer_state", "customer_city"]).head(5)
    f4 = px.treemap(lvl, path=[px.Constant("All"), "customer_state", "customer_city", "product_category"],
                    values="price", color="price", color_continuous_scale="Blues",
                    title="Q4: Revenue drill-down: state > city > category (click to zoom)")

    # Q5 delivery days vs review
    r = d.dropna(subset=["delivery_days", "review_score"]); r = r[r.delivery_days <= 40]
    if len(r) < 10: f5 = empty("Q5: Delivery time vs review score")
    else:
        g = r.assign(day=r.delivery_days.round()).groupby("day").review_score.agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= 5]
        f5 = px.scatter(g, x="day", y="mean", size="size", title="Q5: Longer delivery, lower reviews",
                        labels={"day": "Delivery time (days)", "mean": "Average review score", "size": "Items"},
                        template="plotly_white")
        if len(g) >= 3:
            b, a = np.polyfit(r.delivery_days, r.review_score, 1); xs = np.array([g.day.min(), g.day.max()])
            f5.add_trace(go.Scatter(x=xs, y=a + b * xs, mode="lines", name=f"Trend ({b:.3f}/day)", line=dict(color="red")))

    # Q6 peak-month drivers
    monthly = d.groupby("purchase_month").agg(
        revenue=("price", "sum"), orders=("order_id", "nunique")
    )
    monthly = monthly[monthly.orders >= 30]
    if len(monthly) < 2:
        f6 = empty("Q6: What drove the peak month?")
    else:
        peak_month = monthly.revenue.idxmax()
        peak = d[d.purchase_month == peak_month]
        rest = d[d.purchase_month != peak_month]
        peak_revenue = peak.price.sum()
        rest_revenue = rest.price.sum()
        if rest.empty or peak_revenue <= 0 or rest_revenue <= 0:
            f6 = empty("Q6: What drove the peak month?")
        else:
            peak_share = peak.groupby("product_category").price.sum() / peak_revenue
            rest_share = rest.groupby("product_category").price.sum() / rest_revenue
            share_change = (peak_share.subtract(rest_share, fill_value=0) * 100)
            highlighted = pd.concat([
                share_change.nlargest(5), share_change.nsmallest(5)
            ]).loc[lambda values: ~values.index.duplicated(keep="first")].sort_values()
            other_months = monthly.drop(index=peak_month)
            order_index = monthly.loc[peak_month, "orders"] / other_months.orders.mean()
            peak_aov = monthly.loc[peak_month, "revenue"] / monthly.loc[peak_month, "orders"]
            other_aov = other_months.revenue / other_months.orders
            aov_index = peak_aov / other_aov.mean()
            f6 = px.bar(
                highlighted, x=highlighted.values, y=highlighted.index,
                orientation="h", title=(
                    f"Q6: Category mix in peak month ({peak_month:%b %Y})"
                    f"<br><sup>Orders {order_index:.1f}x and AOV {aov_index:.1f}x typical month</sup>"
                ),
                labels={"x": "Change in revenue share vs other months (percentage points)",
                        "y": "Product category"},
                template="plotly_white",
            )
            f6.add_vline(x=0, line_color="gray", line_width=1)

    # Q7 state delivery time and freight burden
    state_stats = d.groupby("customer_state").agg(
        orders=("order_id", "nunique"),
        revenue=("price", "sum"),
        freight=("freight_value", "sum"),
        delivery_days=("delivery_days", "mean"),
        review=("review_score", "mean"),
    )
    state_stats["freight_share_%"] = state_stats.freight / state_stats.revenue * 100
    state_stats = state_stats[state_stats.orders >= 100].reset_index()
    state_stats = state_stats.dropna(subset=["delivery_days", "freight_share_%"])
    if state_stats.empty:
        f7 = empty("Q7: Do remote states pay more and wait longer?")
    else:
        f7 = px.scatter(
            state_stats, x="delivery_days", y="freight_share_%",
            size="orders", color="review",
            hover_name="customer_state", color_continuous_scale="RdYlGn",
            title="Q7: Do remote states pay more and wait longer?",
            labels={
                "delivery_days": "Average delivery time (days)",
                "freight_share_%": "Freight as % of item price",
                "review": "Average review score",
                "orders": "Orders",
            },
            template="plotly_white",
        )

    # Q1 price distribution
    p = d.price[d.price <= d.price.quantile(.99)]
    f1 = px.histogram(p, nbins=50, title="Q1: Item price distribution (up to 99th percentile)",
                      labels={"value": "Price (BRL)", "count": "Items"}, template="plotly_white")
    f1.update_layout(xaxis_title="Price (BRL)", yaxis_title="Number of items", showlegend=False)
    for f, xt, yt in [(f2, "Month", "Revenue (BRL)"), (f5, "Delivery time (days)", "Average review score")]:
        f.update_layout(xaxis_title=xt, yaxis_title=yt)
    return [k_rev, k_ord, k_aov, k_rev_score, f1, f2, f3, f4, f5, f6, f7]

def kpi(label, id_):
    return html.Div([
        html.Div(label, className="kpi-label"),
        html.Div(id=id_, className="kpi-value"),
        html.Div("Current filter selection", className="kpi-caption"),
    ], className="kpi-card")

def drop(label, id_, opts, w):
    return html.Div([
        html.Label(label, className="filter-label"),
        dcc.Dropdown(id=id_, options=opts, multi=True, placeholder="All", className="filter-dropdown"),
    ], className="filter-field", style={"--filter-width": str(w)})

app = Dash(__name__); app.title = "Olist E-Commerce Dashboard"
app.layout = html.Div(className="dashboard-shell", children=[
    html.Header(className="dashboard-header", children=[
        html.Div(className="header-copy", children=[
            html.Div("OLIST E-COMMERCE  /  BUSINESS INSIGHTS", className="header-eyebrow"),
            html.H1("Performance dashboard", className="header-title"),
            html.P(
                "Seven views into sales trends, customer behavior, and regional delivery.",
                className="header-description",
            ),
        ]),
        html.Div(className="header-badges", children=[
            html.Span("INTERACTIVE REPORT", className="header-badge"),
            html.Span("7 QUESTIONS", className="header-badge header-badge-accent"),
        ]),
    ]),
    html.Main(className="dashboard-main", children=[
        html.Div(DATA_ERROR, className="data-warning") if DATA_ERROR else html.Div(),
        html.Section(className="filter-panel", children=[
            html.Div(className="section-heading filter-heading", children=[
                html.Div([
                    html.Div("REFINE THE VIEW", className="section-eyebrow"),
                    html.H2("Explore the data", className="section-title"),
                ]),
                html.Div("Filters apply to every chart", className="section-note"),
            ]),
            html.Div([
                drop("Year", "f-year", [{"label": str(y), "value": y} for y in YEARS], 1),
                drop("State", "f-state", STATES, 1),
                drop("Category · top 30", "f-cat", CATS, 1.5),
                drop("Payment type", "f-pay", PAYS, 1),
            ], className="filter-grid"),
        ]),
        html.Section(className="kpi-grid", children=[
            kpi("Revenue", "k-rev"),
            kpi("Orders", "k-ord"),
            kpi("Average order value", "k-aov"),
            kpi("Average review", "k-score"),
        ]),
        html.Section(className="charts-section", children=[
            html.Nav(className="question-nav", children=[
                html.Span("JUMP TO", className="question-nav-label"),
                *[
                    html.A(f"Q{i}", href=f"#chart-q{i}", className="question-link")
                    for i in range(1, 8)
                ],
            ]),
            html.Div(className="section-heading charts-heading", children=[
                html.Div([
                    html.Div("QUESTION BY QUESTION", className="section-eyebrow"),
                    html.H2("Business insights", className="section-title"),
                ]),
                html.Div("7 analytical views", className="section-note"),
            ]),
            html.Div([
                html.Div(
                    dcc.Graph(
                        id=f"g-q{i}",
                        config={"displayModeBar": False, "responsive": True},
                        className="question-graph",
                    ),
                    className="chart-card",
                    id=f"chart-q{i}",
                )
                for i in range(1, 8)
            ], className="chart-grid"),
        ]),
    ]),
    html.Footer(className="dashboard-footer", children=[
        html.Span("OLIST  ·  E-COMMERCE ANALYTICS"),
        html.Span(f"{len(df):,} item records  ·  Canceled and unavailable orders excluded"),
    ]),
])

@app.callback([Output("k-rev", "children"), Output("k-ord", "children"), Output("k-aov", "children"),
               Output("k-score", "children"), Output("g-q1", "figure"), Output("g-q2", "figure"),
               Output("g-q3", "figure"), Output("g-q4", "figure"), Output("g-q5", "figure"),
               Output("g-q6", "figure"), Output("g-q7", "figure")],
              [Input("f-year", "value"), Input("f-state", "value"), Input("f-cat", "value"), Input("f-pay", "value")])
def update(years, states, cats, pays):
    return build_figures(filter_df(years, states, cats, pays))

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
