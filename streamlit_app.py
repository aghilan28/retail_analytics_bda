from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Retail Analytics BDA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "mapreduce_output.txt"


@st.cache_data
def load_mapreduce_data(file_path: Path) -> tuple[pd.DataFrame, int]:
    """Read and parse Hadoop MapReduce output into a structured DataFrame."""
    if not file_path.exists():
        return pd.DataFrame(columns=["type", "name", "value"]), 0

    records = []
    skipped_lines = 0

    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                key, value = stripped.split("\t", 1)
                category, name = key.split("|", 1)
                records.append({
                    "type": category.strip(),
                    "name": name.strip(),
                    "value": int(value.strip()),
                })
            except ValueError:
                skipped_lines += 1
                continue

    if not records:
        return pd.DataFrame(columns=["type", "name", "value"]), skipped_lines

    return pd.DataFrame(records), skipped_lines


def get_data(df: pd.DataFrame, record_type: str) -> pd.DataFrame:
    """Filter parsed MapReduce records by type."""
    if df.empty:
        return pd.DataFrame(columns=["type", "name", "value"])
    return df[df["type"] == record_type].copy()


def prepare_analytics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute all analytical DataFrames matching dashboard.py logic."""
    stores = get_data(df, "STORE").sort_values("value", ascending=False)
    stores = stores.rename(columns={"name": "store", "value": "revenue"})

    products_qty = get_data(df, "PRODUCT").rename(
        columns={"name": "product", "value": "quantity"}
    )
    products_rev = get_data(df, "PRODUCT_REVENUE").rename(
        columns={"name": "product", "value": "revenue"}
    )

    if not products_qty.empty and not products_rev.empty:
        products = products_qty[["product", "quantity"]].merge(
            products_rev[["product", "revenue"]],
            on="product",
            how="inner",
        ).sort_values("revenue", ascending=False)
    else:
        products = pd.DataFrame(columns=["product", "quantity", "revenue"])

    categories = get_data(df, "CATEGORY").rename(
        columns={"name": "category", "value": "revenue"}
    ).sort_values("revenue", ascending=False)

    daily = get_data(df, "DAY").rename(
        columns={"name": "date", "value": "revenue"}
    ).sort_values("date")

    if not daily.empty:
        daily["previous_revenue"] = daily["revenue"].shift(1)
        daily["decline_percent"] = (
            (daily["previous_revenue"] - daily["revenue"])
            / daily["previous_revenue"]
            * 100
        )
        alerts = daily[daily["decline_percent"] > 10].copy()
    else:
        daily["previous_revenue"] = pd.Series(dtype="float64")
        daily["decline_percent"] = pd.Series(dtype="float64")
        alerts = daily.copy()

    hourly = get_data(df, "HOUR").rename(
        columns={"name": "hour", "value": "revenue"}
    )
    if not hourly.empty:
        hourly["hour"] = pd.to_numeric(hourly["hour"], errors="coerce")
        hourly = hourly.dropna(subset=["hour"]).sort_values("hour")
        hourly["hour"] = hourly["hour"].astype(int)

    return {
        "stores": stores,
        "products": products,
        "categories": categories,
        "daily": daily,
        "hourly": hourly,
        "alerts": alerts,
    }


def format_currency(value: float | int) -> str:
    return f"${value:,.0f}"


def render_executive_overview(analytics: dict[str, pd.DataFrame]) -> None:
    st.header("Executive Overview")
    st.caption("High-level retail performance metrics derived from Hadoop MapReduce output.")

    stores = analytics["stores"]
    products = analytics["products"]
    categories = analytics["categories"]
    daily = analytics["daily"]
    alerts = analytics["alerts"]

    total_revenue = int(stores["revenue"].sum()) if not stores.empty else 0
    num_stores = len(stores)
    num_products = len(products)
    num_categories = len(categories)
    num_alerts = len(alerts)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Revenue", format_currency(total_revenue))
    col2.metric("Stores", f"{num_stores:,}")
    col3.metric("Products", f"{num_products:,}")
    col4.metric("Categories", f"{num_categories:,}")
    col5.metric("Sales Decline Alerts (>10%)", f"{num_alerts:,}")

    st.divider()

    st.subheader("Daily Sales Performance")
    if daily.empty:
        st.info("No daily sales records available.")
    else:
        fig = px.line(
            daily,
            x="date",
            y="revenue",
            markers=True,
            labels={"date": "Date", "revenue": "Revenue ($)"},
        )
        fig.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)


def render_store_analytics(analytics: dict[str, pd.DataFrame]) -> None:
    st.header("Store Analytics")
    stores = analytics["stores"]

    if stores.empty:
        st.info("No store revenue records available.")
        return

    top_10 = stores.head(10)
    bottom_10 = stores.tail(10).sort_values("revenue", ascending=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 Stores by Revenue")
        fig_top = px.bar(
            top_10,
            x="store",
            y="revenue",
            labels={"store": "Store", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        fig_top.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_top, use_container_width=True)

    with col2:
        st.subheader("Bottom 10 Stores by Revenue")
        fig_bottom = px.bar(
            bottom_10,
            x="store",
            y="revenue",
            labels={"store": "Store", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        fig_bottom.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_bottom, use_container_width=True)

    st.subheader("All Stores Revenue Table")
    st.dataframe(
        stores.style.format({"revenue": "${:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )


def render_product_analytics(analytics: dict[str, pd.DataFrame]) -> None:
    st.header("Product Analytics")
    products = analytics["products"]

    if products.empty:
        st.info("No product records available.")
        return

    top_products = products.head(10)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 Products by Revenue")
        fig_rev = px.bar(
            top_products,
            x="product",
            y="revenue",
            labels={"product": "Product", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        fig_rev.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_rev, use_container_width=True)

    with col2:
        st.subheader("Top 10 Products by Quantity Sold")
        fig_qty = px.bar(
            top_products.sort_values("quantity", ascending=False),
            x="product",
            y="quantity",
            labels={"product": "Product", "quantity": "Quantity Sold"},
            text_auto=".2s",
        )
        fig_qty.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_qty, use_container_width=True)

    st.subheader("Product Performance Table")
    st.dataframe(
        products.style.format({"quantity": "{:,.0f}", "revenue": "${:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )


def render_category_analytics(analytics: dict[str, pd.DataFrame]) -> None:
    st.header("Category Analytics")
    categories = analytics["categories"]

    if categories.empty:
        st.info("No category records available.")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Category-wise Revenue")
        fig_bar = px.bar(
            categories,
            x="category",
            y="revenue",
            labels={"category": "Category", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        fig_bar.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.subheader("Revenue Distribution")
        fig_pie = px.pie(
            categories,
            names="category",
            values="revenue",
            hole=0.4,
        )
        fig_pie.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Category Revenue Table")
    total_cat_rev = categories["revenue"].sum()
    display_cat = categories.copy()
    display_cat["share_percent"] = (
        (display_cat["revenue"] / total_cat_rev * 100) if total_cat_rev else 0.0
    )
    st.dataframe(
        display_cat.style.format({"revenue": "${:,.0f}", "share_percent": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )


def render_time_analytics(analytics: dict[str, pd.DataFrame]) -> None:
    st.header("Time-Based Analytics")
    daily = analytics["daily"]
    hourly = analytics["hourly"]

    st.subheader("Daily Sales Performance")
    if daily.empty:
        st.info("No daily sales records available.")
    else:
        fig_daily = px.line(
            daily,
            x="date",
            y="revenue",
            markers=True,
            labels={"date": "Date", "revenue": "Revenue ($)"},
        )
        fig_daily.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_daily, use_container_width=True)

    st.subheader("Hourly Sales Performance")
    if hourly.empty:
        st.info("No hourly sales records available.")
    else:
        fig_hourly = px.line(
            hourly,
            x="hour",
            y="revenue",
            markers=True,
            labels={"hour": "Hour of Day (0-23)", "revenue": "Revenue ($)"},
        )
        fig_hourly.update_xaxes(dtick=1)
        fig_hourly.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_hourly, use_container_width=True)


def render_decline_monitoring(analytics: dict[str, pd.DataFrame]) -> None:
    st.header("Sales Decline Monitoring")
    st.caption("Monitors day-over-day revenue drops exceeding 10%.")

    daily = analytics["daily"]
    alerts = analytics["alerts"]

    if daily.empty:
        st.info("No daily sales records available for decline monitoring.")
        return

    if alerts.empty:
        st.success("No sales decline alerts detected. No day-over-day revenue drop exceeded 10%.")
    else:
        st.warning(f"{len(alerts)} sales decline alert(s) detected (>10% drop).")
        st.dataframe(
            alerts[["date", "previous_revenue", "revenue", "decline_percent"]].style.format({
                "previous_revenue": "${:,.0f}",
                "revenue": "${:,.0f}",
                "decline_percent": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Day-over-Day Revenue Comparison")
    comparison = daily[["date", "previous_revenue", "revenue", "decline_percent"]].copy()
    st.dataframe(
        comparison.style.format({
            "previous_revenue": "${:,.0f}",
            "revenue": "${:,.0f}",
            "decline_percent": "{:.2f}%",
        }, na_rep="-"),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.sidebar.title("Retail Analytics BDA")
    st.sidebar.caption("Hadoop MapReduce Analytics")

    section = st.sidebar.radio(
        "Navigation",
        [
            "Executive Overview",
            "Store Analytics",
            "Product Analytics",
            "Category Analytics",
            "Time-Based Analytics",
            "Sales Decline Monitoring",
        ],
    )

    if not DATA_FILE.exists():
        st.error(
            f"MapReduce output file not found at `{DATA_FILE.name}`. "
            "Ensure `mapreduce_output.txt` is present in the repository root."
        )
        return

    df, skipped_lines = load_mapreduce_data(DATA_FILE)
    if df.empty:
        st.warning("`mapreduce_output.txt` is empty or contains no valid records.")
        return

    if skipped_lines > 0:
        st.sidebar.info(f"Skipped {skipped_lines} malformed line(s) during parsing.")

    analytics = prepare_analytics(df)

    if section == "Executive Overview":
        render_executive_overview(analytics)
    elif section == "Store Analytics":
        render_store_analytics(analytics)
    elif section == "Product Analytics":
        render_product_analytics(analytics)
    elif section == "Category Analytics":
        render_category_analytics(analytics)
    elif section == "Time-Based Analytics":
        render_time_analytics(analytics)
    elif section == "Sales Decline Monitoring":
        render_decline_monitoring(analytics)


if __name__ == "__main__":
    main()
