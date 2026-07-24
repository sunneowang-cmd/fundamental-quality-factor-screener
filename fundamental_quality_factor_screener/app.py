import streamlit as st
from pathlib import Path
import streamlit.components.v1 as components

# ============================================================
# Streamlit Page Setup
# ============================================================

st.set_page_config(
    page_title="Fundamental Quality Factor Screener",
    layout="wide"
)

# ============================================================
# Project Title
# ============================================================

st.title("Fundamental Quality Factor Screener")

st.write(
    """
    Professional quantitative equity research dashboard using quality factors,
    valuation overlays, sector-neutral scoring, and long-short backtesting.
    """
)

# ============================================================
# Folder Paths
# ============================================================

reports_dir = Path("reports")
outputs_dir = Path("outputs")

# ============================================================
# Sidebar Navigation
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose section",
    [
        "Overview",
        "Reports Status",
        "Research Report",
        "Top Quality Ranking",
        "Factor Heatmap",
        "Quality vs Valuation",
        "Backtest Equity Curve",
        "Drawdown",
        "Factor Correlation",
        "Sector Boxplot",
        "Performance Summary",
        "Raw Files",
    ],
)

# ============================================================
# Helper Function: Show HTML Plotly Charts
# ============================================================

def show_html_chart(file_name: str, height: int = 750):
    chart_path = reports_dir / file_name

    if not chart_path.exists():
        st.error(f"Missing chart file: {chart_path}")
        st.write("Run this command first:")
        st.code("python fundamental_quality_factor_screener_colab.py")
        return

    html = chart_path.read_text(encoding="utf-8")
    components.html(html, height=height, scrolling=True)


# ============================================================
# Page 1: Overview
# ============================================================

if page == "Overview":
    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Model", "Quality Factor")
    col2.metric("Portfolio", "High vs Low Quality")
    col3.metric("Data", "Yahoo Finance")
    col4.metric("Output", "Dashboard + Report")

    st.subheader("What this project does")

    st.write(
        """
        This project pulls company financial statement data, calculates profitability,
        leverage, cash-flow, accrual, earnings-stability, and valuation metrics,
        then builds a sector-neutral composite quality score.
        """
    )

    st.subheader("Core Quality Metrics")

    st.write(
        """
        - ROIC
        - ROE
        - Gross margin
        - Operating margin
        - Debt/equity
        - Interest coverage
        - Free cash flow margin
        - Accruals
        - Earnings stability
        - EV/EBITDA
        - P/E
        - FCF yield
        """
    )

    st.subheader("Institutional Use Case")

    st.write(
        """
        Quant equity teams, long/short hedge funds, asset managers, and factor
        research groups use similar quality models to identify companies with
        stronger profitability, cleaner earnings, healthier balance sheets, and
        better cash-flow generation than sector peers.
        """
    )


# ============================================================
# Page 2: Reports Status
# ============================================================

elif page == "Reports Status":
    st.header("Reports Status")

    if not reports_dir.exists():
        st.error("reports folder not found.")
        st.write("Run this command first:")
        st.code("python fundamental_quality_factor_screener_colab.py")
    else:
        st.success("Reports folder found.")

        report_files = list(reports_dir.iterdir())

        if not report_files:
            st.warning("reports folder exists, but it is empty.")
        else:
            st.write("Files inside reports folder:")

            for file in report_files:
                st.write(f"**{file.name}** — {file.stat().st_size:,} bytes")


# ============================================================
# Page 3: Research Report
# This version checks multiple possible file locations.
# ============================================================

elif page == "Research Report":
    st.header("Final Investment Research Report")

    possible_report_paths = [
        Path("reports") / "quality_factor_research_report.md",
        Path("quality_factor_research_report.md"),
        Path("outputs") / "quality_factor_research_report.md",
        Path("reports") / "research_report.md",
        Path("outputs") / "research_report.md",
    ]

    report_path = None

    for path in possible_report_paths:
        if path.exists():
            report_path = path
            break

    if report_path is not None:
        st.success(f"Loaded report from: {report_path}")
        st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.error("Research report not found.")

        st.write("The app checked these locations:")
        for path in possible_report_paths:
            st.write(f"- {path}")

        st.write(
            """
            Your charts can still work even if the markdown report is missing.
            To regenerate the report, run:
            """
        )

        st.code("python fundamental_quality_factor_screener_colab.py")


# ============================================================
# Page 4: Top Quality Ranking
# ============================================================

elif page == "Top Quality Ranking":
    st.header("Top Quality Ranking")
    show_html_chart("top_quality_ranking.html")


# ============================================================
# Page 5: Factor Heatmap
# ============================================================

elif page == "Factor Heatmap":
    st.header("Factor Z-Score Heatmap")
    show_html_chart("factor_heatmap.html")


# ============================================================
# Page 6: Quality vs Valuation
# ============================================================

elif page == "Quality vs Valuation":
    st.header("Quality vs Valuation Overlay")
    show_html_chart("quality_vs_valuation.html")


# ============================================================
# Page 7: Backtest Equity Curve
# ============================================================

elif page == "Backtest Equity Curve":
    st.header("Backtest Equity Curve")
    show_html_chart("backtest_equity_curve.html")


# ============================================================
# Page 8: Drawdown
# ============================================================

elif page == "Drawdown":
    st.header("Drawdown Analysis")
    show_html_chart("drawdown.html")


# ============================================================
# Page 9: Factor Correlation
# ============================================================

elif page == "Factor Correlation":
    st.header("Factor Correlation Matrix")
    show_html_chart("factor_correlation.html")


# ============================================================
# Page 10: Sector Boxplot
# ============================================================

elif page == "Sector Boxplot":
    st.header("Sector Quality Distribution")
    show_html_chart("sector_boxplot.html")


# ============================================================
# Page 11: Performance Summary
# ============================================================

elif page == "Performance Summary":
    st.header("Performance Summary")
    show_html_chart("performance_summary.html")


# ============================================================
# Page 12: Raw Files
# ============================================================

elif page == "Raw Files":
    st.header("Raw Project Files")

    st.subheader("Current folder files")

    for p in Path(".").iterdir():
        st.write(p.name)

    st.subheader("Reports folder files")

    if reports_dir.exists():
        for p in reports_dir.iterdir():
            st.write(f"{p.name} — {p.stat().st_size:,} bytes")
    else:
        st.warning("reports folder not found.")

    st.subheader("Outputs folder files")

    if outputs_dir.exists():
        for p in outputs_dir.iterdir():
            st.write(f"{p.name} — {p.stat().st_size:,} bytes")
    else:
        st.warning("outputs folder not found.")