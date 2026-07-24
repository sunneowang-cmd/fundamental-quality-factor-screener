# Fundamental Quality Factor Screener

A Google Colab-ready quantitative equity research project that builds a **sector-neutral quality factor screener**, ranks U.S. large-cap stocks, backtests high-quality vs low-quality baskets, overlays valuation metrics, and generates a professional research report.

> Educational/research use only. This is not investment advice and it is not a live trading system.

## What it does

- Pulls company financial statements and profile metadata.
- Computes quality metrics: ROIC, ROE, gross margin, operating margin, debt/equity, interest coverage, FCF margin, accruals, and earnings stability.
- Winsorizes outliers.
- Standardizes metrics within sectors.
- Builds a composite quality score.
- Ranks stocks and creates top/bottom baskets.
- Backtests high-quality vs low-quality baskets with rebalance lag.
- Adds valuation overlays: EV/EBITDA, P/E, FCF yield.
- Produces professional Plotly charts and an HTML research report.

## Primary data source

The default implementation uses `yfinance` for no-key financial data and market prices. Optional hooks are included for Financial Modeling Prep-style APIs.

## Repository structure

```text
fundamental_quality_factor_screener/
├── README.md
├── requirements.txt
├── fundamental_quality_factor_screener_colab.py
├── fundamental_quality_factor_screener.ipynb
├── src/
│   └── quality_factor_engine.py
├── outputs/
└── reports/
```

## How to run in Colab

1. Open `fundamental_quality_factor_screener.ipynb` in Google Colab.
2. Run the setup cell.
3. Keep the default ticker universe or edit `CONFIG.tickers`.
4. Run all cells.
5. Review CSV outputs in `/outputs` and the HTML report in `/reports`.

## Limitations

- Free data sources are not institutional-grade.
- Survivorship bias is present when using today’s ticker universe.
- Yahoo-style fundamentals may not be fully point-in-time.
- Financial companies require specialized accounting factors.
- Transaction cost assumptions are simplified.

## Resume description

Built a Python-based fundamental quality factor research platform that ingests financial statements, engineers profitability/leverage/cash-flow/accrual metrics, sector-neutralizes factor scores, constructs high-minus-low quality portfolios, performs historical backtesting with transaction costs, and generates interactive research dashboards and HTML reports.
