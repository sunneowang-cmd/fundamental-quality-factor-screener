"""
Fundamental Quality Factor Screener
----------------------------------
A Colab/GitHub-ready quant equity research project.

Educational/research use only. Not investment advice.
"""

from __future__ import annotations

import os
import math
import time
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "CSCO",
    "GOOGL", "META", "NFLX", "DIS", "CMCSA",
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW",
    "WMT", "COST", "PG", "KO", "PEP", "CL",
    "JNJ", "UNH", "ABBV", "MRK", "PFE", "TMO", "ABT",
    "XOM", "CVX", "COP", "SLB",
    "CAT", "GE", "HON", "UPS", "RTX", "DE",
    "JPM", "BAC", "GS", "MS", "BLK",
    "NEE", "DUK", "SO", "AMT", "PLD"
]

FALLBACK_SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "AVGO": "Technology",
    "ORCL": "Technology", "CRM": "Technology", "ADBE": "Technology", "CSCO": "Technology",
    "GOOGL": "Communication Services", "META": "Communication Services", "NFLX": "Communication Services",
    "DIS": "Communication Services", "CMCSA": "Communication Services",
    "AMZN": "Consumer Cyclical", "TSLA": "Consumer Cyclical", "HD": "Consumer Cyclical",
    "MCD": "Consumer Cyclical", "NKE": "Consumer Cyclical", "SBUX": "Consumer Cyclical", "LOW": "Consumer Cyclical",
    "WMT": "Consumer Defensive", "COST": "Consumer Defensive", "PG": "Consumer Defensive",
    "KO": "Consumer Defensive", "PEP": "Consumer Defensive", "CL": "Consumer Defensive",
    "JNJ": "Healthcare", "UNH": "Healthcare", "ABBV": "Healthcare", "MRK": "Healthcare",
    "PFE": "Healthcare", "TMO": "Healthcare", "ABT": "Healthcare",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy",
    "CAT": "Industrials", "GE": "Industrials", "HON": "Industrials", "UPS": "Industrials",
    "RTX": "Industrials", "DE": "Industrials",
    "JPM": "Financial Services", "BAC": "Financial Services", "GS": "Financial Services",
    "MS": "Financial Services", "BLK": "Financial Services",
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities",
    "AMT": "Real Estate", "PLD": "Real Estate",
}


@dataclass
class ProjectConfig:
    tickers: List[str] = field(default_factory=lambda: DEFAULT_UNIVERSE.copy())
    benchmark: str = "SPY"
    price_start_date: str = "2014-01-01"
    price_end_date: Optional[str] = None
    annual_statement_limit: int = 8
    winsor_low: float = 0.05
    winsor_high: float = 0.95
    min_sector_count_for_zscore: int = 3
    top_quantile: float = 0.20
    bottom_quantile: float = 0.20
    rebalance_month: int = 6
    rebalance_day: int = 30
    rebalance_lag_days: int = 90
    transaction_cost_bps: float = 10.0
    risk_free_rate_annual: float = 0.04
    output_dir: str = "outputs"
    report_dir: str = "reports"
    fmp_api_key: str = os.getenv("FMP_API_KEY", "")
    sec_user_agent: str = os.getenv("SEC_USER_AGENT", "student_quant_project contact@example.com")
    pause_seconds: float = 0.15


CONFIG = ProjectConfig()


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def ensure_dirs(config: ProjectConfig) -> None:
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.report_dir).mkdir(parents=True, exist_ok=True)


def safe_divide(numerator: pd.Series | float, denominator: pd.Series | float) -> pd.Series | float:
    """Division helper that avoids inf values and zero-denominator errors."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    if isinstance(result, pd.Series):
        result = result.replace([np.inf, -np.inf], np.nan)
    elif isinstance(result, float) and not np.isfinite(result):
        return np.nan
    return result


def first_available(row: pd.Series, aliases: Iterable[str]) -> float:
    """Return the first non-null value in row using a list of possible vendor-specific labels."""
    for name in aliases:
        if name in row.index:
            value = row.get(name)
            if pd.notna(value):
                return float(value)
    return np.nan


def clean_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")
    return df


def normalize_yf_statement(statement: pd.DataFrame) -> pd.DataFrame:
    """Convert yfinance statement format from rows=line items, cols=dates into rows=dates."""
    if statement is None or statement.empty:
        return pd.DataFrame()
    out = statement.T.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    out.columns = [str(c) for c in out.columns]
    return out.apply(pd.to_numeric, errors="coerce")


def normalize_fmp_records(records: List[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "date" not in df.columns:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    return df.apply(pd.to_numeric, errors="ignore")


def annualize_return(daily_returns: pd.Series, periods: int = 252) -> float:
    daily_returns = daily_returns.dropna()
    if daily_returns.empty:
        return np.nan
    total = (1 + daily_returns).prod()
    years = len(daily_returns) / periods
    if years <= 0:
        return np.nan
    return total ** (1 / years) - 1


def annualize_volatility(daily_returns: pd.Series, periods: int = 252) -> float:
    daily_returns = daily_returns.dropna()
    if len(daily_returns) < 2:
        return np.nan
    return daily_returns.std() * np.sqrt(periods)


def max_drawdown_from_returns(daily_returns: pd.Series) -> float:
    daily_returns = daily_returns.dropna()
    if daily_returns.empty:
        return np.nan
    equity = (1 + daily_returns).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1
    return dd.min()


def sharpe_ratio(daily_returns: pd.Series, rf_annual: float = 0.04) -> float:
    daily_returns = daily_returns.dropna()
    if len(daily_returns) < 2 or daily_returns.std() == 0:
        return np.nan
    rf_daily = (1 + rf_annual) ** (1 / 252) - 1
    excess = daily_returns - rf_daily
    return excess.mean() / excess.std() * np.sqrt(252)


def make_rebalance_dates(start: str, end: Optional[str], month: int, day: int) -> List[pd.Timestamp]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp.today().normalize() if end is None else pd.Timestamp(end)
    dates = []
    for year in range(start_ts.year + 1, end_ts.year + 1):
        try:
            d = pd.Timestamp(year=year, month=month, day=day)
        except ValueError:
            d = pd.Timestamp(year=year, month=month, day=28)
        if start_ts < d < end_ts:
            dates.append(d)
    return dates


# ============================================================
# 3. DATA PROVIDERS
# ============================================================

@dataclass
class CompanyData:
    ticker: str
    sector: str
    industry: str
    market_cap: float
    enterprise_value: float
    trailing_pe: float
    price_to_book: float
    income: pd.DataFrame
    balance: pd.DataFrame
    cashflow: pd.DataFrame


class YahooFinanceProvider:
    """No-key market and fundamentals provider using yfinance."""

    def __init__(self, config: ProjectConfig):
        self.config = config

    def fetch_company_data(self, ticker: str) -> Optional[CompanyData]:
        try:
            yf_ticker = yf.Ticker(ticker)
            info = {}
            try:
                info = yf_ticker.get_info() or {}
            except Exception:
                try:
                    info = yf_ticker.info or {}
                except Exception:
                    info = {}

            income = normalize_yf_statement(getattr(yf_ticker, "income_stmt", pd.DataFrame()))
            if income.empty:
                income = normalize_yf_statement(getattr(yf_ticker, "financials", pd.DataFrame()))
            balance = normalize_yf_statement(getattr(yf_ticker, "balance_sheet", pd.DataFrame()))
            cashflow = normalize_yf_statement(getattr(yf_ticker, "cashflow", pd.DataFrame()))

            if income.empty and balance.empty and cashflow.empty:
                print(f"[WARN] No financial statements returned for {ticker}")
                return None

            sector = info.get("sector") or FALLBACK_SECTORS.get(ticker, "Unknown")
            industry = info.get("industry") or "Unknown"
            market_cap = info.get("marketCap", np.nan)
            enterprise_value = info.get("enterpriseValue", np.nan)
            trailing_pe = info.get("trailingPE", np.nan)
            price_to_book = info.get("priceToBook", np.nan)

            return CompanyData(
                ticker=ticker,
                sector=sector,
                industry=industry,
                market_cap=float(market_cap) if pd.notna(market_cap) else np.nan,
                enterprise_value=float(enterprise_value) if pd.notna(enterprise_value) else np.nan,
                trailing_pe=float(trailing_pe) if pd.notna(trailing_pe) else np.nan,
                price_to_book=float(price_to_book) if pd.notna(price_to_book) else np.nan,
                income=income.tail(self.config.annual_statement_limit),
                balance=balance.tail(self.config.annual_statement_limit),
                cashflow=cashflow.tail(self.config.annual_statement_limit),
            )
        except Exception as exc:
            print(f"[ERROR] Failed to fetch {ticker}: {exc}")
            return None

    def fetch_price_history(self, tickers: List[str]) -> pd.DataFrame:
        all_tickers = sorted(set(tickers + [self.config.benchmark]))
        try:
            raw = yf.download(
                tickers=all_tickers,
                start=self.config.price_start_date,
                end=self.config.price_end_date,
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=True,
            )
            if raw.empty:
                raise ValueError("No price data returned.")

            if isinstance(raw.columns, pd.MultiIndex):
                close = pd.DataFrame({t: raw[t]["Close"] for t in all_tickers if t in raw.columns.get_level_values(0)})
            else:
                # Single ticker fallback.
                close = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
            close.index = pd.to_datetime(close.index)
            close = close.sort_index().dropna(how="all")
            return close
        except Exception as exc:
            raise RuntimeError(f"Price download failed: {exc}") from exc


class FinancialModelingPrepProvider:
    """Optional provider. Use when you have an FMP API key."""

    BASE = "https://financialmodelingprep.com/api/v3"

    def __init__(self, config: ProjectConfig):
        if not config.fmp_api_key:
            raise ValueError("FMP_API_KEY is missing. Set os.environ['FMP_API_KEY'] first.")
        self.config = config

    def _get(self, endpoint: str, params: Optional[dict] = None) -> List[dict] | dict:
        params = params or {}
        params["apikey"] = self.config.fmp_api_key
        url = f"{self.BASE}/{endpoint.lstrip('/')}"
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    def fetch_company_data(self, ticker: str) -> Optional[CompanyData]:
        try:
            income = normalize_fmp_records(self._get(f"income-statement/{ticker}", {"period": "annual", "limit": self.config.annual_statement_limit}))
            balance = normalize_fmp_records(self._get(f"balance-sheet-statement/{ticker}", {"period": "annual", "limit": self.config.annual_statement_limit}))
            cashflow = normalize_fmp_records(self._get(f"cash-flow-statement/{ticker}", {"period": "annual", "limit": self.config.annual_statement_limit}))
            profile_raw = self._get(f"profile/{ticker}")
            profile = profile_raw[0] if isinstance(profile_raw, list) and profile_raw else {}
            return CompanyData(
                ticker=ticker,
                sector=profile.get("sector") or FALLBACK_SECTORS.get(ticker, "Unknown"),
                industry=profile.get("industry") or "Unknown",
                market_cap=float(profile.get("mktCap", np.nan)) if pd.notna(profile.get("mktCap", np.nan)) else np.nan,
                enterprise_value=np.nan,
                trailing_pe=np.nan,
                price_to_book=np.nan,
                income=income,
                balance=balance,
                cashflow=cashflow,
            )
        except Exception as exc:
            print(f"[ERROR] FMP fetch failed for {ticker}: {exc}")
            return None


# ============================================================
# 4. FUNDAMENTAL DATA PIPELINE
# ============================================================

ALIASES = {
    "revenue": ["Total Revenue", "totalRevenue", "revenue"],
    "gross_profit": ["Gross Profit", "grossProfit"],
    "operating_income": ["Operating Income", "Operating Income Loss", "operatingIncome"],
    "ebit": ["EBIT", "Ebit", "ebit", "Operating Income"],
    "ebitda": ["EBITDA", "Normalized EBITDA", "ebitda"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating", "interestExpense"],
    "net_income": ["Net Income", "Net Income Common Stockholders", "netIncome"],
    "total_assets": ["Total Assets", "totalAssets"],
    "total_liabilities": ["Total Liabilities Net Minority Interest", "Total Liab", "totalLiabilities"],
    "shareholders_equity": ["Stockholders Equity", "Total Stockholder Equity", "Total Equity Gross Minority Interest", "totalStockholdersEquity"],
    "total_debt": ["Total Debt", "Short Long Term Debt Total", "totalDebt"],
    "cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "cashAndCashEquivalents"],
    "operating_cash_flow": ["Operating Cash Flow", "Total Cash From Operating Activities", "netCashProvidedByOperatingActivities", "operatingCashFlow"],
    "capex": ["Capital Expenditure", "Capital Expenditures", "capitalExpenditure"],
    "free_cash_flow": ["Free Cash Flow", "freeCashFlow"],
}


def company_to_financial_panel(company: CompanyData) -> pd.DataFrame:
    """Convert vendor statements into one tidy annual financial panel for a single ticker."""
    dates = sorted(set(company.income.index).union(company.balance.index).union(company.cashflow.index))
    records = []

    for date in dates:
        income_row = company.income.loc[date] if date in company.income.index else pd.Series(dtype=float)
        balance_row = company.balance.loc[date] if date in company.balance.index else pd.Series(dtype=float)
        cashflow_row = company.cashflow.loc[date] if date in company.cashflow.index else pd.Series(dtype=float)

        record = {
            "ticker": company.ticker,
            "date": pd.Timestamp(date),
            "sector": company.sector,
            "industry": company.industry,
            "market_cap": company.market_cap,
            "enterprise_value": company.enterprise_value,
            "trailing_pe": company.trailing_pe,
            "price_to_book": company.price_to_book,
            "revenue": first_available(income_row, ALIASES["revenue"]),
            "gross_profit": first_available(income_row, ALIASES["gross_profit"]),
            "operating_income": first_available(income_row, ALIASES["operating_income"]),
            "ebit": first_available(income_row, ALIASES["ebit"]),
            "ebitda": first_available(income_row, ALIASES["ebitda"]),
            "interest_expense": first_available(income_row, ALIASES["interest_expense"]),
            "net_income": first_available(income_row, ALIASES["net_income"]),
            "total_assets": first_available(balance_row, ALIASES["total_assets"]),
            "total_liabilities": first_available(balance_row, ALIASES["total_liabilities"]),
            "shareholders_equity": first_available(balance_row, ALIASES["shareholders_equity"]),
            "total_debt": first_available(balance_row, ALIASES["total_debt"]),
            "cash": first_available(balance_row, ALIASES["cash"]),
            "operating_cash_flow": first_available(cashflow_row, ALIASES["operating_cash_flow"]),
            "capex": first_available(cashflow_row, ALIASES["capex"]),
            "free_cash_flow": first_available(cashflow_row, ALIASES["free_cash_flow"]),
        }
        records.append(record)

    df = pd.DataFrame(records).sort_values(["ticker", "date"])
    return df


def collect_fundamentals(config: ProjectConfig, provider_name: str = "yfinance") -> pd.DataFrame:
    """Collect statements for the full universe and return a tidy panel."""
    ensure_dirs(config)
    provider = FinancialModelingPrepProvider(config) if provider_name.lower() == "fmp" else YahooFinanceProvider(config)
    panels = []
    failures = []

    for i, ticker in enumerate(config.tickers, start=1):
        print(f"[{i:03d}/{len(config.tickers):03d}] Fetching {ticker}...")
        company = provider.fetch_company_data(ticker)
        if company is None:
            failures.append(ticker)
            continue
        panel = company_to_financial_panel(company)
        if panel.empty:
            failures.append(ticker)
            continue
        panels.append(panel)
        time.sleep(config.pause_seconds)

    if not panels:
        raise RuntimeError("No fundamental data collected. Try fewer tickers or another data provider.")

    result = pd.concat(panels, ignore_index=True)
    result = result.dropna(subset=["date"]).sort_values(["ticker", "date"])
    output_path = Path(config.output_dir) / "raw_fundamental_panel.csv"
    result.to_csv(output_path, index=False)
    if failures:
        print(f"[WARN] Failed tickers: {failures}")
    print(f"Saved raw fundamentals to {output_path}")
    return result


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

def engineer_quality_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Calculate quality and valuation features from annual statements."""
    df = panel.copy().sort_values(["ticker", "date"])

    # Repair missing debt when possible.
    df["total_debt"] = df["total_debt"].fillna(0.0)

    # CapEx is often reported as a negative cash outflow. FCF = CFO + CapEx if FCF is unavailable.
    df["computed_fcf"] = df["operating_cash_flow"] + df["capex"].fillna(0.0)
    df["free_cash_flow"] = df["free_cash_flow"].fillna(df["computed_fcf"])

    # Rolling averages for denominator stability.
    for col in ["total_assets", "shareholders_equity"]:
        df[f"avg_{col}"] = (
            df.groupby("ticker")[col]
              .transform(lambda s: (s + s.shift(1)) / 2)
              .fillna(df[col])
        )

    # Invested capital approximation.
    df["invested_capital"] = df["total_debt"].fillna(0) + df["shareholders_equity"] - df["cash"].fillna(0)
    df.loc[df["invested_capital"] <= 0, "invested_capital"] = np.nan

    # NOPAT approximation using a constant tax rate. Upgrade by pulling effective tax rate.
    assumed_tax_rate = 0.21
    df["nopat"] = df["operating_income"] * (1 - assumed_tax_rate)

    df["roic"] = safe_divide(df["nopat"], df["invested_capital"])
    df["roe"] = safe_divide(df["net_income"], df["avg_shareholders_equity"])
    df["gross_margin"] = safe_divide(df["gross_profit"], df["revenue"])
    df["operating_margin"] = safe_divide(df["operating_income"], df["revenue"])
    df["debt_to_equity"] = safe_divide(df["total_debt"], df["shareholders_equity"])
    df["interest_coverage"] = safe_divide(df["ebit"], df["interest_expense"].abs())
    df["fcf_margin"] = safe_divide(df["free_cash_flow"], df["revenue"])
    df["accruals"] = safe_divide(df["net_income"] - df["operating_cash_flow"], df["avg_total_assets"])
    df["net_income_margin"] = safe_divide(df["net_income"], df["revenue"])

    # Earnings stability: lower rolling volatility of profitability is better.
    df["earnings_volatility"] = (
        df.groupby("ticker")["net_income_margin"]
          .transform(lambda s: s.rolling(4, min_periods=3).std())
    )

    # Valuation overlays.
    df["ev_to_ebitda"] = safe_divide(df["enterprise_value"], df["ebitda"])
    df["pe_estimated"] = safe_divide(df["market_cap"], df["net_income"])
    df["pe"] = df["trailing_pe"].fillna(df["pe_estimated"])
    df["fcf_yield"] = safe_divide(df["free_cash_flow"], df["market_cap"])

    # Remove impossible/extreme denominator artifacts before scoring.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    return df


QUALITY_METRICS = [
    "roic",
    "roe",
    "gross_margin",
    "operating_margin",
    "interest_coverage",
    "fcf_margin",
    "debt_to_equity",
    "accruals",
    "earnings_volatility",
]

# +1 means higher is better. -1 means lower is better.
METRIC_DIRECTIONS = {
    "roic": 1,
    "roe": 1,
    "gross_margin": 1,
    "operating_margin": 1,
    "interest_coverage": 1,
    "fcf_margin": 1,
    "debt_to_equity": -1,
    "accruals": -1,
    "earnings_volatility": -1,
}


def winsorize_series(s: pd.Series, lower: float, upper: float) -> pd.Series:
    if s.dropna().shape[0] < 5:
        return s
    lo = s.quantile(lower)
    hi = s.quantile(upper)
    return s.clip(lower=lo, upper=hi)


def sector_zscore(series: pd.Series, sector: pd.Series, min_count: int = 3) -> pd.Series:
    """Sector-neutral z-score with global fallback for small sectors."""
    global_mean = series.mean(skipna=True)
    global_std = series.std(skipna=True)
    if pd.isna(global_std) or global_std == 0:
        global_std = 1.0

    z = pd.Series(index=series.index, dtype=float)
    for sec, idx in sector.groupby(sector).groups.items():
        values = series.loc[idx]
        valid_count = values.notna().sum()
        if valid_count >= min_count and values.std(skipna=True) not in [0, np.nan]:
            std = values.std(skipna=True)
            z.loc[idx] = (values - values.mean(skipna=True)) / (std if std != 0 else 1.0)
        else:
            z.loc[idx] = (values - global_mean) / global_std
    return z


def score_quality_cross_section(df: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """Winsorize, direction-adjust, sector-standardize, and composite-score a cross section."""
    scored = df.copy()
    z_cols = []

    for metric in QUALITY_METRICS:
        raw = pd.to_numeric(scored[metric], errors="coerce")
        raw = winsorize_series(raw, config.winsor_low, config.winsor_high)
        directed = raw * METRIC_DIRECTIONS[metric]
        z_col = f"z_{metric}"
        scored[z_col] = sector_zscore(directed, scored["sector"], config.min_sector_count_for_zscore)
        z_cols.append(z_col)

    scored["quality_score"] = scored[z_cols].mean(axis=1, skipna=True)
    scored["quality_rank"] = scored["quality_score"].rank(ascending=False, method="min")
    scored["quality_percentile"] = scored["quality_score"].rank(pct=True)
    scored["quality_decile"] = pd.qcut(
        scored["quality_score"].rank(method="first"),
        q=10,
        labels=False,
        duplicates="drop"
    ) + 1
    scored["quality_decile"] = 11 - scored["quality_decile"]  # 10 = best by qcut; invert to 1 = best? fix below
    scored["quality_decile"] = scored["quality_rank"].rank(pct=True, ascending=False)
    scored["quality_decile"] = np.ceil(scored["quality_decile"] * 10).clip(1, 10)
    scored = scored.sort_values("quality_score", ascending=False)
    return scored


def latest_quality_screen(features: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    latest = (
        features.dropna(subset=["ticker", "date"])
        .sort_values(["ticker", "date"])
        .groupby("ticker", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    latest = score_quality_cross_section(latest, config)
    latest["valuation_flag"] = np.select(
        [latest["fcf_yield"] > latest["fcf_yield"].median(skipna=True), latest["pe"] < latest["pe"].median(skipna=True)],
        ["High FCF Yield", "Below-Median P/E"],
        default="Neutral/Expensive"
    )
    return latest


# ============================================================
# 6. BACKTEST ENGINE
# ============================================================

def get_asof_fundamentals(features: pd.DataFrame, asof_date: pd.Timestamp) -> pd.DataFrame:
    eligible = features[features["date"] <= asof_date].copy()
    if eligible.empty:
        return pd.DataFrame()
    latest = (
        eligible.sort_values(["ticker", "date"])
        .groupby("ticker", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    return latest


def select_baskets(scored: pd.DataFrame, top_q: float, bottom_q: float) -> Tuple[List[str], List[str]]:
    clean = scored.dropna(subset=["quality_score"]).sort_values("quality_score", ascending=False)
    n = len(clean)
    if n < 10:
        return [], []
    top_n = max(2, int(math.ceil(n * top_q)))
    bottom_n = max(2, int(math.ceil(n * bottom_q)))
    top = clean.head(top_n)["ticker"].tolist()
    bottom = clean.tail(bottom_n)["ticker"].tolist()
    return top, bottom


def backtest_quality_baskets(features: pd.DataFrame, prices: pd.DataFrame, config: ProjectConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Annual rebalance, equal-weight top-quality vs bottom-quality baskets."""
    prices = prices.sort_index().dropna(how="all")
    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan)
    dates = make_rebalance_dates(config.price_start_date, config.price_end_date, config.rebalance_month, config.rebalance_day)

    daily_records = []
    holdings_records = []
    score_snapshots = []

    tc = config.transaction_cost_bps / 10_000

    for i in range(len(dates) - 1):
        rebalance_date = dates[i]
        next_date = dates[i + 1]
        cutoff = rebalance_date - pd.Timedelta(days=config.rebalance_lag_days)

        asof = get_asof_fundamentals(features, cutoff)
        if asof.empty:
            continue
        scored = score_quality_cross_section(asof, config)
        top, bottom = select_baskets(scored, config.top_quantile, config.bottom_quantile)
        if not top or not bottom:
            continue

        period_returns = returns.loc[(returns.index > rebalance_date) & (returns.index <= next_date)]
        top_cols = [t for t in top if t in period_returns.columns]
        bottom_cols = [t for t in bottom if t in period_returns.columns]
        if len(top_cols) < 2 or len(bottom_cols) < 2:
            continue

        top_ret = period_returns[top_cols].mean(axis=1, skipna=True)
        bottom_ret = period_returns[bottom_cols].mean(axis=1, skipna=True)
        benchmark_ret = period_returns[config.benchmark] if config.benchmark in period_returns.columns else pd.Series(index=period_returns.index, dtype=float)

        # Apply one-time rebalance transaction cost at the first trading day in the period.
        if len(top_ret) > 0:
            top_ret.iloc[0] -= tc
            bottom_ret.iloc[0] -= tc

        long_short = top_ret - bottom_ret
        tmp = pd.DataFrame({
            "date": period_returns.index,
            "top_quality": top_ret.values,
            "bottom_quality": bottom_ret.values,
            "quality_long_short": long_short.values,
            "benchmark": benchmark_ret.reindex(period_returns.index).values,
            "rebalance_date": rebalance_date,
        })
        daily_records.append(tmp)

        for ticker in top:
            holdings_records.append({"rebalance_date": rebalance_date, "basket": "Top Quality", "ticker": ticker})
        for ticker in bottom:
            holdings_records.append({"rebalance_date": rebalance_date, "basket": "Bottom Quality", "ticker": ticker})
        snapshot = scored[["ticker", "sector", "quality_score", "quality_rank"]].copy()
        snapshot["rebalance_date"] = rebalance_date
        score_snapshots.append(snapshot)

    if not daily_records:
        raise RuntimeError("Backtest produced no periods. Try an earlier price_start_date or more tickers.")

    daily = pd.concat(daily_records, ignore_index=True).dropna(subset=["date"])
    daily = daily.drop_duplicates(subset=["date"]).set_index("date").sort_index()
    holdings = pd.DataFrame(holdings_records)
    snapshots = pd.concat(score_snapshots, ignore_index=True) if score_snapshots else pd.DataFrame()

    return daily, holdings, snapshots


def calculate_performance_metrics(backtest_returns: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    metrics = []
    for col in ["top_quality", "bottom_quality", "quality_long_short", "benchmark"]:
        if col not in backtest_returns:
            continue
        r = backtest_returns[col].dropna()
        if r.empty:
            continue
        metrics.append({
            "strategy": col,
            "annual_return": annualize_return(r),
            "annual_volatility": annualize_volatility(r),
            "sharpe_ratio": sharpe_ratio(r, config.risk_free_rate_annual),
            "max_drawdown": max_drawdown_from_returns(r),
            "daily_hit_rate": (r > 0).mean(),
            "skew": stats.skew(r, nan_policy="omit") if len(r) > 2 else np.nan,
            "kurtosis": stats.kurtosis(r, nan_policy="omit") if len(r) > 2 else np.nan,
        })
    return pd.DataFrame(metrics)


# ============================================================
# 7. VISUALIZATIONS
# ============================================================

def create_visualizations(screen: pd.DataFrame, backtest_returns: pd.DataFrame, perf: pd.DataFrame, config: ProjectConfig) -> Dict[str, go.Figure]:
    figures: Dict[str, go.Figure] = {}
    top20 = screen.sort_values("quality_score", ascending=False).head(20)

    figures["top_quality_ranking"] = px.bar(
        top20.sort_values("quality_score"),
        x="quality_score",
        y="ticker",
        color="sector",
        orientation="h",
        title="Top 20 Stocks by Sector-Neutral Quality Score",
        hover_data=["sector", "industry", "roic", "roe", "gross_margin", "fcf_margin", "debt_to_equity", "fcf_yield"],
    )

    metric_cols = [c for c in screen.columns if c.startswith("z_")]
    heat = screen.sort_values("quality_score", ascending=False).head(30).set_index("ticker")[metric_cols]
    heat.columns = [c.replace("z_", "") for c in heat.columns]
    figures["factor_heatmap"] = px.imshow(
        heat,
        aspect="auto",
        title="Quality Factor Z-Score Heatmap: Top 30 Stocks",
        labels=dict(x="Metric", y="Ticker", color="Sector-neutral z-score"),
    )

    figures["quality_vs_valuation"] = px.scatter(
        screen,
        x="quality_score",
        y="fcf_yield",
        size="market_cap",
        color="sector",
        hover_name="ticker",
        hover_data=["pe", "ev_to_ebitda", "roic", "operating_margin"],
        title="Quality Score vs FCF Yield: Quality at a Reasonable Price Overlay",
    )

    eq = (1 + backtest_returns[["top_quality", "bottom_quality", "quality_long_short", "benchmark"]].fillna(0)).cumprod()
    figures["backtest_equity_curve"] = px.line(
        eq,
        title="Backtest Equity Curve: High Quality vs Low Quality Baskets",
        labels={"value": "Growth of $1", "date": "Date", "variable": "Strategy"},
    )

    dd = eq / eq.cummax() - 1
    figures["drawdown"] = px.line(
        dd,
        title="Drawdowns by Strategy",
        labels={"value": "Drawdown", "date": "Date", "variable": "Strategy"},
    )

    corr_metrics = ["roic", "roe", "gross_margin", "operating_margin", "interest_coverage", "fcf_margin", "debt_to_equity", "accruals", "earnings_volatility", "fcf_yield", "pe", "ev_to_ebitda"]
    corr = screen[corr_metrics].corr(numeric_only=True)
    figures["factor_correlation"] = px.imshow(
        corr,
        title="Metric Correlation Matrix",
        labels=dict(color="Correlation"),
        zmin=-1,
        zmax=1,
    )

    figures["sector_boxplot"] = px.box(
        screen,
        x="sector",
        y="quality_score",
        points="all",
        hover_name="ticker",
        title="Quality Score Distribution by Sector",
    )

    if not perf.empty:
        perf_plot = perf.melt(id_vars="strategy", value_vars=["annual_return", "annual_volatility", "sharpe_ratio", "max_drawdown"])
        figures["performance_summary"] = px.bar(
            perf_plot,
            x="strategy",
            y="value",
            color="variable",
            barmode="group",
            title="Backtest Performance Summary",
        )

    return figures


def save_figures(figures: Dict[str, go.Figure], config: ProjectConfig) -> Dict[str, str]:
    paths = {}
    for name, fig in figures.items():
        path = Path(config.report_dir) / f"{name}.html"
        fig.write_html(str(path), include_plotlyjs="cdn")
        paths[name] = str(path)
    return paths


# ============================================================
# 8. REPORT GENERATION
# ============================================================

def format_pct(x: float) -> str:
    return "N/A" if pd.isna(x) else f"{x:.2%}"


def generate_research_report(screen: pd.DataFrame, perf: pd.DataFrame, figure_paths: Dict[str, str], config: ProjectConfig) -> str:
    top_names = screen.sort_values("quality_score", ascending=False).head(10)[["ticker", "sector", "quality_score", "roic", "roe", "fcf_yield", "pe"]]
    perf_md = perf.copy()
    for col in ["annual_return", "annual_volatility", "max_drawdown", "daily_hit_rate"]:
        if col in perf_md:
            perf_md[col] = perf_md[col].map(format_pct)
    if "sharpe_ratio" in perf_md:
        perf_md["sharpe_ratio"] = perf_md["sharpe_ratio"].map(lambda x: "N/A" if pd.isna(x) else f"{x:.2f}")

    report = f"""# Fundamental Quality Factor Screener — Investment Research Report

## Executive summary

This project ranks equities using a sector-neutral composite quality score built from profitability, operating efficiency, leverage, cash-flow quality, accruals, and earnings stability metrics. The highest-ranked basket is compared against the lowest-ranked basket and a benchmark using an annual rebalance with a {config.rebalance_lag_days}-day fundamental-data lag.

## Methodology

The model computes the following quality metrics:

- ROIC
- ROE
- Gross margin
- Operating margin
- Interest coverage
- Free-cash-flow margin
- Debt-to-equity, direction-adjusted so lower leverage scores better
- Accruals, direction-adjusted so lower accrual intensity scores better
- Earnings volatility, direction-adjusted so stable earnings score better

Each metric is winsorized, direction-adjusted, and standardized within sector when enough peers are available. The final score is the average of the available sector-neutral z-scores.

## Top 10 ranked stocks

{top_names.to_markdown(index=False)}

## Backtest summary

{perf_md.to_markdown(index=False)}

## Generated dashboard files

"""
    for name, path in figure_paths.items():
        report += f"- `{name}`: `{path}`\n"

    report += """
## Professional interpretation

A strong quality stock is not automatically cheap, and a cheap stock is not automatically high quality. The best institutional extension is a two-dimensional framework: quality score for business strength and valuation overlay for price discipline. This project therefore separates the **quality model** from the **valuation overlay** instead of mixing everything into one opaque number.

## Key limitations

- Free vendor data may have missing or restated statement fields.
- The ticker universe is current and may introduce survivorship bias.
- This implementation approximates point-in-time fundamentals using a reporting lag; true institutional systems require actual filing dates.
- Banks, insurers, REITs, and utilities often require specialized sector-specific factors.
- Transaction costs and borrow costs are simplified.

## Next upgrades

- Add point-in-time SEC filing dates.
- Replace free fundamentals with institutional data such as Compustat/FactSet/Capital IQ.
- Add sector-specific accounting models.
- Add portfolio constraints with CVXPY.
- Add factor attribution against Fama-French style factors.
- Add a Streamlit dashboard.
"""

    out_path = Path(config.report_dir) / "quality_factor_research_report.md"
    out_path.write_text(report, encoding="utf-8")
    return str(out_path)


# ============================================================
# 9. ORCHESTRATION
# ============================================================

def run_project(config: ProjectConfig = CONFIG, provider_name: str = "yfinance") -> Dict[str, object]:
    ensure_dirs(config)

    print("\n=== Collecting fundamentals ===")
    raw_panel = collect_fundamentals(config, provider_name=provider_name)

    print("\n=== Engineering quality features ===")
    features = engineer_quality_features(raw_panel)
    features_path = Path(config.output_dir) / "engineered_quality_features.csv"
    features.to_csv(features_path, index=False)
    print(f"Saved features to {features_path}")

    print("\n=== Building latest stock screen ===")
    screen = latest_quality_screen(features, config)
    screen_path = Path(config.output_dir) / "latest_quality_screen.csv"
    screen.to_csv(screen_path, index=False)
    print(f"Saved latest screen to {screen_path}")

    print("\n=== Downloading market prices ===")
    price_provider = YahooFinanceProvider(config)
    prices = price_provider.fetch_price_history(config.tickers)
    prices_path = Path(config.output_dir) / "adjusted_close_prices.csv"
    prices.to_csv(prices_path)
    print(f"Saved prices to {prices_path}")

    print("\n=== Running high-quality vs low-quality backtest ===")
    backtest_returns, holdings, score_snapshots = backtest_quality_baskets(features, prices, config)
    returns_path = Path(config.output_dir) / "backtest_daily_returns.csv"
    holdings_path = Path(config.output_dir) / "backtest_holdings.csv"
    snapshots_path = Path(config.output_dir) / "backtest_score_snapshots.csv"
    backtest_returns.to_csv(returns_path)
    holdings.to_csv(holdings_path, index=False)
    score_snapshots.to_csv(snapshots_path, index=False)

    print("\n=== Calculating performance metrics ===")
    perf = calculate_performance_metrics(backtest_returns, config)
    perf_path = Path(config.output_dir) / "backtest_performance_metrics.csv"
    perf.to_csv(perf_path, index=False)

    print("\n=== Creating visualizations ===")
    figures = create_visualizations(screen, backtest_returns, perf, config)
    figure_paths = save_figures(figures, config)

    print("\n=== Generating research report ===")
    report_path = generate_research_report(screen, perf, figure_paths, config)

    print("\nProject complete.")
    return {
        "raw_panel": raw_panel,
        "features": features,
        "screen": screen,
        "prices": prices,
        "backtest_returns": backtest_returns,
        "holdings": holdings,
        "score_snapshots": score_snapshots,
        "performance": perf,
        "figures": figures,
        "figure_paths": figure_paths,
        "report_path": report_path,
    }


if __name__ == "__main__":
    results = run_project(CONFIG, provider_name="yfinance")
    print(results["screen"].head(20)[["ticker", "sector", "quality_score", "roic", "roe", "fcf_yield", "pe"]])
