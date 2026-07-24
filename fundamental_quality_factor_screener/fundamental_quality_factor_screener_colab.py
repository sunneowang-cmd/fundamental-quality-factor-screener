# ============================================================
# COLAB CELL 1 — PROJECT TITLE AND SETUP
# ============================================================
# Fundamental Quality Factor Screener
# Educational/research use only. Not investment advice.



# ============================================================
# COLAB CELL 2 — IMPORTS
# ============================================================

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
from IPython.display import display, Markdown

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 200)

# ============================================================
# COLAB CELL 3 — CONFIGURATION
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
Path(CONFIG.output_dir).mkdir(exist_ok=True)
Path(CONFIG.report_dir).mkdir(exist_ok=True)

# ============================================================
# COLAB CELL 4 — UTILITY FUNCTIONS
# ============================================================

def ensure_dirs(config: ProjectConfig) -> None:
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.report_dir).mkdir(parents=True, exist_ok=True)


def safe_divide(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    if isinstance(result, pd.Series):
        return result.replace([np.inf, -np.inf], np.nan)
    if isinstance(result, (float, int, np.number)) and not np.isfinite(result):
        return np.nan
    return result


def first_available(row: pd.Series, aliases: Iterable[str]) -> float:
    for name in aliases:
        if name in row.index:
            value = row.get(name)
            if pd.notna(value):
                return float(value)
    return np.nan


def normalize_yf_statement(statement: pd.DataFrame) -> pd.DataFrame:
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
    return df.dropna(subset=["date"]).set_index("date").sort_index()


def annualize_return(daily_returns: pd.Series, periods: int = 252) -> float:
    daily_returns = daily_returns.dropna()
    if daily_returns.empty:
        return np.nan
    total = (1 + daily_returns).prod()
    years = len(daily_returns) / periods
    return total ** (1 / years) - 1 if years > 0 else np.nan


def annualize_volatility(daily_returns: pd.Series, periods: int = 252) -> float:
    daily_returns = daily_returns.dropna()
    return daily_returns.std() * np.sqrt(periods) if len(daily_returns) > 1 else np.nan


def max_drawdown_from_returns(daily_returns: pd.Series) -> float:
    daily_returns = daily_returns.dropna()
    if daily_returns.empty:
        return np.nan
    equity = (1 + daily_returns).cumprod()
    return (equity / equity.cummax() - 1).min()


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
        d = pd.Timestamp(year=year, month=month, day=min(day, 28 if month == 2 else day))
        if start_ts < d < end_ts:
            dates.append(d)
    return dates

# ============================================================
# COLAB CELL 5 — DATA PROVIDERS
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
    def __init__(self, config: ProjectConfig):
        self.config = config

    def fetch_company_data(self, ticker: str) -> Optional[CompanyData]:
        try:
            yf_ticker = yf.Ticker(ticker)
            try:
                info = yf_ticker.get_info() or {}
            except Exception:
                info = {}

            income = normalize_yf_statement(getattr(yf_ticker, "income_stmt", pd.DataFrame()))
            if income.empty:
                income = normalize_yf_statement(getattr(yf_ticker, "financials", pd.DataFrame()))
            balance = normalize_yf_statement(getattr(yf_ticker, "balance_sheet", pd.DataFrame()))
            cashflow = normalize_yf_statement(getattr(yf_ticker, "cashflow", pd.DataFrame()))

            if income.empty and balance.empty and cashflow.empty:
                print(f"[WARN] No financial statements for {ticker}")
                return None

            return CompanyData(
                ticker=ticker,
                sector=info.get("sector") or FALLBACK_SECTORS.get(ticker, "Unknown"),
                industry=info.get("industry") or "Unknown",
                market_cap=float(info.get("marketCap", np.nan)) if pd.notna(info.get("marketCap", np.nan)) else np.nan,
                enterprise_value=float(info.get("enterpriseValue", np.nan)) if pd.notna(info.get("enterpriseValue", np.nan)) else np.nan,
                trailing_pe=float(info.get("trailingPE", np.nan)) if pd.notna(info.get("trailingPE", np.nan)) else np.nan,
                price_to_book=float(info.get("priceToBook", np.nan)) if pd.notna(info.get("priceToBook", np.nan)) else np.nan,
                income=income.tail(self.config.annual_statement_limit),
                balance=balance.tail(self.config.annual_statement_limit),
                cashflow=cashflow.tail(self.config.annual_statement_limit),
            )
        except Exception as exc:
            print(f"[ERROR] Failed to fetch {ticker}: {exc}")
            return None

    def fetch_price_history(self, tickers: List[str]) -> pd.DataFrame:
        all_tickers = sorted(set(tickers + [self.config.benchmark]))
        raw = yf.download(
            all_tickers,
            start=self.config.price_start_date,
            end=self.config.price_end_date,
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if raw.empty:
            raise RuntimeError("No price data returned from yfinance.")
        if isinstance(raw.columns, pd.MultiIndex):
            close = pd.DataFrame({t: raw[t]["Close"] for t in all_tickers if t in raw.columns.get_level_values(0)})
        else:
            close = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
        close.index = pd.to_datetime(close.index)
        return close.sort_index().dropna(how="all")


class FinancialModelingPrepProvider:
    BASE = "https://financialmodelingprep.com/api/v3"

    def __init__(self, config: ProjectConfig):
        if not config.fmp_api_key:
            raise ValueError("Set FMP_API_KEY before using the FMP provider.")
        self.config = config

    def _get(self, endpoint: str, params: Optional[dict] = None):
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
# COLAB CELL 6 — FUNDAMENTAL DATA PIPELINE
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
    dates = sorted(set(company.income.index).union(company.balance.index).union(company.cashflow.index))
    records = []
    for date in dates:
        income_row = company.income.loc[date] if date in company.income.index else pd.Series(dtype=float)
        balance_row = company.balance.loc[date] if date in company.balance.index else pd.Series(dtype=float)
        cashflow_row = company.cashflow.loc[date] if date in company.cashflow.index else pd.Series(dtype=float)
        records.append({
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
        })
    return pd.DataFrame(records).sort_values(["ticker", "date"])


def collect_fundamentals(config: ProjectConfig, provider_name: str = "yfinance") -> pd.DataFrame:
    ensure_dirs(config)
    provider = FinancialModelingPrepProvider(config) if provider_name.lower() == "fmp" else YahooFinanceProvider(config)
    panels, failures = [], []
    for i, ticker in enumerate(config.tickers, start=1):
        print(f"[{i:03d}/{len(config.tickers):03d}] Fetching {ticker}...")
        company = provider.fetch_company_data(ticker)
        if company is None:
            failures.append(ticker)
            continue
        panel = company_to_financial_panel(company)
        if not panel.empty:
            panels.append(panel)
        else:
            failures.append(ticker)
        time.sleep(config.pause_seconds)
    if not panels:
        raise RuntimeError("No fundamental data collected.")
    result = pd.concat(panels, ignore_index=True).sort_values(["ticker", "date"])
    result.to_csv(Path(config.output_dir) / "raw_fundamental_panel.csv", index=False)
    if failures:
        print("Failed tickers:", failures)
    return result

# ============================================================
# COLAB CELL 7 — FEATURE ENGINEERING AND QUALITY SCORING
# ============================================================

QUALITY_METRICS = [
    "roic", "roe", "gross_margin", "operating_margin", "interest_coverage",
    "fcf_margin", "debt_to_equity", "accruals", "earnings_volatility"
]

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


def engineer_quality_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy().sort_values(["ticker", "date"])
    df["total_debt"] = df["total_debt"].fillna(0.0)
    df["computed_fcf"] = df["operating_cash_flow"] + df["capex"].fillna(0.0)
    df["free_cash_flow"] = df["free_cash_flow"].fillna(df["computed_fcf"])

    for col in ["total_assets", "shareholders_equity"]:
        df[f"avg_{col}"] = df.groupby("ticker")[col].transform(lambda s: (s + s.shift(1)) / 2).fillna(df[col])

    df["invested_capital"] = df["total_debt"].fillna(0) + df["shareholders_equity"] - df["cash"].fillna(0)
    df.loc[df["invested_capital"] <= 0, "invested_capital"] = np.nan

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
    df["earnings_volatility"] = df.groupby("ticker")["net_income_margin"].transform(lambda s: s.rolling(4, min_periods=3).std())

    df["ev_to_ebitda"] = safe_divide(df["enterprise_value"], df["ebitda"])
    df["pe_estimated"] = safe_divide(df["market_cap"], df["net_income"])
    df["pe"] = df["trailing_pe"].fillna(df["pe_estimated"])
    df["fcf_yield"] = safe_divide(df["free_cash_flow"], df["market_cap"])

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df


def winsorize_series(s: pd.Series, lower: float, upper: float) -> pd.Series:
    if s.dropna().shape[0] < 5:
        return s
    return s.clip(lower=s.quantile(lower), upper=s.quantile(upper))


def sector_zscore(series: pd.Series, sector: pd.Series, min_count: int = 3) -> pd.Series:
    global_mean, global_std = series.mean(skipna=True), series.std(skipna=True)
    if pd.isna(global_std) or global_std == 0:
        global_std = 1.0
    z = pd.Series(index=series.index, dtype=float)
    for sec, idx in sector.groupby(sector).groups.items():
        values = series.loc[idx]
        std = values.std(skipna=True)
        if values.notna().sum() >= min_count and pd.notna(std) and std != 0:
            z.loc[idx] = (values - values.mean(skipna=True)) / std
        else:
            z.loc[idx] = (values - global_mean) / global_std
    return z


def score_quality_cross_section(df: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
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
    scored = scored.sort_values("quality_score", ascending=False)
    return scored


def latest_quality_screen(features: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    latest = features.dropna(subset=["ticker", "date"]).sort_values(["ticker", "date"]).groupby("ticker", as_index=False).tail(1).reset_index(drop=True)
    latest = score_quality_cross_section(latest, config)
    latest["valuation_flag"] = np.select(
        [latest["fcf_yield"] > latest["fcf_yield"].median(skipna=True), latest["pe"] < latest["pe"].median(skipna=True)],
        ["High FCF Yield", "Below-Median P/E"],
        default="Neutral/Expensive"
    )
    return latest

# ============================================================
# COLAB CELL 8 — BACKTEST ENGINE
# ============================================================

def get_asof_fundamentals(features: pd.DataFrame, asof_date: pd.Timestamp) -> pd.DataFrame:
    eligible = features[features["date"] <= asof_date].copy()
    if eligible.empty:
        return pd.DataFrame()
    return eligible.sort_values(["ticker", "date"]).groupby("ticker", as_index=False).tail(1).reset_index(drop=True)


def select_baskets(scored: pd.DataFrame, top_q: float, bottom_q: float) -> Tuple[List[str], List[str]]:
    clean = scored.dropna(subset=["quality_score"]).sort_values("quality_score", ascending=False)
    if len(clean) < 10:
        return [], []
    top_n = max(2, int(math.ceil(len(clean) * top_q)))
    bottom_n = max(2, int(math.ceil(len(clean) * bottom_q)))
    return clean.head(top_n)["ticker"].tolist(), clean.tail(bottom_n)["ticker"].tolist()


def backtest_quality_baskets(features: pd.DataFrame, prices: pd.DataFrame, config: ProjectConfig):
    prices = prices.sort_index().dropna(how="all")
    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan)
    dates = make_rebalance_dates(config.price_start_date, config.price_end_date, config.rebalance_month, config.rebalance_day)
    daily_records, holdings_records, score_snapshots = [], [], []
    tc = config.transaction_cost_bps / 10_000

    for i in range(len(dates) - 1):
        rebalance_date, next_date = dates[i], dates[i + 1]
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
        if len(top_ret) > 0:
            top_ret.iloc[0] -= tc
            bottom_ret.iloc[0] -= tc

        tmp = pd.DataFrame({
            "date": period_returns.index,
            "top_quality": top_ret.values,
            "bottom_quality": bottom_ret.values,
            "quality_long_short": (top_ret - bottom_ret).values,
            "benchmark": benchmark_ret.reindex(period_returns.index).values,
            "rebalance_date": rebalance_date,
        })
        daily_records.append(tmp)

        holdings_records += [{"rebalance_date": rebalance_date, "basket": "Top Quality", "ticker": t} for t in top]
        holdings_records += [{"rebalance_date": rebalance_date, "basket": "Bottom Quality", "ticker": t} for t in bottom]
        snapshot = scored[["ticker", "sector", "quality_score", "quality_rank"]].copy()
        snapshot["rebalance_date"] = rebalance_date
        score_snapshots.append(snapshot)

    if not daily_records:
        raise RuntimeError("Backtest produced no periods. Try earlier data or more tickers.")
    daily = pd.concat(daily_records, ignore_index=True).drop_duplicates(subset=["date"]).set_index("date").sort_index()
    holdings = pd.DataFrame(holdings_records)
    snapshots = pd.concat(score_snapshots, ignore_index=True) if score_snapshots else pd.DataFrame()
    return daily, holdings, snapshots


def calculate_performance_metrics(backtest_returns: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    rows = []
    for col in ["top_quality", "bottom_quality", "quality_long_short", "benchmark"]:
        r = backtest_returns[col].dropna()
        rows.append({
            "strategy": col,
            "annual_return": annualize_return(r),
            "annual_volatility": annualize_volatility(r),
            "sharpe_ratio": sharpe_ratio(r, config.risk_free_rate_annual),
            "max_drawdown": max_drawdown_from_returns(r),
            "daily_hit_rate": (r > 0).mean(),
            "skew": stats.skew(r, nan_policy="omit") if len(r) > 2 else np.nan,
            "kurtosis": stats.kurtosis(r, nan_policy="omit") if len(r) > 2 else np.nan,
        })
    return pd.DataFrame(rows)

# ============================================================
# COLAB CELL 9 — VISUALIZATIONS AND REPORT GENERATION
# ============================================================

def create_visualizations(screen: pd.DataFrame, backtest_returns: pd.DataFrame, perf: pd.DataFrame, config: ProjectConfig):
    figures = {}
    top20 = screen.sort_values("quality_score", ascending=False).head(20)

    figures["top_quality_ranking"] = px.bar(
        top20.sort_values("quality_score"), x="quality_score", y="ticker", color="sector", orientation="h",
        title="Top 20 Stocks by Sector-Neutral Quality Score",
        hover_data=["sector", "industry", "roic", "roe", "gross_margin", "fcf_margin", "debt_to_equity", "fcf_yield"]
    )

    metric_cols = [c for c in screen.columns if c.startswith("z_")]
    heat = screen.sort_values("quality_score", ascending=False).head(30).set_index("ticker")[metric_cols]
    heat.columns = [c.replace("z_", "") for c in heat.columns]
    figures["factor_heatmap"] = px.imshow(heat, aspect="auto", title="Quality Factor Z-Score Heatmap: Top 30 Stocks")

    figures["quality_vs_valuation"] = px.scatter(
        screen, x="quality_score", y="fcf_yield", size="market_cap", color="sector", hover_name="ticker",
        hover_data=["pe", "ev_to_ebitda", "roic", "operating_margin"],
        title="Quality Score vs FCF Yield: Quality at a Reasonable Price Overlay"
    )

    eq = (1 + backtest_returns[["top_quality", "bottom_quality", "quality_long_short", "benchmark"]].fillna(0)).cumprod()
    figures["backtest_equity_curve"] = px.line(eq, title="Backtest Equity Curve: High Quality vs Low Quality Baskets", labels={"value": "Growth of $1"})

    dd = eq / eq.cummax() - 1
    figures["drawdown"] = px.line(dd, title="Drawdowns by Strategy", labels={"value": "Drawdown"})

    corr_metrics = ["roic", "roe", "gross_margin", "operating_margin", "interest_coverage", "fcf_margin", "debt_to_equity", "accruals", "earnings_volatility", "fcf_yield", "pe", "ev_to_ebitda"]
    corr = screen[corr_metrics].corr(numeric_only=True)
    figures["factor_correlation"] = px.imshow(corr, title="Metric Correlation Matrix", zmin=-1, zmax=1)

    figures["sector_boxplot"] = px.box(screen, x="sector", y="quality_score", points="all", hover_name="ticker", title="Quality Score Distribution by Sector")

    perf_plot = perf.melt(id_vars="strategy", value_vars=["annual_return", "annual_volatility", "sharpe_ratio", "max_drawdown"])
    figures["performance_summary"] = px.bar(perf_plot, x="strategy", y="value", color="variable", barmode="group", title="Backtest Performance Summary")
    return figures


def save_figures(figures: Dict[str, go.Figure], config: ProjectConfig) -> Dict[str, str]:
    paths = {}
    for name, fig in figures.items():
        path = Path(config.report_dir) / f"{name}.html"
        fig.write_html(str(path), include_plotlyjs="cdn")
        paths[name] = str(path)
    return paths


def pct(x):
    return "N/A" if pd.isna(x) else f"{x:.2%}"


def generate_research_report(screen: pd.DataFrame, perf: pd.DataFrame, figure_paths: Dict[str, str], config: ProjectConfig) -> str:
    top_names = screen.sort_values("quality_score", ascending=False).head(10)[["ticker", "sector", "quality_score", "roic", "roe", "fcf_yield", "pe"]]
    perf_md = perf.copy()
    for col in ["annual_return", "annual_volatility", "max_drawdown", "daily_hit_rate"]:
        perf_md[col] = perf_md[col].map(pct)
    perf_md["sharpe_ratio"] = perf_md["sharpe_ratio"].map(lambda x: "N/A" if pd.isna(x) else f"{x:.2f}")

    report = f"""# Fundamental Quality Factor Screener — Research Report

## Executive summary
This project ranks equities using a sector-neutral quality score built from profitability, operating efficiency, balance-sheet strength, cash-flow quality, accruals, and earnings stability.

## Methodology
Metrics are winsorized, direction-adjusted, and standardized within sectors. The model ranks high-quality companies separately from valuation overlays so the project can identify both business quality and quality-at-a-reasonable-price candidates.

## Top 10 ranked stocks
{top_names.to_markdown(index=False)}

## Backtest performance
{perf_md.to_markdown(index=False)}

## Dashboard files
"""
    for name, path in figure_paths.items():
        report += f"- `{name}`: `{path}`\n"

    report += """
## Limitations
- Free fundamentals can be missing or restated.
- Current ticker universe creates survivorship bias.
- Reporting lag approximates point-in-time data, but does not fully solve look-ahead bias.
- Banks, REITs, insurers, and utilities need sector-specific accounting models.

## Upgrades
- Add SEC filing dates.
- Add Compustat/FactSet-style point-in-time fundamentals.
- Add CVXPY portfolio optimization.
- Add Streamlit dashboard.
- Add Fama-French factor attribution.
"""
    path = Path(config.report_dir) / "quality_factor_research_report.md"
    path.write_text(report, encoding="utf-8")
    return str(path)

# ============================================================
# COLAB CELL 10 — RUN FULL PROJECT
# ============================================================

raw_panel = collect_fundamentals(CONFIG, provider_name="yfinance")
features = engineer_quality_features(raw_panel)
features.to_csv(Path(CONFIG.output_dir) / "engineered_quality_features.csv", index=False)

screen = latest_quality_screen(features, CONFIG)
screen.to_csv(Path(CONFIG.output_dir) / "latest_quality_screen.csv", index=False)

price_provider = YahooFinanceProvider(CONFIG)
prices = price_provider.fetch_price_history(CONFIG.tickers)
prices.to_csv(Path(CONFIG.output_dir) / "adjusted_close_prices.csv")

backtest_returns, holdings, score_snapshots = backtest_quality_baskets(features, prices, CONFIG)
backtest_returns.to_csv(Path(CONFIG.output_dir) / "backtest_daily_returns.csv")
holdings.to_csv(Path(CONFIG.output_dir) / "backtest_holdings.csv", index=False)
score_snapshots.to_csv(Path(CONFIG.output_dir) / "backtest_score_snapshots.csv", index=False)

perf = calculate_performance_metrics(backtest_returns, CONFIG)
perf.to_csv(Path(CONFIG.output_dir) / "backtest_performance_metrics.csv", index=False)

figures = create_visualizations(screen, backtest_returns, perf, CONFIG)
figure_paths = save_figures(figures, CONFIG)
report_path = generate_research_report(screen, perf, figure_paths, CONFIG)

print("Project complete.")
print("Report path:", report_path)

display(screen.head(20)[["ticker", "sector", "quality_score", "roic", "roe", "gross_margin", "operating_margin", "fcf_margin", "fcf_yield", "pe", "ev_to_ebitda"]])
display(perf)

# ============================================================
# COLAB CELL 11 — SHOW DASHBOARD CHARTS
# ============================================================

for name, fig in figures.items():
    fig.show()

# ============================================================
# COLAB CELL 12 — FINAL REPORT PREVIEW
# ============================================================

with open(report_path, "r", encoding="utf-8") as f:
    display(Markdown(f.read()))
