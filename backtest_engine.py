# -*- coding: utf-8 -*-
"""
Motore Python per il progetto Backtesting Lab.
Genera output statici per GitHub Pages:
- outputs/equity_curve_markowitz.png
- outputs/equity_curve_black_litterman.png
- outputs/equity_curve_comparison.png
- outputs/r2_by_year.png
- outputs/summary_metrics.csv
- outputs/event_analysis.csv
- outputs/prediction_errors.csv
- outputs/vif.csv

Esecuzione:
    pip install -r requirements.txt
    python engine/backtest_engine.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import pandas_datareader.data as web
import statsmodels.api as sm
import yfinance as yf
from pypfopt import black_litterman, risk_models
from pypfopt.black_litterman import BlackLittermanModel
from pypfopt.efficient_frontier import EfficientFrontier
from scipy.optimize import minimize
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# CONFIGURAZIONE PORTAFOGLIO
# ============================================================================
TICKERS = ["MSFT", "JPM", "JNJ", "AMZN", "WMT", "XOM", "CAT", "NEE", "FCX", "GOOGL"]
FRED_PERCENT_SERIES = ["FEDFUNDS", "UNRATE"]
CURRENCIES = ["CHF=X"]
VIX = ["^VIX"]
BENCHMARK = ["SPY"]
MACRO_INDICATORS = ["FEDFUNDS", "UNRATE", "CHF=X", "^VIX"]

DOWNLOAD_START = "2007-01-01"
DOWNLOAD_END = "2024-12-31"
BACKTEST_START_YEAR = 2012
BACKTEST_END_YEAR = 2024
TRAIN_WINDOW_YEARS = 5
DELTA = 2.5


def download_prices(tickers: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    """Scarica prezzi adjusted/close da Yahoo Finance e restituisce un DataFrame pulito."""
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            close = data["Close"]
        elif "Adj Close" in data.columns.get_level_values(0):
            close = data["Adj Close"]
        else:
            raise ValueError("Formato dati Yahoo Finance non riconosciuto")
    else:
        close = data[["Close"]] if "Close" in data else data
        if len(tickers) == 1:
            close.columns = tickers

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])

    return close.dropna(how="all")


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_stats(series: pd.Series) -> dict[str, float]:
    returns = series.pct_change().dropna()
    cumulative_return = (series.iloc[-1] / series.iloc[0]) - 1
    volatility = returns.std() * np.sqrt(12)
    sharpe = returns.mean() / returns.std() * np.sqrt(12) if returns.std() != 0 else np.nan
    drawdown = series / series.cummax() - 1
    max_dd = drawdown.min()
    return {
        "Return": cumulative_return,
        "Volatility": volatility,
        "Sharpe": sharpe,
        "Max Drawdown": max_dd,
    }


def markowitz_min_volatility(returns: pd.DataFrame) -> pd.Series:
    mean_returns = returns.mean() * 12
    cov_matrix = returns.cov() * 12
    n_assets = len(mean_returns)

    def portfolio_volatility(weights: np.ndarray) -> float:
        return float(np.sqrt(weights.T @ cov_matrix @ weights))

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(n_assets))
    initial_weights = np.ones(n_assets) / n_assets

    result = minimize(portfolio_volatility, initial_weights, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise ValueError(f"Ottimizzazione Markowitz fallita: {result.message}")

    return pd.Series(result.x, index=returns.columns)


def format_weights(weights: pd.Series) -> pd.Series:
    weights = weights.copy().clip(lower=0)
    weights = weights[weights > 1e-6]
    return (weights / weights.sum()).round(6)


def apply_weights_to_returns(returns_test: pd.DataFrame, weights: pd.Series) -> pd.Series:
    returns_test = returns_test[weights.index]
    return returns_test.dot(weights)


def risk_parity_weights(cov_matrix: pd.DataFrame) -> pd.Series:
    cov = cov_matrix.values
    tickers = cov_matrix.columns
    n_assets = len(tickers)

    def portfolio_volatility(weights: np.ndarray) -> float:
        return float(np.sqrt(weights.T @ cov @ weights))

    def risk_contribution(weights: np.ndarray) -> np.ndarray:
        portfolio_vol = portfolio_volatility(weights)
        marginal_risk = cov @ weights
        return weights * marginal_risk / portfolio_vol

    def objective(weights: np.ndarray) -> float:
        rc = risk_contribution(weights)
        target_rc = np.ones(n_assets) * rc.mean()
        return float(np.sum((rc - target_rc) ** 2))

    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1},)
    bounds = tuple((0, 1) for _ in range(n_assets))
    initial_weights = np.ones(n_assets) / n_assets

    result = minimize(objective, initial_weights, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise ValueError("Ottimizzazione Risk Parity non riuscita")

    return pd.Series(result.x, index=tickers)


def save_line_chart(series: pd.Series | pd.DataFrame, title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if isinstance(series, pd.Series):
        ax.plot(series.index, series.values, linewidth=1.8, label=series.name or title)
    else:
        for col in series.columns:
            ax.plot(series.index, series[col], linewidth=1.6, label=col)
        ax.legend(loc="upper left", frameon=False)

    ax.set_title(title, fontsize=20, fontweight="bold", loc="left", pad=16)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel("Time", fontsize=12)
    ax.grid(True, linewidth=0.5, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_comparison_chart(df_confronto: pd.DataFrame, path: Path) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
    fig.patch.set_facecolor("#061a33")
    ax.set_facecolor("#061a33")

    colors = ["#f4c542", "#7fd6ff", "#ffffff"]
    for i, col in enumerate(df_confronto.columns):
        ax.plot(df_confronto.index, df_confronto[col], lw=1.4, color=colors[i % len(colors)], label=col)
        ax.scatter(
            df_confronto.index[-1],
            df_confronto[col].iloc[-1],
            s=55,
            color=colors[i % len(colors)],
            edgecolors="white",
            linewidth=0.4,
            zorder=5,
        )

    ax.set_title("Equity Curve Comparison", fontsize=22, color="white", fontweight="bold", loc="left", pad=20)
    ax.set_ylabel("Portfolio Value", fontsize=13, color="white")
    ax.set_xlabel("Time", fontsize=13, color="white")
    ax.grid(True, which="major", color="#33506e", linewidth=0.7)
    ax.minorticks_on()
    ax.grid(True, which="minor", color="#203b59", linewidth=0.35)
    ax.tick_params(colors="white", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("white")
    ax.spines["bottom"].set_color("white")
    leg = ax.legend(loc="upper left", frameon=False, fontsize=12)
    for text in leg.get_texts():
        text.set_color("white")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    plt.style.use("default")


def main() -> None:
    print("Avvio motore di backtesting...")

    prices_daily = download_prices(TICKERS, DOWNLOAD_START, DOWNLOAD_END)
    prices_monthly = prices_daily.resample("MS").last().ffill()
    benchmark = download_prices(BENCHMARK, DOWNLOAD_START, DOWNLOAD_END)

    currencies = download_prices(CURRENCIES, DOWNLOAD_START, DOWNLOAD_END).resample("MS").last().dropna()
    currency_returns = currencies.pct_change().dropna()

    vix = download_prices(VIX, DOWNLOAD_START, DOWNLOAD_END).resample("MS").last().dropna()
    vix_returns = vix.pct_change().dropna()

    fred_macro = web.DataReader(FRED_PERCENT_SERIES, "fred", start=DOWNLOAD_START, end=DOWNLOAD_END)
    fred_macro = fred_macro.resample("MS").last().ffill().pct_change().dropna()

    macro_final = pd.concat([fred_macro, vix_returns, currency_returns], axis=1).dropna()
    final_data = pd.concat([prices_monthly, macro_final], axis=1).dropna()
    asset_monthly_returns = prices_monthly.pct_change().dropna()

    # ---------------------------------------------------------------------
    # MARKOWITZ OUT-OF-SAMPLE
    # ---------------------------------------------------------------------
    markowitz_returns_history = []
    for year in range(BACKTEST_START_YEAR, BACKTEST_END_YEAR + 1):
        train_start = year - TRAIN_WINDOW_YEARS
        train_end = year - 1
        returns_train = calculate_returns(prices_monthly[TICKERS].loc[str(train_start):str(train_end)])
        returns_test = calculate_returns(prices_monthly[TICKERS].loc[str(year)])
        weights = format_weights(markowitz_min_volatility(returns_train))
        portfolio_returns = apply_weights_to_returns(returns_test, weights)
        markowitz_returns_history.append(portfolio_returns)

    markowitz_returns = pd.concat(markowitz_returns_history)
    equity_curve_markowitz = (1 + markowitz_returns).cumprod()
    equity_curve_markowitz.name = "Markowitz"
    save_line_chart(equity_curve_markowitz, "Equity Curve - Markowitz Out-of-Sample", "Portfolio Value", OUTPUT_DIR / "equity_curve_markowitz.png")

    # ---------------------------------------------------------------------
    # REGRESSIONI MACRO PER VIEWS BLACK-LITTERMAN
    # ---------------------------------------------------------------------
    lag_fast = 1
    lag_slow = 2
    predictions_history = []
    effective_returns_history = []
    r_squared_history = []
    last_X_for_vif = None

    for year in range(BACKTEST_START_YEAR, BACKTEST_END_YEAR + 1):
        train_start = year - TRAIN_WINDOW_YEARS
        train_end = year - 1
        returns_train_all = prices_monthly.loc[str(train_start):str(train_end)].pct_change().dropna()
        macro_train = final_data[MACRO_INDICATORS].loc[str(train_start):str(train_end)]
        merged = pd.concat([returns_train_all, macro_train], axis=1).dropna()

        year_predictions = {"Anno_Previsione": year}
        r2_year = {"Anno": year}

        for ticker in TICKERS:
            data = merged.copy()
            if data.empty:
                continue

            data["Stock_Return_Lag1"] = merged[ticker].shift(lag_fast)
            data["FEDFUNDS_Diff_Lag1"] = merged["FEDFUNDS"].shift(lag_fast)
            data["UNRATE_Diff_Lag2"] = merged["UNRATE"].shift(lag_slow)
            data["CHF=X_Diff_Lag1"] = merged["CHF=X"].shift(lag_fast)
            data["VIX_Diff_Lag1"] = merged["^VIX"].shift(lag_fast)
            data.replace([np.inf, -np.inf], np.nan, inplace=True)
            data = data.dropna()

            if len(data) < 10:
                continue

            regressors = [
                "Stock_Return_Lag1",
                "FEDFUNDS_Diff_Lag1",
                "UNRATE_Diff_Lag2",
                "CHF=X_Diff_Lag1",
                "VIX_Diff_Lag1",
            ]
            y = data[ticker]
            X = sm.add_constant(data[regressors])
            last_X_for_vif = X.copy()

            last_macro = macro_train.iloc[-1]
            last_return = merged[ticker].iloc[-1]
            X_new = pd.DataFrame(
                {
                    "Stock_Return_Lag1": [last_return],
                    "FEDFUNDS_Diff_Lag1": [last_macro["FEDFUNDS"]],
                    "UNRATE_Diff_Lag2": [last_macro["UNRATE"]],
                    "CHF=X_Diff_Lag1": [last_macro["CHF=X"]],
                    "VIX_Diff_Lag1": [last_macro["^VIX"]],
                }
            )
            X_new = sm.add_constant(X_new, has_constant="add")
            model = sm.OLS(y, X).fit()
            prediction = float(model.predict(X_new).iloc[0] * 12)

            year_predictions[ticker] = prediction
            r2_year[ticker] = float(model.rsquared)

        predictions_history.append(year_predictions)
        r_squared_history.append(r2_year)

        start_price = prices_monthly[TICKERS].loc[str(year)].iloc[0]
        end_price = prices_monthly[TICKERS].loc[str(year)].iloc[-1]
        effective_return = ((end_price / start_price) - 1).round(4)
        effective_return.name = year
        effective_returns_history.append(effective_return)

    df_effective = pd.DataFrame(effective_returns_history)
    df_effective.index.name = "Anno"
    df_r2 = pd.DataFrame(r_squared_history).set_index("Anno")
    df_views = pd.DataFrame(predictions_history).set_index("Anno_Previsione")

    errors = []
    for year in df_effective.index:
        for asset in df_effective.columns:
            errors.append(
                {
                    "Anno": year,
                    "Asset": asset,
                    "Previsto": df_views.loc[year, asset],
                    "Effettivo": df_effective.loc[year, asset],
                    "Errore": df_effective.loc[year, asset] - df_views.loc[year, asset],
                    "R-Quadro": df_r2.loc[year, asset],
                }
            )
    df_errors = pd.DataFrame(errors)
    df_errors.to_csv(OUTPUT_DIR / "prediction_errors.csv", index=False)
    df_views.to_csv(OUTPUT_DIR / "views.csv")
    df_r2.to_csv(OUTPUT_DIR / "r_squared.csv")

    r2_by_year = df_r2.mean(axis=1)
    save_line_chart(r2_by_year, "R² medio per anno", "R²", OUTPUT_DIR / "r2_by_year.png")

    if last_X_for_vif is not None:
        vif_data = pd.DataFrame({"Fattore": last_X_for_vif.columns})
        vif_data["VIF"] = [variance_inflation_factor(last_X_for_vif.values, i) for i in range(len(last_X_for_vif.columns))]
        vif_data = vif_data.sort_values(by="VIF", ascending=False).reset_index(drop=True)
        vif_data.to_csv(OUTPUT_DIR / "vif.csv", index=False)

    # ---------------------------------------------------------------------
    # BLACK-LITTERMAN OUT-OF-SAMPLE
    # ---------------------------------------------------------------------
    black_litterman_returns_history = []

    for year in range(BACKTEST_START_YEAR, BACKTEST_END_YEAR + 1):
        train_start = year - TRAIN_WINDOW_YEARS
        train_end = year - 1
        price_train_bl = prices_monthly.loc[str(train_start):str(train_end)]
        returns_test_bl = asset_monthly_returns.loc[str(year)]

        S_bl = risk_models.sample_cov(price_train_bl, frequency=12)
        risk_parity = risk_parity_weights(S_bl)
        synthetic_market_caps = risk_parity * 1_000_000
        implied_returns = black_litterman.market_implied_prior_returns(synthetic_market_caps, DELTA, S_bl)

        views_raw = df_views.loc[year].dropna()
        absolute_views = (views_raw / 100).to_dict()

        bl = BlackLittermanModel(S_bl, pi=implied_returns, absolute_views=absolute_views)
        bl_returns = bl.bl_returns()
        bl_cov = bl.bl_cov()

        ef_bl = EfficientFrontier(bl_returns, bl_cov, weight_bounds=(0, 1))
        ef_bl.max_quadratic_utility(risk_aversion=DELTA)
        weights_series = pd.Series(ef_bl.clean_weights()).reindex(returns_test_bl.columns).fillna(0)

        portfolio_returns = (returns_test_bl * weights_series).sum(axis=1)
        black_litterman_returns_history.append(portfolio_returns)

    black_litterman_returns = pd.concat(black_litterman_returns_history)
    equity_curve_black_litterman = (1 + black_litterman_returns).cumprod()
    equity_curve_black_litterman.name = "Black-Litterman"
    save_line_chart(equity_curve_black_litterman, "Equity Curve - Black-Litterman Out-of-Sample", "Portfolio Value", OUTPUT_DIR / "equity_curve_black_litterman.png")

    # ---------------------------------------------------------------------
    # CONFRONTO STRATEGIE
    # ---------------------------------------------------------------------
    benchmark_return = benchmark.resample("MS").last().ffill().pct_change()
    equity_curve_benchmark = (1 + benchmark_return).cumprod()

    df_comparison = pd.concat([equity_curve_black_litterman, equity_curve_markowitz, equity_curve_benchmark], axis=1)
    df_comparison.columns = ["Black-Litterman", "Markowitz", "S&P 500"]
    df_comparison = df_comparison.dropna().ffill()
    df_comparison.to_csv(OUTPUT_DIR / "equity_curves.csv")
    save_comparison_chart(df_comparison, OUTPUT_DIR / "equity_curve_comparison.png")

    summary = []
    for col in df_comparison.columns:
        stats = portfolio_stats(df_comparison[col])
        stats["Portfolio"] = col
        summary.append(stats)
    summary_df = pd.DataFrame(summary)[["Portfolio", "Return", "Volatility", "Sharpe", "Max Drawdown"]]
    for col in ["Return", "Volatility", "Max Drawdown"]:
        summary_df[col] = (summary_df[col] * 100).round(2).astype(str) + "%"
    summary_df["Sharpe"] = summary_df["Sharpe"].round(2)
    summary_df.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)

    # ---------------------------------------------------------------------
    # ANALISI EVENTI DI MERCATO
    # ---------------------------------------------------------------------
    events = {
        "Euro Debt Crisis aftermath": ("2012-01-01", "2012-12-31"),
        "Taper Tantrum": ("2013-05-01", "2013-09-30"),
        "China Devaluation shock": ("2015-08-01", "2015-10-01"),
        "COVID Crash": ("2020-02-01", "2020-04-30"),
        "Inflation + Rates shock": ("2022-01-01", "2023-03-31"),
        "AI / Tech rally phase": ("2023-01-01", "2024-12-31"),
    }

    event_results = []
    for event, (start, end) in events.items():
        df_event = df_comparison.loc[start:end]
        if df_event.empty:
            continue
        for col in df_event.columns:
            stats = portfolio_stats(df_event[col])
            stats["Event"] = event
            stats["Portfolio"] = col
            event_results.append(stats)

    pd.DataFrame(event_results).to_csv(OUTPUT_DIR / "event_analysis.csv", index=False)

    print(f"Output generati in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
