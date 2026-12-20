"""Point-in-time market snapshot and conditional factor analysis."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "market"
OUT = ROOT / "output" / "research"
OUT.mkdir(parents=True, exist_ok=True)
TARGETS = ["CRWV", "NBIS", "APLD", "IREN"]
SYMBOLS = TARGETS + ["NVDA", "QQQ", "SPY", "SMH"]
CUTOFF = "2026-12-20"
LAST = "2026-12-18"
START = "2024-12-20"
BASELINE = "2026-12-04"
FACTORS = ["QQQ", "NVDA"]

def snapshot(refresh=False):
    DATA.mkdir(parents=True, exist_ok=True)
    frames = []
    for ticker in SYMBOLS:
        path = DATA / f"{ticker}.csv"
        if refresh or not path.exists():
            import yfinance as yf
            yf.set_tz_cache_location(str(ROOT / "tmp" / "yf"))
            df = yf.Ticker(ticker).history(start=START, end=CUTOFF, auto_adjust=False,
                                           actions=False, raise_errors=True)
            df.index = df.index.tz_localize(None)
            df = df[["Open","High","Low","Close","Adj Close","Volume"]].rename(
                columns={"Adj Close":"adjusted"}).rename_axis("date").reset_index()
        else:
            df = pd.read_csv(path, parse_dates=["date"])
        if (len(df) < 300 or df.date.duplicated().any() or not df.date.is_monotonic_increasing
                or df.date.max() != pd.Timestamp(LAST) or df.date.min() < pd.Timestamp(START)
                or not np.isfinite(df.adjusted).all() or (df.adjusted <= 0).any()):
            raise ValueError(f"Check price coverage and adjusted closes for {ticker}")
        if refresh or not path.exists():
            df.to_csv(path, index=False)
        frames.append(df.assign(ticker=ticker))
    prices = pd.concat(frames, ignore_index=True)
    prices.date = prices.date.dt.strftime("%Y-%m-%d")
    with sqlite3.connect(OUT / "market.sqlite") as db:
        prices.to_sql("prices", db, if_exists="replace", index=False)
        db.execute("CREATE UNIQUE INDEX prices_key ON prices(ticker,date)")
    return prices.groupby("ticker").agg(first=("date","min"),last=("date","max"),sessions=("date","size"))

def history():
    with sqlite3.connect(OUT / "market.sqlite") as db:
        df = pd.read_sql("SELECT date,ticker,adjusted FROM prices WHERE date <= ? ORDER BY date",
                         db, params=[LAST])
    return df.pivot(index="date",columns="ticker",values="adjusted")

def fit(r, ticker):
    """No-intercept slopes and the fraction of variance explained in sample."""
    x = r[FACTORS].to_numpy()
    y = r[ticker].to_numpy()
    if len(y) <= 2 or not np.isfinite(x).all() or not np.isfinite(y).all() or y.var() == 0:
        raise ValueError(f"Insufficient variation or missing observations for {ticker}")
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < len(FACTORS):
        raise ValueError("Cannot separate the two factors")
    residuals = y - x @ beta
    return beta, 1 - residuals.var()/y.var()

def sensitivities(returns, windows=(63,126,252)):
    """Compare trailing windows with the same pre-announcement ending date."""
    rows = []
    for n in windows:
        train = returns.loc[:BASELINE, TARGETS + FACTORS].tail(n)
        if len(train) != n or train.index[-1] != BASELINE or train.isna().any().any():
            raise ValueError("Incomplete common training window")
        x = train[FACTORS].to_numpy()
        for ticker in TARGETS:
            beta, score = fit(train, ticker)
            y = train[ticker].to_numpy()
            residual = y - x @ beta
            total = ((y - y.mean())**2).sum()
            q_only = np.linalg.lstsq(x[:, :1], y, rcond=None)[0]
            q_error = y - x[:, :1] @ q_only
            rows.append(dict(ticker=ticker, sessions=n, start=train.index[0], end=train.index[-1],
                             qqq_beta=beta[0], nvda_beta=beta[1], correlation=train[ticker].corr(train.NVDA),
                             volatility=train[ticker].std()*np.sqrt(252), explained_variance=score,
                             centered_r2=1 - residual @ residual / total,
                             incremental_r2=(q_error @ q_error - residual @ residual) / total,
                             residual_daily_sd=residual.std(ddof=1)))
    return pd.DataFrame(rows)

def stress(stats, nvda=-0.10, qqq=0.0):
    """Apply one hypothetical pair of daily factor returns, expressed as decimals."""
    if not np.isfinite([nvda, qqq]).all() or min(nvda, qqq) < -1:
        raise ValueError("Invalid factor return")
    frame = pd.DataFrame(index=stats.index)
    frame["nvda_move"] = nvda
    frame["qqq_move"] = qqq
    frame["nvda_component"] = stats.nvda_beta * nvda
    frame["qqq_component"] = stats.qqq_beta * qqq
    frame["modeled"] = frame.nvda_component + frame.qqq_component
    return frame

def forecast_scores(folds):
    """Score forecasts without using the realized-factor reconstruction."""
    rows = []
    for ticker, group in folds.groupby("ticker", sort=False):
        errors = group.forecast - group.actual
        flat = group.actual.abs().mean()
        mae = errors.abs().mean()
        rows.append(dict(ticker=ticker, folds=len(group), model_mae=mae, flat_mae=flat,
                         mae_gap=mae-flat, rmse=np.sqrt((errors**2).mean()),
                         directional_accuracy=(np.sign(group.forecast)==np.sign(group.actual)).mean(),
                         wins=int((errors.abs() < group.actual.abs()).sum())))
    return pd.DataFrame(rows).set_index("ticker")

def analyze():
    prices = history()
    returns = prices.pct_change(fill_method=None)
    stats, checks = [], []
    for t in TARGETS:
        r = returns[[t,"NVDA","QQQ"]].dropna()
        train = r.loc[:BASELINE].tail(252)
        if len(train) < 252:
            raise ValueError(f"Insufficient baseline for {t}")
        (q,n), score = fit(train,t)
        stats.append(dict(ticker=t, qqq_beta=q, nvda_beta=n, correlation=train[t].corr(train.NVDA),
                          volatility=train[t].std()*np.sqrt(252), fit_score=score,
                          dec7=r.loc["2026-12-07",t], dec10=r.loc["2026-12-10",t],
                          through_cutoff=prices.loc[LAST,t]/prices.loc["2026-12-04",t]-1))
        # Non-overlapping 63-session holdouts. Only realized factors enter attribution.
        for i in range(126,len(r)-62,63):
            past, test = r.iloc[i-126:i], r.iloc[i:i+63]
            beta,_ = fit(past,t)
            realized = (1+test).prod()-1
            attribution = (1+test[["QQQ","NVDA"]].to_numpy()@beta).prod()-1
            prediction = (1+past[["QQQ","NVDA"]].mean().to_numpy()@beta)**63-1
            checks.append(dict(ticker=t, origin=past.index[-1], end=test.index[-1],
                               actual=realized[t], conditional=attribution, forecast=prediction,
                               absolute_error=abs(prediction-realized[t]), flat_error=abs(realized[t])))
    for name,rows in [("factors",stats),("backtest",checks)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv", index=False)
    return pd.DataFrame(stats).set_index("ticker"), pd.DataFrame(checks)

if __name__ == "__main__":
    print(snapshot())
    print(analyze()[0].round(3))
