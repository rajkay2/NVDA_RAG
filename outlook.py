"""Combine conditional scenarios and cited watchlists for the offline dashboard."""
from html import escape
import pandas as pd
import forecast
import research as r
from market import ROOT, OUT, BASELINE, CUTOFF

SCENARIOS = forecast.assumptions()


def response(stats, inputs):
    return float(stats.qqq_beta*inputs["QQQ"] + stats.nvda_beta*inputs["NVDA"])


def generate(scenarios=None, docs=None):
    scenarios = forecast.assumptions() if scenarios is None else scenarios
    windows = pd.read_csv(OUT/"sensitivity_windows.csv")
    scores = pd.read_csv(OUT/"forecast_scores.csv", index_col="ticker")
    rows, table = forecast.calculate(scenarios, windows, scores)
    if docs is None:
        docs = forecast.evidence()
    for doc in docs.values():
        path = (OUT/doc["path"].split("#")[0]).resolve()
        if not path.is_relative_to(ROOT/"output/pdf") or not path.is_file() or doc["date"] > CUTOFF:
            raise ValueError("A citation failed the publication or path check")
    watches, origin = forecast.watchlist(docs)
    for row in rows:
        ticker = row["ticker"]
        refs = [docs[ticker]] + ([docs["CRWV"]] if ticker=="APLD" else []) + [docs["notice"], docs["report"]]
        catalyst, risk = watches[ticker,row["quarter"]]
        authored = (catalyst,risk) == forecast.WATCH[ticker][int(row["quarter"][1])-1]
        row["watchlist_source"] = "Authored" if authored else origin
        row.update(refs=refs, source=refs[0]["label"], catalyst=catalyst, risk=risk,
                   summary=f"{row['exposure']} {catalyst} {risk}")
    report = dict(assumptions=scenarios, as_of=CUTOFF, coefficient_end=BASELINE, mode=r.MODE, rows=rows)
    r.save(f"{r.MODE}/outlook.json",report)
    pd.DataFrame(rows).drop(columns="refs").to_csv(r.STORE/"outlook.csv",index=False)
    table.to_csv(r.STORE/"scenario_components.csv",index=False)
    pd.DataFrame.from_dict(docs,orient="index").to_csv(r.STORE/"outlook_sources.csv",index_label="key")
    return rows


def card(x):
    links = "".join(
        f'<p><a href="{escape(d["path"])}">{escape(d["label"])}</a> &middot; '
        f'<a href="{escape(d["url"])}">Original</a> &middot; {d["date"]}<br>{escape(d["excerpt"])}</p>'
        for d in x["refs"])
    cells="".join(f'<span class="{c}">{x[c]:+.1%}</span>' for c in ["bear","base","bull"])
    notes = f"<p>{escape(x['summary'])}</p>"
    if "exposure" in x:
        notes = f"""<p><b>{x['link']} exposure.</b> {escape(x['exposure'])}</p>
        <small>Conditional watchlist &middot; {escape(x.get('watchlist_source','Authored'))}</small>
        <p><b>Potential upside.</b> {escape(x['catalyst'])}</p>
        <p><b>Downside risk.</b> {escape(x['risk'])}</p>
        <p>Using 63, 126 and 252 sessions, the base estimate ranges from {x['base_low']:+.1%} to {x['base_high']:+.1%}. This range measures sensitivity to the lookback window.</p>"""
    return f"""<details><summary><span><b>{x['ticker']}</b><small>{x['company']}</small></span>
    {cells}<span>{x['view']}</span></summary>
    <article><h3>{x['quarter']} watchlist</h3>{notes}
    <p>QQQ sensitivity {x['qqq_beta']:.2f} &middot; NVDA sensitivity {x['nvda_beta']:.2f} &middot; Annualized historical volatility {x['volatility']:.0%}</p>
    <p>Mean absolute error over {x['folds']} historical windows was {100*x['mae']:.1f} percentage points versus {100*x['flat']:.1f} for a flat forecast.</p>
    <h3>Evidence</h3>{links}</article></details>"""


def dashboard():
    from dashboard import build
    return build(r.MODE, card)
