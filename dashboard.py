"""Build a self-contained HTML dashboard from the saved project snapshot."""
import json
import math
from pathlib import Path
from html import escape
from urllib.parse import urlsplit
import pandas as pd
import market as m


def build(mode, card):
    store = m.OUT / mode
    report = json.loads((store / "outlook.json").read_text(encoding="utf8"))
    rows = report["rows"]
    if len(rows) != 8 or {(x["ticker"], x["quarter"]) for x in rows} != {
            (t,q) for t in m.TARGETS for q in ("Q1","Q2")}:
        raise ValueError("Expected two quarters for each partner. Run Notebook 12.")
    fits = pd.read_csv(m.OUT / "sensitivity_windows.csv")
    slopes = {}
    for n in (63,126,252):
        fit = fits[fits.sessions == n].set_index("ticker")
        if len(fit)!=4 or not fit.end.eq(m.BASELINE).all():
            raise ValueError("Check the sensitivity window")
        slopes[n] = fit.loc[m.TARGETS,["qqq_beta","nvda_beta"]].to_dict("index")
    documents = {}
    for row in rows:
        beta = slopes[252][row["ticker"]]
        for case, moves in report["assumptions"][row["quarter"]].items():
            value = beta["qqq_beta"]*moves["QQQ"] + beta["nvda_beta"]*moves["NVDA"]
            if not math.isclose(value,row[case],abs_tol=1e-10):
                raise ValueError("Outlook and fitted slopes differ. Rerun Notebook 12.")
        for ref in row["refs"]:
            file = (m.OUT / ref["path"].split("#")[0]).resolve()
            if (not file.is_relative_to(m.ROOT/"output/pdf") or not file.is_file()
                    or urlsplit(ref["url"]).scheme != "https" or ref["date"] > m.CUTOFF):
                raise ValueError("Invalid document reference")
            documents[ref["label"]] = ref
    prices = m.history().loc["2026-09-01":m.LAST, m.SYMBOLS]
    if prices.isna().any().any() or prices.index[-1] != m.LAST:
        raise ValueError("Incomplete price history")
    metrics = {x["ticker"]:{k:x[k] for k in ("volatility","mae","flat","folds")}
               for x in rows if x["quarter"]=="Q1"}
    data = dict(assumptions=report["assumptions"], tickers=m.TARGETS, slopes=slopes,
                history=prices.round(6).to_dict("split"), metrics=metrics, docs=list(documents.values()))
    blocks=[]
    for q in ("Q1","Q2"):
        cards="".join(card(x) for x in rows if x["quarter"]==q)
        blocks.append(f'<section id="{q}" {"" if q=="Q1" else "hidden"}>'
                      '<div class="head"><span>Company</span><span>Bear</span><span>Base</span>'
                      f'<span>Bull</span><span>Base view</span></div>{cards}</section>')
    template=(m.ROOT/"dashboard.html.in").read_text(encoding="utf8")
    payload=json.dumps(data, allow_nan=False, ensure_ascii=True).replace("<", r"\u003c")
    html=(template.replace("{{STYLE}}",(m.ROOT/"dashboard.css").read_text(encoding="utf8"))
          .replace("{{SCRIPT}}",(m.ROOT/"dashboard.js").read_text(encoding="utf8"))
          .replace("{{MODE}}",escape(mode)).replace("{{SECTIONS}}","".join(blocks))
          .replace("{{DATA}}",payload))
    dest=m.OUT/"dashboard.html"
    dest.write_text(html,encoding="utf8")
    return dest
