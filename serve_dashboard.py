"""Optional loopback-only Q&A. Run from the project environment and stop with Ctrl+C."""
import argparse
from datetime import date
from http.server import BaseHTTPRequestHandler
import json
from urllib.parse import unquote, urlsplit

import grounded as g
import market as m
import research as r
from retrieval import STRATEGIES
from reranker import load_model


def answer(question, ticker, day, strategy="dense"):
    if not 1 <= len(question.strip()) <= 500 or date.fromisoformat(day) > date.fromisoformat(m.CUTOFF):
        raise ValueError("Invalid question or date")
    if ticker and ticker not in g.ALIASES:
        raise ValueError("Unknown ticker")
    routes = [(ticker, None)] if ticker else g.plan(question)
    if not routes:
        routes = [(t, None) for t in g.ALIASES]
    result = g.ask(question, routes=routes, as_of=day, k=3 if len(routes)<3 else 2,
                   strategy=strategy)
    items = []
    if result["status"] == "extracts":
        for src in sorted(result["sources"], key=lambda s:s["score"], reverse=True)[:4]:
            items.append(dict(label=src["label"], url=src["url"], date=src["published"],
                              excerpt=src["text"]))
    for claim in result["claims"]:
        src = result["sources"][claim["source"]-1]
        items.append(dict(statement=claim["statement"], excerpt=claim["quote"],
                          label=src["label"], url=src["url"], date=src["published"]))
    return dict(items=items, gap=result["gap"])


class Handler(BaseHTTPRequestHandler):
    def send_content(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            html = (m.OUT/"dashboard.html").read_text(encoding="utf8")
            self.send_content(html.replace("<body>", f'<body data-mode="{r.MODE}">',1).encode(),
                              "text/html; charset=utf-8")
        elif path in self.server.pdfs:
            self.send_content(self.server.pdfs[path].read_bytes(),"application/pdf")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/ask" or self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://"+self.server.host
                or self.headers.get("X-Research") != "dashboard"
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 8192:
                return self.send_error(400)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload,dict) or not all(isinstance(payload.get(k),str) for k in ("question","ticker","day")):
                return self.send_error(400)
            result = answer(payload["question"],payload["ticker"],payload["day"],self.server.strategy)
        except (TypeError,ValueError):
            return self.send_error(400)
        except Exception:
            return self.send_error(502)
        self.send_content(json.dumps(result).encode(), "application/json")


def server(port=8765, strategy="dense"):
    from http.server import ThreadingHTTPServer
    if strategy not in STRATEGIES:
        raise ValueError("Unknown retrieval strategy")
    if strategy == "rerank":
        load_model()
    app = ThreadingHTTPServer(("127.0.0.1",port), Handler)
    app.strategy = strategy
    app.host = f"127.0.0.1:{app.server_port}"
    pdf_dir = (m.ROOT/"output/pdf").resolve()
    app.pdfs = {"/"+p.relative_to(m.ROOT).as_posix():p for p in pdf_dir.rglob("*.pdf")
                if p.resolve().is_relative_to(pdf_dir)}
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--strategy", choices=STRATEGIES, default="dense")
    args = parser.parse_args()
    with server(args.port, args.strategy) as app:
        print(f"Open http://{app.host}/ | Q&A mode: {r.MODE} | {app.strategy} | Ctrl+C to stop",flush=True)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass
