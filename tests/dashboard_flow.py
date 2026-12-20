"""Exercise exported controls and the loopback service with a temporary server."""
from pathlib import Path
import sys
from threading import Thread
from playwright.sync_api import sync_playwright, expect

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from serve_dashboard import server
import research as r

with server(0) as app, sync_playwright() as pw:
    worker=Thread(target=app.serve_forever, daemon=True)
    worker.start()
    browser=pw.chromium.launch(channel="chrome")
    page=browser.new_page()
    errors=[]
    page.on("pageerror", lambda e:errors.append(str(e)))
    page.goto((root/"output/research/dashboard.html").as_uri())
    for width in (1180,375):
        page.set_viewport_size(dict(width=width,height=900))
        page.locator('[data-q="Q1"]').click()
        page.locator("#reset").click()
        page.locator('[data-preset="bear"]').click()
        assert "-18.4%" in page.locator("#response").inner_text()
        page.locator("#qqq").fill("0")
        page.locator("#nvda").fill("-10")
        expect(page.locator("#response")).to_contain_text("-4.8%")
        page.locator("#length").select_option("63")
        expect(page.locator("#response")).to_contain_text("-5.0%")
        page.locator('[data-q="Q2"]').click()
        page.locator('[data-q="Q1"]').click()
        expect(page.locator("#length")).to_have_value("63")
        page.locator("#reset").click()
        for value in ("2026-09-01","2026-11-02","2026-12-04"):
            page.locator("#range").select_option(value)
            assert page.locator("#chart polyline").count()==3
            page.locator("#cursor").fill("0")
            expect(page.locator("#day")).to_have_text(value)
        page.locator("#ticker").select_option("APLD")
        page.locator("#cursor").fill("10")
        expect(page.locator("#legend")).to_contain_text("84.68")
        page.locator("#history").scroll_into_view_if_needed()
        page.locator("#history").evaluate("e=>e.scrollIntoView()")
        page.screenshot(path=str(root/f"tmp/history-{width}.png"))
        page.locator("#issuer").select_option("APLD")
        page.locator("#submit").click()
        expect(page.locator("#answers")).to_contain_text("400 MW")
        page.locator("#asof").fill("2026-01-01")
        page.locator("#submit").click()
        expect(page.locator("#answers")).to_contain_text("No matching")
        page.locator("#asof").fill("2026-12-20")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    url="http://"+app.host
    page.goto(url)
    assert page.request.get(url+"/.env").status==404
    assert page.request.post(url+"/ask", data={}).status==403
    for path in app.pdfs:
        assert page.request.get(url+path).status==200
    page.locator("#issuer").select_option("APLD")
    page.locator("#asof").fill("2026-01-01")
    page.locator("#submit").click()
    expect(page.locator("#answers")).to_contain_text("No matching",timeout=30000)
    page.locator("#asof").fill("2026-12-03")
    page.locator("#question").fill("What total capacity do the CoreWeave leases cover at Polaris Forge 1?")
    page.locator("#submit").click()
    expect(page.locator("#answers")).to_contain_text("400 MW",timeout=100000)
    expect(page.locator("#answers")).to_contain_text("APLD_10K.pdf")
    assert not errors,errors
    browser.close()
    app.shutdown()
    worker.join()
    print("Dashboard browser checks passed in", r.MODE, "mode")
