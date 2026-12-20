from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome")
    page=browser.new_page()
    page.goto((root/"output/research/dashboard.html").as_uri())
    for width in (1180,375):
        page.set_viewport_size({"width":width,"height":850})
        for quarter in ("Q1","Q2"):
            page.get_by_role("button",name=quarter).click()
            assert page.locator(f"#{quarter}").is_visible()
            assert page.locator("details:visible").count()==4
            page.locator("summary:visible").first.click()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if width==1180 and quarter=="Q1":
                page.screenshot(path=str(root/"tmp/dashboard.png"))
            page.locator("summary:visible").first.click()
    browser.close()
print("Quarter switches, expansion and viewport checks passed")
