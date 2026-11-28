"""Exercise the locally running dashboard with Playwright and a real cached checkpoint."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

base = os.environ.get("TOKENFORGE_TEST_URL", "http://127.0.0.1:8755")
evidence = Path(__file__).with_name("evidence")
with sync_playwright() as pw:
    options = {"headless": True}
    if os.environ.get("CHROMIUM_PATH"):
        options["executable_path"] = os.environ["CHROMIUM_PATH"]
    browser = pw.chromium.launch(**options)
    page = browser.new_page(reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(base)
    expect(page.locator("#connection")).to_have_text("Server connected", timeout=30000)
    page.evaluate("document.fonts.ready")
    layouts = []
    for width in [320, 375, 390, 768, 1024, 1440, 1920]:
        page.set_viewport_size({"width": width, "height": 920})
        layout = page.evaluate("""() => ({
          width: innerWidth, document: document.documentElement.scrollWidth,
          unlabeled: [...document.querySelectorAll('input,select,textarea')].filter(e=>!e.labels.length).length
        })""")
        assert layout["document"] == width and layout["unlabeled"] == 0, layout
        layouts.append(layout)
        if width in (390, 1440):
            page.screenshot(path=evidence / f"dashboard-{width}.png", full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("link", name="Experiments", exact=True).click()
    expect(page.locator("nav a[aria-current]")).to_have_text("Experiments")
    page.locator("details summary").click()
    expect(page.locator("#log")).to_be_visible()
    page.get_by_role("link", name="Workbench", exact=True).click()
    page.locator("#model").fill("EleutherAI/gpt-neo-125m")
    if page.locator("#load").is_enabled():
        page.locator("#load").click()
    expect(page.locator("#load")).to_have_text("Model loaded", timeout=180000)
    page.locator("#prompt").fill("The capital of France is")
    page.locator("#limit").fill("4")
    page.locator("#generate").click()
    expect(page.locator("#generation-status")).to_contain_text("4 tokens received", timeout=90000)
    assert float(page.locator("#ttft").inner_text()) > 0
    assert float(page.locator("#rate").inner_text()) > 0
    page.locator("#kv").uncheck()
    expect(page.locator("#kv")).not_to_be_checked()
    page.locator("#kv").check()
    page.set_viewport_size({"width":1440,"height":920})
    page.screenshot(path=evidence / "dashboard-generation.png", full_page=True)
    assert not errors, errors
    print(json.dumps(dict(browser=browser.version, layouts=layouts, page_errors=errors,
                          output=page.locator("#history p").first.inner_text(),
                          server_ttft_ms=page.locator("#ttft").inner_text()), indent=2))
    browser.close()
