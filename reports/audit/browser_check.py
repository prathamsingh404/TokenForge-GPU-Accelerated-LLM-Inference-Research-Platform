"""Exercise the locally running dashboard with Playwright and a real cached checkpoint."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

base = os.environ.get("TOKENFORGE_TEST_URL", "http://127.0.0.1:8755")
evidence = Path(os.environ.get("TOKENFORGE_BROWSER_EVIDENCE", Path(__file__).with_name("evidence")))
evidence.mkdir(parents=True, exist_ok=True)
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
            page.screenshot(path=evidence / f"dashboard-{width}.png", full_page=False)
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#menu-toggle").click()
    page.locator("#mobile-nav").get_by_role("link", name="Benchmarks").click()
    expect(page.locator("#mobile-nav")).to_be_hidden()
    page.get_by_role("link", name="Run a suite", exact=True).click()
    expect(page.locator("#suite")).to_be_visible()
    page.locator("details summary").click()
    expect(page.locator("#log")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#workbench")).to_be_hidden()
    page.locator('a[href="#suite-kv_cache"]').first.click()
    expect(page.locator("#suite")).to_have_value("kv_cache")
    page.get_by_role("button", name="Console", exact=True).click()
    page.locator("#model").fill("Qwen/Qwen2.5-0.5B-Instruct")
    page.locator("#precision").select_option("FP16")
    if page.locator("#load").is_enabled():
        page.locator("#load").click()
    expect(page.locator("#load")).to_have_text("Model loaded", timeout=180000)
    page.locator("#prompt").fill("What is the capital of France? Answer in one word.")
    page.locator("#limit").fill("32")
    page.locator("#generate").click()
    expect(page.locator("#generation-status")).to_contain_text("Generation complete.", timeout=90000)
    assert "paris" in page.locator("#history p").first.inner_text().lower()
    assert float(page.locator("#ttft").inner_text()) > 0
    assert float(page.locator("#rate").inner_text()) > 0
    expect(page.locator("#prompt-mode")).to_contain_text("Instruction mode")
    page.set_viewport_size({"width":1440,"height":920})
    page.screenshot(path=evidence / "dashboard-generation.png", full_page=False)
    assert not errors, errors
    print(json.dumps(dict(browser=browser.version, layouts=layouts, page_errors=errors,
                          output=page.locator("#history p").first.inner_text(),
                          server_ttft_ms=page.locator("#ttft").inner_text()), indent=2))
    browser.close()
