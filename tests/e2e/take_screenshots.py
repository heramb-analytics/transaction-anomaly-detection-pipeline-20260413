"""Playwright script to take 6 screenshots of the running API."""

import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

SCREENSHOTS_DIR = Path(__file__).resolve().parents[2] / "reports" / "screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://localhost:8000"

async def take_screenshots():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 800})

        # 1 — Dashboard home
        print("   📸 Taking screenshot 1/6: 01_dashboard_home.png...")
        await page.goto(BASE_URL)
        await page.wait_for_load_state("networkidle")
        await page.screenshot(path=str(SCREENSHOTS_DIR / "01_dashboard_home.png"), full_page=True)
        size = (SCREENSHOTS_DIR / "01_dashboard_home.png").stat().st_size
        print(f"   ✅ Saved: reports/screenshots/01_dashboard_home.png ({size//1024}KB)")

        # 2 — Form filled
        print("   📸 Taking screenshot 2/6: 02_form_filled.png...")
        await page.fill("input[name='amount_log']", "9.5")
        await page.fill("input[name='amount_zscore']", "4.2")
        await page.fill("input[name='hour_of_day']", "2")
        await page.screenshot(path=str(SCREENSHOTS_DIR / "02_form_filled.png"), full_page=True)
        size = (SCREENSHOTS_DIR / "02_form_filled.png").stat().st_size
        print(f"   ✅ Saved: reports/screenshots/02_form_filled.png ({size//1024}KB)")

        # 3 — Prediction result (submit form)
        print("   📸 Taking screenshot 3/6: 03_prediction_result.png...")
        await page.click("button[type='submit']")
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(SCREENSHOTS_DIR / "03_prediction_result.png"), full_page=True)
        size = (SCREENSHOTS_DIR / "03_prediction_result.png").stat().st_size
        print(f"   ✅ Saved: reports/screenshots/03_prediction_result.png ({size//1024}KB)")

        # 4 — Swagger docs
        print("   📸 Taking screenshot 4/6: 04_swagger_docs.png...")
        await page.goto(f"{BASE_URL}/docs")
        await page.wait_for_load_state("networkidle")
        await page.screenshot(path=str(SCREENSHOTS_DIR / "04_swagger_docs.png"), full_page=True)
        size = (SCREENSHOTS_DIR / "04_swagger_docs.png").stat().st_size
        print(f"   ✅ Saved: reports/screenshots/04_swagger_docs.png ({size//1024}KB)")

        # 5 — Metrics endpoint
        print("   📸 Taking screenshot 5/6: 05_metrics_endpoint.png...")
        await page.goto(f"{BASE_URL}/metrics")
        await page.wait_for_load_state("networkidle")
        await page.screenshot(path=str(SCREENSHOTS_DIR / "05_metrics_endpoint.png"), full_page=True)
        size = (SCREENSHOTS_DIR / "05_metrics_endpoint.png").stat().st_size
        print(f"   ✅ Saved: reports/screenshots/05_metrics_endpoint.png ({size//1024}KB)")

        # 6 — Health endpoint
        print("   📸 Taking screenshot 6/6: 06_health_endpoint.png...")
        await page.goto(f"{BASE_URL}/health")
        await page.wait_for_load_state("networkidle")
        await page.screenshot(path=str(SCREENSHOTS_DIR / "06_health_endpoint.png"), full_page=True)
        size = (SCREENSHOTS_DIR / "06_health_endpoint.png").stat().st_size
        print(f"   ✅ Saved: reports/screenshots/06_health_endpoint.png ({size//1024}KB)")

        await browser.close()

if __name__ == "__main__":
    asyncio.run(take_screenshots())
