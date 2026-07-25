import os
from playwright.sync_api import sync_playwright

def run():
    # Force playwright to use the browsers installed on D drive
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = r"d:\IBM_BharatCares\playwright_browsers"
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        # Set a standard desktop viewport
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()
        
        print("Navigating to Streamlit app...")
        page.goto("http://localhost:8501")
        
        print("Waiting for the app to load...")
        page.wait_for_timeout(5000)
        
        print("Taking screenshot of the Chat interface (Interaction)...")
        page.screenshot(path=r"d:\IBM_BharatCares\deployed_model_chat.png", full_page=True)
        
        print("Navigating to Metrics & Results tab...")
        page.locator('button[role="tab"]').nth(1).click()
        
        print("Waiting for metrics to load...")
        page.wait_for_timeout(3000)
        
        print("Taking screenshot of the Metrics & Results (Confusion Matrix & Confidence)...")
        page.screenshot(path=r"d:\IBM_BharatCares\deployed_model_metrics.png", full_page=True)
        
        browser.close()
        print("Screenshots saved successfully!")

if __name__ == "__main__":
    run()
