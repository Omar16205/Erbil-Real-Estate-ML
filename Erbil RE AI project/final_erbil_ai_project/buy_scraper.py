import os
import re
import time
import pandas as pd
from tqdm import tqdm
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager


def scrape_erbil_sales(total_pages=436):
    print("Initializing Erbil property sale scraper...")

    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option("useAutomationExtension", False)

    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")

    all_data = []
    conversion_rate = 1500

    try:
        for page in tqdm(range(1, total_pages + 1), desc="Scanning sale pages"):
            url = f"https://paya-realestate.com/en/search/properties/for-sale/Erbil?page={page}"
            driver.get(url)

            try:
                WebDriverWait(driver, 15).until(
                    EC.presence_of_element_located((By.TAG_NAME, "h2"))
                )
            except Exception:
                print(f"Page {page} timed out. Skipping...")
                continue

            time.sleep(2)
            cards = driver.find_elements(By.XPATH, "//a[contains(@href, '/en/properties/')]")

            for card in cards:
                try:
                    price_raw = card.find_element(By.CSS_SELECTOR, "p.font-bold").text.strip()
                    numeric_price = float(re.sub(r"[^\d.]", "", price_raw))
                    price_usd = round(numeric_price / conversion_rate, 2) if "IQD" in price_raw.upper() else numeric_price

                    details_raw = card.find_element(By.TAG_NAME, "h2").text.strip()
                    parts = [p.strip() for p in details_raw.split("|")]

                    full_text = card.text.replace("\n", " ")
                    beds = re.search(r"(\d+)\s*Bed", full_text)
                    baths = re.search(r"(\d+)\s*Bath", full_text)
                    sqm = re.search(r"(\d+)\s*m", full_text)

                    all_data.append({
                        "rent_or_sale": "Sale",
                        "property_type": parts[0] if len(parts) > 0 else "Unknown",
                        "price_raw": price_raw,
                        "price_usd": price_usd,
                        "area_m2": int(sqm.group(1)) if sqm else 0,
                        "bedrooms": int(beds.group(1)) if beds else 0,
                        "bathrooms": int(baths.group(1)) if baths else 0,
                        "location_project": parts[3] if len(parts) > 3 else "Unknown",
                        "page": page,
                    })
                except Exception:
                    continue

            if page % 20 == 0:
                pd.DataFrame(all_data).to_csv(
                    "erbil_buy_progress.csv", index=False, encoding="utf-8-sig"
                )

    finally:
        driver.quit()

    if all_data:
        df = pd.DataFrame(all_data)
        df.to_csv("erbil_buy_market_full.csv", index=False, encoding="utf-8-sig")
        print(f"Scraping complete. Captured {len(df)} listings.")
    else:
        print("No data was captured.")


if __name__ == "__main__":
    scrape_erbil_sales(436)
