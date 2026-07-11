import json
import os
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from webdriver_manager.firefox import GeckoDriverManager

CACHE_FILE = "data.json"
CSV_FILE = "data.csv"
URL = "https://ws.duelbits.com/games/crash/history"
CACHE_MAX_AGE_SECONDS = 60 * 5  # use live data if cache is newer than 5 minutes


def main(return_source=False):
    json_data, source = fetch_history(URL)

    if not json_data:
        raise ValueError("Unable to fetch or load any crash history data.")

    process_and_save_to_csv(json_data, CSV_FILE)
    result = json_data[0]
    if return_source:
        return result, source
    return result


def fetch_history(url):
    """Return (history_list, source). Prefer a recent cache, then live fetch."""
    cached = _load_cached_json()
    if cached and _cache_is_fresh():
        print("Using cached history data.")
        return cached, "cached"

    try:
        live = _fetch_with_requests(url)
        if live:
            _save_cache(live)
            return live, "live (requests)"
    except Exception as e:
        print(f"requests fetch failed: {e}")

    try:
        live = _fetch_with_selenium(url)
        if live:
            _save_cache(live)
            return live, "live (selenium)"
    except Exception as e:
        print(f"selenium fetch failed: {e}")

    if cached:
        print("Using stale cached history data.")
        return cached, "cached (stale)"

    return None, "none"


def _cache_is_fresh():
    if not os.path.exists(CACHE_FILE):
        return False
    import time as _time
    return (_time.time() - os.path.getmtime(CACHE_FILE)) < CACHE_MAX_AGE_SECONDS


def _load_cached_json():
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        with open(CACHE_FILE) as f:
            data = json.load(f)
        return data.get("history", data) if isinstance(data, dict) else data
    except Exception as e:
        print(f"cached data.json failed: {e}")
    return None


def _save_cache(history_list):
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump({"history": history_list}, f)
    except Exception as e:
        print(f"failed to write cache: {e}")


def _fetch_with_requests(url):
    import requests
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data.get("history", data) if isinstance(data, dict) else data


def _fetch_with_selenium(url):
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    service = Service(GeckoDriverManager().install())
    browser = webdriver.Firefox(service=service, options=options)
    try:
        browser.get(url)
        browser.implicitly_wait(10)
        html_source = browser.page_source

        try:
            data = json.loads(html_source)
            return data.get("history", data) if isinstance(data, dict) else data
        except json.JSONDecodeError:
            pass

        soup = BeautifulSoup(html_source, "html.parser")
        json_div = soup.find("div", {"id": "json"})
        if json_div:
            data = json.loads(json_div.text)
            return data.get("history", [])

        return None
    finally:
        browser.quit()


def process_and_save_to_csv(json_data, filename):
    if json_data:
        df = pd.DataFrame(json_data)
        df.to_csv(filename, index=False)
        print(f"Data saved to {filename}")
    else:
        print("Error: No JSON data to process and save")
