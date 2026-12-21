"""Start the loopback dashboard, or open the running instance."""
import threading
import time
import webbrowser

import httpx
import uvicorn

URL = "http://127.0.0.1:8011/"


def running():
    try:
        response = httpx.get(URL+"api/catalog", timeout=2, trust_env=False)
        return response.status_code == 200 and response.json().get("lookback") == 64
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def open_when_ready():
    for _ in range(90):
        if running():
            webbrowser.open(URL)
            return
        time.sleep(.25)


if __name__ == "__main__":
    print("MarketScreener", URL, flush=True)
    if running():
        webbrowser.open(URL)
    else:
        threading.Thread(target=open_when_ready, daemon=True).start()
        uvicorn.run("dashboard.backend.app:app", host="127.0.0.1", port=8011)
