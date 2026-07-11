# Crash Predict Dashboard

A Streamlit dashboard that predicts the next crash multiplier for the Crash gambling game on duelbits.com. It uses two Keras/TensorFlow models (a dense "Crash CNN" and an LSTM "Crash RNN") trained on historical game data.

## Running on Replit

- Runtime: Python 3.11
- Dependencies: installed via pip (selenium, beautifulsoup4, pandas, scikit-learn, tensorflow, streamlit, streamlit-shadcn-ui, webdriver_manager, h5py, numpy)
- System deps: `firefox` and `geckodriver` (installed via Nix) for headless Selenium scraping
- Streamlit configuration: `.streamlit/config.toml` sets port 5000, binds to 0.0.0.0, and disables CORS/XSRF protection so the Replit preview iframe can connect to the WebSocket backend
- Workflow "Start application" runs: `streamlit run ui.py`

## How the app works

1. `fetch.py` fetches the latest crash history from `https://ws.duelbits.com/games/crash/history`. Direct HTTP requests are blocked by Cloudflare, so it falls back to headless Firefox via Selenium. If live fetching fails, it falls back to the cached `data.json`.
2. `hash_multiplier.py` adds a `hash_result` column to `data.csv` by verifying each game's server seed.
3. `train.py` / `train_rnn.py` load saved models (`duelbit_crash.h5`, `ticket_prediction_model.h5`) when they are compatible with the current data; otherwise they retrain and save new models.
4. `ui.py` provides the Streamlit interface. Click **Predict Next Event** to fetch the latest data and generate a prediction for the selected model.

## Known limitations

- The live scraper is slower than a direct API call because it must use headless Firefox to get past Cloudflare.
- `data.json` is the fallback cache; if the site changes, the scraper may need to be updated again.
- CORS and XSRF protection are disabled in `.streamlit/config.toml` to allow the Replit preview iframe to connect. This is only appropriate for the preview environment; do not publish this configuration as-is to a public production URL.
