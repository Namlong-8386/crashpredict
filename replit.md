# Crash Predict Dashboard

A Streamlit dashboard that scrapes duelbits.com's Crash game history (via Selenium/geckodriver) and uses two Keras/TensorFlow models (a dense "Crash CNN" and an LSTM "Crash RNN") to predict the next game's crash multiplier.

## Running on Replit

- Runtime: Python 3.11
- Dependencies: installed via pip (selenium, beautifulsoup4, pandas, scikit-learn, tensorflow, streamlit, streamlit-shadcn-ui, webdriver_manager, numpy, h5py)
- System deps: `firefox` and `geckodriver` (installed via Nix) for headless Selenium scraping
- Workflow "Start application" runs:
  `streamlit run ui.py --server.port 5000 --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false`
- No secrets/environment variables are required to boot the app.

## Known issue

`fetch.py` scrapes `https://ws.duelbits.com/games/crash/history` and expects a `<div id="json">` in the page source. As of this import, that page no longer returns data in that shape (the scrape returns no JSON), so the "Last Game Data" / prediction section can hang on "In progress..." or error out. This is a pre-existing limitation of the scraper against the live site, not a Replit environment issue — fixing it would require updating `fetch.py` to match duelbits' current page/API structure.

## Project structure

- `ui.py` — Streamlit UI entry point
- `fetch.py` — Selenium scraper for live game data
- `hash_multiplier.py` — provably-fair hash verification helper
- `train.py` / `train_rnn.py` / `train_lr.py` — model training/prediction logic
- `*.h5`, `label_encoder.joblib` — pretrained model artifacts
