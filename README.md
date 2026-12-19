# NNN Variable Finder

Streamlit application for searching NNN research codebook metadata only. It does not connect to the NNN research database.

## Files
- `app.py`: Streamlit application
- `requirements.txt`: deployment dependencies
- `assets/nnn_logo.webp`: application logo
- `data/Research_Variable_Finder_Master_Catalog.xlsx`: approved master catalog, including `SCORE_TYPE`

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deployment
Deploy this repository through Streamlit Community Cloud and select `app.py` as the main file. The first AI search may take longer because the sentence-transformer model must be downloaded and initialized on the hosting server. Keep the GitHub repository private and configure app access appropriately.
