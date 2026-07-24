# Sugar Forecasting

Brief forecasting project for sugar demand/production combining data, notebooks, and simple scripts to produce forecasts and a report.

## Repository structure

- **main.py**: entry-point script to run the forecast pipeline.
- **data/**: raw and processed CSVs (`dataset.csv`, `forecast.csv`, `combined_forecast.csv`).
- **notebooks/**: exploratory and modeling notebooks (`EDA.ipynb`, `Forecasting.ipynb`, `visuals.ipynb`).
- **src/**: helper modules (`report.py`, `visualization.py`).
- **outputs/**: generated artifacts (e.g., `report.html`).
- **templates/**: HTML templates used for report generation.

## Quick start

1. Create and activate a Python environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install typical dependencies (adjust as needed):

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

3. Run the pipeline (simple):

```bash
python main.py
```

4. Open the generated report: `outputs/report.html` or the template at `templates/report.html`.

## Notebooks

- Use the notebooks in `notebooks/` for exploration and model development. Run them with Jupyter Lab or Notebook:

```bash
jupyter lab notebooks
```

## Development notes

- Inspect `src/report.py` and `src/visualization.py` for report-generation logic and plotting utilities.
- Data files are located in `data/`; confirm input formats before re-running the pipeline.


Generated README — adjust dependency list and run commands to match your environment.
