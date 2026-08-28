# Refined Sugar Price Forecasting & Market Analytics Dashboard

An end-to-end econometric and time-series forecasting system for domestic refined sugar prices (₱/kg), featuring SARIMAX modeling with multi-variate exogenous market drivers, statistical diagnostics, seasonal decomposition, and an interactive executive analytics dashboard.

---

## 🌟 Key Features & Presentation Upgrades

- **Interactive Executive Dashboard (`outputs/report.html`)**:
  - **KPI Summary Grid**: Highlights latest price, 3-year forecast average, historical peak/trough, and model accuracy (RMSE / MAPE) with delta badges.
  - **Unified Forecast View**: Seamlessly connects 10-year historical prices (2014–2024) to the 3-year projection (2024–2027) with shaded 95% confidence bands and date range selectors (1Y, 3Y, 5Y, All).
  - **Supply & Demand Dynamics**: Visualizes monthly sugarcane milling production vs. refinery withdrawals with net surplus/deficit balances.
  - **Macroeconomic Drivers**: Tracks USD/PHP foreign exchange rate, world raw sugar price benchmarks ($/lb), and headline CPI inflation.
  - **Seasonal Milling Profile**: 10-year aggregated monthly breakdown illustrating harvest seasonality (peak dry-season milling in Jan–Apr vs. rainy season troughs in Jul–Sep).
  - **Annotated Feature Correlation Heatmap**: Quantifies price relationships with macro and agricultural indicators.
  - **Model Diagnostics & Backtesting**: Visualizes out-of-sample test validation (MAPE: 5.18%, RMSE: ₱6.06) and information criteria (AIC/BIC).
  - **Interactive Data Explorer**: Searchable, filterable, and paginated data table of all 156 monthly records with CSV export and print-to-PDF formatting.
  - **Dark / Light Mode**: Built-in instant theme switcher.

---

## 📁 Repository Structure

```text
├── main.py                    # Pipeline entry-point & CLI orchestrator
├── data/
│   ├── dataset.csv            # 120-month historical data (Sep 2014 – Aug 2024)
│   ├── forecast.csv           # 36-month future exogenous projections (Sep 2024 – Aug 2027)
│   └── combined_forecast.csv  # Unified historical + forecasted dataset
├── src/
│   ├── report.py              # Report generation engine, backtesting & metric calculations
│   └── visualization.py       # Plotly chart builders & styling engine
├── templates/
│   └── report.html            # Jinja2 dashboard template with interactive JS & CSS
├── notebooks/
│   ├── EDA.ipynb              # Exploratory data analysis & distributions
│   ├── Forecasting.ipynb      # SARIMAX model training, evaluation & forecasting
│   └── visuals.ipynb          # Visual exploration
└── outputs/
    └── report.html            # Generated interactive report
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install pandas numpy scipy statsmodels scikit-learn plotly jinja2 matplotlib seaborn
```

### 2. Run the Pipeline

Execute the full forecasting and report generation pipeline:

```bash
python main.py
```

Optional arguments:
```bash
python main.py --output custom_report.html
```

### 3. View the Dashboard

Open `outputs/report.html` in any modern web browser.

---

## 📊 Summary of Forecast & Model Performance

| Metric | Value | Context |
| :--- | :--- | :--- |
| **Historical Period** | Sep 2014 – Aug 2024 (120 mos) | 10-Year historical baseline |
| **Forecast Horizon** | Sep 2024 – Aug 2027 (36 mos) | 3-Year strategic forecast |
| **Latest Historical Price** | ₱84.66 / kg | August 2024 baseline |
| **Forecast Mean Price** | ₱83.72 / kg | -1.11% vs. latest actual |
| **Forecast Price Corridor** | ₱82.95 – ₱84.31 / kg | High consolidation |
| **Model Order** | SARIMAX(1, 1, 1) | Exogenous: Production, Withdrawals, GlobalPrice, FX, Inflation |
| **Out-of-Sample MAPE** | **5.18%** | 20% hold-out test set |
| **Out-of-Sample RMSE** | **₱6.06 / kg** | Hold-out test set |

