"""
Report generation module for Sugar Price Forecasting project.
Computes executive metrics, runs SARIMAX validation and confidence interval estimation,
generates interactive Plotly figures, and renders the modern dashboard to outputs/report.html.
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

# Define project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", ValueWarning)
warnings.simplefilter("ignore", UserWarning)

# Import visualization builders
try:
    from src.visualization import (
        create_unified_forecast_chart,
        create_supply_demand_chart,
        create_macro_drivers_chart,
        create_correlation_heatmap,
        create_seasonality_chart,
        create_backtest_chart,
    )
except ImportError:
    from visualization import (
        create_unified_forecast_chart,
        create_supply_demand_chart,
        create_macro_drivers_chart,
        create_correlation_heatmap,
        create_seasonality_chart,
        create_backtest_chart,
    )


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads historical dataset, forecast dataset, and combined forecast.
    Ensures datetime formatting is standardized across datasets.
    """
    combined_path = DATA_DIR / "combined_forecast.csv"
    dataset_path = DATA_DIR / "dataset.csv"
    forecast_path = DATA_DIR / "forecast.csv"

    if combined_path.exists():
        combined_df = pd.read_csv(combined_path, parse_dates=["Month"])
    else:
        raise FileNotFoundError(f"Combined forecast not found at {combined_path}")

    actual_df = combined_df.iloc[:120].copy()
    forecast_df = combined_df.iloc[120:].copy()

    return combined_df, actual_df, forecast_df


def run_sarimax_backtest_and_intervals(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Runs an 80/20 train-test backtest to calculate out-of-sample metrics (RMSE, MAE, MAPE),
    and fits the full historical dataset to generate 95% forecast confidence intervals.
    """
    exog_cols = ["Production", "Withdrawals", "GlobalPrice", "ExchangeRate", "Inflation"]
    
    # Train / Test split (80% / 20%)
    n = len(actual_df)
    train_n = int(0.8 * n)
    
    train_df = actual_df.iloc[:train_n]
    test_df = actual_df.iloc[train_n:]
    
    # 1. Backtest Model on 80/20 train-test split
    backtest_model = SARIMAX(
        train_df["Price"],
        exog=train_df[exog_cols],
        order=(1, 1, 1)
    ).fit(disp=False)
    
    test_forecast_res = backtest_model.get_forecast(steps=len(test_df), exog=test_df[exog_cols])
    test_pred = test_forecast_res.predicted_mean
    test_conf_int = test_forecast_res.conf_int(alpha=0.05).values
    
    # Calculate Out-of-Sample Error Metrics
    mse = mean_squared_error(test_df["Price"], test_pred)
    mae = mean_absolute_error(test_df["Price"], test_pred)
    rmse = root_mean_squared_error(test_df["Price"], test_pred)
    mape = mean_absolute_percentage_error(test_df["Price"], test_pred)
    
    # 2. Full Fit on 120 historical months for 36-month future confidence intervals
    full_model = SARIMAX(
        actual_df["Price"],
        exog=actual_df[exog_cols],
        order=(1, 1, 1)
    ).fit(disp=False)
    
    future_res = full_model.get_forecast(steps=len(forecast_df), exog=forecast_df[exog_cols])
    future_conf_int = future_res.conf_int(alpha=0.05)
    future_conf_int["Month"] = forecast_df["Month"].values
    
    return {
        "train_df": train_df,
        "test_df": test_df,
        "test_pred": test_pred,
        "test_conf_int": test_conf_int,
        "future_conf_int": future_conf_int,
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "mape": f"{mape * 100:.2f}%",
        "aic": f"{full_model.aic:.1f}",
        "bic": f"{full_model.bic:.1f}",
    }


def compute_metrics(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    model_results: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Computes summary KPI numbers for the dashboard cards.
    """
    latest_price = float(actual_df["Price"].iloc[-1])
    forecast_avg_price = float(forecast_df["Price"].mean())
    forecast_diff_pct = ((forecast_avg_price - latest_price) / latest_price) * 100.0
    
    return {
        "latest_price": latest_price,
        "forecast_avg_price": forecast_avg_price,
        "forecast_diff_pct": forecast_diff_pct,
        "forecast_min": float(forecast_df["Price"].min()),
        "forecast_max": float(forecast_df["Price"].max()),
        "forecast_std": float(forecast_df["Price"].std()),
        "historical_mean": float(actual_df["Price"].mean()),
        "historical_peak": float(actual_df["Price"].max()),
        "historical_trough": float(actual_df["Price"].min()),
        "historical_std": float(actual_df["Price"].std()),
        "rmse": model_results["rmse"],
        "mae": model_results["mae"],
        "mse": model_results["mse"],
        "mape": model_results["mape"],
        "aic": model_results["aic"],
        "bic": model_results["bic"],
    }


def build_table_rows(combined_df: pd.DataFrame, split_index: int = 120) -> list:
    """
    Constructs formatted row data for the interactive HTML Data Explorer table.
    """
    rows = []
    for idx, row in combined_df.iterrows():
        month_dt = pd.to_datetime(row["Month"])
        is_forecast = idx >= split_index
        rows.append({
            "month": month_dt.strftime("%Y-%m"),
            "type": "Forecast" if is_forecast else "Actual",
            "price": float(row["Price"]),
            "production": float(row["Production"]),
            "withdrawals": float(row["Withdrawals"]),
            "global_price": float(row["GlobalPrice"]),
            "exchange_rate": float(row["ExchangeRate"]),
            "inflation": float(row["Inflation"]),
        })
    return rows


def generate_report(output_filename: str = "report.html") -> Path:
    """
    Main pipeline function to generate the entire HTML dashboard report.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("[1/5] Loading datasets...")
    combined_df, actual_df, forecast_df = load_data()
    
    print("[2/5] Running SARIMAX modeling and confidence interval estimation...")
    model_results = run_sarimax_backtest_and_intervals(actual_df, forecast_df)
    metrics = compute_metrics(actual_df, forecast_df, model_results)
    
    print("[3/5] Generating interactive Plotly charts...")
    # 1. Unified Forecast Chart
    fig_forecast = create_unified_forecast_chart(
        combined_df,
        split_index=120,
        conf_int_df=model_results["future_conf_int"]
    )
    forecast_chart_html = fig_forecast.to_html(full_html=False, include_plotlyjs=False)
    
    # 2. Supply vs. Demand Chart
    fig_supply = create_supply_demand_chart(combined_df, split_index=120)
    supply_demand_html = fig_supply.to_html(full_html=False, include_plotlyjs=False)
    
    # 3. Seasonality Profile
    fig_season = create_seasonality_chart(actual_df)
    seasonality_html = fig_season.to_html(full_html=False, include_plotlyjs=False)
    
    # 4. Macro Drivers Chart
    fig_macro = create_macro_drivers_chart(combined_df)
    macro_drivers_html = fig_macro.to_html(full_html=False, include_plotlyjs=False)
    
    # 5. Correlation Heatmap
    fig_corr = create_correlation_heatmap(actual_df)
    correlation_html = fig_corr.to_html(full_html=False, include_plotlyjs=False)
    
    # 6. Model Backtest Chart
    fig_backtest = create_backtest_chart(
        train_dates=model_results["train_df"]["Month"],
        train_actual=model_results["train_df"]["Price"],
        test_dates=model_results["test_df"]["Month"],
        test_actual=model_results["test_df"]["Price"],
        test_pred=model_results["test_pred"],
        conf_int_test=model_results["test_conf_int"]
    )
    backtest_html = fig_backtest.to_html(full_html=False, include_plotlyjs=False)
    
    print("[4/5] Preparing tabular records...")
    table_rows = build_table_rows(combined_df, split_index=120)
    
    print("[5/5] Rendering Jinja2 dashboard template...")
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)))
    template = env.get_template("report.html")
    
    rendered_html = template.render(
        report_title="Refined Sugar Price Forecast & Analytics Dashboard",
        metrics=metrics,
        charts={
            "forecast_chart": forecast_chart_html,
            "supply_demand_chart": supply_demand_html,
            "seasonality_chart": seasonality_html,
            "macro_drivers_chart": macro_drivers_html,
            "correlation_chart": correlation_html,
            "backtest_chart": backtest_html,
        },
        table_rows=table_rows,
        generated_at=datetime.now().strftime("%B %d, %Y at %I:%M %p")
    )
    
    output_path = OUTPUTS_DIR / output_filename
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(rendered_html)
        
    print(f"✅ Report successfully generated at: {output_path}")
    return output_path, metrics


if __name__ == "__main__":
    generate_report()

