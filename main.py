"""
Main entry-point for the Refined Sugar Price Forecasting Pipeline.
Runs data validation, model forecasting, confidence interval generation,
and builds the interactive executive dashboard report in outputs/report.html.
"""

import sys
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.report import generate_report


def print_banner():
    """Prints a styled CLI dashboard banner."""
    print("=" * 70)
    print(" 🌾 SUGAR PRICE FORECASTING & ANALYTICS PIPELINE")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Run Refined Sugar Price Forecasting & Report Generation Pipeline"
    )
    parser.add_argument(
        "--output",
        "-o",
        default="report.html",
        help="Name of the HTML report file inside outputs/ directory (default: report.html)"
    )
    args = parser.parse_args()

    print_banner()
    print("Starting pipeline execution...\n")

    # Generate full dashboard report
    report_path, metrics = generate_report(output_filename=args.output)

    print("\n" + "-" * 70)
    print(" 📊 EXECUTIVE SUMMARY & KEY INDICATORS")
    print("-" * 70)
    print(f" • Historical Horizon      : 120 Months (Sep 2014 – Aug 2024)")
    print(f" • Forecast Horizon        : 36 Months (Sep 2024 – Aug 2027)")
    print(f" • Latest Historical Price : ₱{metrics['latest_price']:.2f} / kg (Aug 2024)")
    print(f" • 3-Yr Forecast Mean      : ₱{metrics['forecast_avg_price']:.2f} / kg ({metrics['forecast_diff_pct']:+.2f}% vs latest)")
    print(f" • Forecast Range          : ₱{metrics['forecast_min']:.2f} – ₱{metrics['forecast_max']:.2f} / kg")
    print(f" • 10-Yr Historical Peak   : ₱{metrics['historical_peak']:.2f} / kg")
    print(f" • Model Out-of-Sample MAPE: {metrics['mape']} (RMSE: ₱{metrics['rmse']:.2f}, MAE: ₱{metrics['mae']:.2f})")
    print("-" * 70)
    print(f"\n🎉 Pipeline complete! Open the interactive report in your browser:")
    print(f"   file://{report_path.resolve()}\n")


if __name__ == "__main__":
    main()
