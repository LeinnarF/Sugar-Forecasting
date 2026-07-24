import pandas as pd
import plotly.express as px
from jinja2 import Environment, FileSystemLoader

df = pd.read_csv('../data/combined_forecast.csv', parse_dates=['Month'])
forecast_df = df.iloc[120:]
actual_df = df.iloc[:120]

# Visualization generation
forecast_html = px.line(actual_df, x='Month', y='Price', title='Price of Refined Sugar').to_html(full_html=False, include_plotlyjs='cdn')
corr_html = px.imshow(actual_df.corr(), title='Correlation Matrix', color_continuous_scale='RdBu').to_html(full_html=False, include_plotlyjs=False)



# Report generation

stats = [
    {'label': 'Mean Price', 'value': df['Price'].mean().round(2)},
    {'label': 'Max Price', 'value': df['Price'].max().round(2)},
    {'label': 'Min Price', 'value': df['Price'].min().round(2)},
    {'label': 'Standard Deviation', 'value': df['Price'].std().round(2)},
]

charts = [
    {'title': 'Sugar Price Trend (2014 - 2024)', 'html': forecast_html},
    {'title': 'Correlation Matrix', 'html': corr_html},
]

forcast_stats = [
    {'label': 'Forecasted Average Price', 'value': forecast_df['Price'].mean().round(2)},
    {'label': 'Forecasted Max Price', 'value': forecast_df['Price'].max().round(2)},
    {'label': 'Forecasted Min Price', 'value': forecast_df['Price'].min().round(2)},
    {'label': 'Forecasted Standard Deviation', 'value': forecast_df['Price'].std().round(2)},
]

forecasted_charts = [
    {'title': 'Forecasted Sugar Price Trend (2024 - 2034)', 'html': px.line(forecast_df, x='Month', y='Price', title='Forecasted Price of Refined Sugar').to_html(full_html=False, include_plotlyjs=False)},
]

env = Environment(loader=FileSystemLoader('../templates/'))
template = env.get_template('report.html')

html = template.render(
        stats=stats, 
        charts=charts,
        forecast_stats=forcast_stats,
        forecasted_charts=forecasted_charts,
        report_title="Refined Sugar Price Forecast Report"
)

with open("../outputs/report.html", "w", encoding="utf-8") as f:
    f.write(html)
