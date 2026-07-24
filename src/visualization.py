import pandas as pd
import plotly.express as px

df = pd.read_csv('../data/combined_forecast.csv', parse_dates=['Month'])

fig1 = px.line(df, x='Month', y='Price', title='Price of Refined Sugar')
fig2 = px.imshow(df.corr(), title='Correlation Matrix', color_continuous_scale='RdBu')

forecast_html = fig1.to_html(full_html=False, include_plotlyjs='cdn')
corr_html = fig2.to_html(full_html=False, include_plotlyjs=False)


