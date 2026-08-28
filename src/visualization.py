"""
Visualization module for Sugar Price Forecasting project.
Provides clean, modern, publication-ready Plotly charts with custom themes,
interactive hover tooltips, range selectors, and responsive layouts.
"""

from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Color Palette
COLORS = {
    "primary": "#4f46e5",       # Indigo
    "primary_light": "#818cf8",
    "primary_dark": "#3730a3",
    "secondary": "#06b6d4",     # Cyan
    "accent": "#f59e0b",        # Amber
    "success": "#10b981",       # Emerald
    "danger": "#ef4444",        # Rose
    "neutral_dark": "#1e293b",  # Slate 800
    "neutral_muted": "#64748b", # Slate 500
    "neutral_light": "#f8fafc", # Slate 50
    "border": "#e2e8f0",
    "grid": "#f1f5f9",
    "ci_fill": "rgba(99, 102, 241, 0.18)",
    "ci_line": "rgba(99, 102, 241, 0.35)",
}

PLOT_FONT = {
    "family": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
    "size": 12,
    "color": "#334155"
}

def get_base_layout(title: str = "", height: int = 450) -> Dict[str, Any]:
    """Returns standard sleek layout configuration for all Plotly charts."""
    return dict(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=15, color="#0f172a", family=PLOT_FONT["family"]),
            x=0.01,
            y=0.96,
            xanchor="left",
            yanchor="top"
        ),
        font=PLOT_FONT,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=height,
        margin=dict(l=55, r=35, t=55, b=45),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor=COLORS["border"],
            borderwidth=1
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor=COLORS["grid"],
            gridwidth=1,
            linecolor=COLORS["border"],
            ticks="outside",
            tickcolor=COLORS["border"],
            zeroline=False
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLORS["grid"],
            gridwidth=1,
            linecolor=COLORS["border"],
            ticks="outside",
            tickcolor=COLORS["border"],
            zeroline=False
        )
    )

def create_unified_forecast_chart(
    df: pd.DataFrame,
    split_index: int = 120,
    conf_int_df: Optional[pd.DataFrame] = None
) -> go.Figure:
    """
    Creates a unified interactive historical + forecast price chart
    with shaded confidence interval, transition marker, and range selectors.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["Month"]):
        df["Month"] = pd.to_datetime(df["Month"])
    
    historical_df = df.iloc[:split_index].copy()
    forecast_df = df.iloc[split_index:].copy()
    
    # Bridge point so line is contiguous
    bridge_df = pd.concat([historical_df.tail(1), forecast_df]).reset_index(drop=True)
    
    fig = go.Figure()
    
    # Confidence Interval Shading (if provided)
    if conf_int_df is not None and not conf_int_df.empty:
        conf = conf_int_df.copy()
        if "Month" not in conf.columns and isinstance(conf.index, pd.DatetimeIndex):
            conf = conf.reset_index()
            conf.rename(columns={"index": "Month"}, inplace=True)
        elif "Month" not in conf.columns:
            conf["Month"] = forecast_df["Month"].values
            
        lower_col = [c for c in conf.columns if "lower" in c.lower()][0]
        upper_col = [c for c in conf.columns if "upper" in c.lower()][0]
        
        # Add Upper Bound (invisible line)
        fig.add_trace(go.Scatter(
            x=conf["Month"],
            y=conf[upper_col],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="95% CI Upper",
            hoverinfo="skip"
        ))
        
        # Add Lower Bound with fill to upper
        fig.add_trace(go.Scatter(
            x=conf["Month"],
            y=conf[lower_col],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=COLORS["ci_fill"],
            showlegend=True,
            name="95% Confidence Interval",
            hoverinfo="skip"
        ))
    
    # Historical Actual Prices Line
    fig.add_trace(go.Scatter(
        x=historical_df["Month"],
        y=historical_df["Price"],
        mode="lines",
        name="Historical Price (Actual)",
        line=dict(color=COLORS["primary"], width=2.8),
        hovertemplate="<b>Actual Price:</b> ₱%{y:.2f} / kg<extra></extra>"
    ))
    
    # Forecast Price Line
    fig.add_trace(go.Scatter(
        x=bridge_df["Month"],
        y=bridge_df["Price"],
        mode="lines+markers",
        name="Forecast (SARIMAX)",
        line=dict(color="#d97706", width=2.8, dash="dash"),
        marker=dict(size=4, color="#d97706"),
        hovertemplate="<b>Forecasted Price:</b> ₱%{y:.2f} / kg<extra></extra>"
    ))
    
    # Split Line Annotation
    split_date = df["Month"].iloc[split_index] if len(df) > split_index else df["Month"].iloc[-1]
    fig.add_vline(
        x=split_date,
        line_width=1.5,
        line_dash="dot",
        line_color=COLORS["neutral_muted"],
        annotation_text="Forecast Horizon Start (Sep 2024)",
        annotation_position="top right",
        annotation_font=dict(size=10.5, color=COLORS["neutral_muted"]),
        annotation_bgcolor="rgba(255,255,255,0.85)"
    )
    
    layout = get_base_layout("Domestic Refined Sugar Price Forecast (2014 – 2027)", height=480)
    layout["yaxis"]["title"] = "Price (₱ / kg)"
    layout["yaxis"]["tickprefix"] = "₱"
    
    # Add Range Selector & Slider
    layout["xaxis"]["rangeselector"] = dict(
        buttons=list([
            dict(count=1, label="1Y", step="year", stepmode="backward"),
            dict(count=3, label="3Y", step="year", stepmode="backward"),
            dict(count=5, label="5Y", step="year", stepmode="backward"),
            dict(step="all", label="All (13Y)")
        ]),
        bgcolor="#f1f5f9",
        activecolor="#c7d2fe",
        x=0.01,
        y=1.12
    )
    layout["xaxis"]["rangeslider"] = dict(visible=False)
    
    fig.update_layout(layout)
    return fig

def create_supply_demand_chart(df: pd.DataFrame, split_index: int = 120) -> go.Figure:
    """
    Plots Sugar Production vs. Withdrawals (Demand) over time,
    highlighting the seasonal harvest cycle and net surplus/deficit.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["Month"]):
        df["Month"] = pd.to_datetime(df["Month"])
        
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Monthly Sugar Production vs. Withdrawals (MT / Bags)", "Net Balance: Surplus (+) / Deficit (-)"),
        row_heights=[0.68, 0.32]
    )
    
    # Production Line
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["Production"] / 1000,
        mode="lines",
        name="Production ('000 MT)",
        line=dict(color=COLORS["success"], width=2.2),
        hovertemplate="<b>Production:</b> %{y:,.1f}k MT<extra></extra>"
    ), row=1, col=1)
    
    # Withdrawals Line
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["Withdrawals"] / 1000,
        mode="lines",
        name="Withdrawals / Demand ('000 MT)",
        line=dict(color=COLORS["danger"], width=2.2),
        hovertemplate="<b>Withdrawals:</b> %{y:,.1f}k MT<extra></extra>"
    ), row=1, col=1)
    
    # Net Balance (Production - Withdrawals)
    net_balance = (df["Production"] - df["Withdrawals"]) / 1000
    bar_colors = [COLORS["success"] if v >= 0 else COLORS["danger"] for v in net_balance]
    
    fig.add_trace(go.Bar(
        x=df["Month"],
        y=net_balance,
        name="Net Surplus / Deficit",
        marker_color=bar_colors,
        opacity=0.7,
        hovertemplate="<b>Net Balance:</b> %{y:+,.1f}k MT<extra></extra>"
    ), row=2, col=1)
    
    if len(df) > split_index:
        split_date = df["Month"].iloc[split_index]
        fig.add_vline(x=split_date, line_width=1.2, line_dash="dot", line_color=COLORS["neutral_muted"])
        
    layout = get_base_layout("", height=500)
    layout["legend"]["y"] = 1.05
    layout["yaxis"]["title"] = "'000 Metric Tons"
    layout["yaxis2"] = dict(
        title="Net ('000 MT)",
        showgrid=True,
        gridcolor=COLORS["grid"],
        zeroline=True,
        zerolinecolor=COLORS["neutral_muted"],
        zerolinewidth=1
    )
    
    fig.update_layout(layout)
    return fig

def create_macro_drivers_chart(df: pd.DataFrame) -> go.Figure:
    """
    Multi-axis time-series visualization tracking Domestic Price against
    Key Exogenous Drivers: Global Sugar Price ($/lb), USD/PHP Exchange Rate, and Inflation (%).
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["Month"]):
        df["Month"] = pd.to_datetime(df["Month"])
        
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Domestic Price (₱/kg) vs. Global Sugar Price (USD/lb)",
            "USD / PHP Exchange Rate",
            "Headline Inflation Rate (%)"
        ),
        specs=[[{"secondary_y": True}], [{}], [{}]]
    )
    
    # Row 1: Domestic Price (Primary Y) & Global Price (Secondary Y)
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["Price"],
        mode="lines",
        name="Domestic Price (₱/kg)",
        line=dict(color=COLORS["primary"], width=2.5),
        hovertemplate="<b>Domestic Price:</b> ₱%{y:.2f}/kg<extra></extra>"
    ), row=1, col=1, secondary_y=False)
    
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["GlobalPrice"],
        mode="lines",
        name="Global Price ($/lb)",
        line=dict(color=COLORS["accent"], width=2, dash="dot"),
        hovertemplate="<b>Global Price:</b> $%{y:.4f}/lb<extra></extra>"
    ), row=1, col=1, secondary_y=True)
    
    # Row 2: Exchange Rate
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["ExchangeRate"],
        mode="lines",
        name="USD/PHP Exchange Rate",
        line=dict(color="#0284c7", width=2),
        fill="tozeroy",
        fillcolor="rgba(2, 132, 199, 0.08)",
        hovertemplate="<b>Exchange Rate:</b> ₱%{y:.2f} per USD<extra></extra>"
    ), row=2, col=1)
    
    # Row 3: Inflation Rate
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["Inflation"],
        mode="lines",
        name="Inflation Rate (%)",
        line=dict(color="#dc2626", width=2),
        hovertemplate="<b>Inflation:</b> %{y:.2f}%<extra></extra>"
    ), row=3, col=1)
    
    layout = get_base_layout("", height=560)
    layout["yaxis"]["title"] = "₱ / kg"
    layout["yaxis2"] = dict(
        title="USD / lb",
        overlaying="y",
        side="right",
        showgrid=False
    )
    layout["yaxis3"] = dict(title="PHP per USD", showgrid=True, gridcolor=COLORS["grid"])
    layout["yaxis4"] = dict(title="Inflation (%)", showgrid=True, gridcolor=COLORS["grid"])
    layout["legend"]["y"] = 1.04
    
    fig.update_layout(layout)
    return fig

def create_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Creates an annotated correlation matrix heatmap with clean variable labels
    and readable formatting.
    """
    feature_map = {
        "Price": "Domestic Price (₱/kg)",
        "ExchangeRate": "USD/PHP Exchange Rate",
        "Inflation": "Inflation Rate (%)",
        "GlobalPrice": "Global Sugar ($/lb)",
        "Production": "Sugar Production (MT)",
        "Withdrawals": "Sugar Withdrawals (MT)",
        "Precipitation": "Precipitation (mm)",
        "TempAvg": "Average Temp (°C)",
        "TempMax": "Max Temp (°C)",
    }
    
    # Select available numeric columns in order of relevance
    available_cols = [c for c in feature_map.keys() if c in df.columns]
    corr_data = df[available_cols].corr()
    
    labels = [feature_map.get(c, c) for c in corr_data.columns]
    z_values = corr_data.values
    
    # Text annotations for cells
    text_values = [[f"{val:+.2f}" for val in row] for row in z_values]
    
    fig = go.Figure(data=go.Heatmap(
        z=z_values,
        x=labels,
        y=labels,
        text=text_values,
        texttemplate="%{text}",
        textfont={"size": 11, "family": PLOT_FONT["family"]},
        colorscale="RdBu_r",
        zmin=-1,
        zmax=1,
        colorbar=dict(
            title=dict(text="Correlation", font=dict(size=11)),
            tickvals=[-1, -0.5, 0, 0.5, 1],
            tickfont=dict(size=10),
            thickness=14,
            len=0.85
        )
    ))
    
    layout = get_base_layout("Feature Correlation Matrix with Refined Sugar Price", height=450)
    layout["xaxis"]["tickangle"] = -30
    layout["margin"] = dict(l=150, r=40, t=50, b=100)
    
    fig.update_layout(layout)
    return fig

def create_seasonality_chart(df: pd.DataFrame) -> go.Figure:
    """
    Analyzes historical 12-month seasonality in sugar production, withdrawals, and price.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["Month"]):
        df["Month"] = pd.to_datetime(df["Month"])
        
    df["Month_Num"] = df["Month"].dt.month
    df["Month_Name"] = df["Month"].dt.strftime("%b")
    
    seasonal = df.groupby(["Month_Num", "Month_Name"]).agg({
        "Production": "mean",
        "Withdrawals": "mean",
        "Price": "mean"
    }).reset_index().sort_values("Month_Num")
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Production Bar
    fig.add_trace(go.Bar(
        x=seasonal["Month_Name"],
        y=seasonal["Production"] / 1000,
        name="Avg Monthly Production ('000 MT)",
        marker_color="rgba(16, 185, 129, 0.75)",
        hovertemplate="<b>%{x} Production:</b> %{y:,.1f}k MT<extra></extra>"
    ), secondary_y=False)
    
    # Withdrawals Bar
    fig.add_trace(go.Bar(
        x=seasonal["Month_Name"],
        y=seasonal["Withdrawals"] / 1000,
        name="Avg Monthly Withdrawals ('000 MT)",
        marker_color="rgba(239, 68, 68, 0.65)",
        hovertemplate="<b>%{x} Withdrawals:</b> %{y:,.1f}k MT<extra></extra>"
    ), secondary_y=False)
    
    # Average Price Line
    fig.add_trace(go.Scatter(
        x=seasonal["Month_Name"],
        y=seasonal["Price"],
        mode="lines+markers",
        name="Avg Price (₱/kg)",
        line=dict(color=COLORS["primary"], width=3),
        marker=dict(size=8, color=COLORS["primary"]),
        hovertemplate="<b>%{x} Avg Price:</b> ₱%{y:.2f}/kg<extra></extra>"
    ), secondary_y=True)
    
    layout = get_base_layout("Seasonal Milling & Price Cycle (10-Year Monthly Profile)", height=420)
    layout["barmode"] = "group"
    layout["yaxis"]["title"] = "'000 Metric Tons"
    layout["yaxis2"] = dict(
        title="Price (₱ / kg)",
        overlaying="y",
        side="right",
        showgrid=False,
        tickprefix="₱"
    )
    layout["legend"]["y"] = 1.08
    
    fig.update_layout(layout)
    return fig

def create_backtest_chart(
    train_dates: pd.Series,
    train_actual: pd.Series,
    test_dates: pd.Series,
    test_actual: pd.Series,
    test_pred: pd.Series,
    conf_int_test: Optional[np.ndarray] = None
) -> go.Figure:
    """
    Visualizes model backtesting performance on the 80/20 train-test split.
    """
    fig = go.Figure()
    
    # Confidence Interval for Test
    if conf_int_test is not None:
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=conf_int_test[:, 1],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=conf_int_test[:, 0],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=COLORS["ci_fill"],
            name="95% Test Conf. Interval",
            hoverinfo="skip"
        ))
    
    # Training Data
    fig.add_trace(go.Scatter(
        x=train_dates,
        y=train_actual,
        mode="lines",
        name="Training Data (80%)",
        line=dict(color=COLORS["neutral_muted"], width=2),
        hovertemplate="<b>Train Actual:</b> ₱%{y:.2f}<extra></extra>"
    ))
    
    # Test Actual
    fig.add_trace(go.Scatter(
        x=test_dates,
        y=test_actual,
        mode="lines+markers",
        name="Actual Test Data (20%)",
        line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=5),
        hovertemplate="<b>Test Actual:</b> ₱%{y:.2f}<extra></extra>"
    ))
    
    # Predicted Test
    fig.add_trace(go.Scatter(
        x=test_dates,
        y=test_pred,
        mode="lines+markers",
        name="SARIMAX Model Prediction",
        line=dict(color="#d97706", width=2.5, dash="dash"),
        marker=dict(size=5, symbol="diamond"),
        hovertemplate="<b>Model Prediction:</b> ₱%{y:.2f}<extra></extra>"
    ))
    
    # Train-test split line
    split_date = train_dates.iloc[-1]
    fig.add_vline(
        x=split_date,
        line_width=1.5,
        line_dash="dot",
        line_color=COLORS["neutral_muted"],
        annotation_text="Train-Test Split",
        annotation_position="top left"
    )
    
    layout = get_base_layout("SARIMAX Model Backtest: Actual vs. Out-of-Sample Prediction", height=420)
    layout["yaxis"]["title"] = "Price (₱ / kg)"
    layout["yaxis"]["tickprefix"] = "₱"
    
    fig.update_layout(layout)
    return fig



