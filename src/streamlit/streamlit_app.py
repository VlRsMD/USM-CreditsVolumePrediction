import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.models.model_gradient_boosting import (
    train_gradient_boosting,
    forecast_future as gb_forecast_future,
)
from src.models.model_random_forest import (
    train_random_forest,
    forecast_future as rf_forecast_future,
)
from src.models.model_linear_regression import (
    train_linear_regression,
    forecast_future as lr_forecast_future,
)

st.set_page_config(
    page_title="Credit Volume Forecast — Consumer Loans",
    layout="wide",
)

@st.cache_resource
def get_trained_models():
    gb_model, gb_scaler, gb_df_features, gb_feature_cols = train_gradient_boosting()
    rf_model, rf_scaler, rf_df_features, rf_feature_cols = train_random_forest()
    lr_model, lr_scaler, lr_df_features, lr_feature_cols = train_linear_regression()

    return {
        "gb": (gb_model, gb_scaler, gb_df_features, gb_feature_cols),
        "rf": (rf_model, rf_scaler, rf_df_features, rf_feature_cols),
        "lr": (lr_model, lr_scaler, lr_df_features, lr_feature_cols),
    }


def make_forecast(model, scaler, df_features, feature_cols, forecast_func, horizon_months):
    last_date = df_features.index[-1]

    start_date = last_date + pd.offsets.MonthBegin(1)
    end_date = last_date + pd.offsets.MonthBegin(horizon_months)

    df_future = forecast_func(
        model,
        scaler,
        df_features,
        feature_cols,
        start_target=start_date.strftime("%Y-%m-%d"),
        end_target=end_date.strftime("%Y-%m-%d"),
    )

    df_display = df_future.copy()
    df_display.index.name = "date"
    df_display["predicted_volume_mil_lei"] = df_display[
        "predicted_volume_mil_lei"
    ].round(2)

    return df_display


def plot_forecast(df_future, title: str):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df_future.index, df_future["predicted_volume_mil_lei"], marker="o")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted credit volume (mil. lei)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)


def main():
    st.title("Credit Volume Forecast for Consumer Loans (1–2 years)")

    st.markdown(
        """
        This app trains three different models on the historical credit volume data
        and shows **future forecasts** of new consumer credits (mil. MDL):

        - Gradient Boosting Regressor  
        - Random Forest Regressor  
        - Linear Regression
        """
    )

    st.sidebar.header("Forecast settings")
    horizon_months = st.sidebar.slider(
        "Forecast horizon (months ahead)",
        min_value=6,
        max_value=60,
        value=24,
        step=6,
    )

    st.sidebar.info(
        "The models are trained on the historical monthly series and then used "
        "to iteratively forecast future months."
    )

    with st.spinner("Training models and generating forecasts..."):
        models = get_trained_models()

        gb_model, gb_scaler, gb_df_features, gb_feature_cols = models["gb"]
        rf_model, rf_scaler, rf_df_features, rf_feature_cols = models["rf"]
        lr_model, lr_scaler, lr_df_features, lr_feature_cols = models["lr"]

        df_future_gb = make_forecast(
            gb_model,
            gb_scaler,
            gb_df_features,
            gb_feature_cols,
            gb_forecast_future,
            horizon_months,
        )
        df_future_rf = make_forecast(
            rf_model,
            rf_scaler,
            rf_df_features,
            rf_feature_cols,
            rf_forecast_future,
            horizon_months,
        )
        df_future_lr = make_forecast(
            lr_model,
            lr_scaler,
            lr_df_features,
            lr_feature_cols,
            lr_forecast_future,
            horizon_months,
        )

    st.success("Models trained and forecasts generated.")

    tabs = st.tabs(
        ["Gradient Boosting", "Random Forest", "Linear Regression"]
    )

    with tabs[0]:
        st.subheader("Gradient Boosting — Future Forecast")
        plot_forecast(df_future_gb, "Gradient Boosting forecast of consumer credit volume")
        st.markdown("**Forecast table**")
        st.dataframe(df_future_gb, width="stretch")

    with tabs[1]:
        st.subheader("Random Forest — Future Forecast")
        plot_forecast(df_future_rf, "Random Forest forecast of consumer credit volume")
        st.markdown("**Forecast table**")
        st.dataframe(df_future_rf, width="stretch")

    with tabs[2]:
        st.subheader("Linear Regression — Future Forecast")
        plot_forecast(df_future_lr, "Linear Regression forecast of consumer credit volume")
        st.markdown("**Forecast table**")
        st.dataframe(df_future_lr, width="stretch")

if __name__ == "__main__":
    main()
