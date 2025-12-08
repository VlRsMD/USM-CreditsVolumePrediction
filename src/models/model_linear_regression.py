import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from pathlib import Path

from src.train_and_test.train_test_split_consumer_credits import get_train_test_split


def train_linear_regression():
    X_train, X_test, y_train, y_test, df_features, feature_cols = get_train_test_split(
        test_size=0.2
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    print("LinearRegression:")
    print(f"  Train RMSE: {train_rmse:.4f}")
    print(f"  Test  RMSE: {test_rmse:.4f}")
    print(f"  Test  R^2 : {r2_score(y_test, y_test_pred):.4f}")

    return model, scaler, df_features, feature_cols


def forecast_future(
    model,
    scaler: StandardScaler,
    df_features: pd.DataFrame,
    feature_cols,
    start_target: str = "2025-11-01",
    end_target: str = "2028-01-01",
):
    """
    Iteratively forecast future months using the trained model.

    Returns a DataFrame with predictions for each month from
    start_target to end_target (inclusive).
    """
    history_log = df_features["volume_log"].copy()
    last_date = df_features.index[-1]

    start_forecast = last_date + pd.offsets.MonthBegin(1)
    end_forecast = pd.to_datetime(end_target)

    future_dates = pd.date_range(start_forecast, end_forecast, freq="MS")

    predicted_volumes = {}

    for date in future_dates:
        year = date.year
        month = date.month
        quarter = ((month - 1) // 3) + 1
        sin_month = np.sin(2 * np.pi * month / 12)
        cos_month = np.cos(2 * np.pi * month / 12)

        lag_1 = history_log.iloc[-1]
        lag_3 = history_log.iloc[-3]
        lag_6 = history_log.iloc[-6]
        lag_12 = history_log.iloc[-12]

        roll_mean_3 = history_log.iloc[-3:].mean()
        roll_std_3 = history_log.iloc[-3:].std()
        roll_mean_6 = history_log.iloc[-6:].mean()
        roll_std_6 = history_log.iloc[-6:].std()
        roll_mean_12 = history_log.iloc[-12:].mean()
        roll_std_12 = history_log.iloc[-12:].std()

        feat_dict = {
            "year": year,
            "month": month,
            "quarter": quarter,
            "sin_month": sin_month,
            "cos_month": cos_month,
            "lag_1": lag_1,
            "lag_3": lag_3,
            "lag_6": lag_6,
            "lag_12": lag_12,
            "roll_mean_3": roll_mean_3,
            "roll_std_3": roll_std_3,
            "roll_mean_6": roll_mean_6,
            "roll_std_6": roll_std_6,
            "roll_mean_12": roll_mean_12,
            "roll_std_12": roll_std_12,
        }

        X_future = np.array([[feat_dict[col] for col in feature_cols]])
        X_future_scaled = scaler.transform(X_future)

        y_log_pred = model.predict(X_future_scaled)[0]
        volume_pred = np.expm1(y_log_pred)

        history_log.loc[date] = y_log_pred
        predicted_volumes[date] = volume_pred

    df_pred = pd.DataFrame(
        {"predicted_volume_mil_lei": predicted_volumes}
    )

    start_target_ts = pd.to_datetime(start_target)
    df_pred = df_pred.loc[start_target_ts:end_target]

    return df_pred

def evaluate_linear_regression(model, scaler, X_train, X_test, y_train, y_test):
    """
    Evaluate Linear Regression performance on train & test sets.
    Returns a dictionary with RMSE and R².
    """
    from sklearn.metrics import mean_squared_error, r2_score

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    metrics = {
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
        "train_r2": float(r2_score(y_train, y_train_pred)),
        "test_r2": float(r2_score(y_test, y_test_pred)),
    }

    print("\nLinear Regression Evaluation:")
    print(f"  Train RMSE: {metrics['train_rmse']:.4f}")
    print(f"  Test  RMSE: {metrics['test_rmse']:.4f}")
    print(f"  Train R² : {metrics['train_r2']:.4f}")
    print(f"  Test  R² : {metrics['test_r2']:.4f}")

    return metrics

def plot_linear_regression_results(df_features, model, scaler, feature_cols):
    """
    Plots actual vs predicted values on the full historical period
    """
    import matplotlib.pyplot as plt

    X = df_features[feature_cols].values
    y_actual = df_features["volume_mil_lei"].values
    y_log = df_features["volume_log"].values

    X_scaled = scaler.transform(X)
    y_log_pred = model.predict(X_scaled)
    y_pred = np.expm1(y_log_pred)

    plt.figure(figsize=(14, 6))
    plt.plot(df_features.index, y_actual, label="Actual volume", linewidth=2)
    plt.plot(df_features.index, y_pred, label="Predicted volume", linestyle="--")

    plt.title("Linear Regression — Actual vs Predicted (In-sample)")
    plt.xlabel("Date")
    plt.ylabel("Credit Volume (mil. lei)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_linear_regression_forecast(df_future):
    """
    Plot Linear Regression predicted values for the forecast period
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 6))

    plt.plot(
        df_future.index,
        df_future["predicted_volume_mil_lei"],
        label="Forecast (Linear Regression)",
        linewidth=2,
        marker="o"
    )

    plt.title("Linear Regression — Future Credit Volume Forecast")
    plt.xlabel("Date")
    plt.ylabel("Predicted Credit Volume (mil. lei)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def save_random_forest_forecast_to_csv(
    df_future,
    filename: str = "forecast_random_forest.csv",
):
    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = output_dir / filename
    df_future.to_csv(file_path, index_label="date")
    print(f"Random Forest forecast saved to: {file_path}")

if __name__ == "__main__":
    model, scaler, df_features, feature_cols = train_linear_regression()
    X_train, X_test, y_train, y_test, _, _ = get_train_test_split(test_size=0.2)
    evaluate_linear_regression(model, scaler, X_train, X_test, y_train, y_test)
    plot_linear_regression_results(df_features, model, scaler, feature_cols)
    df_future = forecast_future(model, scaler, df_features, feature_cols)
    print("\nLinear Regression forecast 2025-11 to 2028-01:")
    print(df_future)
    plot_linear_regression_forecast(df_future)
    save_random_forest_forecast_to_csv(df_future)


