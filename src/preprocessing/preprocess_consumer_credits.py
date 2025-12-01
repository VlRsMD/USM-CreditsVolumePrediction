import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.preprocessing.parse_consumer_credits import parse

def preprocess_timeseries(plot_diagnostics: bool = True):
    """
    Full preprocessing pipeline:
    - ensure continuous monthly index
    - handle missing values
    - detect & treat outliers (IQR clipping)
    - log-transform target
    - add calendar, lag, rolling features
    - return cleaned feature DataFrame and outlier mask
    """
    df_raw = parse()
    df = df_raw.copy().sort_index()
    df = df[~df.index.duplicated(keep="first")]

    full_index = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    df = df.reindex(full_index)
    df.index.name = "date"

    df["volume_mil_lei"] = df["volume_mil_lei"].interpolate(method="linear")

    series = df["volume_mil_lei"]
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outlier_mask = (series < lower) | (series > upper)
    print(f"Detected {outlier_mask.sum()} outliers out of {len(series)} observations.")

    df["volume_clean"] = series.clip(lower=lower, upper=upper)

    df["volume_log"] = np.log1p(df["volume_clean"])

    df["year"] = df.index.year
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter

    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12)

    for lag in [1, 3, 6, 12]:
        df[f"lag_{lag}"] = df["volume_log"].shift(lag)

    for window in [3, 6, 12]:
        df[f"roll_mean_{window}"] = (
            df["volume_log"].rolling(window=window, min_periods=1).mean()
        )
        df[f"roll_std_{window}"] = (
            df["volume_log"].rolling(window=window, min_periods=1).std()
        )

    df = df.dropna()

    if plot_diagnostics:
        plt.figure(figsize=(12, 5))
        plt.plot(df_raw.index, df_raw["volume_mil_lei"], label="Raw")
        plt.plot(df.index, df["volume_clean"], label="Cleaned (clipped)")
        plt.scatter(
            df_raw.index[outlier_mask.loc[df_raw.index]],
            df_raw["volume_mil_lei"][outlier_mask.loc[df_raw.index]],
            color="red",
            label="Outliers",
            zorder=3,
        )
        plt.title("Outlier treatment (IQR clipping)")
        plt.xlabel("Date")
        plt.ylabel("Volume (mil. lei)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return df, outlier_mask
