import numpy as np
from typing import List

from src.preprocessing.preprocess_consumer_credits import preprocess_timeseries


def get_train_test_split(
    test_size: float = 0.2,
):
    """
    Run the preprocessing pipeline and create a chronological
    80/20 train–test split.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    df_features : pd.DataFrame  (full preprocessed df)
    feature_cols : List[str]    (names of feature columns, in order)
    """
    df_features, outlier_mask = preprocess_timeseries(plot_diagnostics=False)

    target_col = "volume_log"
    feature_cols: List[str] = [
        col
        for col in df_features.columns
        if col not in ["volume_mil_lei", "volume_clean", "volume_log"]
    ]

    X = df_features[feature_cols].values
    y = df_features[target_col].values

    n_samples = len(df_features)
    n_train = int(n_samples * (1 - test_size))

    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    print(f"Total samples: {n_samples}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    return X_train, X_test, y_train, y_test, df_features, feature_cols
