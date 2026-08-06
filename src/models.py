"""Model zoo and evaluation helpers."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:          # libomp missing on macOS -> fall back
    from sklearn.ensemble import HistGradientBoostingRegressor
    _HAS_XGB = False


def build_models(seed=42):
    """Four regressors spanning linear -> regularized -> bagged -> boosted."""
    boosted = (
        XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5,
                     subsample=0.8, colsample_bytree=0.8,
                     random_state=seed, n_jobs=-1)
        if _HAS_XGB else
        HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                      max_depth=5, random_state=seed)
    )
    return {
        "Linear": LinearRegression(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RF": RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=-1),
        "XGBoost" if _HAS_XGB else "HistGB": boosted,
    }


def evaluate(model, X, y, train_idx, test_idx):
    """Fit on train indices, score on test indices."""
    fitted = clone(model)
    fitted.fit(X[train_idx], y[train_idx])
    pred = fitted.predict(X[test_idx])
    truth = y[test_idx]
    return {
        "RMSE": mean_squared_error(truth, pred) ** 0.5,
        "MAE": mean_absolute_error(truth, pred),
        "R2": r2_score(truth, pred),
    }, pred


def compare(feature_sets, models, y, train_idx, test_idx):
    """Cross-product of feature sets x models -> tidy DataFrame of metrics."""
    rows = []
    for feat_name, X in feature_sets.items():
        for model_name, model in models.items():
            metrics, _ = evaluate(model, X, y, train_idx, test_idx)
            rows.append({"features": feat_name, "model": model_name, **metrics})
    return pd.DataFrame(rows)
