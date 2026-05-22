import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class TestAgent:
    """Sub-agent — computes accuracy metrics: MSE, MAE, RMSE, R²."""

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        y_true = np.array(y_true, dtype=np.float64)
        y_pred = np.array(y_pred, dtype=np.float64)

        mse = float(mean_squared_error(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))

        # R² can be undefined if all y_true are equal
        try:
            r2 = float(r2_score(y_true, y_pred))
        except Exception:
            r2 = None

        return {
            "MSE": round(mse, 6),
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6) if r2 is not None else None,
            "n_samples": len(y_true),
        }
