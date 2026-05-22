import numpy as np
from sklearn.tree import DecisionTreeRegressor


class DecisionTreeModel:
    """Wrapper around sklearn DecisionTreeRegressor with adjustable parameters."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
        )
        self.trained = False
        self.feature_importance_ = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)
        self.feature_importance_ = self.model.feature_importances_.tolist()
        self.trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trained:
            raise RuntimeError("Model not trained yet.")
        return self.model.predict(X)

    def get_params(self) -> dict:
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "feature_importance": self.feature_importance_,
        }
