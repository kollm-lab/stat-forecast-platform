import numpy as np
from sklearn.linear_model import LinearRegression as SKLinearRegression


class LinearRegressionModel:
    """Wrapper around sklearn LinearRegression."""

    def __init__(self):
        self.model = SKLinearRegression()
        self.trained = False
        self.coef_ = None
        self.intercept_ = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)
        self.coef_ = self.model.coef_.tolist()
        self.intercept_ = float(self.model.intercept_)
        self.trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trained:
            raise RuntimeError("Model not trained yet.")
        return self.model.predict(X)

    def get_params(self) -> dict:
        return {
            "coef": self.coef_,
            "intercept": self.intercept_,
        }
