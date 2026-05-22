import numpy as np
from models.linear_regression import LinearRegressionModel
from models.decision_tree import DecisionTreeModel
from simulation.monte_carlo import MonteCarloSimulator


class ModelAgent:
    """Sub-agent responsible for model training, prediction, and simulation dispatch."""

    SUPPORTED = {"linear_regression", "decision_tree", "lstm"}

    def execute(
        self,
        model_type: str,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        params: dict = None,
    ) -> dict:
        if model_type not in self.SUPPORTED:
            raise ValueError(f"Unknown model type: {model_type}. Choose from {self.SUPPORTED}")

        params = params or {}

        if model_type == "linear_regression":
            model = LinearRegressionModel()
        elif model_type == "decision_tree":
            model = DecisionTreeModel(
                max_depth=params.get("max_depth", 5),
                min_samples_split=params.get("min_samples_split", 2),
            )
        elif model_type == "lstm":
            from models.lstm import LSTMModel
            model = LSTMModel(
                lookback=params.get("lookback", 3),
                units=params.get("units", 50),
                epochs=params.get("epochs", 100),
                batch_size=params.get("batch_size", 16),
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        train_info = model.train(X_train, y_train)
        predictions = model.predict(X_test)

        train_predictions = model.predict(X_train)
        residuals = (y_train - train_predictions).tolist()

        result = {
            "model_type": model_type,
            "predictions": predictions.tolist(),
            "params": model.get_params(),
            "residuals": residuals,
        }

        if isinstance(train_info, dict):
            result["train_info"] = train_info

        return result

    def run_monte_carlo(
        self,
        predictions: np.ndarray,
        residuals: np.ndarray,
        n_simulations: int = 1000,
        confidence: float = 0.95,
    ) -> dict:
        sim = MonteCarloSimulator(n_simulations=n_simulations, confidence=confidence)
        return sim.run(np.array(predictions), np.array(residuals))
