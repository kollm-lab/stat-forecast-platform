import numpy as np


class MonteCarloSimulator:
    """Monte Carlo simulation for prediction intervals and probability distributions."""

    def __init__(self, n_simulations: int = 1000, confidence: float = 0.95):
        self.n_simulations = n_simulations
        self.confidence = confidence
        self.results = None

    def run(self, predictions: np.ndarray, residuals: np.ndarray) -> dict:
        """
        Simulate by sampling residuals and adding to base predictions.

        Args:
            predictions: base model predictions, shape (n_samples,)
            residuals: training residuals (y_true - y_pred), shape (n_train,)

        Returns:
            dict with lower_bound, upper_bound, simulations matrix,
            and probability distribution data.
        """
        n_steps = len(predictions)
        sim_matrix = np.zeros((self.n_simulations, n_steps))

        mean_resid = np.mean(residuals)
        std_resid = np.std(residuals)

        for i in range(self.n_simulations):
            noise = np.random.normal(mean_resid, std_resid, size=n_steps)
            sim_matrix[i] = predictions + noise

        alpha = 1.0 - self.confidence
        lower = np.percentile(sim_matrix, 100 * alpha / 2, axis=0)
        upper = np.percentile(sim_matrix, 100 * (1 - alpha / 2), axis=0)

        dist_data = self._build_distribution(sim_matrix[:, -1])

        self.results = {
            "n_simulations": self.n_simulations,
            "confidence": self.confidence,
            "lower_bound": lower.tolist(),
            "upper_bound": upper.tolist(),
            "distribution": dist_data,
        }
        return self.results

    def _build_distribution(self, final_values: np.ndarray) -> dict:
        hist, bin_edges = np.histogram(final_values, bins=30)
        return {
            "values": final_values.tolist(),
            "histogram": hist.tolist(),
            "bin_edges": bin_edges.tolist(),
            "mean": float(np.mean(final_values)),
            "std": float(np.std(final_values)),
            "median": float(np.median(final_values)),
            "p5": float(np.percentile(final_values, 5)),
            "p95": float(np.percentile(final_values, 95)),
        }
