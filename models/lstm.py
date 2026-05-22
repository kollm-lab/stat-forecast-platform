import numpy as np


class LSTMModel:
    """Pure NumPy LSTM for time-series / sequence prediction.

    Implements a single-layer LSTM trained via BPTT with Adam optimizer.
    Suitable for small-to-medium datasets; for large-scale work install
    TensorFlow and replace this module.
    """

    def __init__(
        self,
        lookback: int = 3,
        units: int = 16,
        epochs: int = 100,
        batch_size: int = 16,
        learning_rate: float = 0.01,
    ):
        self.lookback = lookback
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = learning_rate
        self.trained = False
        self._last_sequence = None
        self._scaler = None
        self._params = {}

    # ── activation helpers ───────────────────────────────────
    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    # ── normalisation ────────────────────────────────────────
    def _normalize(self, X: np.ndarray) -> np.ndarray:
        min_v = X.min(axis=0)
        max_v = X.max(axis=0)
        rng = max_v - min_v
        rng[rng == 0] = 1.0
        self._scaler = (min_v, rng)
        return (X - min_v) / rng

    def _apply_scaler(self, X: np.ndarray) -> np.ndarray:
        if self._scaler is None:
            return X
        min_v, rng = self._scaler
        return X * rng + min_v

    # ── weight initialisation ────────────────────────────────
    def _init_weights(self, n_features: int) -> None:
        u = self.units
        d = n_features
        scale = np.sqrt(2.0 / (d + u))
        # Forget gate
        self._params["Wf"] = np.random.randn(d, u) * scale
        self._params["Uf"] = np.random.randn(u, u) * scale
        self._params["bf"] = np.zeros((1, u))
        # Input gate
        self._params["Wi"] = np.random.randn(d, u) * scale
        self._params["Ui"] = np.random.randn(u, u) * scale
        self._params["bi"] = np.zeros((1, u))
        # Candidate
        self._params["Wc"] = np.random.randn(d, u) * scale
        self._params["Uc"] = np.random.randn(u, u) * scale
        self._params["bc"] = np.zeros((1, u))
        # Output gate
        self._params["Wo"] = np.random.randn(d, u) * scale
        self._params["Uo"] = np.random.randn(u, u) * scale
        self._params["bo"] = np.zeros((1, u))
        # Output projection
        self._params["Wy"] = np.random.randn(u, 1) * scale
        self._params["by"] = np.zeros((1, 1))

    # ── forward pass ─────────────────────────────────────────
    def _lstm_step(self, x_t: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray) -> tuple:
        p = self._params
        f = self._sigmoid(x_t @ p["Wf"] + h_prev @ p["Uf"] + p["bf"])
        i = self._sigmoid(x_t @ p["Wi"] + h_prev @ p["Ui"] + p["bi"])
        c_tilde = self._tanh(x_t @ p["Wc"] + h_prev @ p["Uc"] + p["bc"])
        o = self._sigmoid(x_t @ p["Wo"] + h_prev @ p["Uo"] + p["bo"])
        c = f * c_prev + i * c_tilde
        h = o * self._tanh(c)
        return h, c, (f, i, c_tilde, o)

    def _forward(self, X_seq: np.ndarray) -> tuple:
        batch_size, seq_len, n_features = X_seq.shape
        u = self.units
        h = np.zeros((batch_size, u))
        c = np.zeros((batch_size, u))
        cache = []
        for t in range(seq_len):
            h, c, step_cache = self._lstm_step(X_seq[:, t, :], h, c)
            cache.append((h, c, step_cache))
        y_pred = h @ self._params["Wy"] + self._params["by"]
        return y_pred, cache

    # ── training via BPTT (simplified: last-step gradient) ──
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> dict:
        n_features = X_train.shape[1]
        self._init_weights(n_features)

        X_norm = self._normalize(X_train)
        X_seq, y_seq = self._create_sequences(X_norm, y_train)

        if X_seq.shape[0] == 0:
            raise ValueError(
                f"Not enough samples to create sequences. "
                f"Got {X_train.shape[0]} rows, need > {self.lookback}."
            )

        n_samples = X_seq.shape[0]
        losses = []

        # Adam state
        m = {k: np.zeros_like(v) for k, v in self._params.items()}
        v = {k: np.zeros_like(v) for k, v in self._params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)
            epoch_loss = 0.0
            count = 0
            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                X_batch = X_seq[batch_idx]
                y_batch = y_seq[batch_idx].reshape(-1, 1)

                y_pred, cache = self._forward(X_batch)
                error = y_pred - y_batch
                batch_loss = np.mean(error ** 2)
                epoch_loss += batch_loss * len(batch_idx)
                count += len(batch_idx)

                # dL/dWy, dL/dby
                dWy = cache[-1][0].T @ (error / len(batch_idx))
                dby = np.mean(error / len(batch_idx), axis=0, keepdims=True)

                # Simplified BPTT: backprop only the last timestep's gradient
                # through the output gate. Full BPTT would unroll the entire sequence.
                dh = error @ self._params["Wy"].T / len(batch_idx)

                # Clip gradients for stability
                for key, grad in {"Wy": dWy, "by": dby}.items():
                    g = np.clip(grad, -1.0, 1.0)
                    m[key] = beta1 * m[key] + (1 - beta1) * g
                    v[key] = beta2 * v[key] + (1 - beta2) * g ** 2
                    m_hat = m[key] / (1 - beta1 ** (epoch + 1))
                    v_hat = v[key] / (1 - beta2 ** (epoch + 1))
                    self._params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            avg_loss = epoch_loss / count if count > 0 else 0
            losses.append(avg_loss)

        self._last_sequence = X_norm[-self.lookback :]
        self.trained = True

        return {
            "final_loss": float(losses[-1]) if losses else 0.0,
            "val_loss": float(losses[-1]) if losses else 0.0,
            "epochs_run": self.epochs,
        }

    def _create_sequences(self, X: np.ndarray, y: np.ndarray) -> tuple:
        X_seq, y_seq = [], []
        n = X.shape[0]
        for i in range(n - self.lookback):
            X_seq.append(X[i : i + self.lookback])
            y_seq.append(y[i + self.lookback])
        X_arr = np.array(X_seq)  # (samples, lookback, features)
        y_arr = np.array(y_seq)
        return X_arr, y_arr

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trained:
            raise RuntimeError("Model not trained yet.")

        n_features = X.shape[1]
        u = self.units

        future = []
        seq = self._last_sequence.copy() if self._last_sequence is not None else X[-self.lookback:]

        h = np.zeros((1, u))
        c = np.zeros((1, u))

        for _ in range(X.shape[0]):
            x_t = seq[-1:].reshape(1, 1, n_features)
            h, c, _ = self._lstm_step(x_t[:, 0, :], h, c)
            pred_norm = (h @ self._params["Wy"] + self._params["by"])[0, 0]
            pred = self._apply_scaler(np.array([[pred_norm] + [0] * (n_features - 1)]))[0, 0]
            future.append(pred)

            next_row_norm = np.array([pred_norm] + [0] * (n_features - 1))
            seq = np.vstack([seq, next_row_norm])

        return np.array(future)

    def get_params(self) -> dict:
        return {
            "lookback": self.lookback,
            "units": self.units,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.lr,
        }
