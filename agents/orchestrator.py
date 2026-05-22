import threading
import time
from datetime import datetime
from agents.model_agent import ModelAgent
from agents.viz_agent import VizAgent
from agents.test_agent import TestAgent
from agents.doc_agent import DocAgent


class Orchestrator:
    """Main Agent — task scheduling, dispatching to sub-agents, collecting results."""

    def __init__(self):
        self.model_agent = ModelAgent()
        self.viz_agent = VizAgent()
        self.test_agent = TestAgent()
        self.doc_agent = DocAgent()
        self.status = {
            "overall": "idle",
            "data_processing": "idle",
            "model_training": "idle",
            "simulation": "idle",
            "visualization": "idle",
            "testing": "idle",
            "documentation": "idle",
            "started_at": None,
            "finished_at": None,
            "errors": [],
        }
        self.last_results = {}

    def _update_status(self, key: str, value: str) -> None:
        self.status[key] = value

    def run_pipeline(
        self,
        X_train: "np.ndarray",
        X_test: "np.ndarray",
        y_train: "np.ndarray",
        y_test: "np.ndarray",
        model_types: list[str],
        model_params: dict,
        mc_simulations: int = 1000,
        mc_confidence: float = 0.95,
    ) -> dict:
        """
        Execute the full pipeline:
        1. Train selected models (parallel via threads)
        2. Test evaluation
        3. Monte Carlo simulation
        4. Visualization data formatting
        5. Documentation generation
        """
        import numpy as np

        self._update_status("overall", "running")
        self._update_status("started_at", datetime.now().isoformat())
        self.status["errors"] = []

        # Step 1 — Model training (run in threads for parallelism)
        self._update_status("model_training", "running")
        model_results = {}
        threads = []

        def train_model(mt: str):
            try:
                model_results[mt] = self.model_agent.execute(
                    mt, X_train, X_test, y_train, y_test, model_params.get(mt, {})
                )
            except Exception as e:
                self.status["errors"].append(f"[{mt}] {str(e)}")
                model_results[mt] = {"error": str(e)}

        for mt in model_types:
            t = threading.Thread(target=train_model, args=(mt,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self._update_status("model_training", "completed")

        # Step 2 — Test evaluation
        self._update_status("testing", "running")
        test_results = {}
        for mt in model_types:
            if "error" not in model_results.get(mt, {}):
                test_results[mt] = self.test_agent.evaluate(
                    y_test,
                    np.array(model_results[mt]["predictions"]),
                )
        self._update_status("testing", "completed")

        # Step 3 — Monte Carlo simulation
        self._update_status("simulation", "running")
        mc_results = {}
        for mt in model_types:
            if "error" not in model_results.get(mt, {}):
                preds = np.array(model_results[mt]["predictions"])
                if "residuals" in model_results[mt]:
                    residuals = np.array(model_results[mt]["residuals"])
                else:
                    residuals = y_train - np.array(model_results[mt].get("train_predictions", [0]))
                mc_results[mt] = self.model_agent.run_monte_carlo(
                    preds, residuals, n_simulations=mc_simulations, confidence=mc_confidence
                )
        self._update_status("simulation", "completed")

        # Step 4 — Visualization formatting
        self._update_status("visualization", "running")
        viz_data = {}
        for mt in model_types:
            if "error" not in model_results.get(mt, {}):
                viz_data[mt] = self.viz_agent.format_for_echarts(
                    model_name=mt,
                    predictions=model_results[mt]["predictions"],
                    actuals=y_test.tolist(),
                    lower_bound=mc_results.get(mt, {}).get("lower_bound"),
                    upper_bound=mc_results.get(mt, {}).get("upper_bound"),
                    metrics=test_results.get(mt, {}),
                    distribution=mc_results.get(mt, {}).get("distribution"),
                )
        self._update_status("visualization", "completed")

        # Step 5 — Documentation
        self._update_status("documentation", "running")
        doc = self.doc_agent.generate(
            model_types=model_types,
            model_params=model_params,
            test_results=test_results,
            mc_params={"n_simulations": mc_simulations, "confidence": mc_confidence},
        )
        self._update_status("documentation", "completed")

        self._update_status("overall", "completed")
        self._update_status("finished_at", datetime.now().isoformat())

        self.last_results = {
            "models": model_results,
            "tests": test_results,
            "monte_carlo": mc_results,
            "visualization": viz_data,
            "documentation": doc,
            "status": dict(self.status),
        }
        return self.last_results
