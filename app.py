from flask import Flask, request, jsonify, render_template
import numpy as np
from data.processor import DataProcessor
from agents.orchestrator import Orchestrator
from utils.helpers import make_response

app = Flask(__name__)

# ── In-memory state ───────────────────────────────────────────
_data = DataProcessor()
_orch = Orchestrator()

# ── Page ──────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ── Data endpoints ────────────────────────────────────────────
@app.route("/api/upload", methods=["POST"])
def upload_csv():
    file = request.files.get("file")
    if not file:
        return jsonify(make_response(False, message="No file provided")), 400
    try:
        df = _data.parse_csv(file.read())
        _data.clean(df)
        return jsonify(make_response(True, data=_data.get_summary()))
    except Exception as e:
        return jsonify(make_response(False, message=str(e))), 500


@app.route("/api/data/manual", methods=["POST"])
def manual_data():
    body = request.get_json(silent=True) or {}
    records = body.get("records", [])
    target = body.get("target_column")
    test_size = body.get("test_size", 0.2)

    if not records:
        return jsonify(make_response(False, message="No records provided")), 400

    try:
        df = _data.load_manual(records)
        _data.clean(df)
        _data.prepare(target_column=target, test_size=test_size)
        return jsonify(make_response(True, data=_data.get_summary()))
    except Exception as e:
        return jsonify(make_response(False, message=str(e))), 500


@app.route("/api/data/prepare", methods=["POST"])
def prepare_data():
    """Prepare train/test split from already-loaded data."""
    body = request.get_json(silent=True) or {}
    target = body.get("target_column")
    test_size = body.get("test_size", 0.2)
    try:
        _data.prepare(target_column=target, test_size=test_size)
        return jsonify(
            make_response(
                True,
                data={
                    "summary": _data.get_summary(),
                    "train_size": len(_data.X_train),
                    "test_size": len(_data.X_test),
                },
            )
        )
    except Exception as e:
        return jsonify(make_response(False, message=str(e))), 500


# ── Training & prediction ─────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train():
    body = request.get_json(silent=True) or {}
    model_types = body.get("model_types", ["linear_regression"])
    model_params = body.get("params", {})
    mc_simulations = body.get("mc_simulations", 1000)
    mc_confidence = body.get("mc_confidence", 0.95)

    if _data.X_train is None:
        return jsonify(make_response(False, message="No prepared data. Upload CSV or enter data first.")), 400

    try:
        results = _orch.run_pipeline(
            X_train=_data.X_train,
            X_test=_data.X_test,
            y_train=_data.y_train,
            y_test=_data.y_test,
            model_types=model_types,
            model_params=model_params,
            mc_simulations=mc_simulations,
            mc_confidence=mc_confidence,
        )
        return jsonify(make_response(True, data=results))
    except Exception as e:
        return jsonify(make_response(False, message=str(e))), 500


# ── Simulation only ───────────────────────────────────────────
@app.route("/api/simulate", methods=["POST"])
def simulate():
    body = request.get_json(silent=True) or {}
    n_simulations = body.get("n_simulations", 1000)
    confidence = body.get("confidence", 0.95)

    if not _orch.last_results:
        return jsonify(make_response(False, message="No trained models. Run /api/train first.")), 400

    try:
        mc_out = {}
        for mt, mdata in _orch.last_results.get("models", {}).items():
            if "predictions" not in mdata:
                continue
            preds = np.array(mdata["predictions"])
            residuals = np.array(mdata.get("residuals", [0]))
            mc_out[mt] = _orch.model_agent.run_monte_carlo(
                preds, residuals, n_simulations=n_simulations, confidence=confidence
            )
        return jsonify(make_response(True, data=mc_out))
    except Exception as e:
        return jsonify(make_response(False, message=str(e))), 500


# ── Status & results ──────────────────────────────────────────
@app.route("/api/status", methods=["GET"])
def status():
    return jsonify(make_response(True, data=_orch.status))


@app.route("/api/results", methods=["GET"])
def results():
    if not _orch.last_results:
        return jsonify(make_response(False, message="No results yet.")), 404
    return jsonify(make_response(True, data=_orch.last_results))


# ── Demo data generation ──────────────────────────────────────
@app.route("/api/demo", methods=["POST"])
def generate_demo():
    """Generate synthetic demo data so user can test without uploading a CSV."""
    np.random.seed(42)
    n = 200
    x = np.linspace(0, 4 * np.pi, n)
    y = np.sin(x) + np.random.normal(0, 0.15, n)
    x2 = x ** 2 * 0.01 + np.random.normal(0, 0.05, n)
    records = [{"x": float(x[i]), "x2": float(x2[i]), "y": float(y[i])} for i in range(n)]

    df = _data.load_manual(records)
    _data.clean(df)
    _data.prepare(target_column="y", test_size=0.2)
    return jsonify(make_response(True, data=_data.get_summary()))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
