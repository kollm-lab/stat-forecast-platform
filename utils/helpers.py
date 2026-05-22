import time
import json


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def safe_json_dumps(obj) -> str:
    import numpy as np

    class NumpyEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    return json.dumps(obj, cls=NumpyEncoder, ensure_ascii=False)


def make_response(success: bool, data=None, message: str = "") -> dict:
    return {"success": success, "data": data, "message": message, "timestamp": timestamp()}
