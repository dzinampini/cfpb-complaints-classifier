"""Zero-dependency inference module and HTTP JSON API for complaint classification.
"""

import argparse
import json
import logging
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_MODEL_FILENAME = "tfidf_logistic_regression.joblib"

logger = logging.getLogger("inference_api")


def resolve_run_dir(run_dir_arg: str) -> Path:
    """Resolve a run folder path from a direct path, path under ROOT, or run name under runs/."""
    raw_path = Path(run_dir_arg)
    candidates = [
        raw_path,
        ROOT / raw_path,
        DEFAULT_RUNS_DIR / raw_path,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Run folder '{run_dir_arg}' not found. Checked: {checked}"
    )


class ComplaintClassifierService:
    """Thread-safe wrapper around a trained TF-IDF + LogisticRegression Pipeline."""

    def __init__(self, model: Pipeline, run_name: str, model_path: Path) -> None:
        self.model = model
        self.run_name = run_name
        self.model_path = model_path
        self.classes = [str(c) for c in model.classes_]

    @classmethod
    def from_run_dir(
        cls,
        run_dir: Path,
        model_filename: str = DEFAULT_MODEL_FILENAME,
    ) -> "ComplaintClassifierService":
        model_path = run_dir / model_filename
        if not model_path.is_file():
            raise FileNotFoundError(f"Trained model not found: {model_path}")
        model: Pipeline = joblib.load(model_path)
        return cls(model=model, run_name=run_dir.name, model_path=model_path)

    def health(self) -> dict[str, Any]:
        """Return model metadata and readiness information."""
        vocab_size: int | None = None
        first_step = self.model.steps[0][1]
        if hasattr(first_step, "vocabulary_"):
            vocab_size = len(first_step.vocabulary_)
        return {
            "status": "ok",
            "run_name": self.run_name,
            "model_path": str(self.model_path),
            "num_classes": len(self.classes),
            "classes": self.classes,
            "vocabulary_size": vocab_size,
        }

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[dict[str, Any]]:
        """Predict financial product categories and top-k probabilities for a batch of narratives."""
        if not texts:
            return []
        cleaned = [str(t) for t in texts]
        k = max(1, min(int(top_k), len(self.classes)))

        probs = self.model.predict_proba(cleaned)
        results: list[dict[str, Any]] = []
        for row_probs in probs:
            top_indices = np.argsort(row_probs)[::-1][:k]
            top_predictions = [
                {
                    "product": self.classes[idx],
                    "probability": round(float(row_probs[idx]), 6),
                }
                for idx in top_indices
            ]
            results.append({
                "predicted_product": top_predictions[0]["product"],
                "confidence": top_predictions[0]["probability"],
                "top_k": top_predictions,
            })
        return results

    def predict_one(self, text: str, top_k: int = 3) -> dict[str, Any]:
        """Predict the financial product category for a single complaint narrative."""
        return self.predict_batch([text], top_k=top_k)[0]


def create_http_server(
    service: ComplaintClassifierService,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer exposing GET /health and POST /predict."""

    class InferenceHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), format % args)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(HTTPStatus.OK, service.health())
                return
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": f"Unknown endpoint '{self.path}'. Use GET /health or POST /predict."},
            )

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/predict":
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": f"Unknown endpoint '{self.path}'. Use POST /predict."},
                )
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty request body."})
                return

            try:
                raw_body = self.rfile.read(content_length)
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
                return

            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object."})
                return

            top_k = payload.get("top_k", 3)
            if not isinstance(top_k, int) or top_k < 1:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'top_k' must be a positive integer."})
                return

            t0 = time.time()
            if "text" in payload:
                if not isinstance(payload["text"], str) or not payload["text"].strip():
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "'text' must be a non-empty string."},
                    )
                    return
                prediction = service.predict_one(payload["text"], top_k=top_k)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "run_name": service.run_name,
                        "latency_ms": round((time.time() - t0) * 1000.0, 2),
                        "prediction": prediction,
                    },
                )
                return

            if "texts" in payload:
                texts = payload["texts"]
                if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "'texts' must be a non-empty list of strings."},
                    )
                    return
                predictions = service.predict_batch(texts, top_k=top_k)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "run_name": service.run_name,
                        "count": len(predictions),
                        "latency_ms": round((time.time() - t0) * 1000.0, 2),
                        "predictions": predictions,
                    },
                )
                return

            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Request body must contain either 'text' (str) or 'texts' (list[str])."},
            )

    return ThreadingHTTPServer((host, port), InferenceHandler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve or query the trained CFPB complaint classification model."
    )
    parser.add_argument(
        "run_dir_pos",
        nargs="?",
        default=None,
        help="Run folder name (e.g. 'run-8') or path containing the trained model.",
    )
    parser.add_argument(
        "--run-dir",
        dest="run_dir_flag",
        default=None,
        help="Run folder name or path containing the trained model (alternative to positional argument).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_FILENAME,
        help=f"Model filename inside run folder (default: {DEFAULT_MODEL_FILENAME})",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="If provided, run a single CLI prediction and exit instead of starting the HTTP server.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top class probabilities to return (default: 3).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind HTTP server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind HTTP server (default: 8000).",
    )
    args = parser.parse_args()
    run_dir_arg = args.run_dir_flag or args.run_dir_pos
    if not run_dir_arg:
        parser.error("Please specify a run folder (e.g. 'run-8' or '--run-dir runs/run-8').")
    args.run_dir_arg = run_dir_arg
    return args


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()
    resolved_run_dir = resolve_run_dir(args.run_dir_arg)
    service = ComplaintClassifierService.from_run_dir(
        run_dir=resolved_run_dir,
        model_filename=args.model_name,
    )

    if args.text is not None:
        result = service.predict_one(args.text, top_k=args.top_k)
        print(json.dumps(result, indent=2))
    else:
        server = create_http_server(service=service, host=args.host, port=args.port)
        logger.info(
            "Inference API serving model from '%s' on http://%s:%d (GET /health, POST /predict)",
            service.model_path,
            args.host,
            args.port,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Shutting down inference API...")
        finally:
            server.server_close()
