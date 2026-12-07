"""MLflow experiment tracking and model registry (optional: everything still runs without MLflow)."""
from __future__ import annotations

import os

from src import config

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None

REGISTERED_MODEL = "cloud-cost-forecaster"


def _setup() -> bool:
    if mlflow is None:
        return False
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return True


def log_backtest(result: dict) -> None:
    """One run per (model, horizon) in the backtest comparison."""
    if not _setup():
        return
    with mlflow.start_run(run_name=f"{result['model']} | h={result['horizon']}"):
        mlflow.set_tags({"stage": "backtest", "model": result["model"], "horizon": result["horizon"]})
        mlflow.log_metrics({k: float(v) for k, v in result.items()
                            if isinstance(v, (int, float)) and k not in ("horizon",)})


def register_final(artifact: dict, test_metrics: dict | None = None) -> str | None:
    """Log the final forecaster as a pyfunc-free artifact and register a new model version."""
    if not _setup():
        return None
    with mlflow.start_run(run_name="final forecaster") as run:
        mlflow.set_tags({"stage": "final", "model": artifact["metadata"]["model"]})
        for h, p in (artifact["metadata"].get("params") or {}).items():
            mlflow.log_params({f"h{h}_{k}": v for k, v in p.items()})
        mlflow.log_params({f"h{h}_{k}": v for h, c in artifact["metadata"]["horizon_config"].items() for k, v in c.items()})
        if test_metrics:
            mlflow.log_metrics(test_metrics)
        mlflow.log_artifact(str(config.FORECASTER_PATH), artifact_path="model")
        try:
            client = mlflow.MlflowClient()
            try:
                client.create_registered_model(REGISTERED_MODEL, description="Multi-horizon cloud cost forecaster")
            except Exception:
                pass  # already registered
            mv = client.create_model_version(REGISTERED_MODEL, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id)
            return mv.version
        except Exception as exc:  # registry unavailable on some backends
            print("model registry skipped:", exc)
            return None
