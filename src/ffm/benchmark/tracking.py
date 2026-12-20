"""Thin, idempotent MLflow wrapper (no-op when tracking is disabled)."""
from __future__ import annotations


class Tracker:
    def __init__(self, uri: str | None, prefix: str):
        self.uri, self.prefix = uri, prefix
        self.mlflow = None
        if uri:
            import mlflow
            mlflow.set_tracking_uri(uri)
            self.mlflow = mlflow

    def log_unit(self, group: str, exp: str, model: str, key: str, params: dict, metrics: dict,
                 artifact: str | None = None):
        mlf = self.mlflow
        if mlf is None:
            return False
        e = mlf.set_experiment(f"{self.prefix}/{group}")
        found = mlf.search_runs(experiment_ids=[e.experiment_id], filter_string=f"tags.unit_key = '{key}'", max_results=1)
        if len(found):
            return False                         # already logged -> resumable, no duplicates
        with mlf.start_run(run_name=f"{model}|{exp}", tags={"unit_key": key, "model": model, "experiment": exp}):
            mlf.log_params({k: (str(v)[:240]) for k, v in params.items()})
            mlf.log_metrics({k: float(v) for k, v in metrics.items() if v is not None and v == v})
            if artifact:
                mlf.log_artifact(artifact)
        return True
