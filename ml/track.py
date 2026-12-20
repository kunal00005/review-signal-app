"""Log aggregate evaluation reports to local MLflow or a configured server."""

import json
import os

from ml.data import ROOT


def track():
    if not os.getenv("MLFLOW_TRACKING_URI"):
        os.environ["MLFLOW_TRACKING_URI"] = (ROOT / "mlruns").as_uri()
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    import mlflow

    mlflow.set_experiment("Review Signal")
    for mode in ("binary", "three"):
        expanded = ROOT / f"models/expanded/{mode}.json"
        path = expanded if expanded.exists() else ROOT / f"models/{mode}.json"
        info = json.loads(path.read_text())
        with mlflow.start_run(run_name=f"{mode}-{info['version']}") as run:
            mlflow.log_params(
                {
                    k: info[k]
                    for k in ("winner", "version", "train", "test", "seed", "dataset")
                }
            )
            mlflow.log_artifact(str(path))
            for source in ["comparison", "external"]:
                for index, (name, s) in enumerate(info.get(source, {}).items()):
                    prefix = f"{source}.{index}"
                    mlflow.log_param(prefix + ".name", name)
                    mlflow.log_metrics(
                        {
                            prefix + ".macro_f1": s["macro_f1"],
                            prefix + ".accuracy": s["accuracy"],
                            **{
                                prefix + "." + k + "_recall": s["report"][k]["recall"]
                                for k in info["classes"]
                            },
                        }
                    )
            mlflow.log_metrics(
                {k: info[k] for k in ("macro_f1", "balanced_accuracy", "negative_ap")}
            )
            print(mlflow.get_run(run.info.run_id).data.metrics["macro_f1"])


if __name__ == "__main__":
    track()
