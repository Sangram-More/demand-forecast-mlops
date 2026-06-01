import os, mlflow
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:5000"
client = mlflow.MlflowClient()

versions = client.search_model_versions("name='demand-forecast'")
for v in sorted(versions, key=lambda x: int(x.version)):
    run = client.get_run(v.run_id)
    mape = run.data.metrics.get("mape", float("nan"))
    mtype = run.data.params.get("model_type", "?")
    print(f"v{v.version}  run={v.run_id[:12]}  aliases={v.aliases}  mape={mape:.4f}  type={mtype}")
