import os 
import subprocess 
from typing import Any 
import mlflow 
import torch 


def flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]: 
    items: dict[str, Any] = {} 
    for k, v in d.items(): 
        new_key = f"{parent_key}{sep}{k}" if parent_key else k 
        if isinstance(v, dict): 
            items.update(flatten_dict(v, new_key, sep=sep)) 
        else: 
            items[new_key] = v 
    return items 

def get_git_commit() -> str: 
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"

def init_mlflow(cfg: dict[str, Any], resume_run_id: str | None = None) -> str | None:  
    mcfg = cfg.get("mlflow", {}) 
    if not mcfg.get("enabled", False): 
        return None 
    uri = os.getenv("MLFLOW_TRACKING_URI") or mcfg.get("tracking_uri", "sqlite:///artifacts/mlflow.db") 
    mlflow.set_tracking_uri(uri)
    
    exp_name = mcfg.get("experiment_name", "fakeddit") 

    if mlflow.get_experiment_by_name(exp_name) is None: 
        artifact_loc = os.getenv("MLFLOW_ARTIFACT_LOCATION") or mcfg.get("artifact_location", "./artifacts/mlruns") 
        mlflow.create_experiment(exp_name, artifact_location=artifact_loc)   
    mlflow.set_experiment(exp_name) 

    if resume_run_id is not None: 
        try: 
            mlflow.get_run(resume_run_id) 
            run = mlflow.start_run(run_id=resume_run_id) 
            mlflow.set_tag("resumed", "true") 
            return run.info.run_id
        except Exception: 
            print(f"[Warning] Failed to resume MLflow run with ID: {resume_run_id}. Starting a new run.")
    
    run = mlflow.start_run(run_name=mcfg.get("run_name")) 
    flat_cfg = flatten_dict({k: v for k, v in cfg.items() if k != "mlflow"}) 
    mlflow.log_params(flat_cfg) 

    mlflow.set_tags({
        "git_commit": get_git_commit(), 
        "mlflow_version": mlflow.__version__,
        "env": "kaggle" if os.path.exists("/kaggle") else "local",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model_name": cfg["model"]["name"] 
    })

    return run.info.run_id