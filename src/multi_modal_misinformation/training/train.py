import argparse 
from pathlib import Path 
from typing import Any 
import torch 
import torch.nn as nn 
import yaml 
from torch.utils.data import DataLoader 
from transformers import AutoProcessor 

from multi_modal_misinformation.data.dataset import CLIPCollator, FakedditDataset  
from multi_modal_misinformation.models import build_model 
from multi_modal_misinformation.training.trainer import (
    Trainer, 
    compute_smoothed_class_weights, 
    seed_everything 
)
from multi_modal_misinformation.utils import get_args 
import mlflow 
from multi_modal_misinformation.training.mlflow_utils import init_mlflow 

def load_config(args: argparse.Namespace) -> dict[str, Any]: 
    with open(args.config) as f: 
        cfg = yaml.safe_load(f) 
    if args.train_manifest: 
        cfg["data"]["train_manifest"] = args.train_manifest
    if args.val_manifest: 
        cfg["data"]["val_manifest"] = args.val_manifest 
    if args.img_root: 
        cfg["data"]["img_root"] = args.img_root 
    if args.output_dir: 
        cfg["training"]["output_dir"] = args.output_dir 
    if args.batch_size: 
        cfg["training"]["batch_size"] = args.batch_size 
    if args.max_train_samples is not None: 
        cfg["data"]["max_train_samples"] = args.max_train_samples 
    if args.max_val_samples is not None: 
        cfg["data"]["max_val_samples"] = args.max_val_samples 
    return cfg

def main() -> None: 
    args = get_args() 
    cfg = load_config(args) 
    seed = int(cfg.get("seed", 42)) 
    seed_everything(seed) 

    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["training"]

    processor = AutoProcessor.from_pretrained(mcfg["backbone"]) 
    collator = CLIPCollator(processor=processor, max_length=int(dcfg.get("max_length", 77))) 

    
    train_ds = FakedditDataset(
        manifest_path=dcfg["train_manifest"], 
        text_col = dcfg.get("text_col", "title"), 
        label_col = dcfg.get("label_col", "2_way_label"), 
        img_root = dcfg.get("img_root"), 
        max_samples = dcfg.get("max_train_samples"), 
        seed = seed 
    )

    val_ds = FakedditDataset(
        manifest_path=dcfg["val_manifest"], 
        text_col=dcfg.get("text_col", "title"), 
        label_col=dcfg.get("label_col", "2_way_label"), 
        img_root=dcfg.get("img_root"), 
        max_samples=dcfg.get("max_val_samples"), 
        seed=seed 
    )
    print(f"Loaded datasets -> train: {len(train_ds)} | val: {len(val_ds)}") 

    num_workers = int(tcfg.get("num_workers", 4)) 
    batch_size = int(tcfg.get("batch_size", 64)) 

    train_loader = DataLoader(
        dataset=train_ds, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        shuffle=True, 
        pin_memory=True, 
        persistent_workers=num_workers > 0, 
        collate_fn=collator 
    )

    val_loader = DataLoader(
        dataset=val_ds, 
        batch_size=batch_size, 
        num_workers=num_workers, 
        shuffle=False, 
        pin_memory=True, 
        persistent_workers=num_workers > 0, 
        collate_fn=collator 
    )

    class_weights = None 
    if tcfg.get("use_class_weights", False): 
        class_weights = compute_smoothed_class_weights(train_ds.labels, int(mcfg["num_classes"])) 
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, 
        label_smoothing=float(tcfg.get("label_smoothing", 0.0)) 
    )
    model = build_model(mcfg) 

    out_dir = Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "resolved_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    resume_path = args.resume or (out_dir / "last_checkpoint.pt" if (out_dir / "last_checkpoint.pt").exists() else None)
    resume_run_id = None 
    if resume_path is not None and Path(resume_path).exists(): 
        ckpt_meta = torch.load(resume_path, map_location="cpu", weights_only=False) 
        resume_run_id = ckpt_meta.get("mlflow_run_id") 
    run_id = init_mlflow(cfg, resume_run_id=resume_run_id)
    try: 
        Trainer(model, train_loader, val_loader, criterion, cfg).fit(resume_path=resume_path)
    finally:
        if run_id is not None: 
            mlflow.end_run() 

if __name__ == "__main__":
    main()
























