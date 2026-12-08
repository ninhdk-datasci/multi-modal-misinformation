import argparse
import json
from pathlib import Path
import os 
import mlflow 
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoProcessor

from multi_modal_misinformation.data.dataset import CLIPCollator, FakedditDataset
from multi_modal_misinformation.evaluation.metrics import compute_metrics, format_report
from multi_modal_misinformation.models import build_model
from multi_modal_misinformation.utils import get_args

@torch.inference_mode() 
def main() -> None: 
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

    ckpt = torch.load(args.checkpoint, map_location="cpu") 
    cfg = ckpt["config"] 
    dcfg, mcfg = cfg["data"], cfg["model"] 
    
    processor = AutoProcessor.from_pretrained(mcfg["backbone"])
    collator = CLIPCollator(processor=processor, max_length=int(dcfg.get("max_length", 77)))

    test_ds = FakedditDataset(
        manifest_path=args.manifest or dcfg["test_manifest"],
        text_col=dcfg.get("text_col", "title"),
        label_col=dcfg.get("label_col", "2_way_label"),
        img_root=args.img_root or dcfg.get("img_root"),
    )
    loader = DataLoader(
        dataset=test_ds, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers, 
        pin_memory=True, 
        collate_fn=collator,
    )

    model = build_model(mcfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    all_probs, all_labels = [], []
    for batch in tqdm(loader, desc="Testing"):
        logits = model(
            pixel_values=batch["pixel_values"].to(device, non_blocking=True),
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
        )
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        all_labels.append(batch["labels"].numpy())

    y_true, y_probs = np.concatenate(all_labels), np.concatenate(all_probs)
    metrics = compute_metrics(y_true, y_probs)
    report, cm = format_report(y_true, y_probs)

    print("\n=== Test Metrics ===")
    print(json.dumps(metrics, indent=2))
    print("\n=== Classification Report ===\n" + report)
    print("=== Confusion Matrix ===\n", cm)

    out_dir = Path(args.checkpoint).parent
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump({"metrics": metrics, "confusion_matrix": cm.tolist()}, f, indent=2)
    run_id = ckpt.get("mlflow_run_id") 
    mcfg_mlflow = cfg.get("mlflow", {}) 
    if mcfg_mlflow.get("enabled", False) and run_id is not None:
        uri = os.getenv("MLFLOW_TRACKING_URI") or mcfg_mlflow.get("tracking_uri", "sqlite:///artifacts/mlflow.db")
        mlflow.set_tracking_uri(uri)
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            mlflow.log_artifact(str(out_dir / "test_metrics.json"))

if __name__ == "__main__":
    main()








