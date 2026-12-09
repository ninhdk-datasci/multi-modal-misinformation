import json 
import random 
from typing import Any 
import numpy as np 
import torch 
import torch.nn as nn
from torch.utils.data import DataLoader 
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup
from multi_modal_misinformation.evaluation.metrics import compute_metrics, format_report 
from pathlib import Path
import mlflow 
def seed_everything(seed: int = 42) -> None: 
    random.seed(seed) 
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_smoothed_class_weights(labels: list[int], num_classes: int, power: float = 0.5) -> torch.Tensor: 
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float64) 
    counts = np.maximum(counts, 1.0) 
    weights = (len(labels) / (num_classes * counts)) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class Trainer: 
    def __init__(
        self, 
        model: nn.Module, 
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        criterion: nn.Module, 
        cfg: dict[str, Any] 
    ) -> None: 
        self.model = model 
        self.train_loader = train_loader 
        self.val_loader = val_loader 
        self.criterion = criterion  
        self.cfg = cfg 
        self.tcfg = cfg["training"] 


        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
        self.model.to(self.device) 
        self.criterion.to(self.device) 


        use_amp = bool(self.tcfg.get("amp", True)) and self.device.type == "cuda" 
        self.amp_dtype = (
            torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        )

        self.use_amp = use_amp 

        # Initialize GradScaler for mixed precision training 
        # To avoid vanishing gradients, scale the loss before backpropagation and unscale the gradients before the optimizer step 
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=use_amp and self.amp_dtype == torch.float16
        )

        self.output_dir = Path(self.tcfg.get("output_dir"))
        self.output_dir.mkdir(parents=True, exist_ok=True) 
        self.best_f1 = -1.0 
        self.history: list[dict[str, Any]] = [] 
        self.global_epoch = 0 
    """
    A single training step consists of five operations: 
        1. Forward pass: compute logits = model(x) 
        2. Loss Calculation: compute the loss using loss = criterion(logits, y) 
        3. Backward pass: call loss.backward() to perform backpropagation, computing the gradients of the loss with 
        respect to each model parameter and accumalating them in param.grad 
        4. Optimization step: call optimizer.step() to update the model parameters according to the optimization rule
        5. Zero gradients: clear param.grad using optimizer.zero_grad() to prevent accumulation of gradients from multiple backward passes 
    """

    def _run_epoch(self, optimizer: torch.optim.Optimizer, scheduler: Any, epoch: int, tag: str) -> float: 
        self.model.train() 
        grad_accum = int(self.tcfg.get("grad_accum_steps", 1)) # update model parameters once per grad_accum steps  
        max_norm = float(self.tcfg.get("max_grad_norm", 1.0)) 
        total_loss = 0.0 
        optimizer.zero_grad(set_to_none=True) 

        pbar = tqdm(self.train_loader, desc=f"Train {tag}", leave=False) 
        for step, batch in enumerate(pbar, start=1): 
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True) 
            input_ids = batch["input_ids"].to(self.device, non_blocking=True) 
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True) 

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp): 
                logits = self.model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
                loss = self.criterion(logits, labels) / grad_accum 

            self.scaler.scale(loss).backward() 
            total_loss += loss.item() * grad_accum 

            if step % grad_accum == 0 or step == len(self.train_loader):
                self.scaler.unscale_(optimizer) 
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm) # clip the gradients to prevent exploding gradients  
                self.scaler.step(optimizer)  # update weights 
                self.scaler.update() # update the scale for next iteration to prevent underflow or overflow of gradients
                optimizer.zero_grad(set_to_none=True) 

                if scheduler is not None: 
                    scheduler.step() # update the learning rate using for stage 2 

            pbar.set_postfix(loss=f"{total_loss / step:.4f}") 

        return total_loss / max(len(self.train_loader), 1)

    @torch.inference_mode()
    def evaluate(self, loader: DataLoader | None = None) -> tuple[float, dict[str, float]]: 
        self.model.eval() 
        target_loader = loader or self.val_loader 
        total_loss = 0.0 
        all_probs, all_labels = [], [] 

        for batch in tqdm(target_loader, desc="Evaluating", leave=False): 
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True) 
            input_ids = batch["input_ids"].to(self.device, non_blocking=True) 
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True) 
            labels = batch["labels"].to(self.device, non_blocking=True) 

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp): 
                logits = self.model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask) 
                loss = self.criterion(logits, labels)
            total_loss += loss.item() 
            all_probs.append(torch.softmax(logits.float() ,dim=-1).cpu().numpy()) 
            all_labels.append(labels.cpu().numpy())
        y_true = np.concatenate(all_labels, axis=0) 
        y_probs = np.concatenate(all_probs, axis=0)
        return total_loss / max(len(target_loader), 1), compute_metrics(y_true, y_probs)

    def _save_best(self, tag:str, val_metrics: dict[str, float]) -> bool: 
        if val_metrics["macro_f1"] <= self.best_f1: 
            return False 
        self.best_f1 = val_metrics["macro_f1"] 
        torch.save(
            {
                "epoch": tag, 
                "model_state_dict": self.model.state_dict(), 
                "val_metrics": val_metrics, 
                "config": self.cfg,
                "mlflow_run_id": mlflow.active_run().info.run_id if mlflow.active_run() else None 
            }, 
            self.output_dir / "best_model.pt" 
        )
        return True 

    def _save_last_checkpoint(
        self, 
        stage: int, 
        epoch: int, 
        optimizer: torch.optim.Optimizer, 
        scheduler: Any, 
        no_improve: int
    ) -> None: 
        ckpt = {
            'stage': stage, 
            'epoch': epoch, 
            'model_state_dict': self.model.state_dict(), 
            'optimizer_state_dict': optimizer.state_dict(), 
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None, 
            'scaler_state_dict': self.scaler.state_dict(), 
            'best_f1': self.best_f1, 
            'no_improve': no_improve, 
            'history': self.history, 
            'config': self.cfg, 
            "global_epoch": self.global_epoch, 
            "mlflow_run_id": mlflow.active_run().info.run_id if mlflow.active_run() else None
        }
        dst = self.output_dir / f"last_checkpoint.pt"
        tmp = dst.with_suffix(".pt.tmp") 
        torch.save(ckpt, tmp) 
        tmp.replace(dst)  # atomic save to avoid corruption in case of interruption

    def fit(self, resume_path: str | Path | None=None) -> None:
        grad_accum = int(self.tcfg.get("grad_accum_steps", 1)) 
        steps_per_epoch = max(len(self.train_loader) // grad_accum,1) 
        weight_decay = float(self.tcfg.get("weight_decay", 0.01)) 
        patience = int(self.tcfg.get("patience", 2)) # the number of consecutive epochs during which the model fails to improve marco_f1 on the validation set before early stopping is triggered 
        no_improve = 0
        s1_epochs = int(self.tcfg.get("stage1_epochs", 0)) 
        s2_epochs = int(self.tcfg.get("stage2_epochs", 0)) 
        resume_ckpt = None 
        start_stage, start_s1_ep, start_s2_ep = 1,1,1 

        if resume_path is not None and Path(resume_path).exists(): 
            resume_ckpt = torch.load(resume_path, map_location=self.device, weights_only=False) 
            self.model.load_state_dict(resume_ckpt["model_state_dict"]) 
            self.scaler.load_state_dict(resume_ckpt["scaler_state_dict"]) 
            self.best_f1 = resume_ckpt.get("best_f1", -1.0) 
            no_improve = resume_ckpt.get("no_improve", 0)
            self.history = resume_ckpt.get("history", [])
            self.global_epoch = int(resume_ckpt.get("global_epoch", len(self.history))) 

            saved_stage = int(resume_ckpt.get("stage")) 
            saved_ep = int(resume_ckpt["epoch"]) 
            if saved_stage == 1 and saved_ep < s1_epochs: 
                start_stage, start_s1_ep = 1, saved_ep + 1 
            elif saved_stage == 1: 
                start_stage, start_s2_ep = 2, 1 
                resume_ckpt = None # move to stage 2 
            else: 
                start_stage, start_s2_ep = 2, saved_ep + 1

            print(
                f"[Resume] Loaded {resume_path} | stage={saved_stage}, epoch={saved_ep}, "
                f"best_f1={self.best_f1:.4f} -> Continue at stage={start_stage} - epoch={start_s1_ep if start_stage==1 else start_s2_ep}", 
                flush=True 
            )

        # stage1: freeze backbone
        if s1_epochs > 0 and start_stage == 1:  
            self.model.freeze_backbone()
            opt1 = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad], 
                lr=float(self.tcfg.get("lr_stage1")), 
                weight_decay=weight_decay 
            )
            if resume_ckpt is not None and resume_ckpt.get("stage") == 1: 
                opt1.load_state_dict(resume_ckpt["optimizer_state_dict"]) 
                resume_ckpt = None 
            for ep in range(start_s1_ep, s1_epochs + 1): 
                tag = f"S1-E{ep}" 
                tr_loss = self._run_epoch(opt1, None,ep,tag) 
                val_loss, val_metrics = self.evaluate() 
                saved = self._save_best(tag, val_metrics) 
                self._record(tag, tr_loss, val_loss, val_metrics, saved) # print the metrics after evaluating the validation set 
                self._save_last_checkpoint(stage=1, epoch=ep, optimizer=opt1, scheduler=None, no_improve=no_improve) 
                with open(self.output_dir / "history.json", "w") as f: 
                    json.dump(self.history, f, indent=2)

        # stage2: unfreeze backbone + differential LR 
        if s2_epochs > 0 and start_s2_ep <= s2_epochs:  
            self.model.unfreeze_backbone() 
            opt2 = torch.optim.AdamW(
                self.model.param_groups(
                    lr_backbone=float(self.tcfg["lr_backbone"]), 
                    lr_head=float(self.tcfg["lr_head"]) 
                ), 
                weight_decay=weight_decay 
            )
            total_steps = steps_per_epoch * s2_epochs 
            warmup_steps = int(total_steps * float(self.tcfg.get("warmup_ratio", 0.1)))  
            sched = get_cosine_schedule_with_warmup(opt2, warmup_steps, total_steps)

            if resume_ckpt is not None and resume_ckpt["stage"] == 2: 
                opt2.load_state_dict(resume_ckpt["optimizer_state_dict"]) 
                if resume_ckpt.get("scheduler_state_dict") is not None: 
                    sched.load_state_dict(resume_ckpt["scheduler_state_dict"]) 
                resume_ckpt = None 

            for ep in range(start_s2_ep, s2_epochs + 1): 
                tag = f"S2-E{ep}" 
                tr_loss = self._run_epoch(opt2, sched, ep, tag) 
                val_loss, val_metrics = self.evaluate() 
                saved = self._save_best(tag, val_metrics) 
                self._record(tag, tr_loss, val_loss, val_metrics, saved) 
                if saved:  # macro_f1 > best_f1 
                    no_improve = 0 
                else: 
                    no_improve += 1 
                self._save_last_checkpoint(stage=2, epoch=ep, optimizer=opt2, scheduler=sched, no_improve=no_improve) 

                with open(self.output_dir / "history.json", "w") as f: 
                    json.dump(self.history, f, indent=2) 

                if no_improve >= patience: 
                    print(f"[EarlyStopping] No improvement for {patience} epochs.")
                    break
        if mlflow.active_run() is not None:
            mlflow.log_metric("best_val_macro_f1", self.best_f1) 
            mlflow.log_artifact(str(self.output_dir / "resolved_config.yaml")) 
            mlflow.log_artifact(str(self.output_dir / "history.json")) 
            if self.cfg.get("mlflow", {}).get("log_checkpoint", False): 
                mlflow.log_artifact(str(self.output_dir / "best_model.pt")) 
                mlflow.log_artifact(str(self.output_dir / "last_checkpoint.pt"))
    
    def _record(
        self, 
        tag: str, 
        tr_loss: float, 
        val_loss: float, 
        val_metrics: dict[str, float], 
        saved: bool 
    ) -> None: 
        self.history.append({
            "epoch": tag, 
            "train_loss": tr_loss, 
            "val_loss": val_loss, 
            **val_metrics, 
        })
        self.global_epoch += 1 
        if mlflow.active_run() is not None: 
            mlflow.log_metrics({
                "train_loss": tr_loss, 
                "val_loss": val_loss, 
                **val_metrics
            }, step=self.global_epoch)

        auc_str = f" | roc_auc={val_metrics["roc_auc"]:.4f}" if "roc_auc" in val_metrics else ""
        print(
            f"[{tag}] train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | " 
            f"macro_f1={val_metrics["macro_f1"]:.4f} | acc={val_metrics["accuracy"]:.4f} {auc_str}" 
            + (" [BEST]" if saved else ""),
            flush=True 
        )


