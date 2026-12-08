from typing import Any 
import torch.nn as nn 

from multi_modal_misinformation.models.clip_fusion import CLIPInteractionClassifier 

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "clip_fusion": CLIPInteractionClassifier,
    "clip_interaction": CLIPInteractionClassifier,
}

def build_model(model_cfg: dict[str, Any]) -> nn.Module: 
    name = model_cfg["name"] 
    if name not in MODEL_REGISTRY: 
        raise KeyError(f"Unknown model '{name}'. Available models: {list(MODEL_REGISTRY.keys())}") 
    kwargs = {k: v for k, v in model_cfg.items() if k != "name"}
    return MODEL_REGISTRY[name](**kwargs)

