import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from transformers import AutoModel 

def _unwrap_features(out: torch.Tensor | object) -> torch.Tensor: 
    if isinstance(out, torch.Tensor): return out 
    if hasattr(out, "pooler_output") and out.pooler_output is not None: 
        return out.pooler_output 
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0] 
    raise TypeError(f"Unsupported output type: {type(out)}")

class CLIPInteractionClassifier(nn.Module): 
    def __init__(
        self, 
        backbone: str = "openai/clip-vit-base-patch32", 
        num_classes: int = 2, 
        hidden_dim: int = 512, 
        dropout: float = 0.3, 
        use_cosine_sim: bool = True 
    ) -> None: 
        super().__init__() 
        self.clip = AutoModel.from_pretrained(backbone) 
        self.use_cosine_sim = use_cosine_sim 

        cfg = self.clip.config 
        if hasattr(cfg, "projection_dim"): 
            embed_dim = int(cfg.projection_dim) 
        else: 
            embed_dim = int(cfg.vision_config.hidden_size) 

        fusion_dim = 4 * embed_dim  + (1 if use_cosine_sim else 0)  
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_dim), 
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_dim), 
            nn.GELU(), 
            nn.Dropout(dropout * 0.67),
            nn.Linear(hidden_dim, num_classes)
        )
    def freeze_backbone(self) -> None: 
        for p in self.clip.parameters(): 
            p.requires_grad = False 
    def unfreeze_backbone(self) -> None:
        for p in self.clip.parameters(): 
            p.requires_grad = True
    def param_groups(self, lr_backbone: float, lr_head: float) -> list[dict]: 
        return [
            {"params": [p for p in self.clip.parameters() if p.requires_grad], "lr": lr_backbone}, 
            {"params": [p for p in self.head.parameters() if p.requires_grad], "lr": lr_head}
        ]
    def forward(
        self, 
        input_ids: torch.Tensor, 
        pixel_values: torch.Tensor, 
        attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor: 
        img_feat = _unwrap_features(self.clip.get_image_features(pixel_values=pixel_values)) 
        txt_feat = _unwrap_features(self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask))

        v = F.normalize(img_feat, dim=-1) 
        t = F.normalize(txt_feat, dim=-1) 

        parts = [v, t, torch.abs(v - t), v * t]

        if self.use_cosine_sim: 
            parts.append((v * t).sum(dim=-1, keepdim=True))  # Cosine similarity 

        return self.head(torch.cat(parts, dim=-1))
        



