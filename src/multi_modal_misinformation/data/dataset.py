from pathlib import Path 
from typing import Any 
import pandas as pd 
import torch 
from PIL import Image 
from torch.utils.data import Dataset 


"""
Return a dictionary containing id, image, text, label
"""

class FakedditDataset(Dataset): 
    def __init__(
        self, 
        manifest_path: str | Path, # path    
        text_col: str = "title", 
        label_col: str = "2_way_label", 
        img_root: str | Path | None = None, 
        max_samples: int | None = None, 
        seed: int = 42 
    ) -> None: 
        df = pd.read_parquet(manifest_path) 
        if max_samples is not None and len(df) > max_samples: 
            df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True) 
        self.ids = df["id"].astype(str).tolist() 
        self.texts = df[text_col].fillna("").astype(str).tolist() 
        self.labels = df[label_col].astype(int).tolist()

        if img_root is not None: 
            root = Path(img_root) 
            self.img_paths = [str(root / i[:2] / f"{i}.jpg") for i in self.ids] 
        else: 
            self.img_paths = df["image_path"].astype(str).tolist() 

    def __len__(self) -> int: 
        return len(self.ids) 

    def __getitem__(self, idx: int) -> dict[str, Any]: 
        try: 
            with Image.open(self.img_paths[idx]) as img: 
                image = img.convert("RGB") 
        except Exception as e:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))  # Create a blank white image
        return {
            "id": self.ids[idx], 
            "image": image, 
            "text": self.texts[idx],
            "label": self.labels[idx],
        }

"""
CLIPTokenizer: 
    class BatchEncoding 
        Args:
        data (`dict`, *optional*):
            Dictionary of lists/arrays/tensors returned by the `__call__`/`encode_plus`/`batch_encode_plus` methods
            ('input_ids', 'attention_mask', etc.).

CLIPImageProcessor: 
    class BaseImageProcessor 
        def _preprocess(self, images, do_resize, size, do_normalize, image_mean, image_std, **kwargs):
            # Group images by shape for efficient batched operations
            grouped_images, grouped_images_index = group_images_by_shape(images)
            processed_groups = {}
            for shape, stacked_images in grouped_images.items():
                if do_resize:
                    stacked_images = self.resize(stacked_images, size=size)
                if do_normalize:
                    stacked_images = self.normalize(stacked_images, mean=image_mean, std=image_std)
                processed_groups[shape] = stacked_images
            processed_images = reorder_images(processed_groups, grouped_images_index)
            return BatchFeature(data={"pixel_values": processed_images})

CLIPCollator will return a dictionary containing input_ids, attention_mask, pixel_values and labels

"""
class CLIPCollator: 
    def __init__(self, processor: Any, max_length: int = 77) -> None: 
        self.processor = processor 
        self.max_length = max_length 
    
    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]: 
        images = [item["image"] for item in batch] 
        texts = [item["text"] for item in batch] 
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)  
        encoded = self.processor(
            text=texts, 
            images=images, 
            padding=True, 
            return_tensors="pt", 
            truncation=True,
            max_length=self.max_length 
        )
        encoded["labels"] = labels 
        return encoded 


    




















