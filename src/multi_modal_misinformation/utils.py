from pathlib import Path
import argparse

def get_args(): 
    args = argparse.ArgumentParser()
    args.add_argument("--raw-dir", type=str, required=True, default="data/raw" ,help="folder contain tsv files")
    args.add_argument("--img-dir", type=str, required=True, default="data/images", help="folder to save images")
    args.add_argument("--limit", type=int, default=None, help="limit number of images to download") 
    args.add_argument("--out-dir", type=str, required=True, default="data/manifests", help="folder to save cleaned tsv files")

    # train 
    args.add_argument("--config", type=str, required=True) 
    args.add_argument("--train-manifest", type=str, default=None) 
    args.add_argument("--val-manifest", type=str, default=None) 
    args.add_argument("--batch-size", type=int, default=None) 
    args.add_argument("--output-dir", type=str, default=None) 
    args.add_argument("--img-root", type=str, default=None) 
    args.add_argument("--max-train-samples", type=int, default=None) 
    args.add_argument("--max-val-samples", type=int, default=None) 
    args.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume training")

    # validation 
    args.add_argument("--checkpoint", type=str, required=True) 
    # args.add_argument("--checkpoint", type=str, required=True) 
    
    return args.parse_args()


def shard_path(img_dir: Path, id_: str) -> Path:
    """data/images/aw/awxhir.jpg"""
    return img_dir / id_[:2] / f"{id_}.jpg"


