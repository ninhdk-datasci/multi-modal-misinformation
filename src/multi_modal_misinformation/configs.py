import aiohttp
from PIL import Image 
"""
Cau hinh download_images 
"""

def get_config(): 
    config = {
        "CONCURRENCY":50,           # Semaphore(50): số request mạng đồng thời
        "N_WORKERS":100,            # worker > semaphore để phần xử lý ảnh (CPU) chồng lấp với mạng
        "TIMEOUT":aiohttp.ClientTimeout(total=10),
        "RETRIES":2,               # retry tối đa 2 lần
        "MAX_SIDE":512,
        "JPEG_QUALITY":90,
        "MAX_BYTES":30 *1024 * 1024,
        "MIN_SIDE":32,

        "HEADERS": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
        "PERMANENT_PREFIXES": ("http_403", "http_404", "http_410", "http_401",
                            "removed", "bad_image"),

        "Image.MAX_IMAGE_PIXELS": 100_000_000, # Disable DecompressionBombError

        "SPLIT_FILES": [
            "multimodal_train.tsv", 
            "multimodal_validate.tsv", 
            "multimodal_test_public.tsv"
        ], 
        "SPLITS": {
            "train": "multimodal_train.tsv",
            "val": "multimodal_validate.tsv",
            "test": "multimodal_test_public.tsv"
        }, 
        "OUT_COLS": ["id", "title", "clean_title", "image_path", "2_way_label", "3_way_label", "6_way_label", "subreddit"], 
        "LABELS": ["2_way_label", "3_way_label", "6_way_label"]
    }
    return config 




















