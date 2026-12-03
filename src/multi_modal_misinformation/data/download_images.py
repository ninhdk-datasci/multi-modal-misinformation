import argparse 
import asyncio
import os 
import aiohttp
import io 
import random 
from PIL import Image
import pandas as pd 
from tqdm.asyncio import tqdm
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path 
from multi_modal_misinformation.configs import get_config
from multi_modal_misinformation.utils import shard_path, get_args
import csv

config = get_config() 
args = get_args() 

def process_image(data: bytes, dst: Path) -> None: 
    with Image.open(io.BytesIO(data)) as img: 
        img.load()  # decode toàn bộ -> phát hiện ảnh bị cắt/hỏng
        if img.width < config["MIN_SIDE"] or img.height < config["MIN_SIDE"]:
            raise ValueError("image too small")
        # RGBA / LA / P(có transparency): dán lên nền trắng thay vì nền đen
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.split()[-1])
        else:
            rgb = img.convert("RGB")  # xử lý P, L, CMYK, I;16...
 
    rgb.thumbnail((config["MAX_SIDE"], config["MAX_SIDE"]), Image.Resampling.LANCZOS)  # giữ tỷ lệ, không upscale
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    rgb.save(tmp, format="JPEG", quality=config["JPEG_QUALITY"], optimize=True)
    tmp.replace(dst)



async def fetch(session:aiohttp.ClientSession, sem: asyncio.Semaphore, url:str): 
    last = "unknown" 
    for attempt in range(config["RETRIES"] + 1): 
        delay = 2 ** attempt + random.random()  # backoff 
        try:
            async with sem:
                async with session.get(url, allow_redirects=True) as r:
                    final = str(r.url).lower()
                    if "imgur" in final and "removed" in final:
                        return None, "removed"          # imgur redirect về ảnh "removed.png"
                    if r.status in (401, 403, 404, 410):
                        return None, f"http_{r.status}"  # bỏ qua ngay, không retry
                    if r.status == 429 or r.status >= 500:
                        last = f"http_{r.status}"
                        ra = r.headers.get("Retry-After", "")
                        if ra.isdigit():
                            delay = max(delay, min(int(ra), 30))
                    elif r.status == 200:
                        if r.content_length and r.content_length > config["MAX_BYTES"]:
                            return None, "bad_image_too_large"
                        return await r.read(), "ok"
                    else:
                        return None, f"http_{r.status}"
        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            last = type(e).__name__
        if attempt < config["RETRIES"]:
            await asyncio.sleep(delay)  # sleep NGOÀI semaphore để không chiếm slot
    return None, f"failed_{last}"

async def worker(q, session, sem, pool, img_dir, log_writer, log_f, pbar, stats):
    loop = asyncio.get_running_loop() # get the current event loop 
    while True:
        item = await q.get() 
        if item is None:
            q.task_done()
            return
        id_, url = item
        dst = shard_path(img_dir, id_)
        data, status = await fetch(session, sem, url)
        if data is not None:
            try:
                await loop.run_in_executor(pool, process_image, data, dst)
            except Exception:
                status = "bad_image"
        stats[status.split("_")[0] if status.startswith("failed") else status] = \
            stats.get(status.split("_")[0] if status.startswith("failed") else status, 0) + 1
        if status != "ok":
            log_writer.writerow([id_, status, url])
            log_f.flush()
        pbar.update(1)
        q.task_done() 

def load_targets(raw_dir: Path) -> pd.DataFrame:
    dfs = []
    for name in config["SPLIT_FILES"]:
        p = raw_dir / name
        if not p.exists():
            print(f"[WARN] không thấy {p}")
            continue
        df = pd.read_csv(p, sep="\t", usecols=["id", "image_url", "hasImage"], dtype=str)
        dfs.append(df)
    if not dfs:
        raise SystemExit("Không tìm thấy file TSV nào trong --raw-dir")
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["hasImage"].str.lower() == "true"]
    df = df.dropna(subset=["id", "image_url"])
    df = df[df["image_url"].str.startswith("http")]
    return df.drop_duplicates("id")[["id", "image_url"]].reset_index(drop=True)

def load_permanent_failures(log_path: Path) -> set:
    if not log_path.exists():
        return set()
    out = set()
    with open(log_path, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].startswith(config["PERMANENT_PREFIXES"]):
                out.add(row[0])
    return out

async def run(args):
    raw_dir, img_dir = Path(args.raw_dir), Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    log_path = img_dir.parent / "download_status.csv"
 
    df = load_targets(raw_dir)
    print(f"Total images: {len(df):,}")
 
    skip = load_permanent_failures(log_path)
    todo = [
        (i, u) for i, u in zip(df["id"], df["image_url"])
        if i not in skip and not shard_path(img_dir, i).exists()
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(f"Need to download: {len(todo):,} (already have/failed permanently: {len(df) - len(todo):,})")
    if not todo:
        return
 
    q: asyncio.Queue = asyncio.Queue()
    for it in todo:
        q.put_nowait(it)
    for _ in range(config["N_WORKERS"]):
        q.put_nowait(None)
 
    sem = asyncio.Semaphore(config["CONCURRENCY"])
    connector = aiohttp.TCPConnector(limit=config["CONCURRENCY"] * 2, ttl_dns_cache=300)
    stats: dict = {}
    pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
 
    with open(log_path, "a", newline="") as log_f:
        log_writer = csv.writer(log_f)
        async with aiohttp.ClientSession(headers=config["HEADERS"], timeout=config["TIMEOUT"],
                                         connector=connector) as session:
            with tqdm(total=len(todo), unit="img") as pbar:
                tasks = [
                    asyncio.create_task(worker(q, session, sem, pool, img_dir,
                                               log_writer, log_f, pbar, stats))
                    for _ in range(config["N_WORKERS"])
                ]
                await asyncio.gather(*tasks)
    pool.shutdown()
    print("Results:", dict(sorted(stats.items(), key=lambda x: -x[1])))
    print(f"Detail errors: {log_path}")


if __name__ == "__main__":
    asyncio.run(run(args))