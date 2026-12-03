from multi_modal_misinformation.utils import get_args 
import pandas as pd 
from sklearn.model_selection import StratifiedShuffleSplit 
from multi_modal_misinformation.configs import get_config 
from pathlib import Path 
args = get_args() 
configs = get_config() 


def log(msg):
    print(msg, flush=True) 

def existing_image_ids(img_dir: Path) -> set:
    """Quét các shard một lần, trả về tập id có ảnh trên đĩa."""
    ids = set()
    for shard in img_dir.iterdir():
        if shard.is_dir():
            ids.update(p.stem for p in shard.glob("*.jpg"))
    return ids

def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype={"id": str, "linked_submission_id": str,
                                            "image_url": str})
    if "linked_submission_id" not in df.columns:
        df["linked_submission_id"] = pd.NA
    return df

def basic_clean(df: pd.DataFrame, name: str, have_img: set, img_dir: Path) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates("id") 
    log(f"[{name}] start {n0:,} -> drop duplicate ids: {len(df):,}")

    # clean_title: NaN / empty after strip
    df["clean_title"] = df["clean_title"].astype("string").str.strip()
    df["title"] = df["title"].astype("string").str.strip()
    df["title"] = df["title"].fillna(df["clean_title"])
    n = len(df)
    df = df[df["clean_title"].notna() & (df["clean_title"] != "")]
    log(f"[{name}] drop clean_title empty/NaN: -{n - len(df):,}")
 
    # nhãn thiếu
    n = len(df)
    df = df.dropna(subset=configs["LABELS"])
    log(f"[{name}] drop missing labels: -{n - len(df):,}")
 
    # ảnh phải tồn tại thực sự
    n = len(df)
    df = df[df["id"].isin(have_img)].copy()
    log(f"[{name}] drop images not on disk: -{n - len(df):,}")
 
    df["image_path"] = df["id"].map(lambda i: str(img_dir / i[:2] / f"{i}.jpg"))
    for c in configs["LABELS"]:
        df[c] = df[c].astype(int)
    # nhóm leakage: bài cùng linked_submission_id (psbattle ↔ bài gốc) là 1 nhóm
    df["_group"] = df["linked_submission_id"].fillna(df["id"])
    return df

def remove_leakage(train, val, test):
    """Prioritize keeping test > val > train; overlapping parts are removed from the lower priority sets."""
    def drop(df, ref_list, name, ref_name):
        before = len(df)
        mask = pd.Series(False, index=df.index)
        for ref in ref_list:
            ids = set(ref["id"]) | set(ref["_group"])
            urls = set(ref["image_url"].dropna())
            mask |= df["id"].isin(ids)                     # trùng id
            mask |= df["_group"].isin(ids | set(ref["_group"]))  # trùng linked_submission_id
            mask |= df["image_url"].isin(urls)             # trùng image_url
        df = df[~mask]
        log(f"[leakage] {name}: loại {before - len(df):,} dòng trùng với {ref_name}")
        return df
 
    val = drop(val, [test], "val", "test")
    train = drop(train, [val, test], "train", "val+test")
    return train, val, test

def make_dev_subset(df, n, label_col, seed):
    if len(df) <= n:
        return df
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(sss.split(df, df[label_col]))
    return df.iloc[idx]

def main(a):
    raw, img_dir, out = Path(a.raw_dir), Path(a.img_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
 
    log("Load images on disk ...")
    have_img = existing_image_ids(img_dir)
    log(f"Found {len(have_img):,} images")
 
    dfs = {k: basic_clean(load_split(raw / f), k, have_img, img_dir)
           for k, f in configs["SPLITS"].items()}
    train, val, test = remove_leakage(dfs["train"], dfs["val"], dfs["test"])
 
    # Kiểm tra lần cuối: không còn giao nhau
    for (an, a_), (bn, b_) in [(("train", train), ("val", val)),
                               (("train", train), ("test", test)),
                               (("val", val), ("test", test))]:
        assert not (set(a_["id"]) & set(b_["id"])), f"id overlap {an}/{bn}"
        assert not (set(a_["_group"]) & set(b_["_group"])), f"group overlap {an}/{bn}"
        assert not (set(a_["image_url"].dropna()) & set(b_["image_url"].dropna())), \
            f"url overlap {an}/{bn}"
    log("✔ No more overlap id / linked_submission_id / image_url between train-val-test")
 
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df[configs["OUT_COLS"]].reset_index(drop=True).to_parquet(out / f"{name}_clean.parquet", index=False)
        log(f"{name}_clean.parquet: {len(df):,} dòng | 6-way: "
            f"{df['6_way_label'].value_counts(normalize=True).sort_index().round(3).to_dict()}")
 
    # # Dev subset phân tầng theo 6_way_label
    # make_dev_subset(train, a.dev_train, "6_way_label", a.seed)[configs["OUT_COLS"]] \
    #     .reset_index(drop=True).to_parquet(out / "train_50k.parquet", index=False)
    # make_dev_subset(val, a.dev_val, "6_way_label", a.seed)[configs["OUT_COLS"]] \
    #     .reset_index(drop=True).to_parquet(out / "val_5k.parquet", index=False)
    # log(f"Dev subset: train_50k.parquet, val_5k.parquet -> {out}")
if __name__ == "__main__":
    main(args) 




















