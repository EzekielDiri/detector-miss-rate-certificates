import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "OwensLab/CommunityForensics-Small"
LIMIT = 30e9

SHARDS = {
    "community": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55],
    "other_families": [67, 68, 72, 76, 77, 81, 87],
    "real": [96, 120, 130, 140, 157, 170],
}


def main():
    out = Path(__file__).resolve().parent.parent / "Data"
    sizes = {f.path: f.size for f in HfApi().list_repo_tree(REPO, "data", repo_type="dataset")}
    names = [f"data/HFCF_small_{i}.parquet" for group in SHARDS.values() for i in group]
    total = sum(sizes[n] for n in names)
    print(len(names), "files", round(total / 1e9, 2), "GB", flush=True)
    if total > LIMIT:
        sys.exit("over the size limit")
    for n in names:
        hf_hub_download(REPO, n, repo_type="dataset", local_dir=out)
        print("done", n, flush=True)


if __name__ == "__main__":
    main()
