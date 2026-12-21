import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
COLS = ["model_name", "architecture", "subset", "label"]
Image.MAX_IMAGE_PIXELS = None


def crop(data):
    # same crop, size and JPEG step for real and generated images
    img = Image.open(io.BytesIO(data)).convert("RGB")
    s = min(img.size)
    x, y = (img.width - s) // 2, (img.height - s) // 2
    img = img.crop((x, y, x + s, y + s)).resize((224, 224), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return np.asarray(Image.open(buf), np.uint8)


def main():
    files = sorted((ROOT / "Data" / "data").glob("*.parquet"))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    out = np.lib.format.open_memmap(ROOT / "Data" / "images224.npy", "w+", np.uint8, (n, 224, 224, 3))
    meta = {k: [] for k in COLS}
    i = 0
    for f in files:
        with ThreadPoolExecutor(12) as pool:
            for batch in pq.ParquetFile(f).iter_batches(256, columns=COLS + ["image_data"]):
                d = batch.to_pydict()
                out[i:i + len(d["label"])] = np.stack(list(pool.map(crop, d["image_data"])))
                i += len(d["label"])
                for k in COLS:
                    meta[k] += [str(v) for v in d[k]]
        print(f.name, i, flush=True)
    out.flush()
    np.savez_compressed(ROOT / "Data" / "meta.npz", **{k: np.array(v) for k, v in meta.items()})


if __name__ == "__main__":
    main()
