import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from split import ROOT, load

SEED = 0
EPOCHS = 20
BATCH = 128


def jpeg(a, quality):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(buf))


def rescale(a):
    img = Image.fromarray(a).resize((112, 112), Image.BICUBIC).resize((224, 224), Image.BICUBIC)
    return jpeg(np.asarray(img), 90)


VARIANTS = {"base": None, "jpeg60": lambda a: jpeg(a, 60), "resize": rescale}


def batches(images, variant, size=256):
    f = VARIANTS[variant]
    with ThreadPoolExecutor(12) as pool:
        for i in range(0, len(images), size):
            x = images[i:i + size]
            x = np.stack(list(pool.map(f, x))) if f else np.array(x)
            yield torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 255


def clip_features(images, variant):
    weights = hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                              "open_clip_model.safetensors", local_files_only=True)
    model = open_clip.create_model("ViT-B-32", pretrained=weights).cuda().eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).cuda().view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).cuda().view(1, 3, 1, 1)
    out = []
    with torch.no_grad(), torch.autocast("cuda"):
        for x in batches(images, variant):
            out.append(model.encode_image((x - mean) / std, normalize=True).float().cpu())
    return torch.cat(out).numpy()


def spectrum_features(images, variant):
    out = []
    for x in batches(images, variant):
        g = x.mean(1, keepdim=True)
        g = g - F.avg_pool2d(g, 3, 1, 1, count_include_pad=False)
        mag = torch.log1p(torch.fft.rfft2(g).abs())
        out.append(F.adaptive_avg_pool2d(mag, (32, 32)).flatten(1).cpu())
    return torch.cat(out).numpy()


def augment(x):
    n = len(x)
    flip = torch.rand(n, device=x.device) < 0.5
    x[flip] = x[flip].flip(-1)
    scale = 0.8 + 0.2 * torch.rand(n, device=x.device)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = scale
    theta[:, :, 2] = (1 - scale)[:, None] * (2 * torch.rand(n, 2, device=x.device) - 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def train_resnet(images, idx, y):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = torchvision.models.resnet18(num_classes=1).cuda()
    steps = len(idx) // BATCH
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps * EPOCHS)
    data = torch.from_numpy(np.array(images[np.sort(idx)]))
    target = torch.from_numpy(y[np.sort(idx)].astype(np.float32))
    weight = (target == 0).sum() / (target == 1).sum()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(idx))
        total = 0
        for s in range(steps):
            b = torch.from_numpy(order[s * BATCH:(s + 1) * BATCH])
            x = augment(data[b].cuda().permute(0, 3, 1, 2).float() / 255)
            with torch.autocast("cuda"):
                logit = model((x - 0.5) / 0.25).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(logit, target[b].cuda(), pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print("epoch", epoch + 1, "loss", round(total / steps, 4), flush=True)
    return model.eval()


def main():
    d = load()
    images = np.load(ROOT / "Data" / "images224.npy", mmap_mode="r")
    idx, y = d["train"], d["fake"]
    scores = {}
    model = train_resnet(images, idx, y)
    for v in VARIANTS:
        with torch.no_grad(), torch.autocast("cuda"):
            scores["resnet_" + v] = np.concatenate(
                [model((x - 0.5) / 0.25).squeeze(1).float().cpu().numpy() for x in batches(images, v)])
    print("resnet done", flush=True)
    for name, extract, c in (("clip", clip_features, 10.0), ("spectrum", spectrum_features, 0.01)):
        base = extract(images, "base")
        scaler = StandardScaler().fit(base[idx]) if name == "spectrum" else None
        for v in VARIANTS:
            x = base if v == "base" else extract(images, v)
            x = scaler.transform(x) if scaler else x
            if v == "base":
                clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(x[idx], y[idx])
            scores[f"{name}_{v}"] = clf.decision_function(x)
        print(name, "done", flush=True)
    np.savez_compressed(ROOT / "Results" / "scores.npz", **scores)


if __name__ == "__main__":
    main()
