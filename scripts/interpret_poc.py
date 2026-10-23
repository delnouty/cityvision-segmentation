"""
scripts/interpret_poc.py
========================

Global and local feature importance of the proof of concept: EoMT-B (new model)
vs ResNet50-UNet (baseline), on the Cityscapes val images (512x1024, 9 classes).

For segmentation the "features" are pixels, so importance is measured on image
properties (global) and on image regions (local).

Global — perturbation importance (analogue of permutation importance)
---------------------------------------------------------------------
One group of features is removed on every val image, and the per-class IoU
drop is measured, for both models:

- colour     image converted to grayscale
- texture    Gaussian blur (fine details removed)
- context    everything outside the ground-truth pixels of class c is replaced
             by the mean colour; IoU of class c, on the images containing c

Paired bootstrap over images gives a 95% CI of each drop. Perturbed images are
out of the training distribution: part of any drop is that shift, for both
models alike.

Local — on a few images, one object each (person, traffic sign, bicycle)
-----------------------------------------------------------------------
- EoMT query attention: the query that produces the object's mask, and its
  self-attention to the image patches in the last block (where it "looks")
- occlusion sensitivity, both models: a mean-colour square slides over the
  image; importance = drop of the object's class score when that square is hidden

Outputs (``results/`` is gitignored)
------------------------------------
- ``results/poc_interpretability.md``    tables, also printed to the console
- ``results/poc_interpretability.json``  every number
- ``results/interp_global.png``          per-class IoU drop, 3 perturbations
- ``results/interp_local.png``           one row per object

Usage
-----
    python scripts/interpret_poc.py
    python scripts/interpret_poc.py --limit 20 --bootstrap 100   # quick check
    python scripts/interpret_poc.py --skip-global                 # figures only
"""

import argparse
import datetime
import json
import math
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms.functional as TF  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import ndimage  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import training_mask2former  # noqa: E402
from dataloader import CityscapesDataset, get_cityscapes_pairs  # noqa: E402
from evaluate_poc import (  # noqa: E402
    IMG_ROOT,
    IMG_SIZE,
    MASK_ROOT,
    _autocast,
    _ci,
    _load_eomt,
    _load_resnet50,
    confusion,
)

from cityvision.constants import CLASS_NAMES, NUM_CLASSES, PALETTE  # noqa: E402
from cityvision.models import remap_mask  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# French labels: the figures go into the note méthodologique
CLASS_FR = [
    "fond",
    "route",
    "bâtiment",
    "végétation",
    "ciel",
    "personne",
    "voiture",
    "panneau",
    "vélo",
]
PERTURBATIONS = ["colour", "texture", "context"]
PERT_FR = {
    "colour": "Sans couleur (niveaux de gris)",
    "texture": "Sans détails (flou gaussien)",
    "context": "Sans contexte (objet seul)",
}
# Same series colours as the presentation: baseline blue, EoMT green
COLOURS = {"ResNet50-UNet": "#2A78D6", "EoMT-B": "#1BAF7A"}
INK, MUTED, GRID = "#15202E", "#4A5568", "#D5DAE0"


# ============================================================
# 1. MODELS: class scores (B, K, H, W) that sum to 1 over classes
# ============================================================


def _scores_resnet50(model, imgs):
    return model(imgs).float().softmax(dim=1)


def _scores_eomt(model, imgs):
    s = training_mask2former.semantic_logits(model(pixel_values=imgs), imgs.shape[-2:])
    return s / s.sum(dim=1, keepdim=True).clamp_min(1e-6)


# name -> (CLI option, default checkpoint, loader, scores, bf16)
MODELS = {
    "ResNet50-UNet": (
        "baseline",
        "backend/model/resnet50_best.pth",
        _load_resnet50,
        _scores_resnet50,
        False,
    ),
    "EoMT-B": (
        "eomt",
        "model_backups/eomt_base_best.pth",
        _load_eomt,
        _scores_eomt,
        True,
    ),
}


# ============================================================
# 2. PERTURBATIONS (on normalised tensors, done in pixel space)
# ============================================================


def _to_pixels(x):
    return x * STD.to(x.device) + MEAN.to(x.device)


def _to_model(p):
    return (p - MEAN.to(p.device)) / STD.to(p.device)


def grayscale(x):
    p = _to_pixels(x)
    y = 0.299 * p[:, 0:1] + 0.587 * p[:, 1:2] + 0.114 * p[:, 2:3]
    return _to_model(y.expand(-1, 3, -1, -1))


def blur(x, sigma):
    k = 2 * math.ceil(3 * sigma) + 1
    return _to_model(TF.gaussian_blur(_to_pixels(x), kernel_size=k, sigma=sigma))


def keep_only(x, keep):
    """Pixels outside ``keep`` (B, H, W) become the mean colour (0 once normalised)."""
    return x * keep[:, None].to(x.dtype)


# ============================================================
# 3. GLOBAL IMPORTANCE
# ============================================================


def _class_stats(conf):
    """(K, K) confusion -> (K, 3) TP, FP, FN."""
    tp = np.diag(conf)
    return np.stack([tp, conf.sum(axis=0) - tp, conf.sum(axis=1) - tp], axis=1)


def _iou(stats):
    """(..., K, 3) summed stats -> (K,) IoU."""
    tp, fp, fn = stats[..., 0], stats[..., 1], stats[..., 2]
    denom = tp + fp + fn
    return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)


def global_stats(model, score_fn, bf16, loader, device, sigma, desc):
    """
    Per-image (n, K, 3) TP/FP/FN, clean and perturbed. For ``context``, only
    class c is scored, on the images that contain c (others stay 0); its clean
    reference is the clean stats restricted to the same images.
    """
    out = {k: [] for k in ("clean", "colour", "texture", "context", "context_ref")}
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc=desc, unit="batch"):
            imgs, masks = imgs.to(device), remap_mask(masks).to(device)
            b = len(imgs)
            preds = {}
            with _autocast(device, bf16):
                preds["clean"] = score_fn(model, imgs).argmax(dim=1)
                preds["colour"] = score_fn(model, grayscale(imgs)).argmax(dim=1)
                preds["texture"] = score_fn(model, blur(imgs, sigma)).argmax(dim=1)
            for key, p in preds.items():
                for i in range(b):
                    out[key].append(_class_stats(confusion(p[i], masks[i])))

            ctx = np.zeros((b, NUM_CLASSES, 3), dtype=np.int64)
            ref = np.zeros((b, NUM_CLASSES, 3), dtype=np.int64)
            clean_now = out["clean"][-b:]
            for c in range(NUM_CLASSES):
                present = (masks == c).flatten(1).any(dim=1)
                idx = present.nonzero().flatten()
                if len(idx) == 0:
                    continue
                gt = masks[idx] == c
                with _autocast(device, bf16):
                    p = score_fn(model, keep_only(imgs[idx], gt)).argmax(dim=1) == c
                tp = (p & gt).flatten(1).sum(1)
                fp = (p & ~gt).flatten(1).sum(1)
                fn = (~p & gt).flatten(1).sum(1)
                for j, i in enumerate(idx.tolist()):
                    ctx[i, c] = [tp[j].item(), fp[j].item(), fn[j].item()]
                    ref[i, c] = clean_now[i][c]
            out["context"].extend(ctx)
            out["context_ref"].extend(ref)
    return {k: np.stack(v) for k, v in out.items()}


def drops(stats, n_resamples, seed):
    """IoU drop (clean - perturbed) per class and its mean, with bootstrap CIs."""
    rng = np.random.default_rng(seed)
    res = {}
    for pert in PERTURBATIONS:
        ref_key = "context_ref" if pert == "context" else "clean"
        a, b = stats[ref_key], stats[pert]
        d = _iou(a.sum(0)) - _iou(b.sum(0))
        n = len(a)
        boot = np.empty((n_resamples, NUM_CLASSES))
        for r in range(n_resamples):
            idx = rng.integers(0, n, n)
            boot[r] = _iou(a[idx].sum(0)) - _iou(b[idx].sum(0))
        res[pert] = {
            "iou_ref": dict(zip(CLASS_NAMES, map(float, _iou(a.sum(0))))),
            "iou_perturbed": dict(zip(CLASS_NAMES, map(float, _iou(b.sum(0))))),
            "drop": dict(zip(CLASS_NAMES, map(float, d))),
            "ci_drop": {c: _ci(boot[:, k]) for k, c in enumerate(CLASS_NAMES)},
            "mean_drop": float(np.nanmean(d)),
            "ci_mean_drop": _ci(np.nanmean(boot, axis=1)),
        }
    return res


# ============================================================
# 4. LOCAL IMPORTANCE
# ============================================================


def pick_objects(dataset, targets, min_px, max_px):
    """
    First val image (in order) whose largest connected component of each target
    class has an area in [min_px, max_px] -> list of (image index, class, region).
    """
    found = []
    for c in targets:
        search = tqdm(range(len(dataset)), desc=f"search {CLASS_NAMES[c]}", unit="img")
        for i in search:
            mask = remap_mask(dataset[i][1][None])[0].numpy()
            lab, n = ndimage.label(mask == c)
            if n == 0:
                continue
            areas = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
            k = int(np.argmax(areas))
            if min_px <= areas[k] <= max_px:
                found.append((i, c, lab == k + 1))
                break
    return found


def occlusion_map(
    model, score_fn, bf16, img, c, region, device, patch, stride, batch, desc
):
    """Drop of the mean class-c score over ``region`` when each square is hidden."""
    h, w = img.shape[-2:]
    reg = torch.from_numpy(region).to(device)
    ys = list(range(0, h - patch + 1, stride))
    xs = list(range(0, w - patch + 1, stride))
    boxes = [(y, x) for y in ys for x in xs]
    with torch.no_grad(), _autocast(device, bf16):
        base = score_fn(model, img[None])[0, c][reg].mean().item()
        drop = np.zeros(len(boxes))
        for s in tqdm(range(0, len(boxes), batch), desc=desc, unit="batch"):
            chunk = boxes[s : s + batch]
            x = img[None].repeat(len(chunk), 1, 1, 1)
            for j, (y0, x0) in enumerate(chunk):
                x[j, :, y0 : y0 + patch, x0 : x0 + patch] = 0
            sc = score_fn(model, x)[:, c][:, reg].mean(dim=1)
            drop[s : s + len(chunk)] = base - sc.float().cpu().numpy()
    heat = np.zeros((h, w))
    count = np.zeros((h, w))
    for (y0, x0), d in zip(boxes, drop):
        heat[y0 : y0 + patch, x0 : x0 + patch] += d
        count[y0 : y0 + patch, x0 : x0 + patch] += 1
    return base, heat / np.maximum(count, 1)


def query_attention(model, img, c, region, device):
    """
    EoMT: the query that contributes most to class c on ``region``, and its
    attention to the image patches in the last block (heads averaged).
    """
    captured = {}
    attn_module = model.layers[-1].attention
    handle = attn_module.register_forward_hook(
        lambda _m, _inp, out: captured.__setitem__("w", out[1])
    )
    prev = model.config._attn_implementation
    model.config._attn_implementation = "eager"  # sdpa returns no weights
    try:
        with torch.no_grad():
            outputs = model(pixel_values=img[None])
    finally:
        handle.remove()
        model.config._attn_implementation = prev

    class_probs = outputs.class_queries_logits.float().softmax(-1)[0, :, :-1]
    mask_probs = F.interpolate(
        outputs.masks_queries_logits.float().sigmoid(),
        size=img.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[0]
    reg = torch.from_numpy(region).to(device)
    contrib = class_probs[:, c] * mask_probs[:, reg].mean(dim=1)
    q = int(contrib.argmax())

    nq = model.config.num_queries
    start = nq + model.embeddings.num_prefix_tokens
    gh, gw = model.grid_size
    att = captured["w"][0, :, q, start:].float().mean(0).reshape(gh, gw)
    att = att / att.sum()
    att_full = F.interpolate(att[None, None], size=img.shape[-2:], mode="bilinear")[
        0, 0
    ]
    return {
        "query": q,
        "query_class_prob": float(class_probs[q, c]),
        "share_contribution": float(contrib[q] / contrib.sum()),
        "map": att_full.cpu().numpy(),
        "grid": att.cpu().numpy(),
    }


def mass_inside(heat, region, positive=True):
    """Share of the (positive) importance mass that falls inside ``region``."""
    h = np.clip(heat, 0, None) if positive else heat
    total = h.sum()
    return float(h[region].sum() / total) if total > 0 else float("nan")


# ============================================================
# 5. FIGURES
# ============================================================


def _fr(x, fmt):
    return format(x, fmt).replace(".", ",")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _fr(round(v, 3), "g")))


def figure_global(res, path):
    names = [n for n in MODELS if n in res]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    y = np.arange(NUM_CLASSES)
    h = 0.36
    for ax, pert in zip(axes, PERTURBATIONS):
        for k, name in enumerate(names):
            r = res[name][pert]
            d = np.array([r["drop"][c] for c in CLASS_NAMES])
            lo = np.array([r["ci_drop"][c][0] for c in CLASS_NAMES])
            hi = np.array([r["ci_drop"][c][1] for c in CLASS_NAMES])
            pos = y + (k - 0.5) * h
            ax.barh(pos, d, height=h * 0.86, color=COLOURS[name], label=name, zorder=2)
            ax.errorbar(
                d,
                pos,
                xerr=[d - lo, hi - d],
                fmt="none",
                ecolor=INK,
                elinewidth=0.8,
                capsize=1.5,
                zorder=3,
            )
        means = "   ".join(
            f"{n.split('-')[0]} {_fr(res[n][pert]['mean_drop'], '+.3f')}" for n in names
        )
        ax.set_title(
            f"{PERT_FR[pert]}\nbaisse moyenne : {means}", fontsize=9, color=INK
        )
        ax.axvline(0, color=MUTED, linewidth=0.8)
        _style(ax)
    axes[0].set_yticks(y, CLASS_FR)
    axes[0].invert_yaxis()
    fig.supxlabel(
        "Baisse d'IoU (IoU d'origine − IoU perturbée), IC 95 %", fontsize=9, color=MUTED
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


_HEAT = LinearSegmentedColormap.from_list("heat", ["#FFFFFF00", "#EB6834"])


def _overlay(ax, rgb, heat, region, title, vmax=None):
    gray = rgb.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.75 + 0.25
    ax.imshow(gray)
    hmax = np.nanmax(heat) if vmax is None else vmax
    if hmax > 0:
        ax.imshow(np.clip(heat, 0, None) / hmax, cmap=_HEAT, vmin=0, vmax=1, alpha=0.9)
    ax.contour(region, levels=[0.5], colors=[INK], linewidths=0.8)
    ax.set_title(title, fontsize=8, color=INK)
    ax.axis("off")


def figure_local(cases, path):
    cols = [
        "Image (objet entouré)",
        "Prédiction EoMT",
        "Attention de la requête EoMT",
        "Occlusion — EoMT",
        "Occlusion — baseline",
    ]
    fig, axes = plt.subplots(len(cases), 5, figsize=(15, 2.1 * len(cases) + 0.4))
    axes = np.atleast_2d(axes)
    for r, case in enumerate(cases):
        rgb, region = case["rgb"], case["region"]
        y0, y1, x0, x1 = case["crop"]
        crop = lambda a: a[y0:y1, x0:x1]  # noqa: E731
        ax = axes[r, 0]
        ax.imshow(crop(rgb))
        ax.contour(crop(region), levels=[0.5], colors=["#EB6834"], linewidths=1.2)
        ax.set_title(f"{cols[0]} — {CLASS_FR[case['class']]}", fontsize=8, color=INK)
        ax.axis("off")
        ax = axes[r, 1]
        ax.imshow(crop(PALETTE[case["pred"]]))
        ax.contour(crop(region), levels=[0.5], colors=["#FFFFFF"], linewidths=0.8)
        ax.set_title(cols[1], fontsize=8, color=INK)
        ax.axis("off")
        share = region.mean()
        _overlay(
            axes[r, 2],
            crop(rgb),
            crop(case["attention"]),
            crop(region),
            f"{cols[2]}\n{case['att_inside']:.0%} dans l'objet "
            f"(×{case['att_inside'] / share:.0f} vs uniforme)".replace("%", " %"),
        )
        vmax = max(np.nanmax(case["occ_eomt"]), np.nanmax(case["occ_base"]))
        for col, key in ((3, "eomt"), (4, "base")):
            _overlay(
                axes[r, col],
                crop(rgb),
                crop(case[f"occ_{key}"]),
                crop(region),
                f"{cols[col]}\nbaisse max {_fr(np.nanmax(case[f'occ_{key}']), '.2f')}, "
                f"{case[f'occ_inside_{key}']:.0%} dans l'objet".replace("%", " %"),
                vmax=vmax,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _crop_box(region, h, w, half_w=256):
    """A 256x512 window centred on the object (whole height kept if smaller)."""
    ys, xs = np.nonzero(region)
    cy, cx = int(ys.mean()), int(xs.mean())
    half_h = half_w // 2
    y0 = min(max(cy - half_h, 0), h - 2 * half_h)
    x0 = min(max(cx - half_w, 0), w - 2 * half_w)
    return y0, y0 + 2 * half_h, x0, x0 + 2 * half_w


# ============================================================
# 6. REPORT
# ============================================================


def _fmt(d, ci):
    return f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def markdown_report(res):
    lines = [
        "# PoC interpretability — Cityscapes val",
        "",
        f"{res['n_images']} images, {IMG_SIZE[0]}x{IMG_SIZE[1]}; generated "
        f"{res['generated']} on {res['device']}. Blur sigma {res['blur_sigma']} px; "
        f"bootstrap {res['bootstrap']} resamples.",
    ]
    names = list(res["global"])
    for pert in PERTURBATIONS:
        lines += [
            "",
            f"## Global — {pert}: IoU drop (clean − perturbed) [95% CI]",
            "",
            "| Class | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for cls in CLASS_NAMES:
            lines.append(
                f"| {cls} | "
                + " | ".join(
                    _fmt(
                        res["global"][n][pert]["drop"][cls],
                        res["global"][n][pert]["ci_drop"][cls],
                    )
                    for n in names
                )
                + " |"
            )
        lines.append(
            "| **mean** | "
            + " | ".join(
                _fmt(
                    res["global"][n][pert]["mean_drop"],
                    res["global"][n][pert]["ci_mean_drop"],
                )
                for n in names
            )
            + " |"
        )
    if res["local"]:
        lines += [
            "",
            "## Local — share of importance inside the object",
            "",
            "| Image | Class | Area (px) | EoMT score | Baseline score | EoMT query "
            "(p class, share) | Attention in object | Occlusion in object EoMT | "
            "Occlusion in object baseline |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in res["local"]:
            lines.append(
                f"| {c['image']} | {c['class']} | {c['area_px']} | {c['score_eomt']:.3f} | "
                f"{c['score_baseline']:.3f} | {c['query']} ({c['query_class_prob']:.2f}, "
                f"{c['query_share']:.0%}) | {c['attention_inside']:.0%} | "
                f"{c['occlusion_inside_eomt']:.0%} | {c['occlusion_inside_baseline']:.0%} |"
            )
        lines += [
            "",
            "Object area share of the image is given for reference: a uniform map would "
            "put that share of its mass inside the object.",
            "",
            "| Image | Class | Object share of image |",
            "|---|---|---|",
        ]
        for c in res["local"]:
            lines.append(f"| {c['image']} | {c['class']} | {c['area_share']:.1%} |")
    return "\n".join(lines) + "\n"


# ============================================================
# 7. MAIN
# ============================================================


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name, (opt, default, *_rest) in MODELS.items():
        p.add_argument(f"--{opt}", default=default, help=f"{name} checkpoint")
    p.add_argument(
        "--blur-sigma", type=float, default=4.0, help="Gaussian blur sigma (px)"
    )
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="first N val images; 0 = all")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--patch", type=int, default=32, help="occlusion square (px)")
    p.add_argument("--stride", type=int, default=16, help="occlusion stride (px)")
    p.add_argument("--occlusion-batch", type=int, default=8)
    p.add_argument("--skip-global", action="store_true")
    p.add_argument("--skip-local", action="store_true")
    p.add_argument("--out-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    sys.stdout.reconfigure(errors="replace")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print("Device:", gpu)

    pairs = get_cityscapes_pairs(IMG_ROOT, MASK_ROOT, split="val")
    if args.limit:
        pairs = pairs[: args.limit]
    dataset = CityscapesDataset(pairs, img_size=IMG_SIZE)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    results = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": gpu,
        "n_images": len(pairs),
        "blur_sigma": args.blur_sigma,
        "bootstrap": args.bootstrap,
        "occlusion": {"patch": args.patch, "stride": args.stride},
        "global": {},
        "local": [],
    }

    cases = []
    if not args.skip_local:
        # Person, traffic sign, bicycle: the small classes the PoC is about
        targets = [CLASS_NAMES.index(c) for c in ("person", "traffic_sign", "bicycle")]
        cases = [
            {"index": i, "class": c, "region": reg}
            for i, c, reg in pick_objects(dataset, targets, min_px=1500, max_px=25000)
        ]
        print("Local objects:", [(c["index"], CLASS_NAMES[c["class"]]) for c in cases])

    for name, (opt, _default, load, score_fn, bf16) in MODELS.items():
        path = os.path.join(ROOT, getattr(args, opt))
        if not os.path.exists(path):
            sys.exit(f"{name}: checkpoint not found at {path}")
        print(f"\n=== {name} ({os.path.relpath(path, ROOT)}) ===")
        model = load(path).to(device).eval()

        if not args.skip_global:
            t0 = time.perf_counter()
            stats = global_stats(
                model,
                score_fn,
                bf16,
                loader,
                device,
                args.blur_sigma,
                desc=f"{name} global",
            )
            results["global"][name] = drops(stats, args.bootstrap, args.seed)
            print(
                "mean IoU drop  "
                + "  ".join(
                    f"{p} {results['global'][name][p]['mean_drop']:+.4f}"
                    for p in PERTURBATIONS
                )
                + f"  ({time.perf_counter() - t0:.0f} s)"
            )

        for case in cases:
            img = dataset[case["index"]][0].to(device)
            key = "eomt" if name == "EoMT-B" else "base"
            base, heat = occlusion_map(
                model,
                score_fn,
                bf16,
                img,
                case["class"],
                case["region"],
                device,
                args.patch,
                args.stride,
                args.occlusion_batch,
                desc=f"{name} occlusion {CLASS_NAMES[case['class']]}",
            )
            case[f"score_{key}"], case[f"occ_{key}"] = base, heat
            case[f"occ_inside_{key}"] = mass_inside(heat, case["region"])
            if name == "EoMT-B":
                att = query_attention(model, img, case["class"], case["region"], device)
                case["attention"] = att["map"]
                case["att_inside"] = mass_inside(att["map"], case["region"])
                case["att_info"] = att
                with torch.no_grad(), _autocast(device, bf16):
                    case["pred"] = (
                        score_fn(model, img[None]).argmax(dim=1)[0].cpu().numpy()
                    )
        model.to("cpu")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if results["global"]:
        figure_global(results["global"], os.path.join(out_dir, "interp_global.png"))

    if cases:
        h, w = IMG_SIZE
        for case in cases:
            img = dataset[case["index"]][0]
            case["rgb"] = _to_pixels(img[None])[0].permute(1, 2, 0).clamp(0, 1).numpy()
            case["crop"] = _crop_box(case["region"], h, w)
            info = case["att_info"]
            results["local"].append(
                {
                    "image": os.path.relpath(pairs[case["index"]][0], ROOT).replace(
                        "\\", "/"
                    ),
                    "class": CLASS_NAMES[case["class"]],
                    "area_px": int(case["region"].sum()),
                    "area_share": float(case["region"].mean()),
                    "score_eomt": case["score_eomt"],
                    "score_baseline": case["score_base"],
                    "query": info["query"],
                    "query_class_prob": info["query_class_prob"],
                    "query_share": info["share_contribution"],
                    "attention_inside": case["att_inside"],
                    "occlusion_inside_eomt": case["occ_inside_eomt"],
                    "occlusion_inside_baseline": case["occ_inside_base"],
                }
            )
        figure_local(cases, os.path.join(out_dir, "interp_local.png"))

    report = markdown_report(results)
    with open(
        os.path.join(out_dir, "poc_interpretability.md"), "w", encoding="utf-8"
    ) as f:
        f.write(report)
    with open(
        os.path.join(out_dir, "poc_interpretability.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2)
    print("\n" + report)
    print(
        f"Saved to {os.path.relpath(out_dir, ROOT)}/poc_interpretability.(md|json), "
        "interp_global.png, interp_local.png"
    )


if __name__ == "__main__":
    main()
