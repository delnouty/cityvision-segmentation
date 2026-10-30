"""
scripts/build_note_figures.py
=============================

Figures of the note méthodologique (``doc/note_methodologique.tex``) that are
computed from files the project already saved — no GPU, no retraining.

Inputs
------
- ``mlflow.db``                        per-epoch train / val mIoU of the 3 runs
- ``results/poc_confusions.npz``       per-image confusion matrices (evaluate_poc.py)
- ``poc_app/data/eda_stats.json``      pixel share per class, train and val
- ``poc_app/data/samples/``            one val image and its mask
- ``doc/img_note/interp_local.png``    local-importance figure (interpret_poc.py),
                                       re-laid out in 3 columns so panels are larger

Outputs (``doc/img_note/``)
---------------------------
- ``curves.png``          val mIoU per epoch, and train − val gap
- ``confusions.png``      EoMT confusion matrix and its difference with the baseline
- ``dataset.png``         sample image + mask, class share train vs val
- ``masques_binaires_fr.png``  the sample's binary masks, one per class present
- ``interp_local_3col.png``
- ``presentation_poc/img/importance_slide.png``  mean IoU drop per removed group, for the slides

Usage
-----
    python scripts/build_note_figures.py
"""

import json
import os
import sqlite3
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from cityvision.constants import CLASS_NAMES, PALETTE  # noqa: E402

OUT = os.path.join(ROOT, "doc", "img_note")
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
# Same colours as the presentation and interpret_poc.py
COLOURS = {
    "ResNet50-UNet": "#2A78D6",
    "Mask2Former-SwinT": "#EB6834",
    "EoMT-B": "#1BAF7A",
}
INK, MUTED, GRID = "#15202E", "#4A5568", "#D5DAE0"
# Runs whose checkpoints are evaluated in results/poc_comparison.md
RUNS = {
    "ResNet50-UNet": "76552bcb25ac41b886ac913f347acc5a",
    "Mask2Former-SwinT": "b2ffc914cfbf4d23a11dd8cd5f323cd5",
    "EoMT-B": "9ced98f90c504db397334c173c8b1377",
}


def _fr(x, fmt):
    return format(x, fmt).replace(".", ",")


def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ============================================================
# 1. LEARNING CURVES
# ============================================================


def _metric(con, run, key):
    rows = con.execute(
        "select step, value from metrics where run_uuid=? and key=? order by step, timestamp",
        (run, key),
    ).fetchall()
    return np.array([v for _s, v in rows])


def figure_curves(path):
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'mlflow.db')}?mode=ro", uri=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.3))
    summary = {}
    for name, run in RUNS.items():
        val, train = _metric(con, run, "val_mIoU"), _metric(con, run, "train_mIoU")
        ep = np.arange(1, len(val) + 1)
        ax1.plot(
            ep,
            val,
            color=COLOURS[name],
            linewidth=2,
            marker="o",
            markersize=3,
            label=name,
        )
        ax2.plot(
            ep,
            train - val,
            color=COLOURS[name],
            linewidth=2,
            marker="o",
            markersize=3,
            label=name,
        )
        summary[name] = {
            "best": float(val.max()),
            "best_epoch": int(val.argmax() + 1),
            "last": float(val[-1]),
            "gap_last": float(train[-1] - val[-1]),
        }
    # EoMT mask annealing: epochs 4 to 16 (steps 2 976 - 11 904 of 14 880)
    for ax in (ax1, ax2):
        ax.axvspan(4, 16, color=COLOURS["EoMT-B"], alpha=0.08, linewidth=0)
    ax1.text(
        10, 0.8465, "retrait des masques (EoMT)", ha="center", fontsize=7.5, color=MUTED
    )
    ax1.set_ylim(0.77, 0.85)
    ax1.set_title("mIoU de validation par époque", fontsize=9.5, color=INK)
    ax2.set_title("Écart entraînement − validation (mIoU)", fontsize=9.5, color=INK)
    ax1.set_ylim(0.77, 0.85)
    for ax in (ax1, ax2):
        ax.set_xlabel("époque", fontsize=8.5, color=MUTED)
        ax.set_xticks([1, 4, 8, 12, 16, 20])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: _fr(round(v, 3), "g")))
        _style(ax)
    ax2.axhline(0, color=MUTED, linewidth=0.8)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return summary


# ============================================================
# 2. CONFUSION MATRICES
# ============================================================


def figure_confusions(path):
    z = np.load(os.path.join(ROOT, "results", "poc_confusions.npz"))
    base = z["ResNet50_UNet"].sum(0).astype(float)
    eomt = z["EoMT_B"].sum(0).astype(float)
    nb, ne = base / base.sum(1, keepdims=True), eomt / eomt.sum(1, keepdims=True)
    diff = ne - nb

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    seq = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#1BAF7A", "#0B5A3E"])
    div = LinearSegmentedColormap.from_list("div", ["#EB6834", "#F2F2F2", "#2A78D6"])
    panels = [
        (
            axes[0],
            ne * 100,
            seq,
            None,
            "EoMT : matrice de confusion (% de chaque classe réelle)",
        ),
        (
            axes[1],
            diff * 100,
            div,
            TwoSlopeNorm(0, -3, 3),
            "EoMT − baseline (points de %)",
        ),
    ]
    for ax, m, cmap, norm, title in panels:
        if norm is None:
            ax.imshow(m, cmap=cmap, vmin=0, vmax=100)
        else:
            ax.imshow(np.clip(m, -3, 3), cmap=cmap, norm=norm)
        for i in range(9):
            for j in range(9):
                v = m[i, j]
                if norm is None and v < 0.5:
                    continue
                if norm is not None and abs(v) < 0.3:
                    continue
                txt = (
                    _fr(v, ".0f")
                    if (norm is None and v >= 10)
                    else _fr(v, "+.1f" if norm else ".1f")
                )
                dark = norm is None and v > 55
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if dark else INK,
                )
        ax.set_xticks(
            range(9), CLASS_FR, rotation=45, ha="right", fontsize=7.5, color=MUTED
        )
        ax.set_yticks(range(9), CLASS_FR, fontsize=7.5, color=MUTED)
        ax.set_xlabel("classe prédite", fontsize=8, color=MUTED)
        ax.set_ylabel("classe réelle", fontsize=8, color=MUTED)
        ax.set_title(title, fontsize=9, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return {
        "eomt_bicycle_to_background": float(ne[8, 0]),
        "base_bicycle_to_background": float(nb[8, 0]),
        "eomt_sign_to_background": float(ne[7, 0]),
        "base_sign_to_background": float(nb[7, 0]),
        "eomt_person_to_background": float(ne[5, 0]),
        "base_person_to_background": float(nb[5, 0]),
        "eomt_background_to_background": float(ne[0, 0]),
        "base_background_to_background": float(nb[0, 0]),
    }


# ============================================================
# 3. DATASET
# ============================================================


def figure_dataset(path):
    stats = json.load(
        open(os.path.join(ROOT, "poc_app", "data", "eda_stats.json"), encoding="utf-8")
    )
    sample = stats["samples"][0]
    img = np.array(
        Image.open(os.path.join(ROOT, "poc_app", "data", sample["image"])).convert(
            "RGB"
        )
    )
    mask = np.array(Image.open(os.path.join(ROOT, "poc_app", "data", sample["mask"])))
    if mask.ndim == 2:  # class indices -> palette
        mask = PALETTE[mask]

    fig = plt.figure(figsize=(10, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.0], wspace=0.28)
    for k, (a, t) in enumerate(
        ((img, "Image (Francfort, validation)"), (mask[..., :3], "Masque, 9 classes"))
    ):
        ax = fig.add_subplot(gs[k])
        ax.imshow(a)
        ax.set_title(t, fontsize=8.5, color=INK)
        ax.axis("off")
    ax = fig.add_subplot(gs[2])
    y = np.arange(9)
    tr = (
        np.array([stats["splits"]["train"]["pixel_share"][c] for c in CLASS_NAMES])
        * 100
    )
    va = np.array([stats["splits"]["val"]["pixel_share"][c] for c in CLASS_NAMES]) * 100
    ax.barh(y - 0.2, tr, height=0.36, color="#15202E", label="entraînement")
    ax.barh(y + 0.2, va, height=0.36, color="#9AA5B4", label="validation")
    ax.set_yticks(y, CLASS_FR, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_title("Part des pixels par classe (%)", fontsize=8.5, color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _fr(v, "g")))
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    _style(ax, "x")
    swatch = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[i] / 255) for i in range(9)]
    fig.legend(
        swatch,
        CLASS_FR,
        loc="lower center",
        ncol=9,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.36, -0.02),
        handlelength=1,
        columnspacing=0.8,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.14)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return {
        c: {"train": float(a), "val": float(b)} for c, a, b in zip(CLASS_NAMES, tr, va)
    }


def figure_slide_importance(path):
    """Presentation version of the global importance: mean IoU drop per removed group, large type."""
    res = json.load(
        open(
            os.path.join(ROOT, "results", "poc_interpretability.json"), encoding="utf-8"
        )
    )["global"]
    groups = [
        ("colour", "Sans couleur"),
        ("texture", "Sans détails fins"),
        ("context", "Sans contexte"),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    y = np.arange(len(groups))
    h = 0.36
    for k, name in enumerate(("ResNet50-UNet", "EoMT-B")):
        vals = np.array([res[name][g]["mean_drop"] for g, _ in groups])
        lo = np.array([res[name][g]["ci_mean_drop"][0] for g, _ in groups])
        hi = np.array([res[name][g]["ci_mean_drop"][1] for g, _ in groups])
        pos = y + (k - 0.5) * h
        ax.barh(
            pos,
            vals,
            height=h * 0.88,
            color=COLOURS[name],
            label=name.replace("-B", ""),
            zorder=2,
        )
        ax.errorbar(
            vals,
            pos,
            xerr=[vals - lo, hi - vals],
            fmt="none",
            ecolor=INK,
            elinewidth=0.8,
            capsize=1.5,
            zorder=3,
        )
        for v, p, top in zip(vals, pos, hi):
            ax.text(top + 0.008, p, _fr(v, ".3f"), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [t for _, t in groups], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("baisse moyenne de mIoU (IC 95 %)", fontsize=8.5, color=MUTED)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _fr(round(v, 2), "g")))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax, "x")
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def figure_binary_masks(path):
    """The sample's label map split into one binary mask per class present (targets of mask models)."""
    stats = json.load(
        open(os.path.join(ROOT, "poc_app", "data", "eda_stats.json"), encoding="utf-8")
    )
    mask = np.array(
        Image.open(os.path.join(ROOT, "poc_app", "data", stats["samples"][0]["mask"]))
    )
    if mask.ndim == 3:  # palette colours -> class indices
        rgb = mask[..., :3].astype(int)
        labels = np.zeros(rgb.shape[:2], int)
        for c, col in enumerate(PALETTE):
            labels[(rgb == col).all(axis=2)] = c
    else:
        labels = mask
    present = [c for c in range(9) if (labels == c).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(1.25 * len(present), 1.05))
    for ax, c in zip(np.atleast_1d(axes), present):
        ax.imshow(labels == c, cmap="gray", vmin=0, vmax=1)
        ax.set_title(CLASS_FR[c], fontsize=7.5, color=INK)
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return [CLASS_FR[c] for c in present]


# ============================================================
# 4. LOCAL FIGURE IN 3 COLUMNS
# ============================================================


def _spans(white_mask):
    """Runs of False in a 1-D boolean array -> list of (start, end)."""
    spans, start = [], None
    for i, w in enumerate(white_mask):
        if not w and start is None:
            start = i
        elif w and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(white_mask)))
    return spans


def figure_local_3col(src, path):
    """Cut the 3x5 grid of interpret_poc.py into panels and re-lay it as 5x3."""
    a = np.array(Image.open(src).convert("RGB"))
    nonwhite = (a < 245).any(axis=2)
    cols = [s for s in _spans(~nonwhite.any(axis=0)) if s[1] - s[0] > 50]
    row_spans = _spans(~nonwhite.any(axis=1))
    # each image row keeps the panel titles printed just above it
    rows = []
    for k, (r0, r1) in enumerate(row_spans):
        if r1 - r0 > 50:
            titles = [s for s in row_spans[:k] if s[1] - s[0] <= 50 and r0 - s[1] < 40]
            rows.append((min([s[0] for s in titles] + [r0]), r1))
    assert len(cols) == 5 and len(rows) == 3, (len(cols), len(rows))
    pad = 6
    tiles = [
        [a[r0 - pad : r1 + pad, c0 - pad : c1 + pad] for c0, c1 in cols]
        for r0, r1 in rows
    ]
    h = max(t.shape[0] for row in tiles for t in row)
    w = max(t.shape[1] for row in tiles for t in row)

    def fit(t):
        out = np.full((h, w, 3), 255, np.uint8)
        out[: t.shape[0], : t.shape[1]] = t
        return out

    # each object: one line with image, prediction, attention; one with the two occlusions
    lines = []
    for row in tiles:
        lines.append(np.concatenate([fit(row[0]), fit(row[1]), fit(row[2])], axis=1))
        blank = np.full((h, w, 3), 255, np.uint8)
        lines.append(np.concatenate([fit(row[3]), fit(row[4]), blank], axis=1))
    Image.fromarray(np.concatenate(lines, axis=0)).save(path)


# ============================================================
# 5. MAIN
# ============================================================


def main():
    sys.stdout.reconfigure(errors="replace")
    os.makedirs(OUT, exist_ok=True)
    report = {
        "curves": figure_curves(os.path.join(OUT, "curves.png")),
        "confusions": figure_confusions(os.path.join(OUT, "confusions.png")),
        "pixel_share_pct": figure_dataset(os.path.join(OUT, "dataset.png")),
        "binary_masks": figure_binary_masks(
            os.path.join(OUT, "masques_binaires_fr.png")
        ),
    }
    figure_local_3col(
        os.path.join(OUT, "interp_local.png"),
        os.path.join(OUT, "interp_local_3col.png"),
    )
    figure_slide_importance(
        os.path.join(ROOT, "presentation_poc", "img", "importance_slide.png")
    )
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"Saved to {os.path.relpath(OUT, ROOT)}/")


if __name__ == "__main__":
    main()
