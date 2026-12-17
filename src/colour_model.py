"""Colour model per optical image: does a pixel LOOK like standing cane or like a cut / bare field?

Why: greenness (NDVI) alone misleads in the middle range: weak or old cane is not green, and a cut field with trash or
weeds is not bare. What the eye uses in the 5-3-2 picture (bands B5, B3, B2) is COLOUR: standing cane has its own
colour, a cut or bare field another. The colour of the same thing changes from image to image, so every image gets its
own model, taught by the pixels of that same image where radar is sure:
  teachers  not standing = radar harvest probability >= 90 and last VH <= -19 dB (canopy gone)
            standing     = radar harvest probability <= 3  and last VH >= -17 dB (tall canopy still there)
  features  B5, B3, B2, B4, B8 (reflectance), B5/B3, B3/B2, hue / saturation / value of the 5-3-2 picture, NDVI
  model     a small LightGBM; whole fields are kept out for the check, so the score is not flattered by neighbours
Only clear pixels (Cloud Score+ >= 60) are used and scored.

Usage: python src/colour_model.py <config.yaml> <area>
Input : data/interim/<aoi>_pixel_table_<area>.parquet (row, col, prob, field, vh_last_*), data/raw/<aoi>/s2/*.tif
Output: data/interim/<aoi>_colour_<area>.parquet  (row, col, colour_<date> = probability 0-100 of 'not standing',
        255 = cloudy), and the hold-out scores printed
"""
from __future__ import annotations

import colorsys  # noqa: F401  (documented: hue / saturation / value as in the colour model of the cane-type project)
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window

from resources import workers

TILE = 2048
CLEAR = 60
COLS = ["B5", "B3", "B2", "B4", "B8", "B5/B3", "B3/B2", "hue", "sat", "val", "ndvi"]


def feats(b2, b3, b4, b5, b8) -> np.ndarray:
    """Colour features of the 5-3-2 picture (R = B5, G = B3, B = B2) plus red, NIR and NDVI."""
    r, g, b = b5 / 10000.0, b3 / 10000.0, b2 / 10000.0
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    d = mx - mn
    with np.errstate(invalid="ignore", divide="ignore"):
        hue = np.where(d == 0, 0.0, np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))) * 60.0
        sat = np.where(mx > 0, d / mx, 0.0)
        ndvi = (b8 - b4) / (b8 + b4)
        x = [r, g, b, b4 / 10000.0, b8 / 10000.0, r / g, g / b, hue, sat, mx, ndvi]
    return np.column_stack(x).astype("float32")


def read_bands(f: Path, t: pd.DataFrame, H: int, W: int) -> np.ndarray:
    """B2, B3, B4, B5, B8, clear score of every table pixel, read tile by tile."""
    out = np.zeros((6, len(t)), "float32")
    tile = (t.row.values // TILE) * 100000 + (t.col.values // TILE)
    order = np.argsort(tile, kind="stable")
    cuts = np.flatnonzero(np.diff(tile[order])) + 1
    groups = np.split(order, cuts)

    def one(idx):
        r0, c0 = (t.row.values[idx[0]] // TILE) * TILE, (t.col.values[idx[0]] // TILE) * TILE
        with rasterio.open(f) as r:
            a = r.read(window=Window(c0, r0, min(TILE, W - c0), min(TILE, H - r0)))
        return idx, a[:, t.row.values[idx] - r0, t.col.values[idx] - c0]
    with ThreadPoolExecutor(workers(keep_free_cores=0)) as ex:
        for idx, v in ex.map(one, groups):
            out[:, idx] = v
    return out


def main(cfg_path: str, area: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    aoi = cfg["aoi"]
    t = pd.read_parquet(Path(cfg["paths"]["interim"]) / f"{aoi}_pixel_table_{area}.parquet")
    with rasterio.open(Path(cfg["paths"]["interim"]) / f"{aoi}_cane_mask_{area}.tif") as m:
        H, W = m.height, m.width
    vh = [c for c in t.columns if c.startswith("vh_last_")]
    vh_last = np.nanmin(t[vh].values, axis=1)                  # the lower of the tracks: no canopy on any look
    vh_high = np.nanmax(t[vh].values, axis=1)
    cut_t = (t.prob.values >= 90) & (vh_last <= -19)
    stand_t = (t.prob.values <= 3) & (vh_high >= -17) & (vh_last >= -18)
    rng = np.random.default_rng(42)
    fields = t.field.fillna(-1).values
    test_fields = set(rng.choice(np.unique(fields), size=len(np.unique(fields)) // 4, replace=False).tolist())
    is_test = np.isin(fields, list(test_fields))
    out = t[["row", "col"]].copy()
    for f in sorted(Path(cfg["paths"]["raw"], "s2").glob(f"{aoi}_s2_*.tif")):
        day = f.stem[-10:]
        b = read_bands(f, t, H, W)
        clear = b[5] >= CLEAR
        x = feats(b[0], b[1], b[2], b[3], b[4])
        y = np.where(cut_t, 1, np.where(stand_t, 0, -1))
        use = clear & (y >= 0) & np.isfinite(x).all(axis=1)
        tr, te = use & ~is_test, use & is_test
        # the two classes get the same weight: standing is far more common
        w = np.where(y[tr] == 1, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), 1.0)
        model = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.08, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, n_jobs=workers(keep_free_cores=0), random_state=42, verbose=-1)
        model.fit(pd.DataFrame(x[tr], columns=COLS), y[tr], sample_weight=w)
        p = model.predict_proba(pd.DataFrame(x[te], columns=COLS))[:, 1]
        got = p >= 0.5
        print(f"{day}: teachers {int((y[tr] == 1).sum()):,} not standing / {int((y[tr] == 0).sum()):,} standing px; "
              f"hold-out fields: not standing found {100 * got[y[te] == 1].mean():.1f} % of {int((y[te] == 1).sum()):,}, "
              f"standing kept {100 * (~got[y[te] == 0]).mean():.1f} % of {int((y[te] == 0).sum()):,}")
        imp = sorted(zip(model.feature_importances_, COLS), reverse=True)[:6]
        print("   most used features:", ", ".join(f"{n} {v}" for v, n in imp))
        ok = clear & np.isfinite(x).all(axis=1)
        prob = np.full(len(t), 255, "uint8")
        prob[ok] = np.round(100 * model.predict_proba(pd.DataFrame(x[ok], columns=COLS))[:, 1]).astype("uint8")
        out[f"colour_{day.replace('-', '')}"] = prob
        for k, n in enumerate(("b2", "b3", "b5")):
            out[f"{n}_{day.replace('-', '')}"] = b[(0, 1, 3)[k]].astype("uint16")
    f_out = Path(cfg["paths"]["interim"]) / f"{aoi}_colour_{area}.parquet"
    out.to_parquet(f_out)
    print("written", f_out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
