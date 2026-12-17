"""Check the SAR harvest maps of the track zones against one clear optical image, on blocks.

Why: on a wide area the model runs once per pair of radar tracks ("zone"). Where two zones see the same ground their
answers can differ, and there is no ground truth. A clear Sentinel-2 image of (about) the same day shows cut and
standing cane by COLOUR. This script
  1. teaches a colour model on that image from pixels where EVERY zone that sees the pixel is sure and the plain radar
     level agrees (cut: probability >= 90 and VH <= -19 dB; standing: probability <= 3 and VH >= -17 dB), with whole
     fields held out for the score (same features and model as src/colour_model.py);
  2. gives every clear crop pixel a colour answer (cut / standing);
  3. scores every zone map and the joined map against the colour answer on PURE 5 x 5 blocks (0.62 acre; all 25 pixels
     inside the crop, clear, and of one colour class). A zone's block answer is the majority of its 25 pixels, which is
     what a later sieve would leave. Pixel numbers are printed only as a side note.
The colour answer is a reference made with the radar's own sure pixels, not ground truth: it ranks the zones and shows
the size of the disagreement, it does not prove accuracy.

Usage: python src/optical_zone_check.py <area> <s2 date> <report date> <zone_config_1.yaml> [...]   (same order as merge)
Output: data/interim/<aoi>_optical_zone_check_<s2 date>.csv, outputs/<aoi>_<area>_merged/<aoi>_<area>_colour_<s2 date>_v1.tif
        (0 = outside, 81 / 82 by colour, 255 = cloudy), printed scores
"""
from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
import yaml

from colour_model import CLEAR, COLS, feats
from merge_zones import complete, field_ids
from predict_area import track_files

log = logging.getLogger("optical_zone_check")
B = 5                                   # block side in pixels
ACRE_PER_PIXEL = 100 / 4046.8564224
TRAIN_MAX = 3_000_000                   # teacher pixels per class used for the fit (more adds nothing)


def blocks(a: np.ndarray) -> np.ndarray:
    """Sum of a 0/1 raster inside every 5 x 5 block."""
    h, w = a.shape[0] // B * B, a.shape[1] // B * B
    return a[:h, :w].reshape(h // B, B, w // B, B).sum(axis=(1, 3), dtype="uint8")


def read1(f: Path, band: int = 1) -> np.ndarray:
    with rasterio.open(f) as r:
        return r.read(band)


def main(area: str, s2_day: str, report: str, *cfg_paths: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfgs = [yaml.safe_load(open(p)) for p in cfg_paths]
    cfg = cfgs[0]
    aoi, interim = cfg["aoi"], Path(cfg["paths"]["interim"])
    mask_file = interim / f"{aoi}_cane_mask_{area}.tif"
    with rasterio.open(mask_file) as m:
        mask, profile = m.read(1) == 1, m.profile
    px = np.nonzero(mask)
    n = len(px[0])

    # Radar: per track the completeness and the VH level of the last pass on or before the report date.
    seen, vh = {}, {}
    for c in cfgs:
        for t, (dates, files) in track_files(c, mask_file).items():
            if t in seen:
                continue
            used = [f for d, f in zip(dates, files) if str(d) <= report]
            seen[t] = complete(used)[px]
            with rasterio.open(used[-1]) as r:
                a = r.read(2)[px].astype("float32")
                a[a == r.nodata] = np.nan
            vh[t] = a / 100.0
            log.info("track %03d: last pass used %s", t, used[-1].stem[-10:])
    vh_all = np.column_stack(list(vh.values()))
    with np.errstate(all="ignore"):
        vh_low, vh_high = np.nanmin(vh_all, axis=1), np.nanmax(vh_all, axis=1)
    del vh_all

    names = [c.get("output_tag", "").strip("_") for c in cfgs] + ["merged"]
    pred, prob, ok = {}, {}, {}
    for name, c in zip(names, cfgs + [None]):
        src = Path("outputs") / f"{aoi}_{area}_{name}"
        pred[name] = read1(src / f"{aoi}_{area}_sar_harvest_{report}_v1.tif")[px] == 82
        prob[name] = read1(src / f"{aoi}_{area}_sar_probability_{report}_v1.tif")[px]
        ok[name] = (np.logical_and.reduce([seen[int(t)] for t in c["s1_tracks"]]) if c
                    else read1(src / f"{aoi}_{area}_zone_{report}_v1.tif")[px] < 200)

    # Teachers: every zone that sees the pixel is sure, and the plain radar level agrees.
    zones = names[:-1]
    n_ok = np.sum([ok[z] for z in zones], axis=0)
    all_cut = np.logical_and.reduce([~ok[z] | (prob[z] >= 90) for z in zones]) & (n_ok > 0)
    all_stand = np.logical_and.reduce([~ok[z] | (prob[z] <= 3) for z in zones]) & (n_ok > 0)
    y = np.where(all_cut & (vh_low <= -19), 1, np.where(all_stand & (vh_high >= -17) & (vh_low >= -18), 0, -1)).astype("int8")

    # Optical image: bands of the crop pixels only.
    f_s2 = Path(cfg["paths"]["raw"]) / "s2" / f"{aoi}_s2_{s2_day}.tif"
    with ThreadPoolExecutor(6) as ex:
        b = list(ex.map(lambda k: read1(f_s2, k)[px].astype("float32"), range(1, 7)))      # B2 B3 B4 B5 B8 cs_cdf
    clear = b[5] >= CLEAR
    x = feats(*b[:5])
    del b
    good = clear & np.isfinite(x).all(axis=1)
    log.info("crop pixels %d (%.1f acres); clear on %s: %.1f %%", n, n * ACRE_PER_PIXEL, s2_day, 100 * good.mean())

    field = field_ids(cfg, profile)[px]
    rng = np.random.default_rng(42)
    test_field = rng.random(int(field.max()) + 1) < 0.25
    is_test = test_field[field]
    use = good & (y >= 0)
    tr = np.flatnonzero(use & ~is_test)
    tr = np.concatenate([rng.choice(k, min(len(k), TRAIN_MAX), replace=False) for k in (tr[y[tr] == 1], tr[y[tr] == 0])])
    w = np.where(y[tr] == 1, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), 1.0)      # both classes the same weight
    model = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.08, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, n_jobs=-1, random_state=42, verbose=-1)
    model.fit(pd.DataFrame(x[tr], columns=COLS), y[tr], sample_weight=w)
    te = np.flatnonzero(use & is_test)
    got = model.predict_proba(pd.DataFrame(x[te], columns=COLS))[:, 1] >= 0.5
    log.info("teachers: %d cut / %d standing px in the fit (of %d / %d sure px); hold-out fields: cut found %.1f %% of %d, "
             "standing kept %.1f %% of %d", (y[tr] == 1).sum(), (y[tr] == 0).sum(), (use & (y == 1)).sum(), (use & (y == 0)).sum(),
             100 * got[y[te] == 1].mean(), (y[te] == 1).sum(), 100 * (~got[y[te] == 0]).mean(), (y[te] == 0).sum())
    log.info("most used features: %s", ", ".join(f"{c} {v}" for v, c in sorted(zip(model.feature_importances_, COLS), reverse=True)[:6]))

    colour = np.zeros(n, bool)
    idx = np.flatnonzero(good)
    for part in np.array_split(idx, 16):                                               # bounded memory
        colour[part] = model.predict_proba(pd.DataFrame(x[part], columns=COLS))[:, 1] >= 0.5
    del x
    log.info("colour answer on the clear crop: cut %.3f acres of %.3f (%.2f %%)", colour.sum() * ACRE_PER_PIXEL,
             good.sum() * ACRE_PER_PIXEL, 100 * colour.sum() / good.sum())

    def grid(v: np.ndarray) -> np.ndarray:
        g = np.zeros(mask.shape, "uint8")
        g[px] = v
        return g

    out = Path("outputs") / f"{aoi}_{area}_merged"
    with rasterio.open(out / f"{aoi}_{area}_colour_{s2_day}_v1.tif", "w", **{**profile, "dtype": "uint8", "nodata": 0, "compress": "deflate",
                                                                             "tiled": True, "blockxsize": 256, "blockysize": 256}) as dst:
        dst.write(grid(np.where(good, np.where(colour, 82, 81), 255)), 1)

    # Pure reference blocks: 25 clear crop pixels of one colour class.
    n_good, n_cut = blocks(grid(good)), blocks(grid(good & colour))
    ref_cut, ref_stand = (n_good == B * B) & (n_cut == B * B), (n_good == B * B) & (n_cut == 0)
    blk_ac = B * B * ACRE_PER_PIXEL
    log.info("pure blocks: %d cut (%.1f acres), %d standing (%.1f acres)", ref_cut.sum(), ref_cut.sum() * blk_ac,
             ref_stand.sum(), ref_stand.sum() * blk_ac)
    rows = []

    def score(name: str, scope: np.ndarray, label: str) -> None:
        """Zone map against the colour blocks, only on blocks where `scope` holds on all 25 pixels."""
        inside = blocks(grid(scope)) == B * B
        maj = blocks(grid(pred[name] & scope)) * 2 > B * B
        c, s = ref_cut & inside, ref_stand & inside
        missed, extra = (c & ~maj).sum(), (s & maj).sum()
        p = good & scope
        rows.append({"map": name, "scope": label, "cut_blocks": int(c.sum()), "standing_blocks": int(s.sum()),
                     "cut_found_%": round(100 * (c & maj).sum() / max(c.sum(), 1), 1),
                     "standing_kept_%": round(100 * (s & ~maj).sum() / max(s.sum(), 1), 1),
                     "missed_cut_acres": round(missed * blk_ac, 1), "extra_cut_acres": round(extra * blk_ac, 1),
                     "difference_acres": round((missed + extra) * blk_ac, 1),
                     "difference_%_of_scope": round(100 * (missed + extra) / max(c.sum() + s.sum(), 1), 2),
                     "pixel_agreement_%": round(100 * (pred[name][p] == colour[p]).mean(), 2)})
        log.info("%s", rows[-1])

    for name in names:
        score(name, ok[name], "where the map is complete")
    for i, a in enumerate(zones):                                                       # same ground for both maps
        for bname in zones[i + 1:]:
            both = ok[a] & ok[bname]
            score(a, both, f"common ground {a} & {bname}")
            score(bname, both, f"common ground {a} & {bname}")
    f_out = interim / f"{aoi}_optical_zone_check_{s2_day}.csv"
    pd.DataFrame(rows).to_csv(f_out, index=False)
    log.info("written %s", f_out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *sys.argv[4:])
