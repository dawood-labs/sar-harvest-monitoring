"""Optical harvest answer from the CHANGE between two clear Sentinel-2 images, joined with the SAR map.

Why: one image alone misleads. Weak cane and thin haze look pale, and a colour model calls them cut (checked with the
user on single fields). A harvest is a SHARP drop of the pixel's greenness relative to its OWN earlier value; weak cane
is pale on both images and only declines smoothly. So the model sees, per pixel, the later image AND the pixel's own
change since the earlier image, and it is taught again for this area from what the radar says about the SAME interval:
  teachers  harvested = merged radar standing (81, probability <= 10) on the earlier optical day AND harvested with
                        probability >= 90 on the later day (cut BETWEEN the two images; valid probabilities only)
            standing  = merged radar standing on the earlier day (81, <= 10) and probability <= 3 on the later day
                        (no VH-level condition: weak standing cane is in here, which teaches the model to leave it alone)
  features  NDVI now, NDVI change, NDVI before, red now, red ratio, NIR change, red-edge, brightness now and change
  model     a small LightGBM; hold-out = 25 % of 2 km x 2 km tiles (not polygons); both classes weigh the same while
            training, and the probability is then converted to the real prior (share of radar-cut-between-dates among
            the clear crop pixels), so that "probability" means what it says
  cut-off   chosen on the hold-out: the lowest cut-off whose EXPECTED FALSE ADDS (false-call rate on hold-out standing
            x standing acres) are at most 10 % of the acres the optical adds; the table is printed
  gate      learned from the confirmed cuts: an optical pixel is added only if its NDVI drop (before - now) is at least
            the 25th percentile of the drop of the harvested teachers
Haze: only pixels with a clear score >= CLEAR_STRICT on BOTH images are answered; everything else is left to radar.

Joined map (per pixel):  harvested = radar says harvested, OR the optical change says harvested (probability >= the
chosen cut-off and the NDVI-drop gate) on a strictly clear pixel. Later report dates add the radar's later harvest
(a cut stays cut).

Usage: python src/optical_change.py <area> <earlier S2 date> <later S2 date = report date> <later report date or -> <zone configs...>
Output: outputs/<aoi>_<area>_merged/<aoi>_<area>_optical_change_<date>_v1.tif   0-100 = probability harvested, 255 = no answer
        outputs/<aoi>_<area>_joined/<aoi>_<area>_harvest_<date>_v1.tif            81 / 82 for each report date
        ..._source_<date>_v1.tif (1 radar only, 2 optical only, 3 both, 0 = standing / outside), ..._summary_v1.csv
        data/interim/<aoi>_field_change_vs_sar.parquet (per field: shares by each method)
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

from export_qgis import CLASS_STYLE, write_qml
from merge_zones import field_ids

log = logging.getLogger("optical_change")
ACRE_PER_PIXEL = 100 / 4046.8564224
CLEAR_STRICT = 80                 # clear score (0-100) needed on both images; 60 lets thin haze through
TRAIN_MAX = 2_000_000
COLS = ["ndvi_now", "ndvi_change", "ndvi_before", "red_now", "red_ratio", "nir_change", "edge_now", "bright_change",
        "bright_now", "nir_edge_now"]


def read1(f: Path, band: int = 1) -> np.ndarray:
    with rasterio.open(f) as r:
        return r.read(band)


def s2_pixels(f: Path, px: tuple) -> dict:
    """Blue, green, red, red-edge, NIR reflectance and the clear score at the crop pixels."""
    with ThreadPoolExecutor(6) as ex:
        a = list(ex.map(lambda b: read1(f, b)[px], range(1, 7)))
    v = {k: x.astype("float32") / 10000 for k, x in zip(("blue", "green", "red", "edge", "nir"), a[:5])}
    v["clear"] = np.where(a[4] > 0, a[5], 0).astype("uint8")
    v["ndvi"] = (v["nir"] - v["red"]) / (v["nir"] + v["red"] + 1e-6)
    v["bright"] = (v["blue"] + v["green"] + v["red"]) / 3
    return v


def features(now: dict, ref: dict) -> np.ndarray:
    """Feature matrix filled column by column (no second copy)."""
    x = np.empty((len(now["red"]), len(COLS)), "float32")
    with np.errstate(all="ignore"):
        x[:, 0] = now["ndvi"]
        x[:, 1] = now["ndvi"] - ref["ndvi"]
        x[:, 2] = ref["ndvi"]
        x[:, 3] = now["red"]
        x[:, 4] = now["red"] / (ref["red"] + 1e-3)
        x[:, 5] = now["nir"] - ref["nir"]
        x[:, 6] = now["edge"]
        x[:, 7] = now["bright"] - ref["bright"]
        x[:, 8] = now["bright"]
        x[:, 9] = (now["nir"] - now["edge"]) / (now["nir"] + now["edge"] + 1e-6)
    return x


def pct(v: np.ndarray) -> str:
    return "  ".join(f"p{q}={np.percentile(v, q):.3f}" for q in (5, 25, 50, 75, 95))


def main(area: str, early: str, day: str, later: str, *cfg_paths: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfgs = [yaml.safe_load(open(p)) for p in cfg_paths]
    cfg = cfgs[0]
    aoi, interim, raw = cfg["aoi"], Path(cfg["paths"]["interim"]), Path(cfg["paths"]["raw"])
    mask_file = interim / f"{aoi}_cane_mask_{area}.tif"
    with rasterio.open(mask_file) as m:
        mask, profile = m.read(1) == 1, m.profile
    px = np.nonzero(mask)
    n = len(px[0])
    merged = Path("outputs") / f"{aoi}_{area}_merged"

    # Radar teachers from the merged map: what changed between the two optical days (valid probabilities only, < 200).
    def radar(d: str) -> tuple:
        with ThreadPoolExecutor(2) as ex:
            h, p = ex.map(lambda nm: read1(merged / f"{aoi}_{area}_{nm}_{d}_v1.tif")[px], ("sar_harvest", "sar_probability"))
        return h, p
    h0, p0 = radar(early)
    h1, p1 = radar(day)
    ok0, ok1 = p0 < 200, p1 < 200
    y = np.where(ok0 & ok1 & (h0 == 81) & (p0 <= 10) & (h1 == 82) & (p1 >= 90), 1,
                 np.where(ok0 & ok1 & (h0 == 81) & (p0 <= 10) & (h1 == 81) & (p1 <= 3), 0, -1)).astype("int8")
    sar = {day: h1 == 82}
    del h0, p0, p1, ok0, ok1
    if later != "-":
        sar[later] = read1(merged / f"{aoi}_{area}_sar_harvest_{later}_v1.tif")[px] == 82
    del h1

    now, ref = s2_pixels(raw / "s2" / f"{aoi}_s2_{day}.tif", px), s2_pixels(raw / "s2" / f"{aoi}_s2_{early}.tif", px)
    x = features(now, ref)
    loose = (now["clear"] >= 60) & (ref["clear"] >= 60)
    good = (now["clear"] >= CLEAR_STRICT) & (ref["clear"] >= CLEAR_STRICT) & np.isfinite(x).all(axis=1)
    del now, ref
    log.info("crop %.1f acres; clear on both images: %.1f %% at score 60, %.1f %% at score %d (used)", n * ACRE_PER_PIXEL,
             100 * loose.mean(), 100 * good.mean(), CLEAR_STRICT)

    # Hold-out by 2 km tiles (200 px of 10 m).
    rng = np.random.default_rng(42)
    tile = (px[0] // 200) * 100000 + px[1] // 200
    is_test = (rng.random(int(tile.max()) + 1) < 0.25)[tile]
    del tile
    use = good & (y >= 0)
    tr = np.flatnonzero(use & ~is_test)
    te = np.flatnonzero(use & is_test)
    log.info("teachers (clear pixels): train tiles %d harvested / %d standing; hold-out tiles %d harvested / %d standing",
             (y[tr] == 1).sum(), (y[tr] == 0).sum(), (y[te] == 1).sum(), (y[te] == 0).sum())
    # What the confirmed cuts and the standing teachers look like (learned gate).
    for nm, k in (("harvested", 1), ("standing", 0)):
        sel = tr[y[tr] == k]
        log.info("%s teachers  NDVI drop (before - now): %s", nm, pct(-x[sel, 1]))
        log.info("%s teachers  NDVI before:              %s", nm, pct(x[sel, 2]))
    gate = float(np.percentile(-x[tr[y[tr] == 1], 1], 25))
    log.info("GATE: an optical pixel needs an NDVI drop >= %.3f (25th percentile of the confirmed cuts; learned, not fixed)", gate)

    tr = np.concatenate([rng.choice(k, min(len(k), TRAIN_MAX), replace=False) for k in (tr[y[tr] == 1], tr[y[tr] == 0])])
    w = np.where(y[tr] == 1, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), 1.0)
    model = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.08, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, n_jobs=-1, random_state=42, verbose=-1)
    model.fit(pd.DataFrame(x[tr], columns=COLS), y[tr], sample_weight=w)
    gain = model.booster_.feature_importance("gain")
    log.info("feature importance (gain %%): %s", ", ".join(f"{c} {100 * v / gain.sum():.1f}" for v, c in sorted(zip(gain, COLS), reverse=True)))

    # Probability at every clear pixel, converted from the balanced training to the real prior.
    prior = (y == 1).sum() / max(good.sum(), 1)
    shift = np.log(prior / (1 - prior))
    log.info("real prior: radar-cut-between-dates = %.3f %% of the clear crop pixels (balanced probability shifted by %.2f in logit)",
             100 * prior, shift)
    pc = np.full(n, np.nan, "float32")
    idx = np.flatnonzero(good)

    def predict(part: np.ndarray) -> None:
        q = np.clip(model.predict_proba(pd.DataFrame(x[part], columns=COLS))[:, 1], 1e-7, 1 - 1e-7)
        pc[part] = 1 / (1 + np.exp(-(np.log(q / (1 - q)) + shift)))
    for part in np.array_split(idx, 16):
        predict(part)
    drop_ok = (-x[:, 1]) >= gate
    drop_te = drop_ok[te]
    pte = pc[te]
    del x

    # Cut-off table.
    stand_good = good & ~sar[day]
    stand_ac = stand_good.sum() * ACRE_PER_PIXEL
    h_te, s_te = y[te] == 1, y[te] == 0
    log.info("cut-off table (probability on the real prior, with the NDVI-drop gate); standing clear acres on %s = %.1f", day, stand_ac)
    log.info("%7s %14s %14s %16s %18s %8s", "cut-off", "hold-out cut", "hold-out stand", "optical-only", "expected false", "false")
    log.info("%7s %14s %14s %16s %18s %8s", "", "found %", "kept %", "acres added", "adds (acres)", "% of add")
    chosen, best = None, None
    for cut in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99):
        found = 100 * ((pte[h_te] >= cut) & drop_te[h_te]).mean()
        fcr = ((pte[s_te] >= cut) & drop_te[s_te]).mean()
        added = (good & (pc >= cut) & drop_ok & ~sar[day]).sum() * ACRE_PER_PIXEL
        fa = fcr * stand_ac
        ratio = fa / added if added else 0.0
        log.info("%7.2f %14.1f %14.2f %16.1f %18.1f %8.1f", cut, found, 100 * (1 - fcr), added, fa, 100 * ratio)
        if added > 0 and (best is None or ratio < best[1]):
            best = (cut, ratio)
        if chosen is None and added > 0 and ratio <= 0.10:
            chosen = cut
    if chosen is None:
        chosen = best[0]
        log.info("NO cut-off reaches expected false adds <= 10 %% of the optical adds; using the best one, %.2f (%.1f %%)", *(best[0], 100 * best[1]))
    else:
        log.info("default cut-off %.2f: lowest with expected false adds <= 10 %% of the optical adds", chosen)
    log.info("(false-call rate comes from the radar-sure standing teachers, so it is a lower bound for the whole standing cane)")
    opt = good & (pc >= chosen) & drop_ok
    prob = np.where(good, np.round(100 * np.nan_to_num(pc)), 255).astype("uint8")
    del pc, drop_ok

    def write(folder: Path, name: str, v: np.ndarray, nodata: int, style: bool = False) -> None:
        g = np.full(mask.shape, nodata, "uint8")
        g[px] = v
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / f"{aoi}_{area}_{name}_v1.tif"
        with rasterio.open(f, "w", **{**profile, "dtype": "uint8", "nodata": nodata, "count": 1, "compress": "deflate", "tiled": True,
                                      "blockxsize": 256, "blockysize": 256, "sparse_ok": True}) as dst:
            dst.write(g, 1)
        if style:
            write_qml(f, CLASS_STYLE)

    write(merged, f"optical_change_{day}", prob, 255)
    out, rows = Path("outputs") / f"{aoi}_{area}_joined", []
    for d, s in sar.items():
        cut = s | opt | sar[day]                                   # a cut stays cut
        src = np.where(cut, np.where(s | sar[day], 1, 0) + np.where(opt, 2, 0), 0).astype("uint8")
        write(out, f"harvest_{d}", np.where(cut, 82, 81).astype("uint8"), 0, style=True)
        write(out, f"source_{d}", src, 0)
        rows.append({"report_date": d, "cane_acres": round(n * ACRE_PER_PIXEL, 3), "harvested_acres": round(cut.sum() * ACRE_PER_PIXEL, 3),
                     "harvested_%": round(100 * cut.mean(), 2), "radar_only_acres": round((src == 1).sum() * ACRE_PER_PIXEL, 3),
                     "optical_only_acres": round((src == 2).sum() * ACRE_PER_PIXEL, 3), "both_acres": round((src == 3).sum() * ACRE_PER_PIXEL, 3),
                     "optical_answered_%": round(100 * good.mean(), 1)})
        log.info("%s", rows[-1])
    pd.DataFrame(rows).to_csv(out / f"{aoi}_{area}_summary_v1.csv", index=False)

    cache = interim / f"{aoi}_field_px_{area}.npy"            # polygon number at each crop pixel; rasterising takes ~50 s
    if cache.exists() and cache.stat().st_mtime > Path(cfg["crop_mask"]).stat().st_mtime and len(np.load(cache, mmap_mode="r")) == n:
        field = np.load(cache)
    else:
        field = field_ids(cfg, profile)[px]
        np.save(cache, field)
    cnt = lambda v: np.bincount(field, weights=v, minlength=int(field.max()) + 1)   # noqa: E731
    t = pd.DataFrame({"px": cnt(np.ones(n)), "answered": cnt(good), "opt_cut": cnt(opt), "sar_cut": cnt(sar[day]),
                      "joined_cut": cnt(sar[day] | opt)})
    t = t[t.px > 0]
    t["opt_s"], t["sar_s"], t["joined_s"] = t.opt_cut / t.answered.clip(lower=1), t.sar_cut / t.px, t.joined_cut / t.px
    t["answered_s"] = t.answered / t.px
    t.index.name = "field"
    t.to_parquet(interim / f"{aoi}_field_change_vs_sar.parquet")
    log.info("written %s and %s", out, interim / f"{aoi}_field_change_vs_sar.parquet")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], *sys.argv[5:])
