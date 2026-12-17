"""Radar drop detector: mark cane as harvested when its own Sentinel-1 VH curve shows a sustained drop.

Why
---
The older radar model learns a harvest probability from a few dates and moves a lot when a new date is added.
This detector is a plain rule on the curve of each pixel: "if the radar of this pixel dropped sharply compared with its
OWN earlier passes and stayed down until the latest pass, it was harvested". Because it only looks at the pixel's own
history, adding a new date changes the result very little, and every decision can be shown as a curve.

Method (per report date, using only passes dated on or before it; every track on its own, VH only, crop pixels only)
-------------------------------------------------------------------------------------------------------------------
1. Read VH (band 2, int16 = dB x 100) of every pass of a track. Missing values stay missing (never a drop). The grid is
   cut into tiles of 1280 x 1280 px (12.8 km "cells"); a tile is one independent job, so tiles run in a process pool.
   A pass is ignored in a cell when its count of valid crop pixels is more than 2 % below the usual count of that
   track in that cell (the median over the track's passes), e.g. a pass with holes.
2. 5 x 5 in-mask mean in POWER units: dB -> linear, average the valid crop pixels of the 5 x 5 window, back to dB.
   Pixels outside the crop mask never enter a window. The value is kept only on valid crop pixels.
3. Area correction, two steps, for every report date using only the passes on or before it (so a date gives the same
   result whatever later dates are in the run). Step 1: for every track, pass and cell, c1 = median over all crop pixels
   of the cell of (5x5 value - the pixel's own level), the own level being the median of its 5x5 values over the track's
   passes dated before 2026-11-26 (at least 3; for a pass that is itself one of them, the median of the OTHER ones, because
   a pass inside its own yardstick is pulled to exactly 0 for about 15 % of the pixels). Step 2: pixels whose own sustained
   drop (steps 4-5, corrected with c1) is at or below z = STABLE_Z at this date are flagged; c = the same median over the
   unflagged ("stable") pixels only, so the correction does not eat real drops when a cell gets harvested. A cell and pass
   with fewer than MIN_STABLE stable pixels borrows the median of its neighbour cells (same track, date, pass). Then
   y = value - c, so standing cane sits near 0 (removes the drying drift of 0.8-1.2 dB from late November, rain,
   processing shifts). The "usual" valid count of step 1 is also taken from the passes up to the date only.
4. Reference of a pixel for a drop that starts at pass s = median of its corrected values y over the passes before s,
   capped to the 6 latest of them, and at least 3 valid values (otherwise the start s is not tried).
5. Sustained drop per track: for every start s, a_p = y_p - reference_s and M_s = mean of a_s ... a_last (a drop that
   began at s and lasted to the latest pass <= report date). S = the minimum of M_s over all starts s. z = S / noise,
   noise = robust spread (rsd) of the track's 5x5 pass-to-pass steps on stable cane (part1_noise.csv, level 5x5).
6. Combine the tracks that see the pixel into one Z (option --combine, default "fresh", no zone pairs):
   mean = mean of z; min = the lowest z decides; fresh = the lowest-z track decides when its drop started (day d0) and
   only tracks whose latest pass is on or after d0 vote (mean of their z; the lowest track always counts). Reason: a track
   that has not looked since before a fresh cut would otherwise pull the mean towards 0 and hide the cut.
7. Classes: harvested if Z <= LIMITS[variant][0], doubtful if that < Z <= LIMITS[variant][1], else standing. The limits
   are learned per variant (see LIMITS): the Z at which 2 % (harvested) and 5 % (doubtful edge) of the optically standing
   5x5 pixels are flagged on 2026-12-06.
   Pixels no track sees: status 5 (no usable track), treated as remaining cane (81) in the map.
8. Status: a harvested pixel is "final" when at least one VOTING track (see step 6) whose own z is at or below the
   harvested limit has 2 or more valid passes at or after the start of its drop, else "provisional". A pixel that was
   final-harvested at an earlier report date of the same run stays harvested later; a provisional one is decided again.
9. Clean-up for the map, shape-keeping (option --smooth, default "none"): (a) optional smoothing of the raw map on crop pixels
   only: none = nothing; majority3 = sliding 3 x 3 majority (tie keeps the pixel); openclose = 3 x 3 opening then closing;
   block5 = the old fixed 5 x 5 block majority, kept only for comparison because it paints the grid squares over a field's
   shape. (b) harvested / standing pieces smaller than 0.5 acre are removed with rasterio.features.sieve (crop pixels
   only, 4-connected, pixels outside the mask never change). The default is "none" (see the comparison of 15 Dec 2026:
   it keeps the most raw-harvested pixels in the delivered map with similar optical accuracy).
10. Delivery rule R1 (unless --no-patch-rule): on that cleaned map keep as harvested only the 4-connected harvested patches
   of at least PATCH_MIN_AC acres whose median Z is at or below PATCH_Z; the other patches go back to 81 and are marked for
   review. A patch delivered at an earlier report date of the run stays delivered only where its pixels are still harvested
   in the later cleaned map (no blind carry-over).

Usage
-----
    python src/sar_drop_detector.py <config.yaml> <area> <report date> [<report date> ...] [options]
    python src/sar_drop_detector.py configs/config_<aoi>.yaml full 2026-11-26 2026-12-06 2026-12-15
Options:  --combine mean|min|fresh (config drop_combine)   --z-harvested / --z-doubtful (config drop_z_harvested / drop_z_doubtful)
          --smooth none|majority3|openclose|block5 (step 9a, config drop_smooth)   --cache-dir / --reuse-cache (the slow stage is cached per cell)
          --workers 16   --cells r0:r1,c0:c1 (only these 12.8 km cell rows / cols, for tests)   --out-dir DIR   --tag v1
Dates are processed in sorted order. Needs the pass files <paths.raw>/s1/<aoi>_s1_ro<track>_*.tif.

Outputs (outputs/<aoi>_<area>_drop/, prefix <aoi>_<area>_drop_)
-------
harvest_<date>_<tag>.tif (81 / 82, 0 outside, after clean-up, + .qml), raw_<date>_<tag>.tif (81 / 82 before clean-up),
z_<date>_<tag>.tif (int16 = Z x 100, nodata -32768), status_<date>_<tag>.tif (0 outside, 1 standing, 2 doubtful,
3 provisional harvested, 4 final harvested, 5 no usable track), summary_<tag>.csv (per date), pass_qa_<tag>.csv (per track
and pass), and data/interim/<aoi>_field_drop.parquet (per field and date: pixels, share harvested, share doubtful, median Z).
"""
from __future__ import annotations

import argparse
import glob
import os
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from scipy import ndimage
from pathlib import Path

os.environ.setdefault("GDAL_NUM_THREADS", "1")
os.environ.setdefault("GDAL_CACHEMAX", "64")
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import sieve
from rasterio.windows import Window
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_qgis import CLASS_STYLE, write_qml  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CELL = 1280                      # tile edge in pixels (12.8 km); a multiple of 5 so the 5 x 5 block grid is global
HALO = 2                         # pixels read around a tile so the 5 x 5 window is exact at the tile edge
NOISE_CSV = "data/interim/{aoi}_sar_qa/part1_noise.csv"   # robust spread of 5x5 steps on stable cane, per track (config key drop_noise_csv overrides)
CORR_REF_END = "2026-11-26"      # passes before this date give the pixel's own level for the area correction (as the analyst)
HOLE_TOL = 0.02                  # a pass with more than 2 % fewer valid crop pixels than the track's usual count in a cell is ignored there
                                 # (relative to the usual footprint, as the analyst's 'holes in usual' table; swath-edge cells matter)
MIN_REF, MAX_REF = 3, 6          # reference = median of the 3..6 latest corrected passes before the drop start
MIN_CORR_PX = 200
SIEVE_PX = 21                    # sieve keeps pieces >= 21 px (> 0.5 acre = 20.2 px of 100 m2)
ACRE = 100.0 / 4046.8564224      # acres per 10 m pixel
STANDING, DOUBTFUL, PROVISIONAL, FINAL, NOUSE, LOW = 1, 2, 3, 4, 5, 6
STABLE_Z = -1.5                  # a pixel whose own sustained drop is at or below this z (at that report date) is left out of the 2nd area correction
PATCH_MIN_AC = 2.0               # delivery rule R1, measured on the 6 Dec map: patches under 1 acre were 7 % optically cut and 24 %
PATCH_DEEP_Z = -3.0              # optional second branch (--patch-deep-ac): small patches with a very deep drop; on 6 Dec pixels with Z <= -3
                                 # were 95 % optically cut while patches of 1-2 acres were only 29 % (not default, the user decides)
PATCH_Z = -2.0                   # persistent; patches of >= 2 acres with median Z <= -2 were 91 % optically cut and 92 % persistent
MIN_STABLE = 500                 # a cell with fewer stable crop pixels borrows the correction of its neighbour cells
EPOCH = pd.Timestamp("2026-10-01")
# Per combine variant the harvested limit (2 % of optical-standing 5x5 pixels flagged on 2026-12-06) and the doubtful edge (5 %):
DEFAULT_SMOOTH = "none"           # step 9a, chosen after the comparison (see the docstring)
DEFAULT_COMBINE = "fresh"        # chosen after the test of the three variants (see the notes under step 6)
# Per variant: (harvested limit, doubtful edge) = the Z where 2 % / 5 % of the optically standing 5x5 pixels (26 Nov -> 6 Dec
# reference, clear >= 80 on both) are flagged on 2026-12-06 (re-learned after the look-ahead fix).
LIMITS = {"mean": (-1.308, -1.115), "min": (-1.989, -1.704), "fresh": (-1.646, -1.370)}   # 2 % points; the 1 % points are mean -1.444, min -2.193, fresh -1.848


# ----------------------------------------------------------------------------------------------- tile worker
_G: dict = {}


def _init(g: dict) -> None:
    _G.update(g)


def smooth_vh(a: np.ndarray, mk: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """5 x 5 in-mask mean of VH in power units at the crop pixels (rr, cc); NaN where the pixel itself has no value."""
    valid = (a != -32768) & mk
    pw = np.where(valid, np.power(10.0, a.astype("float32") / 1000.0), 0).astype("float32")
    vw = uniform_filter(valid.astype("float32"), 5)
    m5 = uniform_filter(pw, 5) / np.maximum(vw, 1e-6)
    out = 10 * np.log10(np.maximum(m5[rr, cc], 1e-12))
    return np.where(valid[rr, cc] & (vw[rr, cc] > 0), out, np.nan).astype("float32")


def sustained(y: np.ndarray, pdates: list, last: list) -> tuple[list, list, list]:
    """Step 4-5 for one track: for every report date (latest pass index `last[di]`) the minimum over start passes s of the
    mean of a_s..a_last (a_p = y_p - reference_s), with the number of valid passes from the best start and its index."""
    P, n = y.shape
    best = [np.full(n, np.nan, "float32") for _ in last]
    bn = [np.zeros(n, "int16") for _ in last]
    bs = [np.zeros(n, "int16") for _ in last]
    for s in range(MIN_REF, P):
        if all(L < s for L in last):
            break
        win = y[max(0, s - MAX_REF):s]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(win, axis=0)
        ref[np.isfinite(win).sum(0) < MIN_REF] = np.nan
        a = y[s:] - ref
        fin = np.isfinite(a)
        cs = np.cumsum(np.where(fin, a, 0), axis=0)
        cn = np.cumsum(fin, axis=0)
        for di, L in enumerate(last):
            if L < s:
                continue
            m = np.where(cn[L - s] > 0, cs[L - s] / np.maximum(cn[L - s], 1), np.nan).astype("float32")
            better = np.isfinite(m) & (np.isnan(best[di]) | (m < best[di]))
            best[di] = np.where(better, m, best[di])
            bn[di] = np.where(better, cn[L - s], bn[di])
            bs[di] = np.where(better, s, bs[di])
    return best, bn, bs


def tile_job(job: tuple[int, int]) -> dict | None:
    """One 12.8 km cell. Every report date is processed on its own, using only the passes on or before it (so a date gives the
    same result whatever later dates are in the run). Phase "A": area correction from all pixels, flag pixels that show a
    drop, second correction from the unflagged ("stable") pixels only; returns the correction tables. Phase "B": final
    correction (borrowed from neighbour cells where a cell has too few stable pixels), sustained-drop z per track, cached."""
    ci, cj = job
    g = _G
    phase = g["phase"]
    t0 = time.time()
    H, W = g["shape"]
    r0, c0 = ci * CELL, cj * CELL
    h, w = min(CELL, H - r0), min(CELL, W - c0)
    hr0, hc0, hr1, hc1 = max(r0 - HALO, 0), max(c0 - HALO, 0), min(r0 + h + HALO, H), min(c0 + w + HALO, W)
    hwin = Window(hc0, hr0, hc1 - hc0, hr1 - hr0)
    with rasterio.open(g["mask"]) as m:
        mk = m.read(1, window=hwin) == 1
    core = (slice(r0 - hr0, r0 - hr0 + h), slice(c0 - hc0, c0 - hc0 + w))
    cm = np.zeros(mk.shape, bool)
    cm[core] = mk[core]
    rr, cc = np.nonzero(cm)                              # crop pixels of the tile core, in halo coordinates
    n = len(rr)
    if n == 0:
        return None
    dates = g["dates"]
    D, T = len(dates), len(g["tracks"])
    zc = np.full((D, T, n), np.nan, "float32")           # cache: z, passes after the start, start day, last used pass, low level
    nc = np.zeros((D, T, n), "int8")
    sc = np.full((D, T, n), -1, "int16")
    lz = np.full((D, T, n), np.nan, "float32")
    lastday = np.full((D, T), -1, "int16")
    qa, tables, stables = [], {}, {}
    if phase == "B":
        st_file = np.load(f"{g['cache']}/stable_{ci:02d}_{cj:02d}.npz")
    for t, files in g["passes"].items():
        pdates = [f[-14:-4] for f in files]
        P = len(files)
        x = np.full((P, n), np.nan, "float32")
        for k, f in enumerate(files):
            with rasterio.open(f) as s:
                x[k] = smooth_vh(s.read(2, window=hwin), mk, rr, cc)
        valid_share = np.isfinite(x).mean(1)
        day = np.array([(pd.Timestamp(d) - EPOCH).days for d in pdates], "int16")
        last = [int(np.searchsorted(pdates, d, side="right")) - 1 for d in dates]   # index of the latest pass <= date
        key, anom_full = None, None
        ti = g["tracks"].index(t)
        tables[t] = [None] * D
        for di, L in enumerate(last):
            if L < MIN_REF:
                continue
            usual = float(np.median(valid_share[:L + 1]))      # usual valid count of this track in this cell, passes <= date only
            if usual < 0.02:                                    # track does not cover this cell
                continue
            ign = valid_share[:L + 1] < usual * (1 - HOLE_TOL)  # step 1: pass covers > 2 % less than usual (relative)
            pre = np.array([d < CORR_REF_END for d in pdates[:L + 1]])
            pre_idx = np.flatnonzero(pre)
            k_ = tuple(ign[pre_idx])
            if k_ != key:                                       # the early-pass yardstick only changes if its ignored set does
                key = k_
                xp = x.copy()
                xp[pre_idx[ign[pre_idx]]] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    own_all = np.nanmedian(xp[pre_idx], axis=0)
                    own_all[np.isfinite(xp[pre_idx]).sum(0) < MIN_REF] = np.nan
                    anom_full = x - own_all
                    if len(pre_idx) > MIN_REF:                  # leave-one-out for the early passes themselves
                        for k in pre_idx:
                            others = xp[pre_idx[pre_idx != k]]
                            own = np.nanmedian(others, axis=0)
                            own[np.isfinite(others).sum(0) < MIN_REF] = np.nan
                            anom_full[k] = x[k] - own
            anom = anom_full[:L + 1].copy()
            anom[ign] = np.nan
            xs = x[:L + 1].copy()
            xs[ign] = np.nan
            fin_a = np.isfinite(anom)
            corr1 = np.array([np.median(anom[k][fin_a[k]]) if fin_a[k].sum() >= MIN_CORR_PX else 0.0 for k in range(L + 1)], "float32")
            if phase == "A":
                best, _, _ = sustained(xs - corr1[:, None], pdates[:L + 1], [L])
                stable = ~(best[0] / g["noise"][t] <= STABLE_Z)  # NaN (no z) counts as stable; flagged = shows a drop at this date
                nst = np.array([int((stable & fin_a[k]).sum()) for k in range(L + 1)])
                corr2 = np.array([np.median(anom[k][stable & fin_a[k]]) if nst[k] >= MIN_STABLE else np.nan for k in range(L + 1)], "float32")
                tables[t][di] = (corr1, corr2, nst, float(1 - stable.mean()))
                stables[f"{t}_{di}"] = stable
                continue
            corr = g["corr"][(ci, cj)][t][di]                   # final correction decided in the main process
            y = xs - corr[:, None]
            best, bn, bs = sustained(y, pdates[:L + 1], [L])
            zc[di, ti] = best[0] / g["noise"][t]
            nc[di, ti] = np.where(np.isfinite(best[0]), bn[0], 0)
            sc[di, ti] = np.where(np.isfinite(best[0]), day[bs[0]], -1)
            used = np.flatnonzero(~ign)
            lastday[di, ti] = day[used[-1]] if len(used) else -1   # last USED pass: an ignored (holey) pass has not "looked"
            if len(used) >= MIN_REF:                            # test rule: pixel mean level vs the cell's stable pixels
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean_lvl = np.nanmean(y[used], axis=0)
                ref = mean_lvl[st_file[f"{t}_{di}"] & np.isfinite(mean_lvl)]
                if len(ref) >= MIN_STABLE:
                    med = np.median(ref)
                    spread = 1.4826 * np.median(np.abs(ref - med))
                    lz[di, ti] = (mean_lvl - med) / max(spread, 1e-3)
            if di == D - 1:                                     # pass QA from the last (largest) date
                for k in range(L + 1):
                    qa.append((f"{ci}_{cj}", t, pdates[k], n, int(np.isfinite(xs[k]).sum()), float(valid_share[k]), usual,
                               bool(ign[k]), float(corr[k]), float(corr1[k])))
    if phase == "A":
        np.savez(f"{g['cache']}/stable_{ci:02d}_{cj:02d}.npz", **stables)
        return {"tables": tables, "cell": (ci, cj), "secs": time.time() - t0}
    rg, cg = hr0 + rr, hc0 + cc                          # global coordinates of the crop pixels
    np.savez(f"{g['cache']}/cell_{ci:02d}_{cj:02d}.npz", rg=rg.astype("int32"), cg=cg.astype("int32"), z=zc, n_after=nc,
             start_day=sc, last_day=lastday, low_z=lz, dates=np.array(dates), tracks=np.array(g["tracks"]))
    return {"qa": qa, "cell": (ci, cj), "n": n, "secs": time.time() - t0,
            "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def combine_tracks(z: np.ndarray, start_day: np.ndarray, last_day: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Step 6: one Z per pixel from the per-track z (tracks x pixels, NaN = track does not see the pixel), and the mask of
    the tracks that VOTED for it (used for the final / provisional status).
    mean  = mean of z over every track that sees the pixel (all vote).
    min   = the strongest (lowest) track decides (it alone votes).
    fresh = the lowest-z track decides when its drop started (day d0); only tracks whose latest USED pass is on or after
            d0 vote (mean of z over them; the lowest track always counts), so a track that has not looked since before
            the drop does not dilute it, while one that looked after it and saw nothing still argues against."""
    fin = np.isfinite(z)
    cnt = fin.sum(0)
    low = np.argmin(np.where(fin, z, np.inf), 0)
    with np.errstate(all="ignore"):
        if mode == "min":
            vote = np.zeros_like(fin)
            vote[low, np.arange(z.shape[1])] = True
            return np.where(cnt > 0, np.nanmin(np.where(fin, z, np.inf), 0), np.nan), vote & fin
        if mode == "fresh":
            d0 = np.take_along_axis(start_day, low[None], 0)[0]
            vote = fin & (last_day[:, None] >= d0[None])
            vote[low, np.arange(z.shape[1])] = True
            vote &= fin
            return np.where(cnt > 0, np.where(vote, z, 0).sum(0) / np.maximum(vote.sum(0), 1), np.nan), vote
        return np.where(cnt > 0, np.where(fin, z, 0).sum(0) / np.maximum(cnt, 1), np.nan), fin


def combine_job(ci_cj: tuple[int, int]) -> None:
    """Steps 6-8 for one cell from its cache: combine tracks, classify, keep final-harvested pixels, write the memmaps.
    Final = at least one VOTING track whose own z is at or below the harvested limit has n_after >= 2 (two or more passes
    at or after the start of its drop); a harvested pixel without that is provisional."""
    ci, cj = ci_cj
    g = _G
    H, W = g["shape"]
    f = f"{g['cache']}/cell_{ci:02d}_{cj:02d}.npz"
    if not os.path.exists(f):
        return
    c = dict(np.load(f))                                 # read each array once (NpzFile re-reads on every access)
    cdates = list(c["dates"])
    D = len(g["dates"])
    zmm = np.memmap(g["zfile"], "int16", "r+", shape=(D, H, W))
    smm = np.memmap(g["sfile"], "uint8", "r+", shape=(D, H, W))
    rg, cg = c["rg"], c["cg"]
    n = len(rg)
    final_state = np.zeros(n, bool)
    for di, d in enumerate(g["dates"]):
        k = cdates.index(d)
        Z, vote = combine_tracks(c["z"][k], c["start_day"][k], c["last_day"][k], g["combine"])
        fin_vote = (vote & (c["z"][k] <= g["z_h"]) & (c["n_after"][k] >= 2)).any(0)
        harv = Z <= g["z_h"]                             # NaN compares False
        status = np.full(n, STANDING, "uint8")
        status[(Z > g["z_h"]) & (Z <= g["z_d"])] = DOUBTFUL
        status[harv] = PROVISIONAL
        status[np.isnan(Z)] = NOUSE
        final_state |= harv & fin_vote
        status[final_state] = FINAL                      # a final-harvested pixel stays harvested at later dates
        if g.get("low_limit") is not None:               # test rule: low since the start (a separate status 6)
            lz = c["low_z"][k]
            cntl = np.isfinite(lz).sum(0)
            lowz = np.where(cntl > 0, np.nansum(np.where(np.isfinite(lz), lz, 0), 0) / np.maximum(cntl, 1), np.nan)
            status[(lowz <= g["low_limit"]) & (status <= DOUBTFUL)] = LOW
        zmm[di, rg, cg] = np.where(np.isfinite(Z), np.clip(np.round(Z * 100), -32767, 32767), -32768).astype("int16")
        smm[di, rg, cg] = status


# ----------------------------------------------------------------------------------------------- map clean-up
def write_tif(path: Path, arr: np.ndarray, profile: dict, nodata: int) -> None:
    with rasterio.open(path, "w", **{**profile, "dtype": str(arr.dtype), "nodata": nodata, "count": 1, "compress": "deflate",
                                     "NUM_THREADS": "4"}) as dst:
        dst.write(arr, 1)


def smooth_map(harv: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """Step 9a. Returns uint8: 0 outside the mask, 1 standing, 2 harvested. Every mode only looks at crop pixels.
    none      = no smoothing (the sieve of step 9b is the only clean-up).
    majority3 = sliding 3 x 3 majority: each crop pixel takes the majority of the crop pixels in its own window, a tie keeps its own value.
    openclose = binary opening then closing with a 3 x 3 window restricted to crop pixels (removes one-pixel spurs, fills one-pixel holes).
    blockN    = (old, for comparison only) the whole N x N block of the grid takes its majority: it destroys the field shape."""
    H, W = mask.shape
    one = np.ones((3, 3), "uint8")
    cnt = lambda a: ndimage.convolve(a.astype("uint8"), one, output=np.uint8, mode="constant")  # noqa: E731
    if mode == "none":
        h = harv
    elif mode == "majority3":
        nh, nc = cnt(harv), cnt(mask)
        h = np.where(2 * nh.astype("int16") == nc, harv, 2 * nh.astype("int16") > nc) & mask
    elif mode == "openclose":
        nc = cnt(mask)
        erode = lambda x: x & (cnt(x) == nc)                      # keeps a pixel only if all crop pixels around it are set  # noqa: E731
        dilate = lambda x: mask & (cnt(x) > 0)                    # noqa: E731
        h = erode(dilate(dilate(erode(harv))))                    # opening, then closing
    elif mode.startswith("block"):
        bsz = int(mode[5:])
        ph, pw = -H % bsz, -W % bsz
        mp, hp = np.pad(mask, ((0, ph), (0, pw))), np.pad(harv, ((0, ph), (0, pw)))
        blk = lambda a: a.reshape((H + ph) // bsz, bsz, (W + pw) // bsz, bsz)  # noqa: E731
        bh = 2 * blk(hp).sum((1, 3), dtype="int16") > blk(mp).sum((1, 3), dtype="int16")
        h = (blk(mp) & bh[:, None, :, None]).reshape(H + ph, W + pw)[:H, :W]
    else:
        raise SystemExit(f"unknown --smooth {mode}")
    return np.where(mask, np.where(h, 2, 1), 0).astype("uint8")


def patch_rule(harv: np.ndarray, z: np.ndarray, min_ac: float, z_lim: float, deep_ac: float | None = None, deep_z: float = PATCH_DEEP_Z) -> np.ndarray:
    """Pixels of the 4-connected harvested patches that are >= min_ac acres with median Z <= z_lim (z = int16 Z x 100).
    Optional second branch (off unless deep_ac is given): or >= deep_ac acres with median Z <= deep_z (small but very deep drops)."""
    lab, nl = ndimage.label(harv)                        # 4-connected, as the sieve
    idx = np.flatnonzero(harv.ravel())
    lv = lab.ravel()[idx]
    del lab
    cnt = np.bincount(lv, minlength=nl + 1)
    zv = z.ravel()[idx].astype("float32") / 100.0
    zv[z.ravel()[idx] == -32768] = np.nan
    med = np.full(nl + 1, np.nan)
    sr = pd.Series(zv).groupby(lv).median()
    med[sr.index.values] = sr.values
    ok = (cnt * ACRE >= min_ac) & (med <= z_lim)
    if deep_ac is not None:
        ok |= (cnt * ACRE >= deep_ac) & (med <= deep_z)
    rule = np.zeros(harv.size, bool)
    rule[idx] = ok[lv]
    return rule.reshape(harv.shape)


def clean_job(args: tuple) -> dict:
    """Write the four rasters of one date and return its acre numbers (runs in its own process)."""
    di, date, zfile, sfile, D, shape, mask_path, out_dir, stem, tag, prof, smooth, write, patch = args
    H, W = shape
    status = np.memmap(sfile, "uint8", "r", shape=(D, H, W))[di]
    with rasterio.open(mask_path) as m:
        mask = m.read(1) == 1
    z = np.where(mask, np.memmap(zfile, "int16", "r", shape=(D, H, W))[di], -32768).astype("int16")   # outside the mask: nodata
    raw = np.where((status == PROVISIONAL) | (status == FINAL), 82, 81).astype("uint8")
    raw[~mask] = 0
    # step 9a: shape-keeping smoothing of the raw map (crop pixels only); see smooth_map
    cls = smooth_map(raw == 82, mask, smooth)
    # step 9b: sieve specks of either class smaller than 0.5 acre, never touching pixels outside the mask
    sv = sieve(cls, SIEVE_PX, connectivity=4, mask=mask.astype("uint8"))
    clean = np.where(mask, np.where(sv == 2, 82, 81), 0).astype("uint8")
    if patch is not None:                                # delivery rule R1: which cleaned patches pass (saved for run_delivery)
        np.save(out_dir / "_scratch" / f"rule_{di}.npy", patch_rule(clean == 82, z, *patch))
    p = out_dir / f"{stem}_harvest_{date}_{tag}.tif"
    jobs = [(p, clean, 0)]
    if write:                                            # write=False: only the cleaned map (used by tests of variants)
        jobs += [(out_dir / f"{stem}_raw_{date}_{tag}.tif", raw, 0), (out_dir / f"{stem}_z_{date}_{tag}.tif", z, -32768),
                 (out_dir / f"{stem}_status_{date}_{tag}.tif", np.asarray(status), 0)]   # 0 = outside the mask = nodata
    with ThreadPoolExecutor(len(jobs)) as tp:            # deflate compression releases the GIL: the files are written in parallel
        list(tp.map(lambda j: write_tif(j[0], j[1], prof, j[2]), jobs))
    if write:
        write_qml(p, CLASS_STYLE)
    n = int(mask.sum())
    row = {"report_date": date, "cane_acres": n * ACRE, "harvested_acres_raw": int((raw == 82).sum()) * ACRE,
           "harvested_acres_clean": int((clean == 82).sum()) * ACRE,
           "doubtful_acres": int((status == DOUBTFUL).sum()) * ACRE, "provisional_acres": int((status == PROVISIONAL).sum()) * ACRE,
           "final_acres": int((status == FINAL).sum()) * ACRE, "nodata_acres": int((status == NOUSE).sum()) * ACRE}
    row["harvested_pct_clean"] = 100 * row["harvested_acres_clean"] / row["cane_acres"]
    return {"row": row, "clean_path": str(p), "raw_acres_in_blocks": None}


def field_table(field_px: np.ndarray, mask: np.ndarray, clean_paths: list[str], zfile: str, sfile: str, shape: tuple, dates: list, deliv_paths: list, review_paths: list) -> pd.DataFrame:
    """Per field and date: pixels, share harvested (cleaned map), share doubtful, median Z."""
    flat = np.flatnonzero(mask.ravel())
    if len(flat) != len(field_px):
        raise SystemExit(f"field array has {len(field_px)} values but the mask has {len(flat)} crop pixels")
    D, (H, W) = len(dates), shape
    zmm = np.memmap(zfile, "int16", "r", shape=(D, H, W)).reshape(D, -1)
    smm = np.memmap(sfile, "uint8", "r", shape=(D, H, W)).reshape(D, -1)
    rows = []
    for di, d in enumerate(dates):
        with rasterio.open(clean_paths[di]) as s:
            clean = s.read(1).ravel()[flat] == 82
        with rasterio.open(deliv_paths[di]) as sr:
            deliv = sr.read(1).ravel()[flat] == 82
        with rasterio.open(review_paths[di]) as sr:
            rev3 = sr.read(1).ravel()[flat] == 3
        zv = zmm[di][flat]
        df = pd.DataFrame({"field": field_px, "harv": clean, "deliv": deliv, "rev3": rev3, "doubt": smm[di][flat] == DOUBTFUL,
                           "z": np.where(zv == -32768, np.nan, zv / 100.0).astype("float32")})
        grp = df.groupby("field")
        t = pd.DataFrame({"pixels": grp.size(), "share_harvested": grp.harv.mean(), "share_doubtful": grp.doubt.mean(),
                          "share_delivered": grp.deliv.mean(), "share_review3": grp.rev3.mean(), "median_z": grp.z.median()})
        t.insert(0, "report_date", d)
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------------------------- main
def prepare(cfg: dict, area: str, dates: list, cells: str | None) -> dict:
    """Paths, pass lists, noise and the list of cells (biggest first) for one run."""
    aoi = cfg["aoi"]
    interim, raw = Path(cfg["paths"]["interim"]), Path(cfg["paths"]["raw"])
    mask_path = interim / f"{aoi}_cane_mask_{area}.tif"
    with rasterio.open(mask_path) as m:
        H, W = m.height, m.width
        profile = {k: m.profile[k] for k in ("driver", "width", "height", "crs", "transform", "tiled", "blockxsize", "blockysize")}
        mk_all = m.read(1)
    noise_t = pd.read_csv(ROOT / cfg.get("drop_noise_csv", NOISE_CSV.format(aoi=aoi)), dtype={"track": str})
    noise_t = noise_t[noise_t.level == "5x5"].set_index("track").rsd
    passes = {}
    for t in cfg["s1_tracks"]:
        fs = sorted(glob.glob(str(raw / "s1" / f"{aoi}_s1_ro{int(t):03d}_*.tif")), key=lambda f: f[-14:-4])
        passes[f"{int(t):03d}"] = [f for f in fs if f[-14:-4] <= dates[-1]]
    rs, cs_ = range(-(-H // CELL)), range(-(-W // CELL))
    if cells:
        rpart, cpart = cells.split(",")
        rs, cs_ = range(*map(int, rpart.split(":"))), range(*map(int, cpart.split(":")))
    size = {(i, j): int(mk_all[i * CELL:(i + 1) * CELL, j * CELL:(j + 1) * CELL].sum()) for i in rs for j in cs_}
    jobs = sorted((j for j in size if size[j] > 0), key=lambda j: -size[j])   # biggest first: no long cell left at the end
    return {"aoi": aoi, "interim": interim, "mask": str(mask_path), "H": H, "W": W, "profile": profile, "passes": passes,
            "noise": {t: float(noise_t[t]) for t in passes}, "tracks": sorted(passes), "jobs": jobs, "dates": dates}


def resolve_corrections(tables: dict, D: int) -> dict:
    """Final area correction per cell, track, report date and pass: the stable-pixel median (corr2); a cell with fewer than
    MIN_STABLE stable pixels in that pass borrows the median of the neighbouring cells (8-neighbourhood, same track, date and
    pass) that have one; if there is none it keeps the all-pixel correction (corr1)."""
    final = {}
    for (ci, cj), tt in tables.items():
        final[(ci, cj)] = {}
        for t, per_date in tt.items():
            final[(ci, cj)][t] = [None] * D
            for di, v in enumerate(per_date):
                if v is None:
                    continue
                c1, c2 = v[0], v[1]
                c = c2.copy()
                for k in np.flatnonzero(np.isnan(c2)):
                    nb = []
                    for a in (-1, 0, 1):
                        for b in (-1, 0, 1):
                            o = tables.get((ci + a, cj + b), {}).get(t)
                            if (a or b) and o is not None and o[di] is not None and k < len(o[di][1]):
                                nb.append(o[di][1][k])
                    nb = [u for u in nb if np.isfinite(u)]
                    c[k] = np.median(nb) if nb else c1[k]
                final[(ci, cj)][t][di] = c
    return final


def run_tiles(ctx: dict, cache: Path, workers: int) -> tuple[pd.DataFrame, dict]:
    """Stage 1 (slow part), two passes over the cells: A = area correction (all pixels, then stable pixels only),
    B = sustained-drop z per cell and track for every report date, cached in `cache`."""
    cache.mkdir(parents=True, exist_ok=True)
    base = {"shape": (ctx["H"], ctx["W"]), "mask": ctx["mask"], "dates": ctx["dates"], "passes": ctx["passes"], "noise": ctx["noise"],
            "tracks": ctx["tracks"], "cache": str(cache)}
    t0 = time.time()
    tables = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({**base, "phase": "A"},)) as ex:
        for r in ex.map(tile_job, ctx["jobs"], chunksize=1):
            if r:
                tables[r["cell"]] = r["tables"]
    t_a = time.time() - t0
    final = resolve_corrections(tables, len(ctx["dates"]))
    print(f"phase A (correction tables) {t_a:.0f}s", flush=True)
    qa, secs, rss = [], [], []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({**base, "phase": "B", "corr": final},)) as ex:
        for k, r in enumerate(ex.map(tile_job, [j for j in ctx["jobs"] if j in tables], chunksize=1)):
            if r:
                qa += r["qa"]; secs.append(r["secs"]); rss.append(r["maxrss_mb"])
            if k % 40 == 0:
                print(f"  cell {k + 1}/{len(tables)}  {time.time() - t0:.0f}s", flush=True)
    q = pd.DataFrame(qa, columns=["cell", "track", "date", "n_crop", "n_valid", "valid_share", "usual_share", "ignored", "corr_db", "corr_all_px_db"])
    flagged = [(f"{c[0]}_{c[1]}", t, di, v[3]) for c, tt in tables.items() for t, pv in tt.items() for di, v in enumerate(pv) if v is not None]
    q.to_parquet(cache / "pass_qa_cells.parquet")
    pd.DataFrame(flagged, columns=["cell", "track", "date_index", "share_flagged"]).to_parquet(cache / "flagged_cells.parquet")
    st = {"secs": time.time() - t0, "phase_a": t_a, "mean_cell": float(np.mean(secs)), "rss_max": max(rss), "rss_med": float(np.median(rss))}
    print(f"tile stage {st['secs']:.0f}s; worker peak RSS max {st['rss_max']:.0f} MB (median {st['rss_med']:.0f} MB)", flush=True)
    return q, st


def run_combine(ctx: dict, cache: Path, mode: str, z_h: float, z_d: float, dates: list, scratch: Path, workers: int, low_limit: float | None = None) -> tuple[str, str]:
    """Stage 2 (fast): combine the cached track results into Z and status for `dates` (a subset / the same dates as the cache)."""
    scratch.mkdir(parents=True, exist_ok=True)
    H, W, D = ctx["H"], ctx["W"], len(dates)
    zfile, sfile = str(scratch / "z.dat"), str(scratch / "status.dat")
    np.memmap(zfile, "int16", "w+", shape=(D, H, W)).flush()     # new files are all zeros (sparse): no slow fill
    np.memmap(sfile, "uint8", "w+", shape=(D, H, W)).flush()
    g = {"shape": (H, W), "dates": dates, "cache": str(cache), "combine": mode, "z_h": z_h, "z_d": z_d, "zfile": zfile, "sfile": sfile, "low_limit": low_limit}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(g,)) as ex:
        list(ex.map(combine_job, ctx["jobs"], chunksize=2))
    return zfile, sfile


def pass_qa(q: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for (t, d), gq in q.groupby(["track", "date"]):
        ok = gq[~gq.ignored]
        rows.append({"track": t, "date": d, "crop_px_in_footprint": int(gq.n_crop.sum()),
                     "crop_coverage": gq.n_valid.sum() / gq.n_crop.sum(),
                     "usual_coverage": (gq.usual_share * gq.n_crop).sum() / gq.n_crop.sum(),
                     "cells": len(gq), "cells_ignored_holes": int(gq.ignored.sum()),
                     "corr_median_db": float(ok.corr_db.median()),
                     "corr_change_median_db": float((ok.corr_db - ok.corr_all_px_db).abs().median()),
                     "corr_change_max_db": float((ok.corr_db - ok.corr_all_px_db).abs().max()),
                     "corr_spread_cells_db": float(ok.corr_db.quantile(.75) - ok.corr_db.quantile(.25))})
    pq = pd.DataFrame(rows).sort_values(["track", "date"]).reset_index(drop=True)
    pq["jump_db"] = pq.groupby("track").corr_median_db.diff()
    pq["flag"] = (pq.jump_db.abs() > 0.5) | (pq.cells_ignored_holes > 0) | (pq.usual_coverage - pq.crop_coverage > 0.02)
    pq.round(4).to_csv(out, index=False)
    return pq


def run_clean(ctx: dict, zfile: str, sfile: str, dates: list, out_dir: Path, stem: str, tag: str, smooth: str, write: bool, workers: int, patch: tuple | None = None) -> list:
    cj = [(di, d, zfile, sfile, len(dates), (ctx["H"], ctx["W"]), ctx["mask"], out_dir, stem, tag, ctx["profile"], smooth, write, patch)
          for di, d in enumerate(dates)]
    with ProcessPoolExecutor(min(len(dates), workers)) as ex:
        return list(ex.map(clean_job, cj))


def run_delivery(ctx: dict, res: list, sfile: str, dates: list, out_dir: Path, stem: str, tag: str, patch_on: bool) -> list:
    """Delivery rule R1 per report date (in date order). delivered = cleaned harvested patches that pass the rule, plus pixels
    delivered at the previous date that are still harvested in this cleaned map. Writes delivery_<date> (81 / 82 / 0 + style)
    and review_<date> (0 outside, 1 standing, 2 doubtful band not harvested, 3 harvested but removed by the patch rule,
    4 delivered, status provisional or majority-added, 5 delivered, status final) and returns the acres per date."""
    H, W, D = ctx["H"], ctx["W"], len(dates)
    with rasterio.open(ctx["mask"]) as m:
        mask = m.read(1) == 1
    prev, rows, paths = None, [], []
    for di, d in enumerate(dates):
        with rasterio.open(res[di]["clean_path"]) as sr:
            clean = sr.read(1) == 82
        status = np.memmap(sfile, "uint8", "r", shape=(D, H, W))[di]
        rule = np.load(out_dir / "_scratch" / f"rule_{di}.npy") if patch_on else clean
        deliv = clean & rule
        if prev is not None:
            deliv |= prev & clean                        # earlier delivered, still harvested now (no blind carry-over)
        prev = deliv
        review = np.zeros((H, W), "uint8")
        review[mask] = 1
        review[mask & (status == DOUBTFUL) & ~clean] = 2
        review[clean & ~deliv] = 3
        review[deliv] = np.where(status[deliv] == FINAL, 5, 4)
        delivery = np.where(mask, np.where(deliv, 82, 81), 0).astype("uint8")
        pd_, pr_ = out_dir / f"{stem}_delivery_{d}_{tag}.tif", out_dir / f"{stem}_review_{d}_{tag}.tif"
        prof = ctx["profile"]
        with ThreadPoolExecutor(2) as tp:
            list(tp.map(lambda j: write_tif(j[0], j[1], prof, 0), [(pd_, delivery), (pr_, review)]))
        write_qml(pd_, CLASS_STYLE)
        row = {"delivered_acres": int(deliv.sum()) * ACRE}
        row.update({f"review{k}_acres": int((review == k).sum()) * ACRE for k in range(1, 6)})
        rows.append(row)
        paths.append((str(pd_), str(pr_)))
    return rows, paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("area"); ap.add_argument("dates", nargs="+")
    ap.add_argument("--combine", choices=("mean", "min", "fresh"), help="how the tracks are combined into Z (default: config drop_combine)")
    ap.add_argument("--z-harvested", type=float); ap.add_argument("--z-doubtful", type=float)
    ap.add_argument("--smooth", choices=("none", "majority3", "openclose", "block5"), help="step 9a clean-up (default: config drop_smooth)")
    ap.add_argument("--low-limit", type=float, help="TEST: also mark pixels that are low since the start (status 6) at this robust z or below")
    ap.add_argument("--no-patch-rule", action="store_true", help="delivery map = cleaned map (no patch rule)")
    ap.add_argument("--patch-min-ac", type=float); ap.add_argument("--patch-z", type=float)
    ap.add_argument("--patch-deep-ac", type=float, help="optional 2nd branch: also keep patches of this many acres with median Z <= --patch-deep-z")
    ap.add_argument("--patch-deep-z", type=float)
    ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--cells")
    ap.add_argument("--out-dir"); ap.add_argument("--tag", default="v1")
    ap.add_argument("--cache-dir", help="per-cell cache of the slow stage (default data/interim/<aoi>_<area>_drop_cache)")
    ap.add_argument("--reuse-cache", action="store_true", help="skip the slow stage and use the cache (its dates must include the given dates)")
    a = ap.parse_args()
    t_all = time.time()
    os.chdir(ROOT)
    cfg = yaml.safe_load(open(a.config))
    aoi, area, dates = cfg["aoi"], a.area, sorted(a.dates)
    smooth = a.smooth or cfg.get("drop_smooth", DEFAULT_SMOOTH)
    mode = a.combine or cfg.get("drop_combine", DEFAULT_COMBINE)
    z_h = a.z_harvested if a.z_harvested is not None else cfg.get("drop_z_harvested", LIMITS[mode][0])
    z_d = a.z_doubtful if a.z_doubtful is not None else cfg.get("drop_z_doubtful", LIMITS[mode][1])
    stem = f"{aoi}_{area}_drop"
    out_dir = Path(a.out_dir) if a.out_dir else Path("outputs") / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = prepare(cfg, area, dates, a.cells)
    cache = Path(a.cache_dir) if a.cache_dir else ctx["interim"] / f"{stem}_cache"
    print(f"{len(ctx['jobs'])} cells, dates {dates}, combine={mode}, limits harvested <= {z_h}, doubtful <= {z_d}, workers {a.workers}", flush=True)
    if a.reuse_cache:
        q, st = pd.read_parquet(cache / "pass_qa_cells.parquet"), {"secs": 0.0, "mean_cell": float("nan")}
    else:
        q, st = run_tiles(ctx, cache, a.workers)
    pq = pass_qa(q, out_dir / f"{stem}_pass_qa_{a.tag}.csv")
    print(pq.round(3).to_string(), flush=True)
    t0 = time.time()
    scratch = out_dir / "_scratch"
    zfile, sfile = run_combine(ctx, cache, mode, z_h, z_d, dates, scratch, a.workers, a.low_limit)
    t_comb = time.time() - t0
    t0 = time.time()
    p_min = a.patch_min_ac if a.patch_min_ac is not None else cfg.get("drop_patch_min_ac", PATCH_MIN_AC)
    p_z = a.patch_z if a.patch_z is not None else cfg.get("drop_patch_z", PATCH_Z)
    p_dac = a.patch_deep_ac if a.patch_deep_ac is not None else cfg.get("drop_patch_deep_ac")
    p_dz = a.patch_deep_z if a.patch_deep_z is not None else cfg.get("drop_patch_deep_z", PATCH_DEEP_Z)
    res = run_clean(ctx, zfile, sfile, dates, out_dir, stem, a.tag, smooth, True, a.workers,
                    None if a.no_patch_rule else (p_min, p_z, p_dac, p_dz))
    t_clean = time.time() - t0
    t0 = time.time()
    drows, dpaths = run_delivery(ctx, res, sfile, dates, out_dir, stem, a.tag, not a.no_patch_rule)
    t_deliv = time.time() - t0
    summ = pd.concat([pd.DataFrame([r["row"] for r in res]), pd.DataFrame(drows)], axis=1)
    summ["last_pass_used"] = summ.report_date.map(
        {d: "; ".join(f"{t}:{max([f[-14:-4] for f in fs if f[-14:-4] <= d], default='-')}" for t, fs in ctx["passes"].items()) for d in dates})
    summ["combine"], summ["z_harvested"], summ["z_doubtful"] = mode, z_h, z_d
    summ.round(3).to_csv(out_dir / f"{stem}_summary_{a.tag}.csv", index=False)
    print(summ.round(3).to_string(), flush=True)

    # field table (full-area runs only)
    field_file = ctx["interim"] / f"{aoi}_field_px_{area}.npy"
    if field_file.exists() and not a.cells and not a.out_dir:
        with rasterio.open(ctx["mask"]) as m:
            mask = m.read(1) == 1
        ft = field_table(np.load(field_file), mask, [r["clean_path"] for r in res], zfile, sfile, (ctx["H"], ctx["W"]), dates, [x[0] for x in dpaths], [x[1] for x in dpaths])
        ft.to_parquet(ctx["interim"] / f"{aoi}_field_drop.parquet", index=False)
        print(f"field table {len(ft)} rows", flush=True)
    for f in scratch.iterdir():
        f.unlink()
    scratch.rmdir()
    print(f"total {time.time() - t_all:.0f}s; tile stage {st['secs']:.0f}s; combine {t_comb:.0f}s; clean {t_clean:.0f}s; delivery {t_deliv:.0f}s", flush=True)


if __name__ == "__main__":
    main()
