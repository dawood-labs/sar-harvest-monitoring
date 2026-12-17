"""One table with everything known about every crop-mask pixel of an area: radar results, radar levels, optical.

Why: to decide the state of a pixel (standing crop or not) the radar model, the plain radar level and the optical
picture have to be looked at side by side, and the same table is used for the checks and for the final layer.
Reads only crop-mask pixels, tile by tile, in parallel threads.

Usage: python src/pixel_table.py <config.yaml> <area> <run_tag:report_date> [<run_tag:report_date> ...]
       e.g. python src/pixel_table.py configs/config_<aoi>.yaml full _ro062:2026-11-30 _ro135:2026-11-26
Output: data/interim/<aoi>_pixel_table_<area>.parquet
        row, col; per run: pred (81 / 82) and prob (0-100); per track: first and last VH and VV (dB) and the mean
        of the first two passes; per Sentinel-2 file: ndvi and clear score (0-100)
"""
from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window

from resources import workers

TILE = 2048
log = logging.getLogger("pixel_table")


def main(cfg_path: str, area: str, *runs: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(cfg_path))
    aoi, raw = cfg["aoi"], Path(cfg["paths"]["raw"])
    mask_file = Path(cfg["paths"]["interim"]) / f"{aoi}_cane_mask_{area}.tif"
    s1 = {}
    for f in sorted((raw / "s1").glob(f"{aoi}_s1_ro*.tif")):
        s1.setdefault(f.stem.split("_")[2][2:], []).append(f)             # track -> files in date order
    s2 = sorted((raw / "s2").glob(f"{aoi}_s2_*.tif"))
    preds = {}
    for r in runs:
        tag, date = r.split(":")
        out = Path("outputs") / f"{aoi}_{area}{tag}"
        preds[tag.strip("_")] = (out / f"{aoi}_{area}_sar_harvest_{date}_v1.tif", out / f"{aoi}_{area}_sar_probability_{date}_v1.tif")
    with rasterio.open(mask_file) as m:
        H, W = m.height, m.width
    tiles = [(r0, c0) for r0 in range(0, H, TILE) for c0 in range(0, W, TILE)]

    def one(rc):
        r0, c0 = rc
        win = Window(c0, r0, min(TILE, W - c0), min(TILE, H - r0))
        with rasterio.open(mask_file) as m:
            inside = m.read(1, window=win) == 1
        if not inside.any():
            return None
        rows, cols = np.nonzero(inside)
        d = {"row": (rows + r0).astype("int32"), "col": (cols + c0).astype("int32")}
        for name, (pf, qf) in preds.items():
            with rasterio.open(pf) as r:
                d[f"pred_{name}"] = r.read(1, window=win)[inside]
            with rasterio.open(qf) as r:
                d[f"prob_{name}"] = r.read(1, window=win)[inside]
        for track, files in s1.items():
            stack = []
            for f in files:
                with rasterio.open(f) as r:
                    a = r.read([1, 2], window=win)[:, inside].astype("float32")
                    a[a == r.nodata] = np.nan
                stack.append(a / 100.0)
            a = np.stack(stack)                                           # (passes, 2, pixels), band 0 = VV, 1 = VH
            d[f"vh_first_{track}"] = np.nanmean(a[:2, 1], axis=0) if len(a) > 1 else a[0, 1]
            d[f"vh_last_{track}"], d[f"vv_last_{track}"] = a[-1, 1], a[-1, 0]
            d[f"vh_max_{track}"], d[f"vh_min_{track}"] = np.nanmax(a[:, 1], axis=0), np.nanmin(a[:, 1], axis=0)
            d[f"n_{track}"] = np.isfinite(a[:, 1]).sum(axis=0).astype("int8")
        for f in s2:
            day = f.stem[-10:].replace("-", "")
            with rasterio.open(f) as r:
                b = r.read(window=win)[:, inside].astype("float32")       # B2 B3 B4 B5 B8 cs_cdf
            with np.errstate(invalid="ignore", divide="ignore"):
                d[f"ndvi_{day}"] = np.where(b[4] + b[2] > 0, (b[4] - b[2]) / (b[4] + b[2]), np.nan).astype("float32")
            d[f"clear_{day}"] = b[5].astype("uint8")
        return pd.DataFrame(d)

    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with ThreadPoolExecutor(workers(keep_free_cores=0)) as ex:
        parts = [p for p in ex.map(one, tiles) if p is not None]
    t = pd.concat(parts, ignore_index=True)
    out = Path(cfg["paths"]["interim"]) / f"{aoi}_pixel_table_{area}.parquet"
    t.to_parquet(out)
    log.info("%d pixels (%.3f acres), %d columns -> %s", len(t), len(t) * 100 / 4046.8564224, t.shape[1], out)


if __name__ == "__main__":
    main(*sys.argv[1:])
