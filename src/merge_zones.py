"""Join the SAR harvest maps of several track zones into one map.

Why: on a wide area no single pair of Sentinel-1 tracks (one descending, one ascending) sees every field. The model is
run once per pair ("zone"); each run fills the whole crop mask, but its answer is only trustworthy where BOTH of its
tracks have data in every pass it used. This script takes, per pixel, the first zone in the given order whose two
tracks are complete there, and writes which zone was used. The choice is made per field (crop-mask polygon) when a
zone is complete on at least 95 % of the field, so one field is not answered by two models; only fields that no zone
covers that well are decided pixel by pixel. Where two zones are both complete, their disagreement is reported, as a
check on the zone order.

Usage: python src/merge_zones.py <area_name> <zone_config_1.yaml> <zone_config_2.yaml> [...]   (order = priority)
Output: outputs/<aoi>_<area>_merged/<aoi>_<area>_sar_harvest_<date>_v1.tif      81 / 82, 0 = outside the crop mask
        ..._sar_probability_<date>_v1.tif (0-100, 255 = outside), ..._zone_<date>_v1.tif (1 = first config, 2 = ...;
        200 = no zone complete: kept as standing 81, probability 254), ..._summary_v1.csv, ..._zone_overlap_v1.csv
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

from export_qgis import CLASS_STYLE, write_qml
from predict_area import track_files

log = logging.getLogger("merge_zones")
ACRE_PER_PIXEL = 100 / 4046.8564224
INCOMPLETE = 200


FIELD_SHARE = 0.95                 # a zone answers a whole field when it is complete on this share of its pixels


def has_data(f: Path) -> np.ndarray:
    """True where the pass holds a VH value."""
    with rasterio.open(f) as r:
        assert r.nodata is not None, f"{f}: no nodata value set"
        return r.read(2) != r.nodata


def complete(files: list[Path]) -> np.ndarray:
    """True where every pass has data; passes are combined as they arrive, so only a few arrays are in memory."""
    acc = None
    with ThreadPoolExecutor(4) as ex:
        for a in ex.map(has_data, files):
            acc = a if acc is None else acc & a
    return acc


def field_ids(cfg: dict, profile: dict) -> np.ndarray:
    """Raster of crop-mask polygon numbers (0 = outside), on the mask grid."""
    import geopandas as gpd
    from rasterio.features import rasterize
    polys = gpd.read_file(cfg["crop_mask"], engine="pyogrio", use_arrow=True).to_crs(profile["crs"]).geometry.make_valid()
    return rasterize(((g, i) for i, g in enumerate(polys, 1)), out_shape=(profile["height"], profile["width"]),
                     transform=profile["transform"], dtype="int32")


def main(area: str, *cfg_paths: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfgs = [yaml.safe_load(open(p)) for p in cfg_paths]
    aoi, reports = cfgs[0]["aoi"], cfgs[0]["report_dates"]
    mask_file = Path(cfgs[0]["paths"]["interim"]) / f"{aoi}_cane_mask_{area}.tif"
    with rasterio.open(mask_file) as m:
        mask, profile = m.read(1) == 1, m.profile
    out = Path("outputs") / f"{aoi}_{area}_merged"
    out.mkdir(parents=True, exist_ok=True)
    prof = {**profile, "dtype": "uint8", "nodata": 0, "count": 1, "compress": "deflate", "tiled": True,
            "blockxsize": 256, "blockysize": 256, "sparse_ok": True}

    # Complete = data in every pass of the track that the model run used (same pass list as predict_area).
    last_report = max(reports)
    seen: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cfg in cfgs:
        for t, (dates, files) in track_files(cfg, mask_file).items():
            if t not in seen:
                used = [f for d, f in zip(dates, files) if str(d) <= last_report]
                seen[t] = (dates, complete(used))
                gaps = pd.Series(pd.to_datetime(dates)).diff().dt.days.dropna()
                log.info("track %03d: %d passes, usual gap %d days, complete on %.1f acres of the crop", t, len(used),
                         int(gaps.mode()[0]) if len(gaps) else 0, (seen[t][1] & mask).sum() * ACRE_PER_PIXEL)
    ok_zone = [mask & np.logical_and.reduce([seen[int(t)][1] for t in cfg["s1_tracks"]]) for cfg in cfgs]
    # Per field: the first zone that is complete on FIELD_SHARE of the field answers the whole field.
    ids = field_ids(cfgs[0], profile)
    n_px = np.bincount(ids[mask], minlength=ids.max() + 1)
    field_zone = np.zeros(len(n_px), "uint8")
    for k, ok in enumerate(ok_zone, 1):
        share = np.bincount(ids[ok], minlength=len(n_px)) / np.maximum(n_px, 1)
        field_zone[(field_zone == 0) & (share >= FIELD_SHARE)] = k
    field_zone[0] = 0
    want = field_zone[ids]                                     # zone wanted by the pixel's field (0 = decide per pixel)
    del ids

    rows, overlap = [], []
    for r in reports:
        maps = {}
        cls, prob = np.zeros(mask.shape, "uint8"), np.full(mask.shape, 255, "uint8")
        zone, todo = np.zeros(mask.shape, "uint8"), mask.copy()
        for k, cfg in enumerate(cfgs, 1):
            src = Path("outputs") / f"{aoi}_{area}{cfg.get('output_tag', '')}"
            ok = todo & ok_zone[k - 1] & ((want == k) | (want == 0))
            with rasterio.open(src / f"{aoi}_{area}_sar_harvest_{r}_v1.tif") as a, \
                    rasterio.open(src / f"{aoi}_{area}_sar_probability_{r}_v1.tif") as b:
                assert a.shape == mask.shape and a.transform == profile["transform"], f"{src}: grid differs from the mask"
                maps[k] = a.read(1)
                cls[ok], prob[ok] = maps[k][ok], b.read(1)[ok]
            zone[ok] = k
            todo &= ~ok
            last = " / ".join(str(seen[int(t)][0][seen[int(t)][0] <= r][-1]) for t in cfg["s1_tracks"])
            rows.append({"report_date": r, "zone": k, "tracks": "+".join(f"{int(t):03d}" for t in cfg["s1_tracks"]),
                         "last_passes": last, "cane_acres": round(ok.sum() * ACRE_PER_PIXEL, 3),
                         "harvested_acres": round((cls[ok] == 82).sum() * ACRE_PER_PIXEL, 3)})
            log.info("%s zone %d: %s", r, k, rows[-1])
        # Pixels no zone sees completely stay standing (81) and are marked, so they are never counted as harvested by guess.
        cls[todo], zone[todo], prob[todo] = 81, INCOMPLETE, 254
        for i in range(1, len(cfgs) + 1):                      # where two zones are both complete: do they agree?
            for j in range(i + 1, len(cfgs) + 1):
                both = ok_zone[i - 1] & ok_zone[j - 1]
                a, b = maps[i][both] == 82, maps[j][both] == 82
                overlap.append({"report_date": r, "zones": f"{i} vs {j}", "both_complete_acres": round(both.sum() * ACRE_PER_PIXEL, 3),
                                "harvested_first_acres": round(a.sum() * ACRE_PER_PIXEL, 3),
                                "harvested_second_acres": round(b.sum() * ACRE_PER_PIXEL, 3),
                                "only_first_acres": round((a & ~b).sum() * ACRE_PER_PIXEL, 3),
                                "only_second_acres": round((~a & b).sum() * ACRE_PER_PIXEL, 3)})
                log.info("%s overlap: %s", r, overlap[-1])
        del maps
        rows.append({"report_date": r, "zone": INCOMPLETE, "tracks": "none complete", "last_passes": "",
                     "cane_acres": round(todo.sum() * ACRE_PER_PIXEL, 3), "harvested_acres": 0.0})
        rows.append({"report_date": r, "zone": 0, "tracks": "all", "last_passes": "",
                     "cane_acres": round(mask.sum() * ACRE_PER_PIXEL, 3),
                     "harvested_acres": round((cls == 82).sum() * ACRE_PER_PIXEL, 3)})
        log.info("%s total: %s; not complete in any zone: %.3f acres", r, rows[-1], todo.sum() * ACRE_PER_PIXEL)
        for name, arr, nd in (("sar_harvest", cls, 0), ("sar_probability", prob, 255), ("zone", zone, 0)):
            with rasterio.open(out / f"{aoi}_{area}_{name}_{r}_v1.tif", "w", **{**prof, "nodata": nd}) as dst:
                dst.write(arr, 1)
        write_qml(out / f"{aoi}_{area}_sar_harvest_{r}_v1.tif", CLASS_STYLE)
    pd.DataFrame(rows).to_csv(out / f"{aoi}_{area}_summary_v1.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / f"{aoi}_{area}_zone_overlap_v1.csv", index=False)
    log.info("written %s", out)


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
