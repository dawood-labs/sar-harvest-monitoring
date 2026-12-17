"""Before any download: what can each field polygon rely on?

Why: the fields are spread over a large area. Radar tracks and clear optical images do not cover every field the same
way. This script answers, per polygon, (1) which Sentinel-1 tracks see it, how many passes and when the last one was,
(2) on which recent dates Sentinel-2 saw it clearly. The result says where radar alone is strong, where the optical
check is available, and where neither is good - before any pixel is downloaded.

Radar part: image footprints only (metadata). Optical part: the share of clear pixels per polygon and date, computed by
Earth Engine from Cloud Score+ (a small table comes back, no images are downloaded).

Usage: python src/plan_coverage.py <config.yaml> <s1_start> <s2_start> <end>
Output: data/interim/<aoi>_plan_coverage.parquet (one row per polygon), data/interim/<aoi>_plan_s1_passes.csv
"""
from __future__ import annotations

import logging
import sys

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import shape

from s1_passes import init_ee

ACRE_M2 = 4046.8564224
CLEAR = 0.60                      # Cloud Score+ cs_cdf at or above this = a clear pixel
log = logging.getLogger("plan_coverage")


def radar(fields: gpd.GeoDataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per polygon and track: number of passes and last date. A pass counts when the whole polygon is inside it."""
    ll = fields.to_crs(4326)
    box = ee.Geometry.Rectangle(list(ll.total_bounds))
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(box).filterDate(start, end)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    feats = col.map(lambda im: ee.Feature(im.geometry(), {
        "date": im.date().format("YYYY-MM-dd"), "track": im.get("relativeOrbitNumber_start"),
        "pass": im.get("orbitProperties_pass"), "sat": im.get("platform_number")})).getInfo()["features"]
    rows = [{"date": f["properties"]["date"], "track": int(f["properties"]["track"]),
             "pass": f["properties"]["pass"][:3], "sat": f["properties"]["sat"], "geometry": shape(f["geometry"])}
            for f in feats]
    img = gpd.GeoDataFrame(rows, crs=4326)
    passes = img.dissolve(by=["date", "track", "pass"], as_index=False)       # slices of one pass joined
    out = pd.DataFrame(index=fields.index)
    for track, grp in passes.groupby("track"):
        n = np.zeros(len(fields), dtype=int)
        last = np.full(len(fields), "", dtype=object)
        for _, p in grp.sort_values("date").iterrows():
            inside = ll.within(p.geometry.buffer(0)).to_numpy()
            n += inside
            last[inside] = p["date"]
        if n.any():
            out[f"s1_{track:03d}_{grp['pass'].iloc[0]}_n"] = n
            out[f"s1_{track:03d}_{grp['pass'].iloc[0]}_last"] = last
    return out, passes.drop(columns="geometry")


def optical(fields: gpd.GeoDataFrame, start: str, end: str) -> pd.DataFrame:
    """Per polygon and date: share of the polygon seen (0-1) and share of the seen pixels that are clear (0-1)."""
    ll = fields.to_crs(4326)
    box = ee.Geometry.Rectangle(list(ll.total_bounds))
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(box).filterDate(start, end)
    dates = sorted(set(cs.aggregate_array("system:time_start").map(
        lambda t: ee.Date(t).format("YYYY-MM-dd")).getInfo()))
    bands = []
    for d in dates:
        day = cs.filterDate(d, ee.Date(d).advance(1, "day")).select("cs_cdf").mosaic()
        tag = d.replace("-", "")
        bands.append(day.gte(CLEAR).unmask(0).rename(f"clear_{tag}"))          # clear AND seen
        bands.append(day.mask().unmask(0).rename(f"seen_{tag}"))
    image = ee.Image.cat(bands)
    simple = ll.geometry.simplify(0.00005)                                    # about 5 m: enough for a share
    parts = []
    for i in range(0, len(ll), 400):
        chunk = simple.iloc[i:i + 400]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"row": int(r)})
                                   for r, g in zip(chunk.index, chunk.values)])
        got = image.reduceRegions(fc, ee.Reducer.mean(), scale=20, tileScale=2).getInfo()["features"]
        parts += [f["properties"] for f in got]
        log.info("optical: %d of %d polygons", min(i + 400, len(ll)), len(ll))
    t = pd.DataFrame(parts).set_index("row").sort_index()
    out = pd.DataFrame(index=fields.index)
    for d in dates:
        tag = d.replace("-", "")
        seen = t[f"seen_{tag}"].astype(float).fillna(0.0)
        out[f"s2_{tag}_seen"] = seen.round(3)
        out[f"s2_{tag}_clear"] = (t[f"clear_{tag}"].astype(float).fillna(0.0)).round(3)   # clear share of the polygon
    return out


def main(cfg_path: str, s1_start: str, s2_start: str, end: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = yaml.safe_load(open(cfg_path))
    init_ee(cfg["gee"])
    fields = gpd.read_file(cfg["crop_mask"]).to_crs(cfg["crs"]["work"])[["geometry"]].reset_index(drop=True)
    fields["area_ac"] = (fields.area / ACRE_M2).round(3)
    r, passes = radar(fields, s1_start, end)
    log.info("radar: %d passes, tracks %s", len(passes), sorted(passes.track.unique()))
    o = optical(fields, s2_start, end)
    out = pd.concat([fields[["area_ac"]], r, o], axis=1)
    c = fields.geometry.centroid
    out["x"], out["y"] = c.x.round(0), c.y.round(0)
    aoi = cfg["aoi"]
    out.to_parquet(f"data/interim/{aoi}_plan_coverage.parquet")
    passes.to_csv(f"data/interim/{aoi}_plan_s1_passes.csv", index=False)
    log.info("written data/interim/%s_plan_coverage.parquet (%d polygons, %d columns)", aoi, len(out), out.shape[1])


if __name__ == "__main__":
    main(*sys.argv[1:5])
