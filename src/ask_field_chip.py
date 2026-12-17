"""One picture of one crop-mask polygon for a yes / no question: an earlier and the check-day optical picture side by
side (5-3-2 colours, field in yellow), under them the radar curve of the field (every pass, per track) and its
optical curve (greenness NDVI on every clear Sentinel-2 day), with what each method says.

Both pictures are read from the downloaded images (the earlier one falls back to a small Earth Engine chip if the
file is missing); the optical curve is one small table from Earth Engine.
Needs data/interim/<aoi>_fields.gpkg: the crop-mask layer in the work CRS with a column `field` (row + 1).

Usage: python src/ask_field_chip.py <config.yaml> <area> <field number> <earlier date> <check date> <out.png>
       field number = row in the crop-mask layer + 1 (as in data/interim/<aoi>_field_change_vs_sar.parquet)
"""
from __future__ import annotations

import sys
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import yaml
from rasterio.features import geometry_mask
from rasterio.windows import Window

from s1_passes import init_ee

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TRACK_COLOR = {"062": "#4fb3ff", "099": "#ffb454", "172": "#7ddc8a", "164": "#e58bd8"}
PAD = 300


def ee_chip(cfg: dict, day: str, x0: float, y1: float, w: int, h: int) -> np.ndarray:
    """B5, B3, B2 of one day for the window, straight from Earth Engine."""
    init_ee(cfg["gee"], high_volume=True)
    nxt = str((pd.Timestamp(day) + pd.Timedelta(days=1)).date())
    box = ee.Geometry.Rectangle([x0, y1 - h * 10, x0 + w * 10, y1], cfg["crs"]["work"], False)
    img = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(box).filterDate(day, nxt).mosaic().select(["B5", "B3", "B2"]).unmask(0)
    a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": {
        "dimensions": {"width": w, "height": h}, "crsCode": cfg["crs"]["work"],
        "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -10, "translateY": y1}}})
    return np.stack([a[b] for b in ("B5", "B3", "B2")]).astype("float32")


def optical_curve(cfg: dict, geom, start: str, end: str) -> pd.DataFrame:
    """Median NDVI of the field on every Sentinel-2 day on which at least 80 % of it is clear (Cloud Score+ >= 0.60)."""
    g = ee.Geometry(geom.__geo_interface__, cfg["crs"]["work"], False)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(g).filterDate(start, end).linkCollection(cs, ["cs_cdf"])

    def one(i):
        v = i.normalizedDifference(["B8", "B4"]).rename("ndvi").addBands(i.select("cs_cdf").gte(0.6).rename("clear"))
        r = v.reduceRegion(ee.Reducer.median().combine(ee.Reducer.mean(), "", True), g, 10, cfg["crs"]["work"])
        return ee.Feature(None, {"day": i.date().format("YYYY-MM-dd"), "ndvi": r.get("ndvi_median"), "clear": r.get("clear_mean")})
    rows = [f["properties"] for f in ee.FeatureCollection(col.map(one)).getInfo()["features"]]
    t = pd.DataFrame(rows).dropna(subset=["ndvi", "clear"]) if rows else pd.DataFrame(columns=["day", "ndvi", "clear"])
    t = t[t.clear >= 0.8].groupby("day", as_index=False).ndvi.mean()
    t["day"] = pd.to_datetime(t.day)
    return t


def stretch(img: np.ndarray, ref: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Same contrast for both pictures: each band between the 2nd and 98th percentile of the cloud-free part (`sel`)
    of the check-day picture, so a cloud in the window does not darken everything else."""
    lo = np.array([np.percentile(x[sel], 2) for x in ref])[:, None, None]
    hi = np.array([np.percentile(x[sel], 98) for x in ref])[:, None, None]
    return (np.clip((img - lo) / np.maximum(hi - lo, 1), 0, 1) ** 0.9).transpose(1, 2, 0)


def main(cfg_path: str, area: str, field: str, early: str, day: str, out: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    aoi, fid = cfg["aoi"], int(field)
    raw, interim = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["interim"])
    layer = interim / f"{aoi}_fields.gpkg"
    one = pyogrio.read_dataframe(layer, where=f"field = {fid}")
    geom = one.geometry.iloc[0]
    ll = one.to_crs(4326).geometry.iloc[0].representative_point()
    b = geom.bounds
    near = pyogrio.read_dataframe(layer, bbox=(b[0] - PAD, b[1] - PAD, b[2] + PAD, b[3] + PAD))
    with rasterio.open(interim / f"{aoi}_cane_mask_{area}.tif") as m:
        tr = m.transform
    c0, r0 = int((b[0] - PAD - tr.c) / 10), int((tr.f - (b[3] + PAD)) / 10)
    w, h = int((b[2] - b[0] + 2 * PAD) / 10) + 1, int((b[3] - b[1] + 2 * PAD) / 10) + 1
    win = Window(c0, r0, w, h)
    ext = (tr.c + c0 * 10, tr.c + (c0 + w) * 10, tr.f - (r0 + h) * 10, tr.f - r0 * 10)
    inside = ~geometry_mask([geom], out_shape=(h, w), transform=rasterio.transform.from_origin(ext[0], ext[3], 10, 10))
    with rasterio.open(raw / "s2" / f"{aoi}_s2_{day}.tif") as r:
        now = r.read([4, 2, 1], window=win, boundless=True, fill_value=0).astype("float32")
        sel = (r.read(6, window=win, boundless=True, fill_value=0) >= 60) & (now[0] > 0)
    sel = sel if sel.sum() > 200 else now[0] > 0
    local = raw / "s2" / f"{aoi}_s2_{early}.tif"
    if local.exists():
        with rasterio.open(local) as r:
            before = r.read([4, 2, 1], window=win, boundless=True, fill_value=0).astype("float32")
    else:
        before = ee_chip(cfg, early, ext[0], ext[3], w, h)

    plt.rcParams.update({"figure.facecolor": "#0f1216", "axes.facecolor": "#0f1216", "savefig.facecolor": "#0f1216",
                         "text.color": "#e6e8eb", "axes.labelcolor": "#b8bec7", "xtick.color": "#9aa2ad",
                         "ytick.color": "#9aa2ad", "axes.edgecolor": "#2a2f38", "font.size": 12})
    fig = plt.figure(figsize=(15, 12.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.75, 1], hspace=0.16, wspace=0.06)
    for k, (img, d) in enumerate(((before, early), (now, day))):
        a = fig.add_subplot(gs[0, k])
        a.imshow(stretch(img, now, sel), extent=ext)
        near.boundary.plot(ax=a, color="#ffffff", lw=0.6, alpha=0.55)
        gpd.GeoSeries([geom]).boundary.plot(ax=a, color="#ffe14d", lw=2.6)
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"Picture of {d}", loc="left", fontsize=13)

    a = fig.add_subplot(gs[1, 0])
    series = {}
    for f in sorted((raw / "s1").glob(f"{aoi}_s1_ro*.tif")):
        track = f.stem.split("_")[2][2:]
        with rasterio.open(f) as r:
            x = r.read([1, 2], window=win, boundless=True, fill_value=r.nodata).astype("float32")
            x[x == r.nodata] = np.nan
        v = x[:, inside] / 100.0
        if np.isfinite(v[1]).sum() > 3:
            series.setdefault(track, []).append((pd.Timestamp(f.stem[-10:]), float(np.nanmedian(v[1])), float(np.nanmedian(v[0]))))
    for track, rows in series.items():
        d, vh, vv = zip(*rows)
        a.plot(d, vh, "-o", color=TRACK_COLOR.get(track, "#cccccc"), lw=2, ms=5, label=f"VH, track {track}")
        a.plot(d, vv, "--", color=TRACK_COLOR.get(track, "#cccccc"), lw=1.2, alpha=0.7, label=f"VV, track {track}")
    for d in (early, day):
        a.axvline(pd.Timestamp(d), color="#8b93a0", lw=0.8, ls=":")
    a.set_title("RADAR curve of this field (median of its pixels, dB); dotted lines = the two picture days", loc="left", fontsize=11)
    a.set_ylabel("dB"); a.grid(color="#20252d", lw=0.6)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    lg = a.legend(fontsize=9, ncol=3, loc="lower left", frameon=True)
    lg.get_frame().set_facecolor("#171b21"); lg.get_frame().set_edgecolor("#2a2f38")

    a = fig.add_subplot(gs[1, 1], sharex=a)
    init_ee(cfg["gee"], high_volume=True)
    oc = optical_curve(cfg, geom, cfg["season"]["start"], cfg["season"]["end"])
    a.plot(oc.day, oc.ndvi, "-o", color="#9be36b", lw=2, ms=6)
    for d in (early, day):
        a.axvline(pd.Timestamp(d), color="#8b93a0", lw=0.8, ls=":")
    a.set_ylim(0, 1); a.set_ylabel("NDVI"); a.grid(color="#20252d", lw=0.6)
    a.set_title("OPTICAL curve of this field (greenness NDVI, clear days only)", loc="left", fontsize=11)
    lines = []
    tab = interim / f"{aoi}_field_change_vs_sar.parquet"
    if tab.exists():
        s = pd.read_parquet(tab).loc[fid]
        lines = [f"On {day}:  optical change says {100 * s.opt_s:.0f} % of the field cut (clear on {100 * s.answered_s:.0f} % of it)",
                 f"radar model says {100 * s.sar_s:.0f} % cut"]
    drop = interim / f"{aoi}_field_drop.parquet"          # radar drop detector (src/sar_drop_detector.py)
    if drop.exists():
        t = pd.read_parquet(drop)
        t = t[(t.field == fid) & (t.report_date == day)]
        if len(t):
            t = t.iloc[0]
            lines.append(f"radar drop detector: {100 * t.share_harvested:.0f} % of the field cut, "
                         f"{100 * t.share_doubtful:.0f} % doubtful, Z = {t.median_z:.2f} (median)")
            if "share_delivered" in t:
                lines.append(f"delivered: {100 * t.share_delivered:.0f} % of the field cut "
                             f"({100 * t.share_review3:.0f} % cut in the radar map but held back for review)")
    a.text(0.02, 0.05, "\n".join(lines), transform=a.transAxes, fontsize=11.5, color="#e6e8eb", linespacing=1.5)
    fig.suptitle(f"Field {fid}  ({geom.area / 4046.8564224:.1f} acres)   |   {ll.y:.6f}, {ll.x:.6f}   |   yellow = this field, white = other fields",
                 x=0.01, y=0.985, ha="left", fontsize=13)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.94, bottom=0.05)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)


if __name__ == "__main__":
    main(*sys.argv[1:7])
