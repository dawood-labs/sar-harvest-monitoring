"""One picture of one field for a yes / no question: the optical images side by side (field in yellow), and under them
the radar history of the field and its optical greenness, as in the inspection notebook.

Usage: python src/ask_field_picture.py <config.yaml> <area> <field row> <out.png>
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import geometry_mask
from rasterio.windows import Window

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TRACK_COLOR = {"062": "#4fb3ff", "135": "#ffb454", "172": "#7ddc8a"}


def main(cfg_path: str, area: str, field: str, out: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    aoi, fid = cfg["aoi"], int(field)
    raw, interim = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["interim"])
    fields = gpd.read_file(cfg["crop_mask"]).reset_index(drop=True)
    geom = fields.geometry[fid]
    with rasterio.open(interim / f"{aoi}_cane_mask_{area}.tif") as m:
        tr = m.transform
    b, pad = geom.bounds, 250
    c0, r0 = int((b[0] - pad - tr.c) / 10), int((tr.f - (b[3] + pad)) / 10)
    w, h = int((b[2] - b[0] + 2 * pad) / 10) + 1, int((b[3] - b[1] + 2 * pad) / 10) + 1
    win = Window(c0, r0, w, h)
    ext = (tr.c + c0 * 10, tr.c + (c0 + w) * 10, tr.f - (r0 + h) * 10, tr.f - r0 * 10)
    inside = ~geometry_mask([geom], out_shape=(h, w), transform=rasterio.transform.from_origin(ext[0], ext[3], 10, 10))
    near = fields[fields.intersects(geom.buffer(pad))]
    s2 = sorted((raw / "s2").glob(f"{aoi}_s2_*.tif"))
    plt.rcParams.update({"figure.facecolor": "#0f1216", "axes.facecolor": "#0f1216", "savefig.facecolor": "#0f1216",
                         "text.color": "#e6e8eb", "axes.labelcolor": "#b8bec7", "xtick.color": "#9aa2ad",
                         "ytick.color": "#9aa2ad", "axes.edgecolor": "#2a2f38", "font.size": 12})
    fig = plt.figure(figsize=(7.5 * len(s2), 12.2))
    gs = fig.add_gridspec(2, len(s2), height_ratios=[1.75, 1], hspace=0.16, wspace=0.06)
    ndvi = {}
    for k, f in enumerate(s2):
        a = fig.add_subplot(gs[0, k])
        with rasterio.open(f) as r:
            img = r.read([4, 2, 1], window=win, boundless=True, fill_value=0).astype("float32")
            red, nir = (r.read(i, window=win, boundless=True, fill_value=0).astype("float32") for i in (3, 5))
            clear = r.read(6, window=win, boundless=True, fill_value=0) >= 60
        # contrast: each band stretched between its 2nd and 98th percentile of the cloud-free part of this window
        sel = clear if clear.sum() > 200 else np.ones_like(clear)
        lo = np.array([np.percentile(x[sel], 2) for x in img])[:, None, None]
        hi = np.array([np.percentile(x[sel], 98) for x in img])[:, None, None]
        a.imshow((np.clip((img - lo) / np.maximum(hi - lo, 1), 0, 1) ** 0.9).transpose(1, 2, 0), extent=ext)
        near.boundary.plot(ax=a, color="#ffffff", lw=0.6, alpha=0.55)
        gpd.GeoSeries([geom]).boundary.plot(ax=a, color="#ffe14d", lw=2.6)
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_xticks([]); a.set_yticks([])
        share = clear[inside].mean() if inside.any() else 0.0
        ok = inside & clear
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (nir - red) / (nir + red)
        ndvi[f.stem[-10:]] = (float(np.nanmedian(v[ok])) if ok.sum() > 5 else np.nan, share)
        note = "" if share >= 0.75 else "   (CLOUD / HAZE on this field: do not judge from this one)"
        a.set_title(f"Picture of {f.stem[-10:]}{note}", loc="left", fontsize=13)

    # radar history of the field: median of its pixels on every pass, per track
    a = fig.add_subplot(gs[1, 0])
    for f in sorted((raw / "s1").glob(f"{aoi}_s1_ro*.tif")):
        pass
    series = {}
    for f in sorted((raw / "s1").glob(f"{aoi}_s1_ro*.tif")):
        track, day = f.stem.split("_")[2][2:], f.stem[-10:]
        with rasterio.open(f) as r:
            x = r.read([1, 2], window=win, boundless=True, fill_value=r.nodata).astype("float32")
            x[x == r.nodata] = np.nan
        vals = x[:, inside] / 100.0
        if np.isfinite(vals[1]).sum() > 3:
            series.setdefault(track, []).append((pd.Timestamp(day), float(np.nanmedian(vals[1])), float(np.nanmedian(vals[0]))))
    for track, rows in series.items():
        d, vh, vv = zip(*rows)
        col = TRACK_COLOR.get(track, "#cccccc")
        a.plot(d, vh, "-o", color=col, lw=2, ms=5, label=f"VH, track {track}")
        a.plot(d, vv, "--", color=col, lw=1.2, alpha=0.7, label=f"VV, track {track}")
    for day in ndvi:
        a.axvline(pd.Timestamp(day), color="#8b93a0", lw=0.8, ls=":")
    a.set_title("Radar history of this field (median of its pixels, dB). A cut shows as VH falling about 4 dB and staying low",
                loc="left", fontsize=11)
    a.set_ylabel("dB"); a.grid(color="#20252d", lw=0.6)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    lg = a.legend(fontsize=9, ncol=3, loc="lower left", frameon=True)
    lg.get_frame().set_facecolor("#171b21"); lg.get_frame().set_edgecolor("#2a2f38")

    # numbers: greenness per picture, colour model, radar model
    a = fig.add_subplot(gs[1, 1]); a.axis("off")
    lines = ["Optical greenness (NDVI) of this field; standing cane here is usually near 0.7:"]
    for day, (v, share) in ndvi.items():
        lines.append(f"    {day}:  " + (f"NDVI {v:.2f}" if np.isfinite(v) and share >= 0.5 else "cloud, no value"))
    tab = interim / f"{aoi}_pixel_table_{area}.parquet"
    if tab.exists():
        t = pd.read_parquet(tab, columns=["field", "prob", "colour_p"])
        s = t[t.field == fid]
        if len(s):
            lines += ["", f"Colour model:  {np.nanmedian(s.colour_p):.0f} % 'not standing'" if s.colour_p.notna().any() else "Colour model: no clear picture",
                      f"Radar model :  {np.nanmedian(s.prob):.0f} % 'harvested'"]
    for i, text in enumerate(lines):
        a.text(0.02, 0.92 - 0.11 * i, text, transform=a.transAxes, fontsize=12.5, family="monospace" if text.startswith("    ") else None)
    ll = gpd.GeoSeries([geom.centroid], crs=fields.crs).to_crs(4326).iloc[0]
    fig.suptitle(f"Field {fid}  (in the layer: field_row = {fid};  {geom.area / 4046.8564224:.1f} acres)   |   {ll.y:.6f}, {ll.x:.6f}   |   yellow = this field, white = other fields",
                 x=0.01, y=0.985, ha="left", fontsize=13)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.94, bottom=0.05)
    fig.savefig(out, dpi=90)


if __name__ == "__main__":
    main(*sys.argv[1:5])
