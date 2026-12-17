"""Harvest layer per field with STRAIGHT cuts: a field that is partly harvested is split by straight lines that
run along the field's own direction, never along pixel edges.

Why: the field outlines come from a ground survey and must stay as they are. A pixel-shaped (staircase) border
inside a field is not how a field is harvested: cutting goes row by row, so the border between cut and standing
cane is a straight line parallel to a field edge.

Per field (pixels of the field with their class, 81 standing / 82 not standing):
  1. Almost one class (the other class below `min_share` of the field or below `min_piece_ac`): the whole field
     gets that class and its ORIGINAL geometry is written unchanged.
  2. Otherwise the field direction is taken from its outline (length-weighted edge angles). Along that direction
     and across it, the pixels are projected on one axis and the best split into at most three bands
     (one or two straight cuts) is searched: the split that leaves the fewest pixels in the wrong band. The
     direction with the fewer wrong pixels wins; a second cut is used only when it clearly helps.
  3. The field polygon is cut by those lines. Pieces smaller than `min_piece_ac` join their neighbour.
Fields where even the best straight split leaves many pixels on the wrong side get review = "check_cut".

Usage: python src/straight_cut_fields.py <fields layer> <pixel table .parquet> <out .gpkg> [min_share] [min_piece_ac]
       pixel table columns: row, col, final (81 / 82), field (row number of the field in the fields layer),
       plus the grid from the crop-mask raster named in the script arguments of the caller (x0, y0 in attrs).
"""
from __future__ import annotations

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely

ACRE_M2 = 4046.8564224
BIN_M = 5.0                 # cut positions are searched every 5 m
SECOND_CUT_GAIN = 0.04      # a second cut must fix at least 4 % of the field's pixels
CHECK_SHARE = 0.20          # more wrong pixels than this after the best split -> review = check_cut


def dominant_angle(poly) -> float:
    """Main field direction in degrees (0-90), from the length-weighted edge angles of the outline."""
    rings = [p.exterior for p in shapely.get_parts(poly) if p.geom_type == "Polygon"]
    xy = np.vstack([np.diff(np.asarray(r.coords)[:, :2], axis=0) for r in rings])
    ang = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 90
    w = np.hypot(xy[:, 0], xy[:, 1])
    hist, edges = np.histogram(ang, bins=90, range=(0, 90), weights=w)
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
    i = hist.argmax()
    sel = (ang >= edges[i] - 1) & (ang < edges[i] + 2)
    return float(np.average(ang[sel], weights=w[sel])) if sel.any() else float(edges[i])


EDGE_SHARE = 0.06           # an outline edge at least this share of the perimeter gives a candidate cut direction
FREE_ANGLE_SHARE = 0.10     # more wrong pixels than this with every edge direction -> all directions are tried
FREE_ANGLE_GAIN = 0.04      # ... and a free direction is taken only when it fixes at least this share of the pixels


def candidate_angles(poly) -> list[float]:
    """Directions (degrees, 0-180) of the axis across possible cut lines. A cut line runs parallel to an edge of
    the field, so every notable edge gives one candidate (axis = edge direction + 90), and so does the line
    square to it. The main direction of the whole outline is always included."""
    xy = np.diff(np.asarray(poly.exterior.coords)[:, :2], axis=0)
    ang = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 180
    w = np.hypot(xy[:, 0], xy[:, 1])
    hist, _ = np.histogram(ang, bins=60, range=(0, 180), weights=w)            # 3 degree bins
    out = [dominant_angle(poly)]
    for i in np.flatnonzero(hist >= EDGE_SHARE * w.sum()):
        sel = (ang >= 3 * i) & (ang < 3 * i + 3)
        out.append(float(np.average(ang[sel], weights=w[sel])))
    both = []
    for a in out:
        for b in ((a + 90) % 180, a % 180):
            if all(min(abs(b - q), 180 - abs(b - q)) > 2 for q in both):
                both.append(b)
    return both


def best_bands(s: np.ndarray, cut: np.ndarray) -> tuple[int, list[float], list[int]]:
    """Best split of positions `s` (metres along one axis) into 1-3 bands of one class each.
    Returns (wrong pixels, cut positions, class of each band: 1 = not standing, 0 = standing)."""
    lo = np.floor(s.min() / BIN_M) * BIN_M
    b = ((s - lo) // BIN_M).astype(int)
    nb = b.max() + 1
    c1 = np.bincount(b, weights=cut, minlength=nb)            # not standing per bin
    c0 = np.bincount(b, minlength=nb) - c1                     # standing per bin
    p1, p0 = np.concatenate([[0], np.cumsum(c1)]), np.concatenate([[0], np.cumsum(c0)])
    n1, n0 = p1[-1], p0[-1]
    # one cut at bin edge i: left band = class a, right band = the other
    e_a = p0[1:-1] + (n1 - p1[1:-1])                           # left not standing, right standing
    e_b = p1[1:-1] + (n0 - p0[1:-1])                           # left standing, right not standing
    best = (min(n1, n0), [], [int(n1 > n0)])
    if len(e_a):
        i, j = int(e_a.argmin()), int(e_b.argmin())
        one = (e_a[i], [lo + (i + 1) * BIN_M], [1, 0]) if e_a[i] <= e_b[j] else (e_b[j], [lo + (j + 1) * BIN_M], [0, 1])
        if one[0] < best[0]:
            best = one
    # two cuts at edges i < j: the middle band has the other class
    if nb >= 3:
        i, j = np.triu_indices(nb + 1, k=1)
        keep = (i > 0) & (j < nb)
        i, j = i[keep], j[keep]
        mid1, mid0 = p1[j] - p1[i], p0[j] - p0[i]
        e_mid_cut = mid0 + (n1 - mid1)                         # middle not standing, ends standing
        e_mid_stand = mid1 + (n0 - mid0)                       # middle standing, ends not standing
        for e, cls in ((e_mid_cut, [0, 1, 0]), (e_mid_stand, [1, 0, 1])):
            k = int(e.argmin())
            if e[k] < best[0] - SECOND_CUT_GAIN * len(s):
                best = (e[k], [lo + i[k] * BIN_M, lo + j[k] * BIN_M], cls)
    return int(best[0]), [float(v) for v in best[1]], best[2]


UNSURE_LOW, UNSURE_HIGH = 30, 70   # a pixel with p between these is unsure
UNSURE_SHARE = 0.5                 # more unsure pixels than this -> the field is decided as a whole
BAD_CUT_SHARE = 0.20               # more wrong pixels than this after the best straight cut -> no cut, one class
THIN_M = 14.0               # 2 x area / perimeter: a strip one pixel (10 m) wide gives about 9, a strip two pixels wide about 17; thinner than 14 = a sliver that 10 m pixels cannot show


def _merge_small(parts: list, min_piece_m2: float) -> list:
    """Join every piece that is too small or too thin to the neighbour it shares the longest border with, until
    none is left. parts = [[geometry, class]]. No area is lost: pieces are only joined."""
    def bad(g):
        return g.area < min_piece_m2 or 2 * g.area / max(g.length, 1e-9) < THIN_M
    while len(parts) > 1:
        order = sorted(range(len(parts)), key=lambda k: parts[k][0].area)
        k = next((k for k in order if bad(parts[k][0])), None)
        if k is None:
            break
        shared = [parts[k][0].boundary.intersection(parts[j][0].boundary).length if j != k else -1.0
                  for j in range(len(parts))]
        j = int(np.argmax(shared))
        if shared[j] <= 0:                                   # touches nothing (cannot happen for parts of one field)
            j = min((q for q in range(len(parts)) if q != k), key=lambda q: parts[k][0].distance(parts[q][0]))
        parts[j][0] = shapely.union_all([parts[j][0], parts[k][0]])
        del parts[k]
    # neighbours of the same class become one piece
    out = []
    for cls in sorted({c for _, c in parts}):
        u = shapely.union_all([g for g, c in parts if c == cls])
        out += [[g, cls] for g in shapely.get_parts(u) if g.geom_type == "Polygon" and g.area > 0]
    return out


TAIL_M = 4.0                # parts of a piece narrower than 2 x this (a needle tip, a strip along an edge) are tails


def _polys(g):
    """Keep only the polygonal part of a geometry (a difference can return a collection with stray lines or points)."""
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    return shapely.union_all([q for q in shapely.get_parts(g) if q.geom_type in ("Polygon", "MultiPolygon")]) \
        if any(q.geom_type in ("Polygon", "MultiPolygon") for q in shapely.get_parts(g)) else shapely.Polygon()


def _move_tails(parts: list) -> list:
    """A cut that meets the outline at a flat angle leaves a needle-shaped tip or a thin strip on one piece.
    Such a tail is given to the neighbouring piece it lies against, so no piece ends in a tail. Tails that belong
    to the field's own outline (they touch no other piece) are left as they are. No area is lost."""
    for _ in range(3):
        moved = False
        for k in range(len(parts)):
            g = parts[k][0]
            core = g.buffer(-TAIL_M, join_style="mitre").buffer(TAIL_M, join_style="mitre").intersection(g)
            if core.is_empty:
                continue
            for t in shapely.get_parts(g.difference(core)):
                if t.geom_type != "Polygon" or t.area < 1.0:
                    continue
                shared = [t.boundary.intersection(parts[j][0].boundary).length if j != k and not parts[j][0].is_empty else 0.0 for j in range(len(parts))]
                j = int(np.argmax(shared))
                if shared[j] < 1.0:
                    continue
                parts[j][0] = _polys(shapely.union_all([parts[j][0], t]))
                parts[k][0] = _polys(parts[k][0].difference(t))
                moved = True
        split_up = []
        for g, cls in parts:
            split_up += [[q, cls] for q in shapely.get_parts(shapely.make_valid(g)) if q.geom_type == "Polygon" and q.area > 0]
        parts = split_up
        if not moved:
            break
    return parts


def cut_field(poly, x: np.ndarray, y: np.ndarray, cut: np.ndarray, min_piece_m2: float):
    """[(geometry, class 81 / 82)], wrong-pixel share. Straight cuts along the better of the two field directions.
    The field is split with shapely's split, so every vertex of the original outline stays exactly where it is and
    only the two end points of each cut line are new."""
    from shapely.geometry import LineString, MultiLineString
    from shapely.ops import split
    c = poly.centroid
    best = None
    for ang in candidate_angles(poly):                         # ang = direction of the axis ACROSS the cut lines
        a = np.radians(ang)
        s = (x - c.x) * np.cos(a) + (y - c.y) * np.sin(a)
        wrong, cuts, classes = best_bands(s, cut)
        if best is None or wrong < best[0]:
            best = (wrong, cuts, classes, ang)
    if best[0] > FREE_ANGLE_SHARE * len(x):                    # no edge direction fits: try every direction
        for ang in np.arange(0.0, 180.0, 5.0):
            a = np.radians(ang)
            s = (x - c.x) * np.cos(a) + (y - c.y) * np.sin(a)
            wrong, cuts, classes = best_bands(s, cut)
            if wrong < best[0] - FREE_ANGLE_GAIN * len(x):
                best = (wrong, cuts, classes, float(ang))
    wrong, cuts, classes, ang = best
    if not cuts:
        return [(poly, 82 if classes[0] else 81)], wrong / len(x)
    a = np.radians(ang)
    ux, uy = np.cos(a), np.sin(a)                              # axis across the cuts; the cut lines run along (-uy, ux)
    far = 2 * max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) + 100
    lines = [LineString([(c.x + v * ux + far * uy, c.y + v * uy - far * ux), (c.x + v * ux - far * uy, c.y + v * uy + far * ux)])
             for v in cuts]
    got = split(poly, MultiLineString(lines))
    parts = []
    for g in shapely.get_parts(got):
        if g.geom_type != "Polygon" or g.area <= 0:
            continue
        q = g.representative_point()
        band = int(np.searchsorted(cuts, (q.x - c.x) * ux + (q.y - c.y) * uy))
        parts.append([g, classes[band]])
    parts = _merge_small(parts, min_piece_m2)
    parts = _merge_small(_move_tails(parts), min_piece_m2)
    if len({cls for _, cls in parts}) < 2:
        return [(poly, 82 if parts[0][1] else 81)], wrong / len(x)
    return [(g, 82 if cls else 81) for g, cls in parts], wrong / len(x)


def check_same(fields: gpd.GeoDataFrame, out: gpd.GeoDataFrame) -> dict:
    """Input and output must be the same ground: per field the pieces together equal the field, nothing more."""
    res = {"fields_in": len(fields), "fields_out": int(out.field_row.nunique()),
           "area_in_m2": float(fields.area.sum()), "area_out_m2": float(out.area.sum())}
    same = out.cut == "no"
    orig = np.asarray(fields.geometry.values)[out.field_row.values[same.values]]
    res["uncut_pieces"] = int(same.sum())
    res["uncut_exactly_original"] = int(shapely.equals_exact(np.asarray(out.geometry.values[same.values]), orig, 0).sum())
    worst, overlaps = 0.0, 0.0
    for i, grp in out[~same].groupby("field_row"):
        g = shapely.make_valid(fields.geometry.values[i])
        u = shapely.union_all(np.asarray(grp.geometry.values))
        worst = max(worst, g.symmetric_difference(u).area)
        overlaps = max(overlaps, float(grp.area.sum() - u.area))
    res["cut_fields"] = int(out[~same].field_row.nunique())
    res["worst_difference_m2"], res["worst_overlap_m2"] = worst, overlaps
    cutp = out[~same]
    res["thinnest_cut_piece_m"] = float((2 * cutp.area / cutp.length).min()) if len(cutp) else None
    res["smallest_cut_piece_ac"] = float(cutp.area.min() / ACRE_M2) if len(cutp) else None
    res["multi_or_invalid"] = int((out.geom_type != "Polygon").sum() + (~out.is_valid).sum())
    return res


_CTX: dict = {}              # shared with forked worker processes (read only)


def _field_rows(i: int) -> list:
    """Output rows of field i (see main). Reads the shared context, so it can run in a forked worker process."""
    c = _CTX
    geom, px, share, min_share, min_piece_m2, has_p = c["geoms"][i], c["groups"].get(i), c["share"][i], c["min_share"], c["min_piece_m2"], c["has_p"]
    rows, base = [], {"field_row": i}
    if c["n_px"][i] == 0:                                      # a field too small for a pixel centre: not judged
        return [{**base, "geometry": geom, "predicted": 81, "cut": "no", "review": "no_pixel", "wrong_px": np.nan}]
    if has_p:
        # A field whose pixels are mostly UNSURE (weak cane, haze, mixed colour) has no real border inside it:
        # the specks of the two classes are noise. Such a field is decided as a whole, by its median.
        pv = px.p.values
        unsure = ((pv > UNSURE_LOW) & (pv < UNSURE_HIGH)).mean()
        if unsure > UNSURE_SHARE:
            cls = 82 if np.median(pv) >= 50 else 81
            return [{**base, "geometry": geom, "predicted": cls, "cut": "no", "review": "whole_unsure",
                     "wrong_px": round(share if cls == 81 else 1 - share, 3)}]
    area_cut = share * geom.area
    if share <= min_share or area_cut < min_piece_m2:
        rows.append({**base, "geometry": geom, "predicted": 81, "cut": "no", "review": "", "wrong_px": round(share, 3)})
    elif share >= 1 - min_share or (1 - share) * geom.area < min_piece_m2:
        rows.append({**base, "geometry": geom, "predicted": 82, "cut": "no", "review": "", "wrong_px": round(1 - share, 3)})
    else:
        cut = (px.final.values == 82).astype(float)
        g = shapely.make_valid(geom)
        g = max(shapely.get_parts(g), key=lambda p: p.area) if g.geom_type != "Polygon" else g
        pieces, wrong = cut_field(g, px.x.values, px.y.values, cut, min_piece_m2)
        if wrong > BAD_CUT_SHARE and len(pieces) > 1:         # no straight line separates the two classes: one class
            cls = (82 if np.median(px.p.values) >= 50 else 81) if has_p else (82 if share >= 0.5 else 81)
            pieces = [(geom, cls)]
        whole = len(pieces) == 1
        for part, cls in pieces:
            rows.append({**base, "geometry": geom if whole else part, "predicted": cls, "cut": "no" if whole else "yes",
                         "review": "check_cut" if wrong > CHECK_SHARE else "", "wrong_px": round(wrong, 3)})
    return rows


def main(fields_file: str, table_file: str, mask_file: str, out_file: str, min_share: str = "0.10", min_piece_ac: str = "0.2",
         processes: str = "1") -> None:
    """processes > 1: fields that need a cut are processed in forked worker processes (same result, faster).
    The per-field shares are counted for all pixels at once and only fields that can be cut keep their pixels."""
    min_share, min_piece_m2, processes = float(min_share), float(min_piece_ac) * ACRE_M2, int(processes)
    fields = gpd.read_file(fields_file).reset_index(drop=True)
    t = pd.read_parquet(table_file).dropna(subset=["field"])
    has_p = "p" in t.columns                                   # p = 0-100, how sure the pixel is 'not standing'
    t = t[["row", "col", "final", "field"] + (["p"] if has_p else [])]
    t["field"] = t.field.astype("int64")
    nf = len(fields)
    n_px = np.bincount(t.field.values, minlength=nf)
    n_cut = np.bincount(t.field.values, weights=(t.final.values == 82), minlength=nf)
    share = n_cut / np.maximum(n_px, 1)
    cand = np.ones(nf, bool) if has_p else (n_px > 0) & (share > min_share) & (share < 1 - min_share)
    with rasterio.open(mask_file) as m:
        tr = m.transform
    tc = t[cand[t.field.values]].copy()
    tc["x"], tc["y"] = tr.c + (tc.col + 0.5) * tr.a, tr.f + (tc.row + 0.5) * tr.e
    groups = {int(k): v for k, v in tc.groupby("field")}
    _CTX.update(geoms=fields.geometry.values, groups=groups, share=share, n_px=n_px, min_share=min_share,
                min_piece_m2=min_piece_m2, has_p=has_p)
    order = [int(i) for i in np.flatnonzero(cand)]
    if processes > 1 and len(order) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes) as pool:
            done = dict(zip(order, pool.imap(_field_rows, order, chunksize=16)))
    else:
        done = {i: _field_rows(i) for i in order}
    rows = []
    for i in range(nf):
        rows += done[i] if i in done else _field_rows(i)
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=fields.crs)
    out["area_ac"] = (out.area / ACRE_M2).round(3)
    # how far the written pieces are from the pixels, per field (areas): this is the honest check of the cuts
    px_cut = t.assign(c=t.final == 82).groupby("field").c.mean()
    f_area = pd.Series(fields.area.values / ACRE_M2)
    out_cut = out.assign(a=np.where(out.predicted == 82, out.area_ac, 0.0)).groupby("field_row").a.sum()
    diff = (out_cut.reindex(f_area.index).fillna(0) - (px_cut.reindex(f_area.index).fillna(0) * f_area))
    out["px_82_ac"] = out.field_row.map((px_cut.reindex(f_area.index).fillna(0) * f_area).round(3))
    out["diff_82_ac"] = out.field_row.map(diff.round(3))
    big = out.diff_82_ac.abs() > np.maximum(0.5, 0.15 * out.field_row.map(f_area))
    out.loc[big & (out.review == ""), "review"] = "check_area"
    print(f"pixels vs written pieces: harvested by pixels {(px_cut.reindex(f_area.index).fillna(0) * f_area).sum():,.3f} ac, "
          f"written {out_cut.sum():,.3f} ac; sum of per-field differences {diff.abs().sum():,.3f} ac; "
          f"fields off by more than 0.5 ac: {int((diff.abs() > 0.5).sum())}, by more than 1 ac: {int((diff.abs() > 1).sum())}")
    out.to_parquet(out_file)
    chk = check_same(fields, out)
    print("input = output check:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in chk.items()})
    n_cut = out[out.cut == "yes"].field_row.nunique()
    print(f"{len(fields)} fields -> {len(out)} pieces; {n_cut} fields cut by straight lines; "
          f"81: {out.area_ac[out.predicted == 81].sum():,.3f} ac, 82: {out.area_ac[out.predicted == 82].sum():,.3f} ac; "
          f"review: {out.review.value_counts().to_dict()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
