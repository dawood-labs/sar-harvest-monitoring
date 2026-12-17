# COPY of the reference project's src/cloudmask.py (copied unchanged; do not edit the logic):
# (the mask must reproduce the reference mask exactly).
"""Local (numpy / scipy) copy of the team's Earth Engine cloud + shadow mask for Sentinel-2.

EE logic reproduced (src/fetch_ndvi_dates.py, mask_s2_logic):
  cloud = s2cloudless prob > prob_thr
  dark  = B8 < drk * 1e4 and SCL != 6 (water)
  cloud projection = every 100 m cell that has a cloud cell within `dist` km along the sun direction
                     (angle 90 - sun azimuth, EE directionalDistanceTransform at 100 m scale)
  bad   = cloud OR (projection AND dark)
  mask  = NOT focal_max(focal_min(bad, r=2), r=buf*2/20)  (both at 20 m scale)
We work on the same grids as EE: 100 m for the projection (aligned to world multiples of 100 m),
20 m for the erosion / dilation (aligned to world multiples of 20 m), the result is expanded back to 10 m.
All parameters are arguments, so re-tuning needs no new download.

    good = mask_s2(b4, b8, prob, scl, sun_azimuth, transform_origin=(x0, y0_top))
b4, b8 are reflectance x 10000 (uint16), prob 0-100 (255 = missing, counted as cloud), scl class,
sun_azimuth in degrees (scalar). Returns bool array, True = clear (usable). Pixels with b4 == 0 are False.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

PIX = 10.0


def _disk(r: float) -> np.ndarray:
    n = int(np.floor(r))
    y, x = np.ogrid[-n:n + 1, -n:n + 1]
    return (x * x + y * y) <= r * r + 1e-9


def _shift_or(dst: np.ndarray, src: np.ndarray, dy: int, dx: int) -> None:
    """dst |= src moved by (dy, dx) (rows down, cols right): dst[y, x] |= src[y - dy, x - dx]."""
    H, W = src.shape
    ys, ye = max(0, dy), min(H, H + dy)
    xs, xe = max(0, dx), min(W, W + dx)
    dst[ys:ye, xs:xe] |= src[ys - dy:ye - dy, xs - dx:xe - dx]


def project_cloud(cld: np.ndarray, sun_azimuth: float, steps: int, sign: int = 1) -> np.ndarray:
    """Cells that see a cloud cell within `steps` cells in direction (90 - sun_azimuth) (math angle,
    counter-clockwise from east, image y pointing north)."""
    ang = np.deg2rad(90.0 - sun_azimuth)
    out = cld.copy()
    for k in range(1, steps + 1):
        dx = int(round(sign * k * np.cos(ang)))
        dy = int(round(-sign * k * np.sin(ang)))        # north = up = fewer rows
        # pixel p sees the cloud at p + (dx, dy): so cloud value at (y+dy, x+dx) -> dst[y, x]
        _shift_or(out, cld, -dy, -dx)
    return out


def mask_s2(b4, b8, prob, scl, sun_azimuth, prob_thr=70, drk=0.15, dist=1, buf=50,
            transform_origin=None, missing_prob_is_cloud=True, erode=2, scl_cloud=(), drk_rel=None, scl_always=()):
    """Return bool 'good' array (True = clear). transform_origin = (x_left, y_top) of the array in metres
    (needed to align the 100 m / 20 m grids like EE; None = grid starts at the array corner).
    Optional extras (defaults = the team's EE function, unchanged):
      erode     radius (20 m pixels) of the focal_min that removes small clouds; 0 = no erosion.
      scl_cloud SCL classes also counted as cloud before erosion / dilation (e.g. (3, 8, 9, 10)).
      scl_always SCL classes that are ALWAYS masked, added AFTER erosion / dilation (not eroded away, no buffer), e.g.
                (3, 8, 9, 10) = cloud shadow + cloud medium / high probability + thin cirrus (user design 8 Dec 2026: the product's own
                cloud / shadow flags first, our algorithm adds what SCL missed). The build script passes (3, 8, 9, 10); here the default stays () so old callers are unchanged.
                Default () = old behaviour. (scl_cloud, by contrast, is mixed into the cloud mask BEFORE erosion.)
      drk_rel   if set, 'dark' = B8 < drk * 1e4 OR B8 < drk_rel * median B8 of the valid non-cloud pixels.
    Note: the dilation radius is buf * 2 / 20 pixels at 20 m = 2 * buf metres (EE's formula), e.g. buf 50 -> 100 m."""
    b4 = np.asarray(b4); H, W = b4.shape
    valid = b4 > 0
    cld = prob > prob_thr
    if not missing_prob_is_cloud:
        cld &= prob != 255
    if len(scl_cloud):
        cld |= np.isin(scl, scl_cloud) & valid
    b8 = np.asarray(b8)
    dark = b8 < drk * 1e4
    if drk_rel is not None:
        ref = b8[valid & ~cld]
        if ref.size:
            dark |= b8 < drk_rel * float(np.median(ref))
    dark &= np.asarray(scl) != 6

    def phase(f):                                # pixel offset of the first full coarse cell (rows, cols)
        if transform_origin is None:
            return 0, 0
        x0, y0 = transform_origin
        px = int(round((-x0) % (f * PIX) / PIX)) % f
        py = int(round((y0) % (f * PIX) / PIX)) % f
        return py, px

    # ---- 100 m: cloud projection along the sun direction
    f = 10
    py, px = phase(f)
    c100 = cld[py + f // 2::f, px + f // 2::f]   # value at the cell centre (EE nearest-neighbour reproject)
    steps = int(round(dist * 10))
    p100 = project_cloud(c100, sun_azimuth, steps)
    proj = np.zeros((H, W), bool)
    up = np.repeat(np.repeat(p100, f, 0), f, 1)
    r0 = py                                      # coarse cells begin at pixel (py, px)
    h, w = min(up.shape[0], H - r0), min(up.shape[1], W - px)
    proj[r0:r0 + h, px:px + w] = up[:h, :w]
    bad = cld | (proj & dark)

    # ---- 20 m: focal_min(2) then focal_max(buf*2/20)
    f = 2
    py, px = phase(f)
    b20 = bad[py::f, px::f]
    er = ndi.binary_erosion(b20, _disk(erode), border_value=1) if erode > 0 else b20
    di = ndi.binary_dilation(er, _disk(buf * 2 / 20.0), border_value=0) if buf > 0 else er
    big = np.repeat(np.repeat(di, f, 0), f, 1)
    bad10 = np.zeros((H, W), bool)
    h, w = min(big.shape[0], H - py), min(big.shape[1], W - px)
    bad10[py:py + h, px:px + w] = big[:h, :w]
    if len(scl_always):
        bad10 |= np.isin(scl, scl_always)
    return valid & ~bad10
