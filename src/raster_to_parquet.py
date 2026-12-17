"""Polygonize a classified raster (81 / 82, 0 = outside) into a GeoParquet file.

Why: one vector file with both classes opens directly in QGIS and keeps the
exact pixel edges of the raster (4-connectivity, no simplification).
Area (acres, 3 dp) is computed in the raster's metric CRS before reprojecting
to EPSG:4326.

Usage: python src/raster_to_parquet.py <in.tif> <out.parquet>
"""
import sys, time
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.validation import make_valid

AC = 4046.8564224
NAMES = {81: "Remaining Cane", 82: "Harvested"}


def main(src, dst):
    t0 = time.time()
    with rasterio.open(src) as ds:
        arr = ds.read(1); tr = ds.transform; crs = ds.crs
    mask = np.isin(arr, list(NAMES))
    rows = []
    for geom, val in shapes(arr, mask=mask, transform=tr, connectivity=4):
        rows.append((int(val), shape(geom)))
    print(f"polygonized {len(rows)} in {time.time()-t0:.1f}s", flush=True)
    gdf = gpd.GeoDataFrame({"predicted": [r[0] for r in rows]},
                           geometry=[r[1] for r in rows], crs=crs)
    gdf["class_name"] = gdf["predicted"].map(NAMES)
    gdf["area_ac"] = (gdf.geometry.area / AC).round(3)
    gdf = gdf[["predicted", "class_name", "area_ac", "geometry"]].to_crs(4326)
    bad = ~gdf.is_valid
    if bad.any():
        def fix(g):
            g = make_valid(g)
            if g.geom_type == "GeometryCollection":
                from shapely.ops import unary_union
                g = unary_union([p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")])
            return g
        gdf.loc[bad, "geometry"] = gdf.loc[bad, "geometry"].apply(fix)
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
        gdf = gdf[gdf.geom_type == "Polygon"].reset_index(drop=True)
    gdf.to_parquet(dst, compression="zstd")
    chk = gpd.read_parquet(dst)
    print("polygons per class:", chk.groupby("predicted").size().to_dict())
    print("area_ac sums:", chk.groupby("predicted")["area_ac"].sum().round(3).to_dict())
    print("largest ac:", chk.groupby("predicted")["area_ac"].max().to_dict())
    print("invalid:", int((~chk.is_valid).sum()), "invalid fixed:", int(bad.sum()))
    print("crs:", chk.crs, "total time %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
