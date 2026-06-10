"""
Missing-middle "cliff" detector for Toronto.

Maps spatial discontinuities in built form: places where high-rise (12+ storeys)
sits directly against low-rise (<=3 storeys) with little or no mid-rise (4-11)
in between. High cliff score = abrupt high->low transition = missing middle edge.

Method
------
1. Rasterize building heights onto a 50 m grid (max storeys per cell).
2. Classify cells: EMPTY / LOW (<=3) / MID (4-11) / HIGH (12+).
3. For each cell, compute typology shares among *developed* cells within a
   ~300 m window. Empty land (parks, water, rail) is excluded from the
   denominator, so a ravine between towers and houses doesn't create a
   false "healthy gradient" -- but it also doesn't count as low-rise.
4. Cliff score = 4 * min(share_high, share_low) * (1 - share_mid)
   -> 0 when either extreme is absent, or when mid-rise blends the two.
   -> ~1 at a hard 50/50 tower/house boundary with zero mid-rise.

Usage
-----
  python cliff_map.py --synthetic          # validates logic on a fake Toronto
  python cliff_map.py                      # real run (downloads Toronto Open Data;
                                           # requires geopandas, rasterio, requests)
"""

import argparse
import os
import re
import numpy as np
from scipy.ndimage import uniform_filter

# ----------------------------- parameters -----------------------------------

CELL_M = 50            # grid cell size, metres
WINDOW_M = 300         # neighbourhood radius for share computation
MIN_DEV_FRAC = 0.10    # need >=10% developed cells in window to score at all

LOW_MAX_STOREYS = 3
MID_MAX_STOREYS = 11
STOREY_M = 3.0         # metres per storey when converting building heights

EMPTY, LOW, MID, HIGH = 0, 1, 2, 3

# ----------------------------- core scoring ---------------------------------

def classify(storeys: np.ndarray) -> np.ndarray:
    """Storey-count grid -> typology class grid."""
    cls = np.zeros_like(storeys, dtype=np.uint8)
    cls[(storeys >= 1) & (storeys <= LOW_MAX_STOREYS)] = LOW
    cls[(storeys > LOW_MAX_STOREYS) & (storeys <= MID_MAX_STOREYS)] = MID
    cls[storeys > MID_MAX_STOREYS] = HIGH
    return cls


def cliff_score(cls: np.ndarray, cell_m: float = CELL_M,
                window_m: float = WINDOW_M) -> np.ndarray:
    """Bimodality-based cliff score in [0, 1] for each cell."""
    size = max(3, int(round(2 * window_m / cell_m)) | 1)  # odd window width

    developed = (cls != EMPTY).astype(float)
    dev_frac = uniform_filter(developed, size=size, mode="constant")

    def share(klass):
        num = uniform_filter((cls == klass).astype(float), size=size,
                             mode="constant")
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(dev_frac > 0, num / dev_frac, 0.0)

    s_low, s_mid, s_high = share(LOW), share(MID), share(HIGH)

    score = 4.0 * np.minimum(s_high, s_low) * (1.0 - s_mid)
    score[dev_frac < MIN_DEV_FRAC] = np.nan      # don't score open land
    return np.clip(score, 0, 1)

# ----------------------------- synthetic city -------------------------------

def synthetic_toronto(seed=7):
    """
    A fake city with Toronto's pathologies baked in, to validate the detector:

      A. downtown core with a proper mid-rise fringe   -> should score LOW
      B. avenue corridors of mid-rise through houses   -> should score LOW
      C. tower-in-the-park islands amid low-rise       -> should score HIGH
      D. a 'tower wall' corridor abutting side streets -> should score HIGH
      E. lake + ravine (empty)                         -> masked, no false cliffs
    """
    rng = np.random.default_rng(seed)
    H, W = 240, 320                       # 12 km x 16 km at 50 m cells
    storeys = np.zeros((H, W), dtype=float)

    yy, xx = np.mgrid[0:H, 0:W]

    # base low-rise fabric (the yellowbelt), with gaps for streets/yards
    lowrise = rng.random((H, W)) < 0.85
    storeys[lowrise] = rng.integers(1, 3, size=lowrise.sum())

    def disk(cy, cx, r):
        return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2

    # E. lake along the south edge + a diagonal ravine
    lake = yy > H - 25
    ravine = np.abs((xx - 40) - 1.4 * (H - yy)) < 5
    storeys[lake | ravine] = 0

    # A. downtown: high-rise core ringed by mid-rise (healthy gradient)
    core_c = (H - 55, 160)
    storeys[disk(*core_c, 22)] = rng.integers(4, 11, size=disk(*core_c, 22).sum())
    storeys[disk(*core_c, 12)] = rng.integers(15, 60, size=disk(*core_c, 12).sum())

    # B. two mid-rise avenues radiating through the low-rise fabric
    ave1 = (np.abs(yy - (H - 90)) < 2) & (xx > 60) & (xx < 260)
    ave2 = (np.abs(xx - 160) < 2) & (yy > 30) & (yy < H - 40)
    for ave in (ave1, ave2):
        storeys[ave] = rng.integers(4, 8, size=ave.sum())

    # C. tower-in-the-park islands dropped straight into low-rise
    for cy, cx in [(70, 70), (60, 250), (130, 270)]:
        pad = disk(cy, cx, 9)
        storeys[pad] = 0                                  # the 'park'
        towers = pad & (rng.random((H, W)) < 0.18)
        storeys[towers] = rng.integers(18, 35, size=towers.sum())

    # D. tower wall along an avenue, no mid-rise step-down (Yonge-Eglinton-ish)
    wall = (np.abs(yy - 40) < 2) & (xx > 80) & (xx < 150)
    storeys[wall] = rng.integers(20, 40, size=wall.sum())

    return storeys

# ----------------------------- real-data path -------------------------------

CKAN = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action"
PKG_3D_MASSING = "3d-massing"
DATA_DIR = "data"
UTM17N = 32617  # metric CRS for the grid (Toronto)


def _pick_massing_resource(pkg):
    """
    Pick the newest *footprint* shapefile from the 3D Massing package.

    The package holds one zipped shapefile and one zipped multipatch per year.
    We want the Shapefile (2D footprint polygons carrying MAX/AVG_HEIGHT
    attributes), NOT the Multipatch (true-3D geometry we'd have to flatten).
    Resource names look like '3DMassingShapefile_2025_WGS84.zip'.
    """
    cands = []
    for r in pkg["resources"]:
        name = r["name"].lower()
        if "shapefile" in name and "multipatch" not in name:
            m = re.search(r"(19|20)\d{2}", name)   # the vintage year
            year = int(m.group()) if m else 0
            cands.append((year, r))
    if not cands:
        raise RuntimeError("no footprint shapefile resource found in 3d-massing")
    year, res = max(cands, key=lambda t: t[0])
    return year, res


def _download_cached(url, dest):
    """Download url to dest unless already present. Returns dest path."""
    import requests
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"using cached {dest} ({os.path.getsize(dest)/1e6:.0f} MB)")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {url} ...")
    with requests.get(url, timeout=600, stream=True) as r:
        r.raise_for_status()
        total = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                total += len(chunk)
    print(f"  -> {dest} ({total/1e6:.0f} MB)")
    return dest


def load_toronto_storeys(cell_m=CELL_M):
    """
    Download Toronto 3D Massing building footprints and rasterize max storeys
    onto a cell_m grid. Run locally (open.toronto.ca must be reachable).
    Returns (storeys_grid, transform, crs) for georeferenced output.

    Notes on the real dataset (verified against the 2025 vintage):
      * geometry is footprint polygons in EPSG:3857; we reproject to UTM 17N.
      * MAX_HEIGHT / AVG_HEIGHT are heights ABOVE GRADE in metres (already; no
        sea-level subtraction needed -- HEIGHT_MSL - SURF_ELEV == AVG_HEIGHT).
      * We classify on AVG_HEIGHT, not MAX_HEIGHT. MAX is the roof *peak*,
        inflated by pitched roofs (houses read as 9-12 m -> false "mid-rise")
        and by mechanical penthouses/spires on towers. AVG reflects the
        building's bulk, which is what built-form typology should key on:
        verified low-rise areas (Lawrence Park, Leaside) sit at AVG ~6-10 m
        (LOW), while towers stay 40 m+ (HIGH). Using MAX wiped out the LOW
        class across residential Toronto and hid real cliffs.
      * AVG_HEIGHT is always populated; fall back to MAX only if it were 0.
      * rasterio has no 'max' merge, so we sort footprints ascending by storeys
        and rasterize with 'replace' -> the TALLEST building wins each cell.
        (A cliff is about a tower being *present* in a cell, not the average.)
    """
    import requests, geopandas as gpd
    from rasterio import features
    from rasterio.enums import MergeAlg
    from rasterio.transform import from_origin

    pkg = requests.get(f"{CKAN}/package_show",
                       params={"id": PKG_3D_MASSING}, timeout=120
                       ).json()["result"]
    year, res = _pick_massing_resource(pkg)
    print(f"3D Massing resource: {res['name']} (vintage {year})")
    local = _download_cached(res["url"],
                             os.path.join(DATA_DIR, f"3dmassing_{year}.zip"))

    print("reading footprints ...")
    gdf = gpd.read_file(f"zip://{local}",
                        columns=["MAX_HEIGHT", "AVG_HEIGHT"])
    print(f"  {len(gdf):,} footprints")

    # height above grade, metres -> storeys (>=1 for any building)
    havg = gdf["AVG_HEIGHT"].fillna(0).to_numpy(dtype=float)
    hmax = gdf["MAX_HEIGHT"].fillna(0).to_numpy(dtype=float)
    height = np.where(havg > 0, havg, hmax)   # bulk height, not roof peak
    gdf["storeys"] = np.maximum(1.0, height / STOREY_M)

    gdf = gdf.to_crs(epsg=UTM17N)            # metric grid
    gdf = gdf.sort_values("storeys")         # tallest rasterized last

    minx, miny, maxx, maxy = gdf.total_bounds
    w = int(np.ceil((maxx - minx) / cell_m))
    h = int(np.ceil((maxy - miny) / cell_m))
    transform = from_origin(minx, maxy, cell_m, cell_m)
    print(f"rasterizing onto {h} x {w} grid @ {cell_m} m ...")

    grid = features.rasterize(
        ((geom, s) for geom, s in zip(gdf.geometry, gdf["storeys"])),
        out_shape=(h, w), transform=transform, fill=0,
        merge_alg=MergeAlg.replace, dtype="float32",
    )
    return grid, transform, gdf.crs

# ----------------------------- rendering ------------------------------------

def render(storeys, score, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    cls = classify(storeys)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7), dpi=130)

    cmap_t = ListedColormap(["#dfe8ef", "#f5c84c", "#e8743b", "#7a1f3d"])
    norm_t = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], cmap_t.N)
    axes[0].imshow(cls, cmap=cmap_t, norm=norm_t, interpolation="nearest")
    axes[0].set_title("Built-form typology\n(grey=empty  yellow=low  "
                      "orange=mid  maroon=high)")

    masked = np.ma.masked_invalid(score)
    im = axes[1].imshow(masked, cmap="inferno", vmin=0, vmax=1,
                        interpolation="bilinear")
    axes[1].set_title("Cliff score — high\u2194low adjacency with no mid-rise\n"
                      "(bright = the middle is missing right here)")
    fig.colorbar(im, ax=axes[1], shrink=0.8)

    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    print(f"wrote {out_png}")

# ----------------------------- geo outputs ----------------------------------

def _score_to_4326(score, transform, crs):
    """
    Warp the metric-grid score raster to EPSG:4326. Returns
    (rgba_uint8, [west, south, east, north]) where NaN cells are transparent.
    """
    import matplotlib.cm as cm
    from rasterio.warp import calculate_default_transform, reproject, Resampling

    src_h, src_w = score.shape
    left, top = transform * (0, 0)
    right, bottom = transform * (src_w, src_h)

    dst_transform, dw, dh = calculate_default_transform(
        crs, "EPSG:4326", src_w, src_h, left, bottom, right, top)

    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(source=score.astype("float32"), destination=dst,
              src_transform=transform, src_crs=crs,
              dst_transform=dst_transform, dst_crs="EPSG:4326",
              src_nodata=np.nan, dst_nodata=np.nan,
              resampling=Resampling.bilinear)

    w0, n0 = dst_transform * (0, 0)
    e0, s0 = dst_transform * (dw, dh)

    rgba = cm.inferno(np.clip(np.nan_to_num(dst, nan=0.0), 0, 1), bytes=True)
    rgba[..., 3] = np.where(np.isnan(dst), 0, 255).astype(np.uint8)
    return rgba, [w0, s0, e0, n0]


def write_html(score, transform, crs, out_html):
    """folium map with the cliff score as a semi-transparent image overlay."""
    import folium
    rgba, (w, s, e, n) = _score_to_4326(score, transform, crs)
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=11,
                   tiles="CartoDB positron")
    folium.raster_layers.ImageOverlay(
        image=rgba, bounds=[[s, w], [n, e]], opacity=0.7,
        name="cliff score", interactive=False, cross_origin=False,
    ).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(out_html)
    print(f"wrote {out_html}")


def _load_neighbourhoods():
    """Best-effort fetch of the Toronto neighbourhoods polygons (EPSG:4326)."""
    import requests, geopandas as gpd
    try:
        pkg = requests.get(f"{CKAN}/package_show",
                           params={"id": "neighbourhoods"}, timeout=60
                           ).json()["result"]
        # the direct-download .geojson resource (not the datastore dump,
        # which 400s); current 158-neighbourhood vintage, not 'historical'
        res = next(r for r in pkg["resources"]
                   if r.get("format", "").lower() == "geojson"
                   and r["url"].lower().endswith(".geojson")
                   and "historical" not in r["name"].lower())
        gdf = gpd.read_file(res["url"]).to_crs(epsg=4326)
        ncol = next((c for c in gdf.columns
                     if "name" in c.lower() or "area_na" in c.lower()), None)
        return gdf, ncol
    except Exception as exc:                       # noqa: BLE001
        print(f"  (neighbourhood lookup skipped: {exc})")
        return None, None


def write_top_cliffs(score, transform, crs, out_csv, n=25, thresh=0.5):
    """
    Label connected hot zones (score > thresh), keep the top-n by peak score,
    and write centroid lat/lon + peak + size, with neighbourhood names if easy.
    """
    import csv
    from scipy.ndimage import label
    from pyproj import Transformer

    hot = np.nan_to_num(score, nan=0.0) > thresh
    lab, nlab = label(hot)
    if nlab == 0:
        print(f"no hot zones above {thresh}; nothing to write")
        return

    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    rows = []
    for i in range(1, nlab + 1):
        ys, xs = np.where(lab == i)
        peak = float(np.nanmax(score[ys, xs]))
        # centroid weighted toward the hottest part of the zone
        wv = np.nan_to_num(score[ys, xs], nan=0.0)
        cy = float(np.average(ys, weights=wv))
        cx = float(np.average(xs, weights=wv))
        x_m, y_m = transform * (cx + 0.5, cy + 0.5)
        lon, lat = to_wgs.transform(x_m, y_m)
        rows.append({"peak_score": round(peak, 3),
                     "cells": int(ys.size),
                     "lat": round(lat, 5), "lon": round(lon, 5)})

    rows.sort(key=lambda r: (-r["peak_score"], -r["cells"]))
    rows = rows[:n]

    nb, ncol = _load_neighbourhoods()
    if nb is not None and ncol:
        import geopandas as gpd
        from shapely.geometry import Point
        pts = gpd.GeoDataFrame(
            rows, geometry=[Point(r["lon"], r["lat"]) for r in rows],
            crs="EPSG:4326")
        joined = gpd.sjoin(pts, nb[[ncol, "geometry"]], how="left",
                           predicate="within")
        names = joined[ncol].fillna("").tolist()
        for r, name in zip(rows, names):
            r["neighbourhood"] = name

    fields = ["rank", "peak_score", "cells", "lat", "lon", "neighbourhood"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wtr.writeheader()
        for rank, r in enumerate(rows, 1):
            r["rank"] = rank
            wtr.writerow(r)
    print(f"wrote {out_csv} ({len(rows)} hot zones)")

# ----------------------------- main ------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="run on a synthetic Toronto-like city (no downloads)")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--out", default=None,
                    help="PNG path (default: <outdir>/cliff_map[_synthetic].png)")
    ap.add_argument("--window", type=float, default=WINDOW_M,
                    help="canonical adjacency radius in metres for the HTML/CSV "
                         "(150=across-the-street, 500=neighbourhood-scale)")
    ap.add_argument("--variants", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="also write 150/300/500 m PNG variants (real data)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    tag = "_synthetic" if args.synthetic else ""
    out_png = args.out or os.path.join(args.outdir, f"cliff_map{tag}.png")

    transform = crs = None
    if args.synthetic:
        storeys = synthetic_toronto()
    else:
        storeys, transform, crs = load_toronto_storeys()

    cls = classify(storeys)
    score = cliff_score(cls, window_m=args.window)
    render(storeys, score, out_png)

    if not args.synthetic:
        write_html(score, transform, crs,
                   os.path.join(args.outdir, "cliff_map.html"))
        write_top_cliffs(score, transform, crs,
                         os.path.join(args.outdir, "top_cliffs.csv"))
        if args.variants:
            for w in (150, 300, 500):
                render(storeys, cliff_score(cls, window_m=w),
                       os.path.join(args.outdir, f"cliff_map_w{w}.png"))

    valid = score[~np.isnan(score)]
    print(f"cells scored: {valid.size:,} | "
          f"share above 0.5 (hard cliffs): {(valid > 0.5).mean():.1%} | "
          f"max score: {valid.max():.2f}")


if __name__ == "__main__":
    main()
