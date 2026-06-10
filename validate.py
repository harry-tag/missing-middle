"""
Ground-truth sanity checks for the cliff detector.

Caches the rasterized storeys grid (slow to build) to data/storeys_2025.npz so
scoring/tuning can iterate fast. Samples the cliff score around known Toronto
locations and prints whether each matches its expected built-form pattern.
"""
import os
import numpy as np
from pyproj import Transformer

import cliff_map as cm

CACHE = "data/storeys_2025.npz"

# (name, lat, lon, expectation) — expectation in {hot, cool, dark}
#   hot  = should show a cliff (tower wall or tower-in-park ring)
#   cool = developed but gradient/mid-rise, should be low score
#   dark = little/no high-rise nearby, score ~0 or NaN
SITES = [
    ("St. James Town",      43.6712, -79.3740, "hot"),
    ("Thorncliffe Park",    43.7045, -79.3490, "hot"),
    ("Flemingdon Park",     43.7190, -79.3340, "hot"),
    ("Yonge & Eglinton",    43.7060, -79.3985, "hot"),
    ("Yonge & Sheppard",    43.7615, -79.4110, "hot"),
    ("Yonge & Finch",       43.7805, -79.4150, "hot"),
    ("The Annex",           43.6700, -79.4040, "cool"),
    ("Roncesvalles",        43.6500, -79.4490, "cool"),
    ("Lawrence Park",       43.7280, -79.4030, "dark"),
]


def get_storeys():
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        return d["storeys"], d["transform"], str(d["crs"])
    storeys, transform, crs = cm.load_toronto_storeys()
    np.savez(CACHE, storeys=storeys,
             transform=np.array(transform).reshape(-1)[:6], crs=str(crs))
    return storeys, np.array(transform).reshape(-1)[:6], str(crs)


def affine_from_flat(a):
    from rasterio.transform import Affine
    return Affine(*a[:6])


def sample(score, transform, crs, lat, lon, radius_m=150):
    """Max score within radius_m of (lat, lon). NaN if all-empty."""
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = to_utm.transform(lon, lat)
    col, row = ~transform * (x, y)
    row, col = int(row), int(col)
    rad = max(1, int(radius_m / cm.CELL_M))
    r0, r1 = max(0, row - rad), row + rad + 1
    c0, c1 = max(0, col - rad), col + rad + 1
    patch = score[r0:r1, c0:c1]
    if patch.size == 0 or np.all(np.isnan(patch)):
        return np.nan
    return float(np.nanmax(patch))


def main():
    storeys, tflat, crs = get_storeys()
    transform = affine_from_flat(tflat)

    # Score at the across-the-street scale; report the peak cliff score within
    # rings of increasing radius around each centroid. A "wall" lights up at a
    # small radius (cliff is right at the named corner); a tower-in-the-park
    # "ring" lights up only as the radius reaches the district perimeter.
    # True low-rise stays dark at every radius.
    score = cm.cliff_score(cm.classify(storeys), window_m=150)
    radii = (150, 350, 600)
    print(f"window=150 m  |  hard-cliff share {np.nanmean(score > 0.5):.1%}")
    print(f"peak cliff score within each radius of the named centroid:\n")
    print(f"{'site':22} {'expect':7} " + " ".join(f'r{r:<4}' for r in radii)
          + "   reads as")
    for name, lat, lon, exp in SITES:
        vals = [sample(score, transform, crs, lat, lon, radius_m=r)
                for r in radii]
        cells = " ".join(f"{v:5.2f}" if not np.isnan(v) else "  NaN"
                         for v in vals)
        # interpretation
        local, district = vals[0], vals[-1]
        if exp == "dark":
            reads = "OK dark" if (np.isnan(district) or district < 0.2) \
                else "XX expected dark"
        elif exp == "cool":
            reads = "OK cool locally" if (np.isnan(local) or local < 0.4) \
                else "XX expected cool"
        else:  # hot: a cliff should appear by the district scale
            d = 0.0 if np.isnan(district) else district
            if local > 0.8:
                reads = "OK wall (sharp at edge)"
            elif d > 0.5:
                reads = "OK ring (at perimeter)"
            else:
                reads = "XX expected a cliff"
        print(f"{name:22} {exp:7} {cells}   {reads}")


if __name__ == "__main__":
    main()
