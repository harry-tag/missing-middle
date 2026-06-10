# Toronto Missing-Middle Cliff Map

## Goal

Produce a map of Toronto showing **built-form cliffs**: places where high-rise
(12+ storeys) directly abuts low-rise (≤3 storeys) with little or no mid-rise
(4–11 storeys) in between. Bright areas = "the middle is missing right here."
This is a spatial-discontinuity framing of the missing middle, not a
stock/share framing.

## Status — COMPLETE (real data run working & validated)

`cliff_map.py` runs end-to-end on the real Toronto 3D Massing dataset (2025
vintage, 428k footprints). The synthetic validation (`--synthetic`) still
passes, and the real run reproduces every known-ground-truth pattern below.

### Quickstart

```
uv venv --python 3.12 && uv pip install numpy scipy matplotlib geopandas rasterio requests folium pyproj
python cliff_map.py --synthetic     # validate logic, no downloads
python cliff_map.py                 # real run -> outputs/ (downloads ~81 MB, cached in data/)
python validate.py                  # ground-truth sanity table
```
(The whole stack also installs cleanly on Python 3.14 if you skip the venv.)

### What was fixed to make the real run work

1. **Resource selection** — the package has no GeoJSON; it ships one zipped
   *Shapefile* and one *Multipatch* per year. We now pick the newest
   `3DMassingShapefile_<year>` (footprint polygons w/ height attributes) and
   cache the download under `data/`.
2. **Height column** — the dataset carries `MAX_HEIGHT`/`AVG_HEIGHT` already
   *above grade* (no sea-level subtraction needed). We classify on
   **`AVG_HEIGHT`, not `MAX_HEIGHT`**: MAX is the roof *peak*, which inflates
   pitched-roof houses to 9–12 m so they read as false "mid-rise" — this had
   wiped out the LOW class across residential Toronto (Lawrence Park, the
   Annex, Leaside all came back ~100% mid-rise) and hid real cliffs. AVG
   reflects building bulk; verified low-rise areas now sit at AVG ~6–10 m.
3. **Rasterization** — `MergeAlg.replace` is last-polygon-wins, not max. We
   now sort footprints ascending by storeys so the *tallest* building wins each
   cell (a cliff is about a tower being present, not the cell average).
4. **CRS** — source is EPSG:3857; reprojected to UTM 17N for a metric grid.

### Validation result (`validate.py`, window = 150 m)

| site | reads as |
|---|---|
| Yonge & Sheppard / Finch, St. James Town | **wall** — sharp 1.0 at the edge ✓ |
| Thorncliffe Park, Flemingdon Park, Yonge-Eglinton | **ring** — 1.0 at the district perimeter ✓ |
| The Annex, Roncesvalles | cool locally (mid-rise main streets) ✓ |
| Lawrence Park (deep yellowbelt) | **dark — 0.00 at every radius** ✓ |

Tower-in-the-park districts score low at their all-high *core* and bright at
the perimeter ring — so validation reports peak score within rings of
increasing radius (150/350/600 m) rather than a single point.

### Outputs (`outputs/`)

- `cliff_map.png` — two-panel typology + cliff-score static map (window 300 m)
- `cliff_map_w150/w300/w500.png` — across-the-street / neighbourhood variants
- `cliff_map.html` — folium map, cliff score as a reprojected (EPSG:4326)
  semi-transparent `ImageOverlay`, NaN transparent
- `top_cliffs.csv` — 25 highest contiguous hot zones (connected components
  > 0.5), centroid lat/lon + peak + cell count + neighbourhood name

Top hot zone is Yonge-Doris (the Yonge-Sheppard tower wall); the rest are the
Scarborough/North York tower-in-the-park districts (L'Amoreaux, Henry Farm,
Don Valley Village) and Etobicoke/Humber Bay condo clusters — as expected.

## Tasks (in order)

1. **Environment**: `pip install numpy scipy matplotlib geopandas rasterio
   requests folium` (or use a venv/uv). Verify `python cliff_map.py
   --synthetic` reproduces the demo before touching real data.

2. **Real data run**: `python cliff_map.py`. Expect friction:
   - The CKAN package id is `3d-massing` on
     `https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action`.
     The resource-selection logic in `load_toronto_storeys()` is a best guess;
     inspect `package_show` output and pick the right resource (GeoJSON
     preferred; shapefile zip also fine via geopandas).
   - The height column name varies by vintage (`MAX_HEIGHT`, `AVG_HEIGHT`,
     `HEIGHT_MSL`, `EleZ`, etc.). Print `gdf.columns` and adapt. Heights may
     be metres above sea level rather than above grade — if so, compute
     height = roof elevation − ground elevation (the dataset usually carries
     both). Sanity check: downtown cells should reach 60+ storeys, residential
     streets 2–3.
   - If 3D Massing is too unwieldy, fallback dataset: "Building Outlines"
     (package `building-outlines`) which has a height attribute.
   - Memory: the file is large (several hundred thousand footprints). Stream
     or simplify if needed; rasterization at 50 m cells is the goal.

3. **Outputs**:
   - `outputs/cliff_map.png` — the two-panel static map (already coded).
   - `outputs/cliff_map.html` — **add this**: a folium map with the cliff
     score as a semi-transparent raster/image overlay on a Toronto basemap
     (reproject grid to EPSG:4326; `folium.raster_layers.ImageOverlay` works
     well with a matplotlib-colormapped RGBA array; mask NaN as transparent).
   - `outputs/top_cliffs.csv` — **add this**: the 25 highest-scoring
     contiguous hot zones (label connected components above score 0.5 with
     `scipy.ndimage.label`, take centroid lat/lon and peak score). Reverse
     intersect with neighbourhood names if easy (Toronto Open Data has a
     `neighbourhoods` package), else just coordinates.

4. **Validation against known ground truth** (sanity checks, not unit tests):
   - St. James Town, Thorncliffe Park, Flemingdon Park → bright rings
   - Yonge corridor at Eglinton and at Sheppard/Finch → bright walls
   - Annex / Roncesvalles / main-street mid-rise areas → cool
   - Deep yellowbelt (e.g., Lawrence Park interior) → dark (no high-rise at all)
   If these don't hold, suspect the height units or the storey conversion
   before suspecting the scoring.

## Tunables

- `CELL_M = 50` grid resolution
- `WINDOW_M = 300` adjacency radius; 150 = literal across-the-street cliffs
  only, 500 = neighbourhood-scale. Consider rendering 150/300/500 variants.
- `STOREY_M = 3.0` metres-per-storey conversion
- Class breaks: LOW ≤3, MID 4–11, HIGH ≥12 storeys
- Score: `4 * min(share_high, share_low) * (1 − share_mid)`, shares computed
  over developed cells only, cells with <10% developed neighbourhood are NaN

## Style

Keep it a single script unless it genuinely needs splitting. Print progress
for long steps. Don't add tests beyond the synthetic validation. Commit the
output PNG/HTML to an `outputs/` dir, not the raw downloaded data (gitignore
`data/`).
