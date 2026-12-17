# disco-tif notebooks
<!-- auto-generated 2026-11-16, updated 2026-12-17 -->

The two 0.0.x notebooks (`process_tiff_from_functions.ipynb`, `streamlined_example_usage.ipynb`) were removed in Phase 6 (burningsage/disco-tif#7) along with the API they drove. They remain in the history and in the `release-0.0.3` tag, and run only against `disco-tif<0.1`.

---

### `example_notebooks/hillshade_pca_example.ipynb`
- **Role:** visualization
- **Purpose:** Thin driver for the 0.1.0 API. Downloads two adjacent 1 m USGS 3DEP LiDAR tiles if they are missing, fits one hillshade PCA basis to both with `fit_basis`, writes each tile's component, RGB and basis-JSON products with `apply_basis` and the single hillshades in `HILLSHADES` with `hillshade`, and plots two figures of a crop: a 7x3 grid with the DTM on top, the three components in the middle row and the RGB composite below, a 2x2 grid with a hillshade and each component draped over the DTM, and a 2x2 slope figure (slope of the DTM, PC1 as float32 scores, the slope of PC1 alone and draped over the DTM) from `slope` on the view tile. All three figures are README images. It ends with the `disco-tif vrt` recipe (`build_vrt`, 0.3.0) for seamless products across tiles; that cell is text only.
- **Key Imports:** `pathlib`, `urllib.request`, `matplotlib`, `numpy`, `rasterio`, `disco_tif`
- **Configurable Parameters:** `TILES` (local name to source URL), `AZIMUTHS`, `ALTITUDES`, `HILLSHADES` (single hillshades as azimuth/altitude pairs), `Z_UNITS`, `VIEW_TILE`, `VIEW` (figure crop in cells), `OVERLAY_ALPHA`, `SLOPE_STRETCH` (percentile that tops each slope color scale)
- **Data I/O:**
  - In: `../example_data/USGS_LiDAR/USGS_LiDAR_1.tif` and `_2.tif`, single-band float32 GeoTIFF DTMs in meters, EPSG:26913, downloaded from the USGS staged-products bucket on first run (about 240 MB each)
  - Out: `../example_data/USGS_LiDAR/hspca/`: `<tile>_hspca_c1/c2/c3.tif` (uint8), `<tile>_hspca_rgb.tif`, `<tile>_hspca_basis.json`, `<tile>_hs<azimuth>_<altitude>.tif`, for the view tile `float32/<tile>_hspca_c1/c2/c3.tif` (raw scores), `<tile>_slope.tif` and `<tile>_hspca_c1_slope.tif` (degrees, float32), and `hspca_example.png`, `hspca_overlay.png`, `hspca_slope.png`
- **Known Input Formats:** primary format only (GeoTIFF); the library reads anything rasterio opens, including a GDAL VRT mosaic
- **Environment:** a scratch Python 3.12 venv (numpy 2.5.5, rasterio 1.5.2, matplotlib), disco-tif 0.1.1 editable plus the unreleased z_factor and slope changes; last run 2026-12-05 (scratch copy writing to a scratch folder)
- **TODOs / FIXMEs:** None found
- **Proposed Rename:** None

---

### `example_notebooks/synthetic_resistivity_example.ipynb`
- **Role:** visualization
- **Purpose:** Worked example of `z_factor` and `slope` on a raster that is not an elevation. Builds a seeded synthetic log10-resistivity depth slice with `synthetic_slice.py` (smooth background, conductive basin, resistive channel, fault), and a copy with flight-line level errors. Picks `z_factor` with the README recipe (median slope at 30 degrees), fits and applies a basis, writes a hillshade, the slope of the slice, float32 PC1 and the slope of PC1, and plots three README figures: the products at the suggested factor, PC1 and its slope at 0.1x / 1x / 10x that factor, and the slice with and without flight-line stripes. Runs in seconds and downloads nothing.
- **Key Imports:** `pathlib`, `matplotlib`, `numpy`, `rasterio`, `disco_tif`, `synthetic_slice`
- **Configurable Parameters:** `N_CELLS`, `CELL`, `CRS`, `SEED`, `NOISE` and `NOISE_CELLS` (inversion-like noise), `STRIPE` and `LINE_SPACING` (flight-line level errors), `AZIMUTHS`, `ALTITUDES`, `SUN`, `TARGET_SLOPE`, `SWEEP` (multiples of the suggested z_factor), `RHO_RANGE`, `SLOPE_STRETCH`, `OVERLAY_ALPHA`
- **Data I/O:**
  - In: none; the slice is generated
  - Out: `../example_data/synthetic_resistivity/` (git-ignored): `slice_log10.tif` and `slice_striped_log10.tif` (float32, log10 ohm.m, EPSG:32613), the hillshade and slope of the slice, a folder per run (`suggested/`, `z_factor_<m>x/`, `striped/`) with the uint8 products, `float32/` components and `pc1_slope.tif`, and `hspca_resistivity.png`, `hspca_z_factor.png`, `hspca_stripes.png`
- **Known Input Formats:** not applicable (generated input)
- **Environment:** a scratch Python 3.12 venv (numpy 2.5.5, rasterio 1.5.2, matplotlib 3.11.2), disco-tif 0.1.1 editable plus the unreleased 0.2.0 changes on master; last run 2026-12-11 (scratch copy writing to a scratch folder)
- **TODOs / FIXMEs:** None found
- **Proposed Rename:** None

### `example_notebooks/synthetic_slice.py`
- **Role:** utility
- **Purpose:** Helper module for the synthetic resistivity notebook: `synthetic_slice` builds the seeded log10-resistivity slice (smooth FFT-filtered noise, optional east-west flight-line level errors), `write_slice` writes it as a float32 GeoTIFF with NaN nodata, and `suggested_z_factor` is the README recipe (the factor that puts the median slope at a target angle, gradient per CRS unit).
- **Key Imports:** `numpy`, `rasterio`
- **Configurable Parameters:** function keywords only (`n_cells`, `noise`, `noise_cells`, `stripe`, `line_spacing`, `seed`; `cell`, `crs`, `origin`; `slope`)
- **Data I/O:**
  - In: none, or a raster path for `suggested_z_factor`
  - Out: the GeoTIFF `write_slice` is given
- **Known Input Formats:** GeoTIFF (anything rasterio opens, for `suggested_z_factor`)
- **Environment:** same as the notebook above
- **TODOs / FIXMEs:** None found
- **Proposed Rename:** None

---

### `docs/art/make_art.py`
- **Role:** visualization
- **Purpose:** Draws the project's pixel art: planet Earth in sunglasses and headphones at a DJ booth under a disco ball, spinning two square raster tiles. The tiles are real disco-tif output, hillshade PCA RGB composites of a synthetic DEM and of `synthetic_slice`, block-averaged to 8 x 8 cells. Everything is drawn on a small canvas with numpy and scaled up with nearest-neighbor. Writes a 64-frame looping banner GIF (60 ms a frame; the planet turns once, the tiles twice), its first frame as a PNG, a 1280x640 GitHub social card as a GIF (128 colors, kept under GitHub's 1 MB limit) and a still PNG, and a 512x512 logo. Runs in about a second.
- **Key Imports:** `numpy`, `rasterio`, `PIL` (Pillow), `disco_tif`, `synthetic_slice`
- **Configurable Parameters:** the `WIDE` and `LOGO` layout dicts (planet radius and position, booth, deck and mixer geometry, disco ball, booth label), `PARTY` and the other palette constants, `LAND_ROWS` (the 32 x 16 world map), frame count and frame time in `main`
- **Data I/O:**
  - In: none; the DEM and the slice are generated
  - Out: `docs/images/` by default, or the folder given as the first argument: `disco_tif_banner.gif`, `disco_tif_banner.png`, `disco_tif_social.gif`, `disco_tif_social.png`, `disco_tif_logo.png`
- **Known Input Formats:** not applicable (generated input)
- **Environment:** a scratch Python 3.12 venv (numpy 2.5.5, rasterio 1.5.2, Pillow 13.0.0), disco-tif editable at the 0.2.0 changes on master; last run 2026-12-11, writing to a scratch folder and to `docs/images/`
- **TODOs / FIXMEs:** None found
- **Proposed Rename:** None
