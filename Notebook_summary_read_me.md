# disco-tif notebooks
<!-- auto-generated 2026-11-16, updated 2026-12-05 -->

The two 0.0.x notebooks (`process_tiff_from_functions.ipynb`, `streamlined_example_usage.ipynb`) were removed in Phase 6 (burningsage/disco-tif#7) along with the API they drove. They remain in the history and in the `release-0.0.3` tag, and run only against `disco-tif<0.1`.

---

### `example_notebooks/hillshade_pca_example.ipynb`
- **Role:** visualization
- **Purpose:** Thin driver for the 0.1.0 API. Downloads two adjacent 1 m USGS 3DEP LiDAR tiles if they are missing, fits one hillshade PCA basis to both with `fit_basis`, writes each tile's component, RGB and basis-JSON products with `apply_basis` and the single hillshades in `HILLSHADES` with `hillshade`, and plots two figures of a crop: a 7x3 grid with the DTM on top, the three components in the middle row and the RGB composite below, a 2x2 grid with a hillshade and each component draped over the DTM, and a 2x2 slope figure (slope of the DTM, PC1 as float32 scores, the slope of PC1 alone and draped over the DTM) from `slope` on the view tile. All three figures are README images. It ends with the GDAL VRT recipe for seamless products across tiles.
- **Key Imports:** `pathlib`, `urllib.request`, `matplotlib`, `numpy`, `rasterio`, `disco_tif`
- **Configurable Parameters:** `TILES` (local name to source URL), `AZIMUTHS`, `ALTITUDES`, `HILLSHADES` (single hillshades as azimuth/altitude pairs), `Z_UNITS`, `VIEW_TILE`, `VIEW` (figure crop in cells), `OVERLAY_ALPHA`, `SLOPE_STRETCH` (percentile that tops each slope color scale)
- **Data I/O:**
  - In: `../example_data/USGS_LiDAR/USGS_LiDAR_1.tif` and `_2.tif`, single-band float32 GeoTIFF DTMs in meters, EPSG:26913, downloaded from the USGS staged-products bucket on first run (about 240 MB each)
  - Out: `../example_data/USGS_LiDAR/hspca/`: `<tile>_hspca_c1/c2/c3.tif` (uint8), `<tile>_hspca_rgb.tif`, `<tile>_hspca_basis.json`, `<tile>_hs<azimuth>_<altitude>.tif`, for the view tile `float32/<tile>_hspca_c1/c2/c3.tif` (raw scores), `<tile>_slope.tif` and `<tile>_hspca_c1_slope.tif` (degrees, float32), and `hspca_example.png`, `hspca_overlay.png`, `hspca_slope.png`
- **Known Input Formats:** primary format only (GeoTIFF); the library reads anything rasterio opens, including a GDAL VRT mosaic
- **Environment:** a scratch Python 3.12 venv (numpy 2.5.5, rasterio 1.5.2, matplotlib), disco-tif 0.1.1 editable plus the unreleased z_factor and slope changes; last run 2026-12-05 (scratch copy writing to a scratch folder)
- **TODOs / FIXMEs:** None found
- **Proposed Rename:** None
- **GeoWrangler Match:** None; GeoWrangler's `raster_processing_notebooks/process_tiff_from_functions.ipynb` is an edited copy of the removed 0.0.x notebook and gets moved to this API after the 0.1.0 release
- **Customizations vs. GeoWrangler:** Not applicable
- **GeoWrangler Upstream Notes:** None. The direction is the reverse: GeoWrangler will depend on disco-tif 0.1.
