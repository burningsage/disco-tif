# History

## 0.3.0 (2026-12-18)

* `build_vrt` (`disco-tif vrt`) writes a VRT mosaic of tiles on one grid, the same file `gdalbuildvrt` writes, without needing the GDAL command line tools. Run on the VRT, tiles cut from one DEM give products with no seams. Tiles off the grid are refused by name. Closes the seams issue (#8).

## 0.2.0 (2026-12-11)

* `z_factor` (`--z-factor`) for vertical exaggeration, and for shading rasters that are not elevations, such as resistivity depth slices. It is stored in the basis and reused by `apply_basis`.
* `slope` (`disco-tif slope`) writes the slope in degrees, float32 with NaN nodata, using the same gradients, units and `z_factor` as the hillshades. On a float32 component it gives the slope-of-PC1 edge map.
* README and example notebook: a slope figure (slope of the DTM and of PC1).
* A second example notebook on a synthetic resistivity slice, with README figures for picking `z_factor`, comparing factors, and the effect of flight-line stripes. It needs only numpy, rasterio and matplotlib, and downloads nothing.
* Pixel-art banner, logo and animated social card: planet Earth DJing two raster tiles made with disco-tif. `docs/art/make_art.py` draws them.
* Basis JSON format version 2 adds `z_factor`. Version 1 files still load, with `z_factor = 1`; disco-tif 0.1 refuses version 2 files.

## 0.1.1 (2026-12-02)

* README images and links are absolute GitHub URLs, so they show on PyPI.

## 0.1.0 (2026-12-02)

* Rewrite focused on principal-component hillshades: closed-form 3x3 PCA, streaming over raster blocks, cell-size and CRS aware gradients, and one basis shared across many rasters. See `plans/hillshade_pca_rewrite.md`.
* Development moves to https://github.com/burningsage/disco-tif.
* A `disco-tif` command line tool (`hspca`, `fit-basis`, `apply-basis`, `hillshade`).
* New README and one example notebook on two public USGS 3DEP LiDAR tiles. Releases publish to PyPI from GitHub Actions on a version tag.
* Packaging moves from setup.py to pyproject.toml. Dependencies drop to numpy and rasterio; earthpy, pandas, seaborn and scikit-learn are no longer required.
* Breaking: the 0.0.x functions are removed. Pin `disco-tif<0.1` to keep them.
* Breaking: colorizing, the color LUT files, the MapServer mapfile writers and the plotting helpers are gone with no replacement.

## 0.0.3 (2024-05-14)

* Last release from emerald-geomodelling/disco-tif.

## 0.0.2 (2024-04-17)

* Updated so that it works as a licensed, stand-alone library.

## 0.0.1 (2024-04-17)

* Initial release.
