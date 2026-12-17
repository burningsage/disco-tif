# disco-tif

<p align="center"><img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/disco_tif_banner.gif" width="720" alt="Pixel art: planet Earth in sunglasses and headphones at the decks under a disco ball, spinning two square raster tiles"></p>

*The records are disco-tif output: hillshade PCA composites of a synthetic DEM and of the synthetic resistivity slice from the second example. Drawn by [`docs/art/make_art.py`](https://github.com/burningsage/disco-tif/blob/master/docs/art/make_art.py).*

Principal-component hillshades for digital elevation models, at any raster size.

<img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/hspca_example.jpg" width="500" alt="A 1 m LiDAR DTM, its three hillshade principal components and their RGB composite">

*A 2.5 km crop of a 1 m USGS 3DEP LiDAR tile near Blue Mesa Reservoir, Colorado. Top: the DTM. Middle: the three principal components of 16 hillshades (8 azimuths at 30 and 60 degrees), with the share of variance each explains. Bottom: the three components as an RGB composite. Made by the [example notebook](https://github.com/burningsage/disco-tif/blob/master/example_notebooks/hillshade_pca_example.ipynb).*

A single hillshade hides every feature that runs parallel to its sun. The usual fix is to shade from many directions and reduce the stack with principal component analysis, so the first few components carry the relief from all of them (Devereux et al. 2008). disco-tif does that without ever building the stack, which makes it fast and lets it stream rasters of any size in fixed memory.

## Install

```bash
pip install disco-tif
```

It needs only numpy and rasterio.

## Quick start

From the command line:

```bash
disco-tif hspca dtm.tif
```

That writes `dtm_hspca_c1.tif`, `_c2.tif` and `_c3.tif` (one uint8 GeoTIFF per component), `dtm_hspca_rgb.tif` (the three as an RGB composite) and `dtm_hspca_basis.json` next to the DEM. Use `--out-dir` to put them elsewhere, and `disco-tif hspca --help` for the sun angles, the stretch and the other options.

From Python:

```python
import disco_tif

products = disco_tif.hillshade_pca("dtm.tif", "out/")
products["c1"]   # path to the first component
```

## Using the components

The components are shading layers, so in a GIS they go where a hillshade would: on top of the elevation colors, with some transparency. The figure below drapes an ordinary hillshade and each component over the DTM at 50 % opacity. On this tile PC1 and PC2 act like hillshades lit from two nearly perpendicular directions, about 280 and 10 degrees (the sun direction of a component is `atan2(east, north)` of its weights in the basis JSON), and PC3 follows slope, bright where the ground is flat and dark where it is steep.

<img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/hspca_overlay.jpg" width="600" alt="An ordinary hillshade and PC1-PC3 draped at 50 % opacity over the DTM colored with the terrain colormap">

*The same crop with a hillshade (sun at 315/45) and PC1-PC3 each draped at 50 % opacity over the DTM, colored with matplotlib's terrain colormap.*

`disco-tif hillshade` writes the single hillshade for that kind of comparison.

## Slope

`disco-tif slope` writes the slope in degrees, from the same gradients. On a DTM that is the ordinary ground slope. Run it on PC1 written as raw scores (`--dtype float32`) and it gets closer to curvature: PC1 already behaves like a slope seen from one direction, so its own slope is high wherever the ground's slope changes sharply. The figure below shows both on the same crop. The slope of PC1 traces gully edges and scarps as thin lines, which the ground slope spreads over whole hillsides.

```bash
disco-tif slope dtm.tif dtm_slope.tif
disco-tif hspca dtm.tif --dtype float32 --outputs components --out-dir float32/
disco-tif slope float32/dtm_hspca_c1.tif pc1_slope.tif
```

<img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/hspca_slope.jpg" width="600" alt="Slope of the DTM, PC1, the slope of PC1, and the slope of PC1 draped over the DTM">

*The same crop. Top: the slope of the DTM in degrees, and PC1 as raw scores. Bottom: the slope of PC1 (dark is steep), alone and at 50 % opacity over the DTM. PC1 scores have no unit, so for its slope the pattern matters, not the degrees.*

## Many tiles, one basis

To give a set of tiles or survey blocks the same color scale, fit one basis to all of them and apply it to each:

```bash
disco-tif fit-basis tile_*.tif -o basis.json
disco-tif apply-basis basis.json tile_*.tif --out-dir out/
```

or in Python:

```python
basis = disco_tif.fit_basis(["tile_1.tif", "tile_2.tif"])
for dem in ["tile_1.tif", "tile_2.tif"]:
    disco_tif.apply_basis(dem, basis, "out/")
```

The basis is exactly the one you would get from a mosaic of all the inputs, without building the mosaic. The basis JSON records the sun angles, the eigenvalues, the stretch and the inputs, so the same basis can be applied to new tiles later.

One caveat: tiles cut from one DEM have no neighbor across their shared edge, so the cells on either side of a seam get one-sided gradients and differ slightly from a whole read. For one seamless product, run on a VRT of the tiles. A VRT is a small XML file that points at the tiles without copying them, and disco-tif reads it block by block like any other raster, so the blocks that cross a seam see both sides:

```bash
disco-tif vrt mosaic.vrt tile_*.tif
disco-tif hspca mosaic.vrt
```

or `disco_tif.build_vrt(tiles, "mosaic.vrt")` in Python. It writes the same file as GDAL's `gdalbuildvrt`, which a pip install of rasterio does not include. The tiles must share one grid (CRS, cell size, bands, data type, and corners a whole number of cells apart); anything else is refused with the name of the tile, so reproject or resample those first. Where tiles overlap, the later one wins except where it is nodata.

Inputs whose cell sizes differ by more than a factor of 2 are refused, since slopes at different resolutions are not comparable. Pass `--allow-mixed-resolution` to override.

## Rasters that are not elevations

Any grid with one value per cell can be shaded: depth or elevation slices of a resistivity model, magnetic or gravity grids, even the components themselves. What the normals need is how many meters of relief one unit of the raster stands for, and for these rasters there is no natural answer, so set it with `--z-factor` (`z_factor=` in Python). It multiplies the values after the `--z-units` conversion, so on terrain it is plain vertical exaggeration.

The value changes what the PCA finds, not just the contrast. Small values keep the shading linear in the gradient, so the components become derivatives along the dominant directions; large ones saturate the steep cells and leave mostly edges. A good start puts typical slopes near 30 degrees:

```python
import numpy as np
import rasterio

with rasterio.open("log10_resistivity_30m.tif") as src:
    v = src.read(1, masked=True).filled(np.nan)
    cell = src.res[0]  # CRS units (feet on a State Plane feet CRS)
gy, gx = np.gradient(v, cell)
z_factor = np.tan(np.radians(30)) / np.nanmedian(np.hypot(gx, gy))
```

Take logs of resistivity first, so the factor is per decade. Measure the gradient in the CRS unit and leave `--z-units` unset, so the factor and the unit conversion agree; on a feet CRS, a factor measured in feet but run with `--z-units m` shades 3.3 times too steep. The factor is stored in the basis, and `apply-basis` reuses it.

The [synthetic resistivity notebook](https://github.com/burningsage/disco-tif/blob/master/example_notebooks/synthetic_resistivity_example.ipynb) runs this on a made-up depth slice whose features are known: a smooth background near 40 ohm.m, a broad conductive basin, a sinuous resistive channel and a fault. The figure below shows the products at the suggested factor. The channel and the fault are sharp in all of them. The basin is a large change but a gentle one, so the slope of the slice rings it and nothing draws it as a line.

<img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/hspca_resistivity.jpg" width="700" alt="A synthetic resistivity slice with its hillshade, PCA composite, slope, PC1, PC2 and the slope of PC1">

*A synthetic log10 resistivity slice, 200 x 200 cells of 100 m, shaded with the suggested z_factor. Top: the slice, one hillshade, the RGB of PC1-PC3, and the slope of the slice. Bottom: PC1, PC2, and the slope of PC1 (dark is steep), alone and at 50 % opacity over the slice.*

The next figure compares PC1 and the slope of PC1 at a tenth of the suggested factor, at it, and at ten times it. At a tenth, PC1 is close to a derivative of the slice and its slope marks the channel and the fault most cleanly. At ten times, PC1 saturates into light and dark patches, and its slope traces their edges, most of them in the background. For edge mapping alone, a factor below the suggested one can be the better choice.

<img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/hspca_z_factor.jpg" width="600" alt="PC1 and the slope of PC1 at 0.1, 1 and 10 times the suggested z_factor">

*PC1 (top) and the slope of PC1 (bottom) of the same slice at 0.1, 1 and 10 times the suggested z_factor.*

Gridding of flight-line data leaves a small level difference between neighboring lines, and shading amplifies it. In the last figure the same slice has a level error of 0.02 decades on each east-west flight line, about 5 % in resistivity. It is faint in the colors but takes over PC1 and its slope. Check whether a component lines up with the flight lines before reading anything into it, and level or filter the slice first where it does.

<img src="https://raw.githubusercontent.com/burningsage/disco-tif/master/docs/images/hspca_stripes.jpg" width="600" alt="The slice with and without flight-line stripes, with PC1 and the slope of PC1 for each">

*The slice without (top) and with (bottom) a 0.02 decade level error per flight line, flown east-west every 4 cells, with PC1 and the slope of PC1 of each at the same z_factor.*

`disco-tif slope` writes the slope in degrees with the same gradients and `--z-factor`. Run on a component written with `--dtype float32`, it gives the slope-of-PC1 step used to map edges and faults in resistivity slices (Finn et al. 2023, below): low slope marks the ridges and troughs of the component. Component scores have no unit, so there the pattern matters more than the degrees.

```bash
disco-tif hspca log10_res_slice.tif --z-factor 50 --dtype float32 --outputs components
disco-tif slope log10_res_slice_hspca_c1.tif pc1_slope.tif
```

## How it works

An unclipped hillshade is the dot product of the unit surface normal with the unit vector toward the sun. A stack of N hillshades is therefore the normals times an N-by-3 matrix of sun vectors, and its covariance has rank 3 at most, however many suns are used. Everything the PCA needs is the 3x3 covariance of the normals, and the component scores are a fixed linear combination of the normal's east, north and up parts.

So disco-tif reads the DEM in blocks (with a one-cell halo, so block edges do not show), adds up the moments of the normals, solves a 3x3 eigenproblem, and makes a second pass to write the products. Memory is set by the block size, not the raster size. A 1 m LiDAR tile of 100 million cells takes about 35 s and 450 MB on a laptop, and the 16 hillshades are never computed.

Other details:

- Gradients use the real cell spacing from the CRS, including geographic CRSs, where the east spacing shrinks with latitude. Set the elevation unit with `--z-units` (`m`, `ft` or `us_ft`) when it differs from the CRS unit.
- Components have a fixed sign: PC1 correlates positively with the hillshade at azimuth 315 and altitude 45, so it reads like a normal hillshade, and PC2 and PC3 have their largest weight positive. Reruns and different tiles give the same signs.
- The uint8 products stretch each component between its 1st and 99th percentiles to values 1-255, with 0 as nodata. `--dtype float32` writes the raw scores with NaN as nodata instead.
- When PC1 and PC2 explain nearly the same variance, which happens with evenly spaced suns on terrain without a dominant grain, their order and orientation are arbitrary. disco-tif logs a warning and records the eigenvalue ratios in the basis JSON.
- `disco-tif hillshade` writes a single hillshade, and `disco-tif slope` the slope in degrees, with the same real-spacing gradients.
- `disco-tif vrt` writes a VRT mosaic of tiles on one grid, so tiled DEMs give seamless products.

## Prior art

- Devereux, B. J., Amable, G. S. and Crow, P. (2008). Visualisation of LiDAR terrain models for archaeological feature detection. Antiquity 82(316), 470-479. PCA of many hillshades.
- Finn, C. A., Zientek, M., Bloss, B. R., Parks, H. and Modroo, J. (2023). Electromagnetic and magnetic imaging of the Stillwater Complex, Montana, USA. Exploration Geophysics. [doi:10.1080/08123985.2023.2214166](https://doi.org/10.1080/08123985.2023.2214166). Hillshade PCA of airborne EM resistivity depth slices, used to map faults; the idea for disco-tif came from this project's use of hillshade PCA on 1 m lidar to find old landslides.
- [Relief Visualization Toolbox](https://github.com/EarthObservation/RVT_py) and GRASS [r.shaded.pca](https://grass.osgeo.org/grass-stable/manuals/addons/r.shaded.pca.html) both compute hillshade PCA from an explicit stack of hillshades held in memory.

## History

disco-tif started at EMerald Geomodelling as a set of tools for colorizing and hillshading GeoTIFFs. Version 0.1.0 is a rewrite around the closed-form hillshade PCA and drops the colorizing, lookup-table and mapfile functions. Pin `disco-tif<0.1` to keep the old API. See [HISTORY.md](https://github.com/burningsage/disco-tif/blob/master/HISTORY.md).

## License

MIT. See [LICENSE.md](https://github.com/burningsage/disco-tif/blob/master/LICENSE.md).
