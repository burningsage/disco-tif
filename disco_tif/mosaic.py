"""A GDAL VRT mosaic of tiles on one grid, written without the GDAL command line tools."""

import math
import os
from pathlib import Path
from xml.sax.saxutils import escape

import rasterio

GDAL_TYPES = {"uint8": "Byte", "int8": "Int8", "uint16": "UInt16", "int16": "Int16", "uint32": "UInt32",
              "int32": "Int32", "uint64": "UInt64", "int64": "Int64", "float32": "Float32", "float64": "Float64"}
"""GDAL data type name for each numpy dtype a VRT band can hold."""

OFFSET_TOLERANCE = 1e-3
"""Largest distance of a tile's corner from a whole cell of the first tile's grid [cells]."""


def build_vrt(tiles, vrt_path):
    """Write a GDAL VRT that mosaics raster tiles on one grid.

    The VRT is a small XML file that points at the tiles, so nothing is copied. disco-tif
    reads it block by block like any raster, and since a block that crosses a seam reads
    cells from both tiles, the gradients there are the same as on a whole raster. This is
    the same file ``gdalbuildvrt`` writes for aligned tiles, for installs that do not have
    the GDAL command line tools (a pip install of rasterio does not).

    The tiles must share one grid: the same CRS, cell size, band count and data type, and
    corners a whole number of cells apart. Nothing is resampled; reproject or resample
    mismatched tiles first (``gdalwarp``). Tiles may overlap: where they do, the later
    tile in `tiles` wins, except where it is nodata. Cells no tile covers are nodata.

    Parameters
    ----------
    tiles : sequence of str or Path
        Raster files readable by rasterio, in the order they are drawn.
    vrt_path : str or Path
        VRT file to write. Tile paths in it are relative to its folder where possible, so
        the folder can be moved with the tiles.

    Returns
    -------
    Path
        `vrt_path`.

    Raises
    ------
    ValueError
        If `tiles` is empty, or a tile's CRS, cell size, band count, data type or grid
        alignment differs from the first tile's. The message names the tile.
    NotImplementedError
        If a tile's geotransform is rotated or sheared.

    Notes
    -----
    Nodata follows ``gdalbuildvrt``: each band takes the first tile's nodata value, and
    each tile's own nodata cells are skipped, so they never cover another tile's data. A
    floating-point mosaic whose first tile has no nodata value gets NaN, so uncovered cells
    read as nodata; an integer one gets none, and uncovered cells read as 0.

    Examples
    --------
    >>> build_vrt(sorted(Path("tiles").glob("*.tif")), "mosaic.vrt")   # doctest: +SKIP
    >>> hillshade_pca("mosaic.vrt", "out/")                            # doctest: +SKIP
    """
    tiles = [Path(t) for t in tiles]
    if not tiles:
        raise ValueError("build_vrt needs at least one tile")
    vrt_path = Path(vrt_path)

    # Read every tile's header; the first tile sets the grid the others must match
    headers = []
    for tile in tiles:
        with rasterio.open(tile) as src:
            headers.append(dict(path=tile, crs=src.crs, transform=src.transform, width=src.width,
                                height=src.height, count=src.count, dtype=src.dtypes[0],
                                nodata=src.nodata))
    first = headers[0]
    _check_grid(first, first)
    for h in headers[1:]:
        _check_grid(h, first)

    # Each tile's corner in whole cells of the first tile's grid; the mosaic's corner is the
    # smallest offset, so shift all offsets to start at 0
    t0 = first["transform"]
    for h in headers:
        h["col"] = round((h["transform"].c - t0.c) / t0.a)
        h["row"] = round((h["transform"].f - t0.f) / t0.e)
    col0 = min(h["col"] for h in headers)
    row0 = min(h["row"] for h in headers)
    width = max(h["col"] + h["width"] for h in headers) - col0
    height = max(h["row"] + h["height"] for h in headers) - row0
    x0, y0 = t0.c + col0 * t0.a, t0.f + row0 * t0.e

    # Band nodata: the first tile's, else NaN for floats so uncovered cells are nodata
    nodata = first["nodata"]
    if nodata is None and first["dtype"].startswith("float"):
        nodata = math.nan

    # Write the XML by hand: a handful of elements, and no GDAL Python bindings needed
    lines = [f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">',
             f'  <SRS dataAxisToSRSAxisMapping="1,2">{escape(first["crs"].to_wkt())}</SRS>',
             f'  <GeoTransform>{x0!r}, {t0.a!r}, 0.0, {y0!r}, 0.0, {t0.e!r}</GeoTransform>']
    for band in range(1, first["count"] + 1):
        lines.append(f'  <VRTRasterBand dataType="{GDAL_TYPES[first["dtype"]]}" band="{band}">')
        if nodata is not None:
            lines.append(f"    <NoDataValue>{_number(nodata)}</NoDataValue>")
        for h in headers:
            # ComplexSource with NODATA skips the tile's nodata cells; SimpleSource copies all
            kind = "SimpleSource" if h["nodata"] is None else "ComplexSource"
            name, relative = _source_name(h["path"], vrt_path)
            size = f'xSize="{h["width"]}" ySize="{h["height"]}"'
            lines += [f"    <{kind}>",
                      f'      <SourceFilename relativeToVRT="{int(relative)}">{escape(name)}</SourceFilename>',
                      f"      <SourceBand>{band}</SourceBand>",
                      f'      <SrcRect xOff="0" yOff="0" {size}/>',
                      f'      <DstRect xOff="{h["col"] - col0}" yOff="{h["row"] - row0}" {size}/>']
            if h["nodata"] is not None:
                lines.append(f"      <NODATA>{_number(h['nodata'])}</NODATA>")
            lines.append(f"    </{kind}>")
        lines.append("  </VRTRasterBand>")
    lines.append("</VRTDataset>")
    vrt_path.write_text("\n".join(lines) + "\n")
    return vrt_path


def _check_grid(h, first):
    """Raise if tile header `h` is not on the grid of header `first`."""
    name, t, t0 = h["path"].name, h["transform"], first["transform"]
    if t.b != 0 or t.d != 0:
        raise NotImplementedError(f"{name}: rotated or sheared geotransforms are not supported")
    if h["crs"] is None:
        raise ValueError(f"{name} has no CRS")
    if h["crs"] != first["crs"]:
        raise ValueError(f"{name} is in {h['crs']}, not {first['crs']} like {first['path'].name}; reproject it first")
    # Cell sizes must agree to well within a cell, in CRS units
    if not (math.isclose(t.a, t0.a, rel_tol=1e-6) and math.isclose(t.e, t0.e, rel_tol=1e-6)):
        raise ValueError(f"{name} has cells of {t.a!r} x {-t.e!r}, not {t0.a!r} x {-t0.e!r} like "
                         f"{first['path'].name}; resample it first")
    if h["count"] != first["count"]:
        raise ValueError(f"{name} has {h['count']} bands, not {first['count']} like {first['path'].name}")
    if h["dtype"] != first["dtype"]:
        raise ValueError(f"{name} holds {h['dtype']}, not {first['dtype']} like {first['path'].name}")
    if h["dtype"] not in GDAL_TYPES:
        raise ValueError(f"{name}: data type {h['dtype']} is not supported in a VRT")
    # The corner must land on a whole cell of the first tile's grid
    col = (t.c - t0.c) / t0.a
    row = (t.f - t0.f) / t0.e
    if abs(col - round(col)) > OFFSET_TOLERANCE or abs(row - round(row)) > OFFSET_TOLERANCE:
        raise ValueError(f"{name} is offset by ({col:.4f}, {row:.4f}) cells from {first['path'].name}, "
                         "not a whole number of cells; resample it onto the same grid first")


def _source_name(tile, vrt_path):
    """Tile path as written in the VRT, and whether it is relative to the VRT's folder."""
    try:
        return Path(os.path.relpath(tile.resolve(), vrt_path.resolve().parent)).as_posix(), True
    except ValueError:  # on Windows, a tile on another drive has no relative path
        return str(tile.resolve()), False


def _number(value):
    """A nodata value as GDAL reads it: nan, a whole number without ".0", or an exact decimal."""
    value = float(value)
    if math.isnan(value):
        return "nan"
    if value.is_integer():
        return str(int(value))   # -9999, not -9999.0
    return repr(value)           # shortest decimal that reads back to the same float, or inf
