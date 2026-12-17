"""Tests for build_vrt: a VRT of tiles cut from one raster reads back as that raster."""

import shutil
import subprocess

import numpy as np
import pytest
import rasterio
from affine import Affine

from disco_tif import build_vrt, slope
from disco_tif.cli import main
from rasters import synthetic_dem, write_tif

CELL = 10.0                      # cell size [m]
ORIGIN = (500_000, 4_000_000)    # top-left corner of the whole raster [m, EPSG:32613]


def _cut(z, folder, pieces, **kw):
    """Write the (row0, row1, col0, col1) pieces of `z` as tiles on z's grid; return paths."""
    paths = []
    for i, (r0, r1, c0, c1) in enumerate(pieces):
        origin = (ORIGIN[0] + c0 * CELL, ORIGIN[1] - r0 * CELL)
        paths.append(write_tif(folder / f"tile{i}.tif", z[r0:r1, c0:c1], cell=CELL, origin=origin, **kw))
    return paths


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.transform, src.crs, src.nodata


@pytest.fixture
def whole(tmp_path):
    """Synthetic DEM [m], 150 x 130 cells, -9999 nodata hole, written whole."""
    z = synthetic_dem()
    return z, write_tif(tmp_path / "whole.tif", z, cell=CELL, origin=ORIGIN, nodata=-9999)


# Uneven 2 x 2 split of the 150 x 130 DEM, edge to edge
QUARTERS = [(0, 70, 0, 55), (0, 70, 55, 130), (70, 150, 0, 55), (70, 150, 55, 130)]


def test_vrt_of_edge_to_edge_tiles_reads_back_the_whole_raster(whole, tmp_path):
    z, whole_path = whole
    vrt = build_vrt(_cut(z, tmp_path, QUARTERS, nodata=-9999), tmp_path / "mosaic.vrt")
    data, transform, crs, nodata = _read(vrt)
    _, whole_transform, whole_crs, _ = _read(whole_path)
    np.testing.assert_array_equal(data, z)
    assert transform == whole_transform and crs == whole_crs and nodata == -9999


def test_overlapping_tiles_and_any_order(whole, tmp_path):
    z, _ = whole
    # Overlap by 3 rows and 4 columns, listed in reverse order
    pieces = [(0, 73, 0, 59), (0, 73, 55, 130), (70, 150, 0, 59), (70, 150, 55, 130)][::-1]
    data, *_ = _read(build_vrt(_cut(z, tmp_path, pieces, nodata=-9999), tmp_path / "mosaic.vrt"))
    np.testing.assert_array_equal(data, z)


def test_slope_of_the_vrt_has_no_seam(whole, tmp_path):
    """The point of the helper: products of the VRT match a whole read across the seams."""
    z, whole_path = whole
    tiles = _cut(z, tmp_path, QUARTERS, nodata=-9999)
    vrt = build_vrt(tiles, tmp_path / "mosaic.vrt")
    from_whole, *_ = _read(slope(whole_path, tmp_path / "slope_whole.tif", block_size=32))
    from_vrt, *_ = _read(slope(vrt, tmp_path / "slope_vrt.tif", block_size=32))
    np.testing.assert_allclose(from_vrt, from_whole, rtol=1e-6, equal_nan=True)
    # ...while the first tile on its own differs along its east and south seams
    from_tile, *_ = _read(slope(tiles[0], tmp_path / "slope_tile0.tif"))
    assert not np.allclose(from_tile[:, -1], from_whole[:70, 54])


def test_uncovered_cells_are_nodata(tmp_path):
    z = synthetic_dem(rows=40, cols=60)
    z[z == -9999] = 0                                  # no hole, so every NaN below is a gap
    gap = [(0, 40, 0, 25), (0, 40, 30, 60)]            # columns 25-29 covered by neither
    data, *_ = _read(build_vrt(_cut(z, tmp_path, gap), tmp_path / "float.vrt"))
    assert np.isnan(data[:, 25:30]).all() and np.isfinite(np.delete(data, np.s_[25:30], axis=1)).all()
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir()
    data, _, _, nodata = _read(build_vrt(_cut(z, sentinel, gap, nodata=-9999), sentinel / "m.vrt"))
    assert nodata == -9999 and (data[:, 25:30] == -9999).all()


def test_later_tile_wins_except_where_it_is_nodata(tmp_path):
    a = np.full((10, 10), 1.0, dtype=np.float32)
    b = np.full((10, 10), 2.0, dtype=np.float32)
    b[:, :3] = -9999                                    # b's west edge is nodata
    tiles = [write_tif(tmp_path / "a.tif", a, cell=CELL, origin=ORIGIN, nodata=-9999),
             write_tif(tmp_path / "b.tif", b, cell=CELL, origin=(ORIGIN[0] + 5 * CELL, ORIGIN[1]), nodata=-9999)]
    data, *_ = _read(build_vrt(tiles, tmp_path / "m.vrt"))
    assert data.shape == (10, 15)
    np.testing.assert_array_equal(data[0], [1] * 8 + [2] * 7)   # a shows through b's nodata, cols 5-7


def _write_bands(path, count, dtype="float32"):
    with rasterio.open(path, "w", driver="GTiff", width=5, height=5, count=count, dtype=dtype,
                       crs="EPSG:32613", transform=Affine(CELL, 0, ORIGIN[0] + 50, 0, -CELL, ORIGIN[1])) as dst:
        dst.write(np.ones((count, 5, 5), dtype=dtype))
    return path


@pytest.mark.parametrize("bad, message", [
    (lambda p: write_tif(p, np.ones((5, 5), np.float32), crs="EPSG:32614", origin=ORIGIN), "is in EPSG:32614"),
    (lambda p: write_tif(p, np.ones((5, 5), np.float32), cell=5.0, origin=ORIGIN), "has cells of 5.0"),
    (lambda p: write_tif(p, np.ones((5, 5), np.float32), origin=(ORIGIN[0] + CELL / 2, ORIGIN[1])), "offset by (0.5000"),
    (lambda p: write_tif(p, np.ones((5, 5), np.int16), origin=ORIGIN), "holds int16"),
    (lambda p: _write_bands(p, 2), "has 2 bands"),
])
def test_tiles_off_the_grid_are_refused_by_name(tmp_path, bad, message):
    good = write_tif(tmp_path / "good.tif", np.ones((5, 5), np.float32), cell=CELL, origin=ORIGIN)
    with pytest.raises(ValueError, match=r"bad\.tif.*" + message.replace("(", r"\(").replace(".", r"\.")):
        build_vrt([good, bad(tmp_path / "bad.tif")], tmp_path / "m.vrt")


def test_no_tiles_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="at least one tile"):
        build_vrt([], tmp_path / "m.vrt")


def test_tile_paths_are_relative_so_the_folder_can_move(whole, tmp_path):
    z, _ = whole
    project = tmp_path / "project"
    (project / "tiles").mkdir(parents=True)
    (project / "vrt").mkdir()
    build_vrt(_cut(z, project / "tiles", QUARTERS, nodata=-9999), project / "vrt" / "mosaic.vrt")
    assert 'relativeToVRT="1">../tiles/tile0.tif<' in (project / "vrt" / "mosaic.vrt").read_text()
    moved = shutil.move(project, tmp_path / "moved")
    data, *_ = _read(f"{moved}/vrt/mosaic.vrt")
    np.testing.assert_array_equal(data, z)


def test_vrt_command(whole, tmp_path):
    z, _ = whole
    tiles = _cut(z, tmp_path, QUARTERS, nodata=-9999)
    assert main(["vrt", str(tmp_path / "cli.vrt"), *map(str, tiles)]) == 0
    np.testing.assert_array_equal(_read(tmp_path / "cli.vrt")[0], z)


@pytest.mark.skipif(shutil.which("gdalbuildvrt") is None, reason="GDAL command line tools not installed")
def test_matches_gdalbuildvrt(whole, tmp_path):
    z, _ = whole
    pieces = [(0, 73, 0, 59), (0, 73, 55, 130), (70, 150, 0, 59), (70, 150, 55, 130)]
    tiles = _cut(z, tmp_path, pieces, nodata=-9999)
    subprocess.run(["gdalbuildvrt", "-q", str(tmp_path / "gdal.vrt"), *map(str, tiles)], check=True)
    ours, ours_t, _, ours_nd = _read(build_vrt(tiles, tmp_path / "ours.vrt"))
    gdal, gdal_t, _, gdal_nd = _read(tmp_path / "gdal.vrt")
    np.testing.assert_array_equal(ours, gdal)
    assert ours_t == gdal_t and ours_nd == gdal_nd
