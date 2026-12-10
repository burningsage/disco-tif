"""A synthetic log10-resistivity depth slice with known features, for the disco-tif examples.

The slice is built in log10(ohm.m), so each feature is a known number of decades: a smooth
background near 40 ohm.m, a conductive basin, a sinuous resistive channel and a fault. Optional
flight-line stripes imitate the line-to-line level errors that gridding airborne EM leaves behind.
Everything is seeded, so the same slice comes out on every run. Needs only numpy and rasterio.
"""

import numpy as np
import rasterio
from rasterio.transform import from_origin


def _smooth_noise(rng, n, sigma):
    """Unit-variance noise on an n x n grid, smoothed by a Gaussian of `sigma` cells (periodic, by FFT)."""
    k = np.fft.fftfreq(n)  # cycles per cell
    # the Fourier transform of a Gaussian of sigma cells is exp(-2 pi^2 sigma^2 k^2)
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * kernel).real
    return field / field.std()


def synthetic_slice(n_cells=200, *, noise=0.01, noise_cells=3.0, stripe=0.0, line_spacing=4, seed=11):
    """Build a synthetic log10-resistivity slice.

    Parameters
    ----------
    n_cells : int
        Cells per side; the slice is square.
    noise : float
        Standard deviation of the inversion-like noise [decades of ohm.m].
    noise_cells : float
        Correlation length of that noise [cells]. Inverted slices are smooth, so a few cells looks
        realistic; 0 gives white noise, which sets the median gradient and so the suggested z_factor.
    stripe : float
        Standard deviation of the level error of each flight line [decades]. 0 means no stripes.
    line_spacing : int
        Flight-line spacing [cells]. Lines run along the rows (east-west); between two lines
        the level error is interpolated linearly, as gridding does.
    seed : int
        Random seed. The stripes use their own stream, so switching them on leaves the rest
        of the slice unchanged.

    Returns
    -------
    ndarray
        log10 resistivity [log10 ohm.m], float64, shape ``(n_cells, n_cells)``, row 0 at the north.
    """
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:n_cells, 0:n_cells].astype(float)
    # smooth background around 40 ohm.m (1.6 decades), varying by about 0.07 decades
    log_rho = 1.6 + 0.07 * _smooth_noise(rng, n_cells, 12)
    # conductive basin: a broad low of -0.7 decades
    log_rho -= 0.7 * np.exp(-(((col - 60) / 35) ** 2 + ((row - 130) / 28) ** 2))
    # sinuous resistive channel, +0.5 decades, about 5 cells wide
    log_rho += 0.5 * np.exp(-(((row - (70 + 25 * np.sin(col / 30))) / 5) ** 2))
    # fault: a 0.4 decade step about 2 cells wide, striking about 27 degrees off north
    log_rho += 0.2 * np.tanh((col - 0.5 * row - 90) / 2)
    # inversion-like noise, correlated over a cell or two
    if noise:
        texture = _smooth_noise(rng, n_cells, noise_cells) if noise_cells else rng.standard_normal((n_cells, n_cells))
        log_rho += noise * texture
    # flight-line stripes: one level error per east-west line, linear in between
    if stripe:
        lines = np.arange(0, n_cells + line_spacing, line_spacing)  # line positions [rows]
        level = stripe * np.random.default_rng(seed + 1).standard_normal(lines.size)
        log_rho += np.interp(np.arange(n_cells), lines, level)[:, None]
    return log_rho


def write_slice(path, log_rho, *, cell=100.0, crs="EPSG:32613", origin=(400000.0, 3820000.0)):
    """Write a slice as a single-band float32 GeoTIFF with NaN nodata.

    Parameters
    ----------
    path : str or path-like
        Output file, overwritten if it exists.
    log_rho : ndarray
        The slice [log10 ohm.m], row 0 at the north.
    cell : float
        Cell size [m].
    crs : str
        A projected CRS in meters.
    origin : tuple of float
        Easting and northing of the top-left corner [m].

    Returns
    -------
    str or path-like
        `path`.
    """
    profile = dict(driver="GTiff", height=log_rho.shape[0], width=log_rho.shape[1], count=1, dtype="float32",
                   crs=crs, nodata=np.nan, transform=from_origin(*origin, cell, cell))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(log_rho.astype("float32"), 1)
    return path


def suggested_z_factor(path, slope=30.0):
    """The README's starting z_factor: the one that puts the median slope at `slope` degrees.

    Parameters
    ----------
    path : str or path-like
        Raster to shade, in a projected CRS. The gradient is per CRS unit, so leave `z_units` unset
        when using the result.
    slope : float
        Target median slope [degrees].

    Returns
    -------
    float
        z_factor [CRS units of relief per raster unit].
    """
    with rasterio.open(path) as src:
        v = src.read(1, masked=True).filled(np.nan)
        cell = src.res[0]  # CRS units
    gy, gx = np.gradient(v, cell)
    return float(np.tan(np.radians(slope)) / np.nanmedian(np.hypot(gx, gy)))
