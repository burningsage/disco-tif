"""Pixel art for disco-tif: planet Earth at the decks, spinning square raster tiles.

The records are real disco-tif output: hillshade PCA RGB composites of a synthetic DEM and of the
synthetic resistivity slice from the example notebook. Everything is drawn on a small pixel canvas
and scaled up by whole numbers with nearest-neighbor, so the pixels stay crisp.

Run from the repository root:  python docs/art/make_art.py [out_dir]
It writes to docs/images by default. Besides disco-tif it needs Pillow, which matplotlib installs.
The social card is uploaded by hand on GitHub: Settings, General, Social preview.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

import disco_tif

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "example_notebooks"))
from synthetic_slice import suggested_z_factor, synthetic_slice, write_slice  # noqa: E402


def rgb(h):
    """'#rrggbb' to a float RGB triple, 0-255."""
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


# ---- palette -----------------------------------------------------------------------------------
INK = rgb("#120d1f")          # outlines
BG_TOP, BG_BOT = rgb("#170f2e"), rgb("#3a1d5c")
PARTY = [rgb(h) for h in ("#ff3d7f", "#ffb020", "#3ddc84", "#29b6f6", "#b388ff", "#ff6e40")]
OCEAN = [rgb("#173f8f"), rgb("#2a6fdb"), rgb("#5aa2ff")]     # shadow, base, highlight
LAND = [rgb("#1f6b32"), rgb("#3fae4a"), rgb("#7fd860")]
DESERT = [rgb("#9c7a3c"), rgb("#d8b064"), rgb("#f2d898")]
ICE = [rgb("#a9c4dc"), rgb("#e8f2fb"), rgb("#ffffff")]
METAL = [rgb("#2b2b38"), rgb("#4a4a5e"), rgb("#7a7a94")]
WHITE = rgb("#ffffff")

# ---- a 32 x 16 equirectangular world map: land column ranges per 11.25 degree row --------------
# columns run west to east from -180, rows north to south from 90; d = desert, i = ice
LAND_ROWS = [
    "i",                                                     # 90-79 N: polar cap
    [(1, 9), (10, 14), (17, 31)],                            # Alaska, Arctic Canada, Greenland, Siberia
    [(0, 9), (11, 12), (16, 31)],
    [(3, 10), (15, 15), (16, 30)],                           # Canada, Britain, Europe and Russia
    [(4, 9), (15, 16), (18, 27), (28, 28), ("d", 21, 23)],   # USA, Iberia, Asia, Japan; central Asian deserts
    [(5, 8), (14, 27), ("d", 14, 20)],                       # Mexico, Sahara and Arabia, India, China
    [(7, 8), (14, 20), (22, 25)],
    [(9, 11), (15, 19), (25, 26)],
    [(8, 12), (16, 19), (25, 28)],                           # Brazil, central Africa, Indonesia
    [(9, 12), (17, 19), (20, 20), (26, 29), ("d", 27, 28)],  # Madagascar, Australia
    [(9, 11), (17, 18), (26, 29), ("d", 27, 28)],
    [(9, 10), (31, 31)],                                     # Argentina, New Zealand
    [(9, 9)],
    [(10, 10)],                                              # Antarctic Peninsula
    "i",
    "i",
]


def world_map():
    """The map as a (16, 32) array of 0 ocean, 1 land, 2 desert, 3 ice."""
    m = np.zeros((16, 32), dtype=int)
    for row, spans in enumerate(LAND_ROWS):
        if spans == "i":
            m[row] = 3
            continue
        for span in spans:
            if span[0] == "d":
                m[row, span[1]:span[2] + 1] = 2
            else:
                m[row, span[0]:span[1] + 1] = 1
    return m


WORLD = world_map()
TONES = [OCEAN, LAND, DESERT, ICE]

# ---- a 5 x 7 pixel font, only the letters we need ------------------------------------------------
FONT = {
    "D": ["1111.", "1...1", "1...1", "1...1", "1...1", "1...1", "1111."],
    "I": ["11111", "..1..", "..1..", "..1..", "..1..", "..1..", "11111"],
    "S": [".1111", "1....", "1....", ".111.", "....1", "....1", "1111."],
    "C": [".1111", "1....", "1....", "1....", "1....", "1....", ".1111"],
    "O": [".111.", "1...1", "1...1", "1...1", "1...1", "1...1", ".111."],
    "T": ["11111", "..1..", "..1..", "..1..", "..1..", "..1..", "..1.."],
    "F": ["11111", "1....", "1....", "1111.", "1....", "1....", "1...."],
    "-": ["...", "...", "...", "111", "...", "...", "..."],
}


# ---- drawing primitives on an (H, W, 3) float canvas ---------------------------------------------
def grid(img):
    """Pixel-center coordinates (x, y) of the canvas."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    return x + 0.5, y + 0.5


def rect(img, x0, y0, x1, y1, color):
    """Fill columns x0..x1-1 and rows y0..y1-1, clipped to the canvas."""
    h, w = img.shape[:2]
    img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = color


def line(img, p0, p1, color):
    """A one-pixel line from p0 to p1 (integer pixel coordinates)."""
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))) + 1
    for t in np.linspace(0, 1, n):
        x, y = int(round(p0[0] + t * (p1[0] - p0[0]))), int(round(p0[1] + t * (p1[1] - p0[1])))
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            img[y, x] = color


def text(img, s, x, y, colors):
    """Write `s` in the pixel font with its top-left at (x, y); letter i gets colors[i % len]."""
    for i, ch in enumerate(s):
        glyph = FONT[ch]
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    img[y + gy, x + gx] = colors[i % len(colors)]
        x += len(glyph[0]) + 1


def text_width(s):
    """Width of `s` in pixels."""
    return sum(len(FONT[ch][0]) + 1 for ch in s) - 1


# ---- the scene ----------------------------------------------------------------------------------
def background(img, beat, floor_y):
    """Club wall gradient and a dance floor whose tiles change color on each beat."""
    h = img.shape[0]
    t = np.floor(np.linspace(0, 1, h, endpoint=False) * 8)[:, None, None] / 7  # 8 flat bands, no GIF banding
    img[:] = BG_TOP * (1 - t) + BG_BOT * t
    if floor_y is None:
        return
    x, y = grid(img)
    tile = ((x // 8).astype(int) + (y // 3).astype(int) + beat) % len(PARTY)
    lit = (((x // 8).astype(int) * 3 + (y // 3).astype(int) + beat) % 4) == 0
    for k, c in enumerate(PARTY):
        sel = (y >= floor_y) & (tile == k)
        img[sel] = c * np.where(lit[sel], 0.95, 0.35)[:, None]
    img[(y >= floor_y) & ((x % 8 < 1) | (y % 3 < 0.6))] = INK  # grout lines


def beams(img, cx, cy, t):
    """Colored light beams fanning down from the disco ball, sweeping with time t (0-1)."""
    x, y = grid(img)
    ang = np.arctan2(x - cx, y - cy)  # 0 = straight down
    for k, a0 in enumerate((-1.15, -0.7, -0.3, 0.3, 0.7, 1.15)):
        a = a0 + 0.2 * np.sin(2 * np.pi * t + k)
        sel = (np.abs(ang - a) < 0.08) & (y > cy)
        img[sel] = img[sel] * 0.72 + PARTY[k % len(PARTY)] * 0.28


def disco_ball(img, cx, cy, r, frame):
    """A mirror ball on a string, its tiles twinkling frame by frame."""
    line(img, (cx, 0), (cx, cy - r), METAL[1])
    x, y = grid(img)
    dx, dy = (x - cx) / r, (y - cy) / r
    inside = dx ** 2 + dy ** 2 <= 1
    facet = ((np.floor(x - cx + frame // 2) + np.floor((y - cy) / 1.0)) % 2).astype(int)
    shade = np.clip(0.55 - 0.35 * dx - 0.35 * dy, 0.15, 1)
    base = np.where(facet[..., None] == 0, rgb("#c9cfe0"), rgb("#8c93ad")) * shade[..., None]
    img[inside] = base[inside]
    # a few facets catch the light, different ones each frame
    rng = np.random.default_rng(frame)
    for _ in range(3):
        px, py = cx + rng.integers(-r + 1, r), cy + rng.integers(-r + 1, r)
        if (px - cx) ** 2 + (py - cy) ** 2 < (r - 1) ** 2:
            img[int(py), int(px)] = WHITE
    # sparkles around the ball: a little plus sign that hops position
    for k in range(2):
        a = 2 * np.pi * ((frame // 4) * 0.37 + k * 0.5)
        sx, sy = int(cx + (r + 4) * np.cos(a)), int(cy + (r + 3) * np.sin(a))
        for ddx, ddy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= sy + ddy < img.shape[0] and 0 <= sx + ddx < img.shape[1]:
                img[sy + ddy, sx + ddx] = WHITE if (ddx, ddy) == (0, 0) else rgb("#fff3a0")


def speaker(img, x0, y0, w, h, pulse):
    """A speaker cabinet with a woofer and a tweeter; the woofer swells on the beat."""
    rect(img, x0, y0, x0 + w, y0 + h, INK)
    rect(img, x0 + 1, y0 + 1, x0 + w - 1, y0 + h - 1, rgb("#24202f"))
    x, y = grid(img)
    for (cy, r) in ((round(y0 + h * 0.66), round(w * 0.36) + pulse), (round(y0 + h * 0.24), round(w * 0.18))):
        d = np.hypot(x - (x0 + w / 2), y - cy)
        img[d <= r] = METAL[1]          # surround
        img[d <= r - 1.5] = METAL[0]    # cone
        img[d <= max(1.5, r * 0.3)] = METAL[2]  # dust cap


def earth(img, cx, cy, r, lon0):
    """Planet Earth, lit from the upper left, with continents turned to longitude lon0 [radians]."""
    x, y = grid(img)
    dx, dy = (x - cx) / r, (y - cy) / r
    d2 = dx ** 2 + dy ** 2
    inside = d2 <= 1
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    # orthographic projection back to latitude and longitude, then into the 32 x 16 map
    lat = np.degrees(np.arcsin(np.clip(-dy, -1, 1)))
    lon = np.degrees(np.arctan2(dx, nz) + lon0)
    row = np.clip(((90 - lat) / 180 * 16).astype(int), 0, 15)
    col = (((lon + 180) / 360 * 32).astype(int)) % 32
    kind = WORLD[row, col]
    # three light tiers, light from the upper left and front
    light = -0.45 * dx - 0.55 * dy + 0.7 * nz
    tier = np.where(light > 0.85, 2, np.where(light > 0.25, 1, 0))
    for k, tones in enumerate(TONES):
        for j in range(3):
            sel = inside & (kind == k) & (tier == j)
            img[sel] = tones[j]
    img[inside & (np.sqrt(d2) > (r - 1) / r)] = INK  # one-pixel outline


def face(img, cx, cy, r, beat):
    """DJ sunglasses and an open grin, scaled to the planet's radius."""
    lw, lh = max(3, round(0.38 * r)), max(2, round(0.22 * r))  # lens size [pixels]
    gy = round(cy - 0.28 * r)
    for side in (-1, 1):
        lx = round(cx + side * 0.30 * r - lw / 2)
        rect(img, lx, gy, lx + lw, gy + lh, INK)
        img[gy, lx + 1] = rgb("#7fe3ff")  # glint
    rect(img, round(cx - 0.12 * r), gy, round(cx + 0.12 * r), gy + 1, INK)  # bridge
    # grin: filled below a straight top edge, deepest in the middle
    w, depth = 0.34 * r, 0.22 * r + (1 if beat else 0)
    for px in range(round(cx - w), round(cx + w) + 1):
        f = 1 - ((px + 0.5 - cx) / w) ** 2
        top = round(cy + 0.22 * r)
        bottom = top + max(1, round(depth * f))
        for py in range(top, bottom + 1):
            img[py, px] = rgb("#5c1030") if py < bottom else INK
        if f > 0.3:
            img[top, px] = WHITE  # teeth


def headphones(img, cx, cy, r):
    """A headband over the top of the planet and an ear cup on each side."""
    x, y = grid(img)
    d = np.hypot(x - cx, y - cy)
    band = (d >= r + 0.6) & (d < r + 2.6) & (y < cy - 0.25 * r)
    img[band] = METAL[1]
    img[band & (d >= r + 1.8)] = INK
    ch = max(4, round(0.55 * r))  # cup height [pixels]
    for side in (-1, 1):
        x0 = round(cx + side * (r + 1.5) - 2)
        y0 = round(cy - 0.3 * r)
        rect(img, x0, y0, x0 + 4, y0 + ch, INK)
        rect(img, x0 + 1, y0 + 1, x0 + 3, y0 + ch - 1, PARTY[0])
        img[y0 + 1, x0 + 1] = rgb("#ff9cc0")


def raster_tile(img, tex, cx, cy, half, squash, angle):
    """A square raster tile of half-width `half` lying flat and turned by `angle` [radians]."""
    x, y = grid(img)
    u, v = x - cx, (y - cy) / squash
    tu = u * np.cos(angle) + v * np.sin(angle)
    tv = -u * np.sin(angle) + v * np.cos(angle)
    inside = (np.abs(tu) <= half) & (np.abs(tv) <= half)
    n = tex.shape[0]
    iu = np.clip(((tu + half) / (2 * half) * n).astype(int), 0, n - 1)
    iv = np.clip(((tv + half) / (2 * half) * n).astype(int), 0, n - 1)
    img[inside] = tex[iv, iu][inside]
    edge = inside & ((np.abs(tu) > half - 1.0) | (np.abs(tv) > half - 1.0 / squash))
    img[edge] = rgb("#e4e2f0")  # a light frame, like a map tile's border, so it reads as a square
    img[int(cy), int(cx)] = METAL[2]  # spindle


def deck(img, cx, top, w, h, tex, angle):
    """A turntable seen from the front and above, with a raster tile on the platter."""
    x0 = cx - w // 2
    rect(img, x0, top, x0 + w, top + h, INK)
    rect(img, x0 + 1, top + 1, x0 + w - 1, top + h - 1, METAL[1])
    rect(img, x0 + 1, top + 1, x0 + w - 1, top + 2, METAL[2])  # lit back edge
    px, py = cx - 2, top + h / 2
    rx, ry = w * 0.33, h * 0.42
    x, y = grid(img)
    plat = ((x - px) / rx) ** 2 + ((y - py) / ry) ** 2 <= 1
    img[plat] = rgb("#101016")
    groove = plat & ((((x - px) / rx) ** 2 + ((y - py) / ry) ** 2) > 0.8)
    img[groove] = rgb("#26262f")
    raster_tile(img, tex, px, py, rx * 0.74, ry / rx, angle)
    # tone arm from the back right corner onto the tile's edge
    line(img, (x0 + w - 3, top + 2), (x0 + w - 4, top + h - 3), METAL[2])
    line(img, (x0 + w - 4, top + h - 3), (int(px + rx * 0.6), top + h - 3), METAL[2])


def mixer(img, cx, top, w, h, frame):
    """The mixer between the decks: knobs, a crossfader and two bouncing level meters."""
    x0 = cx - w // 2
    rect(img, x0, top, x0 + w, top + h, INK)
    rect(img, x0 + 1, top + 1, x0 + w - 1, top + h - 1, METAL[0])
    for k, kx in enumerate(range(x0 + 2, x0 + w - 2, 3)):
        img[top + 2, kx] = PARTY[k % len(PARTY)]  # knobs
    rect(img, x0 + 3, top + h - 2, x0 + w - 3, top + h - 1, METAL[2])  # crossfader track
    fx = x0 + w // 2 + round(2 * np.sin(2 * np.pi * frame / 16))
    img[top + h - 2, fx] = WHITE
    rng = np.random.default_rng(frame // 2)
    for mx in (x0 + 2, x0 + w - 3):
        level = rng.integers(1, h - 4)
        for k in range(level):
            yy = top + h - 3 - k
            img[yy, mx] = PARTY[2] if k < 2 else (PARTY[1] if k < 3 else PARTY[0])


def glove(img, x, y):
    """A cartoon white glove, 3 x 3 pixels with an outline."""
    rect(img, x - 2, y - 2, x + 3, y + 2, INK)
    rect(img, x - 1, y - 1, x + 2, y + 1, WHITE)


def booth(img, x0, x1, top, front_top, bottom, frame, beat, label):
    """The DJ booth: a table top, and a front panel with the name in party lights."""
    rect(img, x0, top, x1, front_top, INK)
    rect(img, x0 + 1, top + 1, x1 - 1, front_top, rgb("#2e2a3e"))
    rect(img, x0, front_top, x1, front_top + 1, rgb("#6a6488"))  # front edge catching the light
    rect(img, x0, front_top + 1, x1, bottom, INK)
    rect(img, x0 + 1, front_top + 2, x1 - 1, bottom - 1, rgb("#1b1726"))
    if label:
        colors = [PARTY[(i + beat) % len(PARTY)] for i in range(len(label))]
        tx = (x0 + x1) // 2 - text_width(label) // 2
        ty = (front_top + bottom) // 2 - 3
        text(img, label, tx, ty, colors)
    # chasing light strip along the bottom of the panel
    for k, lx in enumerate(range(x0 + 3, x1 - 3, 4)):
        on = (k + frame // 2) % 6 == 0
        img[bottom - 3, lx] = PARTY[k % len(PARTY)] if on else rgb("#3a3450")


def scene(w, h, frame, n_frames, tex_left, tex_right, *, layout):
    """One frame of the DJ scene on a w x h pixel canvas."""
    L = layout
    t = frame / n_frames
    beat = frame // 8          # 8 frames a beat
    on_beat = frame % 8 < 2    # the first two frames of each beat
    img = np.zeros((h, w, 3))
    cx = w // 2
    background(img, beat, L.get("floor_y"))
    if L.get("ball"):
        beams(img, cx, L["ball"][0], t)
        disco_ball(img, cx, L["ball"][0], L["ball"][1], frame)
    for (sx, sw) in L.get("speakers", []):
        speaker(img, sx if sx >= 0 else w + sx - sw, L["speaker_y"], sw, L["speaker_h"], 1 if on_beat else 0)
    # the planet bobs one pixel down on the beat and turns once a loop
    r, ey = L["r"], L["earth_y"] + (1 if on_beat else 0)
    lon0 = np.radians(L.get("lon", -40)) - 2 * np.pi * t
    earth(img, cx, ey, r, lon0)
    face(img, cx, ey, r, on_beat)
    headphones(img, cx, ey, r)
    booth(img, L["booth_x"], w - L["booth_x"], L["table_y"], L["front_y"], L["bottom_y"], frame, beat,
          L.get("label"))
    # records turn clockwise, two turns a loop: about 33 rpm at the GIF frame rate
    spin = -2 * np.pi * 2 * t
    for side, tex in ((-1, tex_left), (1, tex_right)):
        deck(img, cx + side * L["deck_dx"], L["table_y"] - 1, L["deck_w"], L["deck_h"], tex, spin + side * 0.15)
    if L.get("mixer"):
        mixer(img, cx, L["table_y"], L["mixer"][0], L["mixer"][1], frame)
    # arms from the shoulders to gloves resting on the tiles; one hand scratches on the beat
    for side in (-1, 1):
        sh = (round(cx + side * 0.62 * r), round(ey + 0.62 * r))
        hx = cx + side * (L["deck_dx"] - L["deck_w"] * 0.12) + (side if (on_beat and side < 0) else 0)
        hand = (round(hx), L["table_y"] + L["deck_h"] // 2)
        line(img, sh, hand, OCEAN[1])
        line(img, (sh[0], sh[1] + 1), (hand[0], hand[1] + 1), OCEAN[0])
        glove(img, *hand)
    return img


# ---- the records: hillshade PCA RGB composites made with disco-tif -------------------------------
def terrain_dem(n=96, seed=3):
    """A synthetic DEM [m]: a few hills, a ridge and a valley."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    z = np.zeros((n, n))
    for _ in range(7):
        x0, y0, s, a = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.06, 0.18), rng.uniform(40, 120)
        z += a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s ** 2))
    z += 60 * np.exp(-((y - 0.3 - 0.4 * x) / 0.05) ** 2)  # ridge
    z -= 40 * np.exp(-((x - 0.7 + 0.2 * y) / 0.04) ** 2)  # valley
    return z


def record_texture(z, work, name, n_px, z_factor=1.0):
    """Hillshade PCA RGB of grid `z`, block-averaged down to n_px x n_px."""
    src = work / f"{name}.tif"
    profile = dict(driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32",
                   crs="EPSG:32613", nodata=np.nan, transform=from_origin(400000, 3820000, 10, 10))
    with rasterio.open(src, "w", **profile) as dst:
        dst.write(z.astype("float32"), 1)
    out = disco_tif.hillshade_pca(src, work / name, z_factor=z_factor, outputs=("rgb",))
    with rasterio.open(out["rgb"]) as ds:
        rgb_img = ds.read([1, 2, 3]).transpose(1, 2, 0).astype(float)
    b = rgb_img.shape[0] // n_px
    rgb_img = rgb_img[:b * n_px, :b * n_px].reshape(n_px, b, n_px, b, 3).mean(axis=(1, 3))
    return np.round(rgb_img / 32) * 32  # posterize, for a pixel-art palette


def textures(n_px=8):
    """The two records: synthetic terrain, and the synthetic resistivity slice."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        terrain = record_texture(terrain_dem(), work, "terrain", n_px)
        sl = synthetic_slice(96)
        zf = suggested_z_factor(write_slice(work / "slice.tif", sl))
        # write_slice uses 100 m cells; record_texture uses 10 m, so the factor scales by 1/10
        resist = record_texture(sl, work, "slice", n_px, z_factor=zf / 10)
    return terrain, resist


# ---- layouts and output ---------------------------------------------------------------------------
WIDE = dict(r=14, earth_y=35, table_y=46, front_y=58, bottom_y=72, floor_y=72, booth_x=30, deck_dx=34,
            deck_w=30, deck_h=12, mixer=(14, 7), ball=(8, 5), speaker_y=34, speaker_h=38, label="DISCO-TIF")
LOGO = dict(r=17, earth_y=27, table_y=45, front_y=57, bottom_y=65, booth_x=-1, deck_dx=19, deck_w=24,
            deck_h=11, mixer=(10, 6), label=None, lon=-20)


def upscale(img, k):
    """Nearest-neighbor upscale by an integer factor, as uint8."""
    return np.clip(img, 0, 255).astype(np.uint8).repeat(k, axis=0).repeat(k, axis=1)


def save_gif(frames, path, ms, colors=128):
    """Save frames as a looping GIF with one shared palette, so colors do not flicker.

    Max-coverage keeps rare colors (whites, the grin) that median cut merges away, and 128 colors
    keeps the 1280x640 social card under GitHub's 1 MB limit.
    """
    strip = Image.fromarray(np.concatenate(frames, axis=0))
    pal = strip.quantize(colors=colors, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
    imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0, disposal=1)


def main(out_dir):
    """Write the banner and the social preview (each as PNG and GIF), and the logo."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tl, tr = textures()
    n = 64  # frames a loop: 8 beats at 60 ms a frame is 125 bpm
    banner = dict(WIDE, speakers=[(4, 16), (-4, 16)])
    frames = [upscale(scene(240, 80, f, n, tl, tr, layout=banner), 4) for f in range(n)]
    Image.fromarray(frames[0]).save(out / "disco_tif_banner.png")
    save_gif(frames, out / "disco_tif_banner.gif", 60)
    social = dict(WIDE, speakers=[(3, 14), (-3, 14)], booth_x=24)
    frames = [upscale(scene(160, 80, f, n, tl, tr, layout=social), 8) for f in range(n)]
    Image.fromarray(frames[0]).save(out / "disco_tif_social.png")
    save_gif(frames, out / "disco_tif_social.gif", 60)  # GitHub takes a GIF under 1 MB
    Image.fromarray(upscale(scene(64, 64, 0, n, tl, tr, layout=LOGO), 8)).save(out / "disco_tif_logo.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / "docs" / "images")
