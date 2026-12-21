import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 96, 52
CELL_W, CELL_H = 10, 16
GLYPHS = " .:-=+*#%@"


def load_font(size: int = 15):
    for name in ("DejaVuSansMono.ttf", "Consolas.ttf", "LiberationMono-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_whiskers(t: float):
    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    cx = COLS * 0.5
    cy = ROWS * 0.52 - 0.35 * (ROWS * 0.30)

    whisker_lum = np.zeros((ROWS, COLS), dtype=np.float32)

    specs = [
        (-2.2, 16.0, -0.08, 0.0),
        (0.0, 18.0, 0.02, 1.1),
        (2.2, 15.5, 0.14, 2.2),
    ]

    for side in (-1.0, 1.0):
        for y_off, length, slope, phase in specs:
            samples = np.linspace(0.0, length, 64, dtype=np.float32)
            wx = cx + side * (8.5 + samples)
            flutter = 0.45 * math.sin(t * 4.5 + phase + side * 0.6)
            wave = 0.35 * np.sin(samples * 0.25 - t * 5.0 + phase)
            wy = cy + y_off + slope * samples * side + flutter + wave

            xi = np.clip(np.round(wx).astype(np.int32), 0, COLS - 1)
            yi = np.clip(np.round(wy).astype(np.int32), 0, ROWS - 1)

            fade = np.linspace(1.0, 0.25, len(samples), dtype=np.float32)
            for px, py, f in zip(xi, yi, fade):
                if f > whisker_lum[py, px]:
                    whisker_lum[py, px] = f

    return whisker_lum


def build_fairy_lights(t: float):
    rng = np.random.default_rng(42)
    count = 34
    angles = np.linspace(0, 2.0 * math.pi, count, endpoint=False) + rng.uniform(-0.08, 0.08, count)
    rx = COLS * 0.36 + rng.uniform(-3.0, 3.0, count)
    ry = ROWS * 0.41 + rng.uniform(-2.0, 2.0, count)

    lx = COLS * 0.5 + np.cos(angles) * rx
    ly = ROWS * 0.52 + np.sin(angles) * ry

    palette = np.array(
        [
            [255, 215, 110],
            [255, 95, 115],
            [115, 235, 255],
            [255, 155, 225],
            [170, 255, 155],
        ],
        dtype=np.float32,
    )
    colors = palette[rng.integers(0, len(palette), count)]
    phases = rng.uniform(0, 2.0 * math.pi, count)
    speeds = rng.uniform(2.2, 4.8, count)

    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    light_lum = np.zeros((ROWS, COLS), dtype=np.float32)
    light_rgb = np.zeros((ROWS, COLS, 3), dtype=np.float32)

    for i in range(count):
        twinkle = 0.5 + 0.5 * math.sin(t * speeds[i] + phases[i])
        strength = (twinkle ** 1.7) * 1.15
        if strength < 0.12:
            continue

        d2 = (x - lx[i]) ** 2 + (y - ly[i]) ** 2
        halo = np.exp(-d2 / 3.4) * strength
        core = np.exp(-d2 / 0.65) * strength

        light_lum = np.maximum(light_lum, np.clip(halo, 0.0, 1.0))
        rgb_contrib = (halo[..., None] * 0.55 + core[..., None] * 0.95) * colors[i]
        light_rgb = np.clip(light_rgb + rgb_contrib, 0.0, 255.0)

    return light_lum, light_rgb


def cat_mask_and_color(t: float):
    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    nx = (x - COLS * 0.5) / (COLS * 0.22)
    ny = (y - ROWS * 0.52) / (ROWS * 0.30)

    head = ((nx / 1.05) ** 2 + ((ny + 0.35) / 0.82) ** 2) <= 1.0
    body = ((nx / 1.28) ** 2 + ((ny - 0.55) / 0.72) ** 2) <= 1.0

    ear_l = (ny > -1.55) & (nx > -1.05) & (nx < -0.20) & (ny > (-1.55 + (nx + 1.05) * 1.15))
    ear_r = (ny > -1.55) & (nx < 1.05) & (nx > 0.20) & (ny > (-1.55 - (nx - 1.05) * 1.15))

    mask = head | body | ear_l | ear_r

    # Silueta negra con borde/relieve sutil para que se distinga del fondo
    rim = np.sqrt((nx / 1.15) ** 2 + ((ny + 0.1) / 1.05) ** 2)
    edge_highlight = np.clip((rim - 0.55) * 0.65, 0.0, 0.55)
    pulse = 0.88 + 0.12 * math.sin(t * 2.4)
    lum = np.where(mask, (0.22 + edge_highlight) * pulse, 0.0)

    dist = np.sqrt((nx * 0.85) ** 2 + (ny * 0.75) ** 2)
    glow = np.clip(
        0.24 * np.exp(-((dist - 1.05) ** 2) * 2.2) * (0.7 + 0.3 * math.sin(t * 3.5)),
        0.0,
        0.34,
    )
    lum = np.clip(lum + glow, 0.0, 1.0)

    blink = (t % 4.2) > 4.02
    eye_h = 0.03 if blink else 0.13
    eye_l = ((nx + 0.38) / 0.16) ** 2 + ((ny + 0.32) / eye_h) ** 2 <= 1.0
    eye_r = ((nx - 0.38) / 0.16) ** 2 + ((ny + 0.32) / eye_h) ** 2 <= 1.0

    nose = (np.abs(nx) < 0.09) & (ny > -0.12) & (ny < -0.02)
    bow = ((nx / 0.36) ** 2 + ((ny - 0.18) / 0.14) ** 2 <= 1.0)

    # Pelaje negro profundo con reflejos fríos suaves
    fur_c = np.array([34, 38, 48], dtype=np.float32)
    glow_c = np.array([255, 195, 110], dtype=np.float32)

    rgb = np.clip(lum[..., None] * fur_c + glow[..., None] * glow_c * 0.25, 0, 255).astype(np.float32)

    # Bigotes en gris claro para contrastar sobre el pelaje negro
    whiskers = build_whiskers(t)
    w_mask = whiskers > 0.15
    lum = np.maximum(lum, whiskers * 0.85)
    rgb[w_mask] = np.clip(
        rgb[w_mask] * 0.2 + whiskers[w_mask, None] * np.array([175, 186, 205]),
        0,
        255,
    )

    # Luces alrededor
    light_lum, light_rgb = build_fairy_lights(t)
    lum = np.clip(lum + light_lum * 0.75, 0.0, 1.0)
    rgb = np.clip(rgb + light_rgb * 0.85, 0, 255)

    # Ojos verdes vibrantes, nariz rosada suave y lazo rojo
    rgb[eye_l | eye_r] = [55, 255, 130]
    lum[eye_l | eye_r] = 1.0
    rgb[nose] = [215, 95, 135]
    lum[nose] = 0.85
    rgb[bow] = [215, 45, 70]
    lum[bow] = 0.90

    return lum, rgb.astype(np.uint8)


def render_gif(out_path: str = "assets/cat.gif", frames: int = 48, fps: int = 12):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    font = load_font(15)
    imgs = []

    for i in range(frames):
        t = (i / frames) * (2 * math.pi)
        lum, rgb = cat_mask_and_color(t)
        canvas = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), (10, 12, 16))
        draw = ImageDraw.Draw(canvas)

        for r in range(ROWS):
            y0 = r * CELL_H
            for c in range(COLS):
                v = float(lum[r, c])
                if v < 0.08:
                    continue
                idx = min(len(GLYPHS) - 1, int(v * (len(GLYPHS) - 1)))
                ch = GLYPHS[idx]
                if ch == " ":
                    continue
                color = tuple(int(x) for x in rgb[r, c])
                draw.text((c * CELL_W, y0), ch, fill=color, font=font)

        imgs.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=128))

    imgs[0].save(
        out_path,
        save_all=True,
        append_images=imgs[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    render_gif()
