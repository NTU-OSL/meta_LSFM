# %%
import numpy as np
from typing import Sequence, Tuple
from PIL import Image


def make_ring_dots(
    H: int,
    W: int,
    radii: Sequence[float],
    counts: Sequence[int],
    *,
    center: Tuple[int, int] | None = None,
    mode: str = "gaussian",
    dot_radius: float = 2.5,
    peak: int | None = None,
    truncate: float = 3.0,
    add_center: bool = True,
    random_phase: bool = False,
    seed: int | None = None,
) -> np.ndarray:

    assert len(radii) == len(counts), "radii and countes should be the same length"
    cy, cx = (H // 2, W // 2) if center is None else center
    peak = peak if peak is not None else np.iinfo(np.uint16).max

    acc = np.zeros((H, W), dtype=np.float32)

    if mode == "gaussian":
        sigma = float(dot_radius)
        rad = int(np.ceil(truncate * sigma))
        gy, gx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        r2 = gy * gy + gx * gx
        kernel = np.exp(-r2 / (2.0 * sigma * sigma))
        kernel /= kernel.max()
        kernel = kernel * float(peak)
    else:
        raise ValueError("mode should be 'gaussian'")

    rng = np.random.default_rng(seed) if random_phase else None

    def paste_kernel(y0: int, x0: int):
        y1, y2 = max(0, y0 - rad), min(H, y0 + rad + 1)
        x1, x2 = max(0, x0 - rad), min(W, x0 + rad + 1)
        ky1, ky2 = y1 - (y0 - rad), y2 - (y0 - rad)
        kx1, kx2 = x1 - (x0 - rad), x2 - (x0 - rad)
        if y1 < y2 and x1 < x2:
            acc[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]

    if add_center:
        paste_kernel(cy, cx)

    for R, K in zip(radii, counts):
        phi0 = float(rng.uniform(0, 2 * np.pi)) if rng is not None else 0.0
        thetas = np.linspace(phi0, phi0 + 2 * np.pi, K, endpoint=False)
        xs = cx + R * np.cos(thetas)
        ys = cy + R * np.sin(thetas)
        xx = np.rint(xs).astype(int)
        yy = np.rint(ys).astype(int)
        for y0, x0 in zip(yy, xx):
            paste_kernel(y0, x0)

    out = np.clip(acc, 0, np.iinfo(np.uint16).max).astype(np.uint16)
    return out


if __name__ == "__main__":
    H = W = 512  # width and height
    rings = [40, 80, 120, 160, 200, 240]  # each radius (pixel)
    per_ring = [4, 8, 12, 16, 20, 24]  # How many point in each ring

    img_g = make_ring_dots(
        H,
        W,
        rings,
        per_ring,
        mode="gaussian",
        dot_radius=2.5,
        add_center=True,
        random_phase=False,
    )
    Image.fromarray(img_g).save("./demo/gaussian_dots.png")
