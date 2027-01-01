"""Image forensics for edited documents, with no text recognition.

Four traces of an edit:
- error level: content saved fewer times as JPEG changes more when saved once more (error level analysis);
- noise: a printed-and-scanned page carries sensor noise everywhere; pasted or repainted patches do not match it;
- sharpness: text typed onto the file is crisper (or blurrier) than printed-and-scanned text;
- JPEG grid: an edit that is not aligned to the 8 x 8 compression grid leaves block edges in odd places.
Each is measured per 16 x 16 block and compared with the rest of the same document.
"""

import io
import warnings

import numpy as np
from PIL import Image
from scipy import ndimage

B = 16


def _jpeg(a: np.ndarray, quality: int = 90) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), float)


def _blocks(m: np.ndarray, fn=np.mean) -> np.ndarray:
    h, w = (m.shape[0] // B) * B, (m.shape[1] // B) * B
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # blocks with no paper or no ink give NaN, handled below
        return fn(m[:h, :w].reshape(h // B, B, w // B, B), axis=(1, 3))


def maps(img: Image.Image) -> dict:
    a = np.asarray(img.convert("L"), float)
    ela = _blocks(np.abs(a - _jpeg(a)))
    resid = a - ndimage.median_filter(a, size=3)
    paper = a > 200
    with np.errstate(all="ignore"):
        noise = _blocks(np.where(paper, resid**2, np.nan), np.nanmean) if paper.any() else np.zeros_like(ela)
    ink = _blocks((a < 150).astype(float)) > 0.02
    near_ink = ndimage.binary_dilation(ink, iterations=1)
    dx = np.abs(np.diff(a, axis=1))
    grid = np.zeros_like(dx)
    grid[:, 7::8] = 1
    off = _blocks(dx * (1 - grid)[:, : dx.shape[1]]) if dx.shape[1] >= B else ela * 0
    on = _blocks(dx * grid[:, : dx.shape[1]])
    lap = np.abs(ndimage.laplace(a))
    inkpx = a < 150
    with np.errstate(all="ignore"):
        sharp = _blocks(np.where(inkpx, lap, np.nan), np.nanmean) if inkpx.any() else np.zeros_like(ela)
    return {
        "ela": ela,
        "noise": np.nan_to_num(noise, nan=np.nanmedian(noise)),
        "ink": ink,
        "near_ink": near_ink,
        "grid": on / (off + 1e-6),
        "sharp": np.nan_to_num(sharp, nan=0.0),
    }


def _z(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ref = v[mask] if mask.sum() > 5 else v.ravel()
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-6
    return (v - med) / mad


TOP = 8
TRACES = ["error_level", "quiet_patch", "sharpness", "blur", "grid"]


def features(img: Image.Image) -> np.ndarray:
    """For each trace, the most extreme block scores of the document (top 8, sorted), plus overall levels."""
    m = maps(img)
    ink, near = m["ink"], m["near_ink"]
    zs = _z(m["sharp"], ink)
    scores = [
        _z(m["ela"], ink)[ink],
        -_z(np.log(m["noise"] + 1e-3), near)[near],
        zs[ink],
        -zs[ink],
        _z(m["grid"], ink)[ink],
    ]
    out = []
    for v in scores:
        v = np.sort(v)[::-1][:TOP]
        out.extend(np.pad(v, (0, TOP - len(v))))
    out += [float(m["noise"].mean()), float(m["ela"][ink].mean()) if ink.any() else 0.0]
    return np.array(out)


FEATURE_NAMES = [f"{t}_top{i + 1}" for t in TRACES for i in range(TOP)] + ["noise_level", "error_level_mean"]


def heatmap(img: Image.Image) -> np.ndarray:
    """Block-level suspicion for the analyst: high error level or missing scan noise next to printed text."""
    m = maps(img)
    s = np.maximum.reduce(
        [
            _z(m["ela"], m["ink"]),
            -_z(np.log(m["noise"] + 1e-3), m["near_ink"]),
            np.abs(_z(m["sharp"], m["ink"])) * m["ink"],
        ]
    )
    return np.where(m["near_ink"], np.clip(s, 0, None), 0)
