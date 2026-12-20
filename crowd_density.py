#!/usr/bin/env python3
"""Hajj/Umrah crowd density estimator - classical computer vision, no deep net.

Author: Loay Abdelgayed - ID 220469
Built for the CSE381 Computer Vision capstone (Project 17, Tier 3).

Pipeline
--------
1. Scene synthesis: a perspective ground plane (marble walkway, haze, sensor
   noise) with human-like figures whose pixel scale shrinks toward the horizon.
   The generator knows how many people it drew, so every number downstream can
   be checked against ground truth.
2. Head detection, two interchangeable detectors:
     * ``hog``  - a HOG sliding window scored by a small linear SVM trained on
                  synthetic head crops (the default; ~900 weights, no deep net).
     * ``log``  - a training-free multi-scale Laplacian-of-Gaussian blob
                  detector, kept as the baseline the brief asks for.
3. Density map: every detection is splatted with a Gaussian kernel, so the map
   integrates to the number of people and can be read at any resolution.
4. Region classification: each grid cell is converted to people per square
   metre using the perspective scale recovered from the local head radius, then
   labelled free / busy / congested against published walkway thresholds.
5. Operator output: annotated heat map plus a per-cell table (CSV + console).

Everything here runs on numpy + OpenCV only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Scene / camera constants: a 720x480 frame looking down a walkway.
# ---------------------------------------------------------------------------
FRAME_W = 720
FRAME_H = 480
HORIZON_FRAC = 0.18        # horizon line as a fraction of frame height
PPM_NEAR = 95.0            # pixels per metre at the bottom of the frame
PPM_FAR = 25.0             # pixels per metre just above the crowd band
PPM_GAMMA = 1.30           # perspective falloff exponent
HEAD_R_M = 0.095           # head radius in metres
SHOULDER_M = 0.44          # shoulder width in metres
PERSON_H_M = 1.70          # body height in metres
BAND_TOP_FRAC = 0.30       # crowd band starts this far down the ground
MIN_SEP_M = 0.34           # soft minimum standing distance between people
CLUSTER_X = 0.22           # width of the corridor-centre crowding profile

# Density thresholds in people/m^2, taken from the walkway level-of-service
# bands (Fruin 1971; as tabulated in FHWA-HRT-98-107, Table 3):
#   LOS A-C  <= 0.72 p/m^2   free flowing
#   LOS D-E  0.72 - 2.17     restricted, shuffling
#   LOS F    >  2.17         breakdown
FREE_MAX_PM2 = 0.72
BUSY_MAX_PM2 = 2.17

HOG_SCALES = (0.9, 1.2, 1.6, 2.1, 2.8, 3.6)
HOG_THRESH = 2.0           # SVM score threshold, calibrated on held-out scenes
LOG_SIGMAS = (1.6, 2.2, 3.0, 4.0, 5.2)
LOG_THRESH = 0.45
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "hog_head_svm.npz")

SHIRTS = [
    (238, 240, 242), (225, 228, 232), (210, 214, 218),   # ihram whites
    (205, 200, 190), (60, 62, 66), (42, 44, 48),          # beige, blacks
    (78, 60, 52), (58, 72, 88), (70, 88, 66), (92, 52, 58),
    (150, 140, 130), (30, 32, 36), (180, 172, 160),
]
SKINS = [(150, 176, 208), (138, 165, 198), (120, 148, 182), (165, 188, 214)]
HAIRS = [(30, 30, 34), (38, 36, 40), (48, 44, 42), (26, 26, 30)]


@dataclass
class Person:
    """One synthetic person standing on the ground plane."""

    x: float
    y: float          # ground contact point (feet), image coords
    ppm: float        # pixels per metre at that depth
    height_m: float
    head_r: float     # head radius in pixels
    shoulder_w: float
    shirt: Tuple[int, int, int]
    skin: Tuple[int, int, int]
    hair: Tuple[int, int, int]
    facing: bool
    robe: bool
    visible: bool = True


@dataclass
class Scene:
    """A rendered crowd frame plus its ground truth."""

    image: np.ndarray
    people: List[Person]
    seed: int

    @property
    def truth_points(self) -> np.ndarray:
        """Visible head centres as (x, y, radius) rows."""
        return np.array(
            [[p.x, p.y - p.height_m * p.ppm + 1.05 * p.head_r, p.head_r]
             for p in self.people if p.visible],
            dtype=np.float32,
        ).reshape(-1, 3)

    @property
    def n_people(self) -> int:
        return len(self.people)

    @property
    def n_visible(self) -> int:
        return sum(1 for p in self.people if p.visible)


# ---------------------------------------------------------------------------
# Camera model: the perspective of the ground plane
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Camera:
    """Where the horizon is and how fast the ground scale falls off with depth.

    The synthetic scene has its own camera (``DEFAULT_CAMERA``); a real
    photograph needs its own numbers, which is what ``data/real/*_camera.json``
    carries. Everything downstream - head-to-ground projection, the Gaussian
    kernel size on the ground, the ground area of a sector - is derived from
    these five numbers, so calibrating them is the whole adaptation.
    """

    width: int = FRAME_W
    height: int = FRAME_H
    horizon_frac: float = HORIZON_FRAC
    ppm_near: float = PPM_NEAR
    ppm_far: float = PPM_FAR
    ppm_gamma: float = PPM_GAMMA
    band_top_frac: float = BAND_TOP_FRAC
    band_bottom_pad: int = 3
    name: str = "synthetic walkway"

    @classmethod
    def from_json(cls, path: str) -> "Camera":
        data = json.loads(open(path, encoding="utf-8").read())
        return cls(**{k: data[k] for k in data if k in cls.__annotations__})

    def scaled(self, width: int, height: int) -> "Camera":
        """The same camera re-expressed for an image of another size."""
        ratio = height / float(self.height)
        return Camera(width=width, height=height, horizon_frac=self.horizon_frac,
                      ppm_near=self.ppm_near * ratio, ppm_far=self.ppm_far * ratio,
                      ppm_gamma=self.ppm_gamma, band_top_frac=self.band_top_frac,
                      band_bottom_pad=self.band_bottom_pad, name=self.name)


DEFAULT_CAMERA = Camera()


# ---------------------------------------------------------------------------
# Ground plane and scene synthesis
# ---------------------------------------------------------------------------
def scale_px_per_m(y: float, height: Optional[int] = None,
                   cam: Optional[Camera] = None) -> float:
    """Pixels per metre for a ground row, from the perspective falloff."""
    cam = cam or DEFAULT_CAMERA
    height = cam.height if height is None else height
    horizon = cam.horizon_frac * height
    span = max(1.0, height - horizon)
    t = min(max((y - horizon) / span, 0.0), 1.0)
    return cam.ppm_far + (cam.ppm_near - cam.ppm_far) * t ** cam.ppm_gamma


def crowd_band(height: Optional[int] = None, cam: Optional[Camera] = None) -> Tuple[int, int]:
    """First and last image row a person may stand on."""
    cam = cam or DEFAULT_CAMERA
    height = cam.height if height is None else height
    horizon = cam.horizon_frac * height
    top = int(round(horizon + cam.band_top_frac * (height - horizon)))
    return top, height - cam.band_bottom_pad


def fractal_noise(height: int, width: int, octaves: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Cheap value noise: octaves of upsampled random fields."""
    acc = np.zeros((height, width), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = 2 ** (o + 1)
        hh = max(2, int(cells * height / max(height, width)))
        low = rng.normal(0.0, 1.0, (hh, cells)).astype(np.float32)
        acc += amp * cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.55
    return acc / max(total, 1e-6)


def render_ground(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Marble walkway: fractal texture, perspective tile grid, haze, vignette."""
    base = np.empty((height, width, 3), np.float32)
    base[:] = np.array([198, 200, 204], np.float32)
    base += fractal_noise(height, width, 5, rng)[..., None] * 11.0

    horizon = HORIZON_FRAC * height
    vp = (width / 2.0, horizon)
    line = (176.0, 178.0, 182.0)

    # Tiles evenly spaced in depth -> rows evenly spaced in 1/depth.
    for d in range(1, 10):
        y = horizon + (height - horizon) / d
        if horizon + 4 < y < height - 1:
            cv2.line(base, (0, int(round(y))), (width, int(round(y))), line, 1, cv2.LINE_AA)
    # Tile columns converge on the vanishing point.
    for k in range(-6, 7):
        x_bottom = vp[0] + k * (width / 5.0)
        cv2.line(base, (int(round(vp[0])), int(round(horizon))),
                 (int(round(x_bottom)), height), line, 1, cv2.LINE_AA)

    yy = np.arange(height, dtype=np.float32)[:, None]
    haze = np.clip(1.0 - (yy - horizon) / (0.55 * height), 0.0, 1.0) ** 1.5
    haze_col = np.array([214, 218, 224], np.float32)
    base = base * (1 - 0.55 * haze[..., None]) + haze_col * (0.55 * haze[..., None])

    gy, gx = np.mgrid[0:height, 0:width].astype(np.float32)
    rad = np.sqrt(((gx - width / 2) / (width / 2)) ** 2 + ((gy - height / 2) / (height / 2)) ** 2)
    base *= np.clip(1.15 - 0.22 * rad ** 2, 0.6, 1.15)[..., None]
    return base


def sample_people(n: int, rng: np.random.Generator,
                  width: int = FRAME_W, height: int = FRAME_H,
                  cluster: float = CLUSTER_X) -> List[Person]:
    """Place `n` people, denser toward the corridor centre (a pilgrim funnel).

    Depth is drawn with pdf ~ 1/ppm^2 so the areal density would be uniform, and
    x is drawn from a Gaussian-weighted profile so the middle sectors are packed
    while the edges stay clear - the mix an operator actually has to read.
    """
    top, bottom = crowd_band(height)
    rows = np.arange(top, bottom + 1)
    ppm = np.array([scale_px_per_m(float(y), height) for y in rows], np.float32)
    cdf = np.cumsum(1.0 / ppm ** 2)
    cdf /= cdf[-1]

    xs = np.linspace(0.03 * width, 0.97 * width, 512)
    wx = 1.0 + 3.0 * np.exp(-((xs - 0.5 * width) / (cluster * width)) ** 2)
    cdf_x = np.cumsum(wx)
    cdf_x /= cdf_x[-1]

    people: List[Person] = []
    min_sep = MIN_SEP_M
    attempts, budget = 0, 60 * n + 400
    while len(people) < n and attempts < budget:
        attempts += 1
        if attempts % max(1, 8 * n) == 0:
            min_sep *= 0.93
        idx = int(np.searchsorted(cdf, rng.random()))
        y = float(rows[min(idx, len(rows) - 1)]) + float(rng.uniform(-0.5, 0.5))
        p = scale_px_per_m(y, height)
        x = float(xs[min(int(np.searchsorted(cdf_x, rng.random())), len(xs) - 1)])
        x += float(rng.normal(0.0, 3.0))
        if any(math.hypot((x - q.x) / (0.5 * (p + q.ppm)),
                          (y - q.y) / (0.5 * (p + q.ppm))) < min_sep for q in people):
            continue
        height_m = float(np.clip(rng.normal(PERSON_H_M, 0.055), 1.50, 1.92))
        people.append(Person(
            x=x, y=y, ppm=p, height_m=height_m,
            head_r=HEAD_R_M * p * float(rng.uniform(0.94, 1.06)),
            shoulder_w=SHOULDER_M * p * float(rng.uniform(0.88, 1.12)),
            shirt=SHIRTS[int(rng.integers(len(SHIRTS)))],
            skin=SKINS[int(rng.integers(len(SKINS)))],
            hair=HAIRS[int(rng.integers(len(HAIRS)))],
            facing=bool(rng.random() < 0.45),
            robe=bool(rng.random() < 0.30),
        ))
    people.sort(key=lambda q: q.y)          # draw far to near
    return people


def _ellipse(img: np.ndarray, cx: float, cy: float, ax: float, ay: float, color) -> None:
    cv2.ellipse(img, (int(round(cx)), int(round(cy))),
                (max(1, int(round(ax))), max(1, int(round(ay)))),
                0, 0, 360, color, -1, cv2.LINE_AA)


def draw_person(img: np.ndarray, idmap: np.ndarray, p: Person, idx: int) -> None:
    """Draw one standing figure; write its index into `idmap` for occlusion."""
    h = p.height_m * p.ppm
    sw = p.shoulder_w
    r = max(1.4, p.head_r)

    if p.robe:                                    # abaya: one skirt to the floor
        _ellipse(img, p.x, p.y - 0.21 * h, 0.20 * h, 0.21 * h, p.shirt)
        _ellipse(idmap, p.x, p.y - 0.21 * h, 0.20 * h, 0.21 * h, idx)
    else:
        for side in (-1.0, 1.0):
            _ellipse(img, p.x + side * 0.060 * h, p.y - 0.200 * h, 0.055 * h, 0.200 * h, p.shirt)
            _ellipse(idmap, p.x + side * 0.060 * h, p.y - 0.200 * h, 0.055 * h, 0.200 * h, idx)
    # Torso and shoulders
    _ellipse(img, p.x, p.y - 0.610 * h, 0.52 * sw, 0.235 * h, p.shirt)
    _ellipse(idmap, p.x, p.y - 0.610 * h, 0.52 * sw, 0.235 * h, idx)
    _ellipse(img, p.x, p.y - 0.815 * h, 0.58 * sw, 0.075 * h, p.shirt)
    _ellipse(idmap, p.x, p.y - 0.815 * h, 0.58 * sw, 0.075 * h, idx)

    # Head: hair cap, plus a face patch when the person faces the camera.
    hc_y = p.y - h + 1.05 * r
    cv2.circle(img, (int(round(p.x)), int(round(hc_y))), int(round(r)), p.hair, -1, cv2.LINE_AA)
    cv2.circle(idmap, (int(round(p.x)), int(round(hc_y))), int(round(r)), idx, -1, cv2.LINE_AA)
    if p.facing and r > 2.0:
        _ellipse(img, p.x, hc_y + 0.30 * r, 0.64 * r, 0.52 * r, p.skin)
    if r >= 2.5:
        cv2.circle(img, (int(round(p.x)), int(round(hc_y))), int(round(r)),
                   tuple(int(c * 0.55) for c in p.hair), 1, cv2.LINE_AA)


def make_crowd_scene(n_people: int, seed: int = 0,
                     width: int = FRAME_W, height: int = FRAME_H) -> Scene:
    """Render a synthetic crowd frame with `n_people` people and its truth."""
    rng = np.random.default_rng(seed)
    img = render_ground(width, height, rng)
    idmap = np.full((height, width), -1, np.int32)
    people = sample_people(n_people, rng, width, height)

    shadow = np.zeros((height, width), np.float32)
    for p in people:
        _ellipse(shadow, p.x, p.y - 0.01 * p.height_m * p.ppm,
                 0.34 * p.shoulder_w, 0.055 * p.height_m * p.ppm, 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 2.0)
    img *= (1.0 - 0.34 * shadow)[..., None]

    for i, p in enumerate(people):
        draw_person(img, idmap, p, i)

    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    img += rng.normal(0.0, 3.4, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # A head counts as visible if at least half of its disk survived occlusion.
    for i, p in enumerate(people):
        hc_y = p.y - p.height_m * p.ppm + 1.05 * p.head_r
        mask = np.zeros((height, width), np.uint8)
        cv2.circle(mask, (int(round(p.x)), int(round(hc_y))), max(1, int(round(p.head_r))), 1, -1)
        area = int(mask.sum())
        p.visible = area > 0 and float((idmap[mask == 1] == i).mean()) >= 0.5

    return Scene(image=img, people=people, seed=seed)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR uint8 -> float32 luminance in 0..1."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def normalize_illumination(gray: np.ndarray, sigma: float = 24.0) -> np.ndarray:
    """Divide out the slow lighting gradient (vignette, haze, sun angle)."""
    return gray / (cv2.GaussianBlur(gray, (0, 0), sigma) + 1e-3)


# ---------------------------------------------------------------------------
# Detector A: multi-scale Laplacian of Gaussian (training free)
# ---------------------------------------------------------------------------
def log_response(norm: np.ndarray, sigma: float, dark_blobs: bool = True) -> np.ndarray:
    """Scale-normalised LoG; peaks where a blob of radius ~sigma*sqrt(2) sits."""
    blur = cv2.GaussianBlur(norm, (0, 0), float(sigma))
    lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=1)
    return (sigma * sigma) * lap if dark_blobs else -(sigma * sigma) * lap


def nms_detections(dets: np.ndarray, overlap: float = 0.75) -> np.ndarray:
    """Greedy non-maximum suppression; distance is scaled by the blob radii."""
    if len(dets) == 0:
        return np.zeros((0, 4), np.float32)
    dets = dets[np.argsort(-dets[:, 3])]
    keep: List[np.ndarray] = []
    for det in dets:
        if not keep:
            keep.append(det)
            continue
        kept = np.asarray(keep)
        dist = np.hypot(kept[:, 0] - det[0], kept[:, 1] - det[1])
        if np.all(dist >= overlap * (kept[:, 2] + det[2])):
            keep.append(det)
    return np.asarray(keep, np.float32).reshape(-1, 4)


def detect_heads_log(norm: np.ndarray,
                     sigmas: Sequence[float] = LOG_SIGMAS,
                     thresh: float = LOG_THRESH,
                     max_detections: int = 600) -> np.ndarray:
    """Multi-scale LoG head detector. Returns (N, 4) rows of x, y, radius, score.

    Local maxima are required in space *and* across neighbouring scales, so each
    blob reports once at its own scale instead of once per sigma.
    """
    cands: List[Tuple[float, float, float, float]] = []
    for dark in (True, False):
        vol = np.stack([log_response(norm, s, dark) for s in sigmas])
        n_sc = vol.shape[0]
        spatial = np.stack([cv2.dilate(vol[i], np.ones((3, 3), np.uint8)) for i in range(n_sc)])
        neigh = np.full_like(vol, -1e9)
        for i in range(n_sc):
            neigh[i] = np.maximum(vol[max(0, i - 1)], vol[min(n_sc - 1, i + 1)])
        mask = (vol >= spatial) & (vol >= neigh) & (vol > thresh)
        sc_i, ys, xs = np.where(mask)
        for y, x, s in zip(ys, xs, sc_i):
            cands.append((float(x), float(y), float(sigmas[s]) * math.sqrt(2.0),
                          float(vol[s, y, x])))
    if not cands:
        return np.zeros((0, 4), np.float32)
    return nms_detections(np.asarray(cands, np.float32), 0.9)[:max_detections]


# ---------------------------------------------------------------------------
# Detector B: HOG sliding window with a linear SVM head model
# ---------------------------------------------------------------------------
HOG_CELL = 4
HOG_BINS = 9
HOG_WIN = 24                       # 6x6 cells = 24x24 px window
HOG_WIN_CELLS = HOG_WIN // HOG_CELL
HOG_DIM = (HOG_WIN_CELLS - 1) ** 2 * 4 * HOG_BINS


def hog_cells(gray: np.ndarray, cell: int = HOG_CELL, bins: int = HOG_BINS) -> np.ndarray:
    """Per-cell unsigned orientation histograms, linearly interpolated in angle."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * bins
    h, w = gray.shape
    ncy, ncx = h // cell, w // cell
    if ncy < 2 or ncx < 2:
        return np.zeros((0, 0, bins), np.float32)
    mag = mag[:ncy * cell, :ncx * cell].reshape(ncy, cell, ncx, cell).transpose(0, 2, 1, 3)
    ang = ang[:ncy * cell, :ncx * cell].reshape(ncy, cell, ncx, cell).transpose(0, 2, 1, 3)
    mag = mag.reshape(ncy, ncx, -1)
    ang = ang.reshape(ncy, ncx, -1)
    lo = np.floor(ang).astype(np.int32) % bins
    frac = ang - np.floor(ang)
    hist = np.zeros((ncy, ncx, bins), np.float32)
    for b in range(bins):
        hit = (lo == b).astype(np.float32)
        hist[..., b] += (mag * hit).sum(-1)
        hist[..., (b + 1) % bins] += (mag * hit * frac).sum(-1)
    return hist


def hog_blocks(cells: np.ndarray) -> np.ndarray:
    """2x2-cell blocks, L2-normalised, flattened to 36 features per block."""
    ncy, ncx, bins = cells.shape
    if ncy < 2 or ncx < 2:
        return np.zeros((0, 0, 4 * bins), np.float32)
    out = np.zeros((ncy - 1, ncx - 1, 4 * bins), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            out[:, :, (dy * 2 + dx) * bins:(dy * 2 + dx + 1) * bins] = \
                cells[dy:ncy - 1 + dy, dx:ncx - 1 + dx, :]
    return out / (np.linalg.norm(out, axis=2, keepdims=True) + 1e-4)


def hog_patch_features(gray: np.ndarray, x: float, y: float,
                       size: int = HOG_WIN) -> np.ndarray:
    """HOG descriptor of a `size`-pixel square centred on (x, y), resized to HOG_WIN."""
    size = max(8, int(size))
    half = size / 2.0
    x0, y0 = int(round(x - half)), int(round(y - half))
    patch = np.zeros((size, size), np.float32)
    ya, yb = max(0, y0), min(gray.shape[0], y0 + size)
    xa, xb = max(0, x0), min(gray.shape[1], x0 + size)
    if yb <= ya or xb <= xa:
        return np.zeros(HOG_DIM, np.float32)
    patch[ya - y0:yb - y0, xa - x0:xb - x0] = gray[ya:yb, xa:xb]
    if size != HOG_WIN:
        patch = cv2.resize(patch, (HOG_WIN, HOG_WIN), interpolation=cv2.INTER_AREA)
    return hog_blocks(hog_cells(patch)).ravel()


def _fit_linear_svm(X: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                    epochs: int = 30, lr: float = 0.1, lam: float = 1e-3) -> np.ndarray:
    """Hinge-loss linear SVM by minibatch subgradient descent."""
    w = np.zeros(X.shape[1], np.float32)
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            margin = y[idx] * (X[idx] @ w)
            viol = margin < 1.0
            if viol.any():
                grad = -(y[idx][viol][:, None] * X[idx][viol]).sum(0) / len(idx)
                w -= lr * (grad + lam * w)
    return w


def train_hog_detector(images: Sequence[np.ndarray], heads: Sequence[np.ndarray],
                       rng: np.random.Generator, scales: Sequence[float] = HOG_SCALES,
                       n_neg: int = 6000, hard_rounds: int = 1,
                       epochs: int = 30) -> np.ndarray:
    """Train the head SVM on synthetic crops, then on its own hard negatives."""
    pos: List[np.ndarray] = []
    for img, pts in zip(images, heads):
        for (x, y, r) in pts:
            for _ in range(3):
                s = rng.uniform(scales[0], scales[-1])
                feat = hog_patch_features(
                    img, x + rng.uniform(-0.2, 0.2) * r, y + rng.uniform(-0.2, 0.2) * r,
                    int(round(HOG_WIN / s)))
                if feat.any():
                    pos.append(feat)

    neg: List[np.ndarray] = []
    guard = 0
    while len(neg) < n_neg and guard < 40 * n_neg:
        guard += 1
        k = int(rng.integers(len(images)))
        img, pts = images[k], heads[k]
        s = rng.uniform(scales[0], scales[-1])
        size = int(round(HOG_WIN / s))
        x = float(rng.uniform(size, img.shape[1] - size))
        y = float(rng.uniform(size, img.shape[0] - size))
        if len(pts) and float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y))) < 14:
            continue
        feat = hog_patch_features(img, x, y, size)
        if feat.any():
            neg.append(feat)

    X = np.vstack([np.asarray(pos, np.float32), np.asarray(neg, np.float32)])
    y = np.concatenate([np.ones(len(pos)), -np.ones(len(neg))]).astype(np.float32)
    w = _fit_linear_svm(X, y, rng, epochs=epochs)

    for _ in range(hard_rounds):
        hard: List[np.ndarray] = []
        for img, pts in zip(images, heads):
            dets = detect_heads_hog(img, w, scales=scales, thresh=0.5, max_detections=4000)
            if len(dets) == 0:
                continue
            dist = np.hypot(pts[:, 0][:, None] - dets[:, 0][None, :],
                            pts[:, 1][:, None] - dets[:, 1][None, :])
            tol = 1.4 * np.maximum(pts[:, 2][:, None], dets[:, 2][None, :])
            is_fp = ~(dist < tol).any(0)
            for det in dets[is_fp]:
                s = float(np.clip(HOG_WIN / max(det[2], 1e-3), scales[0], scales[-1]))
                feat = hog_patch_features(img, det[0], det[1], int(round(HOG_WIN / s)))
                if feat.any():
                    hard.append(feat)
        if not hard:
            break
        X = np.vstack([X, np.asarray(hard, np.float32)])
        y = np.concatenate([y, -np.ones(len(hard), np.float32)])
        w = _fit_linear_svm(X, y, rng, epochs=epochs)
    return w


def hog_score_map(blocks: np.ndarray, w: np.ndarray,
                  win_cells: int = HOG_WIN_CELLS) -> np.ndarray:
    """Slide the SVM over every block-grid position (stride = one cell)."""
    bh = bw = win_cells - 1
    ncy, ncx, dim = blocks.shape
    wm = w.reshape(bh, bw, dim)
    H, W = ncy - bh + 1, ncx - bw + 1
    score = np.zeros((H, W), np.float32)
    for u in range(bh):
        for v in range(bw):
            score += np.tensordot(blocks[u:u + H, v:v + W, :], wm[u, v], axes=([2], [0]))
    return score


def detect_heads_hog(norm: np.ndarray, w: np.ndarray,
                     scales: Sequence[float] = HOG_SCALES,
                     thresh: float = HOG_THRESH,
                     max_detections: int = 600) -> np.ndarray:
    """Multi-scale HOG sliding window. Returns (N, 4) rows of x, y, radius, score."""
    cands: List[Tuple[float, float, float, float]] = []
    for s in scales:
        img = cv2.resize(norm, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        cells = hog_cells(img)
        if cells.size == 0:
            continue
        score = hog_score_map(hog_blocks(cells), w)
        if score.size == 0:
            continue
        peaks = cv2.dilate(score, np.ones((3, 3), np.uint8))
        ys, xs = np.where((score >= peaks) & (score > thresh))
        for y, x in zip(ys, xs):
            cands.append(((x + HOG_WIN_CELLS / 2.0) * HOG_CELL / s,
                          (y + HOG_WIN_CELLS / 2.0) * HOG_CELL / s,
                          0.42 * HOG_WIN / s, float(score[y, x])))
    if not cands:
        return np.zeros((0, 4), np.float32)
    return nms_detections(np.asarray(cands, np.float32), 0.9)[:max_detections]


def save_model(w: np.ndarray, path: str, **meta) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, w=w.astype(np.float32), scales=np.asarray(HOG_SCALES),
             thresh=np.float32(meta.get("thresh", HOG_THRESH)),
             n_train=int(meta.get("n_train", 0)))


def load_model(path: str = MODEL_PATH) -> Tuple[np.ndarray, float]:
    data = np.load(path)
    return data["w"].astype(np.float32), float(data["thresh"])


def detect_heads(img: np.ndarray, method: str = "hog",
                 model: Optional[Tuple[np.ndarray, float]] = None,
                 thresh: Optional[float] = None) -> np.ndarray:
    """Run the chosen detector on a BGR frame. Returns (N, 4) x, y, radius, score."""
    norm = normalize_illumination(to_gray(img))
    if method == "log":
        return detect_heads_log(norm, thresh=LOG_THRESH if thresh is None else thresh)
    if model is None:
        model = load_model()
    w, model_thresh = model
    return detect_heads_hog(norm, w, thresh=model_thresh if thresh is None else thresh)


# ---------------------------------------------------------------------------
# Density map and per-cell table
# ---------------------------------------------------------------------------
def analysis_region(height: Optional[int] = None,
                    cam: Optional[Camera] = None) -> Tuple[int, int]:
    """Rows the grid covers: the walkway band where people actually stand."""
    return crowd_band(height, cam)


def head_to_ground(y_head: float, height: Optional[int] = None,
                   person_h_m: float = PERSON_H_M,
                   cam: Optional[Camera] = None) -> float:
    """Where a detected head stands on the ground plane (invert the projection).

    A head sits ~1.6 m above the feet and that offset grows with depth, so the
    ground row is recovered by bisection on ``y - 1.6 * ppm(y) = y_head``.
    """
    cam = cam or DEFAULT_CAMERA
    height = cam.height if height is None else height
    lo, hi = float(y_head), float(height - 1)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if mid - (person_h_m - HEAD_R_M) * scale_px_per_m(mid, height, cam) < y_head:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def project_to_ground(points: np.ndarray, height: Optional[int] = None,
                      cam: Optional[Camera] = None) -> np.ndarray:
    """Map (x, y_head, r) rows onto (x, y_ground, r) rows."""
    if len(points) == 0:
        return np.zeros((0, 3), np.float32)
    out = np.array(points, np.float32, copy=True)
    out[:, 1] = [head_to_ground(float(y), height, cam=cam) for y in points[:, 1]]
    return out


def density_map(dets: np.ndarray, shape: Tuple[int, int],
                sigma_m: float = 0.35, min_sigma: float = 1.8,
                on_ground: bool = True, cam: Optional[Camera] = None) -> np.ndarray:
    """Splat each detection with a unit-mass Gaussian; the map sums to the count.

    The kernel sits on the person's feet and is a fixed size on the ground
    (``sigma_m`` metres, roughly a shoulder width), so the map is a ground-plane
    density and its shape does not change with depth. Each blob carries mass 1,
    so integrating the map over any region gives the number of people in it.
    """
    h, w = shape
    dens = np.zeros((h, w), np.float32)
    src = project_to_ground(dets, h, cam) if on_ground else dets
    for det in src:
        x, y, r = float(det[0]), float(det[1]), float(det[2])
        sig = max(min_sigma, sigma_m * scale_px_per_m(y, h, cam))
        rad = int(math.ceil(3.0 * sig))
        x0, x1 = max(0, int(x) - rad), min(w, int(x) + rad + 1)
        y0, y1 = max(0, int(y) - rad), min(h, int(y) + rad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig)) / (2 * math.pi * sig * sig)
        dens[y0:y1, x0:x1] += g.astype(np.float32)
    return dens


def density_pm2(density: np.ndarray, height: Optional[int] = None,
                cam: Optional[Camera] = None) -> np.ndarray:
    """Convert people-per-pixel to people-per-square-metre, row by row."""
    cam = cam or DEFAULT_CAMERA
    height = cam.height if height is None else height
    ppm = np.array([scale_px_per_m(y, height, cam) for y in range(density.shape[0])],
                   np.float32)[:, None]
    return density * ppm ** 2


def cell_area_m2(x0: int, x1: int, y0: int, y1: int, height: Optional[int] = None,
                 cam: Optional[Camera] = None) -> float:
    """Ground area of an image cell, integrating the perspective scale per row."""
    cam = cam or DEFAULT_CAMERA
    height = cam.height if height is None else height
    area = 0.0
    for y in range(y0, y1):
        ppm = scale_px_per_m(y + 0.5, height, cam)
        area += ((x1 - x0) / ppm) * (1.0 / ppm)
    return area


def classify_density(density_pm2: float, free_max: float = FREE_MAX_PM2,
                     busy_max: float = BUSY_MAX_PM2) -> str:
    """Map people per square metre onto the free / busy / congested bands."""
    if density_pm2 < free_max:
        return "free"
    if density_pm2 < busy_max:
        return "busy"
    return "congested"


@dataclass
class Cell:
    """One sector of the annotated grid."""

    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    count: float
    area_m2: float
    density_pm2: float
    label: str
    truth_count: float = 0.0


def row_boundaries(top: int, bottom: int, rows: int, height: Optional[int] = None,
                   cam: Optional[Camera] = None) -> List[int]:
    """Split rows so each band covers the same ground depth, not the same pixels.

    Near the camera a pixel row is a few millimetres of walkway; at the horizon it
    is a metre. Equal-pixel bands would give the near cells a 10x smaller area and
    make their density meaningless, so boundaries follow the perspective scale.
    """
    cam = cam or DEFAULT_CAMERA
    height = cam.height if height is None else height
    edges = [top]
    depth = np.cumsum([1.0 / scale_px_per_m(y + 0.5, height, cam) for y in range(top, bottom)])
    total = float(depth[-1]) if len(depth) else 0.0
    for r in range(1, rows):
        idx = int(np.searchsorted(depth, total * r / rows))
        edges.append(min(bottom, top + idx + 1))
    edges.append(bottom)
    return edges


def grid_table(density: np.ndarray, rows: int = 3, cols: int = 6,
               free_max: float = FREE_MAX_PM2, busy_max: float = BUSY_MAX_PM2,
               truth_points: Optional[np.ndarray] = None,
               cam: Optional[Camera] = None) -> List[Cell]:
    """Split the analysis region into cells and measure each one in people/m^2."""
    h, w = density.shape
    top, bottom = analysis_region(h, cam)
    edges = row_boundaries(top, bottom, rows, h, cam)
    cells: List[Cell] = []
    for r in range(rows):
        y0, y1 = edges[r], edges[r + 1]
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = int(round((c + 1) * w / cols))
            count = float(density[y0:y1, x0:x1].sum())
            area = cell_area_m2(x0, x1, y0, y1, h, cam)
            d = count / area if area > 0 else 0.0
            cells.append(Cell(r, c, x0, y0, x1, y1, count, area, d,
                              classify_density(d, free_max, busy_max)))
    if truth_points is not None and len(truth_points):
        for cell in cells:
            inside = ((truth_points[:, 0] >= cell.x0) & (truth_points[:, 0] < cell.x1) &
                      (truth_points[:, 1] >= cell.y0) & (truth_points[:, 1] < cell.y1))
            cell.truth_count = float(inside.sum())
    return cells


def cells_to_rows(cells: Sequence[Cell]) -> List[Dict[str, object]]:
    return [asdict(c) for c in cells]


def write_cells_csv(cells: Sequence[Cell], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(cells[0]).keys()))
        writer.writeheader()
        for cell in cells:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in asdict(cell).items()})


def class_counts(cells: Sequence[Cell]) -> Dict[str, int]:
    out = {"free": 0, "busy": 0, "congested": 0}
    for cell in cells:
        out[cell.label] += 1
    return out


# ---------------------------------------------------------------------------
# Evaluation against ground truth
# ---------------------------------------------------------------------------
def match_detections(dets: np.ndarray, truth: np.ndarray,
                     tol_factor: float = 1.4) -> Dict[str, float]:
    """Greedy-free nearest matching inside a radius-scaled tolerance."""
    n_t, n_d = len(truth), len(dets)
    if n_t == 0 or n_d == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "loc_err_px": float("nan"), "tp": 0, "fp": n_d, "fn": n_t}
    dist = np.hypot(truth[:, 0][:, None] - dets[:, 0][None, :],
                    truth[:, 1][:, None] - dets[:, 1][None, :])
    tol = tol_factor * np.maximum(truth[:, 2][:, None], dets[:, 2][None, :])
    inside = dist < tol
    hit_t = inside.any(1)
    hit_d = inside.any(0)
    tp = int(hit_d.sum())
    precision = tp / n_d
    recall = float(hit_t.mean())
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    loc = float(dist[inside].mean()) if inside.any() else float("nan")
    return {"precision": precision, "recall": recall, "f1": f1, "loc_err_px": loc,
            "tp": tp, "fp": n_d - tp, "fn": int((~hit_t).sum())}


def label_accuracy(cells: Sequence[Cell]) -> float:
    """Share of cells whose predicted free/busy/congested label is correct."""
    scored = [c for c in cells if c.area_m2 > 0]
    if not scored:
        return float("nan")
    right = sum(1 for c in scored
                if c.label == classify_density(c.truth_count / c.area_m2))
    return right / len(scored)


def analyse_frame(scene: Scene, method: str = "hog",
                  model: Optional[Tuple[np.ndarray, float]] = None,
                  rows: int = 3, cols: int = 6,
                  free_max: float = FREE_MAX_PM2, busy_max: float = BUSY_MAX_PM2,
                  cam: Optional[Camera] = None
                  ) -> Dict[str, object]:
    """Full pipeline on one frame: detect, splat, table, score."""
    dets = detect_heads(scene.image, method=method, model=model)
    dens = density_map(dets, scene.image.shape[:2], cam=cam)
    truth_ground = project_to_ground(scene.truth_points, scene.image.shape[0], cam)
    cells = grid_table(dens, rows, cols, free_max, busy_max, truth_ground, cam)
    truth = scene.truth_points
    metrics = match_detections(dets, truth)
    h, _ = scene.image.shape[:2]
    top, bottom = analysis_region(h)
    band_area = cell_area_m2(0, scene.image.shape[1], top, bottom, h, cam)
    detected = len(dets)
    return {
        "dets": dets, "density": dens, "cells": cells,
        "truth": truth, "metrics": metrics,
        "truth_count": scene.n_people, "visible_count": scene.n_visible,
        "detected": detected,
        "count_error_pct": 100.0 * (detected - scene.n_visible) / max(scene.n_visible, 1),
        "est_pm2": detected / band_area if band_area else 0.0,
        "true_pm2": scene.n_visible / band_area if band_area else 0.0,
        "label_acc": label_accuracy(cells),
        "band_area_m2": band_area,
    }


# ---------------------------------------------------------------------------
# Operator view: heat map, grid, legend
# ---------------------------------------------------------------------------
CLASS_COLORS = {"free": (110, 200, 90), "busy": (60, 190, 250), "congested": (70, 70, 245)}


def render_density_panel(density: np.ndarray, cells: Sequence[Cell],
                         heat_max: float = 4.0,
                         cam: Optional[Camera] = None) -> np.ndarray:
    """The density map on its own: dark background, heat colours, grid."""
    scaled = np.clip(density_pm2(density, cam=cam) / heat_max, 0.0, 1.0)
    heat = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat[density <= 1e-6] = (18, 18, 22)
    for cell in cells:
        cv2.rectangle(heat, (cell.x0, cell.y0), (cell.x1 - 1, cell.y1 - 1), (90, 90, 96), 1)
    return heat


def annotate_frame(img: np.ndarray, dets: np.ndarray, density: np.ndarray,
                   cells: Sequence[Cell], heat_max: float = 4.0,
                   free_max: float = FREE_MAX_PM2, busy_max: float = BUSY_MAX_PM2,
                   alpha: float = 0.45, cam: Optional[Camera] = None) -> np.ndarray:
    """Blend the heat map over the frame and label every sector for an operator."""
    out = img.astype(np.float32)
    scaled = np.clip(density_pm2(density, cam=cam) / heat_max, 0.0, 1.0)
    heat = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
    mask = density > 1e-6
    out[mask] = (1 - alpha) * out[mask] + alpha * heat[mask]
    out = np.clip(out, 0, 255).astype(np.uint8)

    for det in dets:
        cv2.circle(out, (int(det[0]), int(det[1])), max(2, int(round(det[2]))),
                   (255, 240, 120), 1, cv2.LINE_AA)

    for cell in cells:
        cv2.rectangle(out, (cell.x0, cell.y0), (cell.x1 - 1, cell.y1 - 1), (250, 250, 250), 1)
        col = CLASS_COLORS[cell.label]
        txt = f"{cell.density_pm2:.1f}/m2 {cell.label}"
        ty = cell.y0 + 15
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.rectangle(out, (cell.x0 + 2, ty - th - 3), (cell.x0 + tw + 8, ty + 3), (25, 26, 30), -1)
        cv2.putText(out, txt, (cell.x0 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    counts = class_counts(cells)
    panel = out.copy()
    cv2.rectangle(panel, (8, 8), (300, 96), (28, 30, 34), -1)
    out = cv2.addWeighted(panel, 0.78, out, 0.22, 0)
    cv2.rectangle(out, (8, 8), (300, 96), (200, 200, 200), 1)
    cv2.putText(out, f"detected {len(dets)} heads", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    y = 46
    for name in ("free", "busy", "congested"):
        cv2.rectangle(out, (16, y - 9), (28, y + 1), CLASS_COLORS[name], -1)
        thr = {"free": f"< {free_max:.2f} p/m2", "busy": f"{free_max:.2f}-{busy_max:.2f}",
               "congested": f"> {busy_max:.2f}"}[name]
        cv2.putText(out, f"{name:9s} {counts[name]:2d} cells   {thr}", (34, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        y += 18
    return out


# ---------------------------------------------------------------------------
# Experiments: training, calibration, sweep
# ---------------------------------------------------------------------------
def build_training_set(seeds: Sequence[int] = (100, 101, 102, 103, 104),
                       levels: Sequence[int] = (15, 40, 70, 100, 140)
                       ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Normalised training frames and their head positions."""
    images: List[np.ndarray] = []
    heads: List[np.ndarray] = []
    for seed, level in zip(seeds, levels):
        scene = make_crowd_scene(level, seed=seed)
        images.append(normalize_illumination(to_gray(scene.image)))
        heads.append(scene.truth_points)
    return images, heads


def train_model(out_path: str = MODEL_PATH, seeds: Sequence[int] = (100, 101, 102, 103, 104),
                levels: Sequence[int] = (15, 40, 70, 100, 140), n_neg: int = 6000,
                hard_rounds: int = 1, epochs: int = 30, seed: int = 0) -> np.ndarray:
    """Train the HOG head model on synthetic crops and save it."""
    rng = np.random.default_rng(seed)
    images, heads = build_training_set(seeds, levels)
    w = train_hog_detector(images, heads, rng, n_neg=n_neg,
                           hard_rounds=hard_rounds, epochs=epochs)
    save_model(w, out_path, thresh=HOG_THRESH, n_train=len(images))
    return w


def calibrate_threshold(method: str = "hog", seeds: Sequence[int] = (200, 201, 202, 203, 204),
                        levels: Sequence[int] = (15, 40, 70, 100, 140),
                        thresholds: Optional[Sequence[float]] = None,
                        model: Optional[Tuple[np.ndarray, float]] = None) -> List[Dict[str, float]]:
    """F1 of the detector against its score threshold, on held-out calibration scenes."""
    if thresholds is None:
        thresholds = ((1.0, 1.5, 2.0, 2.5, 3.0, 3.5) if method == "hog"
                      else (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45))
    frames = []
    for seed, level in zip(seeds, levels):
        scene = make_crowd_scene(level, seed=seed)
        frames.append((normalize_illumination(to_gray(scene.image)), scene.truth_points))
    if model is None and method == "hog":
        model = load_model()
    rows = []
    for thr in thresholds:
        tp = fp = fn = 0
        for norm, truth in frames:
            if method == "hog":
                dets = detect_heads_hog(norm, model[0], thresh=float(thr))
            else:
                dets = detect_heads_log(norm, thresh=float(thr))
            m = match_detections(dets, truth)
            tp += m["tp"]
            fp += m["fp"]
            fn += m["fn"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        rows.append({"threshold": float(thr), "precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / max(prec + rec, 1e-9)})
    return rows


def run_sweep(levels: Sequence[int] = (12, 40, 80, 120, 180, 240),
              seeds: int = 3, detectors: Sequence[str] = ("hog", "log"),
              rows: int = 3, cols: int = 6,
              model: Optional[Tuple[np.ndarray, float]] = None) -> List[Dict[str, object]]:
    """Count every crowd level and record the measured error."""
    out: List[Dict[str, object]] = []
    for method in detectors:
        for level in levels:
            for s in range(seeds):
                seed = 300 + 17 * s + int(level)
                scene = make_crowd_scene(int(level), seed=seed)
                res = analyse_frame(scene, method=method, model=model, rows=rows, cols=cols)
                counts = class_counts(res["cells"])
                m = res["metrics"]
                out.append({
                    "detector": method, "level": int(level), "seed": seed,
                    "truth": res["truth_count"], "visible": res["visible_count"],
                    "detected": res["detected"],
                    "count_error_pct": round(res["count_error_pct"], 2),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1": round(m["f1"], 4),
                    "loc_err_px": round(m["loc_err_px"], 3),
                    "true_pm2": round(res["true_pm2"], 3),
                    "est_pm2": round(res["est_pm2"], 3),
                    "cells_free": counts["free"], "cells_busy": counts["busy"],
                    "cells_congested": counts["congested"],
                    "label_acc": round(res["label_acc"], 4),
                })
    return out


def write_sweep_csv(rows: Sequence[Dict[str, object]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_sweep_csv(path: str) -> List[Dict[str, object]]:
    with open(path, newline="", encoding="utf-8") as fh:
        out = []
        for row in csv.DictReader(fh):
            out.append({k: (float(v) if k not in ("detector",) else v) for k, v in row.items()})
    return out


def aggregate_sweep(rows: Sequence[Dict[str, object]]) -> List[Dict[str, float]]:
    """Mean of each metric per (detector, level)."""
    keys = ["detected", "count_error_pct", "precision", "recall", "f1", "label_acc"]
    groups: Dict[Tuple[str, int], List[Dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["detector"]), int(row["level"])), []).append(row)
    agg = []
    for (det, level), group in sorted(groups.items()):
        item: Dict[str, float] = {"detector": det, "level": level,
                                  "truth": float(np.mean([g["visible"] for g in group]))}
        for k in keys:
            item[k] = float(np.mean([float(g[k]) for g in group]))
        agg.append(item)
    return agg


def format_sweep_table(agg: Sequence[Dict[str, float]]) -> str:
    lines = ["detector  people  detected  count err%   precision  recall    f1     label acc"]
    for item in agg:
        lines.append(f"{item['detector']:8s}  {item['truth']:6.1f}  {item['detected']:8.1f}  "
                     f"{item['count_error_pct']:+9.2f}  {item['precision']:9.3f}  "
                     f"{item['recall']:6.3f}  {item['f1']:5.3f}  {item['label_acc']:8.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# A real photograph: no ground truth, so no precision or recall
# ---------------------------------------------------------------------------
def analyse_real(image: np.ndarray, cam: Camera, method: str = "hog",
                 model: Optional[Tuple[np.ndarray, float]] = None,
                 rows: int = 3, cols: int = 6,
                 free_max: float = FREE_MAX_PM2, busy_max: float = BUSY_MAX_PM2,
                 other: Optional[str] = None) -> Dict[str, object]:
    """Run the pipeline on a real frame where nobody counted the people.

    With no annotation there is no precision, no recall and no count error: the
    honest output is the detection count, the density map, the per-sector table,
    and - when a second detector is available - how far the two detectors
    disagree sector by sector, which is the only confidence signal available.
    """
    dets = detect_heads(image, method=method, model=model)
    dens = density_map(dets, image.shape[:2], cam=cam)
    cells = grid_table(dens, rows, cols, free_max, busy_max, None, cam)
    h = image.shape[0]
    top, bottom = analysis_region(h, cam)
    band_area = cell_area_m2(0, image.shape[1], top, bottom, h, cam)
    out: Dict[str, object] = {
        "dets": dets, "density": dens, "cells": cells,
        "detected": len(dets),
        "est_pm2": len(dets) / band_area if band_area else 0.0,
        "band_area_m2": band_area,
        "camera": cam,
        "method": method,
    }
    if other is not None:
        other_dets = detect_heads(image, method=other, model=model)
        other_cells = grid_table(density_map(other_dets, image.shape[:2], cam=cam),
                                 rows, cols, free_max, busy_max, None, cam)
        agreement = []
        for a, b in zip(cells, other_cells):
            agreement.append({
                "row": a.row, "col": a.col,
                "count_hog": round(a.count, 2), "count_other": round(b.count, 2),
                "label_agree": a.label == b.label,
                "count_ratio": round((a.count + 0.5) / (b.count + 0.5), 3),
            })
        out["other_detected"] = len(other_dets)
        out["other_method"] = other
        out["agreement"] = agreement
        out["label_agreement"] = round(float(np.mean([x["label_agree"] for x in agreement])), 3)
    return out


# ---------------------------------------------------------------------------
# Texture path: what to do when the head detector does not transfer
# ---------------------------------------------------------------------------
def normalized_grey(image: np.ndarray) -> np.ndarray:
    """Illumination-normalised 8-bit grey, computed once per image.

    Illumination normalisation matters on a night photograph: the arcade lights
    make the upper half of the frame brighter than the floor, and a raw Canny
    threshold would then fire on lighting rather than on people. The normalisation
    runs over the whole image rather than per patch, so a patch's edge density does
    not depend on how the patch happens to be framed.
    """
    grey = to_gray(image)
    # OpenCV picks a Gaussian kernel from sigma alone; on a patch-sized image that
    # kernel can be larger than the image and corrupt memory, so cap it here.
    sigma = min(24.0, max(1.0, (min(grey.shape[:2]) - 1) / 10.0))
    norm = normalize_illumination(grey, sigma)
    return np.clip(norm / max(float(norm.max()), 1e-6) * 255.0, 0, 255).astype(np.uint8)


def patch_edge_density(image: np.ndarray, box: Sequence[int],
                       low: int = 50, high: int = 140,
                       grey: Optional[np.ndarray] = None) -> float:
    """Canny edge fraction inside a patch of the illumination-normalised image."""
    x, y, w, h = (int(v) for v in box)
    if grey is None:
        grey = normalized_grey(image)
    crop = grey[y:y + h, x:x + w]
    edges = cv2.Canny(cv2.GaussianBlur(crop, (3, 3), 0), low, high)
    return float((edges > 0).mean())


def patch_area_m2(box: Sequence[int], cam: Camera) -> float:
    """Ground area a patch covers, from the perspective scale of its rows."""
    x, y, w, h = (int(v) for v in box)
    return cell_area_m2(x, x + w, y, y + h, cam.height, cam)


def calibrate_texture(image: np.ndarray, cam: Camera, table: dict) -> Dict[str, object]:
    """Fit people/m^2 = a * edge_density + b on hand-counted patches.

    The perspective normalisation is what makes the two sides comparable: the
    patch's pixel edge density is a per-pixel quantity, and dividing the hand
    count by the patch's *ground* area puts the target in people per square
    metre, so a patch in the near field and a patch further back can enter the
    same fit. A least-squares line is used because four points do not support
    anything richer, and the residuals are reported rather than hidden.
    """
    grey = normalized_grey(image)
    rows = []
    for patch in table["patches"]:
        box = patch["box"]
        area = patch_area_m2(box, cam)
        density = float(patch["count"]) / area if area > 0 else 0.0
        rows.append({"name": patch["name"], "box": list(box), "count": int(patch["count"]),
                     "area_m2": round(area, 3), "pm2": round(density, 4),
                     "edge_density": round(patch_edge_density(image, box, grey=grey), 4)})
    x = np.array([r["edge_density"] for r in rows], np.float64)
    y = np.array([r["pm2"] for r in rows], np.float64)
    a, b = np.polyfit(x, y, 1)
    pred = a * x + b
    resid = y - pred
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"a": float(a), "b": float(b), "rows": rows,
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "max_abs_residual_pm2": float(np.abs(resid).max()),
            "note": table.get("note", "")}


def texture_cells(image: np.ndarray, cam: Camera, fit: Dict[str, object],
                  rows: int = 3, cols: int = 6,
                  free_max: float = FREE_MAX_PM2, busy_max: float = BUSY_MAX_PM2
                  ) -> List[Cell]:
    """Sector table from texture instead of from detected heads.

    Each cell's edge density is mapped to people per square metre through the
    fitted line, then multiplied by the cell's ground area to give the count the
    rest of the pipeline expects, so the table, the CSV and the labels are the
    same objects the head-detector path produces.
    """
    h, w = image.shape[:2]
    top, bottom = analysis_region(h, cam)
    edges_y = row_boundaries(top, bottom, rows, h, cam)
    grey = normalized_grey(image)
    cells: List[Cell] = []
    for r in range(rows):
        y0, y1 = edges_y[r], edges_y[r + 1]
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = int(round((c + 1) * w / cols))
            e = patch_edge_density(image, (x0, y0, x1 - x0, y1 - y0), grey=grey)
            pm2 = max(0.0, float(fit["a"]) * e + float(fit["b"]))
            area = cell_area_m2(x0, x1, y0, y1, h, cam)
            cells.append(Cell(r, c, x0, y0, x1, y1, pm2 * area, area, pm2,
                              classify_density(pm2, free_max, busy_max)))
    return cells


def save_texture_figure(image: np.ndarray, cells: Sequence[Cell], fit: Dict[str, object],
                        cam: Camera, out_png: str, detected: int) -> None:
    """The texture path as an operator view: sector labels over the photograph."""
    out = image.copy()
    for cell in cells:
        colour = CLASS_COLORS[cell.label]
        cv2.rectangle(out, (cell.x0, cell.y0), (cell.x1 - 1, cell.y1 - 1), colour, 2)
        txt = f"{cell.density_pm2:.1f} p/m2 {cell.label}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(out, (cell.x0 + 3, cell.y0 + 4), (cell.x0 + tw + 10, cell.y0 + th + 8),
                      (25, 26, 30), -1)
        cv2.putText(out, txt, (cell.x0 + 6, cell.y0 + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)
    counts = class_counts(cells)
    caption = (f"texture path: {counts['free']} free / {counts['busy']} busy / "
               f"{counts['congested']} congested sectors, fitted on 4 hand-counted patches "
               f"(R2 {fit['r2']:.2f}); head detector found {detected}")
    band = np.full((34, out.shape[1], 3), 22, np.uint8)
    mask = np.zeros(band.shape[:2], np.uint8)
    cv2.putText(mask, caption, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1, cv2.LINE_AA)
    band[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = (0, 0, 0)
    band[mask > 0] = (255, 255, 255)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    cv2.imwrite(out_png, np.vstack([band, out]))


def save_real_figure(image: np.ndarray, res: Dict[str, object], out_png: str) -> None:
    """One figure for a real frame: the annotated frame and the density panel."""
    cam = res["camera"]
    annotated = annotate_frame(image, res["dets"], res["density"], res["cells"], cam=cam)
    heat = render_density_panel(res["density"], res["cells"], cam=cam)
    heat = cv2.resize(heat, (annotated.shape[1], annotated.shape[0]))
    strip = np.hstack([annotated, heat])
    caption = (f"real photograph: {res['detected']} heads detected ({res['method']}), "
               f"{res['est_pm2']:.2f} p/m2 over {res['band_area_m2']:.0f} m2 - no ground truth")
    band = np.full((34, strip.shape[1], 3), 22, np.uint8)
    mask = np.zeros(band.shape[:2], np.uint8)
    cv2.putText(mask, caption, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
    band[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = (0, 0, 0)
    band[mask > 0] = (255, 255, 255)
    out = np.vstack([band, strip])
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    cv2.imwrite(out_png, out)


def cmd_real(args: argparse.Namespace) -> None:
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read {args.image}")
    h, w = image.shape[:2]
    cam = Camera.from_json(args.camera).scaled(w, h) if args.camera else DEFAULT_CAMERA
    res = analyse_real(image, cam, method=args.detector, rows=args.rows, cols=args.cols,
                       other=args.compare)
    print(f"camera      {cam.name}: horizon {cam.horizon_frac:.2f} of height, "
          f"{cam.ppm_far:.1f}-{cam.ppm_near:.1f} px/m")
    print(f"detected    {res['detected']} heads ({args.detector})")
    if "other_detected" in res:
        print(f"            {res['other_detected']} heads ({res['other_method']}), "
              f"sector labels agree on {100 * res['label_agreement']:.0f}% of sectors")
    print(f"density     {res['est_pm2']:.2f} p/m2 over {res['band_area_m2']:.1f} m2 of walkway")
    print("no ground truth for this photograph: the count is a detection count, not a "
          "measured crowd size")
    print("")
    print("per-sector table")
    print(" row col   heads  area m2  p/m2   class")
    for c in res["cells"]:
        print(f"  {c.row}   {c.col}   {c.count:5.2f}  {c.area_m2:6.2f}  {c.density_pm2:5.2f}  "
              f"{c.label}")
    os.makedirs(args.outdir, exist_ok=True)
    write_cells_csv(res["cells"], os.path.join(args.outdir, "sectors.csv"))
    payload = {
        "image": args.image,
        "camera": {"name": cam.name, "horizon_frac": cam.horizon_frac,
                   "ppm_near": cam.ppm_near, "ppm_far": cam.ppm_far,
                   "ppm_gamma": cam.ppm_gamma, "band_top_frac": cam.band_top_frac},
        "detector": args.detector,
        "detected": res["detected"],
        "est_pm2": round(float(res["est_pm2"]), 4),
        "band_area_m2": round(float(res["band_area_m2"]), 3),
        "ground_truth": "none for this photograph",
        "sectors": cells_to_rows(res["cells"]),
    }
    if "agreement" in res:
        payload["other_detector"] = res["other_method"]
        payload["other_detected"] = res["other_detected"]
        payload["sector_label_agreement"] = res["label_agreement"]
        payload["agreement"] = res["agreement"]
    with open(os.path.join(args.outdir, "real_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    save_real_figure(image, res, os.path.join(args.outdir, "real_crowd.jpg"))

    # ---- texture path -----------------------------------------------------
    calib_path = args.calibration or os.path.join(os.path.dirname(os.path.abspath(args.image)),
                                                  "texture_calibration.json")
    if os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as fh:
            table = json.load(fh)
        fit = calibrate_texture(image, cam, table)
        tcells = texture_cells(image, cam, fit, rows=args.rows, cols=args.cols)
        tcounts = class_counts(tcells)
        t_people = sum(c.count for c in tcells)
        t_area = sum(c.area_m2 for c in tcells)
        print("")
        print("texture path (perspective-normalised, calibrated on hand-counted patches)")
        print("  patch  hand count  area m2   p/m2   edge density")
        for r in fit["rows"]:
            print(f"    {r['name']}      {r['count']:4d}      {r['area_m2']:6.2f}  "
                  f"{r['pm2']:5.2f}   {r['edge_density']:.4f}")
        print(f"  fit: p/m2 = {fit['a']:.3f} * edge_density + {fit['b']:.3f}   "
              f"R2 {fit['r2']:.2f}, max residual {fit['max_abs_residual_pm2']:.2f} p/m2")
        print(f"  estimated {t_people:.0f} people over {t_area:.0f} m2 = "
              f"{t_people / t_area:.2f} p/m2 mean")
        print(f"  sectors: {tcounts['free']} free / {tcounts['busy']} busy / "
              f"{tcounts['congested']} congested (head detector: "
              f"{class_counts(res['cells'])['free']} / "
              f"{class_counts(res['cells'])['busy']} / "
              f"{class_counts(res['cells'])['congested']})")
        print("  these densities are estimates from a hand-counted calibration, not ground truth")
        print("  per-sector texture table")
        print("   row col   people  area m2  p/m2   class")
        for c in tcells:
            print(f"    {c.row}   {c.col}   {c.count:6.2f}  {c.area_m2:6.2f}  "
                  f"{c.density_pm2:5.2f}  {c.label}")
        write_cells_csv(tcells, os.path.join(args.outdir, "texture_sectors.csv"))
        save_texture_figure(image, tcells, fit, cam,
                            os.path.join(args.outdir, "real_texture.jpg"), res["detected"])
        payload["texture"] = {
            "calibration": calib_path,
            "fit": {"a": fit["a"], "b": fit["b"], "r2": fit["r2"],
                    "max_abs_residual_pm2": fit["max_abs_residual_pm2"]},
            "patches": fit["rows"],
            "estimated_people": round(t_people, 1),
            "est_pm2": round(t_people / t_area, 4) if t_area else 0.0,
            "sectors": cells_to_rows(tcells),
            "class_counts": tcounts,
            "caveat": ("densities are estimates from a hand-counted calibration, "
                       "not ground truth"),
        }
        with open(os.path.join(args.outdir, "real_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nwrote {args.outdir}/sectors.csv, texture_sectors.csv, real_summary.json, "
              f"real_crowd.jpg and real_texture.jpg")
    else:
        print(f"\nwrote {args.outdir}/sectors.csv, real_summary.json and real_crowd.jpg")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _caption(canvas: np.ndarray, x: int, y: int, text: str, scale: float = 0.55) -> None:
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 34), 1, cv2.LINE_AA)


def make_pipeline_figure(people: int = 90, seed: int = 7, method: str = "hog",
                         out_png: str = "docs/pipeline.png",
                         outdir: str = "outputs/demo") -> Dict[str, object]:
    """Run the pipeline once and compose input -> density -> result side by side."""
    scene = make_crowd_scene(people, seed=seed)
    res = analyse_frame(scene, method=method)
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)

    input_panel = scene.image.copy()
    dens_panel = render_density_panel(res["density"], res["cells"])
    result_panel = annotate_frame(scene.image, res["dets"], res["density"], res["cells"])

    cv2.imwrite(os.path.join(outdir, "input.png"), input_panel)
    cv2.imwrite(os.path.join(outdir, "density.png"), dens_panel)
    cv2.imwrite(os.path.join(outdir, "annotated.png"), result_panel)
    write_cells_csv(res["cells"], os.path.join(outdir, "cells.csv"))

    h, w = input_panel.shape[:2]
    pad, cap = 16, 40
    canvas = np.full((h + cap + 2 * pad + 34, 3 * w + 4 * pad, 3), 255, np.uint8)
    caps = [f"1. Input frame - synthetic crowd, {scene.n_people} people drawn",
            "2. Density map - Gaussian splat of head detections (people/m2)",
            f"3. Per-cell classes - {class_counts(res['cells'])['congested']} congested sectors"]
    for i, panel in enumerate((input_panel, dens_panel, result_panel)):
        x = pad + i * (w + pad)
        canvas[pad + cap:pad + cap + h, x:x + w] = panel
        _caption(canvas, x + 2, pad + cap - 12, caps[i])
        cv2.rectangle(canvas, (x, pad + cap), (x + w - 1, pad + cap + h - 1), (205, 205, 210), 1)
    footer = (f"Loay Abdelgayed - ID 220469 | CSE381 Computer Vision capstone, Project 17 | "
              f"detector={method} | detected {res['detected']} of {scene.n_visible} visible "
              f"({res['count_error_pct']:+.1f}%)")
    _caption(canvas, pad + 2, canvas.shape[0] - 14, footer, 0.5)
    cv2.imwrite(out_png, canvas)
    return res


def make_sweep_figure(csv_path: str = "outputs/sweep.csv",
                      out_png: str = "docs/sweep.png") -> None:
    """Estimated vs true count, and count error per crowd level, from the CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_sweep_csv(csv_path)
    agg = aggregate_sweep(rows)
    detectors = sorted({r["detector"] for r in rows})
    styles = {"hog": dict(color="#1f77b4", marker="o", label="HOG + linear SVM"),
              "log": dict(color="#d62728", marker="s", label="LoG blobs (no training)")}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    ax = axes[0]
    top = max(r["truth"] for r in agg) * 1.15
    ax.plot([0, top], [0, top], "--", color="#999999", lw=1, label="perfect estimate")
    for det in detectors:
        pts = [a for a in agg if a["detector"] == det]
        ax.plot([p["truth"] for p in pts], [p["detected"] for p in pts],
                lw=1.8, ms=5, **{k: v for k, v in styles.get(det, {}).items() if k != "label"},
                label=styles.get(det, {}).get("label", det))
    ax.set_xlabel("people in the frame (ground truth)")
    ax.set_ylabel("people detected")
    ax.set_title("Count estimate vs ground truth", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for det in detectors:
        pts = [a for a in agg if a["detector"] == det]
        ax.plot([p["truth"] for p in pts], [p["count_error_pct"] for p in pts],
                lw=1.8, ms=5, **{k: v for k, v in styles.get(det, {}).items() if k != "label"},
                label=styles.get(det, {}).get("label", det))
    ax.axhline(0, color="#555555", lw=1, ls="--")
    ax.set_xlabel("people in the frame (ground truth)")
    ax.set_ylabel("count error (%)")
    ax.set_title("Signed count error per crowd level", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Crowd density estimator - synthetic Hajj/Umrah walkway, 3 scenes per level",
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> None:
    w = train_model(args.out, n_neg=args.negatives, hard_rounds=args.hard_rounds,
                    epochs=args.epochs, seed=args.seed)
    print(f"saved {w.size}-weight head model to {args.out}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    rows = calibrate_threshold(args.detector)
    print(f"threshold calibration ({args.detector}) on held-out scenes")
    for row in rows:
        print(f"  thr {row['threshold']:4.2f}  precision {row['precision']:.3f}  "
              f"recall {row['recall']:.3f}  f1 {row['f1']:.3f}")
    best = max(rows, key=lambda r: r["f1"])
    print(f"  best threshold {best['threshold']:.2f} (f1 {best['f1']:.3f})")


def cmd_demo(args: argparse.Namespace) -> None:
    res = make_pipeline_figure(args.people, args.seed, args.detector,
                               out_png=os.path.join(args.outdir, "pipeline.png"),
                               outdir=args.outdir)
    cells = res["cells"]
    counts = class_counts(cells)
    print(f"scene: {args.people} people drawn, {res['visible_count']} visible")
    print(f"detected {res['detected']} heads -> count error {res['count_error_pct']:+.2f}%")
    m = res["metrics"]
    print(f"precision {m['precision']:.3f}  recall {m['recall']:.3f}  f1 {m['f1']:.3f}  "
          f"localisation {m['loc_err_px']:.2f} px")
    print(f"density: true {res['true_pm2']:.2f} p/m2, estimated {res['est_pm2']:.2f} p/m2 "
          f"over {res['band_area_m2']:.1f} m2")
    print(f"sectors: free {counts['free']}, busy {counts['busy']}, congested {counts['congested']}"
          f"  (label accuracy {res['label_acc']:.3f})")
    print("")
    print("per-sector table")
    print(" row col   heads  area m2  p/m2   class       truth")
    for c in cells:
        print(f"  {c.row}   {c.col}   {c.count:5.2f}  {c.area_m2:6.2f}  {c.density_pm2:5.2f}  "
              f"{c.label:10s}  {c.truth_count:5.0f}")


def cmd_sweep(args: argparse.Namespace) -> None:
    levels = [int(v) for v in args.levels.split(",")]
    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    rows = run_sweep(levels, args.seeds, detectors, args.rows, args.cols)
    write_sweep_csv(rows, args.out)
    print(format_sweep_table(aggregate_sweep(rows)))
    print(f"\nwrote {len(rows)} rows to {args.out}")


def cmd_report(args: argparse.Namespace) -> None:
    rows = read_sweep_csv(args.csv)
    print(format_sweep_table(aggregate_sweep(rows)))


def cmd_figures(args: argparse.Namespace) -> None:
    res = make_pipeline_figure(args.people, args.seed, args.detector,
                               out_png=os.path.join(args.outdir, "pipeline.png"))
    make_sweep_figure(args.csv, os.path.join(args.outdir, "sweep.png"))
    print(f"pipeline.png from a real run ({res['detected']} detected of {res['visible_count']})")
    print(f"wrote {os.path.join(args.outdir, 'pipeline.png')} and {os.path.join(args.outdir, 'sweep.png')}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the HOG head model on synthetic crops")
    t.add_argument("--out", default=MODEL_PATH)
    t.add_argument("--negatives", type=int, default=6000)
    t.add_argument("--hard-rounds", type=int, default=1)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=cmd_train)

    c = sub.add_parser("calibrate", help="pick the detector threshold on held-out scenes")
    c.add_argument("--detector", choices=("hog", "log"), default="hog")
    c.set_defaults(func=cmd_calibrate)

    d = sub.add_parser("demo", help="run the pipeline on one scene and print the sector table")
    d.add_argument("--people", type=int, default=90)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--detector", choices=("hog", "log"), default="hog")
    d.add_argument("--outdir", default="outputs/demo")
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("sweep", help="measure count error across crowd levels")
    s.add_argument("--levels", default="12,40,80,120,180,240")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--detectors", default="hog,log")
    s.add_argument("--rows", type=int, default=3)
    s.add_argument("--cols", type=int, default=6)
    s.add_argument("--out", default="outputs/sweep.csv")
    s.set_defaults(func=cmd_sweep)

    r = sub.add_parser("report", help="re-print a sweep table from CSV")
    r.add_argument("--csv", default="outputs/sweep.csv")
    r.set_defaults(func=cmd_report)

    rl = sub.add_parser("real", help="run on a real photograph with a calibrated camera")
    rl.add_argument("--image", default="data/real/tawaf_night.jpg")
    rl.add_argument("--camera", default="data/real/tawaf_night_camera.json")
    rl.add_argument("--detector", choices=("hog", "log"), default="hog")
    rl.add_argument("--compare", choices=("hog", "log"), default="log",
                    help="second detector for the sector agreement column")
    rl.add_argument("--rows", type=int, default=3)
    rl.add_argument("--cols", type=int, default=6)
    rl.add_argument("--outdir", default="outputs/real")
    rl.add_argument("--calibration", default=None,
                        help="texture calibration JSON (default: next to the image)")
    rl.set_defaults(func=cmd_real)

    f = sub.add_parser("figures", help="build docs/pipeline.png and docs/sweep.png")
    f.add_argument("--csv", default="outputs/sweep.csv")
    f.add_argument("--outdir", default="docs")
    f.add_argument("--people", type=int, default=90)
    f.add_argument("--seed", type=int, default=7)
    f.add_argument("--detector", choices=("hog", "log"), default="hog")
    f.set_defaults(func=cmd_figures)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
