"""WE LIVE - one-file version.

Paste this whole file as app.py.
Also needs: requirements.txt,
packages.txt, .streamlit/config.toml
"""
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid

import av
import cv2
import imageio.v2 as iio
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from streamlit_webrtc import WebRtcMode, webrtc_streamer

st.set_page_config(
    page_title="WE LIVE",
    page_icon="🕶️",
    layout="wide",
)

# ==============================
# THEME
# ==============================

FONT_URL = (
    "https://fonts.googleapis.com/css2"
    "?family=Anton&display=swap"
)

CSS = """
<style>
@import url('FONT_URL');

.stApp {
  background-color: #000000;
  background-image:
    repeating-linear-gradient(
      0deg,
      rgba(255,255,255,0.03) 0px,
      rgba(255,255,255,0.03) 1px,
      transparent 1px,
      transparent 3px
    );
}

h1, h2, h3, h4 {
  font-family: 'Anton', Impact, sans-serif;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #ffffff;
}

.wl-sign {
  background: #ffffff;
  color: #000000;
  padding: 14px 18px;
  margin: 4px 0 18px 0;
  border: 4px solid #ffffff;
  outline: 3px solid #000000;
  outline-offset: -9px;
}

.wl-sign .big {
  font-family: 'Anton', Impact, sans-serif;
  font-size: 2.6rem;
  line-height: 1.0;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.wl-sign .small {
  font-family: 'Anton', Impact, sans-serif;
  font-size: 1.0rem;
  letter-spacing: 0.25em;
  text-transform: uppercase;
}

.wl-note {
  border-left: 6px solid #ffffff;
  padding: 6px 12px;
  margin: 8px 0;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 0.85rem;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
  background: #ffffff !important;
  color: #000000 !important;
  border: 3px solid #ffffff !important;
  border-radius: 0 !important;
  font-family: 'Anton', Impact, sans-serif;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  min-height: 3rem;
}

.stButton button *,
.stDownloadButton button *,
.stFormSubmitButton button * {
  color: #000000 !important;
  font-family: 'Anton', Impact, sans-serif;
  font-size: 1.05rem;
}

.stButton button:hover,
.stDownloadButton button:hover,
.stFormSubmitButton button:hover {
  background: #000000 !important;
  color: #ffffff !important;
}

.stButton button:hover *,
.stDownloadButton button:hover *,
.stFormSubmitButton button:hover * {
  color: #ffffff !important;
}

.stButton button:disabled,
.stButton button:disabled * {
  background: #333333 !important;
  color: #888888 !important;
  border-color: #333333 !important;
}
</style>
"""


def apply_theme():
    """Call once at the top of each page."""
    css = CSS.replace("FONT_URL", FONT_URL)
    st.markdown(css, unsafe_allow_html=True)


def sign(big, small=""):
    """White sign with black block letters."""
    html = (
        '<div class="wl-sign">'
        f'<div class="big">{big}</div>'
        f'<div class="small">{small}</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def note(text):
    """Short boxed note in caps."""
    html = f'<div class="wl-note">{text}</div>'
    st.markdown(html, unsafe_allow_html=True)


def style_fig(fig):
    """Make a Plotly chart black and white."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font=dict(color="#ffffff"),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    fig.update_traces(
        marker=dict(
            color="#ffffff",
            line=dict(color="#000000", width=1),
        )
    )
    return fig


# ==============================
# MODEL
# ==============================

MODEL_URL = (
    "https://storage.googleapis.com/"
    "mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/"
    "face_landmarker.task"
)
MODEL_PATH = os.path.join(
    tempfile.gettempdir(), "face_landmarker.task"
)


@st.cache_resource
def model_path():
    """Download the model once, then reuse it."""
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(
            MODEL_URL, MODEL_PATH
        )
    return MODEL_PATH


def make_landmarker(path, faces=4):
    """One landmarker per video or live feed.

    VIDEO mode needs timestamps that
    always go up, so never share one
    landmarker between two videos.
    Lower confidences help it catch
    smaller faces across a room.
    """
    base = mpp.BaseOptions(model_asset_path=path)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=int(faces),
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    return vision.FaceLandmarker.create_from_options(
        opts
    )


def boost(bgr):
    """Low-light boost: brighten the shadows."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=2.5, tileGridSize=(8, 8)
    )
    lum = clahe.apply(lum)
    lab = cv2.merge((lum, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def detect_all(landmarker, rgb, ts_ms):
    """Every face in the frame.

    Returns list of (points, blendshapes).
    points: array (478, 2), values 0 to 1.
    blendshapes: dict name -> score.
    """
    rgb = np.ascontiguousarray(rgb)
    img = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb,
    )
    res = landmarker.detect_for_video(
        img, int(ts_ms)
    )
    out = []
    for k, face in enumerate(res.face_landmarks):
        pts = np.array(
            [[p.x, p.y] for p in face],
            dtype=np.float32,
        )
        shapes = {}
        if k < len(res.face_blendshapes):
            for c in res.face_blendshapes[k]:
                shapes[c.category_name] = c.score
        out.append((pts, shapes))
    return out


def make_tile_landmarker(path):
    """Still-image landmarker for zoomed tiles."""
    base = mpp.BaseOptions(model_asset_path=path)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        num_faces=3,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
    )
    return vision.FaceLandmarker.create_from_options(
        opts
    )


def _tile_faces(lm, rgb, grid):
    """Zoom into a grid of overlapping tiles.

    Small faces far away fill more of a
    tile, so the model can find them.
    """
    h, w = rgb.shape[:2]
    tw = int(w / grid * 1.3)
    th = int(h / grid * 1.3)
    out = []
    for r in range(grid):
        for c in range(grid):
            x0 = min(int(c * w / grid), w - tw)
            y0 = min(int(r * h / grid), h - th)
            x0, y0 = max(0, x0), max(0, y0)
            tile = rgb[y0:y0 + th, x0:x0 + tw]
            img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(tile),
            )
            res = lm.detect(img)
            for k, face in enumerate(res.face_landmarks):
                pts = np.array(
                    [[(x0 + p.x * tw) / w,
                      (y0 + p.y * th) / h]
                     for p in face],
                    dtype=np.float32,
                )
                shapes = {}
                if k < len(res.face_blendshapes):
                    for cat in res.face_blendshapes[k]:
                        shapes[cat.category_name] = \
                            cat.score
                out.append((pts, shapes))
    return out


def _same_face(a, b):
    """True if two point sets are one face."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    size = a[:, 0].max() - a[:, 0].min()
    return np.hypot(*(ca - cb)) < max(size * 0.5, 0.02)


def _crop_faces(lm, rgb, box, size=512):
    """Zoom into the area around where a
    face was last seen and look again.

    box: (x0, y0, x1, y1), values 0 to 1.
    """
    h, w = rgb.shape[:2]
    cx = (box[0] + box[2]) / 2 * w
    cy = (box[1] + box[3]) / 2 * h
    side = max((box[2] - box[0]) * w,
               (box[3] - box[1]) * h) * 2.6
    side = int(min(max(side, 96), min(w, h)))
    x0 = int(min(max(cx - side / 2, 0), w - side))
    y0 = int(min(max(cy - side / 2, 0), h - side))
    crop = rgb[y0:y0 + side, x0:x0 + side]
    if crop.size == 0:
        return []
    crop = cv2.resize(crop, (size, size))
    img = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(crop),
    )
    res = lm.detect(img)
    out = []
    for k, face in enumerate(res.face_landmarks):
        pts = np.array(
            [[(x0 + p.x * side) / w,
              (y0 + p.y * side) / h]
             for p in face],
            dtype=np.float32,
        )
        shapes = {}
        if k < len(res.face_blendshapes):
            for cat in res.face_blendshapes[k]:
                shapes[cat.category_name] = cat.score
        out.append((pts, shapes))
    return out


def _box(pts):
    return (float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()))


class FaceFinder:
    """Finds faces, with optional deep search.

    search 1 = whole frame only.
    search 2 or 3 = also zoom into a 2x2
    or 3x3 grid of tiles (slower).
    rescue = when the whole frame finds
    nobody, zoom in where the face last
    was, then try tiles (for uploads).
    """

    def __init__(self, path, faces, search,
                 rescue=False):
        self.path = path
        self.faces = faces
        self.search = search
        self.rescue = rescue
        self.lm = make_landmarker(path, faces)
        self.tiles = None
        if search > 1 or rescue:
            self.tiles = make_tile_landmarker(path)
        self.last_box = None
        self.last_t = -99.0
        self.rescued = 0
        self.next_tiles = 0.0

    def matches(self, faces, search):
        return (faces == self.faces
                and search == self.search)

    def _rescue(self, rgb, t):
        if (self.last_box is not None
                and t - self.last_t < 4.0):
            got = _crop_faces(
                self.tiles, rgb, self.last_box
            )
            if got:
                return got
        # Full tile search is slow: after it
        # fails, wait a second before trying
        # again (b-roll, empty shots).
        if t < self.next_tiles:
            return []
        for grid in (2, 3):
            got = _tile_faces(self.tiles, rgb, grid)
            if got:
                return got
        self.next_tiles = t + 1.0
        return []

    def find(self, rgb, ts_ms):
        t = ts_ms / 1000.0
        found = detect_all(self.lm, rgb, ts_ms)
        if self.tiles is not None and \
                self.search > 1:
            extra = _tile_faces(
                self.tiles, rgb, self.search
            )
            for pts, shapes in extra:
                if any(_same_face(pts, f[0])
                       for f in found):
                    continue
                found.append((pts, shapes))
        if not found and self.rescue:
            found = self._rescue(rgb, t)
            if found:
                self.rescued += 1
        # Biggest faces first, up to the limit.
        found.sort(
            key=lambda f: -(f[0][:, 0].max()
                            - f[0][:, 0].min())
        )
        found = found[:self.faces]
        if found:
            self.last_box = _box(found[0][0])
            self.last_t = t
        return found

    def close(self):
        self.lm.close()
        if self.tiles is not None:
            self.tiles.close()


class FaceIDs:
    """Gives each face a steady number.

    Matches faces frame to frame by where
    they are. A person gone for more than
    a moment gets a new number.
    """

    def __init__(self, max_jump=0.15, forget_s=1.5):
        self.max_jump = max_jump
        self.forget_s = forget_s
        self.next_id = 1
        self.last = {}

    def assign(self, centers, t):
        self.last = {
            k: v for k, v in self.last.items()
            if t - v[2] <= self.forget_s
        }
        pairs = []
        for i, c in enumerate(centers):
            for k, v in self.last.items():
                d = float(np.hypot(c[0] - v[0],
                                   c[1] - v[1]))
                pairs.append((d, i, k))
        pairs.sort()
        ids = [None] * len(centers)
        used = set()
        for d, i, k in pairs:
            if d > self.max_jump:
                break
            if ids[i] is not None or k in used:
                continue
            ids[i] = k
            used.add(k)
        for i in range(len(centers)):
            if ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
        for i, c in enumerate(centers):
            self.last[ids[i]] = (
                float(c[0]), float(c[1]), t
            )
        return ids


# ==============================
# AUS
# ==============================

AU_MAP = {
    "AU1 INNER BROW RAISE": [
        "browInnerUp",
    ],
    "AU2 OUTER BROW RAISE": [
        "browOuterUpLeft",
        "browOuterUpRight",
    ],
    "AU4 BROW LOWER": [
        "browDownLeft",
        "browDownRight",
    ],
    "AU5 UPPER LID RAISE": [
        "eyeWideLeft",
        "eyeWideRight",
    ],
    "AU6 CHEEK RAISE": [
        "cheekSquintLeft",
        "cheekSquintRight",
    ],
    "AU7 LID TIGHTEN": [
        "eyeSquintLeft",
        "eyeSquintRight",
    ],
    "AU9 NOSE WRINKLE": [
        "noseSneerLeft",
        "noseSneerRight",
    ],
    "AU12 LIP CORNER PULL": [
        "mouthSmileLeft",
        "mouthSmileRight",
    ],
    "AU14 DIMPLE": [
        "mouthDimpleLeft",
        "mouthDimpleRight",
    ],
    "AU15 LIP CORNER DOWN": [
        "mouthFrownLeft",
        "mouthFrownRight",
    ],
    "AU20 LIP STRETCH": [
        "mouthStretchLeft",
        "mouthStretchRight",
    ],
    "AU24 LIP PRESS": [
        "mouthPressLeft",
        "mouthPressRight",
    ],
    "AU26 JAW DROP": [
        "jawOpen",
    ],
}

AU_NAMES = list(AU_MAP)

# Talking moves the jaw all the time,
# so it is off by default.
DEFAULT_WATCH = [
    n for n in AU_NAMES if not n.startswith("AU26")
]


def au_row(shapes):
    """Blendshape dict -> array in AU_NAMES order.

    Left and right sides use the larger
    score, so one-sided moves still count.
    """
    vals = []
    for name in AU_NAMES:
        keys = AU_MAP[name]
        scores = [shapes.get(k, 0.0) for k in keys]
        vals.append(max(scores))
    return np.array(vals, dtype=np.float32)


def short(name):
    """'AU1 INNER BROW RAISE' -> 'AU1'."""
    return name.split(" ")[0]


# ==============================
# BASELINE
# ==============================

# Smallest spread allowed, so a very
# still face does not flag on noise.
MIN_SD = 0.02


def has_face(arr):
    """True for rows where a face was found."""
    return ~np.isnan(arr).any(axis=1)


def baseline(arr, times, base_s):
    """Mean and spread from the first seconds.

    arr: frames x AUs, NaN when no face.
    Returns (mu, sd) or (None, None).
    """
    ok = has_face(arr) & (times <= base_s)
    head = arr[ok]
    if len(head) < 10:
        # Not enough early face frames:
        # fall back to the whole clip.
        head = arr[has_face(arr)]
    if len(head) < 10:
        return None, None
    mu = head.mean(axis=0)
    sd = head.std(axis=0)
    sd = np.maximum(sd, MIN_SD)
    return mu, sd


def zscores(arr, mu, sd):
    """How far each frame is from baseline."""
    return (arr - mu) / sd


# ==============================
# FLAGS
# ==============================

def find_events(z, times, fidx, names, cfg):
    """Scan a whole clip for spikes.

    z: frames x AUs z-scores.
    times: seconds for each analyzed frame.
    fidx: original frame number for each.
    cfg: dict thr, min_ms, max_ms, watch.
    """
    events = []
    thr = cfg["thr"]
    lo = cfg["min_ms"] / 1000.0
    hi = cfg["max_ms"] / 1000.0
    for j, name in enumerate(names):
        if name not in cfg["watch"]:
            continue
        start = None
        peak = 0.0
        for i in range(len(times)):
            v = z[i, j]
            hot = (not np.isnan(v)) and v >= thr
            if hot and start is None:
                start = i
                peak = float(v)
            elif hot:
                peak = max(peak, float(v))
            elif start is not None:
                dur = times[i] - times[start]
                if lo <= dur <= hi:
                    events.append({
                        "au": name,
                        "code": short(name),
                        "start_s": round(
                            float(times[start]), 3
                        ),
                        "dur_ms": int(dur * 1000),
                        "peak_z": round(peak, 2),
                        "start_f": int(fidx[start]),
                        "end_f": int(fidx[i]),
                    })
                start = None
    events.sort(key=lambda e: e["start_s"])
    return events


def top_moves(names, vals, is_z, n=3):
    """Strongest movements right now.

    Returns list of (label, 0-1 bar fill).
    """
    order = np.argsort(vals)[::-1][:n]
    out = []
    for j in order:
        v = float(vals[j])
        code = short(names[j])
        if is_z:
            lab = f"{code} {v:+.1f}"
            fill = min(max(v, 0) / 6.0, 1.0)
        else:
            lab = f"{code} {v * 100:.0f}%"
            fill = min(max(v, 0), 1.0)
        out.append((lab, fill))
    return out


class MaskReader:
    """Hints of masked expressions.

    POSED SMILE?  The mouth smiles but the
    cheeks and eyes don't join in. Genuine
    smiles usually lift the cheeks (AU6).
    HELD STILL  The face moves far less
    than this person's own calm baseline.
    These are hints. The research on posed
    vs real smiles is not settled.
    """

    SMILE = AU_NAMES.index("AU12 LIP CORNER PULL")
    CHEEK = AU_NAMES.index("AU6 CHEEK RAISE")

    def __init__(self, mu, sd):
        self.mu = mu
        self.sd = sd
        self.win = []
        self.smile_t0 = None

    def update(self, t, row):
        """Feed one frame. Returns active hints."""
        out = []
        s_up = float(row[self.SMILE] - self.mu[self.SMILE])
        c_up = float(row[self.CHEEK] - self.mu[self.CHEEK])
        posed = s_up > 0.25 and c_up < 0.3 * s_up
        if not posed:
            self.smile_t0 = None
        elif self.smile_t0 is None:
            self.smile_t0 = t
        if (self.smile_t0 is not None
                and t - self.smile_t0 >= 0.4):
            out.append("POSED SMILE?")
        # Stillness over the last 3 seconds.
        if self.win and t - self.win[-1][0] > 0.5:
            self.win = []
        self.win.append((t, row))
        while t - self.win[0][0] > 3.0:
            self.win.pop(0)
        span = t - self.win[0][0]
        if span >= 2.5 and len(self.win) >= 10:
            arr = np.array([r for _, r in self.win])
            motion = float(
                (arr.std(axis=0) / self.sd).mean()
            )
            if motion < 0.4:
                out.append("HELD STILL")
        return out


def mask_events(arr, times, fidx, mu, sd):
    """Run the mask reader over a whole clip."""
    reader = MaskReader(mu, sd)
    events = []
    open_ = {}
    last_k = None
    for k in range(len(times)):
        row = arr[k]
        if np.isnan(row).any():
            hints = []
        else:
            hints = reader.update(times[k], row)
        for name in list(open_):
            if name not in hints:
                k0 = open_.pop(name)
                events.append(_mask_event(
                    name, k0, k, times, fidx
                ))
        for name in hints:
            open_.setdefault(name, k)
        last_k = k
    for name, k0 in open_.items():
        events.append(_mask_event(
            name, k0, last_k, times, fidx
        ))
    return events


def _mask_event(name, k0, k1, times, fidx):
    dur = float(times[k1] - times[k0])
    return {
        "kind": "mask",
        "au": name,
        "code": "MASK",
        "start_s": round(float(times[k0]), 3),
        "dur_ms": int(dur * 1000),
        "peak_z": 0.0,
        "start_f": int(fidx[k0]),
        "end_f": int(fidx[k1]),
    }


class LiveTracker:
    """Same idea, one frame at a time."""

    def __init__(self, names, cfg):
        self.names = names
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.t0 = None
        self.buf = []
        self.mu = None
        self.sd = None
        self.open = {}
        self.recent = []
        self.top = []
        self.mask = None
        self.reader = FaceReader(self.cfg["base_s"])
        self.looks = None

    def set_cfg(self, cfg):
        self.cfg = dict(cfg)

    def update(self, t, row, extras=None):
        """Feed one frame. Returns (status, labels)."""
        cfg = self.cfg
        hints = []
        self.looks = None
        if extras is not None and cfg.get("deep", True):
            hints, self.looks = self.reader.update(
                t, row, extras
            )
        if self.mu is None:
            return self._calibrate(t, row)
        z = (row - self.mu) / self.sd
        self.top = top_moves(self.names, z, True)
        lo = cfg["min_ms"] / 1000.0
        hi = cfg["max_ms"] / 1000.0
        for j, name in enumerate(self.names):
            if name not in cfg["watch"]:
                self.open.pop(name, None)
                continue
            v = float(z[j])
            hot = v >= cfg["thr"]
            if hot and name not in self.open:
                self.open[name] = [t, v]
            elif hot:
                pk = max(self.open[name][1], v)
                self.open[name][1] = pk
            elif name in self.open:
                t_start, pk = self.open.pop(name)
                dur = t - t_start
                if lo <= dur <= hi:
                    self.recent.append(
                        (t, short(name), pk, dur)
                    )
        keep = t - 1.5
        self.recent = [
            r for r in self.recent if r[0] >= keep
        ]
        labels = [
            f"{c}  Z{p:.1f}  {int(d * 1000)}MS"
            for _, c, p, d in self.recent
        ]
        if cfg.get("masks", True):
            if self.mask is None:
                self.mask = MaskReader(self.mu, self.sd)
            for hint in self.mask.update(t, row):
                labels.append(f"MASK: {hint}")
        for hint in hints:
            labels.append(f"READ: {hint}")
        return "WATCHING", labels

    def _calibrate(self, t, row):
        if self.t0 is None:
            self.t0 = t
        self.buf.append(row)
        self.top = top_moves(self.names, row, False)
        left = self.cfg["base_s"] - (t - self.t0)
        if left <= 0 and len(self.buf) >= 10:
            arr = np.array(self.buf)
            self.mu = arr.mean(axis=0)
            sd = arr.std(axis=0)
            self.sd = np.maximum(sd, 0.02)
            self.buf = []
            return "BASELINE SET", []
        secs = max(0, int(left) + 1)
        return f"HOLD STILL  BASELINE {secs}S", []


# ==============================
# DEEP READ
# ==============================
# Face reading from published research.
# These are reasons to look closer. None
# of them proves lying: studies find the
# link between such cues and deception
# is weak (DePaulo et al., 2003).

# Basic emotions as FACS Action Unit
# combinations (Ekman & Friesen, EMFACS).
EMOTIONS = {
    "HAPPY": ["AU6", "AU12"],
    "SAD": ["AU1", "AU4", "AU15"],
    "SURPRISE": ["AU1", "AU2", "AU5", "AU26"],
    "FEAR": ["AU1", "AU2", "AU4", "AU5", "AU20"],
    "ANGER": ["AU4", "AU5", "AU7", "AU24"],
    "DISGUST": ["AU9", "AU15"],
}
_CODES = [short(n) for n in AU_NAMES]
_EMO_IDX = {
    k: [_CODES.index(c) for c in v]
    for k, v in EMOTIONS.items()
}
# Extra signals from the raw blendshapes.
EXTRA_NAMES = ["blink", "gaze", "asym_smile",
               "asym_dimple"]


def read_extras(shapes):
    """Blink, gaze and one-sidedness."""
    g = shapes.get
    blink = max(g("eyeBlinkLeft", 0.0),
                g("eyeBlinkRight", 0.0))
    gaze = max(
        g("eyeLookOutLeft", 0.0),
        g("eyeLookOutRight", 0.0),
        g("eyeLookInLeft", 0.0),
        g("eyeLookInRight", 0.0),
        (g("eyeLookDownLeft", 0.0)
         + g("eyeLookDownRight", 0.0)) / 2,
        (g("eyeLookUpLeft", 0.0)
         + g("eyeLookUpRight", 0.0)) / 2,
    )
    asym_smile = abs(g("mouthSmileLeft", 0.0)
                     - g("mouthSmileRight", 0.0))
    asym_dimple = abs(g("mouthDimpleLeft", 0.0)
                      - g("mouthDimpleRight", 0.0))
    return np.array(
        [blink, gaze, asym_smile, asym_dimple],
        dtype=np.float32,
    )


class FaceReader:
    """Deeper read of one person, frame by
    frame, against their own calm baseline.

    update() returns (hints, looks):
    hints: list like "OFF BASELINE"
    looks: "HAPPY", "ANGER"... or None
    """

    def __init__(self, base_s):
        self.base_s = base_s
        self.t0 = None
        self.buf = []
        self.ready = False
        self.blinks = []
        self.blink_armed = True
        self.win = []
        self.look = None
        self.look_t0 = 0.0
        self.asym_t0 = None

    def _blink(self, t, b):
        if self.blink_armed and b > 0.5:
            self.blinks.append(t)
            self.blink_armed = False
        elif b < 0.35:
            self.blink_armed = True

    def _calibrate(self, t, row, ex):
        if self.t0 is None:
            self.t0 = t
        self.buf.append((t, row, ex))
        self._blink(t, ex[0])
        span = t - self.t0
        if span < self.base_s or len(self.buf) < 10:
            return
        rows = np.array([b[1] for b in self.buf])
        exs = np.array([b[2] for b in self.buf])
        self.mu = rows.mean(axis=0)
        self.sd = np.maximum(rows.std(axis=0), 0.02)
        self.base_gaze = float(
            (exs[:, 1] > 0.45).mean()
        )
        self.base_asym = exs[:, 2:4].mean(axis=0)
        self.base_rate = 60 * len(self.blinks) / span
        self.t_ready = t
        self.buf = []
        self.ready = True

    def update(self, t, row, ex):
        if not self.ready:
            self._calibrate(t, row, ex)
            return [], None
        hints = []
        self._blink(t, ex[0])
        self.blinks = [b for b in self.blinks
                       if t - b <= 10]
        if self.win and t - self.win[-1][0] > 0.5:
            self.win = []
        self.win.append((t, row, ex))
        while t - self.win[0][0] > 3.0:
            self.win.pop(0)
        span = t - self.win[0][0]
        if span >= 2.0:
            rows = np.array([w[1] for w in self.win])
            exs = np.array([w[2] for w in self.win])
            z = np.abs((rows - self.mu) / self.sd)
            if float(z.mean()) > 1.8:
                hints.append("OFF BASELINE")
            gaze = float((exs[:, 1] > 0.45).mean())
            if gaze - self.base_gaze > 0.4:
                hints.append("LOOKING AWAY")
        since = t - self.t_ready
        rate = 6 * len(self.blinks)
        if (len(self.blinks) >= 5
                and rate > max(2 * self.base_rate, 30)):
            hints.append("BLINKING FAST")
        if (since >= 10 and not self.blinks
                and self.base_rate >= 12):
            hints.append("BLINKS HELD BACK")
        asym = float(np.max(ex[2:4] - self.base_asym))
        if asym > 0.18:
            if self.asym_t0 is None:
                self.asym_t0 = t
            if t - self.asym_t0 >= 0.3:
                hints.append("ONE-SIDED (CONTEMPT?)")
        else:
            self.asym_t0 = None
        return hints, self._looks(t, row)

    def _looks(self, t, row):
        rise = np.clip(row - self.mu, 0, None)
        best, score = None, 0.12
        for name, idx in _EMO_IDX.items():
            vals = rise[idx]
            if (vals > 0.08).mean() < 0.6:
                continue
            s = float(vals.mean())
            if s > score:
                best, score = name, s
        if best != self.look:
            self.look = best
            self.look_t0 = t
        # Only report a look held 0.3 s+.
        if best and t - self.look_t0 >= 0.3:
            return best
        return None


def read_events(rows, extras, times, fidx, base_s):
    """Run the deep read over a whole clip."""
    reader = FaceReader(base_s)
    events = []
    open_ = {}
    last = None
    for k in range(len(times)):
        if np.isnan(rows[k]).any():
            names = []
        else:
            hints, looks = reader.update(
                times[k], rows[k], extras[k]
            )
            names = [("read", h) for h in hints]
            if looks:
                names.append(("looks", looks))
        for key in list(open_):
            if key not in names:
                k0 = open_.pop(key)
                events.append(_read_event(
                    key, k0, k, times, fidx
                ))
        for key in names:
            open_.setdefault(key, k)
        last = k
    for key, k0 in open_.items():
        events.append(_read_event(
            key, k0, last, times, fidx
        ))
    return events


def _read_event(key, k0, k1, times, fidx):
    kind, name = key
    return {
        "kind": kind,
        "au": name,
        "code": "READ" if kind == "read" else "LOOKS",
        "start_s": round(float(times[k0]), 3),
        "dur_ms": int(
            (times[k1] - times[k0]) * 1000
        ),
        "peak_z": 0.0,
        "start_f": int(fidx[k0]),
        "end_f": int(fidx[k1]),
    }


# ==============================
# VOICE READ
# ==============================
# Voice cues measured against the
# speaker's own normal voice. A higher
# pitch is one of the few cues with some
# research support, but none of these
# proves lying (DePaulo et al., 2003).

VOICE_TENSE = ("PITCH JUMP", "PITCH UP", "LOUDER")
JAW = AU_NAMES.index("AU26 JAW DROP")


def to_16k(samples, sr):
    """Mono float audio at about 16 kHz."""
    x = np.asarray(samples, dtype=np.float32)
    k = max(1, int(round(sr / 16000)))
    if k > 1:
        n = len(x) // k * k
        x = x[:n].reshape(-1, k).mean(axis=1)
    return x


def audio_frame_to_mono(frame):
    """av.AudioFrame -> (float mono, rate)."""
    a = frame.to_ndarray()
    if a.dtype.kind in "iu":
        a = a.astype(np.float32) / 32768.0
    else:
        a = a.astype(np.float32)
    ch = len(frame.layout.channels)
    if frame.format.is_planar:
        a = a.mean(axis=0)
    else:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, frame.sample_rate


class VoiceReader:
    """Reads one voice, 20 ms at a time.

    state(): pitch (Hz), level (0-1),
    speaking, and active flags.
    """

    SR = 16000
    WIN = 640
    HOP = 320

    def __init__(self, base_s=10):
        self.lock = threading.Lock()
        self.base_s = base_s
        self.buf = np.zeros(0, np.float32)
        self.t = 0.0
        self.noise = -60.0
        self.frames = []
        self.sylls = []
        self.pauses = []
        self.prev = [-90.0, -90.0]
        self.last_syll = -1.0
        self.last_voiced = None
        self.pause_start = None
        self.speech_s = 0.0
        self.ready = False
        self.held = {}
        self.pitch = None
        self.level = 0.0
        self.speaking = False

    def feed(self, samples, sr):
        x = to_16k(samples, sr)
        with self.lock:
            self.buf = np.concatenate([self.buf, x])
            while len(self.buf) >= self.WIN:
                self._frame(self.buf[:self.WIN])
                self.buf = self.buf[self.HOP:]
                self.t += self.HOP / self.SR

    def state(self):
        with self.lock:
            flags = [f for f, t in self.held.items()
                     if self.t - t <= 1.5]
            return {
                "pitch": self.pitch,
                "level": self.level,
                "speaking": self.speaking,
                "flags": flags,
                "ready": self.ready,
                "t": self.t,
            }

    def _pitch(self, w):
        w = (w - w.mean()) * np.hanning(len(w))
        n = len(w)
        spec = np.fft.rfft(w, 2 * n)
        r = np.fft.irfft(spec * np.conj(spec))[:n]
        if r[0] <= 0:
            return None
        lo, hi = self.SR // 400, self.SR // 70
        lag = lo + int(np.argmax(r[lo:hi]))
        if r[lag] / r[0] < 0.35:
            return None
        return self.SR / lag

    def _frame(self, w):
        t = self.t
        rms = float(np.sqrt(np.mean(w * w)))
        db = 20 * np.log10(rms + 1e-9)
        if db < self.noise + 6:
            self.noise = 0.98 * self.noise + 0.02 * db
        voiced = db > self.noise + 12
        f0 = self._pitch(w) if voiced else None
        self.level = float(np.clip((db + 60) / 60, 0, 1))
        self.speaking = voiced
        if f0:
            self.pitch = f0
        # Syllables: loudness peaks.
        p0, p1 = self.prev
        if (p1 > p0 and p1 >= db
                and p1 > self.noise + 15
                and t - self.last_syll > 0.1):
            self.sylls.append(t)
            self.last_syll = t
        self.prev = [p1, db]
        # Pauses between speech.
        if voiced:
            if self.pause_start is not None:
                gap = t - self.pause_start
                self.pauses.append(gap)
                if self.ready and gap >= self.pause_thr:
                    self.held["LONG PAUSE"] = t
            self.pause_start = None
            self.last_voiced = t
            self.speech_s += self.HOP / self.SR
        elif (self.pause_start is None
              and self.last_voiced is not None):
            self.pause_start = t
        self.frames.append((t, db, f0, voiced))
        while self.frames and t - self.frames[0][0] > 6:
            self.frames.pop(0)
        self.sylls = [s for s in self.sylls if t - s <= 6
                      or not self.ready]
        if not self.ready:
            self._calibrate(t)
        else:
            self._flags(t)

    def _calibrate(self, t):
        if self.speech_s < self.base_s:
            self.base_frames = getattr(
                self, "base_frames", []
            )
            self.base_frames.append(self.frames[-1])
            return
        fr = self.base_frames
        semis = [12 * np.log2(f / 100) for _, _, f, _
                 in fr if f]
        dbs = [d for _, d, _, v in fr if v]
        if len(semis) < 20 or not dbs:
            self.speech_s = 0.0
            self.base_frames = []
            return
        self.base_semi = float(np.median(semis))
        self.base_db = float(np.median(dbs))
        self.base_rate = len(self.sylls) / max(
            self.speech_s, 1.0
        )
        gaps = [g for g in self.pauses if g > 0.1]
        p95 = float(np.percentile(gaps, 95)) if gaps \
            else 0.8
        self.pause_thr = max(1.2, p95 * 1.5)
        self.base_frames = []
        self.ready = True

    def _flags(self, t):
        def recent(sec):
            return [f for f in self.frames
                    if t - f[0] <= sec]
        semis = [12 * np.log2(f / 100) for _, _, f, _
                 in recent(0.4) if f]
        if (len(semis) >= 5 and np.median(semis)
                > self.base_semi + 4):
            self.held["PITCH JUMP"] = t
        win = recent(3.0)
        semis = [12 * np.log2(f / 100) for _, _, f, _
                 in win if f]
        if (len(semis) >= 50 and np.median(semis)
                > self.base_semi + 2.5):
            self.held["PITCH UP"] = t
        dbs = [d for _, d, _, v in win if v]
        if (len(dbs) >= 50
                and np.median(dbs) > self.base_db + 6):
            self.held["LOUDER"] = t
        win4 = recent(4.0)
        talk = sum(1 for f in win4 if f[3]) * \
            self.HOP / self.SR
        if talk >= 1.5 and self.base_rate > 0:
            rate = sum(1 for s in self.sylls
                       if t - s <= 4) / talk
            if rate > 1.4 * self.base_rate:
                self.held["TALKING FASTER"] = t
            elif rate < 0.6 * self.base_rate:
                self.held["TALKING SLOWER"] = t


def voice_events(path, fps, base_s):
    """Read the voice of a whole clip.

    Returns events with frame numbers, or
    [] if the clip has no sound.
    """
    try:
        c = av.open(path)
    except Exception:
        return []
    if not c.streams.audio:
        c.close()
        return []
    vr = VoiceReader(base_s)
    rs = av.AudioResampler(
        format="flt", layout="mono", rate=16000
    )
    open_, events = {}, []

    def step():
        st_ = vr.state()
        now = st_["t"]
        active = set(st_["flags"])
        for name in list(open_):
            if name not in active:
                t0 = open_.pop(name)
                events.append(_voice_event(
                    name, t0, now, fps
                ))
        for name in active:
            open_.setdefault(name, now)

    try:
        for frame in c.decode(audio=0):
            for f in rs.resample(frame):
                vr.feed(f.to_ndarray()[0], 16000)
                step()
    except av.error.FFmpegError:
        pass
    finally:
        c.close()
    now = vr.state()["t"]
    for name, t0 in open_.items():
        events.append(_voice_event(name, t0, now, fps))
    return events


def _voice_event(name, t0, t1, fps):
    return {
        "kind": "voice",
        "person": "VOICE",
        "au": name,
        "code": "VOICE",
        "start_s": round(float(t0), 3),
        "dur_ms": int((t1 - t0) * 1000),
        "peak_z": 0.0,
        "start_f": int(t0 * fps),
        "end_f": int(t1 * fps),
    }


def pick_speaker(jaw_hist):
    """Whose mouth moves most right now."""
    best, spread = None, 0.03
    for pid, vals in jaw_hist.items():
        if len(vals) >= 5:
            s = float(np.std(vals))
            if s > spread:
                best, spread = pid, s
    return best


def voice_face_check(person, voice):
    """Flag a tense voice on a calm face."""
    if not voice or not person:
        return None
    tense = any(f in VOICE_TENSE
                for f in voice.get("flags", []))
    if not tense:
        return None
    if person.get("looks") == "HAPPY":
        return "MISMATCH: SMILE, TENSE VOICE"
    face_hot = [x for x in person.get("labels", [])
                if not x.startswith("MISMATCH")]
    if not face_hot and not person.get("looks"):
        return "MISMATCH: CALM FACE, TENSE VOICE"
    return None


# ==============================
# OVERLAY
# ==============================

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_DUPLEX


def fit(bgr, max_w=960):
    """Shrink wide frames; keep sizes even."""
    h, w = bgr.shape[:2]
    if w > max_w:
        s = max_w / w
        w = int(w * s)
        h = int(h * s)
    w -= w % 2
    h -= h % 2
    if (w, h) != bgr.shape[1::-1]:
        bgr = cv2.resize(bgr, (w, h))
    return bgr


LENSES = {
    "STEP OUT": "Out of the matrix: code rain.",
    "CLASSIC": "Black and white, high contrast.",
    "REVEAL": "Hard ink, grain and scanlines.",
    "FOCUS": "Room goes dark. Faces stay lit.",
    "EDGE": "White outlines on black.",
    "X-RAY": "Inverted black and white.",
    "HEAT": "Heat-map colors.",
    "NONE": "Normal color video.",
}
DEFAULT_LENS = {"lens": "STEP OUT", "strength": 100}
_MASKS = {}


def _gray(bgr):
    """Gray with local contrast lifted."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=3.0, tileGridSize=(8, 8)
    )
    return clahe.apply(g)


def _grain(g, amount):
    noise = np.random.randint(
        0, amount, g.shape, dtype=np.uint8
    )
    return cv2.add(g, noise)


def _film_mask(h, w):
    """Scanlines + dark corners, made once."""
    key = (h, w)
    if key not in _MASKS:
        if len(_MASKS) > 8:
            _MASKS.clear()
        kx = cv2.getGaussianKernel(w, w * 0.55)
        ky = cv2.getGaussianKernel(h, h * 0.55)
        vig = ky @ kx.T
        vig = vig / vig.max()
        vig = 0.35 + 0.65 * vig
        vig[::3, :] *= 0.78
        _MASKS[key] = (vig * 255).astype(np.uint8)
    return _MASKS[key]


def _apply_mask(g, mask):
    return cv2.multiply(g, mask, scale=1 / 255.0)


def lens_classic(bgr, boxes):
    g = _gray(bgr)
    g = cv2.convertScaleAbs(g, alpha=1.3, beta=-30)
    return _grain(g, 24)


def lens_reveal(bgr, boxes):
    g = _gray(bgr)
    h, w = g.shape
    block = max(15, (w // 40) | 1)
    ink = cv2.adaptiveThreshold(
        cv2.GaussianBlur(g, (5, 5), 0), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, 6,
    )
    hard = cv2.convertScaleAbs(
        g, alpha=1.6, beta=-60
    )
    g = cv2.addWeighted(ink, 0.55, hard, 0.45, 0)
    g = _apply_mask(g, _film_mask(h, w))
    return _grain(g, 30)


def lens_focus(bgr, boxes):
    lit = lens_classic(bgr, boxes)
    h, w = lit.shape
    dark = cv2.convertScaleAbs(lit, alpha=0.3)
    if not boxes:
        return dark
    spot = _spot(boxes, h, w)
    a = cv2.multiply(lit, spot, scale=1 / 255.0)
    b = cv2.multiply(
        dark, 255 - spot, scale=1 / 255.0
    )
    return cv2.add(a, b)


def lens_edge(bgr, boxes):
    g = cv2.GaussianBlur(_gray(bgr), (5, 5), 0)
    edges = cv2.Canny(g, 40, 110)
    edges = cv2.dilate(
        edges, np.ones((2, 2), np.uint8)
    )
    faint = cv2.convertScaleAbs(g, alpha=0.18)
    return cv2.max(edges, faint)


def lens_xray(bgr, boxes):
    g = 255 - _gray(bgr)
    g = cv2.convertScaleAbs(g, alpha=1.4, beta=-40)
    return _grain(g, 16)


def lens_heat(bgr, boxes):
    g = cv2.GaussianBlur(_gray(bgr), (3, 3), 0)
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


GLYPHS = "01ABCDEFHKLMNXZ:=+*<>|"
_RAIN = {}


def _spot(boxes, h, w):
    """Soft-edged light on each face (0-255)."""
    sh, sw = max(1, h // 4), max(1, w // 4)
    spot = np.zeros((sh, sw), np.uint8)
    for x1, y1, x2, y2 in boxes:
        px = (x2 - x1) // 3
        py = (y2 - y1) // 3
        cv2.rectangle(
            spot,
            ((x1 - px) // 4, (y1 - py) // 4),
            ((x2 + px) // 4, (y2 + py) // 4),
            255, -1,
        )
    k = max(3, (sw // 12) | 1)
    spot = cv2.GaussianBlur(spot, (k, k), 0)
    return cv2.resize(spot, (w, h))


def _rain_state(h, w):
    """Glyph sheet and falling heads, made once."""
    key = (h, w)
    if key in _RAIN:
        return _RAIN[key]
    if len(_RAIN) > 4:
        _RAIN.clear()
    cw = max(10, w // 64)
    ch = int(cw * 1.4)
    cols = w // cw + 1
    rows = (2 * h) // ch + 2
    sheet = np.zeros((rows * ch, cols * cw), np.uint8)
    rng = np.random.default_rng(7)
    scale = ch * 0.6 / 12.0
    for c in range(cols):
        for r in range(rows):
            g = GLYPHS[rng.integers(len(GLYPHS))]
            cv2.putText(
                sheet, g, (c * cw + 1, (r + 1) * ch - 3),
                cv2.FONT_HERSHEY_PLAIN, scale, 255, 1,
                cv2.LINE_AA,
            )
    state = {
        "cw": cw,
        "ch": ch,
        "cols": cols,
        "sheet": sheet,
        "heads": rng.uniform(-h, h, cols),
        "speed": rng.uniform(h / 90, h / 30, cols),
        "trail": rng.uniform(h * 0.25, h * 0.7, cols),
        "off": 0,
        "tick": 0,
        "rng": rng,
    }
    _RAIN[key] = state
    return state


def _rain(h, w):
    """One frame of falling code (0-255 gray)."""
    st_ = _rain_state(h, w)
    cw, cols = st_["cw"], st_["cols"]
    st_["tick"] += 1
    st_["heads"] += st_["speed"]
    gone = st_["heads"] - st_["trail"] > h
    n = int(gone.sum())
    if n:
        st_["heads"][gone] = st_["rng"].uniform(
            -h * 0.6, 0, n
        )
    # Glyphs flicker: shift the sheet now
    # and then by one glyph row.
    if st_["tick"] % 6 == 0:
        st_["off"] = (st_["off"] + st_["ch"]) % h
    o = st_["off"]
    glyphs = st_["sheet"][o:o + h, :cols * cw]
    y = np.arange(h, dtype=np.float32)[:, None]
    d = st_["heads"][None, :] - y
    fade = 1.0 - d / st_["trail"][None, :]
    fade[(d < 0) | (fade < 0)] = 0
    fade = (fade * 255).astype(np.uint8)
    fade = np.repeat(fade, cw, axis=1)
    rain = cv2.multiply(glyphs, fade, scale=1 / 255.0)
    return np.ascontiguousarray(rain[:, :w])


def _glitch(img, rng):
    """A few torn horizontal bands."""
    h, w = img.shape[:2]
    if rng.random() > 0.35:
        return img
    for _ in range(rng.integers(1, 4)):
        y = int(rng.integers(0, h - 4))
        bh = int(rng.integers(3, max(4, h // 30)))
        shift = int(rng.integers(-w // 25, w // 25))
        img[y:y + bh] = np.roll(
            img[y:y + bh], shift, axis=1
        )
    return img


def lens_step_out(bgr, boxes):
    """Out of the matrix: code rain, glitch.

    Every face is treated the same: lit and
    clear. It is a look, not a verdict.
    """
    g = _gray(bgr)
    h, w = g.shape
    world = cv2.convertScaleAbs(g, alpha=0.45)
    rain = _rain(h, w)
    if boxes:
        spot = _spot(boxes, h, w)
        face = cv2.convertScaleAbs(
            g, alpha=1.2, beta=-15
        )
        world = cv2.add(
            cv2.multiply(face, spot, scale=1 / 255.0),
            cv2.multiply(
                world, 255 - spot, scale=1 / 255.0
            ),
        )
        rain = cv2.multiply(
            rain, 255 - spot, scale=1 / 255.0
        )
    out = cv2.add(world, cv2.convertScaleAbs(
        rain, alpha=0.9
    ))
    out = _apply_mask(out, _film_mask(h, w))
    out = _grain(out, 18)
    return _glitch(out, _rain_state(h, w)["rng"])


LENS_FUNCS = {
    "STEP OUT": lens_step_out,
    "CLASSIC": lens_classic,
    "REVEAL": lens_reveal,
    "FOCUS": lens_focus,
    "EDGE": lens_edge,
    "X-RAY": lens_xray,
    "HEAT": lens_heat,
}


def apply_lens(bgr, glasses, boxes=()):
    """Run the chosen lens at its strength."""
    if not isinstance(glasses, dict):
        glasses = DEFAULT_LENS
    name = glasses.get("lens", "NONE")
    func = LENS_FUNCS.get(name)
    if func is None:
        return bgr.copy()
    out = func(bgr, list(boxes))
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    a = glasses.get("strength", 100) / 100.0
    if a < 1.0:
        out = cv2.addWeighted(out, a, bgr, 1 - a, 0)
    return out


def scale_for(w):
    return max(0.6, w / 1100.0)


def text_bar(img, text, x, y, s):
    """Black bar with white caps text."""
    th = max(1, int(2 * s))
    (tw, tht), _ = cv2.getTextSize(
        text, FONT, 0.7 * s, th
    )
    pad = int(8 * s)
    x2 = x + tw + 2 * pad
    y2 = y + tht + 2 * pad
    cv2.rectangle(img, (x, y), (x2, y2), BLACK, -1)
    cv2.rectangle(img, (x, y), (x2, y2), WHITE, 1)
    cv2.putText(
        img, text, (x + pad, y2 - pad),
        FONT, 0.7 * s, WHITE, th, cv2.LINE_AA,
    )
    return y2


def face_box(pts, w, h, pad=0.06):
    xs = pts[:, 0] * w
    ys = pts[:, 1] * h
    px = (xs.max() - xs.min()) * pad
    py = (ys.max() - ys.min()) * pad
    x1 = int(max(0, xs.min() - px))
    y1 = int(max(0, ys.min() - py))
    x2 = int(min(w - 1, xs.max() + px))
    y2 = int(min(h - 1, ys.max() + py))
    return x1, y1, x2, y2


def line2(img, a, b, th):
    """White line with a black edge."""
    cv2.line(img, a, b, BLACK, th + 4, cv2.LINE_AA)
    cv2.line(img, a, b, WHITE, th, cv2.LINE_AA)


def brackets(img, box, s):
    """Corner brackets around the face."""
    x1, y1, x2, y2 = box
    ln = int(min(x2 - x1, y2 - y1) * 0.2)
    th = max(2, int(3 * s))
    corners = [
        ((x1, y1), (1, 1)),
        ((x2, y1), (-1, 1)),
        ((x1, y2), (1, -1)),
        ((x2, y2), (-1, -1)),
    ]
    for (cx, cy), (dx, dy) in corners:
        line2(img, (cx, cy),
              (cx + dx * ln, cy), th)
        line2(img, (cx, cy),
              (cx, cy + dy * ln), th)


def meters(img, items, s, title="READING"):
    """Movement bars, bottom left."""
    if not items:
        return
    h, w = img.shape[:2]
    m = int(10 * s)
    bw = int(150 * s)
    bh = int(10 * s)
    row = int(30 * s)
    top = h - m - row * len(items) - int(40 * s)
    y = text_bar(img, title, m, top, s)
    y += int(10 * s)
    for lab, fill in items:
        cv2.putText(
            img, lab, (m, y + bh), FONT, 0.55 * s,
            BLACK, max(1, int(4 * s)), cv2.LINE_AA,
        )
        cv2.putText(
            img, lab, (m, y + bh), FONT, 0.55 * s,
            WHITE, 1, cv2.LINE_AA,
        )
        x0 = m + int(110 * s)
        cv2.rectangle(img, (x0, y), (x0 + bw, y + bh),
                      BLACK, -1)
        cv2.rectangle(img, (x0, y), (x0 + bw, y + bh),
                      WHITE, 1)
        fw = int(bw * fill)
        if fw > 0:
            cv2.rectangle(img, (x0, y),
                          (x0 + fw, y + bh), WHITE, -1)
        y += row


def tag(img, text, x, y_bottom, s):
    """Small label sitting on top of a box."""
    th = max(1, int(2 * s))
    (tw, tht), _ = cv2.getTextSize(
        text, FONT, 0.6 * s, th
    )
    pad = int(6 * s)
    y1 = max(0, y_bottom - tht - 2 * pad)
    x2 = x + tw + 2 * pad
    cv2.rectangle(img, (x, y1), (x2, y_bottom),
                  WHITE, -1)
    cv2.putText(
        img, text, (x + pad, y_bottom - pad),
        FONT, 0.6 * s, BLACK, th, cv2.LINE_AA,
    )


def draw_person(img, p, s):
    """Brackets, number tag and flags."""
    h, w = img.shape[:2]
    m = int(10 * s)
    box = face_box(p["pts"], w, h)
    brackets(img, box, s)
    labels = p.get("labels") or []
    if labels:
        th = max(2, int(4 * s))
        cv2.rectangle(
            img, box[:2], box[2:], BLACK, th + 4
        )
        cv2.rectangle(
            img, box[:2], box[2:], WHITE, th
        )
    name = f"P{p['id']}"
    status = p.get("status") or ""
    if status.startswith("HOLD"):
        secs = status.split()[-1]
        name = f"{name} BASELINE {secs}"
    elif p.get("looks"):
        name = f"{name} / LOOKS {p['looks']}"
    if p.get("speaking"):
        name = f"{name} / TALKING"
    tag(img, name, box[0], box[1] - 2, s)
    y = box[3] + m
    for lab in labels[:5]:
        if y > h - int(40 * s):
            break
        y = text_bar(img, lab, box[0], y, s) + 2


def draw_voice(img, voice, s):
    """Voice panel, top right."""
    h, w = img.shape[:2]
    m = int(10 * s)
    if voice.get("pitch") and voice.get("speaking"):
        head = f"VOICE {int(voice['pitch'])}HZ"
    else:
        head = "VOICE"
    if not voice.get("ready"):
        head += "  LEARNING"
    (tw, _), _ = cv2.getTextSize(
        head, FONT, 0.7 * s, max(1, int(2 * s))
    )
    x = w - tw - int(16 * s) - m
    y = text_bar(img, head, x, m, s)
    if voice.get("level", 0) > 0:
        bw = int(120 * s)
        bh = int(8 * s)
        y += int(6 * s)
        x2 = w - m - bw
        cv2.rectangle(img, (x2, y),
                      (x2 + bw, y + bh), BLACK, -1)
        cv2.rectangle(img, (x2, y),
                      (x2 + bw, y + bh), WHITE, 1)
        fw = int(bw * voice["level"])
        cv2.rectangle(img, (x2, y),
                      (x2 + fw, y + bh), WHITE, -1)
        y += bh
    y += int(6 * s)
    for flag in voice.get("flags", [])[:4]:
        label = flag
        (tw, _), _ = cv2.getTextSize(
            label, FONT, 0.7 * s, max(1, int(2 * s))
        )
        y = text_bar(img, label,
                     w - tw - int(16 * s) - m,
                     y, s) + 2


def draw_room(bgr, people, glasses, rec=False,
              voice=None, caption=None):
    """Return a new frame with every person.

    people: list of dicts with id, pts,
    labels, status, top.
    """
    h, w = bgr.shape[:2]
    boxes = [face_box(p["pts"], w, h) for p in people]
    img = apply_lens(bgr, glasses, boxes)
    s = scale_for(w)
    m = int(10 * s)
    n = len(people)
    if n == 0:
        status = "NO FACE"
    else:
        hot = sum(1 for p in people if p.get("labels"))
        word = "PERSON" if n == 1 else "PEOPLE"
        status = f"{n} {word}"
        if hot:
            status += f"  {hot} FLAGGED"
    if rec:
        status += "  REC"
    text_bar(img, f"WE LIVE // {status}", m, m, s)
    for p in people:
        draw_person(img, p, s)
    # Bars for whoever is moving most.
    best = None
    for p in people:
        top = p.get("top") or []
        if top and (best is None
                    or top[0][1] > best["top"][0][1]):
            best = p
    if best is not None:
        meters(img, best["top"], s,
               f"P{best['id']} READING")
    if voice is not None:
        draw_voice(img, voice, s)
    if caption:
        draw_caption(img, caption, s)
    return img


# ==============================
# SPEECH TO TEXT
# ==============================
# Whisper (tiny English) runs on the
# server's CPU. The model (~75 MB)
# downloads once on first use.

@st.cache_resource(show_spinner=False)
def whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        "tiny.en", device="cpu", compute_type="int8"
    )


def transcribe(path, max_s, prog=None):
    """Words with times: [(start, end, text)].

    Returns [] if there is no speech or the
    model can't load.
    """
    try:
        model = whisper_model()
        segs, info = model.transcribe(
            path, beam_size=1, vad_filter=True,
            condition_on_previous_text=False,
        )
        dur = getattr(info, "duration", 0) or 0
        if dur > 0:
            max_s = min(max_s, dur)
        out = []
        for seg in segs:
            if seg.start > max_s:
                break
            out.append((
                float(seg.start), float(seg.end),
                seg.text.strip(),
            ))
            if prog:
                prog.progress(
                    min(seg.end / max(max_s, 1), 1.0),
                    text="WRITING DOWN THE WORDS",
                )
        return out
    except Exception:
        return []


def words_near(words, sec, before=3, after=3):
    """What was said around a moment."""
    near = [w[2] for w in words
            if w[1] >= sec - before
            and w[0] <= sec + after]
    return " ".join(near)


def caption_at(words, t):
    for a, b, text in words:
        if a <= t <= b:
            return text
    return None


def ascii_text(text):
    """The on-screen font only has plain
    letters, so tidy quotes and accents."""
    swap = {"\u2019": "'", "\u2018": "'",
            "\u201c": '"', "\u201d": '"',
            "\u2014": "-", "\u2013": "-"}
    for k, v in swap.items():
        text = text.replace(k, v)
    import unicodedata
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode()


def draw_caption(img, text, s):
    """Subtitle bar, bottom centre."""
    text = ascii_text(text)
    h, w = img.shape[:2]
    th = max(1, int(2 * s))
    scale = 0.65 * s
    # Wrap to fit the width.
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        (tw, _), _ = cv2.getTextSize(
            test, FONT, scale, th
        )
        if tw > w * 0.8 and line:
            lines.append(line)
            line = word
        else:
            line = test
    if line:
        lines.append(line)
    lines = lines[-2:]
    (_, lh), _ = cv2.getTextSize("Ag", FONT, scale, th)
    pad = int(8 * s)
    y = h - int(16 * s) - len(lines) * (lh + pad)
    for ln in lines:
        (tw, _), _ = cv2.getTextSize(
            ln, FONT, scale, th
        )
        x = (w - tw) // 2
        cv2.rectangle(img, (x - pad, y - pad),
                      (x + tw + pad, y + lh + pad),
                      BLACK, -1)
        cv2.putText(img, ln, (x, y + lh), FONT, scale,
                    WHITE, th, cv2.LINE_AA)
        y += lh + pad * 2


# ==============================
# STUDIO LAYOUT (UPLOAD)
# ==============================
# A breakdown view: the clip with a face
# mesh and hand tracking, close-ups of the
# eyes and lips with live graphs, a SHIFT
# meter, captions and a sound timeline.
# SHIFT % = how far the person is from
# their own baseline. It is not a lie
# score: no software can measure lying.

HAND_URL = (
    "https://storage.googleapis.com/"
    "mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/"
    "hand_landmarker.task"
)
HAND_PATH = os.path.join(
    tempfile.gettempdir(), "hand_landmarker.task"
)
_FC = vision.FaceLandmarksConnections
MESH = [(c.start, c.end)
        for c in _FC.FACE_LANDMARKS_TESSELATION]
EYES = [(c.start, c.end) for c in
        _FC.FACE_LANDMARKS_LEFT_EYE
        + _FC.FACE_LANDMARKS_RIGHT_EYE]
LIPS = [(c.start, c.end)
        for c in _FC.FACE_LANDMARKS_LIPS]
HAND_LINES = [
    (c.start, c.end) for c in
    vision.HandLandmarksConnections.HAND_CONNECTIONS
]
EYE_IDS = sorted({i for p in EYES for i in p})
LIP_IDS = sorted({i for p in LIPS for i in p})

S_W, S_H = 1440, 810
BG = (20, 15, 12)
PANEL = (34, 28, 24)
GREY = (150, 150, 150)
GREEN = (120, 220, 120)
YELLOW = (60, 200, 240)
RED = (80, 80, 240)


@st.cache_resource
def hand_model_path():
    if not os.path.exists(HAND_PATH):
        urllib.request.urlretrieve(HAND_URL, HAND_PATH)
    return HAND_PATH


def make_hand_landmarker(path):
    base = mpp.BaseOptions(model_asset_path=path)
    opts = vision.HandLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return vision.HandLandmarker.create_from_options(
        opts
    )


def detect_hands(lm, rgb, ts_ms):
    """List of (21, 2) arrays, values 0 to 1."""
    img = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb),
    )
    res = lm.detect_for_video(img, int(ts_ms))
    return [
        np.array([[p.x, p.y] for p in hand],
                 dtype=np.float32)
        for hand in res.hand_landmarks
    ]


def level_color(pct):
    if pct >= 65:
        return RED
    if pct >= 35:
        return YELLOW
    return GREEN


def waveform(path, max_s=None, bins=1200):
    """Loudness envelope of the clip's sound
    (only the part that was analyzed)."""
    try:
        c = av.open(path)
        if not c.streams.audio:
            c.close()
            return None
        rs = av.AudioResampler(
            format="flt", layout="mono", rate=8000
        )
        chunks = []
        got = 0
        for frame in c.decode(audio=0):
            for f in rs.resample(frame):
                chunks.append(f.to_ndarray()[0])
                got += f.samples
            if max_s and got >= max_s * 8000:
                break
        c.close()
    except Exception:
        return None
    if not chunks:
        return None
    x = np.abs(np.concatenate(chunks))
    if max_s:
        x = x[:int(max_s * 8000)]
    n = len(x) // bins
    if n < 1:
        return None
    env = x[:n * bins].reshape(bins, n).max(axis=1)
    return env / max(float(env.max()), 1e-6)


def shift_pct(z, watch_idx, n_cues):
    """0-100: distance from own baseline."""
    if z is None or np.isnan(z).any():
        return None
    vals = np.sort(np.abs(z[watch_idx]))[::-1][:3]
    base = float(np.clip((vals.mean() - 0.5) / 3.5,
                         0, 1))
    return min(100.0, base * 100 + 15 * n_cues)


def hand_state(hands, prev):
    """(label, motion) for the hands."""
    if not hands:
        return "NO HANDS IN VIEW", 0.0
    motion = 0.0
    if prev and len(prev) == len(hands):
        motion = float(np.mean([
            np.abs(a - b).mean()
            for a, b in zip(hands, prev)
        ])) * 100
    if len(hands) == 1:
        return "ONE HAND", motion
    gap = float(np.linalg.norm(hands[0][0] - hands[1][0]))
    if gap < 0.15:
        return "HANDS TOGETHER", motion
    return "HANDS APART", motion


def _put(img, text, org, scale, color, th=1):
    cv2.putText(img, text, org, FONT, scale, color,
                th, cv2.LINE_AA)


def _trace(img, vals, box, color, lo=0.0, hi=1.0):
    """Small line graph inside box."""
    x0, y0, w, h = box
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h),
                  PANEL, -1)
    if len(vals) < 2:
        return
    v = np.clip((np.array(vals) - lo) / max(hi - lo,
                1e-6), 0, 1)
    xs = np.linspace(x0, x0 + w, len(v))
    ys = y0 + h - 3 - v * (h - 6)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, color, 2,
                  cv2.LINE_AA)


def _crop(frame, pts, ids, pad, out_w, out_h):
    """Zoomed crop around some landmarks."""
    h, w = frame.shape[:2]
    p = pts[ids] * [w, h]
    x1, y1 = p.min(0)
    x2, y2 = p.max(0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw = max(x2 - x1, 10) * pad
    bh = bw * out_h / out_w
    xa = int(np.clip(cx - bw / 2, 0, w - 2))
    ya = int(np.clip(cy - bh / 2, 0, h - 2))
    xb = int(np.clip(cx + bw / 2, xa + 2, w))
    yb = int(np.clip(cy + bh / 2, ya + 2, h))
    crop = cv2.resize(frame[ya:yb, xa:xb],
                      (out_w, out_h))
    sx = out_w / (xb - xa)
    sy = out_h / (yb - ya)
    mapped = (p - [xa, ya]) * [sx, sy]
    return crop, mapped


class Studio:
    """Draws one studio frame at a time."""

    def __init__(self, fps, total, wave, glasses):
        self.fps = fps
        self.total = max(total, 1)
        self.wave = wave
        self.glasses = glasses
        self.eyes = []
        self.lips = []
        self.motion = []
        self.pct = 0.0
        self.prev_hands = None
        self.hand_label = "NO HANDS IN VIEW"

    def feed(self, extras_row, row, hands, pct):
        """Update graphs from one analyzed frame."""
        if extras_row is not None:
            self.eyes.append(1 - float(extras_row[0]))
        if row is not None:
            self.lips.append(float(row[JAW]))
        label, mot = hand_state(hands, self.prev_hands)
        self.prev_hands = hands
        self.hand_label = label
        self.motion.append(mot)
        for lst in (self.eyes, self.lips, self.motion):
            del lst[:-120]
        if pct is not None:
            self.pct = 0.8 * self.pct + 0.2 * pct

    def draw(self, frame, i, person, hands,
             labels, caption, title):
        canvas = np.full((S_H, S_W, 3), BG, np.uint8)
        col = level_color(self.pct)
        view = apply_lens(frame, self.glasses)
        # Main video, letterboxed.
        mx, my, mw, mh = 20, 46, 960, 540
        fh, fw = view.shape[:2]
        sc = min(mw / fw, mh / fh)
        vw, vh = int(fw * sc), int(fh * sc)
        ox = mx + (mw - vw) // 2
        oy = my + (mh - vh) // 2
        canvas[oy:oy + vh, ox:ox + vw] = cv2.resize(
            view, (vw, vh)
        )
        _put(canvas, title, (20, 30), 0.6, (230, 230, 230))
        if person is not None:
            p = person * [vw, vh] + [ox, oy]
            p = p.astype(np.int32)
            dim = tuple(int(c * 0.45) for c in col)
            for a, b in MESH:
                cv2.line(canvas, tuple(p[a]), tuple(p[b]),
                         dim, 1, cv2.LINE_AA)
            for a, b in EYES + LIPS:
                cv2.line(canvas, tuple(p[a]), tuple(p[b]),
                         col, 2, cv2.LINE_AA)
        for hand in hands or []:
            q = (hand * [vw, vh] + [ox, oy]).astype(
                np.int32)
            for a, b in HAND_LINES:
                cv2.line(canvas, tuple(q[a]), tuple(q[b]),
                         col, 2, cv2.LINE_AA)
            for pt in q:
                cv2.circle(canvas, tuple(pt), 3,
                           (240, 240, 240), -1,
                           cv2.LINE_AA)
        y = oy + 12
        for lab in labels[:3]:
            (tw, th), _ = cv2.getTextSize(lab, FONT,
                                          0.5, 1)
            cv2.rectangle(canvas, (ox + 10, y),
                          (ox + 24 + tw, y + th + 12),
                          (10, 10, 10), -1)
            cv2.circle(canvas, (ox + 17, y + 6 + th // 2),
                       3, col, -1)
            _put(canvas, lab, (ox + 22, y + th + 5), 0.5,
                 (235, 235, 235))
            y += th + 18
        # Right panel.
        px, pw = 1000, 420
        cv2.rectangle(canvas, (px, 46), (px + pw, 586),
                      (28, 22, 18), -1)
        _put(canvas, "SHIFT", (px + 14, 82), 0.9, col, 2)
        txt = f"{int(round(self.pct))}%"
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.9, 2)
        _put(canvas, txt, (px + pw - 14 - tw, 82), 0.9,
             col, 2)
        cv2.rectangle(canvas, (px + 14, 94),
                      (px + pw - 14, 100), PANEL, -1)
        cv2.rectangle(
            canvas, (px + 14, 94),
            (px + 14 + int((pw - 28) * self.pct / 100),
             100), col, -1)
        cw, ch = pw - 28, 100
        if person is not None:
            for ids, conns, yy in ((EYE_IDS, EYES, 112),
                                   (LIP_IDS, LIPS, 276)):
                crop, mp_ = _crop(frame, person, ids,
                                  1.5 if ids is EYE_IDS
                                  else 1.8, cw, ch)
                lut = {k: n for n, k in enumerate(ids)}
                # Draw on the crop itself, so the
                # lines stay inside their box.
                for a, b in conns:
                    pa = mp_[lut[a]].astype(int)
                    pb = mp_[lut[b]].astype(int)
                    cv2.line(crop, tuple(pa), tuple(pb),
                             col, 1, cv2.LINE_AA)
                canvas[yy:yy + ch, px + 14:px + 14 + cw] \
                    = crop
        _put(canvas, "EYELIDS", (px + 14, 230), 0.45,
             GREY)
        _trace(canvas, self.eyes, (px + 110, 216, cw - 96,
               30), col)
        _put(canvas, "LIPS", (px + 14, 394), 0.45, GREY)
        _trace(canvas, self.lips, (px + 110, 380, cw - 96,
               30), col, 0, 0.6)
        _put(canvas, "HAND MOTION", (px + 14, 440), 0.45,
             GREY)
        _trace(canvas, self.motion, (px + 14, 452, cw,
               60), col, 0, 3)
        _put(canvas, self.hand_label, (px + 14, 534), 0.45,
             GREY)
        _put(canvas, "SHIFT = DISTANCE FROM OWN "
             "BASELINE, NOT A LIE SCORE",
             (px + 14, 572), 0.38, GREY)
        # Caption.
        if caption:
            cap = ascii_text(caption)
            (tw, _), _ = cv2.getTextSize(cap, FONT, 0.8, 2)
            while tw > S_W - 80 and len(cap) > 10:
                cap = cap[:-6] + "..."
                (tw, _), _ = cv2.getTextSize(cap, FONT,
                                             0.8, 2)
            _put(canvas, cap, ((S_W - tw) // 2, 650), 0.8,
                 (245, 245, 245), 2)
        # Sound timeline.
        wx, wy, ww, wh = 70, 690, S_W - 140, 60
        if self.wave is not None:
            n = len(self.wave)
            for k in range(0, ww, 2):
                a = float(self.wave[int(k / ww * n)])
                hh = max(1, int(a * wh / 2))
                cv2.line(canvas, (wx + k, wy + wh // 2 - hh),
                         (wx + k, wy + wh // 2 + hh),
                         (110, 110, 110), 1)
        head = wx + int(ww * i / self.total)
        cv2.line(canvas, (head, wy - 4),
                 (head, wy + wh + 4), col, 2)
        now = i / self.fps
        end = self.total / self.fps
        _put(canvas, f"{int(now // 60):02d}:"
             f"{int(now % 60):02d}", (14, wy + 36), 0.45,
             GREY)
        _put(canvas, f"{int(end // 60):02d}:"
             f"{int(end % 60):02d}",
             (S_W - 60, wy + 36), 0.45, GREY)
        return canvas


# ==============================
# VIDEO_IO
# ==============================

def open_video(path):
    """Return (capture, fps, frame_count)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, float(fps), n


def make_writer(path, fps):
    """H.264 mp4 that plays in a browser."""
    return iio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=2,
        pixelformat="yuv420p",
        ffmpeg_params=["-preset", "veryfast"],
    )


def add_sound(src, out_path, dur=None):
    """Copy the original sound onto the
    drawn video. Keeps the video if the
    clip has no sound or ffmpeg fails.
    dur: seconds of sound to keep (the
    read-out cards after that are silent)."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if not exe:
        return False
    tmp = out_path + ".snd.mp4"
    cmd = [
        exe, "-y", "-loglevel", "error",
        "-i", out_path, "-i", src,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac",
        "-b:a", "128k",
    ]
    if dur:
        # Sound only under the real video;
        # cut any extra past that point.
        cmd += ["-af", f"atrim=0:{dur:.3f}"]
    cmd += ["-movflags", "+faststart", tmp]
    try:
        r = subprocess.run(
            cmd, capture_output=True,
            timeout=300,
        )
        if r.returncode == 0 and \
                os.path.getsize(tmp) > 0:
            os.replace(tmp, out_path)
            return True
    except Exception:
        pass
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


# ==============================
# ANALYZE
# ==============================

def analyze(path, mpath, cfg, prog=None):
    """Pass 1: every face in every frame.

    Returns frames info plus one score
    table per person.
    """
    cap, fps, n = open_video(path)
    finder = FaceFinder(
        mpath, cfg["faces"], cfg["search"],
        rescue=True,
    )
    # Uploads: keep a person's number
    # through short misses so their
    # baseline stays theirs.
    ids = FaceIDs(max_jump=0.2, forget_s=4.0)
    hand_lm = None
    if cfg.get("studio"):
        try:
            hand_lm = make_hand_landmarker(
                hand_model_path()
            )
        except Exception:
            hand_lm = None
    hands_all = []
    limit = int(cfg["max_s"] * fps)
    if n > 0:
        limit = min(limit, n)
    step = cfg["step"]
    times, fidx, faces = [], [], []
    seen = {}
    i = 0
    while i < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            bgr = fit(bgr, cfg["detail"])
            if cfg["boost"]:
                bgr = boost(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = i / fps
            found = finder.find(rgb, t * 1000)
            cents = [f[0].mean(axis=0) for f in found]
            pids = ids.assign(cents, t)
            k = len(times)
            here = []
            for (pts, shapes), pid in zip(found, pids):
                seen.setdefault(pid, {})[k] = (
                    au_row(shapes), read_extras(shapes)
                )
                here.append((pid, pts))
            faces.append(here)
            hands_all.append(
                detect_hands(hand_lm, rgb, t * 1000)
                if hand_lm is not None else []
            )
            times.append(t)
            fidx.append(i)
        i += 1
        if prog and i % 15 == 0:
            prog.progress(
                min(i / max(limit, 1), 1.0),
                text=f"READING FACES  {i}/{limit}",
            )
    cap.release()
    rescued = finder.rescued
    finder.close()
    if hand_lm is not None:
        hand_lm.close()
    rows, extras = {}, {}
    for pid, got in seen.items():
        arr = np.full(
            (len(times), len(AU_NAMES)), np.nan,
            dtype=np.float32,
        )
        ex = np.zeros(
            (len(times), len(EXTRA_NAMES)),
            dtype=np.float32,
        )
        for k, (row, x) in got.items():
            arr[k] = row
            ex[k] = x
        rows[pid] = arr
        extras[pid] = ex
    return {
        "rescued": rescued,
        "hands": hands_all,
        "extras": extras,
        "fps": fps,
        "total": i,
        "times": np.array(times),
        "fidx": np.array(fidx),
        "faces": faces,
        "rows": rows,
    }


def render_studio(path, data, events, cfg, glasses,
                  out_path, prog, words, zs, wave,
                  cards=None):
    """Pass 2, studio layout, for the person
    on screen the most."""
    cap, fps, _ = open_video(path)
    writer = make_writer(out_path, fps)
    wrote, shape = 0, None
    hold = int(fps * 0.6)
    fidx = data["fidx"]
    total = data["total"]
    pid = max(
        zs, key=lambda p: int(
            (~np.isnan(data["rows"][p][:, 0])).sum())
    )
    rows = data["rows"][pid]
    extras = data["extras"][pid]
    z = zs[pid]
    watch = [AU_NAMES.index(n) for n in cfg["watch"]] \
        or list(range(len(AU_NAMES)))
    studio = Studio(fps, total, wave, glasses)
    k = 0
    person, hands = None, []
    for i in range(total):
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = fit(bgr, cfg["detail"])
        if cfg["boost"]:
            bgr = boost(bgr)
        labels = _labels_at(i, pid, events, hold)
        while k < len(fidx) and fidx[k] <= i:
            person = None
            for p_id, pts in data["faces"][k]:
                if p_id == pid:
                    person = pts
            hands = data["hands"][k] if k < len(
                data["hands"]) else []
            ok_row = not np.isnan(rows[k]).any()
            studio.feed(
                extras[k] if ok_row else None,
                rows[k] if ok_row else None,
                hands,
                shift_pct(z[k], watch, len(labels)),
            )
            k += 1
        chips = list(labels)
        if hands:
            chips = [studio.hand_label.title()] + chips
        looks = _looks_at(i, pid, events)
        title = f"WE LIVE // P{pid}"
        if looks:
            title += f" / LOOKS {looks}"
        img = studio.draw(
            bgr, i, person, hands, chips,
            caption_at(words, i / fps), title,
        )
        writer.append_data(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )
        wrote += 1
        shape = img.shape
        if prog and i % 15 == 0:
            prog.progress(
                min(i / max(total, 1), 1.0),
                text=f"DRAWING STUDIO  {i}/{total}",
            )
    cap.release()
    if cards and shape is not None:
        write_cards(writer, cards, shape, fps)
    writer.close()
    return wrote / fps


def find_all_events(data, cfg):
    """Baseline and flags for each person."""
    events, zs = [], {}
    for pid, arr in data["rows"].items():
        mu, sd = baseline(
            arr, data["times"], cfg["base_s"]
        )
        if mu is None:
            continue
        z = zscores(arr, mu, sd)
        zs[pid] = z
        for e in find_events(
            z, data["times"], data["fidx"],
            AU_NAMES, cfg,
        ):
            e["person"] = f"P{pid}"
            events.append(e)
        if cfg.get("masks", True):
            for e in mask_events(
                arr, data["times"], data["fidx"],
                mu, sd,
            ):
                e["person"] = f"P{pid}"
                events.append(e)
        if cfg.get("deep", True):
            for e in read_events(
                arr, data["extras"][pid],
                data["times"], data["fidx"],
                cfg["base_s"],
            ):
                e["person"] = f"P{pid}"
                events.append(e)
    events.sort(key=lambda e: e["start_s"])
    return events, zs


def _looks_at(i, pid, events):
    for e in events:
        if (e.get("kind") == "looks"
                and e["person"] == f"P{pid}"
                and e["start_f"] <= i <= e["end_f"]):
            return e["au"]
    return None


def _labels_at(i, pid, events, hold):
    out = []
    for e in events:
        if e["person"] != f"P{pid}":
            continue
        if not e["start_f"] <= i <= e["end_f"] + hold:
            continue
        if e.get("kind") == "looks":
            continue
        if e.get("kind") == "mask":
            out.append(f"MASK: {e['au']}")
        elif e.get("kind") == "read":
            out.append(f"READ: {e['au']}")
        else:
            out.append(
                f"{e['code']}  Z{e['peak_z']:.1f}"
                f"  {e['dur_ms']}MS"
            )
    return out


def render(path, data, events, cfg, glasses,
           out_path, prog=None, words=(), zs=None,
           wave=None, cards=None):
    """Pass 2: flags drawn on their own frames.

    Returns seconds of real video written
    (the read-out cards come after)."""
    if cfg.get("studio") and zs:
        return render_studio(path, data, events, cfg,
                             glasses, out_path, prog,
                             words, zs, wave, cards)
    cap, fps, _ = open_video(path)
    writer = make_writer(out_path, fps)
    wrote, shape = 0, None
    hold = int(fps * 0.6)
    fidx = data["fidx"]
    total = data["total"]
    voice_evs = [e for e in events
                 if e.get("kind") == "voice"]
    has_voice = bool(cfg.get("voice", True))
    k = 0
    here = []
    for i in range(total):
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = fit(bgr, cfg["detail"])
        if cfg["boost"]:
            bgr = boost(bgr)
        # Newest faces at or before this frame
        # (last known pose).
        while k < len(fidx) and fidx[k] <= i:
            here = data["faces"][k]
            k += 1
        people = []
        for pid, pts in here:
            people.append({
                "id": pid,
                "pts": pts,
                "labels": _labels_at(
                    i, pid, events, hold
                ),
                "looks": _looks_at(i, pid, events),
            })
        voice = None
        if has_voice:
            voice = {
                "ready": True,
                "speaking": False,
                "level": 0.0,
                "pitch": None,
                "flags": [
                    e["au"] for e in voice_evs
                    if e["start_f"] <= i
                    <= e["end_f"] + hold
                ],
            }
            jaws = {}
            for pid, _ in here:
                arr = data["rows"].get(pid)
                if arr is not None and k > 0:
                    col = arr[max(0, k - 15):k, JAW]
                    jaws[pid] = col[~np.isnan(col)]
            talker = pick_speaker(jaws)
            for p in people:
                if p["id"] == talker:
                    p["speaking"] = True
                    hint = voice_face_check(p, voice)
                    if hint:
                        p["labels"].append(hint)
        img = draw_room(
            bgr, people, glasses, voice=voice,
            caption=caption_at(words, i / fps),
        )
        writer.append_data(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )
        wrote += 1
        shape = img.shape
        if prog and i % 15 == 0:
            prog.progress(
                min(i / max(total, 1), 1.0),
                text=f"DRAWING  {i}/{total}",
            )
    cap.release()
    if cards and shape is not None:
        write_cards(writer, cards, shape, fps)
    writer.close()
    return wrote / fps


# ==============================
# LIVE
# ==============================

class LiveProcessor:
    """Scores every face on each live frame.

    Each person gets their own baseline.
    The overlay is drawn on the same frame
    that was scored, so boxes never trail
    behind faces.
    """

    def __init__(self, mpath, cfg):
        self.lock = threading.Lock()
        self.mpath = mpath
        self.cfg = dict(cfg)
        self.finder = FaceFinder(
            mpath, cfg["faces"], cfg["search"]
        )
        self.ids = FaceIDs()
        self.trackers = {}
        self.glasses = dict(DEFAULT_LENS)
        self.rec = False
        self.t0 = time.time()
        self.last_ms = -1
        # Face-reading budget (sound player):
        # skip the model on some frames when
        # the server is too slow, and reuse
        # the last result for drawing.
        self.next_find = 0.0
        self.last_people = []
        self.voice = VoiceReader(cfg["base_s"])
        self.jaw = {}
        self.recorder = None

    def set_cfg(self, cfg, glasses, rec=False):
        with self.lock:
            self.cfg = dict(cfg)
            self.glasses = glasses
            self.rec = rec
            for tr in self.trackers.values():
                tr.set_cfg(cfg)
            f, sr = cfg["faces"], cfg["search"]
            if not self.finder.matches(f, sr):
                self.finder.close()
                self.finder = FaceFinder(
                    self.mpath, f, sr
                )

    def reset(self):
        with self.lock:
            self.ids = FaceIDs()
            self.trackers = {}

    def _stamp(self):
        ms = int((time.time() - self.t0) * 1000)
        if ms <= self.last_ms:
            ms = self.last_ms + 1
        self.last_ms = ms
        return ms

    def process(self, bgr, video_ms=None):
        """video_ms: the video's own clock,
        when playing a file or stream."""
        with self.lock:
            bgr = fit(bgr, self.cfg["detail"])
            if self.cfg["boost"]:
                bgr = boost(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if video_ms is None:
                ms = self._stamp()
            else:
                ms = max(int(video_ms),
                         self.last_ms + 1)
                self.last_ms = ms
            t = ms / 1000.0
            now = time.time()
            if self.cfg.get("budget") and \
                    now < self.next_find:
                return self._keep(draw_room(
                    bgr, self.last_people,
                    self.glasses, self.rec,
                    self._voice_state(),
                ))
            t_find = time.time()
            found = self.finder.find(rgb, ms)
            if self.cfg.get("budget"):
                # Let the model use at most about
                # 40% of the time.
                spent = time.time() - t_find
                self.next_find = now + spent * 1.5
            cents = [f[0].mean(axis=0) for f in found]
            pids = self.ids.assign(cents, t)
            people = []
            for (pts, shapes), pid in zip(found, pids):
                tr = self.trackers.get(pid)
                if tr is None:
                    tr = LiveTracker(AU_NAMES, self.cfg)
                    self.trackers[pid] = tr
                row = au_row(shapes)
                status, labels = tr.update(
                    t, row, read_extras(shapes),
                )
                jaw = self.jaw.setdefault(pid, [])
                jaw.append(float(row[JAW]))
                del jaw[:-15]
                people.append({
                    "id": pid,
                    "pts": pts,
                    "labels": labels,
                    "status": status,
                    "top": tr.top,
                    "looks": tr.looks,
                })
            for pid in list(self.trackers):
                if pid not in self.ids.last:
                    del self.trackers[pid]
            for pid in list(self.jaw):
                if pid not in self.trackers:
                    del self.jaw[pid]
            voice = self._voice_state()
            talker = pick_speaker(self.jaw)
            for p in people:
                if p["id"] == talker:
                    p["speaking"] = True
                    hint = voice_face_check(p, voice)
                    if hint:
                        p["labels"] = p["labels"] + [hint]
            self.last_people = people
            return self._keep(draw_room(
                bgr, people, self.glasses, self.rec,
                voice,
            ))

    def _keep(self, out):
        """Save the frame if recording."""
        rec = self.recorder
        if rec is not None:
            try:
                rec.add_frame(out)
            except Exception:
                pass
        return out

    def _voice_state(self):
        """Voice panel, only once sound arrives
        and while the voice read is on."""
        if not self.cfg.get("voice", True):
            return None
        st_ = self.voice.state()
        return st_ if st_["t"] > 0 else None

    def hear(self, frame):
        """Feed one audio frame (sound player)."""
        rec = self.recorder
        if rec is not None:
            try:
                rec.add_audio(frame)
            except Exception:
                pass
        if not self.cfg.get("voice", True):
            return
        mono, sr = audio_frame_to_mono(frame)
        self.voice.feed(mono, sr)


# ==============================
# RTC
# ==============================

RELAY_KEYS = (
    "HF_TOKEN",
    "CLOUDFLARE_TURN_KEY_ID",
    "CLOUDFLARE_TURN_KEY_API_TOKEN",
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
)


def rtc_config():
    """Let the streaming tool pick a relay.

    It uses a free Hugging Face relay if
    HF_TOKEN is in the app's secrets (or
    Cloudflare / Twilio keys), else a plain
    connection. Returns (config, has_relay).
    """
    for k in RELAY_KEYS:
        if not os.environ.get(k):
            try:
                os.environ[k] = str(st.secrets[k])
            except Exception:
                pass
    relay = bool(
        os.environ.get("HF_TOKEN")
        or os.environ.get("CLOUDFLARE_TURN_KEY_ID")
        or os.environ.get("TWILIO_ACCOUNT_SID")
    )
    return None, relay


def relay_help(relay):
    """Small help box instead of a warning."""
    label = ("RELAY ON" if relay
             else "VIDEO WON'T CONNECT?")
    with st.expander(label):
        if relay:
            st.markdown("A relay server is set up, "
                        "so the video can connect "
                        "from any network.")
            return
        st.markdown(
            "Some networks block the direct video "
            "connection. A free relay fixes it:\n\n"
            "1. Make a free account at "
            "huggingface.co\n"
            "2. Settings → Access Tokens → "
            "Create new token (type: Read)\n"
            "3. Streamlit app → Settings → "
            "Secrets, add one line:\n"
            "   `HF_TOKEN = \"hf_your_token\"`\n"
            "4. Save. The app restarts with "
            "the relay on."
        )


# ==============================
# SETTINGS
# ==============================

def flag_settings(live=False):
    """Draw the sidebar and return a cfg dict."""
    sb = st.sidebar
    sb.markdown("### SETTINGS")
    sb.markdown("### THE GLASSES")
    names = list(LENSES)
    lens = sb.selectbox(
        "LENS", names,
        index=names.index(DEFAULT_LENS["lens"]),
        format_func=lambda n: f"{n}: {LENSES[n]}",
    )
    strength = sb.slider(
        "LENS STRENGTH", 0, 100, 100, 5,
        help="0 = normal video, 100 = full lens.",
        disabled=lens == "NONE",
    )
    glasses = {"lens": lens, "strength": strength}
    sb.markdown("### THE ROOM")
    if live:
        sb.caption("LIVE IS SET UP FOR SPEED "
                   "AUTOMATICALLY. IT READS FACES "
                   "AS OFTEN AS THE SERVER CAN "
                   "KEEP UP.")
    faces = sb.slider(
        "PEOPLE TO TRACK", 1, 10, 3 if live else 6,
        help="More people = slower.",
    )
    if live:
        # Deep search is far too heavy live.
        search = "NORMAL"
    else:
        search = sb.select_slider(
            "FACE SEARCH",
            options=["NORMAL", "DEEP", "DEEPER"],
            value="NORMAL",
            help="DEEP and DEEPER zoom into parts "
                 "of the picture to find small, "
                 "far-away faces. Slower.",
        )
    detail = sb.select_slider(
        "PICTURE DETAIL",
        options=[480, 640, 800, 960, 1280],
        value=640 if live else 960,
        help="Higher finds smaller faces "
             "farther away, but runs slower.",
    )
    boost_on = sb.toggle(
        "LOW-LIGHT BOOST", value=False,
        help="Brightens dark rooms so faces "
             "are easier to read.",
    )
    sb.markdown("### FLAGS")
    base_s = sb.slider(
        "BASELINE SECONDS", 3, 30, 10,
        help="Calm stretch used as normal, "
             "per person.",
    )
    thr = sb.slider(
        "SPIKE THRESHOLD (Z)", 1.5, 6.0, 3.0, 0.1,
        help="Higher = fewer flags.",
    )
    min_ms, max_ms = sb.slider(
        "SPIKE LENGTH (MS)", 20, 1000, (40, 500),
        help="Micro-expressions are short.",
    )
    watch = sb.multiselect(
        "ACTION UNITS TO WATCH",
        AU_NAMES, default=DEFAULT_WATCH,
    )
    voice_on = sb.toggle(
        "VOICE READ", value=True,
        help="Pitch jumps, raised pitch, louder, "
             "long pauses, faster or slower "
             "talking, against the speaker's own "
             "normal voice. Needs sound: Upload "
             "or Browser with SOUND.",
    )
    deep = sb.toggle(
        "DEEP READ", value=True,
        help="Expression read (FACS emotions), "
             "off-baseline, blink changes, "
             "looking away, one-sided "
             "expressions. Cues only.",
    )
    masks = sb.toggle(
        "MASK READER", value=True,
        help="Hints of posed smiles and faces "
             "held unusually still. Hints only.",
    )
    cfg = {
        # Live: the face model runs only as
        # often as the server can manage.
        "budget": live,
        "faces": faces,
        "search": {"NORMAL": 1, "DEEP": 2,
                   "DEEPER": 3}[search],
        "detail": detail,
        "boost": boost_on,
        "base_s": base_s,
        "thr": thr,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "watch": watch,
        "masks": masks,
        "deep": deep,
        "voice": voice_on,
    }
    if not live:
        sb.markdown("### SPEED")
        whole = sb.toggle(
            "WHOLE CLIP", value=True,
            help="Read and save the whole video "
                 "(up to 10 minutes). Turn off to "
                 "pick a shorter part.",
        )
        if whole:
            cfg["max_s"] = 600
        else:
            cfg["max_s"] = sb.slider(
                "SECONDS TO ANALYZE", 5, 600, 90,
                step=5,
                help="How much of the clip to "
                     "read, from the start.",
            )
        cfg["studio"] = sb.toggle(
            "STUDIO LAYOUT", value=True,
            help="Breakdown view: face mesh, hand "
                 "tracking, eye and lip close-ups "
                 "with graphs, SHIFT meter, "
                 "captions and sound timeline.",
        )
        cfg["transcribe"] = sb.toggle(
            "WRITE DOWN THE WORDS", value=True,
            help="Speech to text (Whisper), so "
                 "each shift shows what was said. "
                 "Adds time; first run downloads "
                 "a small model.",
        )
        cfg["step"] = sb.select_slider(
            "USE EVERY Nth FRAME",
            options=[1, 2, 3], value=1,
            help="2 or 3 is faster but can "
                 "miss the shortest spikes.",
        )
    return cfg, glasses


# ==============================
# PAGE: HOME
# ==============================

def page_home():
    sign("WE LIVE", "LOOK CLOSER")
    st.markdown(
        "Brief facial movements, flagged "
        "against each person's own calm "
        "baseline. Tracks up to ten people "
        "in the room at once. Pick a mode "
        "in the sidebar."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown("### UPLOAD\nA clip from "
                "your glasses.")
    c2.markdown("### LIVE CAMERA\nComputer "
                "webcam or phone camera.")
    c3.markdown("### BROWSER\nAny link: live "
                "news, debates, YouTube.")
    note("These are facial movement flags. "
         "They do not detect lies.")


# ==============================
# PAGE: UPLOAD
# ==============================

def run_upload(upload, cfg, glasses):
    suffix = os.path.splitext(upload.name)[1]
    tmp_in = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    )
    tmp_in.write(upload.getbuffer())
    tmp_in.close()
    out_path = tmp_in.name + "_out.mp4"
    try:
        bar = st.progress(0.0, text="LOADING MODEL")
        mpath = model_path()
        data = analyze(tmp_in.name, mpath, cfg, bar)
        events, zs = find_all_events(data, cfg)
        if cfg.get("voice", True):
            bar.progress(0.0, text="READING THE VOICE")
            events += voice_events(
                tmp_in.name, data["fps"], cfg["base_s"]
            )
            events.sort(key=lambda e: e["start_s"])
        if not zs:
            bar.empty()
            st.error("NO CLEAR FACE FOUND IN THIS CLIP.")
            return None
        words = []
        if cfg.get("transcribe", True):
            bar.progress(
                0.0, text="LOADING SPEECH MODEL "
                          "(FIRST TIME ~1 MIN)"
            )
            words = transcribe(
                tmp_in.name, cfg["max_s"], bar
            )
        wave = None
        if cfg.get("studio"):
            bar.progress(0.0, text="DRAWING THE "
                                   "SOUND TIMELINE")
            wave = waveform(
                tmp_in.name,
                data["total"] / data["fps"],
            )
        cards = build_readout(data, events, words,
                              zs)
        dur = render(tmp_in.name, data, events, cfg,
                     glasses, out_path, bar, words, zs,
                     wave, cards)
        bar.progress(1.0, text="ADDING THE SOUND")
        add_sound(tmp_in.name, out_path, dur)
        bar.empty()
        with open(out_path, "rb") as f:
            video = f.read()
        frames = max(len(data["faces"]), 1)
        with_face = sum(1 for f in data["faces"] if f)
        return {
            "video": video,
            "events": events,
            "z": zs,
            "times": data["times"],
            "face_pct": with_face / frames,
            "words": words,
            "readout": cards,
        }
    finally:
        for p in (tmp_in.name, out_path):
            if os.path.exists(p):
                os.remove(p)


def shift_table(events, length):
    """Cues per second, face and voice.

    Every cue counts once for each second it
    is active. 'looks' reads don't count:
    an expression isn't a shift by itself.
    """
    secs = int(np.ceil(length)) + 1
    rows = {}
    for e in events:
        if e.get("kind") == "looks":
            continue
        who = e["person"]
        a = int(e["start_s"])
        b = int(e["start_s"] + e["dur_ms"] / 1000)
        line = rows.setdefault(who, np.zeros(secs))
        line[a:min(b, secs - 1) + 1] += 1
    return rows


def shift_moments(rows, top=5):
    """Biggest shift seconds, spread out."""
    if not rows:
        return []
    total = sum(rows.values())
    order = np.argsort(total)[::-1]
    picks = []
    for sec in order:
        if total[sec] < 1:
            break
        if all(abs(sec - p) >= 5 for p in picks):
            picks.append(int(sec))
        if len(picks) == top:
            break
    out = []
    for sec in sorted(picks):
        who = [w for w, line in rows.items()
               if line[sec] > 0]
        out.append((sec, int(total[sec]), who))
    return out


def show_shifts(res):
    length = float(res["times"][-1]) if len(
        res["times"]) else 0.0
    rows = shift_table(res["events"], length)
    if not rows:
        return
    st.markdown("### SHIFT TIMELINE")
    note("How many face and voice cues are "
         "active each second. Peaks are where "
         "someone shifts from their baseline. "
         "Play from a peak to hear what they "
         "were talking about.")
    df = pd.DataFrame({
        who: line for who, line in rows.items()
    })
    df["SECOND"] = np.arange(len(df))
    long = df.melt("SECOND", var_name="WHO",
                   value_name="CUES")
    fig = px.line(long, x="SECOND", y="CUES",
                  line_dash="WHO")
    fig = style_fig(fig)
    fig.update_traces(line_color="#ffffff")
    st.plotly_chart(fig, width="stretch")
    moments = shift_moments(rows)
    if not moments:
        return
    st.markdown("### BIGGEST SHIFTS")
    words = res.get("words") or []
    for sec, n, who in moments:
        c1, c2 = st.columns([3, 1])
        said = words_near(words, sec)
        c1.markdown(
            f"**{sec // 60}:{sec % 60:02d}** · "
            f"{n} cues · {', '.join(who)}"
            + (f"  \n_\"{said}\"_" if said else "")
        )
        if c2.button("PLAY", key=f"jump{sec}"):
            st.session_state["wl_jump"] = max(
                0, sec - 3
            )
            st.rerun()


def show_transcript(res):
    words = res.get("words") or []
    if not words:
        return
    length = float(res["times"][-1]) if len(
        res["times"]) else 0.0
    rows = shift_table(res["events"], length)
    total = sum(rows.values()) if rows else None
    lines = []
    for a, b, text in words:
        mark = ""
        if total is not None:
            lo, hi = int(a), int(b) + 1
            if total[lo:hi].max(initial=0) >= 2:
                mark = " ◆ SHIFT"
        lines.append(
            f"[{int(a) // 60}:{int(a) % 60:02d}] "
            f"{text}{mark}"
        )
    with st.expander("TRANSCRIPT (◆ = SHIFT "
                     "WHILE SAYING IT)"):
        st.text("\n".join(lines))
        st.download_button(
            "DOWNLOAD TRANSCRIPT",
            "\n".join(lines),
            file_name="we_live_transcript.txt",
        )


# ==============================
# READ-OUT (summary after a clip)
# ==============================

def _mmss(sec):
    sec = int(max(sec, 0))
    return f"{sec // 60}:{sec % 60:02d}"


def _short(au):
    """'AU4 BROW LOWER' -> 'BROW LOWER'."""
    parts = str(au).split(" ", 1)
    if parts[0].startswith("AU") and len(parts) > 1:
        return parts[1]
    return str(au)


def main_person(data):
    best, most = None, -1
    for pid, arr in data["rows"].items():
        n = int((~np.isnan(arr[:, 0])).sum())
        if n > most:
            best, most = pid, n
    return best, most


def build_readout(data, events, words, zs):
    """Plain-words summary as cards:
    [{"title": str, "lines": [str]}]."""
    times = data["times"]
    length = float(times[-1]) if len(times) else 0.0
    frames = max(len(data["faces"]), 1)
    pid, seen = main_person(data)
    cards = []

    # 1. What was read
    lines = [f"LENGTH READ: {_mmss(length)}",
             f"PEOPLE TRACKED: {len(zs)}"]
    if pid is not None:
        pct = seen / frames * 100
        lines.append(f"MAIN PERSON: P{pid}, FACE "
                     f"READ {pct:.0f}% OF THE TIME")
        if pct < 50:
            lines.append("FACE OFTEN HIDDEN, SMALL OR "
                         "TURNED AWAY: READ WITH "
                         "CAUTION")
    else:
        lines.append("NO FACE COULD BE READ")
    if data.get("rescued"):
        lines.append(f"FACE RECOVERED BY ZOOMING IN: "
                     f"{data['rescued']} TIMES")
    lines.append("NORMAL = THEIR OWN FIRST CALM "
                 "SECONDS (THE BASELINE)")
    cards.append({"title": "WHAT WAS READ",
                  "lines": lines})

    # 2. Biggest shifts, with what was said
    rows = shift_table(events, length)
    moments = shift_moments(rows, top=4)
    lines = []
    for sec, n, who in moments:
        cue = "CUE" if n == 1 else "CUES"
        lines.append(f"{_mmss(sec)}  {n} {cue}  "
                     f"{' '.join(who)}")
        said = ascii_text(words_near(words, sec, 2, 2))
        if said:
            if len(said) > 110:
                said = said[:107] + "..."
            lines.append(f'   "{said}"')
    if not lines:
        lines = ["NO CLEAR SHIFTS FROM BASELINE "
                 "WITH THESE SETTINGS"]
    cards.append({"title": "BIGGEST SHIFTS",
                  "lines": lines})

    # 3. What came up most (main person + voice)
    me = f"P{pid}" if pid is not None else None
    count = {}
    looks = {}
    for e in events:
        k = e.get("kind")
        if k == "voice":
            key = "VOICE: " + _short(e["au"])
        elif e.get("person") != me:
            continue
        elif k == "looks":
            looks[_short(e["au"])] = \
                looks.get(_short(e["au"]), 0) + 1
            continue
        elif k == "mask":
            key = "MASK HINT: " + _short(e["au"])
        else:
            key = _short(e["au"])
        count[key] = count.get(key, 0) + 1
    lines = []
    for key, n in sorted(count.items(),
                         key=lambda x: -x[1])[:6]:
        lines.append(f"{key}  x{n}")
    if looks:
        top = sorted(looks.items(),
                     key=lambda x: -x[1])[:3]
        lines.append("EXPRESSIONS SEEN: " + ", ".join(
            f"{a} x{n}" for a, n in top))
    if me in rows and length > 0:
        busy = int((rows[me] > 0).sum())
        lines.append(f"P{pid} OFF THEIR BASELINE ABOUT "
                     f"{busy / max(length, 1) * 100:.0f}"
                     f"% OF THE TIME")
    if not lines:
        lines = ["NOTHING STOOD OUT"]
    cards.append({"title": "WHAT CAME UP MOST",
                  "lines": lines})

    # 4. How to read this
    cards.append({"title": "HOW TO READ THIS", "lines": [
        "A SHIFT = A CHANGE FROM THIS PERSON'S "
        "OWN NORMAL",
        "IT IS NOT PROOF OF LYING",
        "STRESS, THE TOPIC, CAMERA ANGLE OR LIGHT "
        "CAN CAUSE IT",
        "WATCH WHAT THEY WERE SAYING AT EACH PEAK",
        "",
        "WE LIVE  //  LOOK CLOSER",
    ]})
    return cards


def readout_text(cards):
    out = ["WE LIVE // THE READ-OUT", ""]
    for c in cards:
        out.append(c["title"])
        out += [f"  {l}" if l else "" for l in
                c["lines"]]
        out.append("")
    return "\n".join(out)


def _wrap(text, font, scale, thick, max_w):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        test = (cur + " " + w).strip() if cur else w
        if cv2.getTextSize(test, font, scale,
                           thick)[0][0] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def card_image(card, w, h):
    """Black card, white sign title,
    white block text: They Live style."""
    img = np.zeros((h, w, 3), np.uint8)
    font = cv2.FONT_HERSHEY_DUPLEX
    u = max(w / 1000.0, h / 1500.0)
    pad = int(40 * u)
    # Title sign
    ts = 1.5 * u
    tt = max(2, int(3 * u))
    (tw, th), _ = cv2.getTextSize(card["title"], font,
                                  ts, tt)
    sh = th + int(36 * u)
    cv2.rectangle(img, (pad, pad),
                  (w - pad, pad + sh), (255, 255, 255),
                  -1)
    cv2.putText(img, card["title"],
                (pad + int(20 * u),
                 pad + sh - int(18 * u)),
                font, ts, (0, 0, 0), tt, cv2.LINE_AA)
    # Body
    bs = 0.75 * u
    bt = max(1, int(1.6 * u))
    y = pad + sh + int(55 * u)
    step = int(42 * u)
    for line in card["lines"]:
        for part in _wrap(ascii_text(line), font, bs,
                          bt, w - 2 * pad - 10):
            if y > h - pad:
                break
            cv2.putText(img, part, (pad, y), font, bs,
                        (255, 255, 255), bt,
                        cv2.LINE_AA)
            y += step
    cv2.rectangle(img, (8, 8), (w - 9, h - 9),
                  (255, 255, 255), 2)
    return img


def write_cards(writer, cards, shape, fps, secs=5.0):
    h, w = shape[:2]
    n = int(fps * secs)
    for card in cards:
        frame = cv2.cvtColor(card_image(card, w, h),
                             cv2.COLOR_BGR2RGB)
        for _ in range(n):
            writer.append_data(frame)


def show_readout(res):
    cards = res.get("readout")
    if not cards:
        return
    st.markdown("### THE READ-OUT")
    note("A plain-words summary. The same cards "
         "play at the end of the downloaded video.")
    for c in cards:
        st.markdown(f"**{c['title']}**")
        st.text("\n".join(c["lines"]))
    st.download_button(
        "DOWNLOAD THE READ-OUT",
        readout_text(cards),
        file_name="we_live_readout.txt",
        key="wl_dl_readout",
    )


def show_results(res, cfg):
    st.markdown("### THE REVEAL")
    st.video(res["video"],
             start_time=st.session_state.get(
                 "wl_jump", 0))
    st.download_button(
        "DOWNLOAD THE VIDEO",
        res["video"],
        file_name="we_live_reveal.mp4",
        mime="video/mp4",
        type="primary",
        width="stretch",
        key="wl_dl_reveal",
    )
    show_readout(res)
    m1, m2, m3 = st.columns(3)
    m1.metric("PEOPLE", len(res["z"]))
    m2.metric("FLAGS", len(res["events"]))
    m3.metric("FACE FOUND",
              f"{res['face_pct'] * 100:.0f}%")
    df = pd.DataFrame(res["events"])
    if df.empty:
        note("No brief spikes found with these "
             "settings.")
    else:
        df["who"] = df["person"] + " " + df["code"]
        df["size"] = df["peak_z"].clip(lower=2.0)
        st.markdown("### TIMELINE")
        fig = px.scatter(
            df, x="start_s", y="who",
            size="size", symbol="person",
            hover_data=["dur_ms"],
            labels={"start_s": "SECONDS",
                    "who": "PERSON / ACTION UNIT"},
        )
        st.plotly_chart(style_fig(fig),
                        width="stretch")
        st.markdown("### FLAGS")
        show = df[["start_s", "person", "au",
                   "dur_ms", "peak_z"]]
        st.dataframe(show, width="stretch",
                     hide_index=True)
        st.download_button(
            "DOWNLOAD CSV",
            show.to_csv(index=False),
            file_name="we_live_flags.csv",
            mime="text/csv",
        )
    show_shifts(res)
    show_transcript(res)
    st.markdown("### ONE PERSON OVER TIME")
    pids = sorted(res["z"])
    c1, c2 = st.columns(2)
    pid = c1.selectbox(
        "PERSON", pids,
        format_func=lambda p: f"P{p}",
    )
    pick = c2.selectbox("ACTION UNIT", AU_NAMES)
    j = AU_NAMES.index(pick)
    line = pd.DataFrame({
        "SECONDS": res["times"],
        "Z": res["z"][pid][:, j],
    })
    fig2 = px.line(line, x="SECONDS", y="Z")
    fig2.add_hline(y=cfg["thr"], line_dash="dash",
                   line_color="#ffffff")
    fig2 = style_fig(fig2)
    fig2.update_traces(line_color="#ffffff")
    st.plotly_chart(fig2, width="stretch")


def page_upload():
    sign("UPLOAD", "A CLIP FROM YOUR GLASSES")
    cfg, glasses = flag_settings(live=False)
    consent = st.checkbox(
        "Everyone in this clip agreed to be "
        "analyzed."
    )
    up = st.file_uploader(
        "VIDEO (MP4 / MOV)",
        type=["mp4", "mov", "m4v"],
    )
    note("Nothing is saved. The clip is deleted "
         "right after it is read.")
    ready = bool(up and consent)
    if st.button("ANALYZE", disabled=not ready):
        st.session_state["wl_jump"] = 0
        st.session_state["wl_result"] = run_upload(
            up, cfg, glasses
        )
    res = st.session_state.get("wl_result")
    if res:
        show_results(res, cfg)


# ==============================
# RECORDINGS
# ==============================

class LiveRecorder:
    """Saves live frames (and sound) as they
    happen, then builds an MP4 on demand.

    Everything is on disk the moment it is
    shown, so a stream that ends abruptly
    still leaves a full recording.
    """

    FPS_CAP = 15

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="welive_rec_")
        self.lock = threading.Lock()
        self.n = 0
        self.t0 = None
        self.t_end = None
        self.last = 0.0
        self.sr = None
        self.pcm = os.path.join(self.dir, "sound.pcm")
        self.built = False

    def add_frame(self, bgr):
        now = time.time()
        with self.lock:
            if now - self.last < 1 / self.FPS_CAP:
                return
            self.last = now
            if self.t0 is None:
                self.t0 = now
            name = os.path.join(self.dir,
                                f"{self.n:06d}.jpg")
            self.n += 1
            self.t_end = now
        cv2.imwrite(name, bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

    def add_audio(self, frame):
        mono, sr = audio_frame_to_mono(frame)
        self.sr = sr
        with open(self.pcm, "ab") as f:
            f.write(mono.astype(np.float32).tobytes())

    def build(self, out_path):
        """Join the saved frames into an MP4."""
        if self.n < 2:
            return False
        span = max((self.t_end or 0) - (self.t0 or 0),
                   0.5)
        fps = max(1.0, min(self.n / span, 30.0))
        exe = shutil.which("ffmpeg")
        if not exe:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [exe, "-y", "-loglevel", "error",
               "-framerate", f"{fps:.3f}",
               "-i", os.path.join(self.dir, "%06d.jpg")]
        sound = (self.sr and os.path.exists(self.pcm)
                 and os.path.getsize(self.pcm) > 1000)
        if sound:
            cmd += ["-f", "f32le", "-ar", str(self.sr),
                    "-ac", "1", "-i", self.pcm]
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p"]
        if sound:
            cmd += ["-c:a", "aac", "-shortest"]
        cmd += [out_path]
        res = subprocess.run(cmd, capture_output=True,
                             timeout=600)
        self.built = res.returncode == 0
        return self.built

    def clear(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def recorder_for(key, record):
    """This session's live recorder for a mode:
    a fresh one each time RECORD starts."""
    k = f"wl_lrec_{key}"
    rec = st.session_state.get(k)
    if not record:
        return None
    if rec is None or rec.built:
        if rec is not None:
            rec.clear()
        rec = LiveRecorder()
        st.session_state[k] = rec
    return rec


def finish_recording(key, path):
    """Build the MP4 once the stream stops."""
    rec = st.session_state.get(f"wl_lrec_{key}")
    if rec is None or rec.built or rec.n < 2:
        return
    with st.spinner("SAVING YOUR RECORDING"):
        if not rec.build(path):
            st.error("COULDN'T SAVE THE RECORDING.")


def rec_path(key):
    """One temp file per session and mode."""
    k = f"wl_rec_{key}"
    if k not in st.session_state:
        name = f"welive_{uuid.uuid4().hex}.mp4"
        st.session_state[k] = os.path.join(
            tempfile.gettempdir(), name
        )
    return st.session_state[k]


def show_recording(path):
    """Play, download or delete a recording."""
    if not os.path.exists(path):
        return
    if os.path.getsize(path) < 1000:
        return
    st.markdown("### YOUR RECORDING")
    with open(path, "rb") as f:
        data = f.read()
    st.video(data)
    c1, c2 = st.columns(2)
    c1.download_button(
        "DOWNLOAD RECORDING", data,
        file_name="we_live_recording.mp4",
        mime="video/mp4",
    )
    if c2.button("DELETE RECORDING"):
        os.remove(path)
        st.rerun()


# ==============================
# PAGE: LIVE CAMERA
# ==============================

CAMERAS = {
    "COMPUTER WEBCAM": {},
    "PHONE BACK": {
        # "exact" makes the phone obey. A plain
        # value is only a hint and gets ignored.
        "facingMode": {"exact": "environment"},
    },
    "PHONE FRONT": {"facingMode": "user"},
}


def page_live():
    sign("LIVE CAMERA", "COMPUTER OR PHONE")
    cfg, glasses = flag_settings(live=True)
    cam = st.radio(
        "CAMERA", list(CAMERAS), horizontal=True
    )
    consent = st.checkbox(
        "The people on camera agreed to be "
        "analyzed."
    )
    note("Each person needs a few calm seconds "
         "for their baseline. Frames are not "
         "saved unless you record.")
    if not consent:
        return
    mpath = model_path()
    if "wl_live" not in st.session_state:
        st.session_state["wl_live"] = LiveProcessor(
            mpath, cfg
        )
    proc = st.session_state["wl_live"]
    record = st.toggle(
        "RECORD", value=False,
        help="Records the video with the "
             "overlay. Turn on before START.",
    )
    proc.set_cfg(cfg, glasses, record)
    proc.recorder = recorder_for("live", record)
    if st.button("RESET BASELINES"):
        proc.reset()
    path = rec_path("live")

    def callback(frame):
        img = frame.to_ndarray(format="bgr24")
        out = proc.process(img)
        return av.VideoFrame.from_ndarray(
            out, format="bgr24"
        )

    # Ask for a sharp picture so faces
    # across the room have enough detail.
    video = {
        "width": {"ideal": 1280},
        "height": {"ideal": 720},
    }
    video.update(CAMERAS[cam])
    note("After switching camera, tap START "
         "again.")
    config, relay = rtc_config()
    relay_help(relay)
    slug = cam.replace(" ", "-").lower()
    ctx = webrtc_streamer(
        key=f"we-live-{slug}-{int(record)}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=config,
        media_stream_constraints={
            "video": video,
            "audio": False,
        },
        video_frame_callback=callback,
        async_processing=True,
    )
    if record:
        note("Recording while live. Tap STOP to "
             "finish, then download below.")
    if not ctx.state.playing:
        proc.recorder = None
        finish_recording("live", path)
        show_recording(path)


# ==============================
# PAGE: BROWSER
# ==============================

VIDEO_EXT = (".mp4", ".webm", ".mov", ".m4v",
             ".mkv", ".m3u8", ".ts")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")
UA = ("Mozilla/5.0 (X11; Linux x86_64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")
# Video only, up to 720p. Live feeds use
# HLS, which pipes cleanly.
YT_FORMAT = (
    "best[height<=720][protocol^=m3u8]"
    "/bv*[height<=720][ext=mp4]"
    "/b[height<=720]/bv*/b"
)


def ytdlp_cmd():
    """yt-dlp command, with Deno for YouTube.

    YouTube needs a JavaScript runtime to
    unlock its streams. The 'deno' pip
    package ships one.
    """
    cmd = [sys.executable, "-m", "yt_dlp",
           "--no-playlist", "--no-warnings",
           "--socket-timeout", "20"]
    try:
        from deno import find_deno_bin

        cmd += ["--js-runtimes",
                f"deno:{find_deno_bin()}"]
    except Exception:
        pass
    return cmd


RESOLVE_WAIT = 45
IS_WINDOWS = os.name == "nt"


def group_kwargs():
    """Start a process in its own group, so
    stopping it also stops what it starts."""
    if IS_WINDOWS:
        return {"creationflags":
                subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(proc):
    """Stop a process and everything it ran
    (works on Linux, Mac and Windows)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID",
                 str(proc.pid)],
                capture_output=True, timeout=10,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class PeekedPipe(io.RawIOBase):
    """A pipe whose first bytes were already
    read while waiting (Windows can't wait on
    pipes any other way)."""

    def __init__(self, first, pipe):
        self.first = first
        self.pipe = pipe

    def readable(self):
        return True

    def readinto(self, b):
        if self.first:
            n = min(len(b), len(self.first))
            b[:n] = self.first[:n]
            self.first = self.first[n:]
            return n
        data = self.pipe.read1(len(b))
        n = len(data)
        b[:n] = data
        return n


def _quiet_wait(proc, limit, beat):
    """Wait for a process, checking in every
    second so the app stays responsive."""
    t0 = time.time()
    while proc.poll() is None:
        waited = time.time() - t0
        if waited > limit:
            return False
        if beat:
            beat(int(waited))
        time.sleep(1)
    return True


def resolve_link(url, beat=None, fmt=None):
    """What kind of link is this?

    Returns (kind, title, is_live, info_path).
    kind: "direct" video, "image", or "page"
    (a site like YouTube that yt-dlp reads).
    """
    low = url.lower().split("?")[0]
    if url.startswith(("rtmp://", "rtsp://")):
        return "direct", url, True, None
    if low.endswith(VIDEO_EXT):
        return "direct", url, False, None
    if low.endswith(IMAGE_EXT):
        return "image", url, False, None
    cache = st.session_state.setdefault(
        "wl_links_v2", {}
    )
    fmt = fmt or YT_FORMAT
    key = f"{fmt}|{url}"
    hit = cache.get(key)
    try:
        if (time.time() - hit[0] < 600
                and len(hit[1]) == 4
                and os.path.exists(hit[1][3])):
            return hit[1]
    except (TypeError, IndexError):
        pass
    cmd = ytdlp_cmd() + [
        "-J", "-f", fmt, url,
    ]
    out = tempfile.TemporaryFile()
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        cmd, stdout=out, stderr=err,
        **group_kwargs(),
    )
    try:
        if not _quiet_wait(proc, RESOLVE_WAIT, beat):
            raise TimeoutError(
                f"No answer from the site after "
                f"{RESOLVE_WAIT}s."
            )
        out.seek(0)
        err.seek(0)
        text = out.read().decode(errors="ignore")
        msg = err.read().decode(errors="ignore")
        if proc.returncode != 0 or not text:
            lines = [x for x in msg.splitlines()
                     if "ERROR" in x] or \
                msg.strip().splitlines()
            raise ValueError(
                lines[-1] if lines
                else "No playable video found."
            )
        info = json.loads(text)
        # Save what yt-dlp found, so the
        # download can start right away
        # without looking it all up again.
        fd, info_path = tempfile.mkstemp(
            suffix=".info.json"
        )
        with os.fdopen(fd, "w") as f:
            f.write(text)
    finally:
        if proc.poll() is None:
            kill_tree(proc)
            proc.wait()
        out.close()
        err.close()
    title = info.get("title") or url
    live = bool(info.get("is_live"))
    if live:
        title = "LIVE: " + title
    result = ("page", title, live, info_path)
    cache[key] = (time.time(), result)
    return result


FIRST_WAIT = 60
FREEZE_S = 15


def seek_to(container, start):
    """Jump to a time (seconds), if asked."""
    if start and start > 0:
        try:
            container.seek(int(start * 1_000_000))
        except Exception:
            pass


class Source:
    """An open video, direct or through yt-dlp."""

    def __init__(self, url, kind, beat=None,
                 info=None, start=0):
        self.proc = None
        self.log = None
        self.container = None
        if kind == "direct":
            self.container = av.open(
                url, timeout=20,
                options={"rw_timeout": "20000000"},
            )
            seek_to(self.container, start)
            return
        # Fast path: open the video's own web
        # address, found by the lookup.
        found = direct_url(info)
        if found:
            if beat:
                beat(0)
            try:
                self.container = av.open(
                    found[0], timeout=20,
                    options=_header_opts(found[1]),
                )
                seek_to(self.container, start)
                return
            except Exception:
                self.container = None
        # yt-dlp downloads the stream and
        # pipes it to us as it arrives.
        self.log = tempfile.TemporaryFile()
        cmd = ytdlp_cmd() + [
            "-q", "-f", YT_FORMAT,
            "--hls-use-mpegts", "-o", "-",
        ]
        if start:
            cmd += ["--download-sections",
                    f"*{start}-inf"]
        if info and os.path.exists(info):
            cmd += ["--load-info-json", info]
        else:
            cmd += [url]
        # Own process group, so stopping it
        # also stops the FFmpeg it starts.
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE,
            stderr=self.log, **group_kwargs(),
        )
        # Wait for the first bytes, but not
        # forever: give up with a reason. A
        # helper thread reads them, which works
        # on every system.
        got = {}

        def first_read():
            try:
                got["data"] = self.proc.stdout.read1(
                    65536
                )
            except Exception:
                got["data"] = b""

        reader = threading.Thread(
            target=first_read, daemon=True
        )
        reader.start()
        t0 = time.time()
        while time.time() - t0 < FIRST_WAIT:
            reader.join(1.0)
            if not reader.is_alive():
                break
            if beat:
                beat(int(time.time() - t0))
        ready = bool(got.get("data"))
        if not ready:
            why = self.error_text()
            self.close()
            raise TimeoutError(
                "No video arrived. "
                f"{why}".strip()
            )
        # Reading the format can stall too,
        # so it gets its own time limit.
        timer = threading.Timer(FIRST_WAIT, self.kill)
        timer.start()
        try:
            pipe = io.BufferedReader(
                PeekedPipe(got["data"], self.proc.stdout)
            )
            self.container = av.open(
                pipe, timeout=30,
                options={
                    "probesize": "2000000",
                    "analyzeduration": "4000000",
                },
            )
        finally:
            timer.cancel()

    def error_text(self):
        """yt-dlp's own error, if it had one."""
        if self.log is None:
            return ""
        if self.proc is not None:
            # Give it a moment to write why.
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        self.log.seek(0)
        lines = self.log.read().decode(
            errors="ignore"
        ).strip().splitlines()
        errs = [x for x in lines if "ERROR" in x]
        if errs:
            return errs[-1]
        return lines[-1] if lines else ""

    def kill(self):
        """Stop yt-dlp and everything it runs."""
        kill_tree(self.proc)

    def close(self):
        self.kill()
        try:
            if self.container is not None:
                self.container.close()
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self.log is not None:
            self.log.close()


def fetch_image(url):
    req = urllib.request.Request(
        url, headers={"User-Agent": UA}
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = np.frombuffer(r.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("That link is not an image.")
    return img


def show_image(url, cfg, glasses, mpath):
    """One still image through the lens."""
    bgr = fit(fetch_image(url), cfg["detail"])
    if cfg["boost"]:
        bgr = boost(bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Stills get the deepest face search.
    finder = FaceFinder(mpath, cfg["faces"], 3)
    found = finder.find(rgb, 0)
    finder.close()
    people = [
        {"id": i + 1, "pts": pts}
        for i, (pts, _) in enumerate(found)
    ]
    out = draw_room(bgr, people, glasses)
    st.image(out, channels="BGR", width="stretch")


class Player:
    """Plays sources live through the lens.

    Keeps pace with the video. If reading
    falls behind, it skips frames to stay
    live instead of drifting late. The
    clock carries on across reconnects.
    """

    def __init__(self, proc, record, path,
                 keep=None):
        self.keep = keep
        self.proc = proc
        self.record = record
        self.path = path
        self.view = st.empty()
        self.info = st.empty()
        self.writer = None
        self.clock = 0.0
        self.seen = 0
        self.skipped = 0
        self.frozen = False
        self.last_frame = time.time()
        self.last_draw = 0.0

    def _watchdog(self, src, done):
        """Kill a feed that freezes mid-stream,
        so the player can reconnect."""
        while not done.wait(2):
            if time.time() - self.last_frame > FREEZE_S:
                self.frozen = True
                src.kill()
                return

    def play(self, src):
        """Returns how many frames it showed."""
        self.last_frame = time.time()
        self.frozen = False
        done = threading.Event()
        dog = threading.Thread(
            target=self._watchdog, args=(src, done),
            daemon=True,
        )
        dog.start()
        try:
            return self._play(src)
        finally:
            done.set()

    def _play(self, src):
        c = src.container
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        fps = float(vs.average_rate or 30)
        if fps <= 0 or fps > 120:
            fps = 30.0
        t_wall = time.time()
        start = self.clock
        first = None
        shown = 0
        last_show = time.time()
        for n, frame in enumerate(c.decode(vs)):
            if self.keep and n % 10 == 0:
                self.keep()
            self.last_frame = time.time()
            if frame.pts is not None and vs.time_base:
                vt = float(frame.pts * vs.time_base)
            else:
                vt = n / fps
            if first is None:
                first = vt
            vt -= first
            self.clock = start + vt
            self.seen += 1
            now = time.time()
            lag = (now - t_wall) - vt
            if lag > 2.0:
                # Hopelessly behind: reset the
                # clock to now instead of
                # skipping forever.
                t_wall = now - vt
                lag = 0.0
            if lag > 0.25 and now - last_show < 1.0:
                self.skipped += 1
                continue
            if lag < 0:
                time.sleep(min(-lag, 0.5))
            # Always shows at least about one
            # frame a second, even when slow.
            self._show(frame, fps)
            last_show = time.time()
            shown += 1
        return shown

    def _show(self, frame, fps):
        bgr = frame.to_ndarray(format="bgr24")
        out = self.proc.process(
            bgr, int(self.clock * 1000)
        )
        if self.record:
            if self.writer is None:
                self.writer = make_writer(
                    self.path, fps
                )
            self.writer.append_data(
                cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            )
        # Send at most ~12 light JPEG frames a
        # second, so the phone keeps up.
        now = time.time()
        if now - self.last_draw >= 1 / 12:
            self.last_draw = now
            self.view.image(
                fit(out, 720), channels="BGR",
                width="stretch",
                output_format="JPEG",
            )
        self.drawn = getattr(self, "drawn", 0) + 1
        if self.drawn % 10 == 1:
            pct = 100 * self.skipped / max(self.seen, 1)
            self.info.caption(
                f"LIVE  ·  {self.clock:.0f}S IN  ·  "
                f"{self.seen} FRAMES IN, "
                f"{pct:.0f}% SKIPPED TO STAY LIVE"
            )

    def close(self):
        if self.writer is not None:
            self.writer.close()


def run_link(url, kind, live, proc, record, path,
             info=None, keep=None, start=0):
    """Play a link, reconnecting live feeds."""
    status = st.empty()
    player = Player(proc, record, path, keep)
    tries = 3 if live else 1
    try:
        for attempt in range(tries):
            src = None
            err = ""
            shown = 0
            try:
                tag = (f" (TRY {attempt + 1} OF {tries})"
                       if attempt else "")

                def beat(sec, tag=tag):
                    if keep:
                        keep()
                    status.caption(
                        f"CONNECTING TO THE VIDEO{tag}"
                        f"  ·  {sec}S"
                    )

                beat(0)
                # First try reuses the lookup.
                # Retries look it up fresh.
                src = Source(url, kind, beat,
                             info if attempt == 0
                             else None,
                             start=start)
                status.caption("WAITING FOR THE FIRST PICTURE")
                shown = player.play(src)
                status.empty()
            except (av.error.FFmpegError, OSError,
                    TimeoutError) as e:
                err = str(e)
            finally:
                if src is not None:
                    if not shown:
                        detail = src.error_text()
                        err = detail or err
                    src.close()
            if not live and shown and not player.frozen:
                st.markdown("### END OF VIDEO")
                return
            if player.frozen and not err:
                err = "The feed froze."
            if attempt < tries - 1:
                st.toast("FEED DROPPED. RECONNECTING.")
                time.sleep(2)
        msg = "THE STREAM STOPPED."
        if err:
            msg += f" {err[:200]}"
        st.error(msg)
        note("If YouTube says to sign in or that "
             "you're a bot, it is blocking this "
             "server. Try another channel, or "
             "download the clip and use UPLOAD.")
    finally:
        player.close()


def parse_time(text):
    """'1:15:00', '45:30', '90', '1h2m3s' ->
    seconds, or 0 if it can't tell."""
    text = (text or "").strip().lower()
    if not text:
        return 0
    if ":" in text:
        try:
            parts = [float(x) for x in text.split(":")]
        except ValueError:
            return 0
        sec = 0.0
        for x in parts:
            sec = sec * 60 + x
        return int(sec)
    m = re.fullmatch(
        r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?", text
    )
    if m and any(m.groups()):
        h, mi, se = (int(g or 0) for g in m.groups())
        return h * 3600 + mi * 60 + se
    return 0


def start_from_link(url):
    """The t= or start= time in a link."""
    q = urllib.parse.urlparse(url or "")
    params = urllib.parse.parse_qs(q.query)
    for key in ("t", "start"):
        if key in params:
            return parse_time(params[key][0])
    if q.fragment.startswith("t="):
        return parse_time(q.fragment[2:])
    return 0


def page_browser():
    sign("BROWSER", "ANY LINK THROUGH THE LENS")
    cfg, glasses = flag_settings(live=True)
    url = st.text_input(
        "TYPE OR PASTE A LINK",
        placeholder="https://www.youtube.com/"
                    "@SkyNews/live",
    )
    start_txt = st.text_input(
        "START AT (OPTIONAL)",
        placeholder="e.g. 1:15:00 or 45:30",
        help="Skip into a long video. A YouTube "
             "link with &t= in it starts there "
             "on its own.",
    )
    note("Live news, debates, YouTube, social "
         "video, a livestream, a video file or "
         "an image. Some sites block servers, so "
         "not every link will play.")
    note("Changing a setting restarts the "
         "video. Live feeds just pick up live.")
    ok = st.checkbox(
        "I'll use this on public broadcasts or "
        "people who agreed to it."
    )
    sound = st.toggle(
        "SOUND", value=True,
        help="Plays picture and sound together. "
             "Turn off for the simpler silent "
             "player.",
    )
    record = st.toggle("RECORD", value=False)
    running = st.toggle("PLAY", value=False,
                        disabled=not (url and ok))
    path = rec_path("browser")
    if not running:
        _sound_reset(
            st.session_state.get("wl_sound", {})
        )
        held = st.session_state.get("wl_sound_proc")
        if held is not None:
            held[1].recorder = None
        finish_recording("browser", path)
        show_recording(path)
        return
    url = url.strip()
    start = parse_time(start_txt) or start_from_link(url)
    if start:
        st.caption(f"STARTING AT {start // 3600}:"
                   f"{start % 3600 // 60:02d}:"
                   f"{start % 60:02d}")
    if sound:
        _browse(url, cfg, glasses, record, path,
                start=start,
                sound=True)
        return
    gate = stream_gate()
    token = gate.take(session_id())
    if token is None:
        st.warning("SOMEONE ELSE IS STREAMING ON "
                   "THIS APP RIGHT NOW. TRY AGAIN "
                   "IN ABOUT 20 SECONDS.")
        return

    def keep():
        if not gate.keep(token):
            raise Superseded()

    try:
        _browse(url, cfg, glasses, record, path,
                keep=keep, start=start)
    except Superseded:
        pass
    finally:
        gate.release(token)


class Superseded(Exception):
    """A newer Play took over this stream."""


class StreamGate:
    """One silent-player stream at a time.

    Your own new Play takes over from your
    old stream at once. A stream that stops
    checking in for 20 s is let go, so a
    stuck leftover can never block the app.
    """

    STALE = 20

    def __init__(self):
        self.lock = threading.Lock()
        self.owner = None
        self.beat = 0.0
        self.token = 0

    def take(self, sid):
        with self.lock:
            now = time.time()
            if (self.owner is None
                    or self.owner == sid
                    or now - self.beat > self.STALE):
                self.token += 1
                self.owner = sid
                self.beat = now
                return self.token
            return None

    def keep(self, token):
        """Still ours? Also counts as a check-in."""
        with self.lock:
            if token != self.token:
                return False
            self.beat = time.time()
            return True

    def release(self, token):
        with self.lock:
            if token == self.token:
                self.owner = None


@st.cache_resource
def stream_gate():
    return StreamGate()


def session_id():
    try:
        from streamlit.runtime.scriptrunner import (
            get_script_run_ctx,
        )

        return get_script_run_ctx().session_id
    except Exception:
        return st.session_state.setdefault(
            "wl_sid", uuid.uuid4().hex
        )


# Picture AND sound together, so the
# player streams like a video call.
SOUND_FORMAT = (
    "best[height<=480][protocol^=m3u8]"
    "[acodec!=none]"
    "/b[height<=480][acodec!=none][vcodec!=none]"
    "/best[height<=720][protocol^=m3u8]"
    "[acodec!=none]"
    "/b[acodec!=none][vcodec!=none]/b"
)


def _sound_source(url, kind, info, state, start=0):
    """Open the link as a player with sound.

    Runs when the stream starts. Direct
    links open straight away; pages go
    through yt-dlp, piped in as it arrives.
    """
    from aiortc.contrib.media import MediaPlayer

    _sound_stop(state)
    if kind == "direct":
        return _seek_player(MediaPlayer(
            url, timeout=20,
            options={"rw_timeout": "20000000"},
        ), start)
    # Fast path: if the lookup already found
    # a stream with sound (like CBS live),
    # play its address directly.
    direct = _direct_with_sound(info)
    if direct:
        stream, headers = direct
        opts = _header_opts(headers)
        try:
            return _seek_player(MediaPlayer(
                stream, timeout=20, options=opts
            ), start)
        except Exception:
            pass
    # Use the download that was started and
    # checked before the video box opened.
    ready = state.pop("ready", None)
    if ready is None:
        ready = _start_pipe(url, info, start, None)
    state["proc"] = ready["proc"]
    state["log"] = ready["log"]
    pipe = io.BufferedReader(
        PeekedPipe(ready["first"], ready["proc"].stdout)
    )
    return MediaPlayer(pipe, timeout=20)


def _sound_cmd(url, info, start):
    cmd = ytdlp_cmd() + [
        "-q", "-f", SOUND_FORMAT,
        "--hls-use-mpegts", "-o", "-",
    ]
    if start:
        cmd += ["--download-sections", f"*{start}-inf"]
    if info and os.path.exists(info):
        cmd += ["--load-info-json", info]
    else:
        cmd += [url]
    return cmd


def _start_pipe(url, info, start, beat):
    """Start the download and wait for real
    video, with a time limit and a reason
    if none comes."""
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        _sound_cmd(url, info, start),
        stdout=subprocess.PIPE, stderr=log,
        **group_kwargs(),
    )
    got = {}

    def first_read():
        try:
            got["data"] = proc.stdout.read1(65536)
        except Exception:
            got["data"] = b""

    reader = threading.Thread(target=first_read,
                              daemon=True)
    reader.start()
    t0 = time.time()
    while time.time() - t0 < FIRST_WAIT:
        reader.join(1.0)
        if not reader.is_alive():
            break
        if beat:
            beat(int(time.time() - t0))
    if got.get("data"):
        return {"proc": proc, "log": log,
                "first": got["data"],
                "key": (url, start)}
    kill_tree(proc)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    log.seek(0)
    lines = log.read().decode(
        errors="ignore").splitlines()
    log.close()
    errs = [x for x in lines if "ERROR" in x]
    why = (errs or lines or [""])[-1]
    raise RuntimeError(
        f"No video arrived. {why}".strip()
    )


def _sound_reset(state):
    """Stop everything, the waiting
    download included."""
    _sound_stop(state)
    ready = state.pop("ready", None)
    if ready:
        kill_tree(ready["proc"])
        try:
            ready["log"].close()
        except Exception:
            pass


def direct_url(info, need_sound=False):
    """(url, headers) from the saved lookup.

    The player opens this web address itself
    and can jump to the parts it needs, so a
    long video starts at once instead of
    being piped from the start.
    """
    if not info or not os.path.exists(info):
        return None
    try:
        with open(info) as f:
            data = json.load(f)
    except Exception:
        return None
    if data.get("requested_formats"):
        return None
    url = data.get("url")
    if not url:
        return None
    if data.get("vcodec") == "none":
        return None
    if need_sound and data.get("acodec") == "none":
        return None
    return url, dict(data.get("http_headers") or {})


def _seek_player(player, start):
    """Jump a MediaPlayer ahead before it
    starts playing."""
    if start:
        box = getattr(player, "_MediaPlayer__container",
                      None)
        if box is not None:
            seek_to(box, start)
    return player


def _direct_with_sound(info):
    return direct_url(info, need_sound=True)


def _header_opts(headers):
    opts = {"rw_timeout": "20000000",
            "reconnect": "1",
            "reconnect_streamed": "1",
            "reconnect_delay_max": "5"}
    if headers:
        opts["headers"] = "".join(
            f"{k}: {v}\r\n" for k, v in headers.items()
        )
    return opts


def _sound_stop(state):
    """Stop yt-dlp and the FFmpeg it runs."""
    proc = state.pop("proc", None)
    if proc is not None and proc.poll() is None:
        kill_tree(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    log = state.pop("log", None)
    if log is not None:
        log.seek(0)
        lines = log.read().decode(
            errors="ignore"
        ).splitlines()
        errs = [x for x in lines if "ERROR" in x]
        state["last_error"] = errs[-1] if errs else ""
        log.close()


def _sound_box(slug, record, start, config,
               factory, callback, hear):
    """The video-call style player box."""
    return webrtc_streamer(
        key=f"wl-sound-{slug}-{int(record)}-{start}",
        mode=WebRtcMode.RECVONLY,
        rtc_configuration=config,
        media_stream_constraints={
            "video": True,
            "audio": True,
        },
        player_factory=factory,
        video_html_attrs={
            "autoPlay": True,
            "controls": True,
            "playsInline": True,
            "style": {"width": "100%"},
        },
        video_frame_callback=callback,
        audio_frame_callback=hear,
        async_processing=True,
    )


def _sound_play(url, kind, live, info, proc,
                record, path, start=0):
    """Stream the link with sound, through the
    lens, like a video call."""
    state = st.session_state.setdefault(
        "wl_sound", {}
    )

    def factory():
        return _sound_source(url, kind, info, state,
                             start)

    def callback(frame):
        img = frame.to_ndarray(format="bgr24")
        out = proc.process(img)
        return av.VideoFrame.from_ndarray(
            out, format="bgr24"
        )

    def hear(frame):
        try:
            proc.hear(frame)
        except Exception:
            pass
        return frame

    proc.recorder = recorder_for("browser", record)
    need_pipe = (kind != "direct"
                 and not _direct_with_sound(info))
    running = state.get("proc")
    running = running is not None and \
        running.poll() is None
    ready = state.get("ready")
    if ready and (ready["key"] != (url, start)
                  or ready["proc"].poll() is not None):
        _sound_reset(state)
        ready = None
    if need_pipe and not running and ready is None:
        wait = st.empty()

        def beat(sec):
            wait.caption(f"GETTING THE VIDEO READY  ·  "
                         f"{sec}S")

        try:
            beat(0)
            state["ready"] = _start_pipe(
                url, info, start, beat
            )
        except RuntimeError as e:
            wait.empty()
            st.error(f"CAN'T PLAY THIS WITH SOUND. "
                     f"{str(e)[:200]}")
            note("If it mentions signing in or a bot, "
                 "the site is blocking this server. "
                 "Try another link, turn SOUND off, "
                 "or run the app on your laptop.")
            return
        wait.empty()
    config, relay = rtc_config()
    relay_help(relay)
    note("Tap START on the video box. If it's "
         "quiet, tap the speaker icon.")
    slug = abs(hash(url)) % 10 ** 8
    try:
        ctx = _sound_box(slug, record, start, config,
                         factory, callback, hear)
    except Exception as e:
        _sound_reset(state)
        st.error("THE VIDEO COULDN'T START. "
                 f"{str(e)[:200]}")
        note("Press PLAY again, or turn SOUND off "
             "for the silent player.")
        return
    if ctx.state.playing:
        note("No picture after 30 seconds? Turn "
             "SOUND off above for the silent "
             "player.")
    else:
        _sound_stop(state)
        proc.recorder = None
        err = state.get("last_error")
        if err:
            st.error(f"THE STREAM STOPPED. {err[:200]}")
        finish_recording("browser", path)
        show_recording(path)


def _browse(url, cfg, glasses, record, path,
            sound=False, keep=None, start=0):
    finding = st.empty()

    def beat(sec):
        if keep:
            keep()
        finding.caption(
            f"FINDING THE VIDEO  ·  {sec}S"
        )

    try:
        beat(0)
        kind, title, live, info = resolve_link(
            url, beat,
            SOUND_FORMAT if sound else YT_FORMAT,
        )
    except Exception as e:
        finding.empty()
        st.error("CAN'T OPEN THAT LINK. "
                 f"{str(e)[:200]}")
        return
    finding.empty()
    st.markdown(f"**{title}**")
    mpath = model_path()
    if kind == "image":
        try:
            show_image(url, cfg, glasses, mpath)
        except Exception as e:
            st.error(f"CAN'T LOAD THAT IMAGE. {e}")
        return
    # Read faces at 640 wide for speed on
    # the free server.
    cfg = dict(cfg, detail=min(cfg["detail"], 640))
    if sound:
        # Lighter work so the picture keeps
        # up with the sound.
        cfg = dict(cfg, detail=min(cfg["detail"], 480),
                   budget=True)
        # The sound player keeps running
        # across page reruns, so it keeps
        # one face model per link.
        held = st.session_state.get("wl_sound_proc")
        if held is None or held[0] != url:
            if held is not None:
                held[1].finder.close()
            held = (url, LiveProcessor(mpath, cfg))
            st.session_state["wl_sound_proc"] = held
        proc = held[1]
        proc.set_cfg(cfg, glasses, record)
    else:
        # Every play gets a fresh face model,
        # because its clock must only go
        # forward.
        old = st.session_state.pop(
            "wl_browser", None
        )
        if old is not None:
            old.finder.close()
        proc = LiveProcessor(mpath, cfg)
        proc.set_cfg(cfg, glasses, record)
        st.session_state["wl_browser"] = proc
    if sound:
        _sound_play(url, kind, live, info, proc,
                    record, path, start)
    else:
        run_link(url, kind, live, proc, record,
                 path, info, keep, start)


# ==============================
# PAGE: GLASSES STREAM (LAPTOP)
# ==============================

def page_glasses():
    sign("GLASSES STREAM", "LAPTOP ONLY")
    cfg, glasses = flag_settings(live=True)
    note("Point the glasses' live stream at a "
         "streaming server on this laptop, then "
         "paste its address here.")
    url = st.text_input(
        "STREAM ADDRESS",
        value="rtmp://localhost:1935/live/welive",
    )
    consent = st.checkbox(
        "The people I am looking at agreed to "
        "be analyzed."
    )
    record = st.toggle("RECORD", value=False)
    running = st.toggle("RUN", value=False,
                        disabled=not consent)
    path = rec_path("glasses")
    if not running:
        show_recording(path)
        return
    mpath = model_path()
    if "wl_glasses" not in st.session_state:
        st.session_state["wl_glasses"] = \
            LiveProcessor(mpath, cfg)
    proc = st.session_state["wl_glasses"]
    proc.set_cfg(cfg, glasses, record)
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        st.error("CAN'T OPEN THAT STREAM. IS THE "
                 "SERVER RUNNING AND THE GLASSES "
                 "LIVE?")
        return
    view = st.empty()
    misses = 0
    writer = None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if fps > 120:
        fps = 30
    try:
        # Turning RUN off reruns the app,
        # which stops this loop.
        while True:
            ok, bgr = cap.read()
            if not ok:
                misses += 1
                if misses > 100:
                    st.error("STREAM LOST.")
                    break
                time.sleep(0.05)
                continue
            misses = 0
            out = proc.process(bgr)
            if record:
                if writer is None:
                    writer = make_writer(path, fps)
                writer.append_data(cv2.cvtColor(
                    out, cv2.COLOR_BGR2RGB
                ))
            view.image(out, channels="BGR",
                       width="stretch")
    finally:
        cap.release()
        if writer is not None:
            writer.close()


# ==============================
# PAGE: ABOUT
# ==============================

def page_about():
    sign("HOW IT WORKS", "AND WHAT IT CAN'T DO")
    st.markdown("""
### THE PIPELINE
1. **Frames** come from a clip, a computer
   or phone camera, any web link, or the
   glasses' stream.
2. **Face tracking**: MediaPipe finds up to
   ten faces, each with 478 points and 52
   movement scores (blendshapes) per frame.
   Each face keeps a number (P1, P2...).
3. **Action Units**: scores are grouped
   into rough FACS Action Units.
4. **Baseline**: the first seconds set
   what is normal for each person.
5. **Flags**: a spike far above normal
   that starts and ends fast (default
   40 to 500 ms) is flagged.
6. **Overlay**: flags are drawn on the
   same frame they came from.
""")
    st.markdown("### LIMITS")
    note("Micro-expressions do not reliably "
         "reveal lies. Research has not shown "
         "that. These are movement flags only.")
    note("Blendshapes are not true FACS codes. "
         "The AU names are approximate.")
    note("Talking, blinking, head turns and bad "
         "light all cause false flags.")
    note("Shortest spikes need 30+ fps video. "
         "Skipping frames can miss them.")
    note("Mask reader: POSED SMILE? means the "
         "mouth smiled but the cheeks didn't "
         "lift. HELD STILL means the face moved "
         "far less than its own baseline. Hints "
         "only: this research is not settled.")
    note("Deep read: LOOKS uses Ekman's FACS "
         "rules for basic emotions. READ cues: "
         "OFF BASELINE, BLINKING FAST, BLINKS "
         "HELD BACK, LOOKING AWAY, ONE-SIDED "
         "(contempt sign). Studies link these to "
         "stress, effort or feeling, but only "
         "weakly to lying. Treat them as moments "
         "to look closer, not verdicts.")
    note("Voice read: learns each speaker's "
         "normal voice first, then flags PITCH "
         "JUMP, PITCH UP, LOUDER, LONG PAUSE, "
         "TALKING FASTER or SLOWER. TALKING marks "
         "whose mouth is moving. MISMATCH means a "
         "tense voice on a calm or smiling face. "
         "Raised pitch has some research support "
         "as a stress cue; none of these proves "
         "lying.")
    note("The STEP OUT lens is a look. It treats "
         "every face the same and can't tell "
         "anything about who a person is.")
    note("Only analyze people who agreed to it.")


# ==============================
# MAIN
# ==============================

PAGES = {
    "HOME": page_home,
    "UPLOAD": page_upload,
    "LIVE CAMERA": page_live,
    "BROWSER": page_browser,
    "GLASSES STREAM": page_glasses,
    "ABOUT": page_about,
}

apply_theme()
choice = st.sidebar.radio("MODE", list(PAGES))
PAGES[choice]()
