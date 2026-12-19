"""WE LIVE - one-file version.

Paste this whole file as app.py.
Also needs: requirements.txt,
packages.txt, .streamlit/config.toml
"""
import os
import tempfile
import threading
import time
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
from aiortc.contrib.media import MediaRecorder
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

.stButton > button {
  background: #ffffff;
  color: #000000;
  border: 0;
  border-radius: 0;
  font-family: 'Anton', Impact, sans-serif;
  letter-spacing: 0.15em;
  text-transform: uppercase;
}

.stButton > button:hover {
  background: #000000;
  color: #ffffff;
  outline: 2px solid #ffffff;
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
MODEL_PATH = "/tmp/face_landmarker.task"


@st.cache_resource
def model_path():
    """Download the model once, then reuse it."""
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(
            MODEL_URL, MODEL_PATH
        )
    return MODEL_PATH


def make_landmarker(path):
    """One landmarker per video or live feed.

    VIDEO mode needs timestamps that
    always go up, so never share one
    landmarker between two videos.
    """
    base = mpp.BaseOptions(model_asset_path=path)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(
        opts
    )


def detect(landmarker, rgb, ts_ms):
    """Return (points, blendshapes) or (None, None).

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
    if not res.face_landmarks:
        return None, None
    pts = np.array(
        [[p.x, p.y] for p in res.face_landmarks[0]],
        dtype=np.float32,
    )
    shapes = {}
    if res.face_blendshapes:
        for c in res.face_blendshapes[0]:
            shapes[c.category_name] = c.score
    return pts, shapes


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

    def set_cfg(self, cfg):
        self.cfg = dict(cfg)

    def update(self, t, row):
        """Feed one frame. Returns (status, labels)."""
        cfg = self.cfg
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


def reveal(bgr):
    """Hard black-and-white 'glasses on' look."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=3.0, tileGridSize=(8, 8)
    )
    g = clahe.apply(g)
    g = cv2.convertScaleAbs(g, alpha=1.3, beta=-30)
    noise = np.random.randint(
        0, 24, g.shape, dtype=np.uint8
    )
    g = cv2.add(g, noise)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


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


def meters(img, items, s):
    """'READING' panel, bottom left."""
    if not items:
        return
    h, w = img.shape[:2]
    m = int(10 * s)
    bw = int(150 * s)
    bh = int(10 * s)
    row = int(30 * s)
    top = h - m - row * len(items) - int(40 * s)
    y = text_bar(img, "READING", m, top, s)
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


def draw(bgr, pts, labels, status, glasses,
         reading=None):
    """Return a new frame with the overlay.

    pts: face points (0-1) or None.
    labels: list of flag strings.
    status: short text for the top bar.
    glasses: True for the reveal look.
    """
    img = reveal(bgr) if glasses else bgr.copy()
    h, w = img.shape[:2]
    s = scale_for(w)
    m = int(10 * s)
    text_bar(img, f"WE LIVE // {status}", m, m, s)
    if pts is None:
        return img
    meters(img, reading, s)
    box = face_box(pts, w, h)
    brackets(img, box, s)
    if labels:
        th = max(2, int(4 * s))
        cv2.rectangle(
            img, box[:2], box[2:], BLACK, th + 4
        )
        cv2.rectangle(
            img, box[:2], box[2:], WHITE, th
        )
    y = box[3] + m
    for lab in labels[:4]:
        if y > h - int(40 * s):
            break
        y = text_bar(img, lab, box[0], y, s) + 2
    return img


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


# ==============================
# ANALYZE
# ==============================

def analyze(path, mpath, max_s, step, prog=None):
    """Pass 1. Returns a dict of arrays."""
    cap, fps, n = open_video(path)
    lm = make_landmarker(mpath)
    limit = int(max_s * fps)
    if n > 0:
        limit = min(limit, n)
    rows, times, fidx, pts_list = [], [], [], []
    nan_row = np.full(len(AU_NAMES), np.nan)
    i = 0
    while i < limit:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            bgr = fit(bgr)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = i / fps
            pts, shapes = detect(lm, rgb, t * 1000)
            if pts is None:
                rows.append(nan_row)
            else:
                rows.append(au_row(shapes))
            pts_list.append(pts)
            times.append(t)
            fidx.append(i)
        i += 1
        if prog and i % 15 == 0:
            prog.progress(
                min(i / max(limit, 1), 1.0),
                text=f"READING FACE  {i}/{limit}",
            )
    cap.release()
    lm.close()
    return {
        "fps": fps,
        "total": i,
        "rows": np.array(rows, dtype=np.float32),
        "times": np.array(times),
        "fidx": np.array(fidx),
        "pts": pts_list,
    }


def _labels_at(i, events, hold):
    out = []
    for e in events:
        if e["start_f"] <= i <= e["end_f"] + hold:
            out.append(
                f"{e['code']}  Z{e['peak_z']:.1f}"
                f"  {e['dur_ms']}MS"
            )
    return out


def render(path, data, events, glasses,
           out_path, prog=None):
    """Pass 2. Writes the annotated mp4."""
    cap, fps, _ = open_video(path)
    writer = make_writer(out_path, fps)
    hold = int(fps * 0.6)
    fidx = data["fidx"]
    total = data["total"]
    k = 0
    pts = None
    for i in range(total):
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = fit(bgr)
        # Use the newest face points at or
        # before this frame (last known pose).
        while k < len(fidx) and fidx[k] <= i:
            pts = data["pts"][k]
            k += 1
        labels = _labels_at(i, events, hold)
        status = f"{len(labels)} FLAG" if labels \
            else "WATCHING"
        img = draw(bgr, pts, labels, status, glasses)
        writer.append_data(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )
        if prog and i % 15 == 0:
            prog.progress(
                min(i / max(total, 1), 1.0),
                text=f"DRAWING  {i}/{total}",
            )
    cap.release()
    writer.close()


# ==============================
# LIVE
# ==============================

class LiveProcessor:
    """Runs face scoring on each live frame.

    The overlay is drawn on the same frame
    that was scored, so boxes never trail
    behind the face.
    """

    def __init__(self, mpath, cfg):
        self.lock = threading.Lock()
        self.lm = make_landmarker(mpath)
        self.tracker = LiveTracker(AU_NAMES, cfg)
        self.glasses = True
        self.t0 = time.time()
        self.last_ms = -1

    def set_cfg(self, cfg, glasses):
        with self.lock:
            self.tracker.set_cfg(cfg)
            self.glasses = glasses

    def reset(self):
        with self.lock:
            self.tracker.reset()

    def _stamp(self):
        ms = int((time.time() - self.t0) * 1000)
        if ms <= self.last_ms:
            ms = self.last_ms + 1
        self.last_ms = ms
        return ms

    def process(self, bgr):
        with self.lock:
            bgr = fit(bgr, 640)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ms = self._stamp()
            pts, shapes = detect(self.lm, rgb, ms)
            if pts is None:
                status, labels = "NO FACE", []
            else:
                row = au_row(shapes)
                status, labels = self.tracker.update(
                    ms / 1000.0, row
                )
            return draw(
                bgr, pts, labels, status,
                self.glasses, self.tracker.top,
            )


# ==============================
# RTC
# ==============================

STUN = [{"urls": ["stun:stun.l.google.com:19302"]}]


@st.cache_data(ttl=3600, show_spinner=False)
def _twilio_servers(sid, token):
    from twilio.rest import Client

    tok = Client(sid, token).tokens.create()
    return tok.ice_servers


def rtc_config():
    """Twilio relay if set up, else STUN only."""
    try:
        sid = st.secrets["TWILIO_ACCOUNT_SID"]
        token = st.secrets["TWILIO_AUTH_TOKEN"]
        servers = _twilio_servers(sid, token)
        return {"iceServers": servers}, True
    except Exception:
        return {"iceServers": STUN}, False


# ==============================
# SETTINGS
# ==============================

def flag_settings(live=False):
    """Draw the sidebar and return a cfg dict."""
    sb = st.sidebar
    sb.markdown("### SETTINGS")
    glasses = sb.toggle(
        "PUT ON THE GLASSES", value=True,
        help="Hard black-and-white view.",
    )
    base_s = sb.slider(
        "BASELINE SECONDS", 3, 30, 10,
        help="Calm stretch used as normal.",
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
    cfg = {
        "base_s": base_s,
        "thr": thr,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "watch": watch,
    }
    if not live:
        sb.markdown("### SPEED")
        cfg["max_s"] = sb.slider(
            "SECONDS TO ANALYZE", 5, 120, 30,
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
        "baseline. Pick a mode in the "
        "sidebar."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown("### UPLOAD\nA clip from "
                "your glasses.")
    c2.markdown("### PHONE CAMERA\nLive, in "
                "your phone browser.")
    c3.markdown("### GLASSES STREAM\nLive "
                "from the glasses. Laptop.")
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
        data = analyze(
            tmp_in.name, mpath,
            cfg["max_s"], cfg["step"], bar,
        )
        mu, sd = baseline(
            data["rows"], data["times"], cfg["base_s"]
        )
        if mu is None:
            bar.empty()
            st.error("NO CLEAR FACE FOUND IN THIS CLIP.")
            return None
        z = zscores(data["rows"], mu, sd)
        events = find_events(
            z, data["times"], data["fidx"],
            AU_NAMES, cfg,
        )
        render(tmp_in.name, data, events,
               glasses, out_path, bar)
        bar.empty()
        with open(out_path, "rb") as f:
            video = f.read()
        found = (~np.isnan(data["rows"][:, 0])).mean()
        return {
            "video": video,
            "events": events,
            "z": z,
            "times": data["times"],
            "face_pct": float(found),
        }
    finally:
        for p in (tmp_in.name, out_path):
            if os.path.exists(p):
                os.remove(p)


def show_results(res, cfg):
    st.markdown("### THE REVEAL")
    st.video(res["video"])
    m1, m2 = st.columns(2)
    m1.metric("FLAGS", len(res["events"]))
    m2.metric("FACE FOUND",
              f"{res['face_pct'] * 100:.0f}%")
    df = pd.DataFrame(res["events"])
    if df.empty:
        note("No brief spikes found with these "
             "settings.")
    else:
        st.markdown("### TIMELINE")
        fig = px.scatter(
            df, x="start_s", y="code",
            size="peak_z", hover_data=["dur_ms"],
            labels={"start_s": "SECONDS",
                    "code": "ACTION UNIT"},
        )
        st.plotly_chart(style_fig(fig),
                        use_container_width=True)
        st.markdown("### FLAGS")
        show = df[["start_s", "au", "dur_ms",
                   "peak_z"]]
        st.dataframe(show, use_container_width=True,
                     hide_index=True)
        st.download_button(
            "DOWNLOAD CSV",
            show.to_csv(index=False),
            file_name="we_live_flags.csv",
            mime="text/csv",
        )
    st.markdown("### ONE ACTION UNIT OVER TIME")
    pick = st.selectbox("ACTION UNIT", AU_NAMES)
    j = AU_NAMES.index(pick)
    line = pd.DataFrame({
        "SECONDS": res["times"],
        "Z": res["z"][:, j],
    })
    fig2 = px.line(line, x="SECONDS", y="Z")
    fig2.add_hline(y=cfg["thr"], line_dash="dash",
                   line_color="#ffffff")
    fig2 = style_fig(fig2)
    fig2.update_traces(line_color="#ffffff")
    st.plotly_chart(fig2, use_container_width=True)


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
        st.session_state["wl_result"] = run_upload(
            up, cfg, glasses
        )
    res = st.session_state.get("wl_result")
    if res:
        show_results(res, cfg)


# ==============================
# RECORDINGS
# ==============================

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
# PAGE: PHONE CAMERA
# ==============================

def page_phone():
    sign("PHONE CAMERA", "LIVE IN YOUR BROWSER")
    cfg, glasses = flag_settings(live=True)
    facing = st.radio(
        "CAMERA", ["BACK", "FRONT"], horizontal=True
    )
    consent = st.checkbox(
        "The person on camera agreed to be "
        "analyzed."
    )
    note("Hold the face still for the baseline "
         "first. Frames are not saved.")
    if not consent:
        return
    mpath = model_path()
    if "wl_live" not in st.session_state:
        st.session_state["wl_live"] = LiveProcessor(
            mpath, cfg
        )
    proc = st.session_state["wl_live"]
    proc.set_cfg(cfg, glasses)
    if st.button("RESET BASELINE"):
        proc.reset()
    record = st.toggle(
        "RECORD", value=False,
        help="Records the video with the "
             "overlay. Turn on before START.",
    )
    path = rec_path("phone")

    def recorder():
        return MediaRecorder(path, format="mp4")

    def callback(frame):
        img = frame.to_ndarray(format="bgr24")
        out = proc.process(img)
        return av.VideoFrame.from_ndarray(
            out, format="bgr24"
        )

    mode = "environment" if facing == "BACK" \
        else "user"
    # "exact" makes the phone obey. A plain
    # value is only a hint and gets ignored.
    if mode == "environment":
        video = {"facingMode": {"exact": mode}}
    else:
        video = {"facingMode": mode}
    note("After switching camera, tap START "
         "again.")
    config, relay = rtc_config()
    if not relay:
        note("No relay server set. If the video "
             "never connects, add Twilio keys "
             "to Streamlit secrets.")
    ctx = webrtc_streamer(
        key=f"we-live-{mode}-{int(record)}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=config,
        media_stream_constraints={
            "video": video,
            "audio": False,
        },
        video_frame_callback=callback,
        async_processing=True,
        out_recorder_factory=(
            recorder if record else None
        ),
    )
    if record:
        note("Recording while live. Tap STOP to "
             "finish, then download below.")
    if not ctx.state.playing:
        show_recording(path)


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
    proc.set_cfg(cfg, glasses)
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
                       use_container_width=True)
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
1. **Frames** come from a clip, your phone
   camera, or the glasses' live stream.
2. **Face tracking**: MediaPipe finds 478
   face points and 52 movement scores
   (blendshapes) per frame.
3. **Action Units**: scores are grouped
   into rough FACS Action Units.
4. **Baseline**: the first seconds set
   what is normal for this person.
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
    note("Only analyze people who agreed to it.")


# ==============================
# MAIN
# ==============================

PAGES = {
    "HOME": page_home,
    "UPLOAD": page_upload,
    "PHONE CAMERA": page_phone,
    "GLASSES STREAM": page_glasses,
    "ABOUT": page_about,
}

apply_theme()
choice = st.sidebar.radio("MODE", list(PAGES))
PAGES[choice]()
