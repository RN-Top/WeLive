# WE LIVE

LOOK CLOSER. A Streamlit app that flags
brief facial movements (possible
micro-expressions) in video from camera
glasses, a computer webcam or a phone
camera. Tracks up to ten people at once,
each against their own calm baseline.

These are movement flags, not a lie
detector. Research has not shown that
micro-expressions reliably reveal lies.

## Files

```
app.py
requirements.txt
packages.txt
README.md
.streamlit/config.toml
```

- `app.py`: the whole app in one file.
- `requirements.txt`: Python libraries.
- `packages.txt`: system libraries that
  MediaPipe needs on Streamlit Cloud.
- `.streamlit/config.toml`: black-and-
  white theme and 300 MB upload limit.

In GitHub, tap **Add file > Create new
file** and type the full path, like
`.streamlit/config.toml`. Typing the `/`
makes the folder. If `app.py` is too
long to paste, use **Add file > Upload
files** instead.

## Deploy on Streamlit Cloud

1. New app > pick this repo.
2. Main file: `app.py`
3. Advanced settings > Python **3.12**.
4. Deploy. The first start is slow
   because it installs MediaPipe and
   downloads the face model.

## Modes (sidebar menu)

- **Upload** (works on Streamlit Cloud):
  upload a clip from the glasses. You
  get the annotated video with the
  original sound, a timeline, a flag
  table and a CSV. DOWNLOAD saves the
  video, sound included.
  **The read-out:** a plain-words summary
  under the video (what was read, the
  biggest shifts with what was being
  said, what came up most, and how to
  read it). The same cards play at the
  end of the downloaded video, so people
  watching it outside the app understand
  it. DOWNLOAD THE READ-OUT saves it as
  text.
  **Face rescue:** when a face is small,
  turned or lost, Upload zooms in where
  it last was, then searches the picture
  in tiles, so it keeps reading the same
  person.
- **Live camera** (works on Streamlit
  Cloud): computer webcam, phone back
  camera or phone front camera. Live,
  with some lag. RECORD saves as it
  goes; press STOP and a download button
  shows the MP4 with the overlay.
- **Browser** (works on Streamlit Cloud):
  type or paste any link: live news,
  TV debates, YouTube, social video, a
  livestream, a video file or an image.
  It plays live through the lens with
  face reading. SOUND (on by default)
  streams picture and sound together like
  a video call; turn it off for the
  simpler silent player. RECORD saves it. Some
  sites (YouTube especially) can block
  cloud servers, so not every link plays.
- **Glasses stream** (laptop only):
  reads the glasses' live stream.
- **About**: how it works and its
  limits.

## Live video: free relay server

If the live video (camera or Browser with
SOUND) never connects, add a free Hugging
Face token:

1. Free account at huggingface.co
2. Settings > Access Tokens > Create new
   token (type: Read)
3. Streamlit app > Settings > Secrets:

```
HF_TOKEN = "hf_your_token"
```

Cloudflare or Twilio TURN keys work too
(CLOUDFLARE_TURN_KEY_ID +
CLOUDFLARE_TURN_KEY_API_TOKEN, or
TWILIO_ACCOUNT_SID + TWILIO_AUTH_TOKEN).

## Glasses stream on a laptop

1. Install Python 3.12 and run:
   `pip install -r requirements.txt`
2. Start a free RTMP server such as
   MediaMTX on the laptop.
3. Send the glasses' live stream to
   `rtmp://<laptop-ip>:1935/live/welive`
   (check Mentra's docs for how).
4. Run `streamlit run app.py` and pick
   Glasses Stream in the sidebar.

## Settings (sidebar)

- **People to track**: 1 to 10. More
  people runs slower.
- **Face search**: NORMAL looks at the
  whole picture. DEEP and DEEPER also
  zoom into a 2x2 or 3x3 grid to find
  small, far-away faces. Much slower,
  so best for uploaded clips.
- **Picture detail**: higher finds
  smaller faces farther away.
- **Low-light boost**: brightens dark
  rooms.

- **Lens**: how the glasses see the room.
  STEP OUT (default: out of the matrix,
  falling code rain and glitches, faces
  lit), CLASSIC (black and white), REVEAL (hard
  ink, grain, scanlines), FOCUS (room goes
  dark, faces stay lit), EDGE (outlines),
  X-RAY (inverted), HEAT (heat-map colors)
  or NONE (normal video).
- **Lens strength**: blends the lens with
  normal video.
- **Whole clip** (Upload, on by
  default): reads and saves the whole
  video, up to 10 minutes. Turn it off
  to pick how many seconds to read from
  the start. Longer clips take longer.
- **Baseline seconds**: calm stretch at
  the start used as "normal".
- **Spike threshold**: higher means
  fewer flags.
- **Spike length**: default 40-500 ms.
- **Action units**: AU26 (jaw) is off by
  default because talking triggers it.
- **Deep read**: LOOKS (emotion from
  Ekman's FACS rules: happy, sad, surprise,
  fear, anger, disgust) plus READ cues:
  off baseline, blinking fast, blinks held
  back, looking away, one-sided (contempt)
  expressions. Each is measured against
  that person's own baseline. Cues for a
  closer look, not lie verdicts.
- **Voice read**: learns the speaker's
  normal voice, then flags pitch jumps,
  raised pitch, louder, long pauses and
  faster or slower talking. Marks who is
  TALKING and flags MISMATCH when a tense
  voice comes with a calm or smiling face.
  Works in Upload and in Browser with
  SOUND on.
- **Shift timeline** (Upload): cues per
  second for each person and the voice,
  with the biggest shift moments and a
  PLAY button to replay each one.
- **Studio layout** (Upload, on by
  default): a breakdown video with a face
  mesh and hand tracking, close-ups of the
  eyes and lips with live graphs, a hand
  motion graph, a SHIFT % meter (green to
  red), captions and a sound timeline.
  SHIFT % is distance from the person's own
  baseline, not a lie score.
- **Write down the words** (Upload):
  speech to text with Whisper (tiny,
  English). Each big shift shows what was
  being said, the video gets captions, and
  the transcript marks lines said during a
  shift. First run downloads a ~75 MB
  model.
- **Mask reader**: hints of masked
  expressions. POSED SMILE? = the mouth
  smiles but the cheeks don't lift.
  HELD STILL = the face moves far less
  than its own calm baseline. Hints only;
  the research isn't settled.

## Limits

- Blendshape-to-AU mapping is rough.
- Talking, blinks, head turns and bad
  light cause false flags.
- Only analyze people who agreed to it.
