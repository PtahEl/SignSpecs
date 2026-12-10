# SignSpecs server (the NVIDIA brain, Path C)

Receives camera frames from the Specs over the local network, runs MediaPipe Holistic landmarks
(hands + face + pose), normalizes with `ml/normalize.py` (the same code as training), classifies,
and sends subtitle events back. Frames are processed in memory only and never saved.

Translate mode recognizes **fingerspelling A–Z plus 25 listed signs** (`shared/vocabulary.json`).
It does not translate ASL in general.

## What runs without any dataset

With no trained models in `models/`, the server falls back to **template matching (model v0)** on
the draft handshape targets in `shared/templates_draft.json`. That is enough to see the whole loop
work (letters appear, join into words, "not recognized" on unclear shapes), but the draft templates
are rough and not advisor-reviewed, and some letters (A/S/T/M/N/E, R/U) are hard to tell apart
with them. Trained models replace them as soon as they are exported.

## One-time setup on the RTX PC (Windows)

1. Install **Python 3.11** (64-bit) from python.org. Tick "Add to PATH".
2. Install the latest **NVIDIA driver** for the RTX 5080 / 5090.
3. For TensorRT acceleration (optional for the first test, CPU/CUDA also work):
   * Install **CUDA 12.8 or newer** (RTX 50-series / Blackwell needs 12.8+).
   * Install **TensorRT 10.8 or newer** for CUDA 12 (zip from developer.nvidia.com; needs a free NVIDIA
     developer login, which is your call). Add its `lib` folder to `PATH`.
   * Check that the onnxruntime-gpu version you install supports your CUDA/TensorRT versions
     (onnxruntime.ai → CUDA / TensorRT execution provider requirements).
4. In PowerShell, from the repo folder:
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r server\requirements.txt
   copy .env.example .env      # then edit .env and set SIGNSPECS_SHARED_TOKEN to a random string
   ```
5. Allow the port through Windows Firewall on **Private** networks only:
   ```powershell
   New-NetFirewallRule -DisplayName "SignSpecs server" -Direction Inbound -Protocol TCP -LocalPort 8765 -Profile Private -Action Allow
   ```
   (Run PowerShell as administrator for this one command. Make sure your Wi-Fi is set to "Private".)
6. Find the PC's LAN address with `ipconfig` (IPv4 Address of the Wi-Fi adapter). You type it into
   the Lens. Do not commit it anywhere.

MediaPipe note: `mediapipe` 0.10.30+ / 1.x dropped the old `mp.solutions` API. `server/landmarks.py`
uses the Tasks **Holistic Landmarker** and downloads its model (Apache 2.0, ~14 MB) into
`models/mediapipe/` on first run.

## Run

```powershell
.venv\Scripts\Activate.ps1
python -m pytest server\tests ml\tests -q     # should be all green
python -m server.capture_stream               # 1. webcam test, no network, no glasses
python -m server.ws_server                    # 2. the real server for the Specs
python -m server.capture_stream --send ws://127.0.0.1:8765   # 3. fake Specs client from the webcam
```

## Video file mode (try it on a recorded clip)

```powershell
python -m server.video_file path\to\clip.mp4                 # → data\out\clip.subtitled.mp4, clip.srt, clip.events.json
python -m server.video_file clip.mp4 --fps 12                 # process 12 frames/s, like the Specs stream
python -m server.video_file clip.mp4 --no-letters             # signs only (the default while letters are only draft templates)
python -m server.video_file clip.mp4 --letters                # force fingerspelling letters on
python -m server.capture_stream --send ws://127.0.0.1:8765 --video clip.mp4   # feed the live server a clip, as if it were the Specs
```

Same pipeline as the live server, with timestamps taken from the video. The subtitled copy shows
the subtitle above the signer, the hand landmarks, the live letter guess and the last event with its
confidence, so you can see why something was or was not recognized. The `.srt` opens in any
video player next to the original clip.

How signs are found in a stream: the server cuts the video into **segments** (hands raised →
hands lowered, or 3 s max), resamples each segment to 32 frames, and classifies it once. A segment
that matches nothing confidently (or matches the "other" class of non-vocabulary signs) gives
"not recognized" instead of a guess. Letters guessed during a segment that turns out to be a sign
are withdrawn.

Demo clip from held-out PopSign participants (CC BY 4.0; data stays in the git-ignored data\ folder):

```powershell
python -m ml.popsign_demo --participant <test participant id> --signs hello minemy water please thankyou yes no bad
python -m server.video_file data\demo\demo_sequence.mp4 --no-letters
```

## Test checklist (webcam, before the glasses)

- [ ] `python -m server.capture_stream` opens a window with "TRANSLATE ACTIVE (not recording)".
- [ ] Raise your **right** hand: the bottom line says `dominant: right`. If it says left, create
      `server\config.local.json` with `{"swap_hands": true}` and try again.
- [ ] Hold an open hand, fingers together, thumb across the palm (B): the guess shows `B` and,
      after about a quarter second, `B` appears in the subtitle above your head.
- [ ] Hold B for two seconds: it appears **once**.
- [ ] Spell a short name slowly, then drop your hand: the letters join into one word, and the word
      ends after about 0.8 s of pause.
- [ ] Make an unclear handshape and hold it: the console prints one `not recognized` event, not a guess.
- [ ] Press R: the line clears. Press Q: the window closes. Check that no new video/image files
      appeared anywhere in the repo (`git status` stays clean).
- [ ] Start `python -m server.ws_server`, then in a second terminal
      `python -m server.capture_stream --send ws://127.0.0.1:8765`: the second terminal prints
      `welcome`, then `event` messages as you spell.
- [ ] Record a screen capture of the webcam test for `media/2026-11-25/` (blur or crop anyone who
      has not agreed to be filmed).

## Tuning

`server/config.local.json` (git-ignored) overrides any field in `server/config.py`, e.g.
```json
{"confidence_threshold": 0.65, "letter_hold_s": 0.3, "word_pause_s": 0.9, "swap_hands": false}
```

## Models

| File in `models/` | From | Used for |
|---|---|---|
| `static_letters.onnx` + `.json` | `python -m ml.export_onnx static …` | per-frame letters (else template v0) |
| `fingerspell_ctc.onnx` + `.json` | `python -m ml.export_onnx fingerspell …` | re-spelling each word (J, Z, double letters) |
| `signs.onnx` + `.json` | `python -m ml.train_segments` then `python -m ml.export_onnx signs runs/signs_seg/model.pt models/signs.onnx --classes-from runs/signs_seg/report.json` | signs (currently the 8 PopSign has, plus "other") |

The server checks each model's `normalization_version` against `ml/normalize.py` and refuses a
mismatch. With TensorRT installed, onnxruntime builds an engine on first use and caches it in
`models/trt_cache/` (the first start takes a minute). `ml/export_tensorrt.py` builds standalone
engines for the Jetson or for benchmarking with `trtexec`.

## Privacy rules this code follows

* Frames are decoded in memory and dropped after landmarks are extracted. No frame, image or video
  is written to disk, logged, or forwarded.
* Client IP addresses are not logged.
* A shared token (from `.env`) keeps other devices on the network from using the server.
