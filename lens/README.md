# SignSpecs Lens (Lens Studio, TypeScript)

Target: **the new Specs (SPECS 27)**, built with **Lens Studio 5.23 or newer** (5.25 is current).
Do not use Lens Studio 5.15.xx or the Spectacles (2024) docs and samples: the 5.23 release notes say
"The following is for SPECS 27, and not Spectacles (2024)". When a doc page is marked "legacy
Spectacles (2024) documentation", use its docs.lensstudio.com equivalent instead.

Scripts are written and tested in `lens/Scripts/`. The Lens Studio project is committed at
`lens/SignSpecs/` (Lens Studio 5.25, Base Template with Interaction Kit, target SPECS), and Lens Studio
compiles the copy in `lens/SignSpecs/Assets/Scripts/`. Keep the two identical:
`npm --prefix lens test` fails if they differ. `Cache/`, `Workspaces/` and Lens Studio's local
agent files (`.mcp.json`, `.vscode/`, `ls-live-instance.json`…) are git-ignored.

Status 2026-11-25: project created, all scripts import, **"TypeScript compilation succeeded"** in
Lens Studio 5.25. The Translate scene objects (section 2) are not wired yet.

## 1. Open the project

1. Install Lens Studio 5.23+ (5.25 used here). Sign in with the Snap developer account you used for SubSpecs.
2. Open `lens/SignSpecs/SignSpecs.esproj`.
3. Interaction Kit is in Asset Browser → Packages → `InteractionKit.lspkg` (the 5.25 name; older
   docs call it `SpectaclesInteractionKit.lspkg`). Scripts import it as `import { IK } from "InteractionKit.lspkg/IK"`.
4. Copy over the settings that worked for SubSpecs (device type override, preview settings,
   Lens name/icon style). Publisher name: **ARt Emerged Studios**.
5. Project Settings → enable **Experimental APIs** (needed for `ws://` to the PC on the local
   network, and for camera + internet together during development). Lenses with Experimental APIs
   cannot be published; see "Publishing" below.
6. Asset Browser → **+** → add **Internet Module** (and **Text To Speech Module** for speak-aloud).
7. After changing a script in `lens/Scripts/`, copy it into `lens/SignSpecs/Assets/Scripts/`.
   `Experiments/` holds the Path A / Path B tests; they can stay disabled.

## 2. Scene setup for Translate mode

Create these objects (names are suggestions):

| Object | Components / inputs |
|---|---|
| `SignSpecs` | **TranslateClient**: Internet Module = the asset from step 6; Server Url = `ws://<PC LAN IP>:8765`; Shared Token = the value in the PC's `.env` |
| | **CameraStreamer**: Client = TranslateClient; Use Streaming Session = on; Send Fps = 12 |
| | **TranslateMode**: link the other components; Start Active = on (for the first test) |
| `Subtitle` (world object) | Text (large, centered, white, outline) + a second smaller Text for confidence. **SubtitleOverlay**: Anchor Root = `Subtitle`, Subtitle Text, Confidence Text, Head Camera = the scene's Camera object |
| `TranslateIndicator` (child of the Camera, upper-left of view) | small sphere/dot + Text. **TranslateIndicator**: Root, Dot, Label |
| `SpeakAloud` | Audio component + **SpeakAloud**: Text To Speech Module, Audio. Off by default |

Hook `TranslateMode.toggle()` to a SIK PinchButton/ToggleButton when you want an on/off control
(and `toggleSpeakAloud()`, `clearSubtitles()` to two more buttons).

Never commit the PC's IP address or the token: they are typed into the Inspector and saved in
`Assets/Scene.scene`. `npm --prefix lens test` fails if the scene holds a ws:// address, an IP or a
token. Clear both fields (or revert the scene) before committing.

## 3. Device test checklist (first subtitle)

Do the server webcam checklist in `server/README.md` first. Then, with the PC server running
(`python -m server.ws_server`) and the Specs on the same Wi-Fi:

1. [ ] Push the Lens to the Specs. The indicator "● Translating — not recording" is visible as soon
       as Translate mode starts, and disappears when it stops.
2. [ ] If the device shows a camera permission prompt, accept it. Note in BUILD_LOG.md what the
       prompt said and whether the LED blinks while streaming.
3. [ ] Status text / Logger shows `server: connected: Fingerspelling A-Z plus 25 listed signs…`.
       If it stays at `connecting`: check the IP, that the PC firewall rule is on the **Private**
       profile, and that the Wi-Fi does not isolate clients (guest networks often do).
       Write down whether a LAN `ws://` address worked: the docs don't say.
4. [ ] Logger shows `camera streaming 1008×756` (or similar). If StreamingSession fails, set
       CameraStreamer → Use Streaming Session = off and retry (older requestCamera path).
5. [ ] The PC server log shows frames arriving (~12/s). Note the round-trip delay you see.
6. [ ] A second person, 0.5–1.5 m away, palm facing you, holds **B**: "B" appears in brackets above
       their head, then spells a short name: the letters build, the word finalises after a pause,
       and the subtitle stays above their head as they move.
7. [ ] Turn on speak-aloud: each finished word is spoken. If TTS fails, the Logger shows
       `SpeakAloud TTS error` — note the message (the synthesize() signature is unverified on SPECS).
8. [ ] An unclear handshape shows "(not recognized)" in grey, never a guessed letter.
9. [ ] Stop Translate mode: camera, indicator and subtitle all stop.
10. [ ] Capture a screen recording of steps 6–8 for `media/2026-11-25/` (only with the signer's consent).

## 4. Path A / B feasibility tests (spike, max 2 days)

* **Path A** (`Experiments/PathA_CameraTextureHands.ts`): native 3D hand tracking on the camera
  texture (5.23: "3D Hand Tracking and Hand Mesh can now track on custom textures"). Setup steps
  are in the file header. Pass = it tracks the *other* person's hand.
* **Path B** (`Experiments/PathB_SnapMLLandmarks.ts`): our own landmark model via SnapML
  (MLComponent). Needs a hand-landmark ONNX whose license we have confirmed.

Both can send joints to the server (`hand` messages) instead of frames, which uses far less Wi-Fi.
Record results with video in BUILD_LOG.md and pick the path.

## 5. Teach mode (Priority 2)

`HandPose.ts` (SIK joints → 21 landmarks), `Normalize.ts` (parity-tested against Python),
`TemplateMatcher.ts` (model v0 + per-finger hints), `GuideHands.ts`, `LessonFlow.ts`,
`SpeechLookup.ts`, `RecordMode.ts`. Paste `shared/templates_draft.json` into the
`templatesJson` inputs. All handshape targets are drafts until the Deaf ASL advisor reviews them.

## Publishing (open question)

Per the Spectacles permission docs: `ws://` and other Experimental APIs block publishing; a
published Lens that sends camera data to a backend needs **Transparent Permission** (prompt + LED)
and `wss://`. A `wss://` endpoint on the PC needs a certificate the Specs trust (for example a
tunnel with a real hostname), which also changes the privacy story (frames would leave the local
network). Decide this before Dec 5; the hackathon may accept an unpublished build.

## Tests (no Lens Studio needed)

```
cd lens
npm install
npm test     # syntax-checks every script, then runs parity + subtitle tests in Node
```
