# SignSpecs architecture

Translate mode (Priority 1) runs on the "NVIDIA brain" (Path C): the Specs stream camera frames to
the RTX PC on the local network, the PC finds the signer's hands, face and body, classifies, and
sends subtitle events back. Teach mode (Priority 2) runs on the Specs with SIK hand tracking and the
same normalization. Coverage everywhere: **fingerspelling A–Z plus 25 listed signs**.

```mermaid
flowchart LR
  subgraph Specs["Specs (Lens Studio 5.23+, TypeScript)"]
    CAM["CameraStreamer<br/>StreamingSession → JPEG"]
    WS["TranslateClient<br/>WebSocket"]
    SUB["SubtitleOverlay<br/>anchored above signer<br/>word-by-word + confidence"]
    IND["TranslateIndicator<br/>visible while active"]
    TTS["SpeakAloud<br/>optional"]
    SIK["SIK HandInputData<br/>(wearer's hands)"]
    TEACH["Teach mode<br/>HandPose → Normalize.ts →<br/>TemplateMatcher → GuideHands"]
    PA["Path A / B experiments<br/>on-device hand joints"]
  end

  subgraph RTX["RTX 5080 PC / 5090 laptop / Jetson (Python, CUDA)"]
    SRV["ws_server.py<br/>newest frame wins<br/>frames in memory only"]
    LM["landmarks.py<br/>MediaPipe Holistic<br/>hands + face + pose"]
    NORM["ml/normalize.py<br/>(same code as training)"]
    CLS["classify.py<br/>onnxruntime + TensorRT EP"]
    DEC["decoder.py<br/>hold → letter, pause → word,<br/>low conf → not recognized"]
  end

  subgraph Models["models/ (ONNX → TensorRT engines)"]
    M1["static_letters.onnx<br/>MLP, 24 letters"]
    M2["fingerspell_ctc.onnx<br/>CNN+GRU CTC, a–z (J, Z)"]
    M3["signs.onnx<br/>GRU, 25 signs"]
    T0["templates_draft.json<br/>model v0 fallback"]
  end

  subgraph ML["ml/ (training, run on the PC or Mac)"]
    DL["download.py<br/>FSboard, PopSign (CC BY 4.0)"]
    EX["extract.py → shards"]
    TR["train_static.py / train_motion.py<br/>signer-disjoint splits"]
    EXP["export_onnx.py / export_tensorrt.py"]
  end

  CAM --> WS
  WS -- "JPEG frames (ws://, LAN)" --> SRV
  PA -- "21 joints (hand msg)" --> WS
  SRV --> LM --> NORM --> CLS --> DEC
  CLS --- M1 & M2 & M3 & T0
  DEC -- "{text, confidence, letter_or_sign, timestamp, line, anchor}" --> WS
  WS --> SUB --> TTS
  WS --> IND
  SIK --> TEACH
  TEACH -. "same normalization spec<br/>(parity-tested)" .- NORM
  DL --> EX --> TR --> EXP --> Models

  SubSpecs["SubSpecs (speech → captions for the signer)"] -. "two-way conversation;<br/>can share the RTX server" .- RTX
```

## Message flow for one fingerspelled name

1. `CameraStreamer` encodes the newest camera frame to JPEG (~12 fps) and sends it.
2. The server keeps only the newest frame per client, decodes it in memory, runs Holistic, and drops the frame.
3. The dominant hand (the only hand, or the higher wrist) is normalized and classified each frame.
4. `decoder.py` emits `letter` after the guess is held 0.25 s at ≥ threshold, `word` after 0.8 s
   of pause (re-spelled by the CTC model when present), or one `not_recognized` for a held unclear shape.
5. Each message carries the signer's head-top position; `SubtitleOverlay` smooths it and places the
   subtitle above the signer, facing the wearer.

## Privacy and claims (enforced in code)

* Translate indicator turns on before the camera starts and off after it stops (`TranslateMode.setActive`).
* No frame is written to disk or logged on either side; client IPs are not logged.
* The server checks a shared token so other devices on the network can't use it.
* The welcome message and the subtitle footer state the exact coverage. Nothing says "ASL translation".

## Where each rule lives

| Rule | Code |
|---|---|
| Same normalization everywhere | `docs/normalization.md`, `ml/normalize.py`, `lens/Scripts/Normalize.ts`, fixtures in `shared/fixtures/` |
| Signer-disjoint evaluation | `ml/dataset.py: split_sequences / assert_signer_disjoint` |
| Confidence threshold, "not recognized" | `server/decoder.py`, `server/config.py` |
| Model / normalization version match | `server/classify.py: _check_meta` |
