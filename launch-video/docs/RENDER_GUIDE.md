# FERRUM Original Identity Launch Film — Render & QA Guide

All commands run from `launch-video/` (isolated from the FERRUM Rust/CUDA workspace).

## 1. Install Dependencies & Typecheck
```powershell
cd launch-video
npm install
npm run typecheck
```

## 2. Synthesize 120 BPM Groovy Electronic & Mechanical Audio Masters
```powershell
python scripts/generate_audio.py
```
Outputs deterministic `48 kHz` 16-bit stereo WAV masters (`-1.20 dBFS` ceiling, `0` clipping):
- `public/audio/ferrum-main-launch.wav` (`42.0s`)
- `public/audio/ferrum-linkedin-cut.wav` (`30.0s`)
- `public/audio/ferrum-vertical-cut.wav` (`26.0s`)
- `public/audio/ferrum-wordmark.wav` (`5.0s`)

## 3. Render Design Review Style Frames & Animated QA Keyframes
```powershell
npm run render:styleframes   # 8 original 1920x1080 style frames -> out/styleframes/
npm run render:stills        # 11 animated QA keyframes -> out/stills/
npm run render:thumbnail     # 3840x2160 4K editorial thumbnail -> out/ferrum-thumbnail-4k.png
```

## 4. Render Multi-Format Video Deliverables
```powershell
npm run render:preview   # 1920x1080 60fps Master (42.0s) -> out/ferrum-launch-1080p-preview.mp4
npm run render:4k        # 3840x2160 60fps 4K Master (42.0s) -> out/ferrum-launch-4k-master.mp4
npm run render:linkedin  # 1920x1080 60fps LinkedIn Cut (30.0s) -> out/ferrum-linkedin-cut-1080p.mp4
npm run render:vertical  # 1080x1920 60fps Vertical 9:16 Cut (26.0s) -> out/ferrum-vertical-cut-9x16.mp4
npm run render:wordmark  # 3840x2160 60fps Brand Stinger (5.0s) -> out/ferrum-wordmark-4k.mp4
```

## 5. FFprobe Stream & Audio Loudness Verification
```powershell
python scripts/verify_renders.py
```
Verifies video dimensions, frame rate, H.264 pixel format (`yuv420p`), exact duration, AAC audio stream integrity, peak dBFS, RMS dBFS, and `0` clipped samples across all exported MP4s.
