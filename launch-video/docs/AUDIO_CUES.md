# FERRUM — 120 BPM Groovy Electronic & Mechanical Audio Specification

- **Sample Rate / Format**: `48,000 Hz` Stereo `16-bit PCM WAV` (`AAC 256 kbps` in rendered MP4 deliverables)
- **Tempo / Key**: `120 BPM` (`30 frames/beat`, `120 frames/bar` @ `60 FPS`) in **E Dorian / Em9 Funk-Electro** (`Em9 → A13 → Cmaj9 → Bm7(9)`)
- **Mastering**: Integrated `-16 dBFS` RMS groove density, brickwall-limited ceiling **`-1.20 dBFS`** true peak, **`0` clipped samples**
- **Generator**: Deterministic NumPy + SciPy procedural DSP synthesizer in [scripts/generate_audio.py](../scripts/generate_audio.py)

## Frame-Exact Cue Map (`FerrumMainLaunch` — `42.0s` / `2,520 frames`)

| Frame | Time | Musical & Mechanical SFX Event | Visual Sync Target |
| :---: | :---: | :--- | :--- |
| `0` | `00:00.0` | Funk-electro groove enters (tight kick, clap-snare, swung 16th hats, syncopated SH-101 slap bass, warm `Em9` stabs) | Scene 01 Opening Poster |
| `12, 36` | `00:00.2–0.6` | Resonant ceramic pops | `"Run models"` & *`"metal."`* reveals |
| `135` | `00:02.25` | Tactile rubber-stamp slap | Acid Lime `SM_120 VERIFIED` sticker |
| `270, 300, 390` | `00:04.5–6.5` | Air-slice shutter whoosh -> heavy ceramic pop -> crisp sticker slap | Scene 02 Mosaic + `Just one wrapper.` + `Wait — 3,495 µs stall.` |
| **`540`** | **`00:09.0`** | **HARD GROOVE CUT TO SILENCE** + pure ceramic-glass chime (`E5 + B5 + F#6`) | **Scene 03 Carbon Black Intentional Pause (`Compile.`)** |
| `685–719` | `00:11.4–12.0` | Upward analog filter-sweep iris riser | Oxide Orange circle blooms out of 3D FERRUM die |
| **`720`** | **`00:12.0`** | **FULL GROOVE DROP** + punchy sub kick + ceramic pop | **Scene 04 Full-Bleed Oxide Brand Slam (`FERRUM`)** |
| `822` | `00:13.7` | Tactile stamp slap | Acid Lime `RELEASE v0.1.0` seal |
| `972` | `00:16.2` | Colour-block curtain whoosh | Carbon/Lime wipe into Scene 05 |
| `1035..1155` | `00:17.25–19.25` | 5 pitch-stepped Swiss precision detent clicks (`30f` cadence) | Exploded 3D stack leader lines `01`..`05` |
| `1332` | `00:22.2` | Dark shutter drop whoosh | Wipe into Scene 06 Product Demo |
| `1380..1436` | `00:23.0–23.9` | Delicate tactile keystroke micro-clicks | `$ ferrum serve` command typing |
| `1485` | `00:24.75` | Juicy ceramic pop | Magnified `CUDA Graphs [1, 2, 4, 8]` focus card pop-out |
| **`1560`** | **`00:26.0`** | **HEAVY MECHANICAL TOGGLE SNAP + ACID HARMONIC PING** | **Physical toggle snaps ON in Acid Lime (`147× LOWER DISPATCH`)** |
| `1722` | `00:28.7` | Acid Lime horizontal sweep whoosh | Wipe into Scene 07 Numerals |
| `1796..1964` | `00:29.9–32.7` | Numeral lock pop + 4 ladder detent clicks + 3 Acid Lime stat pops + stamp slap | `1,024.3 tok/s`, optimization bars, `895.2 / 9.57× / 0`, `MAX LOGIT DIFF = 0.0` |
| `2052, 2058, 2064` | `00:34.2–34.4` | 3 ascending 6-frame precision flash clicks | 3-frame colour-block flash transition |
| `2070, 2190, 2340` | `00:34.5–39.0` | Climax drop -> GitHub CTA pop -> warm stereo `Em9` chord sustain decaying cleanly to silence by `f=2520` | Scene 08 Split-Screen Paged-KV Finale |
