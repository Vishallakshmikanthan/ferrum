# FERRUM — Original Visual Identity & Motion Direction

> **Override Notice**: Replaces the earlier dark-metallic HUD aesthetic with an original Swiss-industrial × tactile studio hardware identity for **FERRUM**. Uses the reference film (`ref/`) strictly as a craft benchmark for motion rhythm, typography choreography, tactile 3D polish, foreground occlusion, and beat-synced sound — **never** its colour palette, branding, or compositions.

---

## 1. Original 5-Colour System (`src/identity/tokens.ts`)

| Token | Hex | Visual Role |
| :--- | :--- | :--- |
| **Bone White** | `#EDEAE2` | Primary light architectural paper canvas, studio ceramic highlights |
| **Carbon Black** | `#20211F` | Primary dark matte canvas, crisp editorial ink, soft-touch hardware |
| **Oxide Orange** | `#C34B27` | Signature FERRUM brand colour — anodized metal, focal accents, hero reveal |
| **Titanium Grey** | `#A8ADA3` | Brushed aluminium surfaces, drafting bands, secondary technical surfaces |
| **Acid Lime** | `#D6E84B` | Sparingly used highlight — active toggles, inspection stickers, performance indicators |

**Strict Exclusions**: Zero lavender, pastel purple, candy pink, neon cyan, generic sci-fi HUDs, excessive gradients, or conventional dashboard card grids. Every scene alternates light, dark, midtone, and signature Oxide fields to establish visual rhythm.

---

## 2. Typography System (`src/typography/fonts.ts`)

- **Oversized Headlines & Sculptural Numerals**: `Space Grotesk` (`400`–`700`) and `Manrope` (`500`–`800`), tightly tracked (`-0.04em` to `-0.06em`) with `tabular-nums`.
- **Expressive Editorial Contrast**: `Instrument Serif` (`400` regular + `400-italic`) paired inline against bold sans headlines (e.g., `Run models on raw` *`metal.`*, `Rust control.` *`CUDA muscle.`*, `1,024.3` *`tokens per second.`*).
- **Technical Specs, Code & Telemetry**: `JetBrains Mono` (`400`–`700`) strictly for real commands, crate names, kernel paths, and verified benchmark annotations.

---

## 3. Graphic Identity (`src/identity/EditorialGraphics.tsx`)

- Industrial corner registration marks, crop corners, and edge crosshairs (`RegistrationChrome`, `RegistrationTarget`).
- Architectural dot, line, and cross grids (`TechnicalGrid`) + subtle SVG `fractalNoise` printed-paper tooth (`PaperGrainOverlay`).
- Printed halftone dot fades (`HalftoneBlock`), vernier calibration rulers (`CalibrationRuler`), precision machined radial dials (`MachinedDialGlyph`), bold chamfered Swiss directional arrows (`DirectionalArrow`), and rotated die-cut industrial QC stickers (`TechSticker`).

---

## 4. 3D Material Direction (`src/identity/Studio3D.tsx`)

Deterministic Three.js + React Three Fiber (`@remotion/three`) rendered with `ACESFilmicToneMapping`, soft studio `<Environment>` daylight softboxes, procedural canvas PBR maps, and grounded contact shadows:
1. **Matte Ceramic** (`#DDD8CC`, micro-grain bump, restrained clearcoat)
2. **Brushed Aluminium** (`#C4C8C0`, anisotropic directional hairline bump/roughness)
3. **Anodized Oxide Metal** (`#C34B27`, satin metallic sheen)
4. **Soft-Touch Industrial Plastic** (`#232522`, matte tactile chassis)
5. **Translucent Smoked Resin** (`#313430`, high-clearcoat alpha-safe polycarbonate cover)
6. **Precision-Machined Details** (bevelled `RoundedBox` chamfers, alignment pins, standoff posts, Acid Lime status studs)

---

## 5. Mandatory 8-Frame Design Review Matrix (`src/styleframes/`)

| Frame | Composition ID | Ground Rhythm | Composition Archetype |
| :---: | :--- | :--- | :--- |
| **SF-01** | `SF01-OpeningPoster` | Bone White `#EDEAE2` | Swiss poster headline + foreground overlapping 3D rounded GPU module |
| **SF-02** | `SF02-StallCollage` | 4-Panel Mosaic (Titanium/Carbon/Oxide/Bone) | Full-bleed technical stall collage occluded by dual floating plaques |
| **SF-03** | `SF03-CarbonPause` | Carbon Black `#20211F` | Minimalist centered 3D hardware die — dramatic intentional pause |
| **SF-04** | `SF04-OxideSlam` | Oxide Orange `#C34B27` | Full-bleed chromatic brand slam + machined dials + Acid Lime seal |
| **SF-05** | `SF05-ModularStack3D` | Titanium `#A8ADA3` / Bone `#EDEAE2` | Isometric 3D exploded 5-material architecture stack + hairline leaders |
| **SF-06** | `SF06-ProductZoomDemo` | Carbon `#20211F` / Bone Console | Tilted industrial console + foreground magnified CUDA Graphs toggle pop-out |
| **SF-07** | `SF07-MeasuredNumerals` | Bone `#EDEAE2` / Acid Lime `#D6E84B` | Anti-dashboard sculptural numerals (`1,024.3`) + vertical Acid Lime spec slab |
| **SF-08** | `SF08-PagedKvFinale` | Carbon `#20211F` / Oxide `#C34B27` | Split-screen 3D Paged-KV cartridge rack + closing FERRUM brand lockup |

---

## 6. Motion & Sound Direction (Ready for Full Film Execution Upon Approval)

- **Tempo**: `124 BPM` groovy electronic percussion, syncopated analog bassline, crisp snare/hi-hat pockets, warm analog synth stabs, and tactile mechanical foley (camera shutter clicks, ceramic tile locks, toggle snaps, filtered sweeps, and hard silence drop at SF-03).
- **Motion Vocabulary**: Elastic spring entrances with coupled squash-and-stretch, colour-block wipes, foreground occlusion push-ins, radial iris expansion from the FERRUM die (`SF-03 -> SF-04`), 3D exploded layer assembly (`SF-05`), mechanical switch snap (`SF-06`), kinetic numeral cascades (`SF-07`), and beat-locked match-cut finale (`SF-08`).
