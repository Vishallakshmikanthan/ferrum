import React from 'react';
import {AbsoluteFill} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  CalibrationRuler,
  DirectionalArrow,
  HalftoneBlock,
  PaperGrainOverlay,
  RegistrationChrome,
  TechnicalGrid,
  TechSticker,
} from '../identity/EditorialGraphics';
import {StudioCamera, StudioLightRig, TactileGpuModule3D} from '../identity/Studio3D';

/**
 * STYLE FRAME 01 — The Opening Editorial Poster
 * Palette: Bone White (#EDEAE2) primary + Carbon Black (#20211F) ink + Oxide Orange (#C34B27) accent + Acid Lime sticker.
 * Archetype: Swiss Editorial Poster with foreground overlapping 3D tactile GPU module.
 */
export const StyleFrame01: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        overflow: 'hidden',
      }}
    >
      {/* Architectural dot grid confined asymmetrically to right half */}
      <TechnicalGrid
        variant="dots"
        spacing={38}
        color={FERRUM_PALETTE.carbon}
        opacity={0.14}
        style={{left: '48%', width: '52%'}}
      />

      {/* Open Swiss Hairline Spec Block (NO rounded gray card box!) */}
      <div
        style={{
          position: 'absolute',
          top: 98,
          right: 88,
          width: 440,
          borderTop: `2.5px solid ${FERRUM_PALETTE.carbon}`,
          borderBottom: `1.5px solid rgba(32, 33, 31, 0.28)`,
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
          padding: '18px 0 20px',
          zIndex: 12,
        }}
      >
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            fontFamily: FONTS.mono,
            fontSize: 13.5,
            fontWeight: 700,
            color: FERRUM_PALETTE.carbon,
            letterSpacing: '0.1em',
          }}
        >
          <span>SPEC // TARGET SILICON</span>
          <span style={{color: FERRUM_PALETTE.oxide}}>● ACTIVE</span>
        </div>
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 38,
            fontWeight: 700,
            letterSpacing: '-0.03em',
            color: FERRUM_PALETTE.carbon,
            lineHeight: 1.05,
          }}
        >
          RTX 5070 · sm_120
        </div>
        <div
          style={{
            fontFamily: FONTS.mono,
            fontSize: 13.5,
            fontWeight: 600,
            color: FERRUM_PALETTE.titaniumDark,
            letterSpacing: '0.04em',
          }}
        >
          36 SMs · 8 GiB GDDR7 · 317.7 GB/s BW
        </div>
      </div>

      {/* Printed halftone fade anchored bottom-left */}
      <HalftoneBlock
        width={420}
        height={240}
        cols={20}
        rows={11}
        color={FERRUM_PALETTE.titaniumDark}
        direction="left-to-right"
        maxRadius={4.2}
        style={{position: 'absolute', left: 56, bottom: 72, opacity: 0.32}}
      />

      {/* Monumental Swiss Editorial Typography */}
      <div
        style={{
          position: 'absolute',
          top: 120,
          left: 88,
          zIndex: 10,
        }}
      >
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 12,
            padding: '7px 16px',
            borderRadius: 999,
            border: `1.5px solid ${FERRUM_PALETTE.carbon}`,
            fontFamily: FONTS.mono,
            fontSize: 14,
            fontWeight: 600,
            letterSpacing: '0.1em',
            color: FERRUM_PALETTE.carbon,
            marginBottom: 28,
          }}
        >
          <span style={{color: FERRUM_PALETTE.oxide}}>01</span>
          <span>RUST + CUDA INFERENCE RUNTIME</span>
        </div>

        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 162,
            fontWeight: 700,
            letterSpacing: '-0.048em',
            lineHeight: 0.94,
            color: FERRUM_PALETTE.carbon,
          }}
        >
          Run models
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'baseline',
            gap: 28,
            marginTop: 8,
          }}
        >
          <span
            style={{
              fontFamily: FONTS.display,
              fontSize: 162,
              fontWeight: 700,
              letterSpacing: '-0.048em',
              lineHeight: 0.94,
              color: FERRUM_PALETTE.carbon,
            }}
          >
            on raw
          </span>
          <span
            style={{
              fontFamily: FONTS.serif,
              fontStyle: 'italic',
              fontSize: 194,
              fontWeight: 400,
              letterSpacing: '-0.02em',
              lineHeight: 0.88,
              color: FERRUM_PALETTE.oxide,
              position: 'relative',
              display: 'inline-block',
            }}
          >
            metal.
            {/* Precision editorial vector underline */}
            <svg
              width={440}
              height={24}
              viewBox="0 0 440 24"
              style={{position: 'absolute', left: -8, bottom: -16}}
            >
              <path
                d="M 4 16 Q 210 4 434 14"
                fill="none"
                stroke={FERRUM_PALETTE.oxide}
                strokeWidth={5.5}
                strokeLinecap="round"
              />
            </svg>
          </span>
        </div>

        {/* Editorial sub-caption & geometric directional cue */}
        <div
          style={{
            marginTop: 58,
            display: 'flex',
            alignItems: 'center',
            gap: 24,
            maxWidth: 680,
          }}
        >
          <DirectionalArrow size={52} color={FERRUM_PALETTE.carbon} rotate={45} strokeWidth={5.5} />
            <div
              style={{
                fontFamily: FONTS.manrope,
                fontSize: 27,
                fontWeight: 600,
                lineHeight: 1.38,
                color: FERRUM_PALETTE.carbon,
                opacity: 0.88,
              }}
            >
              Qwen2.5-0.5B in native Rust &amp; sm_120 kernels.
              <br />
              <span style={{fontFamily: FONTS.mono, fontSize: 17, color: FERRUM_PALETTE.titaniumDark}}>
                494,032,768 PARAMS · ZERO PYTHON IN EXECUTION PATH
              </span>
            </div>
        </div>

        <CalibrationRuler
          width={480}
          ticks={48}
          color={FERRUM_PALETTE.carbon}
          accentIndex={34}
          accentColor={FERRUM_PALETTE.oxide}
          style={{marginTop: 54}}
        />
      </div>

      {/* Hero Foreground Tactile 3D GPU Module framed cleanly inside lower-right */}
      <div
        style={{
          position: 'absolute',
          right: 12,
          bottom: 42,
          width: 1020,
          height: 760,
          zIndex: 18,
          pointerEvents: 'none',
        }}
      >
        <ThreeCanvas
          width={1020}
          height={760}
          shadows
          gl={{
            antialias: true,
            alpha: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.04,
          }}
        >
          <StudioCamera position={[0.35, 3.35, 7.15]} target={[0, -0.04, 0]} fov={29} />
          <StudioLightRig mode="light" shadowY={-1.08} shadowOpacity={0.2} />
          <TactileGpuModule3D rotation={[0.38, -0.54, 0.11]} scale={0.96} />
        </ThreeCanvas>
      </div>

      {/* Die-cut industrial inspection sticker overlapping near 3D object */}
      <TechSticker
        label="SM_120 VERIFIED"
        sublabel="0 SANITIZER ERRORS"
        bg={FERRUM_PALETTE.acidLime}
        fg={FERRUM_PALETTE.carbon}
        rotate={-3.5}
        style={{
          position: 'absolute',
          right: 112,
          bottom: 92,
          zIndex: 25,
        }}
      />

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // SF-01"
        rightMeta="EDITION v0.1.0 · STUDIO SPEC"
        bottomLeft="FIG. 01 — ROUNDED CERAMIC & SMOKED-RESIN COMPUTE MODULE"
        bottomRight="1920 × 1080 · BONE WHITE / OXIDE"
      />
      <PaperGrainOverlay opacity={0.055} seed={11} />
    </AbsoluteFill>
  );
};
