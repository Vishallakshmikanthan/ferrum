import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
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
import {
  beatPulse,
  easeOutProgress,
  elasticPop,
  impactShake,
  maskedReveal,
  squashStretchPop,
  stickerSlap,
} from '../identity/MotionKit';

/**
 * SCENE 01 — Opening Editorial Poster (0.0s – 4.5s | 270 frames @ 60fps)
 * Bone White Swiss poster + tactile studio 3D GPU module with cover seating, elastic typography,
 * drawing oxide brush underline, and beat-locked Acid Lime QC sticker stamp.
 */
export const Scene01Opening: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const pill = squashStretchPop(frame, fps, 4, 24, 0.1);
  const line1 = maskedReveal(frame, fps, 12, 118);
  const line2 = maskedReveal(frame, fps, 30, 118);
  const italicWord = elasticPop(frame, fps, 36, {damping: 11, stiffness: 200, mass: 0.72});
  const underlineDraw = easeOutProgress(frame, 48, 34);

  const subPop = maskedReveal(frame, fps, 88, 90);
  const arrowPop = elasticPop(frame, fps, 82, {damping: 12, stiffness: 230});
  const rulerReveal = easeOutProgress(frame, 108, 42);
  const specBlock = easeOutProgress(frame, 16, 26);

  // 3D GPU drops in with elastic bounce, smoked-resin cover settles smoothly onto aluminium standoffs
  const gpuDrop = elasticPop(frame, fps, 16, {damping: 12, stiffness: 155, mass: 0.9});
  const coverSeat = easeOutProgress(frame, 42, 42);
  const coverLift = interpolate(coverSeat, [0, 1], [0.46, 0]);
  const gpuOrbitY = interpolate(frame, [0, 270], [-0.94, -0.44]);
  const gpuFloatY = Math.sin(frame * 0.055) * 0.04;
  const beatBounce = beatPulse(frame, 8) * 0.014;

  const sticker = stickerSlap(frame, fps, 135, -3.5);
  const shake = impactShake(frame, 135, 5.5, 12);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        overflow: 'hidden',
        transform: `translate(${shake.x}px, ${shake.y}px)`,
      }}
    >
      {/* Dot grid on right half */}
      <TechnicalGrid
        variant="dots"
        spacing={38}
        color={FERRUM_PALETTE.carbon}
        opacity={0.14 * easeOutProgress(frame, 0, 24)}
        style={{left: '48%', width: '52%'}}
      />

      {/* Open Swiss Hairline Spec Block (top-right) */}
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
          opacity: specBlock,
          transform: `translateY(${interpolate(specBlock, [0, 1], [-18, 0])}px)`,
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
          <span
            style={{
              color: FERRUM_PALETTE.oxide,
              opacity: 0.65 + 0.35 * Math.sin(frame * 0.22),
            }}
          >
            ● ACTIVE
          </span>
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

      {/* Halftone fade bottom-left */}
      <HalftoneBlock
        width={420}
        height={240}
        cols={20}
        rows={11}
        color={FERRUM_PALETTE.titaniumDark}
        direction="left-to-right"
        maxRadius={4.2}
        style={{
          position: 'absolute',
          left: 56,
          bottom: 72,
          opacity: 0.32 * easeOutProgress(frame, 20, 35),
        }}
      />

      {/* Monumental Swiss Editorial Typography */}
      <div style={{position: 'absolute', top: 120, left: 88, zIndex: 10}}>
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
            opacity: pill.opacity,
            transform: `translateY(${pill.translateY}px) scale(${pill.scaleX}, ${pill.scaleY})`,
            transformOrigin: 'left center',
          }}
        >
          <span style={{color: FERRUM_PALETTE.oxide}}>01</span>
          <span>RUST + CUDA INFERENCE RUNTIME</span>
        </div>

        {/* Masked Line 1 */}
        <div style={{overflow: 'hidden', paddingBottom: 8}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 162,
              fontWeight: 700,
              letterSpacing: '-0.048em',
              lineHeight: 0.94,
              color: FERRUM_PALETTE.carbon,
              transform: line1.transform,
              opacity: line1.opacity,
            }}
          >
            Run models
          </div>
        </div>

        {/* Masked Line 2 + Expressive Italic Contrast */}
        <div style={{display: 'flex', alignItems: 'baseline', gap: 28, marginTop: 4}}>
          <div style={{overflow: 'hidden', paddingBottom: 14}}>
            <div
              style={{
                fontFamily: FONTS.display,
                fontSize: 162,
                fontWeight: 700,
                letterSpacing: '-0.048em',
                lineHeight: 0.94,
                color: FERRUM_PALETTE.carbon,
                transform: line2.transform,
                opacity: line2.opacity,
              }}
            >
              on raw
            </div>
          </div>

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
              opacity: interpolate(italicWord, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
              transform: `translateY(${interpolate(italicWord, [0, 1], [68, 0])}px) scale(${interpolate(italicWord, [0, 1], [0.84, 1])}) rotate(${interpolate(italicWord, [0, 1], [-4, 0])}deg)`,
              transformOrigin: 'left bottom',
            }}
          >
            metal.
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
                strokeDasharray={460}
                strokeDashoffset={460 * (1 - underlineDraw)}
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
            maxWidth: 720,
          }}
        >
          <div
            style={{
              transform: `scale(${arrowPop}) translate(${interpolate(arrowPop, [0, 1], [-22, 0])}px, ${interpolate(arrowPop, [0, 1], [-22, 0])}px)`,
              opacity: Math.min(1, arrowPop * 1.4),
            }}
          >
            <DirectionalArrow size={52} color={FERRUM_PALETTE.carbon} rotate={45} strokeWidth={5.5} />
          </div>
          <div style={{overflow: 'hidden'}}>
            <div
              style={{
                fontFamily: FONTS.manrope,
                fontSize: 27,
                fontWeight: 600,
                lineHeight: 1.38,
                color: FERRUM_PALETTE.carbon,
                opacity: 0.88 * subPop.opacity,
                transform: subPop.transform,
              }}
            >
              Qwen2.5-0.5B in native Rust &amp; sm_120 kernels.
              <br />
              <span style={{fontFamily: FONTS.mono, fontSize: 17, color: FERRUM_PALETTE.titaniumDark}}>
                494,032,768 PARAMS · ZERO PYTHON IN EXECUTION PATH
              </span>
            </div>
          </div>
        </div>

        {/* Unrolling vernier calibration ruler */}
        <div
          style={{
            marginTop: 54,
            width: 480,
            overflow: 'hidden',
            clipPath: `inset(0 ${(1 - rulerReveal) * 100}% 0 0)`,
          }}
        >
          <CalibrationRuler
            width={480}
            ticks={48}
            color={FERRUM_PALETTE.carbon}
            accentIndex={Math.min(47, Math.floor(24 + Math.sin(frame * 0.04) * 12))}
            accentColor={FERRUM_PALETTE.oxide}
          />
        </div>
      </div>

      {/* Hero Foreground Tactile 3D GPU Module */}
      <div
        style={{
          position: 'absolute',
          right: 12,
          bottom: 42,
          width: 1020,
          height: 760,
          zIndex: 18,
          pointerEvents: 'none',
          opacity: interpolate(gpuDrop, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
          transform: `translateY(${interpolate(gpuDrop, [0, 1], [110, 0])}px)`,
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
          <TactileGpuModule3D
            rotation={[0.38 + gpuFloatY * 0.4, gpuOrbitY, 0.11]}
            scale={(0.76 + gpuDrop * 0.2) * (1 + beatBounce)}
            coverLift={coverLift}
            coreLift={beatBounce * 2.2}
          />
        </ThreeCanvas>
      </div>

      {/* Beat-locked Die-Cut Acid Lime QC Sticker */}
      <TechSticker
        label="SM_120 VERIFIED"
        sublabel="0 SANITIZER ERRORS"
        bg={FERRUM_PALETTE.acidLime}
        fg={FERRUM_PALETTE.carbon}
        rotate={0}
        style={{
          position: 'absolute',
          right: 112,
          bottom: 92,
          zIndex: 25,
          opacity: sticker.opacity,
          transform: sticker.transform,
        }}
      />

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // 01"
        rightMeta="EDITION v0.1.0 · STUDIO SPEC"
        bottomLeft="FIG. 01 — ROUNDED CERAMIC & SMOKED-RESIN COMPUTE MODULE"
        bottomRight="NATIVE RUST · CUDA 13.5"
      />
      <PaperGrainOverlay opacity={0.055} seed={11} />
    </AbsoluteFill>
  );
};
