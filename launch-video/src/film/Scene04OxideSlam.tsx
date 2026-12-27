import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  CalibrationRuler,
  HalftoneBlock,
  MachinedDialGlyph,
  PaperGrainOverlay,
  RegistrationChrome,
  TechSticker,
} from '../identity/EditorialGraphics';
import {FerrumDieMonogram3D, StudioCamera, StudioLightRig} from '../identity/Studio3D';
import {
  beatPulse,
  easeOutProgress,
  elasticPop,
  impactShake,
  maskedReveal,
  stickerSlap,
} from '../identity/MotionKit';

/**
 * SCENE 04 — The Oxide Brand Slam (12.0s – 16.5s | 270 frames @ 60fps)
 * Full-bleed Oxide Orange drop: radial precision tick burst around rebounding 3D FERRUM die,
 * kinetic tracking squeeze on monumental FERRUM wordmark, mixed sans/italic tagline,
 * rotating flank machined dials, and Acid Lime release seal slap.
 */
export const Scene04OxideSlam: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const slamShake = impactShake(frame, 0, 9.5, 16);
  const diePop = elasticPop(frame, fps, 0, {damping: 10.5, stiffness: 220, mass: 0.7});
  const wordPop = elasticPop(frame, fps, 4, {damping: 13, stiffness: 210, mass: 0.78});
  const trackingEm = interpolate(wordPop, [0, 1], [0.14, -0.045]);

  const subLeft = maskedReveal(frame, fps, 44, 110);
  const subRight = elasticPop(frame, fps, 68, {damping: 11.5, stiffness: 205});
  const seal = stickerSlap(frame, fps, 102, -1.5);
  const rulerOpen = easeOutProgress(frame, 118, 36);

  // Radial geometric burst ticks shooting outward on the beat drop (f=0..34)
  const burstProgress = easeOutProgress(frame, 0, 30);
  const burstOpacity = interpolate(frame, [0, 8, 22, 34], [0, 1, 0.9, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const pulse = beatPulse(frame, 8);
  const dieRotY = interpolate(frame, [0, 270], [-0.45, 0.34]);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.oxide,
        overflow: 'hidden',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        transform: `translate(${slamShake.x}px, ${slamShake.y}px)`,
      }}
    >
      {/* Left & Right Mid-Flank Machined Calibration Dials rotating continuously */}
      <MachinedDialGlyph
        size={340}
        color={FERRUM_PALETTE.carbon}
        accent={FERRUM_PALETTE.acidLime}
        rotation={18 + frame * 0.42}
        style={{position: 'absolute', top: 130, left: -170, opacity: 0.85}}
      />
      <MachinedDialGlyph
        size={380}
        color={FERRUM_PALETTE.bone}
        accent={FERRUM_PALETTE.acidLime}
        rotation={-24 - frame * 0.36}
        style={{position: 'absolute', right: -190, bottom: 130, opacity: 0.85}}
      />

      {/* Printed halftone corner gradients */}
      <HalftoneBlock
        width={380}
        height={220}
        cols={18}
        rows={10}
        color={FERRUM_PALETTE.carbon}
        direction="left-to-right"
        maxRadius={4.5}
        style={{position: 'absolute', left: 56, bottom: 72, opacity: 0.24}}
      />
      <HalftoneBlock
        width={340}
        height={200}
        cols={16}
        rows={9}
        color={FERRUM_PALETTE.bone}
        direction="top-to-bottom"
        maxRadius={4.0}
        style={{position: 'absolute', right: 64, top: 76, opacity: 0.22}}
      />

      {/* Radial Precision Tick Burst radiating from 3D die on Beat Drop */}
      {burstOpacity > 0.01 && (
        <svg
          width={520}
          height={520}
          viewBox="0 0 520 520"
          style={{
            position: 'absolute',
            top: 26,
            left: '50%',
            transform: 'translateX(-50%)',
            opacity: burstOpacity,
            zIndex: 11,
            pointerEvents: 'none',
          }}
        >
          {Array.from({length: 12}).map((_, i) => {
            const angle = (i / 12) * Math.PI * 2;
            const r1 = 105 + burstProgress * 95;
            const r2 = r1 + 36 * (1 - burstProgress * 0.45);
            return (
              <line
                key={i}
                x1={260 + Math.cos(angle) * r1}
                y1={260 + Math.sin(angle) * r1}
                x2={260 + Math.cos(angle) * r2}
                y2={260 + Math.sin(angle) * r2}
                stroke={i % 3 === 0 ? FERRUM_PALETTE.acidLime : FERRUM_PALETTE.boneBright}
                strokeWidth={i % 3 === 0 ? 5.5 : 3.5}
                strokeLinecap="round"
              />
            );
          })}
        </svg>
      )}

      {/* Rebounding Tactile 3D FERRUM Die */}
      <div
        style={{
          width: 390,
          height: 300,
          marginTop: -24,
          position: 'relative',
          zIndex: 12,
        }}
      >
        <div
          style={{
            position: 'absolute',
            left: '50%',
            bottom: 22,
            width: 215 * (0.85 + diePop * 0.15),
            height: 30,
            transform: 'translateX(-50%)',
            borderRadius: '50%',
            background: 'radial-gradient(ellipse at center, rgba(32,12,6,0.44) 0%, rgba(32,12,6,0) 72%)',
            pointerEvents: 'none',
          }}
        />
        <ThreeCanvas
          width={390}
          height={300}
          shadows
          gl={{
            antialias: true,
            alpha: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.04,
          }}
        >
          <StudioCamera position={[0, 0.2, 5.25]} target={[0, 0, 0]} fov={30} />
          <StudioLightRig mode="oxide" showFloorShadow={false} />
          <FerrumDieMonogram3D
            variant="bone-chassis"
            rotation={[0.16, dieRotY, -0.04 + Math.sin(frame * 0.06) * 0.03]}
            scale={(0.65 + diePop * 0.41) * (1 + pulse * 0.025)}
          />
        </ThreeCanvas>
      </div>

      {/* Monumental Wordmark with Animated Tracking Squeeze */}
      <div
        style={{
          position: 'relative',
          zIndex: 14,
          textAlign: 'center',
          marginTop: -18,
        }}
      >
        <div style={{overflow: 'hidden', padding: '0 40px'}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 224,
              fontWeight: 700,
              letterSpacing: `${trackingEm}em`,
              lineHeight: 0.88,
              color: FERRUM_PALETTE.carbon,
              transform: `translateY(${interpolate(wordPop, [0, 1], [115, 0])}px) scale(${0.92 + wordPop * 0.08})`,
              opacity: interpolate(wordPop, [0, 0.2], [0, 1], {extrapolateRight: 'clamp'}),
            }}
          >
            FERRUM
          </div>
        </div>

        {/* Expressive Mixed Sans + Italic Serif Tagline */}
        <div
          style={{
            marginTop: 22,
            display: 'flex',
            alignItems: 'baseline',
            justifyContent: 'center',
            gap: 22,
          }}
        >
          <div style={{overflow: 'hidden'}}>
            <div
              style={{
                fontFamily: FONTS.display,
                fontSize: 56,
                fontWeight: 700,
                letterSpacing: '-0.03em',
                color: FERRUM_PALETTE.boneBright,
                transform: subLeft.transform,
                opacity: subLeft.opacity,
              }}
            >
              Rust control.
            </div>
          </div>
          <span
            style={{
              fontFamily: FONTS.serif,
              fontStyle: 'italic',
              fontSize: 68,
              fontWeight: 400,
              color: FERRUM_PALETTE.boneBright,
              opacity: interpolate(subRight, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
              transform: `translateY(${interpolate(subRight, [0, 1], [42, 0])}px) scale(${interpolate(subRight, [0, 1], [0.88, 1])})`,
              display: 'inline-block',
            }}
          >
            CUDA muscle.
          </span>
        </div>

        {/* Acid Lime Die-Cut Industrial Seal + Expanding Calibration Ruler */}
        <div
          style={{
            marginTop: 36,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 22,
          }}
        >
          <TechSticker
            label="RELEASE v0.1.0"
            sublabel="243 TESTS · 0 SANITIZER FINDINGS"
            bg={FERRUM_PALETTE.acidLime}
            fg={FERRUM_PALETTE.carbon}
            rotate={0}
            pill
            style={{
              opacity: seal.opacity,
              transform: seal.transform,
            }}
          />
          <div
            style={{
              width: 560,
              clipPath: `inset(0 ${(1 - rulerOpen) * 50}% 0 ${(1 - rulerOpen) * 50}%)`,
            }}
          >
            <CalibrationRuler
              width={560}
              ticks={50}
              color={FERRUM_PALETTE.carbon}
              accentIndex={25}
              accentColor={FERRUM_PALETTE.boneBright}
            />
          </div>
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // 04"
        rightMeta="SIGNATURE IDENTITY · OXIDE #C34B27"
        bottomLeft="MIT / APACHE-2.0 · OPEN SOURCE AI RUNTIME"
        bottomRight="LOCAL LLM INFERENCE"
      />
      <PaperGrainOverlay opacity={0.055} seed={44} />
    </AbsoluteFill>
  );
};
