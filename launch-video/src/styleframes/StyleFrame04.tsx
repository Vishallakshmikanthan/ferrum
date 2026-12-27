import React from 'react';
import {AbsoluteFill} from 'remotion';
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

/**
 * STYLE FRAME 04 — The Oxide Brand Slam
 * Palette: Full-bleed Signature Oxide Orange (#C34B27) + Carbon Black (#20211F) + Bone White + Acid Lime seal.
 * Archetype: High-energy chromatic poster slam with tactile 3D die apex & machined kinetic dials.
 */
export const StyleFrame04: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.oxide,
        overflow: 'hidden',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      {/* Left & Right Mid-Flank Precision Machined Calibration Dials — 100% clear of corner folio text */}
      <MachinedDialGlyph
        size={340}
        color={FERRUM_PALETTE.carbon}
        accent={FERRUM_PALETTE.acidLime}
        rotation={18}
        style={{position: 'absolute', top: 130, left: -170, opacity: 0.85}}
      />
      <MachinedDialGlyph
        size={380}
        color={FERRUM_PALETTE.bone}
        accent={FERRUM_PALETTE.acidLime}
        rotation={-24}
        style={{position: 'absolute', right: -190, bottom: 130, opacity: 0.85}}
      />

      {/* Printed halftone corner gradients for editorial print depth */}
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

      {/* Tactile 3D FERRUM Hardware Die floating above monumental wordmark */}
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
            width: 215,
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
          <FerrumDieMonogram3D variant="bone-chassis" rotation={[0.16, 0.24, -0.04]} scale={1.06} />
        </ThreeCanvas>
      </div>

      {/* Monumental Full-Width Brand Wordmark */}
      <div
        style={{
          position: 'relative',
          zIndex: 14,
          textAlign: 'center',
          marginTop: -18,
        }}
      >
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 224,
            fontWeight: 700,
            letterSpacing: '-0.045em',
            lineHeight: 0.88,
            color: FERRUM_PALETTE.carbon,
          }}
        >
          FERRUM
        </div>

        {/* Expressive Editorial Contrast Sub-headline */}
        <div
          style={{
            marginTop: 22,
            display: 'flex',
            alignItems: 'baseline',
            justifyContent: 'center',
            gap: 22,
          }}
        >
          <span
            style={{
              fontFamily: FONTS.display,
              fontSize: 56,
              fontWeight: 700,
              letterSpacing: '-0.03em',
              color: FERRUM_PALETTE.boneBright,
            }}
          >
            Rust control.
          </span>
          <span
            style={{
              fontFamily: FONTS.serif,
              fontStyle: 'italic',
              fontSize: 68,
              fontWeight: 400,
              color: FERRUM_PALETTE.boneBright,
            }}
          >
            CUDA muscle.
          </span>
        </div>

        {/* Acid Lime Die-Cut Industrial Seal + Calibration Ruler */}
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
            rotate={-1.5}
            pill
          />
          <CalibrationRuler
            width={560}
            ticks={50}
            color={FERRUM_PALETTE.carbon}
            accentIndex={25}
            accentColor={FERRUM_PALETTE.boneBright}
          />
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // SF-04"
        rightMeta="SIGNATURE IDENTITY · OXIDE #C34B27"
        bottomLeft="MIT / APACHE-2.0 · OPEN SOURCE AI RUNTIME"
        bottomRight="LOCAL LLM INFERENCE"
      />
      <PaperGrainOverlay opacity={0.055} seed={44} />
    </AbsoluteFill>
  );
};
