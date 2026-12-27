import React from 'react';
import {AbsoluteFill} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE, FERRUM_SHADOWS} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  CalibrationRuler,
  DirectionalArrow,
  FerrumMark2D,
  HalftoneBlock,
  MachinedDialGlyph,
  PaperGrainOverlay,
  RegistrationChrome,
  TechnicalGrid,
  TechSticker,
} from '../identity/EditorialGraphics';
import {PagedKvCartridgeRack3D, StudioCamera, StudioLightRig} from '../identity/Studio3D';

/**
 * STYLE FRAME 08 — Dynamic Split-Screen: 3D Paged-KV Tensor Matrix + Oxide Closing Brand Lockup
 * Palette: Carbon Black (#20211F) 3D studio left + Oxide Orange (#C34B27) poster right + Bone & Acid Lime.
 * Archetype: Asymmetric 54/46 split-screen pairing tactile 3D hardware macro with editorial closing signature.
 */
export const StyleFrame08: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.carbon,
        overflow: 'hidden',
      }}
    >
      {/* LEFT 54%: Carbon Black 3D Macro Alcove — Tactile Paged KV Memory Cartridges */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          bottom: 0,
          width: 1036,
          backgroundColor: FERRUM_PALETTE.carbon,
          overflow: 'hidden',
        }}
      >
        <TechnicalGrid variant="crosses" spacing={48} color={FERRUM_PALETTE.titanium} opacity={0.14} />

        {/* Top-left editorial technical callout */}
        <div
          style={{
            position: 'absolute',
            top: 102,
            left: 72,
            zIndex: 18,
          }}
        >
          <div
            style={{
              fontFamily: FONTS.mono,
              fontSize: 14,
              fontWeight: 700,
              letterSpacing: '0.12em',
              color: FERRUM_PALETTE.acidLime,
              marginBottom: 10,
            }}
          >
            PAGED KV BLOCK POOL · 16 TOKENS / BLOCK
          </div>
          <div style={{display: 'flex', alignItems: 'baseline', gap: 18}}>
            <span
              style={{
                fontFamily: FONTS.display,
                fontSize: 84,
                fontWeight: 700,
                letterSpacing: '-0.045em',
                color: FERRUM_PALETTE.bone,
                lineHeight: 0.92,
              }}
            >
              98.1%
            </span>
            <span
              style={{
                fontFamily: FONTS.serif,
                fontStyle: 'italic',
                fontSize: 58,
                color: FERRUM_PALETTE.titaniumLight,
              }}
            >
              utilization.
            </span>
          </div>
        </div>

        {/* 3D Studio Render of Paged KV Cartridge Rack */}
        <div
          style={{
            position: 'absolute',
            left: -20,
            top: 175,
            width: 1080,
            height: 780,
            zIndex: 14,
            pointerEvents: 'none',
          }}
        >
          <ThreeCanvas
            width={1080}
            height={780}
            shadows
            gl={{
              antialias: true,
              alpha: true,
              toneMapping: THREE.ACESFilmicToneMapping,
              toneMappingExposure: 1.06,
            }}
          >
            <StudioCamera position={[0, 3.35, 6.75]} target={[0, -0.02, 0]} fov={30} />
            <StudioLightRig mode="dark" shadowY={-1.14} shadowOpacity={0.38} />
            <PagedKvCartridgeRack3D rotation={[0.42, 0.56, -0.06]} />
          </ThreeCanvas>
        </div>

        {/* Bottom-left Physical Material Legend */}
        <div
          style={{
            position: 'absolute',
            left: 72,
            bottom: 84,
            right: 60,
            zIndex: 18,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{display: 'flex', gap: 22, fontFamily: FONTS.mono, fontSize: 14, fontWeight: 600}}>
            <span style={{display: 'flex', alignItems: 'center', gap: 8, color: FERRUM_PALETTE.bone}}>
              <span style={{width: 11, height: 11, borderRadius: 2, backgroundColor: FERRUM_PALETTE.acidLime}} />
              SHARED PREFIX (REF=2)
            </span>
            <span style={{display: 'flex', alignItems: 'center', gap: 8, color: FERRUM_PALETTE.bone}}>
              <span style={{width: 11, height: 11, borderRadius: 2, backgroundColor: FERRUM_PALETTE.oxide}} />
              ACTIVE DECODE
            </span>
            <span style={{display: 'flex', alignItems: 'center', gap: 8, color: FERRUM_PALETTE.titanium}}>
              <span
                style={{
                  width: 11,
                  height: 11,
                  borderRadius: 2,
                  border: `1.5px solid ${FERRUM_PALETTE.titanium}`,
                }}
              />
              12 KiB/TOK
            </span>
          </div>
        </div>
      </div>

      {/* RIGHT 46%: Signature Oxide Orange Full-Bleed Closing Lockup */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          right: 0,
          bottom: 0,
          width: 884,
          backgroundColor: FERRUM_PALETTE.oxide,
          borderLeft: `4px solid ${FERRUM_PALETTE.bone}`,
          padding: '104px 76px 84px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          overflow: 'hidden',
        }}
      >
        {/* Rotating Machined Dial cropped cleanly clear of top-right folio */}
        <MachinedDialGlyph
          size={340}
          color={FERRUM_PALETTE.carbon}
          accent={FERRUM_PALETTE.acidLime}
          rotation={32}
          style={{position: 'absolute', right: -190, top: -135, opacity: 0.68}}
        />
        <HalftoneBlock
          width={320}
          height={140}
          cols={16}
          rows={7}
          color={FERRUM_PALETTE.carbon}
          direction="left-to-right"
          maxRadius={3.4}
          style={{position: 'absolute', left: 32, bottom: 205, opacity: 0.18}}
        />

        {/* Top Row: Geometric Brand Mark + Edition Sticker */}
        <div style={{position: 'relative', zIndex: 12, display: 'flex', alignItems: 'center', gap: 22}}>
          <FerrumMark2D
            size={84}
            bg={FERRUM_PALETTE.carbon}
            fg={FERRUM_PALETTE.bone}
            accent={FERRUM_PALETTE.oxide}
            dot={FERRUM_PALETTE.acidLime}
          />
          <TechSticker
            label="OPEN SOURCE · v0.1.0"
            bg={FERRUM_PALETTE.boneBright}
            fg={FERRUM_PALETTE.carbon}
            rotate={-2}
          />
        </div>

        {/* Center Monumental Closing Signature */}
        <div style={{position: 'relative', zIndex: 12, marginTop: -12}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 152,
              fontWeight: 700,
              letterSpacing: '-0.05em',
              lineHeight: 0.88,
              color: FERRUM_PALETTE.carbon,
            }}
          >
            FERRUM
          </div>

          <div
            style={{
              marginTop: 26,
              fontFamily: FONTS.display,
              fontSize: 52,
              fontWeight: 700,
              letterSpacing: '-0.03em',
              lineHeight: 1.08,
              color: FERRUM_PALETTE.boneBright,
            }}
          >
            Intelligence.
            <br />
            <span
              style={{
                fontFamily: FONTS.serif,
                fontStyle: 'italic',
                fontSize: 70,
                fontWeight: 400,
                lineHeight: 1.0,
              }}
            >
              Forged in Rust.
            </span>
          </div>

          <CalibrationRuler
            width={460}
            ticks={44}
            color={FERRUM_PALETTE.carbon}
            accentIndex={33}
            accentColor={FERRUM_PALETTE.acidLime}
            style={{marginTop: 36}}
          />
        </div>

        {/* Bottom Neo-Brutalist Acid Lime Repository CTA Pill */}
        <div style={{position: 'relative', zIndex: 12}}>
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 18,
              backgroundColor: FERRUM_PALETTE.acidLime,
              color: FERRUM_PALETTE.carbon,
              border: `3px solid ${FERRUM_PALETTE.carbon}`,
              borderRadius: 999,
              padding: '20px 34px',
              boxShadow: FERRUM_SHADOWS.brutalCarbon,
            }}
          >
            <span
              style={{
                fontFamily: FONTS.mono,
                fontSize: 21,
                fontWeight: 700,
                letterSpacing: '-0.01em',
              }}
            >
              github.com/Vishallakshmikanthan/ferrum
            </span>
            <DirectionalArrow size={26} color={FERRUM_PALETTE.carbon} strokeWidth={6.5} />
          </div>

          <div
            style={{
              marginTop: 22,
              fontFamily: FONTS.mono,
              fontSize: 14,
              fontWeight: 700,
              letterSpacing: '0.1em',
              color: FERRUM_PALETTE.carbon,
              opacity: 0.84,
            }}
          >
            MIT / APACHE-2.0 · RUST 1.101 · CUDA 13.5 · ZERO CLOUD DEPENDENCIES
          </div>
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.bone}
        frameCode="FERRUM // SF-08"
        rightMeta="SPLIT-SCREEN FINALE · PAGED KV × BRAND LOCKUP"
      />
      <PaperGrainOverlay opacity={0.05} seed={88} />
    </AbsoluteFill>
  );
};
