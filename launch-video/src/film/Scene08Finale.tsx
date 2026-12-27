import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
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
import {
  crispSnap,
  easeOutProgress,
  elasticPop,
  impactShake,
  maskedReveal,
  squashStretchPop,
  stickerSlap,
} from '../identity/MotionKit';

/**
 * SCENE 08 — Dynamic Split-Screen Finale (34.5s – 42.0s | 450 frames @ 60fps)
 * Left Carbon Black 3D studio macro of physical Paged-KV cartridges clicking into their
 * brushed-aluminium tray (`98.1% utilization.`) paired against the signature Oxide Orange
 * closing brand lockup, Acid Lime GitHub CTA pill, and clean 4.8-second readable hold.
 */
export const Scene08Finale: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const splitSlide = crispSnap(frame, fps, 0);
  const utilPct = interpolate(easeOutProgress(frame, 14, 48), [0, 1], [62.4, 98.1]);

  const markPop = elasticPop(frame, fps, 16, {damping: 11, stiffness: 225});
  const editionSticker = stickerSlap(frame, fps, 24, -2);
  const titlePop = elasticPop(frame, fps, 34, {damping: 13, stiffness: 210});
  const titleTracking = interpolate(titlePop, [0, 1], [0.1, -0.05]);

  const tag1 = maskedReveal(frame, fps, 62, 110);
  const tag2 = elasticPop(frame, fps, 76, {damping: 11.5, stiffness: 205});
  const rulerDraw = easeOutProgress(frame, 92, 34);

  const cta = squashStretchPop(frame, fps, 120, 46, 0.14);
  const ctaShake = impactShake(frame, 120, 6, 12);
  const footerIn = easeOutProgress(frame, 138, 22);

  // Subtle end-of-film studio vignette settle on final 24 frames (keeps logo clean)
  const endFade = interpolate(frame, [426, 450], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  // Living 3D rack rotation + cartridge click-wave phase
  const rackRotY = 0.42 + Math.sin(frame * 0.012) * 0.22;
  const rackPhase = frame / 60;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.carbon,
        overflow: 'hidden',
        transform: `translate(${ctaShake.x}px, ${ctaShake.y}px)`,
      }}
    >
      {/* LEFT 54%: Carbon Black 3D Macro Alcove */}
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

        {/* Top-left editorial callout */}
        <div
          style={{
            position: 'absolute',
            top: 102,
            left: 72,
            zIndex: 18,
            opacity: easeOutProgress(frame, 6, 20),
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
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              {utilPct.toFixed(1)}%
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

        {/* 3D Studio Render of Animated Paged KV Cartridge Rack */}
        <div
          style={{
            position: 'absolute',
            left: -20,
            top: 175,
            width: 1080,
            height: 780,
            zIndex: 14,
            pointerEvents: 'none',
            opacity: easeOutProgress(frame, 6, 22),
            transform: `translateY(${interpolate(splitSlide, [0, 1], [65, 0])}px)`,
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
            <PagedKvCartridgeRack3D rotation={[0.42, rackRotY, -0.06]} phase={rackPhase} />
          </ThreeCanvas>
        </div>

        {/* Bottom-left Material Legend */}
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
            opacity: easeOutProgress(frame, 42, 24),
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
          transform: `translateX(${interpolate(splitSlide, [0, 1], [890, 0])}px)`,
        }}
      >
        <MachinedDialGlyph
          size={340}
          color={FERRUM_PALETTE.carbon}
          accent={FERRUM_PALETTE.acidLime}
          rotation={32 + frame * 0.32}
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

        {/* Top Row: Geometric Mark + Edition Sticker */}
        <div style={{position: 'relative', zIndex: 12, display: 'flex', alignItems: 'center', gap: 22}}>
          <div style={{transform: `scale(${markPop}) rotate(${interpolate(markPop, [0, 1], [-18, 0])}deg)`}}>
            <FerrumMark2D
              size={84}
              bg={FERRUM_PALETTE.carbon}
              fg={FERRUM_PALETTE.bone}
              accent={FERRUM_PALETTE.oxide}
              dot={FERRUM_PALETTE.acidLime}
            />
          </div>
          <TechSticker
            label="OPEN SOURCE · v0.1.0"
            bg={FERRUM_PALETTE.boneBright}
            fg={FERRUM_PALETTE.carbon}
            rotate={0}
            style={{
              opacity: editionSticker.opacity,
              transform: editionSticker.transform,
            }}
          />
        </div>

        {/* Center Monumental Closing Signature */}
        <div style={{position: 'relative', zIndex: 12, marginTop: -12}}>
          <div style={{overflow: 'hidden'}}>
            <div
              style={{
                fontFamily: FONTS.display,
                fontSize: 152,
                fontWeight: 700,
                letterSpacing: `${titleTracking}em`,
                lineHeight: 0.88,
                color: FERRUM_PALETTE.carbon,
                transform: `translateY(${interpolate(titlePop, [0, 1], [110, 0])}px)`,
                opacity: interpolate(titlePop, [0, 0.2], [0, 1], {extrapolateRight: 'clamp'}),
              }}
            >
              FERRUM
            </div>
          </div>

          <div style={{marginTop: 26}}>
            <div style={{overflow: 'hidden'}}>
              <div
                style={{
                  fontFamily: FONTS.display,
                  fontSize: 52,
                  fontWeight: 700,
                  letterSpacing: '-0.03em',
                  lineHeight: 1.08,
                  color: FERRUM_PALETTE.boneBright,
                  transform: tag1.transform,
                  opacity: tag1.opacity,
                }}
              >
                Intelligence.
              </div>
            </div>
            <div
              style={{
                fontFamily: FONTS.serif,
                fontStyle: 'italic',
                fontSize: 70,
                fontWeight: 400,
                lineHeight: 1.0,
                color: FERRUM_PALETTE.boneBright,
                opacity: interpolate(tag2, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
                transform: `translateY(${interpolate(tag2, [0, 1], [34, 0])}px)`,
              }}
            >
              Forged in Rust.
            </div>
          </div>

          <div
            style={{
              marginTop: 36,
              width: 460,
              clipPath: `inset(0 ${(1 - rulerDraw) * 100}% 0 0)`,
            }}
          >
            <CalibrationRuler
              width={460}
              ticks={44}
              color={FERRUM_PALETTE.carbon}
              accentIndex={33}
              accentColor={FERRUM_PALETTE.acidLime}
            />
          </div>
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
              opacity: cta.opacity,
              transform: `translateY(${cta.translateY}px) scale(${cta.scaleX}, ${cta.scaleY})`,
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
              opacity: 0.84 * footerIn,
            }}
          >
            MIT / APACHE-2.0 · RUST 1.101 · CUDA 13.5 · ZERO CLOUD DEPENDENCIES
          </div>
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.bone}
        frameCode="FERRUM // 08"
        rightMeta="SPLIT-SCREEN FINALE · PAGED KV × BRAND LOCKUP"
      />
      <PaperGrainOverlay opacity={0.05} seed={88} />

      {/* Controlled clean end fade to Carbon Black */}
      {endFade > 0.005 && (
        <AbsoluteFill
          style={{
            backgroundColor: FERRUM_PALETTE.carbon,
            opacity: endFade,
            zIndex: 60,
            pointerEvents: 'none',
          }}
        />
      )}
    </AbsoluteFill>
  );
};
