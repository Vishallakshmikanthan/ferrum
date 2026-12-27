import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  DirectionalArrow,
  PaperGrainOverlay,
  RegistrationChrome,
  TechnicalGrid,
  TechSticker,
} from '../identity/EditorialGraphics';
import {ModularStack3D, StudioCamera, StudioLightRig} from '../identity/Studio3D';
import {
  crispSnap,
  easeOutProgress,
  elasticPop,
  maskedReveal,
  stickerSlap,
} from '../identity/MotionKit';

const STACK_CALLOUTS = [
  {
    idx: '01',
    crate: 'ferrum-server · ferrum-cli',
    spec: 'Axum HTTP/SSE · 127.0.0.1:8080',
    material: 'MATTE CERAMIC',
    top: 190,
    highlight: false,
    delay: 45,
  },
  {
    idx: '02',
    crate: 'ferrum-scheduler',
    spec: 'Continuous batching · chunked prefill',
    material: 'BRUSHED ALUMINIUM',
    top: 342,
    highlight: false,
    delay: 75,
  },
  {
    idx: '03',
    crate: 'ferrum-kv',
    spec: '16-tok blocks · CoW · 98.1% util',
    material: 'SMOKED RESIN + BLOCKS',
    top: 496,
    highlight: true,
    delay: 105,
  },
  {
    idx: '04',
    crate: 'ferrum-cuda',
    spec: 'kernels/cuda/*.cu · Split-K · Graphs [1,2,4,8]',
    material: 'ANODIZED OXIDE',
    top: 648,
    highlight: false,
    delay: 135,
  },
  {
    idx: '05',
    crate: 'RTX 5070 · sm_120',
    spec: '36 SMs · 8 GiB GDDR7 · 317.7 GB/s',
    material: 'SOFT-TOUCH CARBON',
    top: 800,
    highlight: false,
    delay: 165,
  },
];

/**
 * SCENE 05 — Modular Architecture 3D Assembly (16.5s – 22.5s | 360 frames @ 60fps)
 * 5 physical material slabs start compacted as one solid machined block, then explode cleanly
 * along brushed-aluminium guide pins as Swiss leader lines draw out on consecutive beats.
 */
export const Scene05Stack3D: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const bandIn = crispSnap(frame, fps, 0);
  const badge = stickerSlap(frame, fps, 26, -2);
  const h1 = maskedReveal(frame, fps, 36, 115);
  const h2 = maskedReveal(frame, fps, 50, 115);
  const arrow = elasticPop(frame, fps, 68, {damping: 12, stiffness: 220});

  // Tactile 3D explosion: starts compact (0.24), snaps outward along pins to 0.78!
  const explodeSpring = elasticPop(frame, fps, 12, {damping: 13, stiffness: 130, mass: 0.95});
  const spread = interpolate(explodeSpring, [0, 1], [0.24, 0.77]);
  const stackRotY = interpolate(frame, [0, 360], [-0.88, -0.44]);
  const stackTiltX = 0.38 + Math.sin(frame * 0.03) * 0.035;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        overflow: 'hidden',
      }}
    >
      {/* Left 33% Architectural Drafting Band in Titanium Grey */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          bottom: 0,
          width: 610,
          backgroundColor: FERRUM_PALETTE.titanium,
          borderRight: `2.5px solid ${FERRUM_PALETTE.carbon}`,
          overflow: 'hidden',
          transform: `translateX(${interpolate(bandIn, [0, 1], [-620, 0])}px)`,
        }}
      >
        <TechnicalGrid variant="crosses" spacing={44} color={FERRUM_PALETTE.carbon} opacity={0.16} />

        {/* Oversized Cropped Chapter Numeral drifting gently */}
        <div
          style={{
            position: 'absolute',
            top: 46 + interpolate(bandIn, [0, 1], [-80, 0]),
            left: -22,
            fontFamily: FONTS.display,
            fontSize: 310,
            fontWeight: 700,
            letterSpacing: '-0.06em',
            lineHeight: 0.82,
            color: FERRUM_PALETTE.carbon,
            opacity: 0.14,
            userSelect: 'none',
          }}
        >
          05
        </div>

        {/* Bottom-left Editorial Headline inside Drafting Band */}
        <div
          style={{
            position: 'absolute',
            left: 68,
            right: 52,
            bottom: 108,
            zIndex: 10,
          }}
        >
          <TechSticker
            label="#![FORBID(UNSAFE_CODE)]"
            bg={FERRUM_PALETTE.carbon}
            fg={FERRUM_PALETTE.acidLime}
            borderColor={FERRUM_PALETTE.carbon}
            rotate={0}
            style={{
              marginBottom: 30,
              opacity: badge.opacity,
              transform: badge.transform,
            }}
          />

          <div style={{overflow: 'hidden'}}>
            <div
              style={{
                fontFamily: FONTS.display,
                fontSize: 88,
                fontWeight: 700,
                letterSpacing: '-0.045em',
                lineHeight: 0.96,
                color: FERRUM_PALETTE.carbon,
                transform: h1.transform,
                opacity: h1.opacity,
              }}
            >
              Zero glue.
            </div>
          </div>
          <div style={{overflow: 'hidden', paddingBottom: 8}}>
            <div
              style={{
                fontFamily: FONTS.serif,
                fontStyle: 'italic',
                fontSize: 92,
                fontWeight: 400,
                lineHeight: 0.96,
                color: FERRUM_PALETTE.boneBright,
                marginTop: 6,
                transform: h2.transform,
                opacity: h2.opacity,
              }}
            >
              Full stack.
            </div>
          </div>

          <div
            style={{
              marginTop: 28,
              display: 'flex',
              alignItems: 'center',
              gap: 18,
              opacity: Math.min(1, arrow * 1.3),
              transform: `translateX(${interpolate(arrow, [0, 1], [-28, 0])}px)`,
            }}
          >
            <DirectionalArrow size={46} color={FERRUM_PALETTE.carbon} strokeWidth={5.5} />
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 15,
                fontWeight: 600,
                lineHeight: 1.45,
                color: FERRUM_PALETTE.carbon,
              }}
            >
              9 RUST WORKSPACE CRATES
              <br />+ NATIVE SM_120 CUBINS
            </div>
          </div>
        </div>
      </div>

      {/* Right Bone White Technical Grid */}
      <TechnicalGrid
        variant="dots"
        spacing={36}
        color={FERRUM_PALETTE.carbon}
        opacity={0.12}
        style={{left: 610}}
      />

      {/* Studio-Lit 3D Exploded Modular Stack */}
      <div
        style={{
          position: 'absolute',
          left: 440,
          top: 40,
          width: 860,
          height: 1000,
          zIndex: 16,
          pointerEvents: 'none',
          opacity: easeOutProgress(frame, 4, 18),
        }}
      >
        <ThreeCanvas
          width={860}
          height={1000}
          shadows
          gl={{
            antialias: true,
            alpha: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.08,
          }}
        >
          <StudioCamera position={[0.2, 2.2, 8.2]} target={[0, 0, 0]} fov={31} />
          <StudioLightRig mode="light" shadowY={-2.32} shadowOpacity={0.13} />
          <ModularStack3D spread={spread} rotation={[stackTiltX, stackRotY, 0.05]} />
        </ThreeCanvas>
      </div>

      {/* Animated SVG Leader Lines Drawing Out on Consecutive Beats */}
      <svg
        width={1920}
        height={1080}
        style={{position: 'absolute', inset: 0, pointerEvents: 'none', zIndex: 20}}
      >
        {STACK_CALLOUTS.map((item) => {
          const y = item.top + 16;
          const lineP = easeOutProgress(frame, item.delay, 18);
          const xEnd = interpolate(lineP, [0, 1], [1080, 1285]);
          if (lineP <= 0.01) return null;
          return (
            <g key={item.idx} opacity={lineP}>
              <line
                x1={1080}
                y1={y}
                x2={xEnd}
                y2={y}
                stroke={item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
                strokeWidth={item.highlight ? 2.4 : 1.4}
                strokeDasharray={item.highlight ? undefined : '5 5'}
              />
              <circle
                cx={1080}
                cy={y}
                r={5.5 * lineP}
                fill={item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
              />
              {lineP > 0.85 && (
                <circle
                  cx={1285}
                  cy={y}
                  r={3.8}
                  fill={item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
                />
              )}
            </g>
          );
        })}
      </svg>

      {/* Right-Margin Hairline Swiss Engineering Annotations */}
      {STACK_CALLOUTS.map((item) => {
        const pop = elasticPop(frame, fps, item.delay + 6, {damping: 14, stiffness: 220});
        return (
          <div
            key={item.idx}
            style={{
              position: 'absolute',
              left: 1308,
              right: 72,
              top: item.top - 10,
              zIndex: 22,
              borderBottom: `1.5px solid rgba(32, 33, 31, 0.18)`,
              paddingBottom: 16,
              opacity: interpolate(pop, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
              transform: `translateX(${interpolate(pop, [0, 1], [34, 0])}px)`,
            }}
          >
            <div style={{display: 'flex', alignItems: 'center', justifyContent: 'space-between'}}>
              <div style={{display: 'flex', alignItems: 'center', gap: 12}}>
                <span
                  style={{
                    fontFamily: FONTS.mono,
                    fontSize: 14,
                    fontWeight: 700,
                    color: item.highlight ? FERRUM_PALETTE.boneBright : FERRUM_PALETTE.carbon,
                    backgroundColor: item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.boneDeep,
                    padding: '3px 8px',
                    borderRadius: 4,
                    border: `1px solid ${FERRUM_PALETTE.carbon}`,
                  }}
                >
                  {item.idx}
                </span>
                <span
                  style={{
                    fontFamily: FONTS.display,
                    fontSize: 27,
                    fontWeight: 700,
                    letterSpacing: '-0.025em',
                    color: FERRUM_PALETTE.carbon,
                  }}
                >
                  {item.crate}
                </span>
              </div>
              <span
                style={{
                  fontFamily: FONTS.mono,
                  fontSize: 11.5,
                  fontWeight: 600,
                  color: FERRUM_PALETTE.titaniumDark,
                  letterSpacing: '0.08em',
                }}
              >
                {item.material}
              </span>
            </div>
            <div
              style={{
                marginTop: 7,
                fontFamily: FONTS.mono,
                fontSize: 15.5,
                fontWeight: 500,
                color: item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.titaniumDark,
              }}
            >
              {item.spec}
            </div>
          </div>
        );
      })}

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // 05"
        rightMeta="EXPLODED PHYSICAL STACK · 8/9 CRATES SAFE RUST"
        bottomLeft="ARCHITECTURAL BLUEPRINT — 5 MATERIAL LAYERS"
        bottomRight="TITANIUM #A8ADA3 / BONE #EDEAE2"
      />
      <PaperGrainOverlay opacity={0.05} seed={55} />
    </AbsoluteFill>
  );
};
