import React from 'react';
import {AbsoluteFill} from 'remotion';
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

const STACK_CALLOUTS = [
  {
    idx: '01',
    crate: 'ferrum-server · ferrum-cli',
    spec: 'Axum HTTP/SSE · 127.0.0.1:8080',
    material: 'MATTE CERAMIC',
    top: 190,
    highlight: false,
  },
  {
    idx: '02',
    crate: 'ferrum-scheduler',
    spec: 'Continuous batching · chunked prefill',
    material: 'BRUSHED ALUMINIUM',
    top: 342,
    highlight: false,
  },
  {
    idx: '03',
    crate: 'ferrum-kv',
    spec: '16-tok blocks · CoW · 98.1% util',
    material: 'SMOKED RESIN + BLOCKS',
    top: 496,
    highlight: true,
  },
  {
    idx: '04',
    crate: 'ferrum-cuda',
    spec: 'kernels/cuda/*.cu · Split-K · Graphs [1,2,4,8]',
    material: 'ANODIZED OXIDE',
    top: 648,
    highlight: false,
  },
  {
    idx: '05',
    crate: 'RTX 5070 · sm_120',
    spec: '36 SMs · 8 GiB GDDR7 · 317.7 GB/s',
    material: 'SOFT-TOUCH CARBON',
    top: 800,
    highlight: false,
  },
];

/**
 * STYLE FRAME 05 — Modular Architecture 3D Sculpture (Exploded Industrial Manual)
 * Palette: Titanium Grey (#A8ADA3) left drafting band + Bone White (#EDEAE2) studio + 5 tactile 3D slabs.
 * Archetype: Macro isometric 3D exploded hardware stack overlapping a two-tone Swiss blueprint spread.
 */
export const StyleFrame05: React.FC = () => {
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
        }}
      >
        <TechnicalGrid variant="crosses" spacing={44} color={FERRUM_PALETTE.carbon} opacity={0.16} />

        {/* Oversized Cropped Architectural Chapter Numeral */}
        <div
          style={{
            position: 'absolute',
            top: 46,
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
            rotate={-2}
            style={{marginBottom: 30}}
          />

          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 88,
              fontWeight: 700,
              letterSpacing: '-0.045em',
              lineHeight: 0.96,
              color: FERRUM_PALETTE.carbon,
            }}
          >
            Zero glue.
          </div>
          <div
            style={{
              fontFamily: FONTS.serif,
              fontStyle: 'italic',
              fontSize: 92,
              fontWeight: 400,
              lineHeight: 0.96,
              color: FERRUM_PALETTE.boneBright,
              marginTop: 6,
            }}
          >
            Full stack.
          </div>

          <div
            style={{
              marginTop: 28,
              display: 'flex',
              alignItems: 'center',
              gap: 18,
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

      {/* Studio-Lit 3D Exploded Modular Stack overlapping the Titanium/Bone seam */}
      <div
        style={{
          position: 'absolute',
          left: 440,
          top: 40,
          width: 860,
          height: 1000,
          zIndex: 16,
          pointerEvents: 'none',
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
          <ModularStack3D spread={0.76} rotation={[0.38, -0.58, 0.05]} />
        </ThreeCanvas>
      </div>

      {/* Right-Margin Hairline Swiss Engineering Leader Annotations (Zero Dashboard Boxes!) */}
      <svg
        width={1920}
        height={1080}
        style={{position: 'absolute', inset: 0, pointerEvents: 'none', zIndex: 20}}
      >
        {STACK_CALLOUTS.map((item) => {
          const y = item.top + 16;
          return (
            <g key={item.idx}>
              <line
                x1={1080}
                y1={y}
                x2={1285}
                y2={y}
                stroke={item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
                strokeWidth={item.highlight ? 2.2 : 1.4}
                strokeDasharray={item.highlight ? undefined : '5 5'}
              />
              <circle
                cx={1080}
                cy={y}
                r={5.5}
                fill={item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
              />
              <circle
                cx={1285}
                cy={y}
                r={3.5}
                fill={item.highlight ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
              />
            </g>
          );
        })}
      </svg>

      {STACK_CALLOUTS.map((item) => (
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
      ))}

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // SF-05"
        rightMeta="EXPLODED PHYSICAL STACK · 8/9 CRATES SAFE RUST"
        bottomLeft="ARCHITECTURAL BLUEPRINT — 5 MATERIAL LAYERS"
        bottomRight="TITANIUM #A8ADA3 / BONE #EDEAE2"
      />
      <PaperGrainOverlay opacity={0.05} seed={55} />
    </AbsoluteFill>
  );
};
