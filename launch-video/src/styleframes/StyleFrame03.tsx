import React from 'react';
import {AbsoluteFill} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {PaperGrainOverlay, RegistrationChrome} from '../identity/EditorialGraphics';
import {FerrumDieMonogram3D, StudioCamera, StudioLightRig} from '../identity/Studio3D';

/**
 * STYLE FRAME 03 — The Intentional Pause (Dramatic Rhythmic Breath)
 * Palette: Vast Carbon Black (#20211F) + Bone Ceramic 3D Die + Oxide & Acid Lime pin.
 * Archetype: Minimalist centered monolith — intentional silence right before the Oxide Orange slam.
 */
export const StyleFrame03: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.carbon,
        overflow: 'hidden',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      {/* Subtle architectural concentric hairline calibration ring behind monolith */}
      <svg
        width={680}
        height={680}
        viewBox="0 0 680 680"
        style={{
          position: 'absolute',
          top: '50%',
          left: '50%',
          transform: 'translate(-50%, -56%)',
          opacity: 0.14,
          pointerEvents: 'none',
        }}
      >
        <circle
          cx="340"
          cy="340"
          r="250"
          fill="none"
          stroke={FERRUM_PALETTE.titanium}
          strokeWidth="1.2"
          strokeDasharray="6 10"
        />
        <line x1="340" y1="30" x2="340" y2="70" stroke={FERRUM_PALETTE.bone} strokeWidth="1.5" />
        <line x1="340" y1="610" x2="340" y2="650" stroke={FERRUM_PALETTE.bone} strokeWidth="1.5" />
        <line x1="30" y1="340" x2="70" y2="340" stroke={FERRUM_PALETTE.bone} strokeWidth="1.5" />
        <line x1="610" y1="340" x2="650" y2="340" stroke={FERRUM_PALETTE.bone} strokeWidth="1.5" />
      </svg>

      {/* Centered Tactile 3D FERRUM Hardware Die */}
      <div
        style={{
          width: 560,
          height: 490,
          marginTop: -64,
          position: 'relative',
          zIndex: 10,
        }}
      >
        {/* Soft grounded radial studio shadow directly beneath floating die */}
        <div
          style={{
            position: 'absolute',
            left: '50%',
            bottom: 34,
            width: 300,
            height: 46,
            transform: 'translateX(-50%)',
            borderRadius: '50%',
            background: 'radial-gradient(ellipse at center, rgba(0,0,0,0.68) 0%, rgba(0,0,0,0) 72%)',
            pointerEvents: 'none',
          }}
        />
        <ThreeCanvas
          width={560}
          height={490}
          shadows
          gl={{
            antialias: true,
            alpha: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.02,
          }}
        >
          <StudioCamera position={[0, 0.28, 5.6]} target={[0, 0, 0]} fov={30} />
          <StudioLightRig mode="dark" showFloorShadow={false} />
          <FerrumDieMonogram3D variant="bone-chassis" rotation={[0.14, -0.22, 0.03]} scale={1.12} />
        </ThreeCanvas>
      </div>

      {/* Single Monumental Word — Intentional Dramatic Pause */}
      <div
        style={{
          marginTop: -12,
          textAlign: 'center',
          position: 'relative',
          zIndex: 12,
        }}
      >
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 112,
            fontWeight: 700,
            letterSpacing: '-0.045em',
            color: FERRUM_PALETTE.bone,
            lineHeight: 1,
          }}
        >
          Compile<span style={{color: FERRUM_PALETTE.oxide}}>.</span>
        </div>

        <div
          style={{
            marginTop: 26,
            display: 'inline-flex',
            alignItems: 'center',
            gap: 14,
            fontFamily: FONTS.mono,
            fontSize: 17,
            fontWeight: 500,
            letterSpacing: '0.12em',
            color: FERRUM_PALETTE.titanium,
          }}
        >
          <span
            style={{
              width: 9,
              height: 9,
              borderRadius: 999,
              backgroundColor: FERRUM_PALETTE.acidLime,
              display: 'inline-block',
            }}
          />
          <span>#![forbid(unsafe_code)] · RUST 1.101 · CUDA 13.5</span>
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.titanium}
        frameCode="FERRUM // SF-03"
        rightMeta="BEAT DROP · INTENTIONAL PAUSE"
        bottomLeft="ZERO GARBAGE COLLECTOR · ZERO PYTHON RUNTIME"
        bottomRight="CARBON BLACK #20211F"
        showCenterCrosshairs
      />
      <PaperGrainOverlay opacity={0.045} dark seed={33} />
    </AbsoluteFill>
  );
};
