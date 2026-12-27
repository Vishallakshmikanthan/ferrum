import React from 'react';
import {AbsoluteFill, Easing, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {PaperGrainOverlay, RegistrationChrome} from '../identity/EditorialGraphics';
import {FerrumDieMonogram3D, StudioCamera, StudioLightRig} from '../identity/Studio3D';
import {easeOutProgress, elasticPop, maskedReveal} from '../identity/MotionKit';

/**
 * SCENE 03 — The Intentional Pause (9.0s – 12.0s | 180 frames @ 60fps)
 * Hard silence cut to matte Carbon Black. Bespoke 3D FERRUM die settles calmly,
 * "Compile." reveals cleanly, then the die squashes in anticipation and blooms
 * an exponential Oxide Orange radial iris out of its core to flood into Scene 04!
 */
export const Scene03Pause: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const dieEntrance = elasticPop(frame, fps, 0, {damping: 14, stiffness: 170, mass: 0.85});
  const word = maskedReveal(frame, fps, 22, 115);
  const periodPop = elasticPop(frame, fps, 46, {damping: 9, stiffness: 260});
  const specIn = easeOutProgress(frame, 56, 22);
  const ringDraw = easeOutProgress(frame, 6, 44);

  // Anticipation compression right before Oxide Iris burst (f=126..152)
  const anticipation = interpolate(frame, [126, 148, 158], [1, 0.84, 1.06], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.42, 0, 0.58, 1),
  });
  const textFadeOut = interpolate(frame, [132, 148], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  // Radial Oxide Iris expanding directly from inside the FERRUM die (f=150..180)
  const irisProgress = interpolate(frame, [150, 179], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.7, 0, 0.84, 0),
  });
  const irisRadius = interpolate(irisProgress, [0, 1], [0, 2600]);

  const oxideSlide = interpolate(easeOutProgress(frame, 18, 28), [0, 1], [0.22, 0]);
  const rotY = interpolate(frame, [0, 130], [-0.52, -0.18], {extrapolateRight: 'clamp'});
  const rotZ = interpolate(frame, [126, 150], [0.03, -0.1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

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
      {/* Concentric hairline calibration ring drawing smoothly */}
      <svg
        width={680}
        height={680}
        viewBox="0 0 680 680"
        style={{
          position: 'absolute',
          top: '50%',
          left: '50%',
          transform: `translate(-50%, -56%) rotate(${frame * 0.18}deg)`,
          opacity: 0.16 * textFadeOut,
          pointerEvents: 'none',
        }}
      >
        <circle
          cx="340"
          cy="340"
          r="250"
          fill="none"
          stroke={FERRUM_PALETTE.titanium}
          strokeWidth="1.4"
          strokeDasharray={1571}
          strokeDashoffset={1571 * (1 - ringDraw)}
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
        <div
          style={{
            position: 'absolute',
            left: '50%',
            bottom: 34,
            width: 300 * anticipation,
            height: 46,
            transform: 'translateX(-50%)',
            borderRadius: '50%',
            background: 'radial-gradient(ellipse at center, rgba(0,0,0,0.68) 0%, rgba(0,0,0,0) 72%)',
            pointerEvents: 'none',
            opacity: textFadeOut,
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
          <FerrumDieMonogram3D
            variant="bone-chassis"
            rotation={[0.14, rotY, rotZ]}
            scale={(0.78 + dieEntrance * 0.34) * anticipation}
            oxidePopZ={oxideSlide}
          />
        </ThreeCanvas>
      </div>

      {/* Single Monumental Word */}
      <div
        style={{
          marginTop: -12,
          textAlign: 'center',
          position: 'relative',
          zIndex: 12,
          opacity: textFadeOut,
        }}
      >
        <div style={{overflow: 'hidden', paddingBottom: 10}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 112,
              fontWeight: 700,
              letterSpacing: '-0.045em',
              color: FERRUM_PALETTE.bone,
              lineHeight: 1,
              transform: word.transform,
              opacity: word.opacity,
              display: 'inline-flex',
              alignItems: 'baseline',
            }}
          >
            <span>Compile</span>
            <span
              style={{
                color: FERRUM_PALETTE.oxide,
                display: 'inline-block',
                transform: `scale(${periodPop})`,
                transformOrigin: 'center bottom',
              }}
            >
              .
            </span>
          </div>
        </div>

        <div
          style={{
            marginTop: 22,
            display: 'inline-flex',
            alignItems: 'center',
            gap: 14,
            fontFamily: FONTS.mono,
            fontSize: 17,
            fontWeight: 500,
            letterSpacing: '0.12em',
            color: FERRUM_PALETTE.titanium,
            opacity: specIn,
            transform: `translateY(${interpolate(specIn, [0, 1], [16, 0])}px)`,
          }}
        >
          <span
            style={{
              width: 9,
              height: 9,
              borderRadius: 999,
              backgroundColor: FERRUM_PALETTE.acidLime,
              display: 'inline-block',
              transform: `scale(${0.85 + 0.3 * Math.abs(Math.sin(frame * 0.16))})`,
            }}
          />
          <span>#![forbid(unsafe_code)] · RUST 1.101 · CUDA 13.5</span>
        </div>
      </div>

      {/* RADIAL OXIDE IRIS BURST directly from the die center into Scene 04 */}
      {irisProgress > 0 && (
        <div
          style={{
            position: 'absolute',
            left: '50%',
            top: '44%',
            width: irisRadius,
            height: irisRadius,
            borderRadius: '50%',
            backgroundColor: FERRUM_PALETTE.oxide,
            transform: 'translate(-50%, -50%)',
            zIndex: 35,
            pointerEvents: 'none',
          }}
        />
      )}

      <RegistrationChrome
        ink={FERRUM_PALETTE.titanium}
        frameCode="FERRUM // 03"
        rightMeta="INTENTIONAL PAUSE · ZERO OVERHEAD"
        bottomLeft="ZERO GARBAGE COLLECTOR · ZERO PYTHON RUNTIME"
        bottomRight="CARBON BLACK #20211F"
        showCenterCrosshairs
      />
      <PaperGrainOverlay opacity={0.045} dark seed={33} />
    </AbsoluteFill>
  );
};
