import React from 'react';
import {Audio, Sequence, interpolate, staticFile, useCurrentFrame} from 'remotion';
import {FERRUM_PALETTE} from '../identity/tokens';
import {wipeProgress} from '../identity/MotionKit';
import {Artboard16x9} from './FerrumIdentityFilm';
import {Scene01Opening} from './Scene01Opening';
import {Scene02Collage} from './Scene02Collage';
import {Scene03Pause} from './Scene03Pause';
import {Scene04OxideSlam} from './Scene04OxideSlam';
import {Scene06ProductZoom} from './Scene06ProductZoom';
import {Scene07Numerals} from './Scene07Numerals';
import {Scene08Finale} from './Scene08Finale';

/**
 * FERRUM LinkedIn Cut (30.0s | 1,800 frames @ 60fps | 1920x1080)
 * High-energy muted-autoplay social cut packing the sharpest visual hooks & verified proof.
 */
export const LinkedInIdentityCut: React.FC = () => {
  const frame = useCurrentFrame();

  const w46 = wipeProgress(frame, 796, 18);
  const w46Out = wipeProgress(frame, 812, 14);
  const w67 = wipeProgress(frame, 1156, 18);
  const w67Out = wipeProgress(frame, 1172, 14);

  return (
    <Artboard16x9>
      <Audio src={staticFile('audio/ferrum-linkedin-cut.wav')} />

      {/* 0.0s - 3.5s (210f): Opening Poster */}
      <Sequence from={0} durationInFrames={210} name="LI-01-Opening">
        <Scene01Opening />
      </Sequence>
      {/* 3.5s - 7.0s (210f): Stall Collage */}
      <Sequence from={210} durationInFrames={210} name="LI-02-Collage">
        <Scene02Collage />
      </Sequence>
      {/* 7.0s - 10.0s (180f): Intentional Carbon Pause + Radial Oxide Iris */}
      <Sequence from={420} durationInFrames={180} name="LI-03-Pause">
        <Scene03Pause />
      </Sequence>
      {/* 10.0s - 13.5s (210f): Oxide Brand Slam */}
      <Sequence from={600} durationInFrames={210} name="LI-04-OxideSlam">
        <Scene04OxideSlam />
      </Sequence>
      {/* 13.5s - 19.5s (360f): Product Demo + Mechanical CUDA Graphs Toggle */}
      <Sequence from={810} durationInFrames={360} name="LI-06-ProductZoom">
        <Scene06ProductZoom />
      </Sequence>
      {/* 19.5s - 24.5s (300f): Sculptural Verified Numerals */}
      <Sequence from={1170} durationInFrames={300} name="LI-07-Numerals">
        <Scene07Numerals />
      </Sequence>
      {/* 24.5s - 30.0s (330f): Split-Screen Paged KV Finale (offset start slightly so CTA arrives crisp) */}
      <Sequence from={1470} durationInFrames={330} name="LI-08-Finale">
        <Scene08Finale />
      </Sequence>

      {/* Carbon shutter into Product Zoom */}
      {frame >= 796 && frame <= 828 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 55,
            pointerEvents: 'none',
            backgroundColor: FERRUM_PALETTE.carbon,
            transform: `translateY(${interpolate(w46, [0, 1], [-1080, 0]) + interpolate(w46Out, [0, 1], [0, 1080])}px)`,
          }}
        />
      )}

      {/* Acid Lime sweep into Verified Numerals */}
      {frame >= 1156 && frame <= 1188 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 55,
            pointerEvents: 'none',
            backgroundColor: FERRUM_PALETTE.acidLime,
            transform: `translateX(${interpolate(w67, [0, 1], [1920, 0]) - interpolate(w67Out, [0, 1], [0, 1920])}px)`,
          }}
        />
      )}
    </Artboard16x9>
  );
};
