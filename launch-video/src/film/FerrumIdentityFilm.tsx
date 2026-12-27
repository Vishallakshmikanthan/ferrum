import React from 'react';
import {AbsoluteFill, Audio, Sequence, interpolate, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';
import {FERRUM_PALETTE} from '../identity/tokens';
import {FILM_TIMELINE, wipeProgress} from '../identity/MotionKit';
import {Scene01Opening} from './Scene01Opening';
import {Scene02Collage} from './Scene02Collage';
import {Scene03Pause} from './Scene03Pause';
import {Scene04OxideSlam} from './Scene04OxideSlam';
import {Scene05Stack3D} from './Scene05Stack3D';
import {Scene06ProductZoom} from './Scene06ProductZoom';
import {Scene07Numerals} from './Scene07Numerals';
import {Scene08Finale} from './Scene08Finale';

/**
 * Scales the logical 1920x1080 Swiss artboard identically at both 1080p and 3840x2160 4K.
 */
export const Artboard16x9: React.FC<{children: React.ReactNode}> = ({children}) => {
  const {width, height} = useVideoConfig();
  const scale = width / 1920;
  return (
    <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.carbon, overflow: 'hidden'}}>
      <div
        style={{
          width: 1920,
          height: 1080,
          position: 'absolute',
          left: (width - 1920 * scale) / 2,
          top: (height - 1080 * scale) / 2,
          transform: `scale(${scale})`,
          transformOrigin: 'top left',
        }}
      >
        {children}
      </div>
    </AbsoluteFill>
  );
};

/**
 * Beat-synchronized colour-block shutter & graphic transition bridge layers between scenes.
 */
const ColourBlockBridges: React.FC = () => {
  const frame = useCurrentFrame();

  // Bridge 4 -> 5 (f=972..998): Crisp solid Titanium/Carbon vertical curtain sweeping right-to-left
  const w45 = wipeProgress(frame, 972, 22);
  const w45Out = wipeProgress(frame, 992, 16);

  // Bridge 5 -> 6 (f=1332..1356): Carbon Black shutter dropping cleanly from top
  const w56 = wipeProgress(frame, 1332, 20);
  const w56Out = wipeProgress(frame, 1352, 14);

  // Bridge 6 -> 7 (f=1722..1748): Acid Lime accent ribbon expanding right-to-left into Scene 07
  const w67 = wipeProgress(frame, 1722, 20);
  const w67Out = wipeProgress(frame, 1742, 16);

  // Bridge 7 -> 8 (f=2052..2070): 3 crisp 6-frame rhythmic colour-block flash cuts!
  const flashIndex =
    frame >= 2052 && frame < 2070 ? Math.floor((frame - 2052) / 6) : -1;
  const flashColors = [FERRUM_PALETTE.carbon, FERRUM_PALETTE.oxide, FERRUM_PALETTE.acidLime];

  return (
    <>
      {frame >= 972 && frame <= 1010 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 55,
            pointerEvents: 'none',
            backgroundColor: FERRUM_PALETTE.carbon,
            transform: `translateX(${interpolate(w45, [0, 1], [1920, 0]) - interpolate(w45Out, [0, 1], [0, 1920])}px)`,
          }}
        >
          <div
            style={{
              position: 'absolute',
              left: 0,
              top: 0,
              bottom: 0,
              width: 28,
              backgroundColor: FERRUM_PALETTE.acidLime,
            }}
          />
        </div>
      )}

      {frame >= 1332 && frame <= 1368 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 55,
            pointerEvents: 'none',
            backgroundColor: FERRUM_PALETTE.carbon,
            transform: `translateY(${interpolate(w56, [0, 1], [-1080, 0]) + interpolate(w56Out, [0, 1], [0, 1080])}px)`,
          }}
        >
          <div
            style={{
              position: 'absolute',
              left: 0,
              right: 0,
              bottom: 0,
              height: 18,
              backgroundColor: FERRUM_PALETTE.oxide,
            }}
          />
        </div>
      )}

      {frame >= 1722 && frame <= 1760 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 55,
            pointerEvents: 'none',
            backgroundColor: FERRUM_PALETTE.acidLime,
            transform: `translateX(${interpolate(w67, [0, 1], [1920, 0]) - interpolate(w67Out, [0, 1], [0, 1920])}px)`,
          }}
        >
          <div
            style={{
              position: 'absolute',
              left: 0,
              top: 0,
              bottom: 0,
              width: 14,
              backgroundColor: FERRUM_PALETTE.carbon,
            }}
          />
        </div>
      )}

      {flashIndex >= 0 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            zIndex: 58,
            pointerEvents: 'none',
            backgroundColor: flashColors[flashIndex],
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
          }}
        >
          <div
            style={{
              width: 220,
              height: 14,
              backgroundColor:
                flashIndex === 2 ? FERRUM_PALETTE.carbon : FERRUM_PALETTE.boneBright,
            }}
          />
        </div>
      )}
    </>
  );
};

export interface FerrumIdentityFilmProps {
  audioSrc?: string;
}

/**
 * FERRUM Master Launch Film (42.0s | 2,520 frames @ 60fps | 120 BPM)
 * Brings all 8 approved Swiss-industrial style frames to life with beat-synced choreography.
 */
export const FerrumIdentityFilm: React.FC<FerrumIdentityFilmProps> = ({
  audioSrc = 'audio/ferrum-main-launch.wav',
}) => {
  const s = FILM_TIMELINE.scenes;
  return (
    <Artboard16x9>
      <Audio src={staticFile(audioSrc)} />

      <Sequence from={s.s01Opening.start} durationInFrames={s.s01Opening.duration} name="01-Opening">
        <Scene01Opening />
      </Sequence>
      <Sequence from={s.s02Collage.start} durationInFrames={s.s02Collage.duration} name="02-Collage">
        <Scene02Collage />
      </Sequence>
      <Sequence from={s.s03Pause.start} durationInFrames={s.s03Pause.duration} name="03-Pause">
        <Scene03Pause />
      </Sequence>
      <Sequence from={s.s04OxideSlam.start} durationInFrames={s.s04OxideSlam.duration} name="04-OxideSlam">
        <Scene04OxideSlam />
      </Sequence>
      <Sequence from={s.s05Stack3D.start} durationInFrames={s.s05Stack3D.duration} name="05-Stack3D">
        <Scene05Stack3D />
      </Sequence>
      <Sequence from={s.s06ProductZoom.start} durationInFrames={s.s06ProductZoom.duration} name="06-ProductZoom">
        <Scene06ProductZoom />
      </Sequence>
      <Sequence from={s.s07Numerals.start} durationInFrames={s.s07Numerals.duration} name="07-Numerals">
        <Scene07Numerals />
      </Sequence>
      <Sequence from={s.s08Finale.start} durationInFrames={s.s08Finale.duration} name="08-Finale">
        <Scene08Finale />
      </Sequence>

      <ColourBlockBridges />
    </Artboard16x9>
  );
};
