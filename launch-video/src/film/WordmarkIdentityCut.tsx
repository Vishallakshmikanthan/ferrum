import React from 'react';
import {Audio, Sequence, staticFile} from 'remotion';
import {Artboard16x9} from './FerrumIdentityFilm';
import {Scene03Pause} from './Scene03Pause';
import {Scene04OxideSlam} from './Scene04OxideSlam';

/**
 * FERRUM Standalone Brand Stinger (5.0s | 300 frames @ 60fps | 3840x2160)
 * Carbon Pause + Radial Oxide Iris Burst -> Full-Bleed Oxide Brand Slam.
 */
export const WordmarkIdentityCut: React.FC = () => {
  return (
    <Artboard16x9>
      <Audio src={staticFile('audio/ferrum-wordmark.wav')} />
      {/* Trim Scene03 to start at f=60 so the iris burst hits cleanly at f=120 */}
      <Sequence from={-60} durationInFrames={180} name="WM-Pause-Iris">
        <Scene03Pause />
      </Sequence>
      <Sequence from={120} durationInFrames={180} name="WM-OxideSlam">
        <Scene04OxideSlam />
      </Sequence>
    </Artboard16x9>
  );
};
