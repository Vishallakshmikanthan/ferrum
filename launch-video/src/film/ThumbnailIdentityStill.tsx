import React from 'react';
import {AbsoluteFill} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import * as THREE from 'three';
import {FERRUM_PALETTE, FERRUM_SHADOWS} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  CalibrationRuler,
  FerrumMark2D,
  HalftoneBlock,
  PaperGrainOverlay,
  RegistrationChrome,
  TechnicalGrid,
  TechSticker,
} from '../identity/EditorialGraphics';
import {StudioCamera, StudioLightRig, TactileGpuModule3D} from '../identity/Studio3D';
import {Artboard16x9} from './FerrumIdentityFilm';

/**
 * FERRUM Editorial 4K Poster Thumbnail (3840x2160)
 * Crisp high-contrast Swiss industrial poster built on the approved Bone/Oxide/Carbon/Lime system.
 */
export const ThumbnailIdentityStill: React.FC = () => {
  return (
    <Artboard16x9>
      <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.bone, overflow: 'hidden'}}>
        <TechnicalGrid variant="dots" spacing={38} color={FERRUM_PALETTE.carbon} opacity={0.14} />

        {/* Right Oxide Vertical Editorial Accent Strip */}
        <div
          style={{
            position: 'absolute',
            top: 0,
            right: 0,
            bottom: 0,
            width: 540,
            backgroundColor: FERRUM_PALETTE.oxide,
            borderLeft: `4px solid ${FERRUM_PALETTE.carbon}`,
          }}
        />

        <HalftoneBlock
          width={380}
          height={200}
          cols={18}
          rows={9}
          color={FERRUM_PALETTE.titaniumDark}
          style={{position: 'absolute', left: 56, bottom: 72, opacity: 0.28}}
        />

        {/* Left Monumental Poster Title */}
        <div style={{position: 'absolute', top: 108, left: 84, zIndex: 15}}>
          <div style={{display: 'flex', alignItems: 'center', gap: 20, marginBottom: 28}}>
            <FerrumMark2D size={72} />
            <TechSticker
              label="v0.1.0 · RUST + CUDA"
              bg={FERRUM_PALETTE.acidLime}
              fg={FERRUM_PALETTE.carbon}
              rotate={-2}
            />
          </div>

          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 210,
              fontWeight: 700,
              letterSpacing: '-0.055em',
              lineHeight: 0.86,
              color: FERRUM_PALETTE.carbon,
            }}
          >
            FERRUM
          </div>

          <div
            style={{
              marginTop: 22,
              fontFamily: FONTS.display,
              fontSize: 66,
              fontWeight: 700,
              letterSpacing: '-0.03em',
              color: FERRUM_PALETTE.carbon,
              lineHeight: 1.05,
            }}
          >
            Run LLMs on raw{' '}
            <span style={{fontFamily: FONTS.serif, fontStyle: 'italic', fontSize: 82, color: FERRUM_PALETTE.oxide, fontWeight: 400}}>
              metal.
            </span>
          </div>

          <div
            style={{
              marginTop: 42,
              display: 'inline-flex',
              alignItems: 'center',
              gap: 24,
              backgroundColor: FERRUM_PALETTE.carbon,
              color: FERRUM_PALETTE.boneBright,
              padding: '20px 34px',
              borderRadius: 16,
              boxShadow: FERRUM_SHADOWS.brutalOxide,
              fontFamily: FONTS.mono,
              fontSize: 22,
              fontWeight: 700,
            }}
          >
            <span style={{color: FERRUM_PALETTE.acidLime}}>1,024.3 tok/s</span>
            <span style={{opacity: 0.4}}>|</span>
            <span>0 SANITIZER FINDINGS</span>
            <span style={{opacity: 0.4}}>|</span>
            <span>SM_120</span>
          </div>

          <div style={{marginTop: 44}}>
            <CalibrationRuler width={520} ticks={48} color={FERRUM_PALETTE.carbon} accentIndex={36} />
          </div>
        </div>

        {/* Hero 3D Tactile GPU Sculpture straddling the Bone / Oxide seam */}
        <div
          style={{
            position: 'absolute',
            right: 20,
            bottom: 40,
            width: 1020,
            height: 840,
            zIndex: 20,
          }}
        >
          <ThreeCanvas
            width={1020}
            height={840}
            shadows
            gl={{antialias: true, alpha: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.05}}
          >
            <StudioCamera position={[0.3, 3.25, 6.8]} target={[0, -0.04, 0]} fov={29} />
            <StudioLightRig mode="light" shadowY={-1.08} shadowOpacity={0.24} />
            <TactileGpuModule3D rotation={[0.4, -0.54, 0.12]} scale={1.04} />
          </ThreeCanvas>
        </div>

        <RegistrationChrome
          ink={FERRUM_PALETTE.carbon}
          frameCode="FERRUM // LAUNCH FILM"
          rightMeta="RUST 1.101 · CUDA 13.5"
        />
        <PaperGrainOverlay opacity={0.055} seed={99} />
      </AbsoluteFill>
    </Artboard16x9>
  );
};
