import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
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
  TechnicalGrid,
  TechSticker,
} from '../identity/EditorialGraphics';
import {
  FerrumDieMonogram3D,
  PagedKvCartridgeRack3D,
  StudioCamera,
  StudioLightRig,
  TactileGpuModule3D,
} from '../identity/Studio3D';
import {
  crispSnap,
  easeOutProgress,
  elasticPop,
  impactShake,
  maskedReveal,
  squashStretchPop,
  stickerSlap,
} from '../identity/MotionKit';

/** ACT 1 (0..240): Bone White Vertical Poster + 3D Rounded GPU Module */
const VerticalOpening: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const l1 = maskedReveal(frame, fps, 8, 115);
  const l2 = maskedReveal(frame, fps, 24, 115);
  const italic = elasticPop(frame, fps, 34, {damping: 11, stiffness: 210});
  const underline = easeOutProgress(frame, 44, 32);
  const gpuPop = elasticPop(frame, fps, 14, {damping: 12, stiffness: 165});
  const coverLift = interpolate(easeOutProgress(frame, 36, 40), [0, 1], [0.42, 0]);
  const sticker = stickerSlap(frame, fps, 108, -3.5);

  return (
    <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.bone, overflow: 'hidden'}}>
      <TechnicalGrid variant="dots" spacing={38} color={FERRUM_PALETTE.carbon} opacity={0.14} />

      <div style={{position: 'absolute', top: 140, left: 68, right: 68, textAlign: 'center', zIndex: 12}}>
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 10,
            padding: '8px 18px',
            borderRadius: 999,
            border: `1.8px solid ${FERRUM_PALETTE.carbon}`,
            fontFamily: FONTS.mono,
            fontSize: 16,
            fontWeight: 700,
            letterSpacing: '0.1em',
            color: FERRUM_PALETTE.carbon,
            marginBottom: 34,
          }}
        >
          <span style={{color: FERRUM_PALETTE.oxide}}>01</span>
          <span>RUST + CUDA RUNTIME</span>
        </div>

        <div style={{overflow: 'hidden'}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 132,
              fontWeight: 700,
              letterSpacing: '-0.048em',
              lineHeight: 0.94,
              color: FERRUM_PALETTE.carbon,
              transform: l1.transform,
              opacity: l1.opacity,
            }}
          >
            Run models
          </div>
        </div>
        <div style={{overflow: 'hidden', marginTop: 8}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 132,
              fontWeight: 700,
              letterSpacing: '-0.048em',
              lineHeight: 0.94,
              color: FERRUM_PALETTE.carbon,
              transform: l2.transform,
              opacity: l2.opacity,
            }}
          >
            on raw
          </div>
        </div>
        <div
          style={{
            fontFamily: FONTS.serif,
            fontStyle: 'italic',
            fontSize: 180,
            lineHeight: 0.9,
            color: FERRUM_PALETTE.oxide,
            marginTop: 6,
            position: 'relative',
            display: 'inline-block',
            opacity: interpolate(italic, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
            transform: `scale(${0.86 + italic * 0.14})`,
          }}
        >
          metal.
          <svg width={410} height={24} viewBox="0 0 410 24" style={{position: 'absolute', left: 0, bottom: -14}}>
            <path
              d="M 4 16 Q 200 4 404 14"
              fill="none"
              stroke={FERRUM_PALETTE.oxide}
              strokeWidth={6}
              strokeLinecap="round"
              strokeDasharray={430}
              strokeDashoffset={430 * (1 - underline)}
            />
          </svg>
        </div>
      </div>

      {/* Centered Tactile 3D GPU Module */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          bottom: 245,
          height: 820,
          zIndex: 14,
          opacity: interpolate(gpuPop, [0, 0.2], [0, 1], {extrapolateRight: 'clamp'}),
          transform: `translateY(${interpolate(gpuPop, [0, 1], [120, 0])}px)`,
        }}
      >
        <ThreeCanvas
          width={1080}
          height={820}
          shadows
          gl={{
            antialias: true,
            alpha: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.04,
          }}
        >
          <StudioCamera position={[0, 3.4, 6.8]} target={[0, -0.05, 0]} fov={31} />
          <StudioLightRig mode="light" shadowY={-1.08} shadowOpacity={0.2} />
          <TactileGpuModule3D
            rotation={[0.4, interpolate(frame, [0, 240], [-0.85, -0.32]), 0.1]}
            scale={0.96}
            coverLift={coverLift}
          />
        </ThreeCanvas>
      </div>

      <div
        style={{
          position: 'absolute',
          left: 68,
          right: 68,
          bottom: 130,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: 24,
          zIndex: 20,
        }}
      >
        <TechSticker
          label="SM_120 VERIFIED"
          sublabel="494M · ZERO PYTHON"
          bg={FERRUM_PALETTE.acidLime}
          fg={FERRUM_PALETTE.carbon}
          rotate={0}
          style={{opacity: sticker.opacity, transform: sticker.transform}}
        />
        <CalibrationRuler width={540} ticks={44} color={FERRUM_PALETTE.carbon} accentIndex={30} />
      </div>
      <PaperGrainOverlay opacity={0.05} seed={101} />
    </AbsoluteFill>
  );
};

/** ACT 2 (240..450): Vertical 2x2 Industrial Stall Collage + Dual Occluding Plaques */
const VerticalCollage: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const plaque = squashStretchPop(frame, fps, 24, 70, 0.16);
  const pill = squashStretchPop(frame, fps, 92, 42, 0.18);
  const shake = impactShake(frame, 92, 7, 12);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        padding: 24,
        overflow: 'hidden',
        transform: `translate(${shake.x}px, ${shake.y}px)`,
      }}
    >
      <div
        style={{
          width: '100%',
          height: '100%',
          display: 'grid',
          gridTemplateColumns: '1fr 1fr',
          gridTemplateRows: '1fr 1fr',
          gap: 18,
        }}
      >
        {/* Top-left Titanium */}
        <div
          style={{
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.titanium,
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            padding: 32,
            position: 'relative',
            overflow: 'hidden',
          }}
        >
          <div style={{fontFamily: FONTS.mono, fontSize: 15, fontWeight: 700, color: FERRUM_PALETTE.carbon}}>
            PRE-GRAPH DISPATCH
          </div>
          <div
            style={{
              marginTop: 20,
              fontFamily: FONTS.display,
              fontSize: 82,
              fontWeight: 700,
              letterSpacing: '-0.05em',
              color: FERRUM_PALETTE.carbon,
            }}
          >
            3,495 µs
          </div>
          <svg width={440} height={240} viewBox="0 0 440 240" style={{position: 'absolute', left: 26, bottom: 26}}>
            {Array.from({length: 18}).map((_, i) => {
              const h = 45 + Math.abs(Math.sin(frame * 0.22 + i * 0.7)) * 165;
              return (
                <rect
                  key={i}
                  x={i * 24}
                  y={230 - h}
                  width={16}
                  height={h}
                  rx={3}
                  fill={i % 4 === 1 ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
                />
              );
            })}
          </svg>
        </div>

        {/* Top-right Carbon */}
        <div
          style={{
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.carbon,
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            padding: 32,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div style={{fontFamily: FONTS.mono, fontSize: 15, fontWeight: 700, color: FERRUM_PALETTE.oxide}}>
            SEQUENTIAL QUEUE
          </div>
          <div style={{display: 'flex', flexDirection: 'column', gap: 18}}>
            {['PREFILLING', 'BLOCKED', 'BLOCKED', 'SLO MISS'].map((s, i) => (
              <div
                key={i}
                style={{
                  height: 44,
                  borderRadius: 8,
                  backgroundColor: i === 0 ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.titaniumDark,
                  width: `${88 - i * 16}%`,
                  display: 'flex',
                  alignItems: 'center',
                  paddingLeft: 14,
                  fontFamily: FONTS.mono,
                  fontSize: 14,
                  fontWeight: 700,
                  color: i === 0 ? FERRUM_PALETTE.bone : FERRUM_PALETTE.carbon,
                }}
              >
                {s}
              </div>
            ))}
          </div>
          <div style={{fontFamily: FONTS.mono, fontSize: 15, color: FERRUM_PALETTE.titanium}}>
            TTFT p95: 2,127 ms
          </div>
        </div>

        {/* Bottom-left Oxide */}
        <div
          style={{
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.oxide,
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            padding: 28,
            overflow: 'hidden',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            gap: 12,
          }}
        >
          {['PYTHON', 'GIL LOCK', 'EAGER', 'STALL'].map((t, i) => (
            <div
              key={t}
              style={{
                fontFamily: FONTS.display,
                fontSize: 68,
                fontWeight: 700,
                letterSpacing: '-0.04em',
                lineHeight: 0.95,
                color: i % 2 === 0 ? FERRUM_PALETTE.carbon : FERRUM_PALETTE.bone,
                transform: `translateX(${Math.sin(frame * 0.1 + i) * 18}px)`,
              }}
            >
              → {t}
            </div>
          ))}
        </div>

        {/* Bottom-right Bone KV */}
        <div
          style={{
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.boneDeep,
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            padding: 28,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div style={{fontFamily: FONTS.mono, fontSize: 14, fontWeight: 700, color: FERRUM_PALETTE.carbon}}>
            FRAGMENTED KV
          </div>
          <div style={{display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 10}}>
            {Array.from({length: 16}).map((_, i) => {
              const used = i < 4 || i === 8 || i === 9;
              return (
                <div
                  key={i}
                  style={{
                    height: 66,
                    borderRadius: 8,
                    backgroundColor: used ? FERRUM_PALETTE.carbon : 'transparent',
                    border: used
                      ? `2px solid ${FERRUM_PALETTE.carbon}`
                      : `2px dashed ${FERRUM_PALETTE.titaniumDark}`,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontFamily: FONTS.mono,
                    fontSize: 13,
                    fontWeight: 700,
                    color: used ? FERRUM_PALETTE.acidLime : FERRUM_PALETTE.titaniumDark,
                  }}
                >
                  {used ? 'KV' : '—'}
                </div>
              );
            })}
          </div>
          <div style={{fontFamily: FONTS.mono, fontSize: 13, fontWeight: 700, color: FERRUM_PALETTE.oxide}}>
            OVER-RESERVED VRAM
          </div>
        </div>
      </div>

      {/* Center Foreground Occluding Plaques */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 25,
        }}
      >
        <div
          style={{
            position: 'relative',
            opacity: plaque.opacity,
            transform: `translateY(${plaque.translateY}px) scale(${plaque.scaleX}, ${plaque.scaleY})`,
          }}
        >
          <div
            style={{
              backgroundColor: FERRUM_PALETTE.boneBright,
              border: `3.5px solid ${FERRUM_PALETTE.carbon}`,
              borderRadius: 24,
              padding: '38px 54px',
              boxShadow: '0 36px 80px rgba(20,21,19,0.45), 9px 9px 0px #20211F',
              display: 'flex',
              alignItems: 'baseline',
              gap: 18,
            }}
          >
            <span style={{fontFamily: FONTS.display, fontSize: 78, fontWeight: 700, letterSpacing: '-0.04em', color: FERRUM_PALETTE.carbon}}>
              Just one
            </span>
            <span style={{fontFamily: FONTS.serif, fontStyle: 'italic', fontSize: 94, color: FERRUM_PALETTE.carbon}}>
              wrapper.
            </span>
          </div>

          <div
            style={{
              position: 'absolute',
              right: -12,
              bottom: -58,
              backgroundColor: FERRUM_PALETTE.oxide,
              color: FERRUM_PALETTE.boneBright,
              border: `3px solid ${FERRUM_PALETTE.carbon}`,
              borderRadius: 999,
              padding: '18px 34px',
              boxShadow: FERRUM_SHADOWS.brutalCarbon,
              opacity: pill.opacity,
              transform: `translateY(${pill.translateY}px) scale(${pill.scaleX}, ${pill.scaleY}) rotate(-2deg)`,
              fontFamily: FONTS.manrope,
              fontSize: 34,
              fontWeight: 800,
            }}
          >
            Wait — 3,495 µs stall.
          </div>
        </div>
      </div>
      <PaperGrainOverlay opacity={0.05} seed={102} />
    </AbsoluteFill>
  );
};

/** ACT 3 (450..600): Carbon Black Intentional Pause + Radial Oxide Iris Burst */
const VerticalPause: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const diePop = elasticPop(frame, fps, 0, {damping: 14, stiffness: 175});
  const word = maskedReveal(frame, fps, 18, 115);
  const ant = interpolate(frame, [104, 124, 132], [1, 0.84, 1.05], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const iris = interpolate(frame, [122, 149], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.7, 0, 0.84, 0),
  });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.carbon,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        overflow: 'hidden',
      }}
    >
      <div style={{width: 560, height: 500, marginTop: -80}}>
        <ThreeCanvas width={560} height={500} shadows gl={{antialias: true, alpha: true, toneMapping: THREE.ACESFilmicToneMapping}}>
          <StudioCamera position={[0, 0.25, 5.4]} target={[0, 0, 0]} fov={30} />
          <StudioLightRig mode="dark" showFloorShadow={false} />
          <FerrumDieMonogram3D
            variant="bone-chassis"
            rotation={[0.14, interpolate(frame, [0, 110], [-0.5, -0.16], {extrapolateRight: 'clamp'}), 0.03]}
            scale={(0.8 + diePop * 0.34) * ant}
          />
        </ThreeCanvas>
      </div>

      <div style={{overflow: 'hidden', marginTop: 10}}>
        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 118,
            fontWeight: 700,
            letterSpacing: '-0.045em',
            color: FERRUM_PALETTE.bone,
            transform: word.transform,
            opacity: word.opacity,
          }}
        >
          Compile<span style={{color: FERRUM_PALETTE.oxide}}>.</span>
        </div>
      </div>
      <div style={{marginTop: 22, fontFamily: FONTS.mono, fontSize: 18, color: FERRUM_PALETTE.titanium}}>
        RUST 1.101 · CUDA 13.5 · #![FORBID(UNSAFE_CODE)]
      </div>

      {iris > 0 && (
        <div
          style={{
            position: 'absolute',
            left: '50%',
            top: '45%',
            width: iris * 2600,
            height: iris * 2600,
            borderRadius: '50%',
            backgroundColor: FERRUM_PALETTE.oxide,
            transform: 'translate(-50%, -50%)',
            zIndex: 35,
          }}
        />
      )}
      <PaperGrainOverlay opacity={0.045} dark seed={103} />
    </AbsoluteFill>
  );
};

/** ACT 4 (600..810): Full-Bleed Oxide Orange Vertical Brand Slam */
const VerticalOxideSlam: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const shake = impactShake(frame, 0, 9, 15);
  const diePop = elasticPop(frame, fps, 0, {damping: 10.5, stiffness: 225});
  const wordPop = elasticPop(frame, fps, 4, {damping: 13, stiffness: 215});
  const seal = stickerSlap(frame, fps, 68, -2);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.oxide,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        overflow: 'hidden',
        transform: `translate(${shake.x}px, ${shake.y}px)`,
      }}
    >
      <MachinedDialGlyph
        size={360}
        color={FERRUM_PALETTE.carbon}
        accent={FERRUM_PALETTE.acidLime}
        rotation={12 + frame * 0.45}
        style={{position: 'absolute', top: -110, left: -110, opacity: 0.85}}
      />
      <MachinedDialGlyph
        size={380}
        color={FERRUM_PALETTE.bone}
        accent={FERRUM_PALETTE.acidLime}
        rotation={-18 - frame * 0.4}
        style={{position: 'absolute', right: -120, bottom: -120, opacity: 0.85}}
      />

      <div style={{width: 440, height: 360}}>
        <ThreeCanvas width={440} height={360} shadows gl={{antialias: true, alpha: true, toneMapping: THREE.ACESFilmicToneMapping}}>
          <StudioCamera position={[0, 0.2, 5.1]} target={[0, 0, 0]} fov={30} />
          <StudioLightRig mode="oxide" showFloorShadow={false} />
          <FerrumDieMonogram3D
            variant="bone-chassis"
            rotation={[0.16, interpolate(frame, [0, 210], [-0.42, 0.3]), -0.04]}
            scale={0.72 + diePop * 0.36}
          />
        </ThreeCanvas>
      </div>

      <div
        style={{
          fontFamily: FONTS.display,
          fontSize: 186,
          fontWeight: 700,
          letterSpacing: `${interpolate(wordPop, [0, 1], [0.1, -0.05])}em`,
          lineHeight: 0.9,
          color: FERRUM_PALETTE.carbon,
          marginTop: 12,
        }}
      >
        FERRUM
      </div>

      <div style={{marginTop: 26, textAlign: 'center'}}>
        <div style={{fontFamily: FONTS.display, fontSize: 58, fontWeight: 700, color: FERRUM_PALETTE.boneBright}}>
          Rust control.
        </div>
        <div style={{fontFamily: FONTS.serif, fontStyle: 'italic', fontSize: 78, color: FERRUM_PALETTE.boneBright, lineHeight: 0.96}}>
          CUDA muscle.
        </div>
      </div>

      <TechSticker
        label="RELEASE v0.1.0"
        sublabel="243 TESTS · 0 FINDINGS"
        bg={FERRUM_PALETTE.acidLime}
        fg={FERRUM_PALETTE.carbon}
        rotate={0}
        pill
        style={{marginTop: 46, opacity: seal.opacity, transform: seal.transform}}
      />
      <PaperGrainOverlay opacity={0.055} seed={104} />
    </AbsoluteFill>
  );
};

/** ACT 5 (810..1110): Vertical Product Demo + Magnified CUDA Graphs Toggle Pop-Out */
const VerticalProductDemo: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const h1 = maskedReveal(frame, fps, 8, 110);
  const h2 = elasticPop(frame, fps, 22, {damping: 11.5, stiffness: 210});
  const cardPop = squashStretchPop(frame, fps, 84, 42, 0.14);
  const toggleSnap = elasticPop(frame, fps, 148, {damping: 11, stiffness: 275});
  const toggleOn = frame >= 148;
  const thumbX = interpolate(toggleSnap, [0, 1], [0, 56]);
  const dispatchUs = interpolate(frame, [148, 174], [3494.8, 23.8], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const shake = impactShake(frame, 148, 6, 12);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.carbon,
        overflow: 'hidden',
        transform: `translate(${shake.x}px, ${shake.y}px)`,
      }}
    >
      <TechnicalGrid variant="dots" spacing={36} color={FERRUM_PALETTE.titanium} opacity={0.14} />

      {/* Top Vertical Headline */}
      <div style={{position: 'absolute', top: 122, left: 68, right: 68, textAlign: 'center', zIndex: 14}}>
        <div style={{overflow: 'hidden', paddingBottom: 20}}>
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 112,
              fontWeight: 700,
              letterSpacing: '-0.045em',
              lineHeight: 0.96,
              color: FERRUM_PALETTE.bone,
              transform: h1.transform,
              opacity: h1.opacity,
            }}
          >
            One binary.
          </div>
        </div>
        <div
          style={{
            fontFamily: FONTS.serif,
            fontStyle: 'italic',
            fontSize: 132,
            color: FERRUM_PALETTE.acidLime,
            lineHeight: 0.96,
            marginTop: -8,
            opacity: interpolate(h2, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
          }}
        >
          Local API.
        </div>
      </div>

      {/* Lower Tilted Bone Console Frame */}
      <div
        style={{
          position: 'absolute',
          left: 68,
          right: 68,
          top: 500,
          bottom: 110,
          borderRadius: 34,
          backgroundColor: FERRUM_PALETTE.bone,
          border: `4px solid ${FERRUM_PALETTE.titaniumLight}`,
          transform: 'rotate(-1.8deg)',
          padding: 40,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          overflow: 'hidden',
        }}
      >
        <div>
          <div style={{fontFamily: FONTS.mono, fontSize: 18, fontWeight: 700, color: FERRUM_PALETTE.oxide}}>
            $ ferrum serve --model models/qwen2.5-0.5b --dtype bf16
          </div>
          <div style={{marginTop: 14, fontFamily: FONTS.mono, fontSize: 16, lineHeight: 1.7, color: FERRUM_PALETTE.carbon, opacity: 0.72}}>
            Loading 290 BF16 tensors on cuda:0 (RTX 5070 sm_120)...
            <br />
            Paged KV Pool: 16-tok blocks · 12 KiB/tok · 0 leaks
            <br />
            Listening: http://127.0.0.1:8080 (loopback-only)
          </div>
        </div>
        <div style={{height: 220, borderRadius: 20, backgroundColor: FERRUM_PALETTE.boneDeep}} />
        <div
          style={{
            padding: 34,
            borderRadius: 22,
            backgroundColor: FERRUM_PALETTE.carbon,
            color: FERRUM_PALETTE.bone,
            fontFamily: FONTS.mono,
            fontSize: 20,
            lineHeight: 1.72,
          }}
        >
          <div style={{fontSize: 14, color: FERRUM_PALETTE.titanium, marginBottom: 10}}>
            PYTHON/CLIENT/FERRUM_CLIENT.PY
          </div>
          <div>
            client = <span style={{color: FERRUM_PALETTE.acidLime}}>OpenAI</span>(base_url=
            <span style={{color: FERRUM_PALETTE.oxide}}>&quot;http://127.0.0.1:8080/v1&quot;</span>)
          </div>
          <div style={{marginTop: 10, color: FERRUM_PALETTE.boneBright}}>
            &ldquo;GPU programming refers to the use of graphics processing units...&rdquo;
          </div>
          <div style={{color: FERRUM_PALETTE.acidLime, marginTop: 14, fontSize: 17}}>
            SSE · 6.3 ms TTFT · 0 KV leaks
          </div>
        </div>
        <div style={{position: 'absolute', inset: 0, backgroundColor: 'rgba(32,33,31,0.28)'}} />
      </div>

      {/* Full-Width Foreground Pop-Out Focus Card */}
      <div
        style={{
          position: 'absolute',
          left: 34,
          right: 34,
          top: 768,
          height: 230,
          borderRadius: 28,
          backgroundColor: FERRUM_PALETTE.boneBright,
          border: `3.5px solid ${FERRUM_PALETTE.carbon}`,
          boxShadow: FERRUM_SHADOWS.zoomCard,
          padding: '0 34px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          zIndex: 30,
          opacity: cardPop.opacity,
          transform: `translateY(${cardPop.translateY}px) scale(${cardPop.scaleX}, ${cardPop.scaleY})`,
        }}
      >
        <div style={{display: 'flex', alignItems: 'center', gap: 24}}>
          <div
            style={{
              width: 84,
              height: 84,
              borderRadius: 20,
              backgroundColor: FERRUM_PALETTE.oxide,
              border: `2.5px solid ${FERRUM_PALETTE.carbon}`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            <svg width={44} height={44} viewBox="0 0 52 52">
              <rect x="6" y="6" width="14" height="14" rx="3" fill={FERRUM_PALETTE.boneBright} />
              <rect x="32" y="6" width="14" height="14" rx="3" fill={FERRUM_PALETTE.carbon} />
              <rect x="6" y="32" width="14" height="14" rx="3" fill={FERRUM_PALETTE.carbon} />
              <rect x="32" y="32" width="14" height="14" rx="3" fill={toggleOn ? FERRUM_PALETTE.acidLime : FERRUM_PALETTE.titanium} />
              <path d="M 20 13 H 32 M 13 20 V 32 M 39 20 V 32 M 20 39 H 32" stroke={FERRUM_PALETTE.boneBright} strokeWidth="2.8" />
            </svg>
          </div>
          <div>
            <div style={{fontFamily: FONTS.display, fontSize: 40, fontWeight: 700, letterSpacing: '-0.03em', color: FERRUM_PALETTE.carbon}}>
              CUDA Graphs [1, 2, 4, 8]
            </div>
            <div style={{marginTop: 10, fontFamily: FONTS.mono, fontSize: 20, color: FERRUM_PALETTE.titaniumDark}}>
              <strong style={{color: FERRUM_PALETTE.carbon}}>{dispatchUs.toFixed(1)} µs</strong> ·{' '}
              {toggleOn ? '147× LOWER DISPATCH' : 'EAGER BASELINE'}
            </div>
          </div>
        </div>

        <div
          style={{
            width: 122,
            height: 64,
            borderRadius: 999,
            backgroundColor: toggleOn ? FERRUM_PALETTE.acidLime : FERRUM_PALETTE.titanium,
            border: `3.5px solid ${FERRUM_PALETTE.carbon}`,
            padding: 6,
            display: 'flex',
            alignItems: 'center',
            flexShrink: 0,
          }}
        >
          <div
            style={{
              width: 46,
              height: 46,
              borderRadius: 999,
              backgroundColor: FERRUM_PALETTE.carbon,
              transform: `translateX(${thumbX}px)`,
            }}
          />
        </div>
      </div>
      <PaperGrainOverlay opacity={0.045} dark seed={105} />
    </AbsoluteFill>
  );
};

/** ACT 6 (1110..1320): Vertical Editorial Numerals + Acid Lime Lower Slab */
const VerticalNumerals: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const val = interpolate(easeOutProgress(frame, 6, 46), [0, 1], [140.0, 1024.3]);
  const [rawWhole, decDigit] = val.toFixed(1).split('.');
  const limeIn = crispSnap(frame, fps, 14);

  return (
    <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.bone, overflow: 'hidden'}}>
      <TechnicalGrid variant="lines" spacing={64} color={FERRUM_PALETTE.carbon} opacity={0.08} />
      <div style={{padding: '150px 68px 0', position: 'relative', zIndex: 10}}>
        <div style={{fontFamily: FONTS.mono, fontSize: 17, fontWeight: 700, color: FERRUM_PALETTE.oxide, letterSpacing: '0.1em'}}>
          RTX 5070 sm_120 · QWEN2.5-0.5B BF16
        </div>
        <div
          style={{
            marginTop: 22,
            fontFamily: FONTS.display,
            fontSize: 228,
            fontWeight: 700,
            letterSpacing: '-0.06em',
            lineHeight: 0.86,
            color: FERRUM_PALETTE.carbon,
            fontVariantNumeric: 'tabular-nums',
          }}
        >
          {Number(rawWhole).toLocaleString('en-US')}
          <span style={{color: FERRUM_PALETTE.oxide}}>.</span>
          {decDigit}
        </div>
        <div style={{marginTop: 18, fontFamily: FONTS.serif, fontStyle: 'italic', fontSize: 84, color: FERRUM_PALETTE.oxide}}>
          tokens per second.
        </div>
        <div style={{marginTop: 30, fontFamily: FONTS.mono, fontSize: 19, color: FERRUM_PALETTE.titaniumDark}}>
          4.93× vs HF Eager (B=1) · W4A16 423.3 tok/s (B=1)
        </div>
      </div>

      {/* Bottom Acid Lime Proof Slab */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          bottom: 0,
          height: 820,
          backgroundColor: FERRUM_PALETTE.acidLime,
          borderTop: `4px solid ${FERRUM_PALETTE.carbon}`,
          padding: '64px 68px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          transform: `translateY(${interpolate(limeIn, [0, 1], [820, 0])}px)`,
        }}
      >
        {[
          {n: '895.2', u: 'out/s', d: 'LIVE HTTP/SSE SERVING (C=8)'},
          {n: '9.57×', u: 'speedup', d: 'SPLIT-K FLASHDECODING (T=2048)'},
          {n: '0', u: 'findings', d: 'COMPUTE-SANITIZER & KV LEAKS · 243 TESTS'},
        ].map((item, i) => (
          <div
            key={item.d}
            style={{
              borderTop: i > 0 ? `2.5px solid ${FERRUM_PALETTE.carbon}` : undefined,
              paddingTop: i > 0 ? 34 : 0,
            }}
          >
            <div style={{display: 'flex', alignItems: 'baseline', gap: 16}}>
              <span style={{fontFamily: FONTS.display, fontSize: 108, fontWeight: 700, letterSpacing: '-0.05em', color: FERRUM_PALETTE.carbon, lineHeight: 0.9}}>
                {item.n}
              </span>
              <span style={{fontFamily: FONTS.serif, fontStyle: 'italic', fontSize: 48, color: FERRUM_PALETTE.carbon}}>
                {item.u}
              </span>
            </div>
            <div style={{marginTop: 10, fontFamily: FONTS.mono, fontSize: 17, fontWeight: 700, color: FERRUM_PALETTE.carbon}}>
              {item.d}
            </div>
          </div>
        ))}
      </div>
      <PaperGrainOverlay opacity={0.05} seed={106} />
    </AbsoluteFill>
  );
};

/** ACT 7 (1320..1560): Vertical Carbon 3D Paged-KV Top + Oxide Orange Finale Bottom */
const VerticalFinale: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const cta = squashStretchPop(frame, fps, 42, 40, 0.14);
  const fade = interpolate(frame, [218, 240], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});

  return (
    <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.carbon, overflow: 'hidden'}}>
      {/* Top Half: Carbon Black 3D Paged KV Macro */}
      <div style={{position: 'absolute', top: 0, left: 0, right: 0, height: 920, overflow: 'hidden'}}>
        <TechnicalGrid variant="crosses" spacing={48} color={FERRUM_PALETTE.titanium} opacity={0.14} />
        <div style={{position: 'absolute', top: 88, left: 68, zIndex: 14}}>
          <div style={{fontFamily: FONTS.mono, fontSize: 16, fontWeight: 700, color: FERRUM_PALETTE.acidLime}}>
            PAGED KV POOL · 12 KiB/TOK
          </div>
          <div style={{fontFamily: FONTS.display, fontSize: 78, fontWeight: 700, color: FERRUM_PALETTE.bone}}>
            98.1% <span style={{fontFamily: FONTS.serif, fontStyle: 'italic', fontWeight: 400}}>utilization.</span>
          </div>
        </div>
        <div style={{position: 'absolute', top: 190, left: 0, right: 0, height: 700}}>
          <ThreeCanvas width={1080} height={700} shadows gl={{antialias: true, alpha: true, toneMapping: THREE.ACESFilmicToneMapping}}>
            <StudioCamera position={[0, 3.3, 6.7]} target={[0, -0.04, 0]} fov={30} />
            <StudioLightRig mode="dark" shadowY={-1.15} shadowOpacity={0.35} />
            <PagedKvCartridgeRack3D rotation={[0.42, 0.45 + Math.sin(frame * 0.015) * 0.2, -0.06]} phase={frame / 60} />
          </ThreeCanvas>
        </div>
      </div>

      {/* Bottom Half: Oxide Orange Brand Lockup */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          bottom: 0,
          height: 1000,
          backgroundColor: FERRUM_PALETTE.oxide,
          borderTop: `4px solid ${FERRUM_PALETTE.bone}`,
          padding: '74px 68px 86px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          alignItems: 'center',
          textAlign: 'center',
        }}
      >
        <HalftoneBlock width={380} height={150} cols={18} rows={7} color={FERRUM_PALETTE.carbon} style={{position: 'absolute', right: 20, top: 20, opacity: 0.16}} />
        <FerrumMark2D size={92} bg={FERRUM_PALETTE.carbon} fg={FERRUM_PALETTE.bone} accent={FERRUM_PALETTE.oxide} dot={FERRUM_PALETTE.acidLime} />
        <div>
          <div style={{fontFamily: FONTS.display, fontSize: 168, fontWeight: 700, letterSpacing: '-0.05em', lineHeight: 0.88, color: FERRUM_PALETTE.carbon}}>
            FERRUM
          </div>
          <div style={{marginTop: 22, fontFamily: FONTS.display, fontSize: 52, fontWeight: 700, color: FERRUM_PALETTE.boneBright}}>
            Intelligence. <span style={{fontFamily: FONTS.serif, fontStyle: 'italic', fontWeight: 400, fontSize: 64}}>Forged in Rust.</span>
          </div>
        </div>
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 16,
            backgroundColor: FERRUM_PALETTE.acidLime,
            color: FERRUM_PALETTE.carbon,
            border: `3px solid ${FERRUM_PALETTE.carbon}`,
            borderRadius: 999,
            padding: '22px 38px',
            boxShadow: FERRUM_SHADOWS.brutalCarbon,
            opacity: cta.opacity,
            transform: `translateY(${cta.translateY}px) scale(${cta.scaleX}, ${cta.scaleY})`,
          }}
        >
          <span style={{fontFamily: FONTS.mono, fontSize: 22, fontWeight: 700}}>
            github.com/Vishallakshmikanthan/ferrum
          </span>
          <DirectionalArrow size={26} color={FERRUM_PALETTE.carbon} strokeWidth={6.5} />
        </div>
        <div style={{fontFamily: FONTS.mono, fontSize: 16, fontWeight: 700, color: FERRUM_PALETTE.carbon, opacity: 0.82}}>
          v0.1.0 · MIT / APACHE-2.0 · OPEN SOURCE
        </div>
      </div>

      <PaperGrainOverlay opacity={0.05} seed={107} />
      {fade > 0.005 && (
        <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.carbon, opacity: fade, zIndex: 60}} />
      )}
    </AbsoluteFill>
  );
};

/**
 * FERRUM Vertical 9:16 Cut (26.0s | 1,560 frames @ 60fps | 1080x1920)
 * Vertically re-architected mobile film matching all 8 approved Swiss-industrial visual standards.
 */
export const VerticalIdentityCut: React.FC = () => {
  return (
    <AbsoluteFill style={{backgroundColor: FERRUM_PALETTE.carbon}}>
      <Audio src={staticFile('audio/ferrum-vertical-cut.wav')} />
      <Sequence from={0} durationInFrames={240} name="V01-Opening">
        <VerticalOpening />
      </Sequence>
      <Sequence from={240} durationInFrames={210} name="V02-Collage">
        <VerticalCollage />
      </Sequence>
      <Sequence from={450} durationInFrames={150} name="V03-Pause">
        <VerticalPause />
      </Sequence>
      <Sequence from={600} durationInFrames={210} name="V04-OxideSlam">
        <VerticalOxideSlam />
      </Sequence>
      <Sequence from={810} durationInFrames={300} name="V05-ProductDemo">
        <VerticalProductDemo />
      </Sequence>
      <Sequence from={1110} durationInFrames={210} name="V06-Numerals">
        <VerticalNumerals />
      </Sequence>
      <Sequence from={1320} durationInFrames={240} name="V07-Finale">
        <VerticalFinale />
      </Sequence>
    </AbsoluteFill>
  );
};
