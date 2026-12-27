import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {FERRUM_PALETTE, FERRUM_SHADOWS} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  DirectionalArrow,
  HalftoneBlock,
  PaperGrainOverlay,
  RegistrationChrome,
  TechnicalGrid,
  TechSticker,
} from '../identity/EditorialGraphics';
import {
  crispSnap,
  easeOutProgress,
  elasticPop,
  impactShake,
  maskedReveal,
  stickerSlap,
} from '../identity/MotionKit';

const LADDER = [
  {label: 'HF Eager (B=1)', value: 38.7, pct: 9.2, color: FERRUM_PALETTE.titanium, delay: 72},
  {label: 'P06 Paged (B=1)', value: 105.1, pct: 24.8, color: FERRUM_PALETTE.titaniumDark, delay: 88},
  {label: 'P07 Graph (B=1)', value: 191.1, pct: 45.1, color: FERRUM_PALETTE.carbon, delay: 104},
  {
    label: 'P08 W4A16 (B=1)',
    value: 423.3,
    pct: 100,
    color: FERRUM_PALETTE.oxide,
    delay: 120,
    note: 'beats BF16 DRAM wall (B=8 regresses 0.75×)',
  },
];

const LIME_STATS = [
  {
    num: '895.2',
    unit: 'out/s',
    label: 'LIVE HTTP/SSE SERVING (C=8)',
    detail: '6.3 ms p50 TTFT (C=1) · 0.0% errors',
    delay: 105,
  },
  {
    num: '9.57×',
    unit: 'speedup',
    label: 'SPLIT-K FLASHDECODING',
    detail: '0.746 → 0.078 ms at B=1, T=2048',
    delay: 145,
  },
  {
    num: '0',
    unit: 'findings',
    label: 'COMPUTE-SANITIZER & KV LEAKS',
    detail: '243 tests passed · 0 Clippy warnings',
    delay: 185,
  },
];

/**
 * SCENE 07 — Editorial Kinetic Numerals (29.0s – 34.5s | 330 frames @ 60fps)
 * Anti-dashboard Swiss typography spread: sculptural 1,024.3 rolls rapidly into lock,
 * architectural step-ladder shoots across on staggered beats, and right Acid Lime proof
 * column drops verified telemetry stamps culminating in MAX LOGIT DIFF = 0.0.
 */
export const Scene07Numerals: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const limeSlide = crispSnap(frame, fps, 0);
  const countP = easeOutProgress(frame, 8, 50);
  const heroVal = interpolate(countP, [0, 1], [128.0, 1024.3]);
  const [rawWhole, decPart] = heroVal.toFixed(1).split('.');
  const wholePart = Number(rawWhole).toLocaleString('en-US');

  const lockBounce = elasticPop(frame, fps, 56, {damping: 10, stiffness: 250});
  const unitReveal = maskedReveal(frame, fps, 48, 110);
  const arrowPop = elasticPop(frame, fps, 58, {damping: 11, stiffness: 240});
  const badgePop = elasticPop(frame, fps, 68, {damping: 13, stiffness: 220});

  const stamp = stickerSlap(frame, fps, 224, -1.8);
  const stampShake = impactShake(frame, 224, 5.5, 11);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        overflow: 'hidden',
        transform: `translate(${stampShake.x}px, ${stampShake.y}px)`,
      }}
    >
      {/* Left 67% Bone White Editorial Spread */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          bottom: 0,
          width: 1296,
          padding: '104px 88px 80px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
        }}
      >
        <TechnicalGrid variant="lines" spacing={72} color={FERRUM_PALETTE.carbon} opacity={0.075} />

        {/* Upper Hero Numeral Block */}
        <div style={{position: 'relative', zIndex: 10}}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              borderBottom: `2px solid ${FERRUM_PALETTE.carbon}`,
              paddingBottom: 16,
              marginBottom: 24,
              fontFamily: FONTS.mono,
              fontSize: 15,
              fontWeight: 700,
              letterSpacing: '0.09em',
              color: FERRUM_PALETTE.carbon,
              opacity: easeOutProgress(frame, 4, 20),
            }}
          >
            <span>MEASURED DECODE · BATCH 8 · CUDA GRAPH</span>
            <span style={{color: FERRUM_PALETTE.oxide}}>RTX 5070 sm_120 · QWEN2.5-0.5B BF16</span>
          </div>

          {/* Sculptural Poster-Scale Rolling Numeral */}
          <div
            style={{
              fontFamily: FONTS.display,
              fontSize: 248,
              fontWeight: 700,
              letterSpacing: '-0.06em',
              lineHeight: 0.84,
              color: FERRUM_PALETTE.carbon,
              fontVariantNumeric: 'tabular-nums',
              marginLeft: -10,
              transform: `scale(${frame >= 56 ? 0.96 + lockBounce * 0.04 : 1})`,
              transformOrigin: 'left center',
            }}
          >
            {wholePart}
            <span style={{color: FERRUM_PALETTE.oxide}}>.</span>
            {decPart}
          </div>

          <div style={{marginTop: 18, display: 'flex', alignItems: 'center', gap: 24}}>
            <div style={{overflow: 'hidden', paddingBottom: 8}}>
              <span
                style={{
                  display: 'inline-block',
                  fontFamily: FONTS.serif,
                  fontStyle: 'italic',
                  fontSize: 82,
                  lineHeight: 0.9,
                  color: FERRUM_PALETTE.oxide,
                  transform: unitReveal.transform,
                  opacity: unitReveal.opacity,
                }}
              >
                tokens per second.
              </span>
            </div>
            <div
              style={{
                transform: `scale(${arrowPop}) translate(${interpolate(arrowPop, [0, 1], [-18, 0])}px, ${interpolate(arrowPop, [0, 1], [18, 0])}px)`,
                opacity: Math.min(1, arrowPop * 1.4),
              }}
            >
              <DirectionalArrow size={58} color={FERRUM_PALETTE.carbon} rotate={-45} strokeWidth={5.5} />
            </div>
            <span
              style={{
                marginLeft: 'auto',
                fontFamily: FONTS.mono,
                fontSize: 15,
                fontWeight: 700,
                color: FERRUM_PALETTE.carbon,
                backgroundColor: FERRUM_PALETTE.boneDeep,
                padding: '9px 16px',
                borderRadius: 6,
                border: `1.5px solid ${FERRUM_PALETTE.carbon}`,
                opacity: interpolate(badgePop, [0, 0.3], [0, 1], {extrapolateRight: 'clamp'}),
                transform: `scale(${0.86 + badgePop * 0.14})`,
              }}
            >
              4.93× VS HF EAGER (B=1)
            </span>
          </div>
        </div>

        {/* Lower Raw Architectural Step-Ladder */}
        <div style={{position: 'relative', zIndex: 10, marginTop: 16}}>
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              fontFamily: FONTS.mono,
              fontSize: 13.5,
              fontWeight: 700,
              letterSpacing: '0.1em',
              color: FERRUM_PALETTE.titaniumDark,
              marginBottom: 16,
              opacity: easeOutProgress(frame, 62, 18),
            }}
          >
            <span>SINGLE-STREAM OPTIMIZATION LADDER (B=1, CTX=128)</span>
            <span>TOK / SEC · 30 MEASURED ITERS</span>
          </div>

          <div style={{display: 'flex', flexDirection: 'column', gap: 15}}>
            {LADDER.map((row) => {
              const barP = elasticPop(frame, fps, row.delay, {damping: 14, stiffness: 185});
              const displayVal = (row.value * Math.min(1, barP)).toFixed(1);
              return (
                <div
                  key={row.label}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '215px 1fr 125px',
                    alignItems: 'center',
                    gap: 20,
                    borderTop: `1px solid rgba(32, 33, 31, 0.16)`,
                    paddingTop: 13,
                    opacity: interpolate(barP, [0, 0.18], [0, 1], {extrapolateRight: 'clamp'}),
                  }}
                >
                  <span
                    style={{
                      fontFamily: FONTS.mono,
                      fontSize: 16.5,
                      fontWeight: 700,
                      color: FERRUM_PALETTE.carbon,
                    }}
                  >
                    {row.label}
                  </span>

                  <div style={{position: 'relative', height: 34, display: 'flex', alignItems: 'center'}}>
                    <div
                      style={{
                        width: `${Math.max(0, row.pct * Math.min(1.02, barP))}%`,
                        height: '100%',
                        backgroundColor: row.color,
                        borderRadius: 5,
                        border: `1.5px solid ${FERRUM_PALETTE.carbon}`,
                        position: 'relative',
                        overflow: 'hidden',
                        display: 'flex',
                        alignItems: 'center',
                        paddingLeft: 14,
                      }}
                    >
                      {row.note && barP > 0.55 && (
                        <span
                          style={{
                            fontFamily: FONTS.mono,
                            fontSize: 13,
                            fontWeight: 700,
                            color: FERRUM_PALETTE.boneBright,
                            whiteSpace: 'nowrap',
                            position: 'relative',
                            zIndex: 2,
                          }}
                        >
                          {row.note}
                        </span>
                      )}
                      {row.pct === 100 && (
                        <HalftoneBlock
                          width={220}
                          height={34}
                          cols={16}
                          rows={3}
                          color={FERRUM_PALETTE.carbon}
                          direction="left-to-right"
                          maxRadius={2.6}
                          style={{position: 'absolute', right: 0, top: 0, opacity: 0.28}}
                        />
                      )}
                    </div>
                  </div>

                  <span
                    style={{
                      fontFamily: FONTS.display,
                      fontSize: 30,
                      fontWeight: 700,
                      textAlign: 'right',
                      fontVariantNumeric: 'tabular-nums',
                      color: row.pct === 100 ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon,
                    }}
                  >
                    {displayVal}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right 33% Full-Height Acid Lime Color-Block Verification Column */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          right: 0,
          bottom: 0,
          width: 624,
          backgroundColor: FERRUM_PALETTE.acidLime,
          borderLeft: `3.5px solid ${FERRUM_PALETTE.carbon}`,
          padding: '104px 58px 80px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          overflow: 'hidden',
          transform: `translateX(${interpolate(limeSlide, [0, 1], [640, 0])}px)`,
        }}
      >
        <HalftoneBlock
          width={280}
          height={140}
          cols={15}
          rows={7}
          color={FERRUM_PALETTE.carbon}
          direction="radial"
          maxRadius={3.2}
          style={{position: 'absolute', right: 24, bottom: 132, opacity: 0.16}}
        />

        {LIME_STATS.map((stat, idx) => {
          const statPop = elasticPop(frame, fps, stat.delay, {damping: 12, stiffness: 215});
          return (
            <div
              key={stat.label}
              style={{
                position: 'relative',
                zIndex: 10,
                borderTop: idx > 0 ? `2px solid ${FERRUM_PALETTE.carbon}` : undefined,
                paddingTop: idx > 0 ? 34 : 0,
                opacity: interpolate(statPop, [0, 0.25], [0, 1], {extrapolateRight: 'clamp'}),
                transform: `translateY(${interpolate(statPop, [0, 1], [44, 0])}px)`,
              }}
            >
              <div style={{display: 'flex', alignItems: 'baseline', gap: 14}}>
                <span
                  style={{
                    fontFamily: FONTS.display,
                    fontSize: 104,
                    fontWeight: 700,
                    letterSpacing: '-0.055em',
                    lineHeight: 0.88,
                    color: FERRUM_PALETTE.carbon,
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  {stat.num}
                </span>
                <span
                  style={{
                    fontFamily: FONTS.serif,
                    fontStyle: 'italic',
                    fontSize: 44,
                    color: FERRUM_PALETTE.carbon,
                  }}
                >
                  {stat.unit}
                </span>
              </div>
              <div
                style={{
                  marginTop: 12,
                  fontFamily: FONTS.mono,
                  fontSize: 15,
                  fontWeight: 700,
                  letterSpacing: '0.07em',
                  color: FERRUM_PALETTE.carbon,
                }}
              >
                {stat.label}
              </div>
              <div
                style={{
                  marginTop: 5,
                  fontFamily: FONTS.manrope,
                  fontSize: 18,
                  fontWeight: 600,
                  color: FERRUM_PALETTE.carbon,
                  opacity: 0.78,
                }}
              >
                {stat.detail}
              </div>
            </div>
          );
        })}

        {/* Bottom Brutalist Verification Stamp */}
        <div style={{position: 'relative', zIndex: 10, marginTop: 10}}>
          <TechSticker
            label="MAX LOGIT DIFF = 0.0"
            sublabel="RAW JSON ARTIFACTS"
            bg={FERRUM_PALETTE.carbon}
            fg={FERRUM_PALETTE.boneBright}
            borderColor={FERRUM_PALETTE.carbon}
            rotate={0}
            style={{
              boxShadow: FERRUM_SHADOWS.brutalOxide,
              opacity: stamp.opacity,
              transform: stamp.transform,
            }}
          />
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // 07"
        rightMeta="BENCHMARKS/REPORT.MD · ZERO FABRICATED NUMBERS"
        bottomLeft="MEASURED ON LIVE RTX 5070 LAPTOP · HONEST NEGATIVES DISCLOSED"
        bottomRight="BONE #EDEAE2 / ACID LIME #D6E84B"
      />
      <PaperGrainOverlay opacity={0.05} seed={77} />
    </AbsoluteFill>
  );
};
