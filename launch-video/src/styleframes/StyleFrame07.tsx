import React from 'react';
import {AbsoluteFill} from 'remotion';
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

const LADDER = [
  {label: 'HF Eager (B=1)', value: 38.7, pct: 9.2, color: FERRUM_PALETTE.titanium, textDark: true},
  {label: 'P06 Paged (B=1)', value: 105.1, pct: 24.8, color: FERRUM_PALETTE.titaniumDark, textDark: false},
  {label: 'P07 Graph (B=1)', value: 191.1, pct: 45.1, color: FERRUM_PALETTE.carbon, textDark: false},
  {
    label: 'P08 W4A16 (B=1)',
    value: 423.3,
    pct: 100,
    color: FERRUM_PALETTE.oxide,
    textDark: false,
    note: 'beats BF16 DRAM wall (B=8 regresses 0.75×)',
  },
];

/**
 * STYLE FRAME 07 — Editorial Kinetic Numerals (Anti-Dashboard Swiss Magazine Spread)
 * Palette: Bone White (#EDEAE2) main spread + full-height Acid Lime (#D6E84B) vertical proof slab.
 * Archetype: Sculptural poster typography + raw hairline step-ladder bars — ZERO dashboard card boxes!
 */
export const StyleFrame07: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        overflow: 'hidden',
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
            }}
          >
            <span>MEASURED DECODE · BATCH 8 · CUDA GRAPH</span>
            <span style={{color: FERRUM_PALETTE.oxide}}>RTX 5070 sm_120 · QWEN2.5-0.5B BF16</span>
          </div>

          {/* Sculptural Poster-Scale Numeral */}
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
            }}
          >
            1,024<span style={{color: FERRUM_PALETTE.oxide}}>.</span>3
          </div>

          <div
            style={{
              marginTop: 18,
              display: 'flex',
              alignItems: 'center',
              gap: 24,
            }}
          >
            <span
              style={{
                fontFamily: FONTS.serif,
                fontStyle: 'italic',
                fontSize: 82,
                lineHeight: 0.9,
                color: FERRUM_PALETTE.oxide,
              }}
            >
              tokens per second.
            </span>
            <DirectionalArrow size={58} color={FERRUM_PALETTE.carbon} rotate={-45} strokeWidth={5.5} />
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
              }}
            >
              4.93× VS HF EAGER (B=1)
            </span>
          </div>
        </div>

        {/* Lower Raw Architectural Step-Ladder (No Boxes — Just Ink Bars & Hairlines) */}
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
            }}
          >
            <span>SINGLE-STREAM OPTIMIZATION LADDER (B=1, CTX=128)</span>
            <span>TOK / SEC · 30 MEASURED ITERS</span>
          </div>

          <div style={{display: 'flex', flexDirection: 'column', gap: 15}}>
            {LADDER.map((row) => (
              <div
                key={row.label}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '215px 1fr 125px',
                  alignItems: 'center',
                  gap: 20,
                  borderTop: `1px solid rgba(32, 33, 31, 0.16)`,
                  paddingTop: 13,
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
                      width: `${row.pct}%`,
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
                    {row.note && (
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
                  {row.value.toFixed(1)}
                </span>
              </div>
            ))}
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

        {[
          {
            num: '895.2',
            unit: 'out/s',
            label: 'LIVE HTTP/SSE SERVING (C=8)',
            detail: '6.3 ms p50 TTFT (C=1) · 0.0% errors',
          },
          {
            num: '9.57×',
            unit: 'speedup',
            label: 'SPLIT-K FLASHDECODING',
            detail: '0.746 → 0.078 ms at B=1, T=2048',
          },
          {
            num: '0',
            unit: 'findings',
            label: 'COMPUTE-SANITIZER & KV LEAKS',
            detail: '243 tests passed · 0 Clippy warnings',
          },
        ].map((stat, idx) => (
          <div
            key={stat.label}
            style={{
              position: 'relative',
              zIndex: 10,
              borderTop: idx > 0 ? `2px solid ${FERRUM_PALETTE.carbon}` : undefined,
              paddingTop: idx > 0 ? 34 : 0,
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
        ))}

        {/* Bottom Brutalist Verification Stamp */}
        <div style={{position: 'relative', zIndex: 10, marginTop: 10}}>
          <TechSticker
            label="MAX LOGIT DIFF = 0.0"
            sublabel="RAW JSON ARTIFACTS"
            bg={FERRUM_PALETTE.carbon}
            fg={FERRUM_PALETTE.boneBright}
            borderColor={FERRUM_PALETTE.carbon}
            rotate={-1.8}
            style={{boxShadow: FERRUM_SHADOWS.brutalOxide}}
          />
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.carbon}
        frameCode="FERRUM // SF-07"
        rightMeta="BENCHMARKS/REPORT.MD · ZERO FABRICATED NUMBERS"
        bottomLeft="MEASURED ON LIVE RTX 5070 LAPTOP · HONEST NEGATIVES DISCLOSED"
        bottomRight="BONE #EDEAE2 / ACID LIME #D6E84B"
      />
      <PaperGrainOverlay opacity={0.05} seed={77} />
    </AbsoluteFill>
  );
};
