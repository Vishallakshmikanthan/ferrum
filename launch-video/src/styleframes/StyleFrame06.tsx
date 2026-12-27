import React from 'react';
import {AbsoluteFill} from 'remotion';
import {FERRUM_PALETTE, FERRUM_SHADOWS} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  CalibrationRuler,
  FerrumMark2D,
  HalftoneBlock,
  PaperGrainOverlay,
  RegistrationChrome,
  TechnicalGrid,
} from '../identity/EditorialGraphics';

/**
 * STYLE FRAME 06 — Tactile Product Demo & Elevated Focus Zoom
 * Palette: Carbon Black (#20211F) + Titanium architectural arc + Bone White (#F6F4EE) industrial console + Acid Lime active switch.
 * Archetype: Tilted physical developer workstation card with foreground magnified control pop-out casting deep studio shadow.
 */
export const StyleFrame06: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.carbon,
        overflow: 'hidden',
      }}
    >
      {/* Subtle dark drafting dot grid on left */}
      <TechnicalGrid
        variant="dots"
        spacing={36}
        color={FERRUM_PALETTE.titanium}
        opacity={0.14}
        style={{width: '48%'}}
      />

      {/* Sculptural Titanium Grey geometric arc framing behind right hardware console */}
      <svg
        width={980}
        height={980}
        viewBox="0 0 980 980"
        style={{position: 'absolute', right: -220, bottom: -220, pointerEvents: 'none'}}
      >
        <circle cx="490" cy="490" r="460" fill={FERRUM_PALETTE.titanium} opacity={0.22} />
        <circle
          cx="490"
          cy="490"
          r="380"
          fill="none"
          stroke={FERRUM_PALETTE.oxide}
          strokeWidth="2.5"
          strokeDasharray="12 12"
          opacity={0.65}
        />
      </svg>

      {/* Halftone patch tucked behind lower-left */}
      <HalftoneBlock
        width={340}
        height={180}
        cols={17}
        rows={9}
        color={FERRUM_PALETTE.titanium}
        direction="left-to-right"
        maxRadius={3.8}
        style={{position: 'absolute', left: 68, bottom: 72, opacity: 0.24}}
      />

      {/* LEFT EDITORIAL COLUMN — Punchy Stacked Mixed Typography */}
      <div
        style={{
          position: 'absolute',
          left: 88,
          top: 185,
          width: 620,
          zIndex: 14,
        }}
      >
        {/* Tactile Brand Pill */}
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 14,
            backgroundColor: FERRUM_PALETTE.carbonSoft,
            border: `1.5px solid rgba(237, 234, 226, 0.22)`,
            borderRadius: 14,
            padding: '10px 18px',
            marginBottom: 42,
          }}
        >
          <FerrumMark2D size={34} bg={FERRUM_PALETTE.bone} fg={FERRUM_PALETTE.carbon} />
          <div style={{fontFamily: FONTS.mono, fontSize: 15, fontWeight: 700, color: FERRUM_PALETTE.bone}}>
            127.0.0.1:8080/v1
          </div>
        </div>

        <div
          style={{
            fontFamily: FONTS.display,
            fontSize: 112,
            fontWeight: 700,
            letterSpacing: '-0.045em',
            lineHeight: 0.94,
            color: FERRUM_PALETTE.bone,
          }}
        >
          One binary.
        </div>
        <div
          style={{
            fontFamily: FONTS.serif,
            fontStyle: 'italic',
            fontSize: 132,
            fontWeight: 400,
            letterSpacing: '-0.015em',
            lineHeight: 0.96,
            color: FERRUM_PALETTE.acidLime,
            marginTop: 8,
          }}
        >
          Local API.
        </div>

        <div
          style={{
            marginTop: 34,
            fontFamily: FONTS.manrope,
            fontSize: 27,
            fontWeight: 500,
            lineHeight: 1.42,
            color: FERRUM_PALETTE.titaniumLight,
            maxWidth: 540,
          }}
        >
          Drop-in OpenAI Python SDK over loopback.
          <br />
          Zero cloud keys. Zero telemetry.
        </div>

        <CalibrationRuler
          width={420}
          ticks={42}
          color={FERRUM_PALETTE.titanium}
          accentIndex={31}
          accentColor={FERRUM_PALETTE.acidLime}
          style={{marginTop: 44}}
        />
      </div>

      {/* RIGHT STAGE — Tilted Physical Bone-White Industrial Console Frame */}
      <div
        style={{
          position: 'absolute',
          right: 118,
          top: 116,
          width: 960,
          height: 840,
          zIndex: 16,
        }}
      >
        {/* Recessed Dimmed Hardware Console Window (tilted -2.2deg for tactile dynamism) */}
        <div
          style={{
            width: '100%',
            height: '100%',
            borderRadius: 34,
            backgroundColor: FERRUM_PALETTE.bone,
            border: `4px solid ${FERRUM_PALETTE.titaniumLight}`,
            boxShadow: '0 40px 100px rgba(0, 0, 0, 0.62)',
            transform: 'rotate(-2.2deg)',
            overflow: 'hidden',
            display: 'flex',
            flexDirection: 'column',
            position: 'relative',
          }}
        >
          {/* Console Top Industrial Header */}
          <div
            style={{
              height: 76,
              backgroundColor: FERRUM_PALETTE.boneDeep,
              borderBottom: `2px solid rgba(32, 33, 31, 0.14)`,
              padding: '0 34px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <div style={{display: 'flex', alignItems: 'center', gap: 14}}>
              <span style={{width: 12, height: 12, borderRadius: 999, backgroundColor: FERRUM_PALETTE.oxide}} />
              <span style={{width: 12, height: 12, borderRadius: 999, backgroundColor: FERRUM_PALETTE.titaniumDark}} />
              <span style={{width: 12, height: 12, borderRadius: 999, backgroundColor: FERRUM_PALETTE.carbon}} />
              <span
                style={{
                  marginLeft: 12,
                  fontFamily: FONTS.mono,
                  fontSize: 16,
                  fontWeight: 700,
                  color: FERRUM_PALETTE.carbon,
                  letterSpacing: '0.06em',
                }}
              >
                FERRUM RUNTIME · SERVE
              </span>
            </div>
            <span
              style={{
                fontFamily: FONTS.mono,
                fontSize: 14,
                fontWeight: 600,
                color: FERRUM_PALETTE.titaniumDark,
              }}
            >
              RTX 5070 · BF16
            </span>
          </div>

          {/* Upper CLI & Runtime Status Section (softly receded behind focus zoom card) */}
          <div style={{padding: '32px 38px', opacity: 0.45}}>
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 17,
                fontWeight: 700,
                color: FERRUM_PALETTE.oxide,
                marginBottom: 14,
              }}
            >
              $ ferrum serve --model models/qwen2.5-0.5b-instruct --dtype bf16
            </div>
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 15.5,
                lineHeight: 1.65,
                color: FERRUM_PALETTE.carbon,
              }}
            >
              Loading 290 BF16 tensors on cuda:0 (sm_120, 36 SMs)...
              <br />
              Paged KV Pool: 16-tok blocks · 12 KiB/tok · 0 leaks
            </div>
          </div>

          {/* Placeholder Recessed Slot where the Magnified Card Pops From */}
          <div style={{height: 185, margin: '0 34px', borderRadius: 22, backgroundColor: FERRUM_PALETTE.boneDeep}} />

          {/* Lower Real Python OpenAI SDK Integration & Live Token Stream */}
          <div
            style={{
              margin: '28px 38px 34px',
              padding: '26px 30px',
              borderRadius: 20,
              backgroundColor: FERRUM_PALETTE.carbon,
              color: FERRUM_PALETTE.bone,
              flex: 1,
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
            }}
          >
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                fontFamily: FONTS.mono,
                fontSize: 13,
                color: FERRUM_PALETTE.titanium,
                letterSpacing: '0.08em',
              }}
            >
              <span>PYTHON/CLIENT/FERRUM_CLIENT.PY</span>
              <span style={{color: FERRUM_PALETTE.acidLime}}>SSE STREAM · 6.3 ms TTFT</span>
            </div>
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 17,
                lineHeight: 1.62,
                color: FERRUM_PALETTE.bone,
                marginTop: 12,
              }}
            >
              <span style={{color: FERRUM_PALETTE.titanium}}>client = </span>
              <span style={{color: FERRUM_PALETTE.acidLime}}>OpenAI</span>
              <span>(base_url=</span>
              <span style={{color: FERRUM_PALETTE.oxide}}>&quot;http://127.0.0.1:8080/v1&quot;</span>
              <span>)</span>
              <br />
              <span style={{color: FERRUM_PALETTE.titanium}}>stream = client.chat.completions.create(</span>
              <br />
              <span>&nbsp;&nbsp;model=</span>
              <span style={{color: FERRUM_PALETTE.oxide}}>&quot;ferrum-local&quot;</span>
              <span>, stream=</span>
              <span style={{color: FERRUM_PALETTE.acidLime}}>True</span>
              <span>)</span>
            </div>
            <div
              style={{
                marginTop: 14,
                paddingTop: 14,
                borderTop: '1px solid rgba(237,234,226,0.16)',
                fontFamily: FONTS.manrope,
                fontSize: 18,
                color: FERRUM_PALETTE.boneBright,
              }}
            >
              &ldquo;GPU programming refers to the use of graphics processing units...&rdquo;
              <span
                style={{
                  display: 'inline-block',
                  width: 10,
                  height: 20,
                  backgroundColor: FERRUM_PALETTE.oxide,
                  marginLeft: 6,
                  verticalAlign: 'middle',
                }}
              />
            </div>
          </div>

          {/* Subtle dark scrim across console to elevate foreground focus card */}
          <div
            style={{
              position: 'absolute',
              inset: 0,
              backgroundColor: 'rgba(32, 33, 31, 0.24)',
              pointerEvents: 'none',
            }}
          />
        </div>

        {/* MAGNIFIED FOREGROUND POP-OUT CONTROL CARD (Breaks cleanly past console edges!) */}
        <div
          style={{
            position: 'absolute',
            left: -82,
            right: -46,
            top: 288,
            height: 214,
            borderRadius: 28,
            backgroundColor: FERRUM_PALETTE.boneBright,
            border: `3.5px solid ${FERRUM_PALETTE.carbon}`,
            boxShadow: FERRUM_SHADOWS.zoomCard,
            padding: '0 44px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            zIndex: 30,
          }}
        >
          {/* Left Icon + Technical Control Copy */}
          <div style={{display: 'flex', alignItems: 'center', gap: 30}}>
            <div
              style={{
                width: 96,
                height: 96,
                borderRadius: 22,
                backgroundColor: FERRUM_PALETTE.oxide,
                border: `2.5px solid ${FERRUM_PALETTE.carbon}`,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
              }}
            >
              {/* Precision Graph Node Icon */}
              <svg width={52} height={52} viewBox="0 0 52 52">
                <rect x="6" y="6" width="14" height="14" rx="3" fill={FERRUM_PALETTE.boneBright} />
                <rect x="32" y="6" width="14" height="14" rx="3" fill={FERRUM_PALETTE.carbon} />
                <rect x="6" y="32" width="14" height="14" rx="3" fill={FERRUM_PALETTE.carbon} />
                <rect x="32" y="32" width="14" height="14" rx="3" fill={FERRUM_PALETTE.acidLime} />
                <path
                  d="M 20 13 H 32 M 13 20 V 32 M 39 20 V 32 M 20 39 H 32"
                  stroke={FERRUM_PALETTE.boneBright}
                  strokeWidth="2.8"
                />
              </svg>
            </div>

            <div>
              <div style={{display: 'flex', alignItems: 'center', gap: 14}}>
                <span
                  style={{
                    fontFamily: FONTS.display,
                    fontSize: 44,
                    fontWeight: 700,
                    letterSpacing: '-0.035em',
                    color: FERRUM_PALETTE.carbon,
                  }}
                >
                  CUDA Graphs [1, 2, 4, 8]
                </span>
                <span
                  style={{
                    backgroundColor: FERRUM_PALETTE.carbon,
                    color: FERRUM_PALETTE.acidLime,
                    fontFamily: FONTS.mono,
                    fontSize: 14,
                    fontWeight: 700,
                    padding: '5px 12px',
                    borderRadius: 6,
                    letterSpacing: '0.06em',
                  }}
                >
                  147× LOWER DISPATCH
                </span>
              </div>
              <div
                style={{
                  marginTop: 10,
                  fontFamily: FONTS.mono,
                  fontSize: 21,
                  fontWeight: 500,
                  color: FERRUM_PALETTE.titaniumDark,
                }}
              >
                388 nodes replayed in <strong style={{color: FERRUM_PALETTE.carbon}}>23.8 µs</strong> · max_logit_diff = 0.0
              </div>
            </div>
          </div>

          {/* Right Tactile Mechanical Hardware Toggle Switch (Snapped ON in Acid Lime!) */}
          <div
            style={{
              width: 132,
              height: 68,
              borderRadius: 999,
              backgroundColor: FERRUM_PALETTE.acidLime,
              border: `3.5px solid ${FERRUM_PALETTE.carbon}`,
              padding: 7,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'flex-end',
              boxShadow: 'inset 0 4px 10px rgba(32, 33, 31, 0.18)',
              flexShrink: 0,
            }}
          >
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: 999,
                backgroundColor: FERRUM_PALETTE.carbon,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                boxShadow: '0 4px 10px rgba(0, 0, 0, 0.35)',
              }}
            >
              <div style={{width: 6, height: 18, borderRadius: 3, backgroundColor: FERRUM_PALETTE.bone}} />
            </div>
          </div>
        </div>
      </div>

      <RegistrationChrome
        ink={FERRUM_PALETTE.titanium}
        frameCode="FERRUM // SF-06"
        rightMeta="PRODUCT DEMO · MAGNIFIED CONTROL FOCUS"
        bottomLeft="VERIFIED WITH PYTHON OPENAI SDK 3.76.1 · LOOPBACK DEFAULT"
        bottomRight="CARBON #20211F / BONE #F6F4EE"
      />
      <PaperGrainOverlay opacity={0.045} dark seed={66} />
    </AbsoluteFill>
  );
};
