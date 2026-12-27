import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {FERRUM_PALETTE, FERRUM_SHADOWS} from '../identity/tokens';
import {FONTS} from '../typography/fonts';
import {
  DirectionalArrow,
  HalftoneBlock,
  PaperGrainOverlay,
  RegistrationTarget,
  TechnicalGrid,
} from '../identity/EditorialGraphics';
import {
  crispSnap,
  elasticPop,
  impactShake,
  squashStretchPop,
} from '../identity/MotionKit';

/**
 * SCENE 02 — The Stall Collage (4.5s – 9.0s | 270 frames @ 60fps)
 * 4-panel kinetic mosaic slams in from opposite quadrant edges with living waveforms,
 * scrolling wrapper lines, stalling queues, and dual foreground occluding plaques.
 */
export const Scene02Collage: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  // Quadrant staggered shutter entrances
  const p1 = crispSnap(frame, fps, 0);
  const p2 = crispSnap(frame, fps, 4);
  const p3 = crispSnap(frame, fps, 8);
  const p4 = crispSnap(frame, fps, 12);

  // Foreground dual plaques (Beat 1 = f=30, Beat 4 = f=120)
  const mainPlaque = squashStretchPop(frame, fps, 30, 86, 0.16);
  const oxidePill = squashStretchPop(frame, fps, 120, 48, 0.18);
  const pillTilt = interpolate(
    elasticPop(frame, fps, 120, {damping: 9.5, stiffness: 250}),
    [0, 1],
    [-8, -1.8]
  );

  const shake1 = impactShake(frame, 30, 6, 12);
  const shake2 = impactShake(frame, 120, 8, 14);
  const shakeX = shake1.x + shake2.x;
  const shakeY = shake1.y + shake2.y;

  // Live counting pre-graph latency 1,180 -> 3,495 us
  const latencyUs = Math.round(
    interpolate(frame, [6, 56], [1180, 3495], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    })
  );

  // Diagonal kinetic scroll inside Oxide panel
  const tickerShift = (frame * 3.8) % 520;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: FERRUM_PALETTE.bone,
        overflow: 'hidden',
        transform: `translate(${shakeX}px, ${shakeY}px)`,
      }}
    >
      {/* Clean top margin Swiss folio bar resting strictly on Bone gutter */}
      <div
        style={{
          position: 'absolute',
          top: 18,
          left: 32,
          right: 32,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontFamily: FONTS.mono,
          fontSize: 13,
          fontWeight: 700,
          letterSpacing: '0.12em',
          color: FERRUM_PALETTE.carbon,
          zIndex: 30,
        }}
      >
        <div style={{display: 'flex', alignItems: 'center', gap: 10}}>
          <span style={{width: 8, height: 8, backgroundColor: FERRUM_PALETTE.oxide, borderRadius: 1.5}} />
          <span>FERRUM // 02</span>
        </div>
        <span>THE HIDDEN RUNTIME TAX · PRE-OPTIMIZATION AUDIT</span>
      </div>

      {/* 2x2 Asymmetric Full-Bleed Industrial Artifact Mosaic */}
      <div
        style={{
          position: 'absolute',
          top: 56,
          left: 24,
          right: 24,
          bottom: 24,
          display: 'grid',
          gridTemplateColumns: '1.08fr 0.92fr',
          gridTemplateRows: '1fr 1fr',
          gap: 18,
        }}
      >
        {/* PANEL 1 (Top-Left): Titanium Grey — Live Jittering Host-Launch Waveform */}
        <div
          style={{
            position: 'relative',
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.titanium,
            overflow: 'hidden',
            padding: '44px 48px',
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            transform: `translateX(${interpolate(p1, [0, 1], [-120, 0])}px)`,
            opacity: p1,
          }}
        >
          <TechnicalGrid variant="lines" spacing={42} color={FERRUM_PALETTE.carbon} opacity={0.14} />
          <div
            style={{
              position: 'relative',
              display: 'flex',
              justifyContent: 'space-between',
              fontFamily: FONTS.mono,
              fontSize: 15,
              fontWeight: 700,
              color: FERRUM_PALETTE.carbon,
              letterSpacing: '0.08em',
            }}
          >
            <span>NSYS TRACE // PRE-GRAPH</span>
            <span>340+ LAUNCHES / TOKEN</span>
          </div>
          <div
            style={{
              position: 'relative',
              marginTop: 22,
              fontFamily: FONTS.display,
              fontSize: 108,
              fontWeight: 700,
              letterSpacing: '-0.05em',
              color: FERRUM_PALETTE.carbon,
              lineHeight: 0.92,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {latencyUs.toLocaleString('en-US')} µs
          </div>
          <svg
            width="100%"
            height={165}
            viewBox="0 0 820 165"
            style={{position: 'absolute', left: 32, right: 32, bottom: 24}}
          >
            {Array.from({length: 34}).map((_, i) => {
              const wave = Math.sin(frame * 0.24 + i * 0.65) * 26;
              const h = Math.max(18, Math.min(145, 34 + ((i * 37) % 92) + wave));
              const isSpike = i % 5 === 1 || i % 7 === 0;
              return (
                <rect
                  key={i}
                  x={i * 23}
                  y={155 - h}
                  width={15}
                  height={h}
                  rx={3}
                  fill={isSpike ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.carbon}
                  opacity={isSpike ? 1 : 0.72}
                />
              );
            })}
          </svg>
        </div>

        {/* PANEL 2 (Top-Right): Carbon Black — Stalling Sequential Queue */}
        <div
          style={{
            position: 'relative',
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.carbon,
            overflow: 'hidden',
            padding: '44px 48px',
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            transform: `translateY(${interpolate(p2, [0, 1], [-120, 0])}px)`,
            opacity: p2,
          }}
        >
          <TechnicalGrid variant="dots" spacing={30} color={FERRUM_PALETTE.bone} opacity={0.12} />
          <div
            style={{
              position: 'relative',
              display: 'flex',
              justifyContent: 'space-between',
              fontFamily: FONTS.mono,
              fontSize: 15,
              fontWeight: 600,
              color: FERRUM_PALETTE.titanium,
              letterSpacing: '0.08em',
            }}
          >
            <span>QUEUE LANE // SEQUENTIAL</span>
            <span style={{color: FERRUM_PALETTE.oxide}}>TTFT p95: 2,127 ms</span>
          </div>
          <div style={{position: 'relative', marginTop: 34, display: 'flex', flexDirection: 'column', gap: 18}}>
            {[
              {id: 'REQ 01', base: 64, rate: 0.12, state: 'PREFILLING', active: true},
              {id: 'REQ 02', base: 46, rate: 0.04, state: 'BLOCKED · WAITING', active: false},
              {id: 'REQ 03', base: 36, rate: 0.03, state: 'BLOCKED · WAITING', active: false},
              {id: 'REQ 04', base: 28, rate: 0.05, state: 'SLO VIOLATION', active: false},
            ].map((row, idx) => {
              const pct = Math.min(96, row.base + frame * row.rate);
              const blink = idx === 3 ? 0.65 + 0.35 * Math.sin(frame * 0.35) : 1;
              return (
                <div key={row.id} style={{display: 'flex', alignItems: 'center', gap: 18}}>
                  <span
                    style={{
                      fontFamily: FONTS.mono,
                      fontSize: 15,
                      fontWeight: 700,
                      color: FERRUM_PALETTE.bone,
                      width: 82,
                    }}
                  >
                    {row.id}
                  </span>
                  <div
                    style={{
                      flex: 1,
                      height: 36,
                      borderRadius: 8,
                      backgroundColor: 'rgba(237, 234, 226, 0.08)',
                      border: '1px solid rgba(237, 234, 226, 0.16)',
                      overflow: 'hidden',
                      display: 'flex',
                      alignItems: 'center',
                    }}
                  >
                    <div
                      style={{
                        width: `${pct}%`,
                        height: '100%',
                        backgroundColor: row.active ? FERRUM_PALETTE.oxide : FERRUM_PALETTE.titaniumDark,
                        opacity: blink,
                        display: 'flex',
                        alignItems: 'center',
                        paddingLeft: 16,
                        fontFamily: FONTS.mono,
                        fontSize: 13,
                        fontWeight: 700,
                        color: row.active ? FERRUM_PALETTE.bone : FERRUM_PALETTE.carbon,
                        letterSpacing: '0.06em',
                      }}
                    >
                      {row.state}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* PANEL 3 (Bottom-Left): Oxide Orange — Scrolling Kinetic Wrapper Marquee */}
        <div
          style={{
            position: 'relative',
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.oxide,
            overflow: 'hidden',
            padding: '40px 44px',
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            transform: `translateY(${interpolate(p3, [0, 1], [120, 0])}px)`,
            opacity: p3,
          }}
        >
          <HalftoneBlock
            width={440}
            height={280}
            cols={20}
            rows={12}
            color={FERRUM_PALETTE.carbon}
            direction="radial"
            maxRadius={4.8}
            style={{position: 'absolute', right: -40, bottom: -30, opacity: 0.25}}
          />
          <div
            style={{
              position: 'relative',
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
              transform: 'rotate(-4deg) translate(-16px, 10px)',
            }}
          >
            {['PYTHON RUNTIME', 'GIL CONTENTION', 'EAGER DISPATCH', 'UNBOUNDED KV'].map((line, i) => {
              const dir = i % 2 === 0 ? -1 : 1;
              const offset = ((tickerShift * (0.7 + i * 0.14)) % 240) * dir;
              return (
                <div
                  key={line}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 20,
                    fontFamily: FONTS.display,
                    fontSize: 74,
                    fontWeight: 700,
                    letterSpacing: '-0.04em',
                    lineHeight: 1.02,
                    whiteSpace: 'nowrap',
                    transform: `translateX(${offset * 0.35}px)`,
                    color: i % 2 === 0 ? FERRUM_PALETTE.carbon : FERRUM_PALETTE.bone,
                    opacity: i % 2 === 0 ? 0.92 : 0.38,
                  }}
                >
                  <DirectionalArrow
                    size={44}
                    color={i % 2 === 0 ? FERRUM_PALETTE.carbon : FERRUM_PALETTE.bone}
                    strokeWidth={6}
                  />
                  <span>{line}</span>
                </div>
              );
            })}
          </div>
        </div>

        {/* PANEL 4 (Bottom-Right): Bone White — Flickering Fragmented Contiguous KV Grid */}
        <div
          style={{
            position: 'relative',
            borderRadius: 24,
            backgroundColor: FERRUM_PALETTE.boneDeep,
            overflow: 'hidden',
            padding: '44px 48px',
            border: `2px solid ${FERRUM_PALETTE.carbon}`,
            transform: `translateX(${interpolate(p4, [0, 1], [120, 0])}px)`,
            opacity: p4,
          }}
        >
          <TechnicalGrid variant="crosses" spacing={44} color={FERRUM_PALETTE.carbon} opacity={0.14} />
          <div
            style={{
              position: 'relative',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              fontFamily: FONTS.mono,
              fontSize: 15,
              fontWeight: 700,
              color: FERRUM_PALETTE.carbon,
              letterSpacing: '0.08em',
            }}
          >
            <span>CONTIGUOUS KV SLAB</span>
            <RegistrationTarget
              size={22}
              color={FERRUM_PALETTE.carbon}
              transform={`rotate(${frame * 1.6}deg)`}
            />
          </div>
          <div
            style={{
              position: 'relative',
              marginTop: 28,
              display: 'grid',
              gridTemplateColumns: 'repeat(8, 1fr)',
              gap: 12,
            }}
          >
            {Array.from({length: 24}).map((_, idx) => {
              const tick = Math.floor(frame / 15);
              const used =
                idx < 5 ||
                (idx >= 8 && idx < 11) ||
                idx === 16 ||
                (idx === 11 && tick % 2 === 0) ||
                (idx === 17 && tick % 3 === 1);
              return (
                <div
                  key={idx}
                  style={{
                    height: 62,
                    borderRadius: 10,
                    backgroundColor: used ? FERRUM_PALETTE.carbon : 'transparent',
                    border: used
                      ? `2px solid ${FERRUM_PALETTE.carbon}`
                      : `2px dashed ${FERRUM_PALETTE.titaniumDark}`,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontFamily: FONTS.mono,
                    fontSize: 12,
                    fontWeight: 700,
                    color: used ? FERRUM_PALETTE.acidLime : FERRUM_PALETTE.titaniumDark,
                  }}
                >
                  {used ? 'KV' : 'IDLE'}
                </div>
              );
            })}
          </div>
          <div
            style={{
              position: 'relative',
              marginTop: 24,
              fontFamily: FONTS.mono,
              fontSize: 15,
              fontWeight: 700,
              color: FERRUM_PALETTE.oxide,
              letterSpacing: '0.06em',
            }}
          >
            INTERNAL FRAGMENTATION · STATIC OVER-RESERVATION
          </div>
        </div>
      </div>

      {/* FOREGROUND OCCLUDING HERO PLAQUES */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 24,
        }}
      >
        <div
          style={{
            position: 'relative',
            opacity: mainPlaque.opacity,
            transform: `translateY(${mainPlaque.translateY}px) scale(${mainPlaque.scaleX}, ${mainPlaque.scaleY})`,
          }}
        >
          <div
            style={{
              backgroundColor: FERRUM_PALETTE.boneBright,
              border: `3.5px solid ${FERRUM_PALETTE.carbon}`,
              borderRadius: 24,
              padding: '44px 74px',
              boxShadow: '0 40px 90px rgba(20, 21, 19, 0.44), 10px 10px 0px #20211F',
              display: 'flex',
              alignItems: 'baseline',
              gap: 22,
            }}
          >
            <span
              style={{
                fontFamily: FONTS.display,
                fontSize: 94,
                fontWeight: 700,
                letterSpacing: '-0.045em',
                color: FERRUM_PALETTE.carbon,
                lineHeight: 1,
              }}
            >
              Just one
            </span>
            <span
              style={{
                fontFamily: FONTS.serif,
                fontStyle: 'italic',
                fontSize: 112,
                fontWeight: 400,
                letterSpacing: '-0.015em',
                color: FERRUM_PALETTE.carbon,
                lineHeight: 0.92,
              }}
            >
              wrapper.
            </span>
          </div>

          {/* Offset Secondary Oxide Orange Pill Popping Out on Beat 4 */}
          <div
            style={{
              position: 'absolute',
              right: -36,
              bottom: -58,
              backgroundColor: FERRUM_PALETTE.oxide,
              color: FERRUM_PALETTE.boneBright,
              border: `3px solid ${FERRUM_PALETTE.carbon}`,
              borderRadius: 999,
              padding: '20px 40px',
              boxShadow: FERRUM_SHADOWS.brutalCarbon,
              opacity: oxidePill.opacity,
              transform: `translateY(${oxidePill.translateY}px) scale(${oxidePill.scaleX}, ${oxidePill.scaleY}) rotate(${pillTilt}deg)`,
              display: 'flex',
              alignItems: 'center',
              gap: 16,
            }}
          >
            <span
              style={{
                width: 14,
                height: 14,
                borderRadius: 999,
                backgroundColor: FERRUM_PALETTE.acidLime,
                border: `2px solid ${FERRUM_PALETTE.carbon}`,
              }}
            />
            <span
              style={{
                fontFamily: FONTS.manrope,
                fontSize: 38,
                fontWeight: 800,
                letterSpacing: '-0.03em',
                lineHeight: 1,
              }}
            >
              Wait — 3,495 µs stall.
            </span>
          </div>
        </div>
      </div>

      <PaperGrainOverlay opacity={0.05} seed={22} />
    </AbsoluteFill>
  );
};
