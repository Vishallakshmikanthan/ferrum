import React from 'react';
import {FERRUM_PALETTE, FERRUM_SHADOWS} from './tokens';
import {FONTS} from '../typography/fonts';

/**
 * Subtle printed-paper grain overlay using deterministic SVG fractalNoise.
 * Gives flat editorial fields physical print-stock tooth without muddy static.
 */
export const PaperGrainOverlay: React.FC<{
  opacity?: number;
  dark?: boolean;
  seed?: number;
}> = ({opacity = 0.055, dark = false, seed = 17}) => {
  const filterId = `ferrum-paper-grain-${seed}`;
  return (
    <svg
      width="100%"
      height="100%"
      style={{
        position: 'absolute',
        inset: 0,
        pointerEvents: 'none',
        opacity,
        mixBlendMode: dark ? 'screen' : 'multiply',
        zIndex: 40,
      }}
    >
      <filter id={filterId}>
        <feTurbulence
          type="fractalNoise"
          baseFrequency="0.78"
          numOctaves="3"
          seed={seed}
          stitchTiles="stitch"
        />
        <feColorMatrix type="saturate" values="0" />
      </filter>
      <rect width="100%" height="100%" filter={`url(#${filterId})`} />
    </svg>
  );
};

/**
 * Architectural technical dot or hairline grid pattern.
 */
export const TechnicalGrid: React.FC<{
  variant?: 'dots' | 'lines' | 'crosses';
  spacing?: number;
  color?: string;
  opacity?: number;
  style?: React.CSSProperties;
}> = ({
  variant = 'dots',
  spacing = 36,
  color = FERRUM_PALETTE.carbon,
  opacity = 0.14,
  style,
}) => {
  const id = `ferrum-grid-${variant}-${spacing}-${color.replace('#', '')}`;
  return (
    <svg
      width="100%"
      height="100%"
      style={{
        position: 'absolute',
        inset: 0,
        pointerEvents: 'none',
        opacity,
        ...style,
      }}
    >
      <defs>
        <pattern id={id} width={spacing} height={spacing} patternUnits="userSpaceOnUse">
          {variant === 'dots' && (
            <circle cx={spacing / 2} cy={spacing / 2} r={1.6} fill={color} />
          )}
          {variant === 'lines' && (
            <path
              d={`M ${spacing} 0 L 0 0 0 ${spacing}`}
              fill="none"
              stroke={color}
              strokeWidth={1}
            />
          )}
          {variant === 'crosses' && (
            <path
              d={`M ${spacing / 2 - 3.5} ${spacing / 2} H ${spacing / 2 + 3.5} M ${spacing / 2} ${spacing / 2 - 3.5} V ${spacing / 2 + 3.5}`}
              stroke={color}
              strokeWidth={1.1}
            />
          )}
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill={`url(#${id})`} />
    </svg>
  );
};

/**
 * Industrial print registration marks, crop corners, and Swiss margin folio metadata.
 */
export const RegistrationChrome: React.FC<{
  ink?: string;
  frameCode: string;
  rightMeta: string;
  bottomLeft?: string;
  bottomRight?: string;
  showCenterCrosshairs?: boolean;
}> = ({
  ink = FERRUM_PALETTE.carbon,
  frameCode,
  rightMeta,
  bottomLeft,
  bottomRight,
  showCenterCrosshairs = false,
}) => {
  const mutedInk = ink;
  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        pointerEvents: 'none',
        zIndex: 30,
      }}
    >
      {/* 4 corner registration crop marks */}
      {[
        {top: 28, left: 32, rot: 0},
        {top: 28, right: 32, rot: 90},
        {bottom: 28, right: 32, rot: 180},
        {bottom: 28, left: 32, rot: 270},
      ].map((pos, idx) => (
        <svg
          key={idx}
          width={22}
          height={22}
          viewBox="0 0 22 22"
          style={{
            position: 'absolute',
            top: pos.top,
            right: pos.right,
            bottom: pos.bottom,
            left: pos.left,
            opacity: 0.55,
            transform: `rotate(${pos.rot}deg)`,
          }}
        >
          <path d="M 1 18 V 1 H 18" fill="none" stroke={mutedInk} strokeWidth={1.6} />
        </svg>
      ))}

      {/* Optional edge midpoint registration targets */}
      {showCenterCrosshairs && (
        <>
          <RegistrationTarget
            x="50%"
            y={28}
            color={ink}
            opacity={0.45}
            transform="translate(-50%, 0)"
          />
          <RegistrationTarget
            x="50%"
            y="calc(100% - 46px)"
            color={ink}
            opacity={0.45}
            transform="translate(-50%, 0)"
          />
        </>
      )}

      {/* Top Swiss folio bar */}
      <div
        style={{
          position: 'absolute',
          top: 30,
          left: 68,
          right: 68,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontFamily: FONTS.mono,
          fontSize: 13,
          fontWeight: 600,
          letterSpacing: '0.12em',
          color: ink,
          opacity: 0.72,
          textTransform: 'uppercase',
        }}
      >
        <div style={{display: 'flex', alignItems: 'center', gap: 12}}>
          <span
            style={{
              display: 'inline-block',
              width: 8,
              height: 8,
              backgroundColor: FERRUM_PALETTE.oxide,
              borderRadius: 1.5,
            }}
          />
          <span>{frameCode}</span>
        </div>
        <span>{rightMeta}</span>
      </div>

      {/* Bottom folio metadata */}
      {(bottomLeft || bottomRight) && (
        <div
          style={{
            position: 'absolute',
            bottom: 30,
            left: 68,
            right: 68,
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            fontFamily: FONTS.mono,
            fontSize: 12,
            fontWeight: 500,
            letterSpacing: '0.1em',
            color: ink,
            opacity: 0.62,
            textTransform: 'uppercase',
          }}
        >
          <span>{bottomLeft ?? ''}</span>
          <span>{bottomRight ?? ''}</span>
        </div>
      )}
    </div>
  );
};

export const RegistrationTarget: React.FC<{
  x?: number | string;
  y?: number | string;
  size?: number;
  color?: string;
  opacity?: number;
  transform?: string;
}> = ({x, y, size = 18, color = FERRUM_PALETTE.carbon, opacity = 0.6, transform}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    style={{
      position: x !== undefined || y !== undefined ? 'absolute' : 'relative',
      left: x,
      top: y,
      opacity,
      transform,
    }}
  >
    <circle cx="12" cy="12" r="6.5" fill="none" stroke={color} strokeWidth="1.4" />
    <line x1="12" y1="1" x2="12" y2="23" stroke={color} strokeWidth="1.3" />
    <line x1="1" y1="12" x2="23" y2="12" stroke={color} strokeWidth="1.3" />
  </svg>
);

/**
 * Editorial halftone dot-gradient block (printed poster craft).
 */
export const HalftoneBlock: React.FC<{
  width: number;
  height: number;
  cols?: number;
  rows?: number;
  color?: string;
  direction?: 'left-to-right' | 'top-to-bottom' | 'radial';
  maxRadius?: number;
  style?: React.CSSProperties;
}> = ({
  width,
  height,
  cols = 18,
  rows = 10,
  color = FERRUM_PALETTE.carbon,
  direction = 'left-to-right',
  maxRadius = 4.2,
  style,
}) => {
  const dots: React.ReactNode[] = [];
  const stepX = width / cols;
  const stepY = height / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const nx = c / Math.max(1, cols - 1);
      const ny = r / Math.max(1, rows - 1);
      let weight = 1;
      if (direction === 'left-to-right') {
        weight = 1 - nx;
      } else if (direction === 'top-to-bottom') {
        weight = 1 - ny;
      } else {
        const dx = nx - 0.5;
        const dy = ny - 0.5;
        weight = Math.max(0, 1 - Math.sqrt(dx * dx + dy * dy) * 1.45);
      }
      const rad = Math.max(0.4, weight * maxRadius);
      if (rad > 0.65) {
        dots.push(
          <circle
            key={`${r}-${c}`}
            cx={c * stepX + stepX * 0.5}
            cy={r * stepY + stepY * 0.5}
            r={rad}
            fill={color}
          />
        );
      }
    }
  }

  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={style}>
      {dots}
    </svg>
  );
};

/**
 * Precision vernier calibration ruler — industrial graphic motif.
 */
export const CalibrationRuler: React.FC<{
  width?: number;
  ticks?: number;
  color?: string;
  accentIndex?: number;
  accentColor?: string;
  style?: React.CSSProperties;
}> = ({
  width = 420,
  ticks = 40,
  color = FERRUM_PALETTE.carbon,
  accentIndex = 28,
  accentColor = FERRUM_PALETTE.oxide,
  style,
}) => {
  const step = width / ticks;
  return (
    <svg width={width} height={26} viewBox={`0 0 ${width} 26`} style={style}>
      <line x1={0} y1={22} x2={width} y2={22} stroke={color} strokeWidth={1.2} opacity={0.45} />
      {Array.from({length: ticks + 1}).map((_, i) => {
        const isMajor = i % 10 === 0;
        const isMid = i % 5 === 0 && !isMajor;
        const isAccent = i === accentIndex;
        const h = isAccent ? 20 : isMajor ? 16 : isMid ? 11 : 6;
        return (
          <line
            key={i}
            x1={i * step}
            y1={22}
            x2={i * step}
            y2={22 - h}
            stroke={isAccent ? accentColor : color}
            strokeWidth={isAccent ? 2.6 : isMajor ? 1.6 : 1}
            opacity={isAccent ? 1 : isMajor ? 0.78 : 0.42}
          />
        );
      })}
    </svg>
  );
};

/**
 * Tactile industrial die-cut technical sticker / inspection label.
 */
export const TechSticker: React.FC<{
  label: string;
  sublabel?: string;
  bg?: string;
  fg?: string;
  borderColor?: string;
  rotate?: number;
  pill?: boolean;
  style?: React.CSSProperties;
}> = ({
  label,
  sublabel,
  bg = FERRUM_PALETTE.acidLime,
  fg = FERRUM_PALETTE.carbon,
  borderColor = FERRUM_PALETTE.carbon,
  rotate = -3,
  pill = false,
  style,
}) => (
  <div
    style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: 10,
      padding: pill ? '11px 22px' : '10px 18px',
      borderRadius: pill ? 999 : 6,
      backgroundColor: bg,
      color: fg,
      border: `2px solid ${borderColor}`,
      boxShadow: FERRUM_SHADOWS.sticker,
      transform: `rotate(${rotate}deg)`,
      fontFamily: FONTS.mono,
      fontSize: 15,
      fontWeight: 700,
      letterSpacing: '0.06em',
      textTransform: 'uppercase',
      whiteSpace: 'nowrap',
      ...style,
    }}
  >
    <span
      style={{
        width: 8,
        height: 8,
        borderRadius: 999,
        backgroundColor: fg,
        flexShrink: 0,
      }}
    />
    <span>{label}</span>
    {sublabel && (
      <span style={{opacity: 0.65, fontWeight: 500, borderLeft: `1.5px solid ${fg}`, paddingLeft: 10}}>
        {sublabel}
      </span>
    )}
  </div>
);

/**
 * Bold precision-engineered Swiss directional arrow.
 */
export const DirectionalArrow: React.FC<{
  size?: number;
  color?: string;
  rotate?: number;
  strokeWidth?: number;
  style?: React.CSSProperties;
}> = ({size = 64, color = FERRUM_PALETTE.carbon, rotate = 0, strokeWidth = 6, style}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 64 64"
    style={{transform: `rotate(${rotate}deg)`, flexShrink: 0, ...style}}
  >
    <path
      d="M 10 32 H 50 M 34 15 L 51 32 L 34 49"
      fill="none"
      stroke={color}
      strokeWidth={strokeWidth}
      strokeLinecap="square"
      strokeLinejoin="miter"
    />
  </svg>
);

/**
 * Original FERRUM 2D geometric industrial emblem: chamfered die with precision F aperture.
 */
export const FerrumMark2D: React.FC<{
  size?: number;
  bg?: string;
  fg?: string;
  accent?: string;
  dot?: string;
  style?: React.CSSProperties;
}> = ({
  size = 64,
  bg = FERRUM_PALETTE.carbon,
  fg = FERRUM_PALETTE.bone,
  accent = FERRUM_PALETTE.oxide,
  dot = FERRUM_PALETTE.acidLime,
  style,
}) => (
  <svg width={size} height={size} viewBox="0 0 100 100" style={style}>
    <rect x="4" y="4" width="92" height="92" rx="22" fill={bg} />
    {/* Vertical spine of F */}
    <rect x="26" y="23" width="14" height="54" rx="3" fill={fg} />
    {/* Upper crossbar */}
    <rect x="26" y="23" width="48" height="13" rx="3" fill={fg} />
    {/* Middle machined oxide bar */}
    <rect x="26" y="45" width="35" height="12" rx="3" fill={accent} />
    {/* Precision status register dot */}
    <circle cx="70" cy="70" r="6.5" fill={dot} />
  </svg>
);

/**
 * Precision-engineered geometric corner starburst / reticle (industrial, NOT whimsical comic bursts).
 * A 16-tooth machined calibration gear / radial dial arc.
 */
export const MachinedDialGlyph: React.FC<{
  size?: number;
  color?: string;
  accent?: string;
  rotation?: number;
  style?: React.CSSProperties;
}> = ({
  size = 180,
  color = FERRUM_PALETTE.carbon,
  accent = FERRUM_PALETTE.acidLime,
  rotation = 0,
  style,
}) => {
  const teeth = 24;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 200 200"
      style={{transform: `rotate(${rotation}deg)`, ...style}}
    >
      <circle cx="100" cy="100" r="88" fill="none" stroke={color} strokeWidth="1.5" opacity={0.35} />
      <circle
        cx="100"
        cy="100"
        r="64"
        fill="none"
        stroke={color}
        strokeWidth="2.5"
        strokeDasharray="18 10"
        opacity={0.7}
      />
      {Array.from({length: teeth}).map((_, i) => {
        const angle = (i / teeth) * Math.PI * 2;
        const inner = i % 6 === 0 ? 70 : 79;
        const outer = 94;
        const x1 = 100 + Math.cos(angle) * inner;
        const y1 = 100 + Math.sin(angle) * inner;
        const x2 = 100 + Math.cos(angle) * outer;
        const y2 = 100 + Math.sin(angle) * outer;
        return (
          <line
            key={i}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={i === 0 || i === 12 ? accent : color}
            strokeWidth={i % 6 === 0 ? 3.2 : 1.5}
          />
        );
      })}
      <circle cx="100" cy="100" r="14" fill="none" stroke={color} strokeWidth="2.2" />
      <circle cx="100" cy="100" r="4" fill={accent} />
    </svg>
  );
};
