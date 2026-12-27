import {Easing, interpolate, spring} from 'remotion';

/**
 * FERRUM — Beat-Synchronized Motion Choreography Toolkit
 * Master Grid: 120 BPM @ 60 FPS -> 30 frames/beat, 120 frames/bar, 15 frames/8th-note.
 */

export const FILM_FPS = 60;
export const FILM_BPM = 120;
export const FRAMES_PER_BEAT = 30;
export const FRAMES_PER_BAR = 120;

export const FILM_TIMELINE = {
  totalFrames: 2520, // 42.0s @ 60fps (84 beats = 21 bars)
  scenes: {
    s01Opening: {start: 0, duration: 270}, // 0.0s - 4.5s (9 beats)
    s02Collage: {start: 270, duration: 270}, // 4.5s - 9.0s (9 beats)
    s03Pause: {start: 540, duration: 180}, // 9.0s - 12.0s (6 beats)
    s04OxideSlam: {start: 720, duration: 270}, // 12.0s - 16.5s (9 beats)
    s05Stack3D: {start: 990, duration: 360}, // 16.5s - 22.5s (12 beats)
    s06ProductZoom: {start: 1350, duration: 390}, // 22.5s - 29.0s (13 beats)
    s07Numerals: {start: 1740, duration: 330}, // 29.0s - 34.5s (11 beats)
    s08Finale: {start: 2070, duration: 450}, // 34.5s - 42.0s (15 beats)
  },
} as const;

/** Snappy commercial elastic pop spring */
export function elasticPop(
  frame: number,
  fps: number,
  delay = 0,
  opts?: {damping?: number; stiffness?: number; mass?: number}
): number {
  return spring({
    frame: Math.max(0, frame - delay),
    fps,
    config: {
      damping: opts?.damping ?? 11.5,
      stiffness: opts?.stiffness ?? 210,
      mass: opts?.mass ?? 0.72,
    },
  });
}

/** Crisp zero-bounce architectural snap spring */
export function crispSnap(frame: number, fps: number, delay = 0): number {
  return spring({
    frame: Math.max(0, frame - delay),
    fps,
    config: {
      damping: 20,
      stiffness: 240,
      mass: 0.75,
    },
  });
}

/**
 * Volume-preserving squash-and-stretch entrance.
 * Returns scaleX, scaleY, translateY, opacity for juicy tactile motion.
 */
export function squashStretchPop(
  frame: number,
  fps: number,
  delay = 0,
  travelY = 54,
  squashStrength = 0.14
): {
  scaleX: number;
  scaleY: number;
  translateY: number;
  opacity: number;
  progress: number;
} {
  const local = frame - delay;
  if (local < 0) {
    return {scaleX: 0.82, scaleY: 1.18, translateY: travelY, opacity: 0, progress: 0};
  }
  const p = elasticPop(frame, fps, delay, {damping: 10.5, stiffness: 225, mass: 0.68});
  // Velocity-coupled squash: stretches on fast ascent, squashes gently on landing overshoot
  const velocityProxy = Math.sin(Math.min(1, local / 16) * Math.PI * 1.65) * Math.exp(-local / 11);
  const deform = velocityProxy * squashStrength;
  const scaleX = Math.max(0.75, p * (1 + deform));
  const scaleY = Math.max(0.75, p * (1 - deform * 0.92));
  const translateY = interpolate(p, [0, 1], [travelY, 0]);
  const opacity = interpolate(local, [0, 5], [0, 1], {extrapolateRight: 'clamp'});
  return {scaleX, scaleY, translateY, opacity, progress: p};
}

/**
 * Masked Swiss typography baseline reveal (clips cleanly inside overflow:hidden container).
 */
export function maskedReveal(
  frame: number,
  fps: number,
  delay = 0,
  fromPct = 112
): {transform: string; opacity: number; progress: number} {
  const local = frame - delay;
  const p = spring({
    frame: Math.max(0, local),
    fps,
    config: {damping: 16, stiffness: 200, mass: 0.78},
  });
  const y = interpolate(p, [0, 1], [fromPct, 0]);
  const opacity = interpolate(local, [0, 4], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  return {transform: `translateY(${y}%)`, opacity, progress: p};
}

/**
 * Industrial rubber-stamp / die-cut sticker slap entrance with spring tilt recoil.
 */
export function stickerSlap(
  frame: number,
  fps: number,
  delay: number,
  restDeg = -3.5
): {transform: string; opacity: number} {
  const local = frame - delay;
  if (local < 0) {
    return {transform: `scale(1.55) rotate(${restDeg - 14}deg)`, opacity: 0};
  }
  const p = spring({
    frame: local,
    fps,
    config: {damping: 10, stiffness: 260, mass: 0.65},
  });
  const scale = interpolate(p, [0, 1], [1.42, 1]);
  const rot = interpolate(p, [0, 1], [restDeg - 12, restDeg]);
  const opacity = interpolate(local, [0, 4], [0, 1], {extrapolateRight: 'clamp'});
  return {transform: `scale(${scale}) rotate(${rot}deg)`, opacity};
}

/** Sharp commercial ease-in-out curve for colour-block wipes & shutters */
export function wipeProgress(frame: number, start: number, duration = 22): number {
  return interpolate(frame, [start, start + duration], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.76, 0, 0.24, 1),
  });
}

/** Smooth cubic ease-out progress for SVG strokes & progress bars */
export function easeOutProgress(frame: number, start: number, duration = 24): number {
  return interpolate(frame, [start, start + duration], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });
}

/** Beat-locked rhythmic pulse (1.0 on each 30-frame downbeat, decays smoothly) */
export function beatPulse(frame: number, decay = 7): number {
  const phase = ((frame % FRAMES_PER_BEAT) + FRAMES_PER_BEAT) % FRAMES_PER_BEAT;
  return Math.exp(-phase / decay);
}

/** Deterministic subtle damped camera micro-shake on heavy impacts */
export function impactShake(
  frame: number,
  hitFrame: number,
  amplitude = 7,
  duration = 14
): {x: number; y: number} {
  const dt = frame - hitFrame;
  if (dt < 0 || dt > duration) return {x: 0, y: 0};
  const env = Math.exp(-dt / 4.2);
  return {
    x: Math.sin(dt * 2.9) * amplitude * env,
    y: Math.cos(dt * 3.7) * amplitude * 0.72 * env,
  };
}
