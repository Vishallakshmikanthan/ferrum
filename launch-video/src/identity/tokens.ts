/**
 * FERRUM — Original Visual Identity Design System
 *
 * Contemporary Swiss Editorial × Industrial Hardware Design × Neo-Brutalist Accents.
 * Strict 5-color palette: Bone White, Oxide Orange, Carbon Black, Titanium Grey, Acid Lime.
 * Zero lavender, pastel purple, candy pink, neon cyan, or dark-HUD gradients.
 */

export const FERRUM_PALETTE = {
  /** Primary light surface — warm architectural bone paper */
  bone: '#EDEAE2',
  /** Slightly deeper bone for recessed print margins & card edges */
  boneDeep: '#E2DED3',
  /** Crisp paper highlight for elevated tactile plaques on Bone */
  boneBright: '#F6F4EE',
  /** Signature FERRUM brand colour — anodized rust oxide */
  oxide: '#C34B27',
  /** Deep oxide ink for tactile edge bevels & micro shadow */
  oxideDeep: '#963418',
  /** Primary dark surface & primary ink — matte carbon black */
  carbon: '#20211F',
  /** Elevated matte carbon for physical hardware bodies */
  carbonSoft: '#2C2E2B',
  /** Technical objects, secondary surfaces & dimensional graphics */
  titanium: '#A8ADA3',
  /** Lighter machined aluminium highlight derived from Titanium Grey */
  titaniumLight: '#C8CCC4',
  /** Darker anodized titanium hairline & structural stroke */
  titaniumDark: '#6E736A',
  /** Sparingly used highlight — performance indicators, active toggles, emphasis */
  acidLime: '#D6E84B',
} as const;

export const FERRUM_SHADOWS = {
  /** Crisp Swiss neo-brutalist offset card shadow on light ground */
  plaqueLight: '0 24px 48px rgba(32, 33, 31, 0.14), 0 4px 10px rgba(32, 33, 31, 0.08)',
  /** Elevated foreground zoom card shadow over dimmed UI */
  zoomCard: '0 36px 80px rgba(15, 16, 14, 0.42), 0 10px 24px rgba(15, 16, 14, 0.24)',
  /** Subtle die-cut paper sticker shadow */
  sticker: '0 8px 18px rgba(32, 33, 31, 0.18), 0 2px 4px rgba(32, 33, 31, 0.12)',
  /** Hard industrial offset block shadow (neo-brutalist graphic accent) */
  brutalCarbon: '8px 8px 0px #20211F',
  brutalOxide: '8px 8px 0px #C34B27',
  brutalLime: '7px 7px 0px #D6E84B',
} as const;

export const FERRUM_GRID = {
  width: 1920,
  height: 1080,
  marginX: 88,
  marginY: 64,
  fps: 60,
  bpm: 124,
} as const;
