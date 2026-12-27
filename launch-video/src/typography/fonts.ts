import '@fontsource/space-grotesk/400.css';
import '@fontsource/space-grotesk/500.css';
import '@fontsource/space-grotesk/600.css';
import '@fontsource/space-grotesk/700.css';
import '@fontsource/manrope/500.css';
import '@fontsource/manrope/600.css';
import '@fontsource/manrope/700.css';
import '@fontsource/manrope/800.css';
import '@fontsource/instrument-serif/400.css';
import '@fontsource/instrument-serif/400-italic.css';
import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/jetbrains-mono/400.css';
import '@fontsource/jetbrains-mono/500.css';
import '@fontsource/jetbrains-mono/600.css';
import '@fontsource/jetbrains-mono/700.css';

export const FONTS = {
  display: "'Space Grotesk', 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif",
  manrope: "'Manrope', 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif",
  serif: "'Instrument Serif', Georgia, 'Times New Roman', serif",
  sans: "'Manrope', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif",
  mono: "'JetBrains Mono', Consolas, monospace",
} as const;
