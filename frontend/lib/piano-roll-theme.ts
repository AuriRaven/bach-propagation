/**
 * frontend/lib/piano-roll-theme.ts
 *
 * Color constants for the piano roll canvas (BP-ENG-0003).
 * Canvas drawing cannot read CSS variables, so the values live here.
 */

export const ROLL_COLORS = {
  background:   "#05050D",
  rollSurface:  "#0B0C18",
  blackLane:    "rgba(5, 5, 13, 0.35)",
  measureLine:  "#25273C",
  beatLine:     "#181928",
  primary:      "#AD9CFF",
  accent:       "#C3A5F9",
  ring:         "#8F81D3",
  text:         "#F0ECFA",
  textMuted:    "#8E8AAC",
  whiteKey:     "#05050D",
  blackKey:     "#E6E2F0",
} as const

/** Returns a hex color as an rgba() string with the given alpha. */
export function withAlpha(hex: string, alpha: number): string {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`
}

export const NOTE_COLORS = {
  past:     withAlpha(ROLL_COLORS.primary, 0.28),
  upcoming: withAlpha(ROLL_COLORS.primary, 0.9),
  playing:  ROLL_COLORS.text,
} as const
