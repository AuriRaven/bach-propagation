"use client"

import { Play, Pause, Square, Undo2, Redo2 } from "lucide-react"
import { Button } from "@/components/ui/button"

type PlaybackState = "stopped" | "playing" | "paused"

// ─── Progress scrubber ────────────────────────────────────────────────────────

function ProgressScrubber({
  position, duration, onSeek, disabled,
}: {
  position: number; duration: number
  onSeek: (beat: number) => void; disabled: boolean
}) {
  const pct = duration > 0 ? Math.min((position / duration) * 100, 100) : 0
  const fmt = (s: number) => {
    const n = Math.round(s)
    return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`
  }

  return (
    <div className="flex items-center gap-2 flex-1 min-w-0 max-w-xs">
      <span className="text-xs text-muted-foreground font-mono w-8 text-right tabular-nums">
        {fmt(position * 0.5)}
      </span>
      <div className="flex-1 relative h-1.5 bg-muted rounded-full overflow-hidden">
        <div className="absolute left-0 top-0 h-full bg-primary rounded-full transition-none"
          style={{ width: `${pct}%` }} />
        <input type="range" min={0} max={Math.max(duration, 1)} step={0.25}
          value={position} disabled={disabled}
          onChange={(e) => onSeek(parseFloat(e.target.value))}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer disabled:cursor-default" />
      </div>
      <span className="text-xs text-muted-foreground font-mono w-8 tabular-nums">
        {fmt(duration * 0.5)}
      </span>
    </div>
  )
}

// ─── Top bar ──────────────────────────────────────────────────────────────────

export interface TopBarProps {
  playbackState:    PlaybackState
  playbackPosition: number
  durationBeats:    number
  isInComposition:  boolean
  hasScore:         boolean
  numMeasures:      number | null | undefined
  aiActive:         boolean
  isGenerating:     boolean
  isThinking:       boolean
  onPlayPause:      () => void
  onStop:           () => void
  onSeek:           (beat: number) => void
}

export function TopBar({
  playbackState, playbackPosition, durationBeats,
  isInComposition, hasScore, numMeasures,
  aiActive, isGenerating, isThinking,
  onPlayPause, onStop, onSeek,
}: TopBarProps) {
  const synthStatus = playbackState === "playing"
    ? "PLAYING"
    : playbackState === "paused"
    ? "PAUSED"
    : "READY"

  return (
    <header className="h-16 shrink-0 flex items-center gap-4 pl-2.5 pr-4 rounded-full bg-card border border-border">
      {/* Brand */}
      <div className="w-[232px] shrink-0 flex items-center gap-3">
        <div className="w-11 h-11 rounded-full overflow-hidden shrink-0"
          style={{ border: "1px solid rgba(167, 139, 250, 0.2)" }}>
          <img src="/logo-motif-ai.png" alt="Bach Propagation Logo"
            className="w-full h-full object-contain"
            style={{ filter: "brightness(1.2) contrast(1.1) drop-shadow(0 0 8px rgba(168, 130, 255, 0.6))" }} />
        </div>
        <div className="min-w-0">
          <h1 className="font-display text-lg font-semibold leading-tight tracking-tight truncate">
            Bach Propagation
          </h1>
          <p className="text-xs text-muted-foreground leading-tight">
            Workbench <span className="font-mono">v2.4</span>
          </p>
        </div>
      </div>

      {/* Transport */}
      <div className="flex items-center gap-2 min-w-0 flex-1 max-w-md">
        <Button size="icon"
          className="size-[42px] rounded-full shrink-0 bg-primary text-primary-foreground hover:bg-primary/90"
          onClick={onPlayPause}
          disabled={!isInComposition || !hasScore}
          title={playbackState === "playing" ? "Pause" : "Play"}>
          {playbackState === "playing"
            ? <Pause className="w-4 h-4" />
            : <Play  className="w-4 h-4" />}
        </Button>
        <Button variant="ghost" size="icon"
          className="size-9 rounded-full shrink-0 text-muted-foreground hover:text-foreground"
          onClick={onStop}
          disabled={!isInComposition || playbackState === "stopped"}
          title="Stop">
          <Square className="w-4 h-4" />
        </Button>

        {isInComposition && hasScore && (
          <ProgressScrubber
            position={playbackPosition}
            duration={durationBeats}
            onSeek={onSeek}
            disabled={playbackState === "stopped" && durationBeats === 0}
          />
        )}

        <div className="w-px h-6 bg-border mx-1 shrink-0" />

        <Button variant="ghost" size="icon" aria-label="Undo"
          className="size-8 rounded-full shrink-0 text-muted-foreground hover:text-foreground">
          <Undo2 className="w-4 h-4" />
        </Button>
        <Button variant="ghost" size="icon" aria-label="Redo"
          className="size-8 rounded-full shrink-0 text-muted-foreground hover:text-foreground">
          <Redo2 className="w-4 h-4" />
        </Button>
      </div>

      <div className="flex-1" />

      {/* Status */}
      <div className="min-w-0 flex items-center gap-2 overflow-hidden whitespace-nowrap font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span className={`w-1.5 h-1.5 rounded-full ${
            playbackState === "playing"
              ? "bg-accent animate-pulse"
              : playbackState === "paused"
              ? "bg-primary"
              : "bg-muted-foreground"
          }`} />
          SYNTH:{" "}
          <span className={playbackState === "playing" ? "text-accent" : undefined}>
            {synthStatus}
          </span>
        </span>
        {numMeasures ? (
          <>
            <span aria-hidden>·</span>
            <span>MEASURES: {numMeasures}</span>
          </>
        ) : null}
        <span aria-hidden>·</span>
        <span>LATENCY: 14MS</span>
        <span aria-hidden>·</span>
        <span className="text-primary">PROPAGATOR V1.0</span>
      </div>

      {/* AI ASSISTED badge — pulses when AI is thinking or generating */}
      <span className={`flex items-center gap-1.5 px-3 py-1 rounded-full border text-xs font-semibold shrink-0 transition-colors ${
        aiActive
          ? "border-accent text-accent bg-accent/10"
          : "border-primary text-primary"
      }`}>
        {aiActive && (
          <span className="w-1.5 h-1.5 rounded-full bg-accent animate-pulse" />
        )}
        {isGenerating
          ? "GENERATING…"
          : isThinking
          ? "AI THINKING…"
          : "AI ASSISTED"}
      </span>
    </header>
  )
}
