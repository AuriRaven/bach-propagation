"use client"

/**
 * frontend/components/views/composition-view.tsx
 *
 * Piano-roll renderer with a measure window, a classic inverted keyboard,
 * real-time note highlighting and measure selection.
 * Progress scrubber lives in the workbench top bar (bach-workbench.tsx).
 *
 * Rendering uses requestAnimationFrame-driven redraw so the playhead
 * stays smooth even at 60fps. Beat tracking uses transport.seconds
 * (monotonic) converted to quarter beats — no BBT string parsing.
 */

import { useEffect, useRef, useCallback, useMemo, useState } from "react"
import { RefreshCw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useAppState, type VexFlowPayload, type VexFlowNote } from "@/lib/app-state"
import { api } from "@/lib/api-client"
import { ROLL_COLORS, NOTE_COLORS, withAlpha } from "@/lib/piano-roll-theme"

// ─── Music helpers ────────────────────────────────────────────────────────────

function pitchToMidi(pitch: string): number {
  const match = pitch.match(/^([A-G])(#{1,2}|b+|-+)?(-?\d+)$/)
  if (!match) return 60
  const [, name, acc = "", octave] = match
  const noteMap: Record<string, number> = { C:0,D:2,E:4,F:5,G:7,A:9,B:11 }
  let semi = noteMap[name] ?? 0
  for (const ch of acc) {
    if (ch === "#") semi++
    else if (ch === "b" || ch === "-") semi--
  }
  return (parseInt(octave) + 1) * 12 + semi
}

function notePitches(note: VexFlowNote): number[] {
  if (note.type === "rest") return []
  if (note.pitches) return note.pitches.map(pitchToMidi)
  if (note.pitch)   return [pitchToMidi(note.pitch)]
  return []
}

function parseBeat(s: string): number {
  if (s.includes("/")) {
    const [n, d] = s.split("/").map(Number)
    return d ? n / d : n
  }
  return parseFloat(s) || 0
}

// ─── Flat note list ───────────────────────────────────────────────────────────

interface FlatNote { midi: number; startBeat: number; endBeat: number }

function buildFlatNotes(payload: VexFlowPayload): FlatNote[] {
  const flat: FlatNote[] = []
  for (const measure of payload.measures) {
    for (const note of measure.notes) {
      if (note.type === "rest") continue
      const startBeat = parseBeat(note.offset)
      const dur       = parseBeat(note.duration)
      const endBeat   = startBeat + Math.max(dur, 0.125)
      for (const midi of notePitches(note)) {
        flat.push({ midi, startBeat, endBeat })
      }
    }
  }
  return flat
}

// ─── Layout constants ─────────────────────────────────────────────────────────

const KEY_W      = 48
const BLACK_W    = 28
const RULER_H    = 28
const MEASURE_PX = 88
const BLACK_PCS  = [1, 3, 6, 8, 10]

// ─── Measure window ───────────────────────────────────────────────────────────

interface Span { start: number; end: number }

function buildSpans(payload: VexFlowPayload): Span[] {
  if (payload.measures.length > 0) {
    return payload.measures.map((m) => ({ start: m.start_beat, end: m.end_beat }))
  }
  const per = Math.max(parseInt(payload.time_signature?.split("/")[0] ?? "4") || 4, 1)
  const count = Math.max(1, Math.ceil(payload.total_beats / per))
  return Array.from({ length: count }, (_, i) => ({ start: i * per, end: (i + 1) * per }))
}

interface Metrics {
  rollW:       number
  windowBeats: number
  totalBeats:  number
  maxStart:    number
  beatW:       number
}

function getMetrics(payload: VexFlowPayload, spans: Span[], width: number): Metrics {
  const lengths = spans.map((s) => s.end - s.start).filter((l) => l > 0).sort((a, b) => a - b)
  const typical = lengths[Math.floor(lengths.length / 2)] ?? 4
  const rollW   = Math.max(width - KEY_W, 1)
  const visible = Math.max(1, Math.floor(rollW / MEASURE_PX))
  const totalBeats  = Math.max(payload.total_beats, 1)
  const windowBeats = Math.min(visible * typical, totalBeats)
  return {
    rollW, windowBeats, totalBeats,
    maxStart: Math.max(0, totalBeats - windowBeats),
    beatW:    rollW / windowBeats,
  }
}

function measureIndexAt(spans: Span[], beat: number): number {
  const i = spans.findIndex((s) => beat >= s.start && beat < s.end)
  if (i >= 0) return i
  return beat < 0 ? 0 : spans.length - 1
}

// ─── Canvas renderer ──────────────────────────────────────────────────────────

interface RenderArgs {
  payload:     VexFlowPayload
  flatNotes:   FlatNote[]
  spans:       Span[]
  metrics:     Metrics
  winStart:    number
  cursorBeat:  number
  selected:    number | null
}

function renderPianoRoll(canvas: HTMLCanvasElement, W: number, H: number, args: RenderArgs) {
  const ctx = canvas.getContext("2d")
  if (!ctx) return
  const { flatNotes, spans, metrics, winStart, cursorBeat, selected } = args
  const { rollW, windowBeats, beatW } = metrics
  const C = ROLL_COLORS

  const midis   = flatNotes.map((n) => n.midi)
  const lowest  = Math.min(...midis)
  const highest = Math.max(...midis)
  const minMidi = Math.max(12,  Math.floor((lowest  - 3) / 12) * 12)
  const maxMidi = Math.min(108, Math.ceil((highest + 3) / 12) * 12)
  const rows    = maxMidi - minMidi + 1

  const rollTop    = RULER_H
  const rollH      = H - RULER_H
  const pitchH     = rollH / rows
  const winEnd     = winStart + windowBeats
  const bx = (beat: number) => KEY_W + (beat - winStart) * beatW
  const py = (midi: number) => rollTop + (maxMidi - midi) * pitchH

  ctx.clearRect(0, 0, W, H)
  ctx.fillStyle = C.background
  ctx.fillRect(0, 0, W, H)
  ctx.fillStyle = C.rollSurface
  ctx.fillRect(KEY_W, rollTop, rollW, rollH)

  // Roll area (clipped)
  ctx.save()
  ctx.beginPath(); ctx.rect(KEY_W, rollTop, rollW, rollH); ctx.clip()

  for (let m = minMidi; m <= maxMidi; m++) {
    if (BLACK_PCS.includes(m % 12)) {
      ctx.fillStyle = C.blackLane
      ctx.fillRect(KEY_W, py(m), rollW, pitchH)
    }
  }

  // Beat lines
  ctx.strokeStyle = C.beatLine; ctx.lineWidth = 1
  for (let b = Math.floor(winStart); b <= winEnd; b++) {
    const x = Math.round(bx(b)) + 0.5
    ctx.beginPath(); ctx.moveTo(x, rollTop); ctx.lineTo(x, H); ctx.stroke()
  }
  // Measure lines
  ctx.strokeStyle = C.measureLine
  for (const span of spans) {
    if (span.end < winStart || span.start > winEnd) continue
    const x = Math.round(bx(span.start)) + 0.5
    ctx.beginPath(); ctx.moveTo(x, rollTop); ctx.lineTo(x, H); ctx.stroke()
  }

  // Notes
  const N_PAD = 1.5, MIN_W = 3
  for (const note of flatNotes) {
    if (note.midi < minMidi || note.midi > maxMidi) continue
    if (note.endBeat < winStart || note.startBeat > winEnd) continue
    const x = bx(note.startBeat)
    const y = py(note.midi) + N_PAD
    const w = Math.max(MIN_W, (note.endBeat - note.startBeat) * beatW - N_PAD * 2)
    const h = Math.max(3, pitchH - N_PAD * 2)
    const isActive = cursorBeat >= note.startBeat && cursorBeat < note.endBeat
    const isPast   = cursorBeat >= note.endBeat

    ctx.beginPath(); ctx.roundRect(x, y, w, h, h / 2)
    if (isActive) {
      ctx.shadowColor = C.accent; ctx.shadowBlur = 10
      ctx.fillStyle   = NOTE_COLORS.playing
      ctx.fill()
      ctx.shadowBlur = 0
    } else {
      ctx.fillStyle = isPast ? NOTE_COLORS.past : NOTE_COLORS.upcoming
      ctx.fill()
    }
  }

  // Selected measure frame
  const selSpan = selected !== null ? spans[selected - 1] : undefined
  if (selSpan) {
    ctx.beginPath()
    ctx.roundRect(bx(selSpan.start) + 1, rollTop + 1, (selSpan.end - selSpan.start) * beatW - 2, rollH - 2, 14)
    ctx.fillStyle = withAlpha(C.primary, 0.06); ctx.fill()
    ctx.strokeStyle = withAlpha(C.accent, 0.5); ctx.lineWidth = 1; ctx.stroke()
  }

  // Playhead line
  const headX = bx(cursorBeat)
  const headVisible = headX >= KEY_W && headX <= KEY_W + rollW
  if (headVisible) {
    ctx.shadowColor = C.accent; ctx.shadowBlur = 8
    ctx.strokeStyle = C.text; ctx.lineWidth = 2
    ctx.beginPath(); ctx.moveTo(headX, rollTop); ctx.lineTo(headX, H); ctx.stroke()
    ctx.shadowBlur = 0
  }
  ctx.restore()

  // Ruler
  ctx.font = "10px var(--font-geist-mono), monospace"
  ctx.textBaseline = "middle"; ctx.textAlign = "left"
  ctx.save()
  ctx.beginPath(); ctx.rect(KEY_W, 0, rollW, RULER_H); ctx.clip()
  spans.forEach((span, i) => {
    if (span.end < winStart || span.start > winEnd) return
    const x = bx(span.start)
    ctx.fillStyle = C.ring
    ctx.beginPath(); ctx.arc(x + 8, RULER_H / 2, 1.5, 0, Math.PI * 2); ctx.fill()
    ctx.fillStyle = C.textMuted
    ctx.fillText(String(i + 1), x + 14, RULER_H / 2 + 0.5)
  })
  if (selSpan && selected !== null) {
    const label = `m. ${selected}`
    const pw = ctx.measureText(label).width + 20
    const cx = (bx(selSpan.start) + bx(selSpan.end)) / 2
    ctx.beginPath(); ctx.roundRect(cx - pw / 2, 5, pw, RULER_H - 10, (RULER_H - 10) / 2)
    ctx.fillStyle = C.background; ctx.fill()
    ctx.strokeStyle = withAlpha(C.accent, 0.5); ctx.lineWidth = 1; ctx.stroke()
    ctx.fillStyle = C.text; ctx.textAlign = "center"
    ctx.fillText(label, cx, RULER_H / 2 + 0.5)
  }
  if (headVisible) {
    ctx.shadowColor = C.accent; ctx.shadowBlur = 8
    ctx.fillStyle = C.text
    ctx.beginPath()
    ctx.moveTo(headX, RULER_H - 11); ctx.lineTo(headX + 4, RULER_H - 7)
    ctx.lineTo(headX, RULER_H - 3);  ctx.lineTo(headX - 4, RULER_H - 7)
    ctx.closePath(); ctx.fill()
    ctx.shadowBlur = 0
  }
  ctx.restore()

  // Keyboard
  ctx.save()
  ctx.beginPath(); ctx.rect(0, rollTop, KEY_W, rollH); ctx.clip()
  ctx.fillStyle = C.whiteKey
  ctx.fillRect(0, rollTop, KEY_W, rollH)

  const sounding = new Set(
    flatNotes.filter((n) => cursorBeat >= n.startBeat && cursorBeat < n.endBeat).map((n) => n.midi)
  )

  // Contour lines
  ctx.lineWidth = 1
  ctx.strokeStyle = withAlpha(C.ring, 0.7)
  for (let m = minMidi; m <= maxMidi; m++) {
    const pc = m % 12
    let y: number | null = null
    if (pc === 0) y = py(m)                       // B/C boundary
    else if (pc === 5) y = py(m) + pitchH         // E/F boundary
    if (y !== null) {
      ctx.beginPath(); ctx.moveTo(0, Math.round(y) + 0.5); ctx.lineTo(KEY_W, Math.round(y) + 0.5); ctx.stroke()
    }
    if (BLACK_PCS.includes(pc)) {
      const mid = Math.round(py(m) + pitchH / 2) + 0.5
      ctx.beginPath(); ctx.moveTo(BLACK_W, mid); ctx.lineTo(KEY_W, mid); ctx.stroke()
    }
  }

  // Black keys and sounding keys
  for (let m = minMidi; m <= maxMidi; m++) {
    const isBlack = BLACK_PCS.includes(m % 12)
    const on = sounding.has(m)
    const y = py(m)
    if (isBlack) {
      ctx.beginPath(); ctx.roundRect(0.5, y + 0.5, BLACK_W - 1, Math.max(pitchH - 1, 1), 2)
      if (on) { ctx.shadowColor = C.accent; ctx.shadowBlur = 8 }
      ctx.fillStyle = on ? C.accent : C.blackKey
      ctx.fill()
      ctx.shadowBlur = 0
      ctx.strokeStyle = C.ring; ctx.lineWidth = 1; ctx.stroke()
    } else if (on) {
      ctx.shadowColor = C.text; ctx.shadowBlur = 8
      ctx.fillStyle = C.text
      ctx.fillRect(0, y, KEY_W, pitchH)
      ctx.shadowBlur = 0
    }
  }

  // Octave labels
  ctx.font = "9px var(--font-geist-mono), monospace"; ctx.textAlign = "right"
  for (let m = minMidi; m <= maxMidi; m++) {
    if (m % 12 !== 0) continue
    ctx.fillStyle = sounding.has(m) ? C.background : C.accent
    ctx.fillText(`C${Math.floor(m / 12) - 1}`, KEY_W - 4, py(m) + pitchH / 2 + 0.5)
  }

  ctx.strokeStyle = withAlpha(C.ring, 0.75); ctx.lineWidth = 1
  ctx.beginPath(); ctx.moveTo(KEY_W - 0.5, rollTop); ctx.lineTo(KEY_W - 0.5, H); ctx.stroke()
  ctx.restore()
}

// ─── Empty state ──────────────────────────────────────────────────────────────

function EmptyScore() {
  return (
    <div className="flex flex-col items-center justify-center h-full gap-6 text-muted-foreground">
      <svg className="w-72 h-28 opacity-20" viewBox="0 0 288 100">
        {[18,32,46,60,74].map((y) => (
          <line key={y} x1="48" y1={y} x2="268" y2={y} stroke="currentColor" strokeWidth="1" />
        ))}
        <text x="12" y="62" fontSize="52" fontFamily="serif" fill="currentColor">𝄞</text>
        {[[80,55],[100,42],[120,48],[140,38],[160,52],[180,44],[200,50],[220,40],[240,46],[260,54]].map(([x,y],i) => (
          <circle key={i} cx={x} cy={y} r="4" fill="currentColor" opacity={0.2 + i * 0.07} />
        ))}
      </svg>
      <p className="text-sm font-prose italic text-center max-w-xs leading-relaxed">
        Select a piece from the <strong>Library</strong> and click{" "}
        <strong>Load into Workbench</strong>
      </p>
    </div>
  )
}

// ─── Legend ───────────────────────────────────────────────────────────────────

function Legend() {
  const items = [
    { label: "Past",     color: NOTE_COLORS.past },
    { label: "Upcoming", color: NOTE_COLORS.upcoming },
    { label: "Playing",  color: NOTE_COLORS.playing },
  ]
  return (
    <div className="flex items-center justify-end gap-5 select-none font-chrome text-[11px]"
      style={{ color: ROLL_COLORS.textMuted }}>
      {items.map(({ label, color }) => (
        <span key={label} className="flex items-center gap-2">
          <span className="inline-block w-[14px] h-[6px] rounded-full" style={{ background: color }} />
          {label}
        </span>
      ))}
    </div>
  )
}

// ─── Scroll bar ───────────────────────────────────────────────────────────────

function RollScrollBar({
  totalMeasures, totalBeats, windowBeats, winStart, onChange,
}: {
  totalMeasures: number; totalBeats: number; windowBeats: number
  winStart: number; onChange: (start: number) => void
}) {
  const trackRef = useRef<HTMLDivElement>(null)
  const grabRef  = useRef(0)

  const thumbFrac = Math.min(1, windowBeats / totalBeats)
  const leftFrac  = winStart / totalBeats

  const moveTo = (clientX: number) => {
    const track = trackRef.current
    if (!track) return
    const rect = track.getBoundingClientRect()
    const frac = (clientX - rect.left - grabRef.current) / rect.width
    onChange(frac * totalBeats)
  }

  const handleDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const track = trackRef.current
    if (!track) return
    const rect  = track.getBoundingClientRect()
    const thumbL = rect.left + leftFrac * rect.width
    const thumbW = thumbFrac * rect.width
    const onThumb = e.clientX >= thumbL && e.clientX <= thumbL + thumbW
    grabRef.current = onThumb ? e.clientX - thumbL : thumbW / 2
    e.currentTarget.setPointerCapture(e.pointerId)
    moveTo(e.clientX)
  }

  const handleMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) moveTo(e.clientX)
  }

  return (
    <div className="flex items-center gap-3 font-mono text-[10px]"
      style={{ color: ROLL_COLORS.textMuted }}>
      <span>1</span>
      <div ref={trackRef}
        className="relative flex-1 h-[6px] rounded-full cursor-pointer touch-none"
        style={{ background: ROLL_COLORS.beatLine }}
        onPointerDown={handleDown} onPointerMove={handleMove}>
        <div className="absolute top-0 h-full rounded-full"
          style={{
            left: `${leftFrac * 100}%`, width: `${thumbFrac * 100}%`,
            background: ROLL_COLORS.primary,
          }} />
      </div>
      <span>{totalMeasures}</span>
    </div>
  )
}

// ─── Main component ───────────────────────────────────────────────────────────

export function CompositionView() {
  const {
    activeScore, notationData, playbackPosition, setNotationData,
    selectedMeasure, setSelectedMeasure,
  } = useAppState()
  const canvasRef    = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const flatRef      = useRef<FlatNote[]>([])
  const [refreshing, setRefreshing] = useState(false)
  const [viewW,      setViewW]      = useState(0)
  const [winStart,   setWinStart]   = useState(0)

  const spans = useMemo(() => (notationData ? buildSpans(notationData) : []), [notationData])
  const metrics = useMemo(
    () => (notationData && viewW > 0 ? getMetrics(notationData, spans, viewW) : null),
    [notationData, spans, viewW],
  )

  const clampStart = useCallback(
    (v: number) => (metrics ? Math.min(Math.max(0, v), metrics.maxStart) : 0),
    [metrics],
  )

  const latest = useRef({ winStart, metrics, spans, selectedMeasure, playbackPosition })
  latest.current = { winStart, metrics, spans, selectedMeasure, playbackPosition }

  const handleRefresh = useCallback(async () => {
    if (!activeScore) return
    setRefreshing(true)
    setNotationData(null)
    try {
      const notation = await api.corpus.notation(activeScore.id, true)
      setNotationData(notation)
    } catch (err) {
      console.error("[CompositionView] refresh failed:", err)
    } finally {
      setRefreshing(false)
    }
  }, [activeScore, setNotationData])

  useEffect(() => {
    flatRef.current = notationData ? buildFlatNotes(notationData) : []
    setWinStart(0)
  }, [notationData])

  // Follow the playhead: jump a page when it passes 85% of the window
  useEffect(() => {
    const { metrics: m, spans: sp, winStart: ws } = latest.current
    if (!m) return
    const outside = playbackPosition < ws || playbackPosition - ws > 0.85 * m.windowBeats
    if (!outside) return
    const pageStart = sp[measureIndexAt(sp, playbackPosition)]?.start ?? playbackPosition
    setWinStart(Math.min(Math.max(0, pageStart), m.maxStart))
  }, [playbackPosition])

  const redraw = useCallback(() => {
    const canvas    = canvasRef.current
    const container = containerRef.current
    if (!canvas || !container || !notationData) return

    const rect = container.getBoundingClientRect()
    if (rect.width < 10 || rect.height < 10) {
      requestAnimationFrame(redraw)
      return
    }

    const w = Math.floor(rect.width)
    const h = Math.floor(rect.height)
    const dpr = window.devicePixelRatio || 1
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr; canvas.height = h * dpr
    }
    const ctx = canvas.getContext("2d")
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    if (flatRef.current.length === 0 || !metrics) {
      ctx.fillStyle = ROLL_COLORS.background; ctx.fillRect(0, 0, w, h)
      ctx.fillStyle = ROLL_COLORS.textMuted; ctx.font = "14px serif"
      ctx.textAlign = "center"
      ctx.fillText("No note data available for this file", w / 2, h / 2 - 10)
      ctx.font = "11px monospace"
      ctx.fillText("Try clicking 'Refresh score' below", w / 2, h / 2 + 14)
      return
    }

    renderPianoRoll(canvas, w, h, {
      payload: notationData, flatNotes: flatRef.current, spans, metrics,
      winStart: clampStart(winStart), cursorBeat: playbackPosition, selected: selectedMeasure,
    })
  }, [notationData, spans, metrics, clampStart, winStart, playbackPosition, selectedMeasure])

  useEffect(() => { redraw() }, [redraw])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      setViewW(Math.floor(el.getBoundingClientRect().width))
      redraw()
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [redraw, notationData])

  // Wheel / trackpad horizontal scroll (non-passive so the page does not scroll)
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const onWheel = (e: WheelEvent) => {
      const { metrics: m, winStart: ws } = latest.current
      if (!m) return
      const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY
      e.preventDefault()
      setWinStart(Math.min(Math.max(0, ws + delta / m.beatW), m.maxStart))
    }
    canvas.addEventListener("wheel", onWheel, { passive: false })
    return () => canvas.removeEventListener("wheel", onWheel)
  }, [notationData])

  const ensureVisible = useCallback((index: number) => {
    const { metrics: m, spans: sp, winStart: ws } = latest.current
    const span = sp[index]
    if (!m || !span) return
    let next = ws
    if (span.start < ws) next = span.start
    else if (span.end > ws + m.windowBeats) next = span.end - m.windowBeats
    setWinStart(Math.min(Math.max(0, next), m.maxStart))
  }, [])

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { metrics: m, spans: sp, winStart: ws, selectedMeasure: sel } = latest.current
    if (!m) return
    const x = e.nativeEvent.offsetX
    if (x < KEY_W) return
    const beat = ws + (x - KEY_W) / m.beatW
    const measure = measureIndexAt(sp, beat) + 1
    setSelectedMeasure(sel === measure ? null : measure)
  }

  const handleCanvasKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    const { spans: sp, selectedMeasure: sel, playbackPosition: pos } = latest.current
    if (e.key === "Escape") {
      setSelectedMeasure(null)
    } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault()
      const base = sel ?? measureIndexAt(sp, pos) + 1
      const step = sel === null ? 0 : e.key === "ArrowRight" ? 1 : -1
      const next = Math.min(Math.max(1, base + step), sp.length)
      setSelectedMeasure(next)
      ensureVisible(next - 1)
    }
  }

  if (!notationData) {
    return (
      <div className="min-h-full flex flex-col">
        <div className="flex-1"><EmptyScore /></div>
        <div className="flex justify-between text-sm text-muted-foreground mt-8">
          <span>Bach Propagation Engine <span className="font-mono">v2.0</span></span>
          <span>Sheet No. <span className="font-mono">1</span></span>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-full flex flex-col gap-3">
      <Legend />

      <div ref={containerRef}
        className="relative flex-1 rounded-card overflow-hidden"
        style={{
          minHeight: 340, background: ROLL_COLORS.background,
          border: `1px solid ${ROLL_COLORS.measureLine}`,
        }}>
        <canvas ref={canvasRef}
          className="absolute inset-0 block w-full h-full"
          tabIndex={0}
          aria-label="Piano roll. Use arrow keys to select a measure."
          onClick={handleCanvasClick}
          onKeyDown={handleCanvasKeyDown} />
      </div>

      {metrics && (
        <RollScrollBar
          totalMeasures={spans.length}
          totalBeats={metrics.totalBeats}
          windowBeats={metrics.windowBeats}
          winStart={clampStart(winStart)}
          onChange={(v) => setWinStart(clampStart(v))}
        />
      )}

      <div className="flex justify-between items-center text-sm text-muted-foreground">
        <span>Bach Propagation Engine <span className="font-mono">v2.0</span></span>
        <div className="flex items-center gap-3">
          <span>
            {notationData.measures.length > 0
              ? <><span className="font-mono">{notationData.measures.length}</span> measures · {notationData.key_signature}</>
              : notationData.key_signature}
          </span>
          {activeScore && (
            <Button variant="ghost" size="sm"
              className="h-7 px-2 text-xs text-muted-foreground hover:text-primary"
              onClick={handleRefresh} disabled={refreshing}
              title="Force re-parse notation from MIDI">
              <RefreshCw className={`w-3 h-3 mr-1 ${refreshing ? "animate-spin" : ""}`} />
              {refreshing ? "Re-parsing…" : "Refresh score"}
            </Button>
          )}
        </div>
      </div>
    </div>
  )
}
