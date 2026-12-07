"use client"

import { useState, useRef, useEffect, useCallback } from "react"
import {
  Library, FilePlus, BarChart3, Settings,
  RefreshCw, Sparkles, Loader2,
  Send, Trash2,
} from "lucide-react"
import { Slider }  from "@/components/ui/slider"
import { Button }  from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from "@/components/ui/select"

import { CompositionView } from "@/components/views/composition-view"
import { AnalysisView }    from "@/components/views/analysis-view"
import { LibraryView }     from "@/components/views/library-view"
import { SettingsView }    from "@/components/views/settings-view"
import { ChatMessage }     from "@/components/chat-message"
import { TopBar }          from "@/components/workbench/top-bar"
import { Dock }            from "@/components/workbench/dock"
import { StageHeader }     from "@/components/workbench/stage-header"
import { InspectorPanel, type PanelTab } from "@/components/workbench/inspector-panel"

import { useAppState, type VexFlowPayload, type CorpusFile } from "@/lib/app-state"
import { useMidiPlayer } from "@/hooks/use-midi-player"
import { useAiChat, type UseAiChatReturn } from "@/hooks/use-ai-chat"
import { useGeneration } from "@/hooks/use-generation"
import { api, type GenerationResponse } from "@/lib/api-client"

type ViewType    = "Library" | "New Composition" | "Analysis" | "Settings"

// ─── Slider → API mappers ─────────────────────────────────────────────────────

/** Complexity slider (0–100) → n_tokens (16–512) */
function complexityToTokens(v: number): number {
  return Math.round(16 + (v / 100) * (512 - 16))
}

/** Ornamentation slider (0–100) → temperature (0.1–2.0) */
function ornamentationToTemp(v: number): number {
  return Math.round((0.1 + (v / 100) * (2.0 - 0.1)) * 100) / 100
}

/** Counterpoint slider (0–100) → top_k (1–50) */
function counterpointToTopK(v: number): number {
  return Math.round(1 + (v / 100) * (50 - 1))
}

/** All 12 pitch classes for key root selection */
const PITCH_CLASSES = [
  "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B",
] as const

// ─── Loading overlay ──────────────────────────────────────────────────────────

function WorkbenchLoadingOverlay() {
  return (
    <div className="fixed inset-0 z-50 bg-background/80 backdrop-blur-sm flex items-center justify-center">
      <div className="flex flex-col items-center gap-3">
        <Loader2 className="h-8 w-8 animate-spin text-primary" />
        <p className="text-sm text-muted-foreground tracking-widest uppercase">
          Loading Score…
        </p>
      </div>
    </div>
  )
}

// ─── Copilot panel ────────────────────────────────────────────────────────────

function CopilotPanel({ chat, onPlayVersion, onRevert }: {
  chat: UseAiChatReturn
  onPlayVersion?: () => void
  onRevert?: () => void
}) {
  const { messages, isThinking, send, clear } = chat
  const [input,   setInput]   = useState("")
  const scrollRef = useRef<HTMLDivElement>(null)

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [messages])

  const handleSend = async () => {
    const text = input.trim()
    if (!text || isThinking) return
    setInput("")
    await send(text)
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault()
      void handleSend()
    }
  }

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Messages */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto py-2 pr-1 space-y-1">
        {messages.map((msg) => (
          <ChatMessage key={msg.id} msg={msg}
            onPlayVersion={onPlayVersion}
            onRevert={onRevert}
          />
        ))}

        {/* Thinking indicator */}
        {isThinking && (
          <div className="flex justify-start mb-3">
            <div className="bg-card border border-border/60 rounded-2xl rounded-tl-sm px-4 py-3">
              <div className="flex items-center gap-1.5">
                {[0, 150, 300].map((delay) => (
                  <span key={delay}
                    className="w-1.5 h-1.5 rounded-full bg-primary animate-bounce"
                    style={{ animationDelay: `${delay}ms` }} />
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Input area */}
      <div className="pt-3 border-t border-border shrink-0">
        <div className="relative">
          <Textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about the corpus, request analysis, or search for a piece…"
            className="resize-none pr-10 text-sm bg-card border-border min-h-[72px] max-h-32"
            disabled={isThinking}
          />
          <Button
            size="icon"
            variant="ghost"
            className="absolute bottom-2 right-2 h-7 w-7 text-primary hover:bg-primary/10"
            onClick={() => void handleSend()}
            disabled={isThinking || !input.trim()}
          >
            <Send className="w-3.5 h-3.5" />
          </Button>
        </div>
        <div className="flex items-center justify-between mt-2">
          <p className="text-[10px] text-muted-foreground/50">
            Enter to send · Shift+Enter for new line
          </p>
          <Button variant="ghost" size="sm"
            className="h-6 text-[10px] text-muted-foreground/50 hover:text-muted-foreground px-1"
            onClick={clear}>
            <Trash2 className="w-2.5 h-2.5 mr-1" />
            Clear
          </Button>
        </div>
      </div>
    </div>
  )
}

// ─── Controls panel ───────────────────────────────────────────────────────────

interface ControlsPanelProps {
  activeScore:    CorpusFile | null
  // Key controls (split into root + mode)
  keyRoot:        string;       onKeyRootChange:      (v: string) => void
  keyMode:        "major" | "minor"; onKeyModeChange: (v: "major" | "minor") => void
  // Controlled slider state
  complexity:     number[];     onComplexityChange:   (v: number[]) => void
  counterpoint:   number[];     onCounterpointChange: (v: number[]) => void
  ornamentation:  number[];     onOrnamentationChange:(v: number[]) => void
  // Generation
  isGenerating:   boolean
  lastResult:     GenerationResponse | null
  genError:       string | null
  onRegenerate:   () => void
}

function ControlsPanel({
  activeScore,
  keyRoot, onKeyRootChange,
  keyMode, onKeyModeChange,
  complexity, onComplexityChange,
  counterpoint, onCounterpointChange,
  ornamentation, onOrnamentationChange,
  isGenerating, lastResult, genError,
  onRegenerate,
}: ControlsPanelProps) {
  return (
    <div className="flex flex-col flex-1 min-h-0 overflow-y-auto">
      {/* Key Root & Mode */}
      <div className="grid grid-cols-2 gap-4 mb-6">
        <div>
          <label className="text-xs text-muted-foreground uppercase tracking-wider mb-2 block">Key</label>
          <Select value={keyRoot} onValueChange={onKeyRootChange}>
            <SelectTrigger className="bg-card border-border"><SelectValue /></SelectTrigger>
            <SelectContent>
              {PITCH_CLASSES.map((pc) => (
                <SelectItem key={pc} value={pc}>{pc}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div>
          <label className="text-xs text-muted-foreground uppercase tracking-wider mb-2 block">Mode</label>
          <Select value={keyMode} onValueChange={(v) => onKeyModeChange(v as "major" | "minor")}>
            <SelectTrigger className="bg-card border-border"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="major">Major</SelectItem>
              <SelectItem value="minor">Minor</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>

      {/* Sliders */}
      <div className="space-y-6 mb-6">
        {([
          { label: "Complexity",           value: complexity,    set: onComplexityChange,    hint: `${complexityToTokens(complexity[0])} tokens` },
          { label: "Counterpoint Density", value: counterpoint,  set: onCounterpointChange,  hint: `top-k ${counterpointToTopK(counterpoint[0])}` },
          { label: "Ornamentation",        value: ornamentation, set: onOrnamentationChange, hint: `temp ${ornamentationToTemp(ornamentation[0])}` },
        ] as const).map(({ label, value, set, hint }) => (
          <div key={label}>
            <div className="flex justify-between items-center mb-3">
              <label className="text-sm font-medium">{label}</label>
              <div className="flex items-center gap-2">
                <span className="text-[10px] text-muted-foreground font-mono">{hint}</span>
                <span className="text-sm text-primary font-semibold font-mono">{value[0]}%</span>
              </div>
            </div>
            <Slider value={value as number[]} onValueChange={set} max={100} step={1}
              className="[&_[role=slider]]:bg-primary [&_[role=slider]]:border-primary" />
          </div>
        ))}
      </div>

      {/* Generation result card */}
      {lastResult && (
        <div className="bg-card rounded-lg p-4 border border-accent/40 mb-6">
          <div className="flex items-center gap-2 mb-3">
            <Sparkles className="w-4 h-4 text-accent" />
            <span className="font-display text-sm font-semibold text-accent uppercase tracking-wider">
              Generation Result
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 text-sm">
            <div>
              <span className="text-muted-foreground">Tonal score</span>
              <p className="font-semibold font-mono text-foreground">{lastResult.tonal_score.toFixed(2)}</p>
            </div>
            <div>
              <span className="text-muted-foreground">Grammar</span>
              <p className={`font-semibold ${lastResult.is_valid ? "text-green-400" : "text-amber-400"}`}>
                {lastResult.is_valid ? "Valid" : "Has violations"}
              </p>
            </div>
            <div>
              <span className="text-muted-foreground">Forbidden rate</span>
              <p className="font-semibold font-mono text-foreground">{lastResult.forbidden_rate.toFixed(4)}</p>
            </div>
            <div>
              <span className="text-muted-foreground">Time</span>
              <p className="font-semibold font-mono text-foreground">{(lastResult.generation_time_ms / 1000).toFixed(1)}s</p>
            </div>
          </div>
        </div>
      )}

      {/* Error card */}
      {genError && (
        <div className="bg-destructive/10 rounded-lg p-4 border border-destructive/30 mb-6">
          <p className="text-sm text-destructive">{genError}</p>
        </div>
      )}

      {/* Propagator Insight */}
      <div className="bg-card rounded-lg p-4 border border-border mb-6">
        <div className="flex items-center gap-2 mb-3">
          <Sparkles className="w-4 h-4 text-accent" />
          <span className="font-display text-sm font-semibold text-accent uppercase tracking-wider">
            Propagator Insight
          </span>
        </div>
        <p className="font-prose text-sm text-muted-foreground leading-relaxed mb-4">
          {activeScore
            ? `Analysing ${activeScore.key_signature ?? "key"} — ${activeScore.num_measures ?? "?"} measures loaded.`
            : "Load a piece from the Library to see contextual insights."
          }
        </p>
        <Button variant="outline" className="w-full border-primary/50 text-primary hover:bg-primary/10">
          Apply Suggestion
        </Button>
      </div>

      <div className="flex-1" />

      {/* Regenerate */}
      <Button
        className="w-full bg-primary hover:bg-primary/90 text-primary-foreground py-6 text-base font-semibold"
        onClick={onRegenerate}
        disabled={isGenerating}
      >
        {isGenerating ? (
          <>
            <Loader2 className="w-5 h-5 mr-2 animate-spin" />
            Generating…
          </>
        ) : (
          <>
            <RefreshCw className="w-5 h-5 mr-2" />
            Regenerate Phrases
          </>
        )}
      </Button>
    </div>
  )
}

// ─── Main component ───────────────────────────────────────────────────────────

export default function BachWorkbench() {
  const [panelTab, setPanelTab] = useState<PanelTab>("copilot")

  // ── Lifted control state ────────────────────────────────────────────────────
  const [keyRoot,       setKeyRoot]       = useState("D")
  const [keyMode,       setKeyMode]       = useState<"major" | "minor">("minor")
  const [complexity,    setComplexity]    = useState([75])
  const [counterpoint,  setCounterpoint]  = useState([60])
  const [ornamentation, setOrnamentation] = useState([42])

  const {
    activeNav, setActiveNav,
    activeScore, setActiveScore,
    notationData,
    playbackState, playbackPosition,
    isLoadingWorkbench,
    setNotationData,
  } = useAppState()

  const { play, pause, stop, seekTo, loadFromNotation, durationBeats } = useMidiPlayer()
  const chat = useAiChat()
  const { isThinking } = chat

  // ── Revert state — saved before generation loads new notation ──────────────
  const prevNotationRef   = useRef<VexFlowPayload | null>(null)
  const prevActiveScoreRef = useRef<CorpusFile | null>(null)
  const hasGeneratedRef    = useRef(false)

  // ── Generation hook with Copilot message on complete ────────────────────────
  const keyRootRef = useRef(keyRoot)
  keyRootRef.current = keyRoot
  const keyModeRef = useRef(keyMode)
  keyModeRef.current = keyMode

  const gen = useGeneration({
    onComplete: (result: GenerationResponse) => {
      // Switch to Copilot tab so the user sees the result message
      setPanelTab("copilot")

      const mode      = keyModeRef.current
      const root      = keyRootRef.current
      const topChords = result.rn_sequence.slice(0, 5).join(" → ")
      const grammar   = result.is_valid ? "Valid" : "Has violations"
      const content =
        `**Generation complete** — ${result.chord_tokens.length} chord events in ${root} ${mode}.\n\n` +
        `**Tonal score:** ${result.tonal_score.toFixed(2)} · **Grammar:** ${grammar}\n` +
        `**Forbidden rate:** ${result.forbidden_rate.toFixed(4)} · **Time:** ${(result.generation_time_ms / 1000).toFixed(1)}s\n\n` +
        `**Top chords:** ${topChords}`

      // Inject directly as an assistant message — no AI round-trip
      chat.appendMessage(content, "assistant", {
        label: `Generated ${result.chord_tokens.length} chords`,
        type:  "generation",
      })

      // Parse MusicXML → VexFlowPayload and load into piano roll
      if (result.musicxml_b64) {
        // Save current state for Revert — only on first generation
        if (!hasGeneratedRef.current) {
          prevNotationRef.current    = notationData ?? null
          prevActiveScoreRef.current = activeScore ?? null
        }

        api.notation.parse(result.musicxml_b64)
          .then((notation) => {
            hasGeneratedRef.current = true
            setNotationData(notation)
            setActiveNav("New Composition")
            chat.appendMessage(
              `_Score loaded into the piano roll — ${notation.measures.length} measures, ${notation.key_signature}, ${notation.time_signature}._`,
              "assistant",
            )
          })
          .catch((err) => {
            console.warn("[BachWorkbench] Notation parse failed:", err)
            chat.appendMessage(
              "_Could not parse the generated score for the piano roll. The generation data is still available in the Controls panel._",
              "assistant",
            )
          })
      }
    },
  })

  const handleRegenerate = useCallback(() => {
    void gen.generate({
      key_root:    keyRoot,
      key_mode:    keyMode,
      n_tokens:    complexityToTokens(complexity[0]),
      temperature: ornamentationToTemp(ornamentation[0]),
      top_k:       counterpointToTopK(counterpoint[0]),
      prompt_bwv:  activeScore?.bwv ?? null,
    })
  }, [gen, keyRoot, keyMode, complexity, ornamentation, counterpoint, activeScore])

  // ── Play version — load generated notation into Tone.js and play ──────────
  const handlePlayVersion = useCallback(async () => {
    if (!notationData) return
    await stop()
    await loadFromNotation(notationData, 120)
    await play()
    setActiveNav("New Composition")
  }, [notationData, stop, loadFromNotation, play, setActiveNav])

  // ── Revert — restore the state from before generation ─────────────────────
  const handleRevert = useCallback(async () => {
    await stop()
    setNotationData(prevNotationRef.current)
    setActiveScore(prevActiveScoreRef.current)
    hasGeneratedRef.current = false
    chat.appendMessage("_Reverted to previous score._", "assistant")
  }, [stop, setNotationData, setActiveScore, chat])

  // ── Badge: pulse for both AI chat and generation ────────────────────────────
  const aiActive = isThinking || gen.isGenerating

  const navItems = [
    { name: "Library"         as const, icon: Library   },
    { name: "New Composition" as const, icon: FilePlus   },
    { name: "Analysis"        as const, icon: BarChart3  },
    { name: "Settings"        as const, icon: Settings   },
  ]

  const getPieceName = (): string | null => {
    if (activeNav === "New Composition" && activeScore) {
      return activeScore.movement_name?.trim()
        || (activeScore.bwv ? `BWV ${activeScore.bwv}` : null)
        || activeScore.collection?.replace(/_/g, " ")
        || "Untitled"
    }
    return null
  }

  const getHeaderTitle = () => {
    if (activeNav === "New Composition" && activeScore) {
      const parts = [
        activeScore.bwv ? `BWV ${activeScore.bwv}` : null,
        activeScore.key_signature,
        activeScore.time_signature,
      ].filter(Boolean)
      if (parts.length > 0) return parts.join(" · ").toUpperCase()
    }
    const piece = getPieceName()
    if (piece) return piece.toUpperCase()
    switch (activeNav) {
      case "New Composition": return "NEW COMPOSITION"
      case "Analysis":        return "HARMONIC ANALYSIS"
      case "Library":         return "BAROQUE CORPUS EXPLORER"
      case "Settings":        return "WORKBENCH SETTINGS"
      default:                return ""
    }
  }

  const renderMainContent = () => {
    switch (activeNav) {
      case "New Composition": return <CompositionView />
      case "Analysis":        return <AnalysisView />
      case "Library":         return <LibraryView />
      case "Settings":        return <SettingsView />
      default:                return null
    }
  }

  const handlePlayPause = async () => {
    if (playbackState === "playing") await pause()
    else await play()
  }

  const isInComposition = activeNav === "New Composition"
  const hasScore        = !!activeScore

  return (
    <div className="flex flex-col gap-4 h-screen p-4 bg-background text-foreground">
      {isLoadingWorkbench && <WorkbenchLoadingOverlay />}

      <TopBar
        playbackState={playbackState}
        playbackPosition={playbackPosition}
        durationBeats={durationBeats}
        isInComposition={isInComposition}
        hasScore={hasScore}
        numMeasures={activeScore?.num_measures}
        aiActive={aiActive}
        isGenerating={gen.isGenerating}
        isThinking={isThinking}
        onPlayPause={handlePlayPause}
        onStop={() => void stop()}
        onSeek={(b) => void seekTo(b)}
      />

      <div className="flex flex-1 min-h-0 gap-4">
        <Dock items={navItems} active={activeNav} onSelect={setActiveNav} />

        {/* ── Stage ────────────────────────────────────────────────────── */}
        <main className="flex-1 min-w-0 flex flex-col p-6 rounded-stage bg-card border border-border">
          <StageHeader kicker={getHeaderTitle()} title={getPieceName() ?? activeNav} />
          <div className="flex-1 min-h-0 overflow-auto">
            {renderMainContent()}
          </div>
        </main>

        {/* ── Inspector ────────────────────────────────────────────────── */}
        <InspectorPanel tab={panelTab} onTabChange={setPanelTab} aiActive={aiActive}>
          {panelTab === "copilot"
            ? <CopilotPanel chat={chat}
                onPlayVersion={handlePlayVersion}
                onRevert={handleRevert}
              />
            : <ControlsPanel
                activeScore={activeScore}
                keyRoot={keyRoot}           onKeyRootChange={setKeyRoot}
                keyMode={keyMode}           onKeyModeChange={setKeyMode}
                complexity={complexity}      onComplexityChange={setComplexity}
                counterpoint={counterpoint}  onCounterpointChange={setCounterpoint}
                ornamentation={ornamentation} onOrnamentationChange={setOrnamentation}
                isGenerating={gen.isGenerating}
                lastResult={gen.lastResult}
                genError={gen.error}
                onRegenerate={handleRegenerate}
              />
          }
        </InspectorPanel>
      </div>
    </div>
  )
}
