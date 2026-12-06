"use client"

import type { ReactNode } from "react"
import { Sparkles, MessageSquare, SlidersHorizontal, PanelRight } from "lucide-react"

export type PanelTab = "inspector" | "copilot" | "controls"

const TABS = [
  { id: "inspector" as const, label: "Inspector", icon: PanelRight },
  { id: "copilot"   as const, label: "Copilot",   icon: MessageSquare },
  { id: "controls"  as const, label: "Controls",  icon: SlidersHorizontal },
]

export function InspectorPanel({
  tab, onTabChange, aiActive, children,
}: {
  tab:         PanelTab
  onTabChange: (tab: PanelTab) => void
  aiActive:    boolean
  children:    ReactNode
}) {
  return (
    <aside className="w-[336px] shrink-0 flex flex-col p-4 rounded-stage bg-card border border-border">
      <div className="shrink-0 flex items-center gap-2 mb-3">
        <Sparkles className={`w-4 h-4 ${aiActive ? "text-accent animate-pulse" : "text-primary"}`} />
        <h2 className="text-[13px] font-semibold">AI Control Panel</h2>
      </div>

      <div role="tablist" className="shrink-0 flex rounded-full border border-border p-0.5 mb-4">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id}
            onClick={() => onTabChange(id)}
            className={`flex-1 flex items-center justify-center gap-1.5 rounded-full border py-1.5 text-xs font-medium transition-colors ${
              tab === id
                ? "bg-primary/20 border-accent/40 text-foreground"
                : "border-transparent text-muted-foreground hover:text-foreground"
            }`}>
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </div>

      <div className="flex-1 min-h-0 flex flex-col">
        {tab === "inspector" ? (
          <p className="text-sm text-muted-foreground">
            Select a measure in the score to inspect its harmony.
          </p>
        ) : children}
      </div>
    </aside>
  )
}
