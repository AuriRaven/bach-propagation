"use client"

import type { LucideIcon } from "lucide-react"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

export interface DockItem<T extends string> {
  name: T
  icon: LucideIcon
}

export function Dock<T extends string>({
  items, active, onSelect,
}: {
  items:    readonly DockItem<T>[]
  active:   T
  onSelect: (name: T) => void
}) {
  return (
    <nav aria-label="Main navigation"
      className="w-16 shrink-0 flex flex-col items-center py-4 rounded-full bg-card border border-border">
      <div className="flex flex-col items-center gap-3">
        {items.map((item) => {
          const isActive = active === item.name
          return (
            <Tooltip key={item.name}>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label={item.name}
                  aria-current={isActive ? "page" : undefined}
                  onClick={() => onSelect(item.name)}
                  className={`relative w-11 h-11 rounded-full border flex items-center justify-center transition-colors ${
                    isActive
                      ? "bg-primary/15 text-accent border-accent/40"
                      : "border-transparent text-muted-foreground hover:bg-muted hover:text-foreground"
                  }`}>
                  {isActive && (
                    <span aria-hidden
                      className="absolute -left-[9px] top-1/2 -translate-y-1/2 w-[3px] h-[18px] rounded-full bg-accent" />
                  )}
                  <item.icon className="w-5 h-5" />
                </button>
              </TooltipTrigger>
              <TooltipContent side="right" sideOffset={8}>{item.name}</TooltipContent>
            </Tooltip>
          )
        })}
      </div>

      <div className="flex-1" />

      {/* Neural Engine — static progress ring */}
      <Tooltip>
        <TooltipTrigger asChild>
          <div role="img" aria-label="Neural Engine"
            className="relative w-12 h-12 flex items-center justify-center">
            <svg viewBox="0 0 48 48" className="absolute inset-0 -rotate-90">
              <circle cx="24" cy="24" r="21" fill="none" strokeWidth="3"
                className="stroke-muted" />
              <circle cx="24" cy="24" r="21" fill="none" strokeWidth="3"
                strokeLinecap="round" pathLength={100} strokeDasharray="62 100"
                className="stroke-accent" />
            </svg>
            <span className="font-mono text-[10px] font-semibold text-foreground">NE</span>
          </div>
        </TooltipTrigger>
        <TooltipContent side="right" sideOffset={8}>Neural Engine</TooltipContent>
      </Tooltip>
    </nav>
  )
}
