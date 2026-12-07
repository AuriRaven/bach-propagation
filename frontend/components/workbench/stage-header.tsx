export function StageHeader({ kicker, title }: { kicker: string; title: string }) {
  return (
    <div className="shrink-0 mb-5">
      <p className="font-mono text-[11px] tracking-[0.18em] text-muted-foreground truncate">
        {kicker}
      </p>
      <h2 className="font-display italic text-[28px] font-medium leading-none mt-2 truncate">
        {title}
      </h2>
    </div>
  )
}
