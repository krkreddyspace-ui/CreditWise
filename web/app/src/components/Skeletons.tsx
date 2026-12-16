interface SkeletonProps {
  lines?: number;
  variant?: "reading" | "panel" | "table";
  label?: string;
}

export function SkeletonBlock({
  lines = 4,
  variant = "panel",
  label = "Loading data…",
}: SkeletonProps) {
  return (
    <div className={`skeleton-block skeleton-block--${variant}`} aria-busy="true" aria-label={label}>
      {variant === "reading" ? <div className="skeleton-line skeleton-line--hero" /> : null}
      {Array.from({ length: lines }, (_, idx) => (
        <div
          key={idx}
          className={`skeleton-line ${idx % 2 === 1 ? "skeleton-line--short" : ""}`}
        />
      ))}
    </div>
  );
}
