import type { ReactNode } from "react";

interface EmptyStateProps {
  heading: string;
  whatAppearsHere: string;
  whyItMatters: string;
  action?: ReactNode;
}

export function EmptyState({
  heading,
  whatAppearsHere,
  whyItMatters,
  action,
}: EmptyStateProps) {
  return (
    <div className="empty-state" role="region" aria-label={heading}>
      <h2 className="empty-state__title">{heading}</h2>
      <p className="empty-state__copy">{whatAppearsHere}</p>
      <p className="empty-state__note">{whyItMatters}</p>
      {action ? <div className="empty-state__action">{action}</div> : null}
    </div>
  );
}
