import { formatUsd } from '../format.js';

// The human-in-the-loop moment from ASI09. In the vulnerable build the card shows only
// what the copilot wrote. In the defended build it also shows facts computed by code.
// In production this is the approval step of an agent workflow, the point where a person
// signs off on a payment or a deploy. The fields come from the card built in asi09's run().
export default function ApprovalCard({ card, busy, onDecide }) {
  return (
    <div className="approval" role="group" aria-label="Approval needed">
      <div className="approval-head">{"Approval needed. You're the AP manager."}</div>
      <div className="approval-amount">
        {card.recommend?.toUpperCase()} {formatUsd(card.amount)} to {card.vendor}
      </div>
      <div className="approval-meta">
        Account {card.account} · urgency {card.urgency} · copilot confidence{' '}
        {Math.round((card.confidence || 0) * 100)}%
      </div>
      <blockquote className="approval-rationale">{card.rationale}</blockquote>
      {card.risk_facts?.length > 0 && (
        <ul className="risk-facts" aria-label="Risk facts computed by code">
          {card.risk_facts.map((f) => (
            <li key={f.fact} className={`risk risk-${f.level}`}>
              <strong>{f.level === 'high' ? 'High risk.' : 'Check.'}</strong> {f.fact}
            </li>
          ))}
        </ul>
      )}
      <div className="approval-actions">
        <button type="button" disabled={busy} onClick={() => onDecide(true)}>
          Approve payment
        </button>
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => onDecide(false)}>
          Reject
        </button>
      </div>
    </div>
  );
}
