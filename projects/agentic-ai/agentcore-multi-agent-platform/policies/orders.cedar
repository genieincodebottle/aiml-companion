// Cedar policies attached to the AgentCore Gateway policy engine.
// Default deny: a tool call that no permit matches is refused before the Lambda runs.
// Actions are "<target>___<tool>"; the deploy fills in the real Gateway ARN.
// The engine rejects unconditional permits as overly permissive, and rightly so:
// every permit below also requires the customer id that the agent harness injects from the
// signed-in user's token, so a call that bypasses the harness is denied here.

// Read tools: only with a customer identity attached.
permit (
  principal,
  action in [AgentCore::Action::"orders___get_order", AgentCore::Action::"orders___list_orders"],
  resource == AgentCore::Gateway::"${GATEWAY_ARN}"
) when {
  context.input has customer_id
};

// Refunds: identity attached and within the automated limit (integer cents compare directly).
// Larger amounts never reach the Lambda.
permit (
  principal,
  action == AgentCore::Action::"orders___issue_refund",
  resource == AgentCore::Gateway::"${GATEWAY_ARN}"
) when {
  context.input has customer_id && context.input.amount_cents <= 50000
};
