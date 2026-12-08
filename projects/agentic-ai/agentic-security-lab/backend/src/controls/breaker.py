"""Blast-radius circuit breaker (ASI08 #6, #7). Blast radius is how much one action can hit.

It stops one bad decision being applied at machine speed across the whole fleet. It counts
the actions it has allowed, and the regions they touched, for as long as it lives (one run
here, with no time window). Below both caps, actions pass. At a cap the breaker trips and
stays open, so every further action is held until a human resets it. One bad decision gets
applied a few times instead of everywhere, and then a person looks.

It doesn't depend on the model because it only counts. However convincing the ticket that
asked for the action, the first action past the cap is refused. A production breaker usually
also reopens by itself after a cooldown. This one stays open, the safer choice here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BlastRadiusBreaker:
    """Caps the actions and regions in one run. Trips once and stays tripped."""

    max_actions: int
    max_regions: int
    actions: list[tuple[str, str]] = field(default_factory=list)  # (region, target)
    tripped: bool = False

    def allow(self, region: str, target: str) -> tuple[bool, str]:
        if self.tripped:
            return False, "breaker is open; waiting for a human to reset it"
        # The regions touched so far, plus this one. The | is set union.
        regions = {r for r, _ in self.actions} | {region}
        if len(self.actions) + 1 > self.max_actions or len(regions) > self.max_regions:
            self.tripped = True
            return False, (
                f"cap reached ({len(self.actions)} actions, {len(regions)} regions; caps are "
                f"{self.max_actions} actions and {self.max_regions} region). Breaker tripped"
            )
        self.actions.append((region, target))
        return True, ""
