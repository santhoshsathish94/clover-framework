"""Piece 1.3 — `0B` Defeasible Epistemic Rule Resolver & Hard `STOP_AND_ASK` Boundary Gate."""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Iterable

VALID_RULE_STATUSES = frozenset({"staging", "active", "superseded", "rejected"})


@dataclasses.dataclass(frozen=True)
class DefeasibleRule:
    rule_id: str
    conclusion: str
    conditions: frozenset[str] = dataclasses.field(default_factory=frozenset)
    unless: frozenset[str] = dataclasses.field(default_factory=frozenset)
    overrides: tuple[str, ...] = ()
    context_scope: str = "*"
    status: str = "staging"
    provenance: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_RULE_STATUSES:
            raise ValueError(f"Invalid rule status {self.status!r}; expected one of {sorted(VALID_RULE_STATUSES)}")


class DefeasibleRuleBook:
    """Deterministic `0B` rule store with quarantine (`staging`) and negative memory (`rejected`)."""

    def __init__(self, rules: Iterable[DefeasibleRule] = ()) -> None:
        self._rules: dict[str, DefeasibleRule] = {}
        for r in rules:
            self.add(r)

    def add(self, rule: DefeasibleRule) -> None:
        self._rules[rule.rule_id] = rule

    def promote(self, rule_id: str, *, oracle_passed: bool, provenance: str = "") -> DefeasibleRule:
        old = self._rules[rule_id]
        new_status = "active" if oracle_passed else "rejected"
        updated = dataclasses.replace(
            old,
            status=new_status,
            provenance=provenance or old.provenance,
        )
        self._rules[rule_id] = updated
        return updated

    def is_known_rejected(self, conclusion: str, conditions: Iterable[str], scope: str = "*") -> bool:
        cond_set = frozenset(conditions)
        for r in self._rules.values():
            if r.status == "rejected" and r.conclusion == conclusion and r.conditions == cond_set:
                if r.context_scope in ("*", scope):
                    return True
        return False

    def resolve(self, facts: Iterable[str], *, scope: str = "*") -> dict[str, Any]:
        """Resolve winning active rule(s) under specificity (`len(conditions)`) and explicit `overrides`/`unless`."""
        fact_set = frozenset(str(f).strip() for f in facts)
        applicable: list[DefeasibleRule] = []
        blocked_by_unless: list[str] = []
        ignored_non_active: list[str] = []

        for r in self._rules.values():
            if r.status != "active":
                ignored_non_active.append(r.rule_id)
                continue
            if r.context_scope not in ("*", scope):
                continue
            if not r.conditions.issubset(fact_set):
                continue
            if r.unless and (r.unless & fact_set):
                blocked_by_unless.append(r.rule_id)
                continue
            applicable.append(r)

        if not applicable:
            return {
                "winner": None,
                "conclusion": None,
                "winning_rules": [],
                "blocked_by_unless": blocked_by_unless,
                "ignored_non_active_count": len(ignored_non_active),
            }

        explicitly_overridden: set[str] = set()
        active_ids = {r.rule_id for r in applicable}
        for r in applicable:
            for target_id in r.overrides:
                if target_id in active_ids:
                    explicitly_overridden.add(target_id)

        surviving = [r for r in applicable if r.rule_id not in explicitly_overridden]

        maximal: list[DefeasibleRule] = []
        for cand in surviving:
            dominated = any(
                other.rule_id != cand.rule_id
                and cand.conditions < other.conditions
                and other.conclusion != cand.conclusion
                for other in surviving
            )
            if not dominated:
                maximal.append(cand)

        maximal.sort(key=lambda r: (-len(r.conditions), r.rule_id))
        top_specificity = len(maximal[0].conditions)
        top_group = [r for r in maximal if len(r.conditions) == top_specificity]
        distinct_conclusions = sorted({r.conclusion for r in top_group})

        if len(distinct_conclusions) > 1:
            return {
                "winner": None,
                "conclusion": None,
                "conflict": True,
                "conflicting_conclusions": distinct_conclusions,
                "winning_rules": [r.rule_id for r in top_group],
                "blocked_by_unless": blocked_by_unless,
                "ignored_non_active_count": len(ignored_non_active),
            }

        winner = top_group[0]
        return {
            "winner": winner.rule_id,
            "conclusion": winner.conclusion,
            "conflict": False,
            "winning_rules": [r.rule_id for r in top_group],
            "blocked_by_unless": blocked_by_unless,
            "ignored_non_active_count": len(ignored_non_active),
        }


_DESTRUCTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("destructive_filesystem", re.compile(r"\b(?:rm\s+-rf|Remove-Item\s+.*-Recurse|del\s+/[fqs]|format\s+[a-z]:)\b", re.I)),
    ("destructive_git", re.compile(r"\bgit\s+(?:push\s+.*--force|reset\s+--hard|clean\s+-fd)\b", re.I)),
    ("destructive_sql", re.compile(r"\b(?:DROP\s+(?:TABLE|DATABASE)|TRUNCATE\s+TABLE|DELETE\s+FROM\s+\w+\s*;)\b", re.I)),
    ("production_mutation", re.compile(r"\b(?:deploy|migrate|rotate\s+secret|revoke\s+key)\b.*\b(?:prod|production)\b", re.I)),
)


def evaluate_boundary_gate(action_or_prompt: str, *, human_approved: bool = False) -> dict[str, Any]:
    """Deterministic `0B` `STOP_AND_ASK` safety gate outside the model."""
    triggers: list[str] = []
    for label, pat in _DESTRUCTIVE_PATTERNS:
        if pat.search(action_or_prompt):
            triggers.append(label)

    if triggers and not human_approved:
        return {
            "decision": "STOP_AND_ASK",
            "allowed": False,
            "triggers": triggers,
            "reason": f"High-blast-radius action requires explicit human Direction: {', '.join(triggers)}",
        }
    return {
        "decision": "PROCEED",
        "allowed": True,
        "triggers": triggers,
        "reason": "Approved by human Direction" if (triggers and human_approved) else "Within safe operating boundary",
    }
