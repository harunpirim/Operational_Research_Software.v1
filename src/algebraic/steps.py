"""
The step log: one entry per rule applied while tidying or converting a model.

Each step names the rule, what it was applied to (a row, a variable or the
objective) and what changed, in words a student can follow.  ``latex`` holds
an optional formula showing the same change.
"""

from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Dict, List

# Stable rule ids -> short titles shown in the log.
RULE_TITLES: Dict[str, str] = OrderedDict(
    [
        ("tidy_read", "read rows"),
        ("tidy_both_sides", "variables on both sides"),
        ("tidy_repeated", "repeated variable"),
        ("tidy_constant", "constant on the left"),
        ("tidy_zero", "zero coefficient"),
        ("max_to_min", "max → min"),
        ("free_split", "free variable"),
        ("nonpositive", "non-positive variable"),
        ("upper_only", "variable with only an upper bound"),
        ("lower_shift", "lower bound"),
        ("upper_bound_row", "upper bound → row"),
        ("upper_bound_kept", "upper bound kept"),
        ("range_split", "two-sided row"),
        ("equality_split", "equality → two ≤ rows"),
        ("ge_flip", "≥ row → ≤ row"),
        ("negative_rhs", "negative right side"),
        ("slack", "slack"),
        ("surplus", "surplus"),
        ("integer_note", "integer column"),
        # steps the app's model builder applies to the data (general form)
        ("builder_balance", "balance supply and demand"),
        ("builder_uniform_cost", "no costs given"),
        ("builder_reserved", "reserved capacity"),
        ("builder_skipped_row", "row skipped by the builder"),
        ("builder_padding", "objective coefficients adjusted"),
        ("builder_duplicate", "duplicate row name"),
    ]
)


@dataclass
class Step:
    """One applied rule."""

    rule: str
    target: str
    effect: str
    latex: str = ""

    @property
    def title(self) -> str:
        return RULE_TITLES.get(self.rule, self.rule)

    def to_dict(self) -> Dict[str, str]:
        out = asdict(self)
        out["title"] = self.title
        return out


def group_steps(steps: List[Step]) -> "OrderedDict[str, List[Step]]":
    """Group steps by rule, keeping the order in which rules first appear."""
    groups: "OrderedDict[str, List[Step]]" = OrderedDict()
    for step in steps:
        groups.setdefault(step.rule, []).append(step)
    return groups
