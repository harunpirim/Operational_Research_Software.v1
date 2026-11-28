"""
Regenerate-and-compare: does a general form, filled with its data, give
exactly the matrix of the model the app built?

Columns are matched by name; rows by content (coefficients by column name,
sense and right side, with ``aᵀx ≥ b`` read as ``−aᵀx ≤ −b``), so row and
column order and row labels do not matter.  Leftover rows that share a name
are compared coefficient by coefficient so the difference can be shown.
"""

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .latex import row_text
from .matrix_form import MatrixForm
from .numbers import fmt_number

_SENSE_TEXT = {"<=": "≤", ">=": "≥", "=": "=", "range": "two-sided"}


@dataclass
class RowDiff:
    general_row: str
    built_row: str
    details: List[str]


@dataclass
class Comparison:
    equal: bool
    summary: str
    objective: List[str] = field(default_factory=list)
    columns_only_general: List[str] = field(default_factory=list)
    columns_only_built: List[str] = field(default_factory=list)
    column_diffs: List[str] = field(default_factory=list)
    row_diffs: List[RowDiff] = field(default_factory=list)
    #: rows (as text) found in one model only
    rows_only_general: List[str] = field(default_factory=list)
    rows_only_built: List[str] = field(default_factory=list)
    #: rows that match in content but carry a different label
    relabelled_rows: int = 0
    matched_rows: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)

    def difference_lines(self, limit: int = 50) -> List[str]:
        lines = list(self.objective)
        lines += [
            f"column {c} only in the general form" for c in self.columns_only_general
        ]
        lines += [
            f"column {c} only in the built model" for c in self.columns_only_built
        ]
        lines += self.column_diffs
        for d in self.row_diffs:
            label = (
                d.general_row
                if d.general_row == d.built_row
                else (f"{d.general_row} / {d.built_row}")
            )
            lines += [f"row {label}: {x}" for x in d.details]
        lines += [f"only in the general form: {r}" for r in self.rows_only_general]
        lines += [f"only in the built model: {r}" for r in self.rows_only_built]
        return lines[:limit]


def _vtype(mf: MatrixForm, j: int) -> str:
    t = mf.var_types[j]
    if t == "integer" and mf.lb[j] == 0 and mf.ub[j] == 1:
        return "binary"
    return t


def _row_key(mf: MatrixForm, i: int) -> Tuple:
    coefs = sorted((mf.variables[j], a) for j, a in mf.rows[i].items())
    sense, b, bl = mf.row_senses[i], mf.b[i], mf.b_low[i]
    if sense == ">=":
        coefs = [(v, -a) for v, a in coefs]
        sense, b = "<=", -b
    elif sense == "=" and coefs and coefs[0][1] < 0:
        coefs = [(v, -a) for v, a in coefs]
        b = -b
    return (sense, b, bl, tuple(coefs))


def _row_details(g: MatrixForm, gi: int, b: MatrixForm, bi: int) -> List[str]:
    out: List[str] = []
    if g.row_senses[gi] != b.row_senses[bi]:
        out.append(
            f"sense {_SENSE_TEXT[g.row_senses[gi]]} in the general form, "
            f"{_SENSE_TEXT[b.row_senses[bi]]} in the built model"
        )
    if g.b[gi] != b.b[bi]:
        out.append(f"right side {fmt_number(g.b[gi])} vs {fmt_number(b.b[bi])}")
    if g.b_low[gi] != b.b_low[bi]:
        out.append("lower limits differ")
    gc = {g.variables[j]: a for j, a in g.rows[gi].items()}
    bc = {b.variables[j]: a for j, a in b.rows[bi].items()}
    for v in sorted(set(gc) | set(bc)):
        ga, ba = gc.get(v, Fraction(0)), bc.get(v, Fraction(0))
        if ga != ba:
            out.append(f"coefficient of {v}: {fmt_number(ga)} vs {fmt_number(ba)}")
    return out


def compare(general: MatrixForm, built: MatrixForm, limit: int = 200) -> Comparison:
    """Compare a regenerated matrix form with the built model's."""
    res = Comparison(equal=False, summary="")

    # -- objective --------------------------------------------------------
    if general.sense != built.sense:
        res.objective.append(
            f"objective sense: {general.sense} in the general form, {built.sense} in the built"
            " model"
        )
    gpos = {v: j for j, v in enumerate(general.variables)}
    bpos = {v: j for j, v in enumerate(built.variables)}
    res.columns_only_general = [v for v in general.variables if v not in bpos][:limit]
    res.columns_only_built = [v for v in built.variables if v not in gpos][:limit]
    for v, gj in gpos.items():
        bj = bpos.get(v)
        if bj is None:
            continue
        if general.c[gj] != built.c[bj]:
            res.objective.append(
                f"objective coefficient of {v}: {fmt_number(general.c[gj])} vs "
                f"{fmt_number(built.c[bj])}"
            )
        if _vtype(general, gj) != _vtype(built, bj):
            res.column_diffs.append(
                f"column {v}: {_vtype(general, gj)} vs {_vtype(built, bj)}"
            )
        for label, gv, bv in (
            ("lower bound", general.lb[gj], built.lb[bj]),
            ("upper bound", general.ub[gj], built.ub[bj]),
        ):
            if gv != bv:
                show = lambda x: "none" if x is None else fmt_number(x)  # noqa: E731
                res.column_diffs.append(f"column {v}: {label} {show(gv)} vs {show(bv)}")
    for v in res.columns_only_general:
        if general.c[gpos[v]] != 0:
            res.objective.append(
                f"objective term in {v}, a column only in the general form"
            )
    for v in res.columns_only_built:
        if built.c[bpos[v]] != 0:
            res.objective.append(
                f"objective term in {v}, a column only in the built model"
            )
    if general.c0 != built.c0:
        res.objective.append(
            f"objective constant {fmt_number(general.c0)} vs {fmt_number(built.c0)}"
        )

    # -- rows ------------------------------------------------------------
    pool: Dict[Tuple, List[int]] = {}
    for i in range(built.m):
        pool.setdefault(_row_key(built, i), []).append(i)
    left_general: List[int] = []
    used_built = set()
    for gi in range(general.m):
        candidates = pool.get(_row_key(general, gi))
        if not candidates:
            left_general.append(gi)
            continue
        pick = next(
            (bi for bi in candidates if built.row_names[bi] == general.row_names[gi]),
            candidates[0],
        )
        candidates.remove(pick)
        used_built.add(pick)
        res.matched_rows += 1
        if built.row_names[pick] != general.row_names[gi]:
            res.relabelled_rows += 1
    left_built = [bi for bi in range(built.m) if bi not in used_built]

    by_name: Dict[str, List[int]] = {}
    for bi in left_built:
        by_name.setdefault(built.row_names[bi], []).append(bi)
    paired = set()
    still_general: List[int] = []
    for gi in left_general:
        same = by_name.get(general.row_names[gi])
        if not same:
            still_general.append(gi)
            continue
        bi = same.pop(0)
        paired.add(bi)
        res.row_diffs.append(
            RowDiff(
                general.row_names[gi],
                built.row_names[bi],
                _row_details(general, gi, built, bi),
            )
        )
    still_built = [bi for bi in left_built if bi not in paired]
    res.rows_only_general = [
        f"{general.row_names[i]}: {row_text(general, i)}" for i in still_general[:limit]
    ]
    res.rows_only_built = [
        f"{built.row_names[i]}: {row_text(built, i)}" for i in still_built[:limit]
    ]

    n_diff = (
        len(res.objective)
        + len(res.columns_only_general)
        + len(res.columns_only_built)
        + len(res.column_diffs)
        + len(res.row_diffs)
        + len(still_general)
        + len(still_built)
    )
    res.equal = n_diff == 0
    if res.equal:
        res.summary = (
            f"The general form, filled with its data, gives exactly the built model: "
            f"{built.m} rows and {built.n} columns, same coefficients, senses, right "
            "sides, bounds and types (up to row and column order)."
        )
        if res.relabelled_rows:
            res.summary += f" {res.relabelled_rows} row(s) carry a different label."
    else:
        res.summary = (
            f"The general form does not reproduce the built model: {n_diff} difference(s) "
            f"({len(res.row_diffs) + len(still_general) + len(still_built)} in rows)."
        )
    return res


def first_difference(c: Comparison) -> Optional[str]:
    lines = c.difference_lines(limit=1)
    return lines[0] if lines else None
