"""
LaTeX, tables and exports for the general (indexed) form.
"""

import json
from typing import Dict, List, Optional, Sequence

from .compare import Comparison
from .general_form import (
    BoundModel,
    ConstraintFamily,
    Expr,
    ModelData,
    ModelDescription,
    ParamDef,
    SetDef,
    Term,
    VarFamily,
)
from .matrix_form import latex_text
from .numbers import fmt_number, json_number, latex_number, to_fraction

SENSE_TEX = {"<=": "\\le", ">=": "\\ge", "=": "="}
#: sets with more elements than this are shown by their size only
SET_LIST_MAX = 12


def _set_tex(s: Optional[SetDef], name: str) -> str:
    if s is not None and s.latex:
        return s.latex
    if "_" in name:
        base, sub = name.split("_", 1)
        return f"{base}_{{\\text{{{latex_text(sub)}}}}}"
    return name if len(name) == 1 else f"\\mathit{{{name}}}"


def _sym_tex(latex: Optional[str], name: str) -> str:
    if latex:
        return latex
    if len(name) == 1:
        return name
    if "_" in name:
        base, sub = name.split("_", 1)
        return f"{base}^{{\\text{{{latex_text(sub)}}}}}"
    return f"\\mathit{{{name}}}"


def _subscript(base: str, index: Sequence[str]) -> str:
    if not index:
        return base
    sep = "" if all(len(i) == 1 for i in index) else ","
    return f"{base}_{{{sep.join(index)}}}"


class _Tex:
    def __init__(self, desc: ModelDescription):
        self.desc = desc
        self.sets = desc.set_map()
        self.params = desc.param_map()
        self.vars = desc.var_map()

    def set(self, name: str) -> str:
        return _set_tex(self.sets.get(name), name)

    def param(self, name: str, index: Sequence[str]) -> str:
        p = self.params.get(name)
        return _subscript(_sym_tex(p.latex if p else None, name), index)

    def var(self, name: str, index: Sequence[str]) -> str:
        v = self.vars.get(name)
        return _subscript(_sym_tex(v.latex if v else None, name), index)

    def term_body(self, t: Term) -> str:
        parts: List[str] = []
        if isinstance(t.coef, dict):
            parts.append(self.param(t.coef["param"], t.coef.get("index", [])))
        elif t.coef is not None and (to_fraction(t.coef) != 1 or t.var is None):
            parts.append(latex_number(abs(to_fraction(t.coef))))
        if t.var is not None:
            parts.append(self.var(t.var, t.var_index))
        body = " ".join(parts) if parts else "1"
        factor = abs(to_fraction(t.factor))
        if factor != 1:
            body = f"{latex_number(factor)} {body}"
        if t.sum_over:
            sums = "".join(f"\\sum_{{{i} \\in {self.set(s)}}}" for i, s in t.sum_over)
            body = f"{sums} {body}"
        return body

    @staticmethod
    def negative(t: Term) -> bool:
        sign = to_fraction(t.factor)
        if t.coef is not None and not isinstance(t.coef, dict):
            sign *= to_fraction(t.coef)
        return sign < 0

    def expr(self, e: Expr) -> str:
        out: List[str] = []
        for t in e.terms:
            body = self.term_body(t)
            if not out:
                out.append(f"-{body}" if self.negative(t) else body)
            else:
                out.append(f" - {body}" if self.negative(t) else f" + {body}")
        return "".join(out) if out else "0"

    def forall(self, spec) -> str:
        if not spec:
            return ""
        return "\\forall " + ",\\ ".join(f"{i} \\in {self.set(s)}" for i, s in spec)

    def family(self, c: ConstraintFamily) -> str:
        if c.sense == "range":
            body = f"{self.expr(c.low)} \\le {self.expr(c.lhs)} \\le {self.expr(c.rhs)}"
        else:
            body = f"{self.expr(c.lhs)} {SENSE_TEX[c.sense]} {self.expr(c.rhs)}"
        fa = self.forall(c.forall)
        return body + (f" && {fa}" if fa else " &&")

    def domain(self, v: VarFamily) -> List[str]:
        symbols = v.index_symbols(self.sets)
        x = self.var(v.name, symbols)
        fa = self.forall(list(zip(symbols, v.over)))

        def bound(spec):
            if isinstance(spec, dict):
                return self.param(spec["param"], symbols)
            return None if spec is None else latex_number(spec)

        lo, hi = bound(v.lb), bound(v.ub)
        if v.type == "binary":
            body = f"{x} \\in \\{{0,1\\}}"
        elif lo is not None and hi is not None:
            body = f"{lo} \\le {x} \\le {hi}"
        elif lo is not None:
            body = f"{x} \\ge {lo}"
        elif hi is not None:
            body = f"{x} \\le {hi}"
        else:
            body = f"{x}\\ \\text{{free}}"
        if v.type == "integer":
            body += f",\\ {x} \\in \\mathbb{{Z}}"
        lines = [f"{body} && {fa}"]
        if v.integer_subset:
            sub = [(symbols[0], v.integer_subset)]
            lines.append(f"{x} \\in \\mathbb{{Z}} && {self.forall(sub)}")
        if v.binary_subset:
            sub = [(symbols[0], v.binary_subset)]
            lines.append(f"{x} \\in \\{{0,1\\}} && {self.forall(sub)}")
        return lines


def general_latex(desc: ModelDescription) -> str:
    """The general form as one ``alignedat`` block: objective, families, domains."""
    tex = _Tex(desc)
    lines = [f"\\{desc.objective.sense}\\quad & {tex.expr(desc.objective.expr)} &&"]
    for k, c in enumerate(desc.constraints):
        prefix = "\\text{s.t.}\\quad & " if k == 0 else "& "
        lines.append(prefix + tex.family(c))
    for v in desc.variables:
        for line in tex.domain(v):
            lines.append("& " + line)
    body = " \\\\ ".join(line.replace("&& ", "&& \\quad ", 1) for line in lines)
    return "\\begin{alignedat}{2}" + body + "\\end{alignedat}"


def _element_tex(e) -> str:
    return str(e) if isinstance(e, int) else f"\\text{{{latex_text(str(e))}}}"


def sets_latex(desc: ModelDescription, data: Optional[ModelData] = None) -> List[str]:
    tex = _Tex(desc)
    out = []
    for s in desc.sets:
        head = tex.set(s.name)
        if data is not None and s.name in data.sets:
            elems = data.sets[s.name]
            if not elems:
                shown = "\\varnothing"
            elif len(elems) <= SET_LIST_MAX:
                shown = "\\{" + ", ".join(_element_tex(e) for e in elems) + "\\}"
            else:
                shown = f"\\{{\\dots\\}},\\ |{tex.set(s.name)}| = {len(elems)}"
            head += f" = {shown}"
        if s.subset_of:
            head += f" \\subseteq {tex.set(s.subset_of)}"
        if s.description:
            head += f" \\quad \\text{{{latex_text(s.description)}}}"
        out.append(head)
    return out


def params_latex(desc: ModelDescription) -> List[str]:
    tex = _Tex(desc)
    out = []
    for p in desc.params:
        symbols = [tex.sets[s].index if s in tex.sets else "i" for s in p.over]
        line = tex.param(p.name, symbols)
        if p.over:
            line += (
                " \\ ("
                + ",\\ ".join(f"{i} \\in {tex.set(s)}" for i, s in zip(symbols, p.over))
                + ")"
            )
        if p.description:
            line += f" \\quad \\text{{{latex_text(p.description)}}}"
        out.append(line)
    return out


def variables_latex(desc: ModelDescription) -> List[str]:
    tex = _Tex(desc)
    out = []
    for v in desc.variables:
        symbols = v.index_symbols(tex.sets)
        line = tex.var(v.name, symbols)
        if v.description:
            line += f" \\quad \\text{{{latex_text(v.description)}}}"
        out.append(line)
    return out


def family_lines(desc: ModelDescription) -> List[Dict[str, str]]:
    """One entry per constraint family: name, description, LaTeX."""
    tex = _Tex(desc)
    out = []
    for c in desc.constraints:
        out.append(
            {
                "name": c.name,
                "description": c.description,
                "latex": tex.family(c).replace(" && ", " \\quad ").replace(" &&", ""),
            }
        )
    return out


# ---------------------------------------------------------------------------
#  Data tables
# ---------------------------------------------------------------------------


def param_table(data: ModelData, p: ParamDef, max_cells: int = 2_500):
    """
    A ``pandas.DataFrame`` of one parameter: a single value, a column over
    one set, or a matrix over two; ``None`` when too large to show.
    """
    import pandas as pd

    table = data.params.get(p.name, {})

    def show(v):
        if v is None:
            return "∞" if p.allow_infinite else ""
        return fmt_number(v)

    if not p.over:
        val = table.get((), p.default)
        return pd.DataFrame(
            {"value": [show(None if val is None else to_fraction(val))]}
        )
    if len(p.over) == 1:
        elems = data.sets.get(p.over[0], [])
        if len(elems) > max_cells:
            return None
        default = None if p.default is None else to_fraction(p.default)
        vals = [show(table.get((e,), default)) for e in elems]
        return pd.DataFrame(
            {p.over[0]: [str(e) for e in elems], p.name: vals}
        ).set_index(p.over[0])
    if len(p.over) == 2:
        rows = data.sets.get(p.over[0], [])
        cols = data.sets.get(p.over[1], [])
        if len(rows) * len(cols) > max_cells:
            return None
        default = None if p.default is None else to_fraction(p.default)
        grid = [[show(table.get((r, c), default)) for c in cols] for r in rows]
        frame = pd.DataFrame(
            grid, index=[str(r) for r in rows], columns=[str(c) for c in cols]
        )
        frame.index.name = f"{p.over[0]} \\ {p.over[1]}"
        return frame
    if len(table) > max_cells:
        return None
    return pd.DataFrame(
        [list(map(str, k)) + [show(v)] for k, v in table.items()],
        columns=p.over + [p.name],
    )


# ---------------------------------------------------------------------------
#  Exports
# ---------------------------------------------------------------------------


def to_json(
    model: BoundModel, check: Optional[Comparison] = None, indent: int = 2
) -> str:
    payload = model.to_dict()
    payload["numbers"] = "exact: integers as numbers, other rationals as 'p/q' strings"
    if check is not None:
        payload["check"] = {
            "equal": check.equal,
            "summary": check.summary,
            "differences": check.difference_lines(limit=200),
        }
    return json.dumps(payload, indent=indent, ensure_ascii=False, default=json_number)


def _tabular(frame) -> str:
    cols = list(frame.columns)
    head = " & ".join(
        [latex_text(str(frame.index.name or ""))] + [latex_text(str(c)) for c in cols]
    )
    body = [
        " & ".join([latex_text(str(idx))] + [latex_text(str(v)) for v in row])
        for idx, row in zip(frame.index, frame.itertuples(index=False))
    ]
    spec = "l" + "r" * len(cols)
    return (
        f"\\begin{{tabular}}{{{spec}}}\n\\hline\n{head} \\\\\n\\hline\n"
        + " \\\\\n".join(body)
        + " \\\\\n\\hline\n\\end{tabular}\n"
    )


def to_latex(model: BoundModel, check: Optional[Comparison] = None) -> str:
    desc, data = model.description, model.data
    parts = [
        "\\documentclass{article}",
        "\\usepackage{amsmath,amssymb}",
        "\\usepackage[margin=2cm]{geometry}",
        "\\begin{document}",
        f"\\section*{{General form: {latex_text(model.title or desc.name)}}}",
        "\\subsection*{Model}",
        f"\\[ {general_latex(desc)} \\]",
        "\\subsection*{Sets}",
        "\\begin{itemize}",
    ]
    parts += [f"\\item $ {line} $" for line in sets_latex(desc, data)]
    parts += ["\\end{itemize}", "\\subsection*{Parameters}", "\\begin{itemize}"]
    parts += [f"\\item $ {line} $" for line in params_latex(desc)]
    parts += ["\\end{itemize}", "\\subsection*{Data}"]
    for p in desc.params:
        frame = param_table(data, p, max_cells=400)
        if frame is None:
            parts.append(
                f"${latex_text(p.name)}$: too large to print; see the JSON export.\n"
            )
            continue
        parts.append(f"\\paragraph{{${_Tex(desc).param(p.name, [])}$}}")
        parts.append(_tabular(frame))
    if model.steps:
        parts.append("\\subsection*{Steps the model builder applies to the data}")
        parts.append("\\begin{enumerate}")
        for s in model.steps:
            parts.append(
                f"\\item \\textbf{{{latex_text(s.title)}}} ({latex_text(s.target)}): "
                f"{latex_text(s.effect)}"
            )
        parts.append("\\end{enumerate}")
    if check is not None:
        parts.append("\\subsection*{Regenerate-and-compare check}")
        parts.append(latex_text(check.summary) + "\n")
        diffs = check.difference_lines(limit=50)
        if diffs:
            parts.append("\\begin{itemize}")
            parts += [f"\\item {latex_text(d)}" for d in diffs]
            parts.append("\\end{itemize}")
    parts.append("\\end{document}")
    return "\n".join(parts) + "\n"
