"""
The general algebraic form: a model description with sets, parameters,
indexed variable families, an objective and constraint families, kept apart
from the data that fills it.

Everything here is plain, JSON-serialisable data.  Expressions are
structured (lists of terms), never strings that get evaluated.  Names of
instance columns and rows come from ``str.format`` templates restricted to
plain index fields such as ``"ship_({i}, {j})"``.

A term is ``factor × coef × var[index]``, optionally summed over sets:

    {"sum_over": [["j", "P"]], "coef": {"param": "a", "index": ["i", "j"]},
     "var": "x", "var_index": ["j"]}

``coef`` is a number, a parameter reference, or ``None`` (meaning 1); a term
without ``var`` is a constant.  A parameter reference with no ``index`` is a
scalar parameter.

The ``logic`` section is reserved for phase 3 (logical statements compiled to
rows); in phase 2 it must be empty.
"""

import string
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .numbers import Number, from_json_number, json_number, to_fraction
from .steps import Step

FORMAT_ID = "or-assistant/general-form"
FORMAT_VERSION = 1

Element = Union[int, str]
Key = Tuple[Element, ...]
IndexSpec = Tuple[str, str]  # (index symbol, set name)

ROW_SENSES = ("<=", ">=", "=", "range")
VAR_TYPES = ("continuous", "integer", "binary")


# ---------------------------------------------------------------------------
#  Description
# ---------------------------------------------------------------------------


@dataclass
class SetDef:
    name: str
    #: default index symbol shown in LaTeX, e.g. "j" for P
    index: str = "i"
    description: str = ""
    subset_of: Optional[str] = None
    latex: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return _drop_none(
            {
                "name": self.name,
                "index": self.index,
                "description": self.description,
                "subset_of": self.subset_of,
                "latex": self.latex,
            }
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SetDef":
        return cls(
            d["name"],
            d.get("index", "i"),
            d.get("description", ""),
            d.get("subset_of"),
            d.get("latex"),
        )


@dataclass
class ParamDef:
    name: str
    over: List[str] = field(default_factory=list)
    description: str = ""
    #: value for keys missing from the data (e.g. 0 for a sparse a_ij)
    default: Optional[Number] = None
    #: values may be None (±infinity), as for bounds
    allow_infinite: bool = False
    latex: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return _drop_none(
            {
                "name": self.name,
                "over": list(self.over),
                "description": self.description,
                "default": json_number(self.default),
                "allow_infinite": self.allow_infinite or None,
                "latex": self.latex,
            }
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParamDef":
        return cls(
            d["name"],
            list(d.get("over", [])),
            d.get("description", ""),
            from_json_number(d.get("default")),
            bool(d.get("allow_infinite", False)),
            d.get("latex"),
        )


BoundSpec = Union[None, Number, Dict[str, str]]  # None = unbounded, or {"param": name}


@dataclass
class VarFamily:
    name: str
    over: List[str] = field(default_factory=list)
    type: str = "continuous"
    lb: BoundSpec = 0
    ub: BoundSpec = None
    #: subsets of the (single) index set whose columns are integer / binary
    integer_subset: Optional[str] = None
    binary_subset: Optional[str] = None
    #: name of each instance column, from the family's index symbols
    column_name: str = "{name}"
    #: replace the characters PuLP replaces in names ("-+[] ->/" -> "_")
    pulp_names: bool = True
    #: index symbols used in column_name and in LaTeX (default: the sets' own)
    indices: List[str] = field(default_factory=list)
    description: str = ""
    latex: Optional[str] = None

    def index_symbols(self, sets: Dict[str, SetDef]) -> List[str]:
        if self.indices:
            return list(self.indices)
        return [sets[s].index if s in sets else "i" for s in self.over]

    def to_dict(self) -> Dict[str, Any]:
        return _drop_none(
            {
                "name": self.name,
                "over": list(self.over),
                "type": self.type,
                "lb": _bound_json(self.lb),
                "ub": _bound_json(self.ub),
                "integer_subset": self.integer_subset,
                "binary_subset": self.binary_subset,
                "column_name": self.column_name,
                "pulp_names": self.pulp_names,
                "indices": list(self.indices) or None,
                "description": self.description,
                "latex": self.latex,
            },
            keep=("lb", "ub"),
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VarFamily":
        return cls(
            d["name"],
            list(d.get("over", [])),
            d.get("type", "continuous"),
            _bound_from_json(d.get("lb", 0)),
            _bound_from_json(d.get("ub")),
            d.get("integer_subset"),
            d.get("binary_subset"),
            d.get("column_name", "{name}"),
            bool(d.get("pulp_names", True)),
            list(d.get("indices", [])),
            d.get("description", ""),
            d.get("latex"),
        )


CoefSpec = Union[None, Number, Dict[str, Any]]  # {"param": name, "index": [...]}


@dataclass
class Term:
    var: Optional[str] = None
    var_index: List[str] = field(default_factory=list)
    coef: CoefSpec = None
    factor: Number = 1
    sum_over: List[IndexSpec] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.sum_over:
            out["sum_over"] = [list(s) for s in self.sum_over]
        if self.coef is not None:
            out["coef"] = (
                {"param": self.coef["param"], "index": list(self.coef.get("index", []))}
                if isinstance(self.coef, dict)
                else json_number(self.coef)
            )
        if to_fraction(self.factor) != 1:
            out["factor"] = json_number(self.factor)
        if self.var is not None:
            out["var"] = self.var
            out["var_index"] = list(self.var_index)
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Term":
        coef = d.get("coef")
        if isinstance(coef, dict):
            coef = {"param": coef["param"], "index": list(coef.get("index", []))}
        elif coef is not None:
            coef = from_json_number(coef)
        return cls(
            d.get("var"),
            list(d.get("var_index", [])),
            coef,
            from_json_number(d.get("factor", 1)),
            [tuple(s) for s in d.get("sum_over", [])],
        )


def param(name: str, *index: str) -> Dict[str, Any]:
    """Shorthand for a parameter reference: ``param("a", "i", "j")``."""
    return {"param": name, "index": list(index)}


@dataclass
class Expr:
    terms: List[Term] = field(default_factory=list)

    def to_dict(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.terms]

    @classmethod
    def from_dict(cls, d: Sequence[Dict[str, Any]]) -> "Expr":
        return cls([Term.from_dict(t) for t in d])

    @property
    def has_variables(self) -> bool:
        return any(t.var is not None for t in self.terms)


@dataclass
class Objective:
    sense: str
    expr: Expr
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sense": self.sense,
            "expr": self.expr.to_dict(),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Objective":
        return cls(d["sense"], Expr.from_dict(d["expr"]), d.get("description", ""))


@dataclass
class ConstraintFamily:
    name: str
    lhs: Expr
    sense: str
    rhs: Expr
    forall: List[IndexSpec] = field(default_factory=list)
    #: lower limit of a two-sided family (sense "range"); rhs is the upper
    low: Optional[Expr] = None
    row_name: str = "{name}"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "name": self.name,
            "forall": [list(s) for s in self.forall],
            "lhs": self.lhs.to_dict(),
            "sense": self.sense,
            "rhs": self.rhs.to_dict(),
            "row_name": self.row_name,
            "description": self.description,
        }
        if self.low is not None:
            out["low"] = self.low.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConstraintFamily":
        return cls(
            d["name"],
            Expr.from_dict(d["lhs"]),
            d["sense"],
            Expr.from_dict(d["rhs"]),
            [tuple(s) for s in d.get("forall", [])],
            Expr.from_dict(d["low"]) if d.get("low") is not None else None,
            d.get("row_name", "{name}"),
            d.get("description", ""),
        )


@dataclass
class ModelDescription:
    name: str
    sets: List[SetDef]
    params: List[ParamDef]
    variables: List[VarFamily]
    objective: Objective
    constraints: List[ConstraintFamily]
    #: phase 3: logical statements compiled to rows (big-M, indicator, ...).
    #: Reserved; must be empty in phase 2.
    logic: List[Dict[str, Any]] = field(default_factory=list)
    description: str = ""

    def set_map(self) -> Dict[str, SetDef]:
        return {s.name: s for s in self.sets}

    def param_map(self) -> Dict[str, ParamDef]:
        return {p.name: p for p in self.params}

    def var_map(self) -> Dict[str, VarFamily]:
        return {v.name: v for v in self.variables}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": FORMAT_ID,
            "version": FORMAT_VERSION,
            "name": self.name,
            "description": self.description,
            "sets": [s.to_dict() for s in self.sets],
            "params": [p.to_dict() for p in self.params],
            "variables": [v.to_dict() for v in self.variables],
            "objective": self.objective.to_dict(),
            "constraints": [c.to_dict() for c in self.constraints],
            "logic": list(self.logic),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelDescription":
        desc = cls(
            d["name"],
            [SetDef.from_dict(s) for s in d.get("sets", [])],
            [ParamDef.from_dict(p) for p in d.get("params", [])],
            [VarFamily.from_dict(v) for v in d.get("variables", [])],
            Objective.from_dict(d["objective"]),
            [ConstraintFamily.from_dict(c) for c in d.get("constraints", [])],
            list(d.get("logic", [])),
            d.get("description", ""),
        )
        validate_description(desc)
        return desc


# ---------------------------------------------------------------------------
#  Data
# ---------------------------------------------------------------------------


@dataclass
class ModelData:
    """Set elements and parameter values; parameter keys are element tuples."""

    sets: Dict[str, List[Element]] = field(default_factory=dict)
    params: Dict[str, Dict[Key, Optional[Fraction]]] = field(default_factory=dict)

    def set_param(
        self, name: str, key: Union[Key, Element], value: Optional[Number]
    ) -> None:
        if not isinstance(key, tuple):
            key = (key,)
        self.params.setdefault(name, {})[key] = (
            None if value is None else to_fraction(value)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sets": {k: list(v) for k, v in self.sets.items()},
            "params": {
                name: [list(key) + [json_number(val)] for key, val in table.items()]
                for name, table in self.params.items()
            },
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelData":
        data = cls(sets={k: list(v) for k, v in d.get("sets", {}).items()})
        for name, entries in d.get("params", {}).items():
            table = data.params.setdefault(name, {})
            for entry in entries:
                table[tuple(entry[:-1])] = from_json_number(entry[-1])
        return data


@dataclass
class BoundModel:
    """A description with its data, plus the steps the data went through."""

    description: ModelDescription
    data: ModelData
    #: how the problem data became this data (named builder steps)
    steps: List[Step] = field(default_factory=list)
    #: "template:<name>" or "generic"
    source: str = "generic"
    title: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "title": self.title,
            "description": self.description.to_dict(),
            "data": self.data.to_dict(),
            "data_steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoundModel":
        steps = [
            Step(s["rule"], s["target"], s["effect"], s.get("latex", ""))
            for s in d.get("data_steps", [])
        ]
        bm = cls(
            ModelDescription.from_dict(d["description"]),
            ModelData.from_dict(d["data"]),
            steps,
            d.get("source", "generic"),
            d.get("title", ""),
        )
        validate_data(bm.description, bm.data)
        return bm


# ---------------------------------------------------------------------------
#  Validation
# ---------------------------------------------------------------------------


def template_fields(template: str) -> List[str]:
    """Field names of a name template; raises on anything but plain fields."""
    fields: List[str] = []
    for _, fname, spec, conv in string.Formatter().parse(template):
        if fname is None:
            continue
        if not fname.isidentifier() or spec or conv:
            raise ValueError(
                f"name template {template!r}: only plain fields like {{i}}"
            )
        fields.append(fname)
    return fields


def _check_expr(
    errors: List[str],
    where: str,
    expr: Expr,
    bound: Dict[str, str],
    desc: ModelDescription,
) -> None:
    sets, params, vars_ = desc.set_map(), desc.param_map(), desc.var_map()
    for k, term in enumerate(expr.terms):
        here = f"{where}, term {k + 1}"
        local = dict(bound)
        for idx, sname in term.sum_over:
            if sname not in sets:
                errors.append(f"{here}: unknown set {sname!r}")
            if idx in local:
                errors.append(f"{here}: index {idx!r} is already bound")
            local[idx] = sname
        if isinstance(term.coef, dict):
            pname = term.coef.get("param")
            if pname not in params:
                errors.append(f"{here}: unknown parameter {pname!r}")
            else:
                index = term.coef.get("index", [])
                if len(index) != len(params[pname].over):
                    errors.append(
                        f"{here}: {pname} takes {len(params[pname].over)} index(es), "
                        f"got {len(index)}"
                    )
                for idx in index:
                    if idx not in local:
                        errors.append(f"{here}: index {idx!r} of {pname} is not bound")
        elif term.coef is not None:
            try:
                to_fraction(term.coef)
            except (TypeError, ValueError):
                errors.append(f"{here}: coefficient {term.coef!r} is not a number")
        if term.var is not None:
            if term.var not in vars_:
                errors.append(f"{here}: unknown variable family {term.var!r}")
            elif len(term.var_index) != len(vars_[term.var].over):
                errors.append(
                    f"{here}: {term.var} takes {len(vars_[term.var].over)} index(es), "
                    f"got {len(term.var_index)}"
                )
            for idx in term.var_index:
                if idx not in local:
                    errors.append(f"{here}: index {idx!r} of {term.var} is not bound")


def _subset_chain(sets: Dict[str, SetDef], name: str) -> List[str]:
    chain, seen = [name], {name}
    while sets.get(chain[-1]) is not None and sets[chain[-1]].subset_of:
        parent = sets[chain[-1]].subset_of
        if parent in seen:
            break
        chain.append(parent)
        seen.add(parent)
    return chain


def description_errors(desc: ModelDescription) -> List[str]:
    errors: List[str] = []
    for label, names in (
        ("set", [s.name for s in desc.sets]),
        ("parameter", [p.name for p in desc.params]),
        ("variable family", [v.name for v in desc.variables]),
        ("constraint family", [c.name for c in desc.constraints]),
    ):
        dups = {n for n in names if names.count(n) > 1}
        if dups:
            errors.append(f"duplicate {label} names: {sorted(dups)}")
    sets, params = desc.set_map(), desc.param_map()

    for s in desc.sets:
        if s.subset_of is not None:
            if s.subset_of not in sets:
                errors.append(f"set {s.name}: parent set {s.subset_of!r} is unknown")
            elif s.name in _subset_chain(sets, s.subset_of):
                errors.append(f"set {s.name}: subset chain loops back to itself")
    for p in desc.params:
        for sname in p.over:
            if sname not in sets:
                errors.append(f"parameter {p.name}: unknown set {sname!r}")
    for v in desc.variables:
        if v.type not in VAR_TYPES:
            errors.append(f"variable {v.name}: unknown type {v.type!r}")
        for sname in v.over:
            if sname not in sets:
                errors.append(f"variable {v.name}: unknown set {sname!r}")
        if v.indices and len(v.indices) != len(v.over):
            errors.append(
                f"variable {v.name}: {len(v.indices)} index symbols for {len(v.over)} sets"
            )
        for sub in (v.integer_subset, v.binary_subset):
            if sub is None:
                continue
            if len(v.over) != 1:
                errors.append(
                    f"variable {v.name}: type subsets need a single index set"
                )
            elif sub not in sets or v.over[0] not in _subset_chain(sets, sub):
                errors.append(
                    f"variable {v.name}: {sub!r} is not a subset of {v.over[0]}"
                )
        for label, b in (("lb", v.lb), ("ub", v.ub)):
            if isinstance(b, dict):
                pname = b.get("param")
                if pname not in params:
                    errors.append(
                        f"variable {v.name}: {label} parameter {pname!r} is unknown"
                    )
                elif params[pname].over != v.over:
                    errors.append(
                        f"variable {v.name}: {label} parameter must be over {v.over}"
                    )
        try:
            fields = template_fields(v.column_name)
            allowed = set(v.index_symbols(sets)) | {"name"}
            for f in fields:
                if f not in allowed:
                    errors.append(
                        f"variable {v.name}: column_name uses unknown field {{{f}}}"
                    )
        except ValueError as exc:
            errors.append(f"variable {v.name}: {exc}")

    if desc.objective.sense not in ("min", "max"):
        errors.append(
            f"objective: sense must be 'min' or 'max', got {desc.objective.sense!r}"
        )
    _check_expr(errors, "objective", desc.objective.expr, {}, desc)

    for c in desc.constraints:
        bound: Dict[str, str] = {}
        for idx, sname in c.forall:
            if sname not in sets:
                errors.append(f"constraint {c.name}: unknown set {sname!r}")
            if idx in bound:
                errors.append(f"constraint {c.name}: index {idx!r} bound twice")
            bound[idx] = sname
        if c.sense not in ROW_SENSES:
            errors.append(f"constraint {c.name}: unknown sense {c.sense!r}")
        if c.sense == "range":
            if c.low is None:
                errors.append(f"constraint {c.name}: a two-sided family needs 'low'")
            elif c.low.has_variables or c.rhs.has_variables:
                errors.append(
                    f"constraint {c.name}: two-sided limits must be constants"
                )
        elif c.low is not None:
            errors.append(f"constraint {c.name}: 'low' is only for sense 'range'")
        _check_expr(errors, f"constraint {c.name} (left)", c.lhs, bound, desc)
        _check_expr(errors, f"constraint {c.name} (right)", c.rhs, bound, desc)
        if c.low is not None:
            _check_expr(errors, f"constraint {c.name} (low)", c.low, bound, desc)
        try:
            for f in template_fields(c.row_name):
                if f not in bound and f != "name":
                    errors.append(
                        f"constraint {c.name}: row_name uses unbound field {{{f}}}"
                    )
        except ValueError as exc:
            errors.append(f"constraint {c.name}: {exc}")

    if desc.logic:
        errors.append(
            "logic: logical statements are not supported yet (phase 3); leave the list empty"
        )
    return errors


def validate_description(desc: ModelDescription) -> None:
    errors = description_errors(desc)
    if errors:
        raise ValueError("invalid model description:\n- " + "\n- ".join(errors))


def data_errors(desc: ModelDescription, data: ModelData) -> List[str]:
    errors: List[str] = []
    sets = desc.set_map()
    members: Dict[str, set] = {}
    for s in desc.sets:
        elems = data.sets.get(s.name)
        if elems is None:
            errors.append(f"set {s.name}: no elements in the data")
            continue
        if len(set(elems)) != len(elems):
            errors.append(f"set {s.name}: repeated elements")
        members[s.name] = set(elems)
    for s in desc.sets:
        if s.subset_of and s.name in members and s.subset_of in members:
            extra = members[s.name] - members[s.subset_of]
            if extra:
                errors.append(
                    f"set {s.name}: {sorted(map(str, extra))} not in {s.subset_of}"
                )
    for p in desc.params:
        table = data.params.get(p.name)
        if table is None:
            if p.default is None:
                errors.append(f"parameter {p.name}: no values in the data")
            continue
        for key, val in table.items():
            if len(key) != len(p.over):
                errors.append(f"parameter {p.name}: key {key} has the wrong length")
                break
            bad = [
                e for e, sname in zip(key, p.over) if e not in members.get(sname, ())
            ]
            if bad:
                errors.append(f"parameter {p.name}: key {key} is outside its sets")
                break
            if val is None and not p.allow_infinite:
                errors.append(f"parameter {p.name}: value for {key} is missing")
                break
    for name in data.sets:
        if name not in sets:
            errors.append(f"data has an undeclared set {name!r}")
    for name in data.params:
        if name not in desc.param_map():
            errors.append(f"data has an undeclared parameter {name!r}")
    return errors


def validate_data(desc: ModelDescription, data: ModelData) -> None:
    errors = data_errors(desc, data)
    if errors:
        raise ValueError("data does not fit the description:\n- " + "\n- ".join(errors))


# ---------------------------------------------------------------------------
#  helpers
# ---------------------------------------------------------------------------


def _drop_none(d: Dict[str, Any], keep: Sequence[str] = ()) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None or k in keep}


def _bound_json(b: BoundSpec):
    if isinstance(b, dict):
        return {"param": b["param"]}
    return json_number(b)


def _bound_from_json(b) -> BoundSpec:
    if isinstance(b, dict):
        return {"param": b["param"]}
    return from_json_number(b)
