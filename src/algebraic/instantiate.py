"""
Instantiate a general form: description + data -> rows -> matrix form.

Rows go through :func:`~src.algebraic.matrix_form.from_rows`, so the result
is the same phase 1 :class:`MatrixForm` that every view, conversion, report
and export already uses.  Changing the data (a new product in a set, say)
and instantiating again gives the new matrix without touching the
description.
"""

import itertools
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .general_form import (
    BoundModel,
    ConstraintFamily,
    Element,
    Expr,
    Key,
    ModelData,
    ModelDescription,
    ParamDef,
    Term,
    VarFamily,
    validate_data,
    validate_description,
)
from .matrix_form import MatrixForm, RawRow, VarSpec, from_rows
from .numbers import to_fraction

_PULP_ILLEGAL = str.maketrans({ch: "_" for ch in "-+[] ->/"})


def pulp_name(name: str) -> str:
    """The name PuLP gives a variable called *name*."""
    return name.translate(_PULP_ILLEGAL)


class _Param:
    """Parameter lookup with a default and a lazily built partial-key index."""

    def __init__(self, pdef: ParamDef, table: Dict[Key, Optional[Fraction]]):
        self.pdef = pdef
        self.table = table
        self._by_positions: Dict[Tuple[int, ...], Dict[Key, List[Key]]] = {}

    def value(self, key: Key) -> Optional[Fraction]:
        if key in self.table:
            return self.table[key]
        if self.pdef.default is not None:
            return to_fraction(self.pdef.default)
        shown = key[0] if len(key) == 1 else key
        raise ValueError(f"parameter {self.pdef.name} has no value for {shown!r}")

    @property
    def sparse(self) -> bool:
        return self.pdef.default is not None and to_fraction(self.pdef.default) == 0

    def keys_matching(self, fixed: Dict[int, Element]) -> List[Key]:
        positions = tuple(sorted(fixed))
        index = self._by_positions.get(positions)
        if index is None:
            index = {}
            for key in self.table:
                index.setdefault(tuple(key[p] for p in positions), []).append(key)
            self._by_positions[positions] = index
        return index.get(tuple(fixed[p] for p in positions), [])


@dataclass
class Instance:
    """The matrix form plus where each column and row came from."""

    matrix: MatrixForm
    #: (variable family, element tuple) for every column
    columns: List[Tuple[str, Key]] = field(default_factory=list)
    #: (constraint family, {index: element}) for every row
    rows: List[Tuple[str, Dict[str, Element]]] = field(default_factory=list)


class _Instantiator:
    def __init__(self, desc: ModelDescription, data: ModelData):
        self.desc = desc
        self.data = data
        self.sets = {name: list(elems) for name, elems in data.sets.items()}
        self.members = {name: set(elems) for name, elems in self.sets.items()}
        self.params = {
            p.name: _Param(p, data.params.get(p.name, {})) for p in desc.params
        }
        self.var_families = desc.var_map()
        self.col_of: Dict[Tuple[str, Key], str] = {}

    # -- columns -------------------------------------------------------------
    def columns(self) -> Tuple[List[VarSpec], List[Tuple[str, Key]]]:
        specs: List[VarSpec] = []
        origin: List[Tuple[str, Key]] = []
        set_defs = self.desc.set_map()
        used = set()
        for fam in self.desc.variables:
            symbols = fam.index_symbols(set_defs)
            int_set = self.members.get(fam.integer_subset or "", set())
            bin_set = self.members.get(fam.binary_subset or "", set())
            for key in itertools.product(*(self.sets[s] for s in fam.over)):
                fields = dict(zip(symbols, key))
                fields["name"] = fam.name
                name = fam.column_name.format(**fields)
                if fam.pulp_names:
                    name = pulp_name(name)
                if name in used:
                    raise ValueError(f"two columns are both named {name!r}")
                used.add(name)
                vtype = fam.type
                if key and key[0] in bin_set:
                    vtype = "binary"
                elif key and key[0] in int_set:
                    vtype = "integer"
                specs.append(
                    VarSpec(
                        name,
                        lb=self._bound(fam, fam.lb, key),
                        ub=self._bound(fam, fam.ub, key),
                        type=vtype,
                    )
                )
                self.col_of[(fam.name, key)] = name
                origin.append((fam.name, key))
        return specs, origin

    def _bound(self, fam: VarFamily, spec, key: Key):
        if isinstance(spec, dict):
            return self.params[spec["param"]].value(key)
        return spec

    # -- expressions -------------------------------------------------------------
    def _coef(self, term: Term, binding: Dict[str, Element]) -> Fraction:
        factor = to_fraction(term.factor)
        if term.coef is None:
            return factor
        if isinstance(term.coef, dict):
            p = self.params[term.coef["param"]]
            key = tuple(binding[i] for i in term.coef.get("index", []))
            val = p.value(key)
            if val is None:
                raise ValueError(f"parameter {p.pdef.name} is infinite at {key!r}")
            return factor * val
        return factor * to_fraction(term.coef)

    def _sum_bindings(
        self, term: Term, binding: Dict[str, Element]
    ) -> Iterator[Dict[str, Element]]:
        if not term.sum_over:
            yield binding
            return
        sum_idx = [i for i, _ in term.sum_over]
        coef = term.coef
        if isinstance(coef, dict) and self.params[coef["param"]].sparse:
            index = coef.get("index", [])
            if all(i in index for i in sum_idx):
                # iterate only the nonzero entries of a sparse parameter
                p = self.params[coef["param"]]
                fixed = {
                    pos: binding[i] for pos, i in enumerate(index) if i not in sum_idx
                }
                for key in p.keys_matching(fixed):
                    local = dict(binding)
                    ok = True
                    for pos, i in enumerate(index):
                        if i in sum_idx:
                            if i in local and local[i] != key[pos]:
                                ok = False
                                break
                            local[i] = key[pos]
                    if ok and all(
                        local[i] in self.members[s] for i, s in term.sum_over
                    ):
                        yield local
                return
        for combo in itertools.product(*(self.sets[s] for _, s in term.sum_over)):
            local = dict(binding)
            local.update(zip(sum_idx, combo))
            yield local

    def expand(self, expr: Expr, binding: Dict[str, Element]) -> List:
        out: List = []
        for term in expr.terms:
            for local in self._sum_bindings(term, binding):
                coef = self._coef(term, local)
                if term.var is None:
                    out.append(coef)
                    continue
                if coef == 0:
                    continue
                key = tuple(local[i] for i in term.var_index)
                col = self.col_of.get((term.var, key))
                if col is None:
                    shown = key[0] if len(key) == 1 else key
                    raise ValueError(f"{term.var} has no column for {shown!r}")
                out.append((coef, col))
        return out

    def _constant(self, expr: Optional[Expr], binding) -> Optional[Fraction]:
        if expr is None:
            return None
        return sum((c for c in self.expand(expr, binding)), Fraction(0))

    # -- rows ----------------------------------------------------------------------
    def rows(self) -> Tuple[List[RawRow], List[Tuple[str, Dict[str, Element]]]]:
        raw: List[RawRow] = []
        origin: List[Tuple[str, Dict[str, Element]]] = []
        for fam in self.desc.constraints:
            for binding in self._forall(fam):
                fields = dict(binding)
                fields["name"] = fam.name
                name = fam.row_name.format(**fields)
                lhs = self.expand(fam.lhs, binding)
                if fam.sense == "range":
                    raw.append(
                        RawRow(
                            name,
                            lhs,
                            "range",
                            [self._constant(fam.rhs, binding)],
                            low=self._constant(fam.low, binding),
                        )
                    )
                else:
                    raw.append(
                        RawRow(name, lhs, fam.sense, self.expand(fam.rhs, binding))
                    )
                origin.append((fam.name, binding))
        return raw, origin

    def _forall(self, fam: ConstraintFamily) -> Iterator[Dict[str, Element]]:
        idx = [i for i, _ in fam.forall]
        for combo in itertools.product(*(self.sets[s] for _, s in fam.forall)):
            yield dict(zip(idx, combo))


def instantiate(
    desc: ModelDescription, data: ModelData, name: Optional[str] = None
) -> Instance:
    """Build the matrix form of *desc* filled with *data*."""
    validate_description(desc)
    validate_data(desc, data)
    inst = _Instantiator(desc, data)
    variables, col_origin = inst.columns()
    rows, row_origin = inst.rows()
    objective = inst.expand(desc.objective.expr, {})
    matrix = from_rows(
        variables, objective, rows, sense=desc.objective.sense, name=name or desc.name
    )
    return Instance(matrix, col_origin, row_origin)


def instantiate_bound(model: BoundModel) -> Instance:
    return instantiate(model.description, model.data)


def element_label(e: Element) -> str:
    return str(e)


def describe_binding(binding: Dict[str, Element]) -> str:
    return ", ".join(f"{k} = {v}" for k, v in binding.items())


def set_sizes(data: ModelData, names: Sequence[str]) -> Dict[str, int]:
    return {n: len(data.sets.get(n, [])) for n in names}
