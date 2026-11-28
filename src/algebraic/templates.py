"""
General forms for the problem types the app already knows, plus a generic
fallback for any linear model.

Each template takes the same ``problem_data`` the model generator uses and
reads its numbers through the generator's own preparation methods
(``structured_model_data``, ``prepare_transportation_data``, ...) with the
AI switched off, so a template cannot drift from the builder.  Whatever the
builder does to the data before building (balancing a transportation
problem, reserving knapsack capacity, skipping a row it cannot read) is
recorded as a named step.

The description a template returns depends only on the problem type, never
on the data: adding a product changes the data, not the description.
"""

from fractions import Fraction
from typing import Any, Dict, List, Optional

from .general_form import (
    BoundModel,
    ConstraintFamily,
    Expr,
    ModelData,
    ModelDescription,
    Objective,
    ParamDef,
    SetDef,
    Term,
    VarFamily,
    param,
)
from .matrix_form import MatrixForm
from .numbers import fmt_number, to_fraction
from .steps import Step

LP_TYPES = ("linear_programming", "integer_programming", "mixed_integer_programming")
TEMPLATE_TITLES = {
    "product_mix": "Product mix / resource allocation (LP, IP, MIP)",
    "transportation": "Transportation",
    "assignment": "Assignment",
    "knapsack": "Knapsack with mandatory and forbidden items",
    "generic": "Generic linear form (from the matrix)",
}


class TemplateNotApplicable(ValueError):
    """The problem data does not fit a template (or would need the AI)."""


def _offline_generator():
    """A ModelGenerator with no API client: its helpers never call the AI."""
    from src.modeling.model_generator import ModelGenerator

    gen = ModelGenerator.__new__(ModelGenerator)
    gen.api_client = None
    gen.model = None
    return gen


def _sum(index: str, set_name: str, coef, var: str, var_index) -> Term:
    return Term(
        var=var, var_index=list(var_index), coef=coef, sum_over=[(index, set_name)]
    )


# ---------------------------------------------------------------------------
#  Product mix / resource allocation (LP, IP, MIP)
# ---------------------------------------------------------------------------


def product_mix_description() -> ModelDescription:
    a_x = lambda i: _sum("j", "P", param("a", i, "j"), "x", ["j"])  # noqa: E731
    families = []
    for name, subset, sense, word in (
        ("at_most", "R_le", "<=", "at most"),
        ("at_least", "R_ge", ">=", "at least"),
        ("exactly", "R_eq", "=", "exactly"),
    ):
        families.append(
            ConstraintFamily(
                name,
                Expr([a_x("i")]),
                sense,
                Expr([Term(coef=param("b", "i"))]),
                forall=[("i", subset)],
                row_name="{i}",
                description=f"resource i uses {word} b_i",
            )
        )
    return ModelDescription(
        name="product_mix",
        description=TEMPLATE_TITLES["product_mix"],
        sets=[
            SetDef("P", "j", "decision variables (products, activities)"),
            SetDef("R", "i", "constraints (resources, requirements)"),
            SetDef("R_le", "i", "≤ rows", "R", "R^{\\le}"),
            SetDef("R_ge", "i", "≥ rows", "R", "R^{\\ge}"),
            SetDef("R_eq", "i", "= rows", "R", "R^{=}"),
            SetDef("P_int", "j", "integer variables", "P", "P^{\\mathbb{Z}}"),
            SetDef("P_bin", "j", "binary variables", "P", "P^{01}"),
        ],
        params=[
            ParamDef("c", ["P"], "objective coefficient of j (profit or cost)"),
            ParamDef("a", ["R", "P"], "use of resource i per unit of j", default=0),
            ParamDef("b", ["R"], "right side of row i (amount available or required)"),
        ],
        variables=[
            VarFamily(
                "x",
                ["P"],
                lb=0,
                integer_subset="P_int",
                binary_subset="P_bin",
                column_name="{j}",
                description="level of activity j",
            )
        ],
        objective=Objective("max", Expr([_sum("j", "P", param("c", "j"), "x", ["j"])])),
        constraints=families,
    )


def product_mix(problem_data: Dict[str, Any]) -> BoundModel:
    gen = _offline_generator()
    try:
        prepared = gen.structured_model_data(problem_data)
    except ValueError as exc:
        raise TemplateNotApplicable(
            f"the data is incomplete without the AI: {exc}"
        ) from exc
    var_defs = problem_data.get("decision_variables", [])
    names: List[str] = prepared["var_names"]
    types: Dict[str, str] = {}
    for v in var_defs:
        types[v["name"]] = gen._CAT_MAP.get(v.get("type", "continuous"), "Continuous")

    data = ModelData()
    data.sets["P"] = list(names)
    data.sets["P_int"] = [n for n in names if types.get(n) == "Integer"]
    data.sets["P_bin"] = [n for n in names if types.get(n) == "Binary"]
    for n, coef in zip(names, prepared["obj_coeffs"]):
        data.set_param("c", n, coef)

    steps: List[Step] = [
        Step("builder_padding", "objective", note) for note in prepared["notes"]
    ]
    rows: List[str] = []
    by_sense: Dict[str, List[str]] = {"<=": [], ">=": [], "=": []}
    for idx, con in enumerate(prepared["constraints"]):
        try:
            rname, terms, sense, rhs = gen.parse_constraint(con, names, idx)
        except Exception as exc:  # the builder skips these with a warning
            steps.append(
                Step(
                    "builder_skipped_row",
                    f"constraint {idx + 1}",
                    f"the builder could not read {con!r} ({exc}) and left it out",
                )
            )
            continue
        if rname in rows:
            steps.append(
                Step(
                    "builder_duplicate",
                    f"row {rname}",
                    "a second row with this name; PuLP refuses it, so the builder left it out",
                )
            )
            continue
        rows.append(rname)
        by_sense[sense].append(rname)
        coefs: Dict[str, Fraction] = {}
        for coef, var in terms:
            coefs[var] = coefs.get(var, Fraction(0)) + to_fraction(coef)
        for var, coef in coefs.items():
            if coef != 0:
                data.set_param("a", (rname, var), coef)
        data.set_param("b", rname, rhs)
    data.sets["R"] = rows
    data.sets["R_le"] = by_sense["<="]
    data.sets["R_ge"] = by_sense[">="]
    data.sets["R_eq"] = by_sense["="]
    data.params.setdefault("a", {})

    desc = product_mix_description()
    desc.objective.sense = (
        "max" if problem_data.get("objective") == "maximize" else "min"
    )
    return BoundModel(
        desc, data, steps, "template:product_mix", TEMPLATE_TITLES["product_mix"]
    )


# ---------------------------------------------------------------------------
#  Transportation
# ---------------------------------------------------------------------------


def transportation_description() -> ModelDescription:
    return ModelDescription(
        name="transportation",
        description=TEMPLATE_TITLES["transportation"],
        sets=[
            SetDef("W", "i", "sources (warehouses), numbered from 0"),
            SetDef("S", "j", "destinations (stores), numbered from 0"),
        ],
        params=[
            ParamDef("c", ["W", "S"], "cost per unit shipped from i to j"),
            ParamDef("s", ["W"], "supply at source i"),
            ParamDef("d", ["S"], "demand at destination j"),
        ],
        variables=[
            VarFamily(
                "x",
                ["W", "S"],
                lb=0,
                column_name="ship_({i}, {j})",
                description="units shipped from i to j",
            )
        ],
        objective=Objective(
            "min",
            Expr(
                [
                    Term(
                        var="x",
                        var_index=["i", "j"],
                        coef=param("c", "i", "j"),
                        sum_over=[("i", "W"), ("j", "S")],
                    )
                ]
            ),
            "total shipping cost",
        ),
        constraints=[
            ConstraintFamily(
                "supply",
                Expr([_sum("j", "S", None, "x", ["i", "j"])]),
                "=",
                Expr([Term(coef=param("s", "i"))]),
                forall=[("i", "W")],
                row_name="Supply_{i}",
                description="each source ships out its supply",
            ),
            ConstraintFamily(
                "demand",
                Expr([_sum("i", "W", None, "x", ["i", "j"])]),
                "=",
                Expr([Term(coef=param("d", "j"))]),
                forall=[("j", "S")],
                row_name="Demand_{j}",
                description="each destination receives its demand",
            ),
        ],
    )


def transportation(problem_data: Dict[str, Any]) -> BoundModel:
    gen = _offline_generator()
    try:
        prep = gen.prepare_transportation_data(problem_data)
    except ValueError as exc:
        raise TemplateNotApplicable(str(exc)) from exc
    supply, demand, costs = prep["supply"], prep["demand"], prep["costs"]
    data = ModelData()
    data.sets["W"] = list(range(len(supply)))
    data.sets["S"] = list(range(len(demand)))
    for i, si in enumerate(supply):
        data.set_param("s", i, si)
    for j, dj in enumerate(demand):
        data.set_param("d", j, dj)
    for i, row in enumerate(costs):
        for j, cij in enumerate(row):
            data.set_param("c", (i, j), cij)

    steps: List[Step] = []
    if prep["uniform_costs"]:
        steps.append(
            Step(
                "builder_uniform_cost",
                "parameter c",
                "the data gave no costs, so the builder uses cost 1 on every route",
            )
        )
    dummy = prep["dummy"]
    total_s = sum(prep["original_supply"])
    total_d = sum(prep["original_demand"])
    if dummy is not None:
        kind = "destination" if dummy["kind"] == "destination" else "source"
        where = "S" if kind == "destination" else "W"
        what = "demand" if kind == "destination" else "supply"
        steps.append(
            Step(
                "builder_balance",
                f"set {where}",
                f"supply {fmt_number(to_fraction(total_s))} and demand "
                f"{fmt_number(to_fraction(total_d))} differ, so the builder adds dummy "
                f"{kind} {dummy['index']} with {what} {fmt_number(to_fraction(dummy['amount']))} "
                "and zero cost; with totals equal, the ≤ supply and ≥ demand rows of the "
                "textbook model become equalities",
                "\\sum_{i} s_i = \\sum_{j} d_j",
            )
        )
    return BoundModel(
        transportation_description(),
        data,
        steps,
        "template:transportation",
        TEMPLATE_TITLES["transportation"],
    )


# ---------------------------------------------------------------------------
#  Assignment
# ---------------------------------------------------------------------------


def assignment_description() -> ModelDescription:
    one = Expr([Term(coef=1)])
    return ModelDescription(
        name="assignment",
        description=TEMPLATE_TITLES["assignment"],
        sets=[
            SetDef("A", "i", "agents (workers), numbered from 0"),
            SetDef("T", "j", "tasks, numbered from 0"),
        ],
        params=[ParamDef("c", ["A", "T"], "cost of giving task j to agent i")],
        variables=[
            VarFamily(
                "x",
                ["A", "T"],
                type="binary",
                lb=0,
                ub=1,
                column_name="assign_({i}, {j})",
                description="1 if agent i does task j",
            )
        ],
        objective=Objective(
            "min",
            Expr(
                [
                    Term(
                        var="x",
                        var_index=["i", "j"],
                        coef=param("c", "i", "j"),
                        sum_over=[("i", "A"), ("j", "T")],
                    )
                ]
            ),
            "total cost",
        ),
        constraints=[
            ConstraintFamily(
                "one_task_each",
                Expr([_sum("j", "T", None, "x", ["i", "j"])]),
                "=",
                one,
                forall=[("i", "A")],
                row_name="Agent_{i}",
                description="each agent does exactly one task",
            ),
            ConstraintFamily(
                "one_agent_each",
                Expr([_sum("i", "A", None, "x", ["i", "j"])]),
                "=",
                one,
                forall=[("j", "T")],
                row_name="Task_{j}",
                description="each task is done by exactly one agent",
            ),
        ],
    )


def assignment(problem_data: Dict[str, Any]) -> BoundModel:
    gen = _offline_generator()
    try:
        costs = gen._extract_assignment_data(problem_data)["cost_matrix"]
    except ValueError as exc:
        raise TemplateNotApplicable(str(exc)) from exc
    n = len(costs)
    m = len(costs[0]) if costs else n
    data = ModelData()
    data.sets["A"] = list(range(n))
    data.sets["T"] = list(range(m))
    for i in range(n):
        for j in range(m):
            data.set_param("c", (i, j), costs[i][j])
    steps: List[Step] = []
    return BoundModel(
        assignment_description(),
        data,
        steps,
        "template:assignment",
        TEMPLATE_TITLES["assignment"],
    )


# ---------------------------------------------------------------------------
#  Knapsack with mandatory and forbidden items
# ---------------------------------------------------------------------------


def knapsack_description() -> ModelDescription:
    return ModelDescription(
        name="knapsack",
        description=TEMPLATE_TITLES["knapsack"],
        sets=[
            SetDef("I", "k", "items"),
            SetDef("M", "k", "items that must be included", "I"),
            SetDef("F", "k", "items that must be left out", "I"),
        ],
        params=[
            ParamDef("v", ["I"], "value of item k"),
            ParamDef("w", ["I"], "weight of item k"),
            ParamDef("C", [], "capacity"),
            ParamDef("Q", [], "capacity reserved for other uses", default=0),
        ],
        variables=[
            VarFamily(
                "x",
                ["I"],
                type="binary",
                lb=0,
                ub=1,
                column_name="{k}",
                description="1 if item k is packed",
            )
        ],
        objective=Objective(
            "max", Expr([_sum("k", "I", param("v", "k"), "x", ["k"])]), "total value"
        ),
        constraints=[
            ConstraintFamily(
                "capacity",
                Expr([_sum("k", "I", param("w", "k"), "x", ["k"])]),
                "<=",
                Expr([Term(coef=param("C")), Term(coef=param("Q"), factor=-1)]),
                row_name="Weight_Limit",
                description="packed weight fits the capacity left",
            ),
            ConstraintFamily(
                "must_include",
                Expr([Term(var="x", var_index=["k"])]),
                "=",
                Expr([Term(coef=1)]),
                forall=[("k", "M")],
                row_name="Must_Include_{k}",
                description="mandatory items are packed",
            ),
            ConstraintFamily(
                "must_exclude",
                Expr([Term(var="x", var_index=["k"])]),
                "=",
                Expr([Term(coef=0)]),
                forall=[("k", "F")],
                row_name="Must_Exclude_{k}",
                description="forbidden items are left out",
            ),
        ],
    )


def knapsack(problem_data: Dict[str, Any]) -> BoundModel:
    from src.modeling.model_generator import InfeasibleModelError

    gen = _offline_generator()
    try:
        prep = gen.prepare_knapsack_data(problem_data)
    except InfeasibleModelError as exc:
        raise TemplateNotApplicable(f"the builder rejects this data: {exc}") from exc
    except ValueError as exc:
        raise TemplateNotApplicable(str(exc)) from exc
    names = list(prep["item_names"])
    if len(set(names)) != len(names):
        raise TemplateNotApplicable("two items share a name")
    data = ModelData()
    data.sets["I"] = names
    data.sets["M"] = [names[i] for i in sorted(prep["mandatory"])]
    data.sets["F"] = [names[i] for i in sorted(prep["forbidden"])]
    for k, (v, w) in enumerate(zip(prep["values"], prep["weights"])):
        data.set_param("v", names[k], v)
        data.set_param("w", names[k], w)
    data.set_param("C", (), prep["capacity"])
    reserved = prep["reserved_capacity"] or 0
    data.set_param("Q", (), reserved)
    steps: List[Step] = []
    if reserved:
        left = to_fraction(prep["capacity"]) - to_fraction(reserved)
        steps.append(
            Step(
                "builder_reserved",
                "row Weight_Limit",
                f"{fmt_number(to_fraction(reserved))} of the capacity "
                f"{fmt_number(to_fraction(prep['capacity']))} is reserved, so the items share "
                f"{fmt_number(left)}",
            )
        )
    desc = knapsack_description()
    desc.objective.sense = (
        "max" if problem_data.get("objective", "maximize") == "maximize" else "min"
    )
    return BoundModel(
        desc, data, steps, "template:knapsack", TEMPLATE_TITLES["knapsack"]
    )


# ---------------------------------------------------------------------------
#  Dispatch
# ---------------------------------------------------------------------------

TEMPLATES = {
    "product_mix": product_mix,
    "transportation": transportation,
    "assignment": assignment,
    "knapsack": knapsack,
}


def template_name(problem_data: Optional[Dict[str, Any]]) -> Optional[str]:
    """The template that fits *problem_data*, or ``None``."""
    if not problem_data:
        return None
    if problem_data.get("mps_file_path") or problem_data.get("source") in (
        "mps_file",
        "miplib",
    ):
        return None
    ptype = problem_data.get("problem_type")
    if ptype in LP_TYPES:
        return "product_mix"
    if ptype in ("transportation", "assignment", "knapsack"):
        return ptype
    return None


def from_problem_data(problem_data: Dict[str, Any]) -> BoundModel:
    name = template_name(problem_data)
    if name is None:
        raise TemplateNotApplicable(
            f"no template for problem type {problem_data.get('problem_type')!r}"
        )
    return TEMPLATES[name](problem_data)


# ---------------------------------------------------------------------------
#  Generic fallback: the general form read off the matrix
# ---------------------------------------------------------------------------


def generic_description() -> ModelDescription:
    a_x = Expr([_sum("j", "J", param("a", "i", "j"), "x", ["j"])])
    b_i = Expr([Term(coef=param("b", "i"))])
    families = [
        ConstraintFamily("at_most", a_x, "<=", b_i, [("i", "I_le")], row_name="{i}"),
        ConstraintFamily("at_least", a_x, ">=", b_i, [("i", "I_ge")], row_name="{i}"),
        ConstraintFamily("exactly", a_x, "=", b_i, [("i", "I_eq")], row_name="{i}"),
        ConstraintFamily(
            "between",
            a_x,
            "range",
            b_i,
            [("i", "I_rng")],
            low=Expr([Term(coef=param("b_low", "i"))]),
            row_name="{i}",
        ),
    ]
    return ModelDescription(
        name="generic",
        description=TEMPLATE_TITLES["generic"],
        sets=[
            SetDef("J", "j", "columns (variables)"),
            SetDef("I", "i", "rows (constraints)"),
            SetDef("I_le", "i", "≤ rows", "I", "I^{\\le}"),
            SetDef("I_ge", "i", "≥ rows", "I", "I^{\\ge}"),
            SetDef("I_eq", "i", "= rows", "I", "I^{=}"),
            SetDef("I_rng", "i", "two-sided rows", "I", "I^{\\lessgtr}"),
            SetDef("J_int", "j", "integer columns", "J", "J^{\\mathbb{Z}}"),
            SetDef("J_bin", "j", "binary columns", "J", "J^{01}"),
        ],
        params=[
            ParamDef("c", ["J"], "objective coefficient", default=0),
            ParamDef("c0", [], "objective constant", default=0, latex="c_0"),
            ParamDef("a", ["I", "J"], "coefficient of column j in row i", default=0),
            ParamDef("b", ["I"], "right side (upper limit of a two-sided row)"),
            ParamDef(
                "b_low",
                ["I"],
                "lower limit of a two-sided row",
                default=0,
                latex="b^{\\text{low}}",
            ),
            ParamDef(
                "l",
                ["J"],
                "lower bound (none = −∞)",
                allow_infinite=True,
                latex="\\ell",
            ),
            ParamDef("u", ["J"], "upper bound (none = +∞)", allow_infinite=True),
        ],
        variables=[
            VarFamily(
                "x",
                ["J"],
                lb={"param": "l"},
                ub={"param": "u"},
                integer_subset="J_int",
                binary_subset="J_bin",
                column_name="{j}",
                pulp_names=False,
            )
        ],
        objective=Objective(
            "min",
            Expr([_sum("j", "J", param("c", "j"), "x", ["j"]), Term(coef=param("c0"))]),
        ),
        constraints=families,
    )


def generic(mf: MatrixForm) -> BoundModel:
    """The general form of any linear model, read off its matrix form."""
    data = ModelData()
    if len(set(mf.row_names)) != len(mf.row_names):
        raise ValueError("row names must be unique for the generic form")
    data.sets["J"] = list(mf.variables)
    data.sets["I"] = list(mf.row_names)
    for key, sense in (
        ("I_le", "<="),
        ("I_ge", ">="),
        ("I_eq", "="),
        ("I_rng", "range"),
    ):
        data.sets[key] = [r for r, s in zip(mf.row_names, mf.row_senses) if s == sense]
    data.sets["J_int"] = [
        v for v, t in zip(mf.variables, mf.var_types) if t == "integer"
    ]
    data.sets["J_bin"] = [
        v for v, t in zip(mf.variables, mf.var_types) if t == "binary"
    ]
    data.params = {"c": {}, "c0": {}, "a": {}, "b": {}, "b_low": {}, "l": {}, "u": {}}
    for v, cj in zip(mf.variables, mf.c):
        if cj != 0:
            data.params["c"][(v,)] = cj
    data.params["c0"][()] = mf.c0
    for i, row in enumerate(mf.rows):
        r = mf.row_names[i]
        for j, a in row.items():
            data.params["a"][(r, mf.variables[j])] = a
        data.params["b"][(r,)] = mf.b[i]
        if mf.b_low[i] is not None:
            data.params["b_low"][(r,)] = mf.b_low[i]
    for j, v in enumerate(mf.variables):
        lb, ub = mf.lb[j], mf.ub[j]
        if mf.var_types[j] == "binary":
            lb, ub = Fraction(0), Fraction(1)
        data.params["l"][(v,)] = lb
        data.params["u"][(v,)] = ub
    desc = generic_description()
    desc.objective.sense = mf.sense
    return BoundModel(desc, data, [], "generic", TEMPLATE_TITLES["generic"])
