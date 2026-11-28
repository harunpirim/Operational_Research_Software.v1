"""
Tests for the general (indexed) form and its regenerate-and-compare check.

Each template must instantiate to exactly the matrix of the model the app
builds from the same problem data.  No API key is needed: the generator is
used without an API client.
"""

import copy
import json
import time
from fractions import Fraction as F

import numpy as np
import pulp
import pytest

from src.algebraic import from_pulp
from src.algebraic.compare import compare
from src.algebraic.general_check import general_forms
from src.algebraic.general_form import (
    BoundModel,
    ModelData,
    ModelDescription,
    validate_description,
)
from src.algebraic.general_latex import general_latex, param_table, to_json, to_latex
from src.algebraic.instantiate import instantiate, instantiate_bound
from src.algebraic.templates import (
    TemplateNotApplicable,
    from_problem_data,
    generic,
    product_mix_description,
)
from src.modeling.model_generator import ModelGenerator

# --- problem data in the shape the classifier / DataExtractor produce --------

FURNITURE = {
    "problem_type": "linear_programming",
    "objective": "maximize",
    "confidence": 0.95,
    "decision_variables": [
        {"name": "x_T", "type": "continuous", "description": "tables"},
        {"name": "x_C", "type": "continuous", "description": "chairs"},
    ],
    "parameters": {"objective_coefficients": [50, 30]},
    "constraints": [
        {"name": "labor", "expression": "3*x_T + 2*x_C <= 240", "sense": "<="},
        {"name": "material", "expression": "x_T + x_C <= 100", "sense": "<="},
    ],
}

# the app's own examples (sidebar "Load Example")
TRANSPORTATION = {
    "problem_type": "transportation",
    "objective": "minimize",
    "confidence": 0.95,
    "parameters": {
        "supply": [100, 150, 200],
        "demand": [80, 120, 90, 110],
        "costs": [[5, 8, 6, 7], [6, 7, 9, 5], [8, 6, 7, 9]],
    },
}
ASSIGNMENT = {
    "problem_type": "assignment",
    "objective": "minimize",
    "confidence": 0.95,
    "parameters": {
        "cost_matrix": [[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]]
    },
}
KNAPSACK = {
    "problem_type": "knapsack",
    "objective": "maximize",
    "confidence": 0.95,
    "parameters": {
        "capacity": 300,
        "weights": [40, 15, 45, 50, 60, 100, 120],
        "values": [15.0, 40.0, 13.33, 12.0, 10.0, 6.0, 5.0],
        "item_names": ["mapua", "t1", "t2", "t3", "t4", "t5", "t6"],
        "mandatory_items": ["mapua"],
        "forbidden_items": ["t3"],
    },
}


def _generator():
    gen = ModelGenerator()
    gen.api_client = None
    return gen


def _built(problem_data):
    return from_pulp(_generator().generate(copy.deepcopy(problem_data)))


def _assert_reproduces(problem_data):
    bm = from_problem_data(copy.deepcopy(problem_data))
    inst = instantiate_bound(bm)
    check = compare(inst.matrix, _built(problem_data))
    assert check.equal, check.difference_lines()
    return bm, inst, check


# ---------------------------------------------------------------------------
#  Templates reproduce the app's models
# ---------------------------------------------------------------------------


def test_furniture_general_form_reproduces_built_model():
    bm, inst, check = _assert_reproduces(FURNITURE)
    assert bm.source == "template:product_mix"
    assert bm.data.sets["P"] == ["x_T", "x_C"]
    assert bm.data.sets["R_le"] == ["labor", "material"]
    assert bm.data.params["a"][("labor", "x_T")] == 3
    assert _ints(inst.matrix.dense()) == [[3, 2], [1, 1]]
    assert inst.matrix.c == [50, 30] and inst.matrix.sense == "max"
    assert check.relabelled_rows == 0


def test_furniture_from_a_coefficient_matrix():
    data = copy.deepcopy(FURNITURE)
    del data["constraints"]
    data["parameters"].update(
        {"constraint_coefficients": [[3, 2], [1, 1]], "constraint_rhs": [240, 100]}
    )
    bm, inst, _ = _assert_reproduces(data)
    assert bm.data.sets["R"] == ["c_0", "c_1"]


def test_mixed_integer_product_mix():
    data = {
        "problem_type": "mixed_integer_programming",
        "objective": "minimize",
        "confidence": 0.9,
        "decision_variables": [
            {"name": "a", "type": "integer"},
            {"name": "b", "type": "binary"},
            {"name": "c"},
        ],
        "parameters": {"costs": [3, 5, 1]},
        "constraints": [
            {"name": "cover", "expression": "a + b + c >= 2"},
            {"name": "link", "expression": "a - 4b <= 0"},
            {"name": "eq", "expression": "a + c + a = 3"},  # a appears twice
            {"name": "broken", "expression": ""},
        ],
    }
    bm, inst, _ = _assert_reproduces(data)
    assert bm.data.sets["P_int"] == ["a"] and bm.data.sets["P_bin"] == ["b"]
    assert bm.data.sets["R_ge"] == ["cover"] and bm.data.sets["R_eq"] == ["eq"]
    assert bm.data.params["a"][("eq", "a")] == 2
    assert [s.rule for s in bm.steps] == ["builder_skipped_row"]
    assert inst.matrix.integer_names == ["a", "b"]


def test_transportation_general_form_and_balancing_step():
    bm, inst, check = _assert_reproduces(TRANSPORTATION)
    assert bm.data.sets["W"] == [0, 1, 2]
    assert bm.data.sets["S"] == [0, 1, 2, 3, 4]  # dummy store 4
    assert bm.data.params["d"][(4,)] == 50
    assert bm.data.params["c"][(2, 4)] == 0
    (step,) = bm.steps
    assert step.rule == "builder_balance"
    assert "dummy destination 4 with demand 50" in step.effect
    assert (inst.matrix.m, inst.matrix.n) == (8, 15)
    assert inst.matrix.variables[1] == "ship_(0,_1)"


def test_transportation_with_short_supply_adds_a_dummy_source():
    data = copy.deepcopy(TRANSPORTATION)
    data["parameters"]["supply"] = [50, 100, 150]
    bm, _, _ = _assert_reproduces(data)
    assert bm.data.sets["W"] == [0, 1, 2, 3]
    assert "dummy source 3 with supply 100" in bm.steps[0].effect


def test_assignment_general_form():
    bm, inst, _ = _assert_reproduces(ASSIGNMENT)
    assert (inst.matrix.m, inst.matrix.n) == (8, 16)
    assert set(inst.matrix.var_types) == {"binary"}
    assert bm.steps == []


def test_knapsack_with_mandatory_and_forbidden_items():
    bm, inst, check = _assert_reproduces(KNAPSACK)
    assert bm.data.sets["M"] == ["mapua"] and bm.data.sets["F"] == ["t3"]
    assert bm.data.params["v"][("t2",)] == F(1333, 100)
    assert inst.matrix.m == 3
    # the builder labels these rows by item number, the template by item name
    assert check.relabelled_rows == 2


def test_knapsack_reserved_capacity_is_a_named_step():
    data = copy.deepcopy(KNAPSACK)
    data["parameters"]["reserved_capacity"] = 40
    bm, inst, _ = _assert_reproduces(data)
    assert bm.steps[0].rule == "builder_reserved"
    assert inst.matrix.b[0] == 260


# ---------------------------------------------------------------------------
#  Data changes, not the description
# ---------------------------------------------------------------------------


def test_adding_a_product_adds_a_column_not_a_new_description():
    before = from_problem_data(copy.deepcopy(FURNITURE))
    data = copy.deepcopy(FURNITURE)
    data["decision_variables"].append({"name": "x_D", "type": "continuous"})
    data["parameters"]["objective_coefficients"] = [50, 30, 80]
    data["constraints"] = [
        {"name": "labor", "expression": "3*x_T + 2*x_C + 5*x_D <= 240"},
        {"name": "material", "expression": "x_T + x_C + 2*x_D <= 100"},
    ]
    after = from_problem_data(data)
    assert after.description.to_dict() == before.description.to_dict()
    m_before = instantiate_bound(before).matrix
    m_after = instantiate_bound(after).matrix
    assert m_after.n == m_before.n + 1 and m_after.m == m_before.m
    assert compare(m_after, _built(data)).equal

    # the same by editing the data directly, with no problem data at all
    direct = copy.deepcopy(before.data)
    direct.sets["P"].append("x_E")
    direct.set_param("c", "x_E", 10)
    direct.set_param("a", ("labor", "x_E"), F(1, 3))
    m_direct = instantiate(before.description, direct).matrix
    assert m_direct.variables == ["x_T", "x_C", "x_E"]
    assert m_direct.rows[0][2] == F(1, 3)


# ---------------------------------------------------------------------------
#  The check finds differences
# ---------------------------------------------------------------------------


def test_check_reports_a_changed_coefficient():
    bm = from_problem_data(copy.deepcopy(FURNITURE))
    bm.data.set_param("a", ("labor", "x_C"), 4)  # 2 on purpose changed to 4
    check = compare(instantiate_bound(bm).matrix, _built(FURNITURE))
    assert not check.equal
    assert len(check.row_diffs) == 1
    diff = check.row_diffs[0]
    assert diff.general_row == diff.built_row == "labor"
    assert diff.details == ["coefficient of x_C: 4 vs 2"]
    assert "row labor: coefficient of x_C: 4 vs 2" in check.difference_lines()


def test_check_reports_objective_bounds_and_missing_rows():
    bm = from_problem_data(copy.deepcopy(TRANSPORTATION))
    bm.data.set_param("c", (0, 0), 6)
    bm.data.sets["S"].pop()  # drop the dummy store and its data
    del bm.data.params["d"][(4,)]
    for i in range(3):
        del bm.data.params["c"][(i, 4)]
    check = compare(instantiate_bound(bm).matrix, _built(TRANSPORTATION))
    lines = check.difference_lines(limit=100)
    assert not check.equal
    assert "objective coefficient of ship_(0,_0): 6 vs 5" in lines
    assert any(
        line.startswith("column ship_(0,_4) only in the built model") for line in lines
    )
    assert any("Demand_4" in line for line in lines)


def test_general_forms_marks_only_matching_forms_verified():
    built = _built(TRANSPORTATION)
    forms = general_forms(built, TRANSPORTATION)
    assert forms.structured.verified and forms.generic.verified
    assert forms.best is forms.structured

    # data that disagrees with the model: not verified, generic still is
    other = copy.deepcopy(TRANSPORTATION)
    other["parameters"]["costs"][0][0] = 99
    forms = general_forms(built, other)
    assert not forms.structured.verified
    assert forms.generic.verified
    assert forms.best is forms.generic


def test_mps_models_get_only_the_generic_form():
    built = _built(FURNITURE)
    forms = general_forms(
        built, {"problem_type": "linear_programming", "source": "mps_file"}
    )
    assert forms.structured is None and "MPS" in forms.structured_note
    assert forms.generic.verified


def test_template_without_ai_data_is_not_applicable():
    data = {
        "problem_type": "linear_programming",
        "objective": "maximize",
        "confidence": 0.9,
        "decision_variables": [{"name": "x"}],
        "parameters": {},
    }
    with pytest.raises(TemplateNotApplicable):
        from_problem_data(data)


# ---------------------------------------------------------------------------
#  Generic fallback
# ---------------------------------------------------------------------------


def every_rule():
    prob = pulp.LpProblem("every_rule", pulp.LpMaximize)
    x1 = pulp.LpVariable("x1", lowBound=0)
    x2 = pulp.LpVariable("x2", lowBound=None)
    x3 = pulp.LpVariable("x3", lowBound=1, upBound=5)
    prob += 2 * x1 - x2 + 3 * x3 + 7
    prob += x1 + x2 + x3 <= 10, "r1"
    prob += -x1 + x2 >= -2, "r2"
    prob += x1 + 2 * x3 == 8, "r3"
    return prob


def _ints(matrix):
    return [[int(a) if a.denominator == 1 else a for a in row] for row in matrix]


def test_generic_form_of_example_2_instantiates_back():
    mf = from_pulp(every_rule())
    bm = generic(mf)
    assert bm.data.sets["I_le"] == ["r1"]
    assert bm.data.sets["I_ge"] == ["r2"] and bm.data.sets["I_eq"] == ["r3"]
    assert bm.data.params["l"][("x2",)] is None
    back = instantiate_bound(bm).matrix
    assert back.variables == mf.variables and back.row_names == mf.row_names
    assert back.dense() == mf.dense()
    assert back.b == mf.b and back.row_senses == mf.row_senses
    assert back.c == mf.c and back.c0 == mf.c0 == 7 and back.sense == "max"
    assert back.lb == mf.lb and back.ub == mf.ub and back.var_types == mf.var_types
    assert compare(back, mf).equal


def test_generic_form_keeps_integer_columns_and_two_sided_rows():
    from src.algebraic import RawRow, VarSpec, from_rows

    mf = from_rows(
        [VarSpec("y", type="binary"), VarSpec("n", lb=-3, ub=None, type="integer")],
        [(2, "y"), (1, "n")],
        [RawRow("band", [(1, "y"), (1, "n")], "range", [8], low=2)],
    )
    bm = generic(mf)
    assert bm.data.sets["J_bin"] == ["y"] and bm.data.sets["J_int"] == ["n"]
    assert bm.data.sets["I_rng"] == ["band"]
    back = instantiate_bound(bm).matrix
    assert compare(back, mf).equal and back.b_low == [2]


def test_generic_form_is_fast_on_a_large_sparse_model():
    rng = np.random.default_rng(3)
    prob = pulp.LpProblem("big", pulp.LpMinimize)
    xs = [pulp.LpVariable(f"x{j}", cat=pulp.LpBinary) for j in range(3000)]
    prob += pulp.lpSum(xs)
    for i in range(1000):
        cols = rng.choice(3000, size=20, replace=False)
        prob += pulp.lpSum(xs[j] for j in cols) >= 1, f"cover_{i}"
    mf = from_pulp(prob)
    start = time.perf_counter()
    forms = general_forms(mf, None)
    assert forms.generic.verified
    assert time.perf_counter() - start < 20
    assert (
        param_table(forms.generic.model.data, forms.generic.model.description.params[2])
        is None
    )


# ---------------------------------------------------------------------------
#  Schema, validation, LaTeX and export
# ---------------------------------------------------------------------------


def test_description_and_data_round_trip_through_json():
    bm = from_problem_data(copy.deepcopy(TRANSPORTATION))
    text = to_json(bm)
    payload = json.loads(text)
    assert payload["description"]["format"] == "or-assistant/general-form"
    assert payload["description"]["logic"] == []
    back = BoundModel.from_dict(payload)
    assert back.description.to_dict() == bm.description.to_dict()
    assert compare(instantiate_bound(back).matrix, instantiate_bound(bm).matrix).equal
    assert back.steps[0].rule == "builder_balance"


def test_validation_catches_bad_descriptions():
    good = product_mix_description().to_dict()

    def errors_for(mutate):
        d = copy.deepcopy(good)
        mutate(d)
        with pytest.raises(ValueError) as info:
            ModelDescription.from_dict(d)
        return str(info.value)

    assert "unknown set 'Q'" in errors_for(lambda d: d["params"][0].update(over=["Q"]))
    assert "not bound" in errors_for(
        lambda d: d["constraints"][0]["lhs"][0].update(sum_over=[])
    )
    assert "phase 3" in errors_for(lambda d: d.update(logic=[{"if": "x > 0"}]))
    assert "only plain fields" in errors_for(
        lambda d: d["variables"][0].update(column_name="{j.__class__}")
    )
    assert "takes 2 index" in errors_for(
        lambda d: d["constraints"][0]["lhs"][0]["coef"].update(index=["i"])
    )
    validate_description(product_mix_description())


def test_data_must_fit_the_description():
    bm = from_problem_data(copy.deepcopy(FURNITURE))
    bad = ModelData.from_dict(bm.data.to_dict())
    bad.sets["R_le"].append("overtime")  # not in R
    with pytest.raises(ValueError, match="not in R"):
        instantiate(bm.description, bad)
    missing = ModelData.from_dict(bm.data.to_dict())
    del missing.params["c"][("x_C",)]
    with pytest.raises(ValueError, match="parameter c has no value for 'x_C'"):
        instantiate(bm.description, missing)


def test_general_latex_and_export():
    bm = from_problem_data(copy.deepcopy(TRANSPORTATION))
    tex = general_latex(bm.description)
    assert "\\sum_{i \\in W}\\sum_{j \\in S} c_{ij} x_{ij}" in tex
    assert "\\sum_{j \\in S} x_{ij} = s_{i}" in tex and "\\forall j \\in S" in tex
    built = _built(TRANSPORTATION)
    check = compare(instantiate_bound(bm).matrix, built)
    doc = to_latex(bm, check)
    assert doc.startswith("\\documentclass") and "\\begin{tabular}" in doc
    assert "balance supply and demand" in doc
    frame = param_table(bm.data, bm.description.param_map()["c"])
    assert frame.shape == (3, 5)
