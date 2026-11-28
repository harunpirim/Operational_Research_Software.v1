"""LP rows given as a coefficient matrix must reach the model."""

import pulp
import pytest

from src.modeling.model_generator import ModelGenerator
from src.solvers.solver_interface import default_pulp_solver


def _generator():
    gen = ModelGenerator()
    gen.api_client = None
    return gen


def test_constraint_matrix_rows_are_built():
    problem = {
        "problem_type": "linear_programming",
        "objective": "maximize",
        "confidence": 0.9,
        "decision_variables": [{"name": "x_T"}, {"name": "x_C"}],
        "parameters": {
            "objective_coefficients": [50, 30],
            "constraint_coefficients": [[3, 2], [1, 1]],
            "constraint_rhs": [240, 100],
        },
    }
    model = _generator().generate(problem)
    assert list(model.constraints) == ["c_0", "c_1"]
    assert {v.name: a for v, a in model.constraints["c_0"].items()} == {
        "x_T": 3,
        "x_C": 2,
    }
    model.solve(default_pulp_solver(msg=0))
    assert pulp.value(model.objective) == pytest.approx(4000)


def test_constraint_matrix_row_of_wrong_length_is_skipped(capsys):
    problem = {
        "problem_type": "linear_programming",
        "objective": "maximize",
        "confidence": 0.9,
        "decision_variables": [{"name": "x"}, {"name": "y"}],
        "parameters": {
            "objective_coefficients": [1, 1],
            "constraint_coefficients": [[1, 1, 1], [1, 2]],
            "constraint_rhs": [5, 8],
        },
    }
    model = _generator().generate(problem)
    assert list(model.constraints) == ["c_1"]
    assert "Skipped constraint 0" in capsys.readouterr().out
