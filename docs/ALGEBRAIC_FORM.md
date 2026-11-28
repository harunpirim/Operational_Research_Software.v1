# Algebraic form

The **Algebraic form** tab shows a built model as matrices, in three forms, with
every conversion step. It is exact arithmetic on the model the app already
builds; there are no AI calls.

| Form | What it is |
|------|------------|
| As stated | `c`, `A`, `b`, one sense per row (`≤`, `≥`, `=`, two-sided), bounds `ℓ ≤ x ≤ u`, integer columns |
| Canonical | `max|min cᵀx + c₀, Ax ≤ b, x ≥ 0` (the objective keeps its sense) |
| Standard | `min cᵀx + c₀, Ax = b, x ≥ 0, b ≥ 0` |

Upper bounds can be turned into rows (textbook default) or kept as bounds on
the variables; the tab has a switch.

## Code

All of it is in `src/algebraic/`:

- `matrix_form.py`: `MatrixForm` (exact `Fraction` data, sparse rows) and its two builders:
  `from_pulp(prob)` reads the `pulp.LpProblem` from `ModelGenerator` or the MPS loader;
  `from_rows(variables, objective, rows)` takes rows as a person writes them (variables on
  both sides, repeated variables, constants on the left) and logs each tidying step.
- `conversions.py`: `to_canonical` and `to_standard`. Each returns a `Conversion` with the
  converted `MatrixForm`, the step log, the origin of every row, and a `VariableMap` that
  maps a solution of the converted model back to the original variables.
- `steps.py`: the `Step` record (rule, target, effect, LaTeX) and the rule titles.
- `reports.py`: size, sparsity, rank (exact for small models, pivoted QR for larger ones),
  dependent / redundant / inconsistent rows, empty and duplicate rows, two-sided pairs,
  bound conflicts, integer columns, and a block-density picture for large models.
- `latex.py`, `export.py`: LaTeX for each form and the step log; JSON (exact, fractions as
  `"p/q"`), NumPy `.npz` and a complete `.tex` document.
- `check.py`: solves a form with SciPy's HiGHS and checks that a converted form reaches the
  same optimum and that its solution maps back to a feasible original point.

The tab itself is `src/ui/algebraic_tab.py`.

## Rules applied

max → min; free variable split `x = x⁺ − x⁻`; non-positive variable `x = −x'`; variable with
only an upper bound `x = u − x'`; shifted lower bound `x = x' + ℓ` (right sides and the
objective constant change); upper bound as a row or kept; two-sided row split; `≥` row
times −1 (canonical); equality split into two `≤` rows (canonical); negative right side
times −1 (standard); slack on `≤` rows and surplus on `≥` rows (standard).

## General form (phase 2)

The **General form** view shows the model as a textbook writes it: sets, parameters,
indexed variable families, an objective and constraint families (`∑`, `∀`), with the data
kept separately. Then it checks that form against the model the app built.

- `general_form.py`: the description (`SetDef`, `ParamDef`, `VarFamily`, `Term`, `Expr`,
  `Objective`, `ConstraintFamily`, `ModelDescription`), the data (`ModelData`), and the two
  together (`BoundModel`). All of it is JSON-serialisable and validated. Expressions are
  lists of terms (`factor × coef × var[index]`, optionally summed over sets), never strings
  that get evaluated. Column and row names come from plain `str.format` templates such as
  `"ship_({i}, {j})"`; attribute or item access in a template is rejected. The `logic`
  section is reserved for phase 3 and must be empty for now.
- `instantiate.py`: description + data → rows → the phase 1 `MatrixForm`, through
  `from_rows`. If you change the data (for example, add a product to a set) and instantiate
  again, you get the new matrix with no change to the description. Sparse parameters
  (default 0) are walked by their nonzero entries, so the generic form of a MIPLIB model
  stays fast.
- `templates.py`: one template per problem type the app already builds: product mix /
  resource allocation (LP, IP, MIP), transportation, assignment, and knapsack with
  mandatory and forbidden items. Each template reads its numbers through the model
  generator's own preparation methods (`structured_model_data`, `parse_constraint`,
  `prepare_transportation_data`, `prepare_knapsack_data`) with the AI switched off, so it
  cannot drift from the builder. When the builder changes the data before building (it
  balances supply and demand with a dummy, reserves capacity, or skips a row it cannot
  read), that change appears as a named step. When no template applies (MPS files, other
  problem types, or data the builder could only complete with the AI), `generic(mf)` reads
  the general form off the matrix: row sets per sense, a column set, `∑_j a_ij x_j {≤, ≥, =}
  b_i`, and integer and binary columns as subsets.
- `compare.py`, `general_check.py`: regenerate and compare. The general form, filled with
  its data, is compared with the built model's matrix: columns are matched by name; rows
  are matched by content, with `≥` read as `−(…) ≤ −b`, so order and row labels do not
  matter. Differences are listed one by one (for example "row labor: coefficient of x_C: 4
  vs 2"). Only a form that matches is shown as verified.
- `general_latex.py`: LaTeX for the model, sets and parameters; data tables; and exports of
  the description and the data as JSON and LaTeX.

## For the later phases

Phase 3 adds logical statements in the description's `logic` section, compiled to rows by
a chosen method (big-M with derived bounds, or an indicator constraint). Phase 4 lets the
AI fill a `ModelDescription` for problems outside the templates; it is accepted only when
the regenerate-and-compare check passes. Both produce rows through `instantiate` and
`from_rows`, so the conversions, reports, check and exports apply to them unchanged.

## Limits

- Models built for a CVXPY solver are not read; the tab says so.
- PuLP has no two-sided rows, and the MPS parser ignores the `RANGES` section, so two-sided
  rows only arise from `from_rows`. Pairs of rows with the same left side are reported.
- Strict inequalities and nonlinear terms cannot reach this code: PuLP models are linear
  and use `≤`, `≥`, `=` only.
