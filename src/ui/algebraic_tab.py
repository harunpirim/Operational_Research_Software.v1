"""
The "Algebraic form" tab: the built model as stated, in canonical form
(``Ax ≤ b``) and in standard form (``Ax = b, x ≥ 0``), with the step log,
structural reports and exports.  Pure arithmetic on the model the app has
already built; no AI calls.
"""

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from src.algebraic import check_conversion, from_pulp, report, to_canonical, to_standard
from src.algebraic.export import to_json, to_latex, to_npz_bytes
from src.algebraic.latex import (
    algebraic_latex,
    is_small,
    matrix_form_latex,
    step_markdown,
)
from src.algebraic.matrix_form import MatrixForm
from src.algebraic.reports import block_density
from src.algebraic.steps import Step, group_steps
from src.ui.general_form_view import render_general_form

_CACHE_KEY = "algebraic_form_cache"
_UB_LABELS = {"rows": "As rows", "bounds": "As bounds"}
#: step logs longer than this are shown grouped by rule
_STEP_LIST_MAX = 60
#: models larger than this are not solved by the check without asking
_CHECK_MAX_NNZ = 200_000
#: exports are built on every visit up to this size, on request above it
_EAGER_EXPORT_MAX_NNZ = 20_000


def _variable_order(model) -> Optional[List[str]]:
    """The MPS column order, when the current model came from that MPS file."""
    parsed = st.session_state.get("mps_parsed") or {}
    order = parsed.get("variables")
    if order and set(order) == {v.name for v in model.variables()}:
        return list(order)
    return None


def _forms(model, upper_bounds: str) -> Dict[str, Any]:
    """Build (once per model and setting) the forms, reports and exports."""
    cache = st.session_state.get(_CACHE_KEY)
    if not cache or cache.get("model") is not model:
        stated = from_pulp(model, variable_order=_variable_order(model))
        cache = {
            "model": model,
            "stated": stated,
            "report": report(stated),
            "by_ub": {},
        }
        st.session_state[_CACHE_KEY] = cache
    if upper_bounds not in cache["by_ub"]:
        stated = cache["stated"]
        canonical = to_canonical(stated, upper_bounds)
        standard = to_standard(stated, upper_bounds)
        cache["by_ub"][upper_bounds] = {
            "canonical": canonical,
            "standard": standard,
            "standard_report": report(standard.result),
            "checks": None,
        }
    return {**cache, **cache["by_ub"][upper_bounds]}


def _sparsity_picture(mf: MatrixForm, title: str) -> None:
    import plotly.express as px

    grid, rs, cs = block_density(mf)
    if rs == 1 and cs == 1:
        label = "nonzero"
        caption = "Each cell is one entry of A; dark cells are nonzeros."
    else:
        label = "nonzeros"
        caption = (
            f"Each cell is a block of {rs} row(s) × {cs} column(s); "
            "colour shows how many nonzeros it holds."
        )
    fig = px.imshow(
        grid,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={"x": "column block", "y": "row block", "color": label},
        title=title,
    )
    fig.update_layout(height=420, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    st.plotly_chart(fig, width="stretch")
    st.caption(caption)


def _show_form(mf: MatrixForm, description: str) -> None:
    st.markdown(description)
    if is_small(mf):
        st.latex(algebraic_latex(mf))
        st.markdown("**In matrix form**")
        st.latex(matrix_form_latex(mf))
    else:
        st.latex(matrix_form_latex(mf))
        st.markdown(
            f"`A` is **{mf.m:,} × {mf.n:,}** with **{mf.nnz:,}** nonzeros "
            f"(density {mf.density:.4%}). The full matrix is not printed at this size; "
            "the first rows are below and the whole model is in the exports."
        )
        st.latex(algebraic_latex(mf, max_rows=8))
        _sparsity_picture(mf, f"Sparsity of A ({mf.kind})")
    if mf.integer_columns:
        names = ", ".join(f"`{v}`" for v in mf.integer_names[:40])
        more = len(mf.integer_columns) - 40
        st.markdown(
            f"**Integer columns** ({len(mf.integer_columns)}): {names}"
            + (f" and {more} more" if more > 0 else "")
            + ". The matrix cannot say *integer*, so this list travels with it."
        )


def _show_steps(steps: List[Step], empty: str) -> None:
    if not steps:
        st.caption(empty)
        return
    if len(steps) <= _STEP_LIST_MAX:
        for k, step in enumerate(steps, start=1):
            st.markdown(f"{k}. {step_markdown(step)}")
        return
    st.caption(f"{len(steps):,} steps, grouped by rule.")
    for rule_steps in group_steps(steps).values():
        title = rule_steps[0].title
        with st.expander(f"{title} — {len(rule_steps):,} step(s)"):
            for step in rule_steps[:10]:
                st.markdown(f"- {step_markdown(step)}")
            if len(rule_steps) > 10:
                st.caption(
                    f"… and {len(rule_steps) - 10:,} more (see the JSON export)."
                )


def _show_report(rep, label: str) -> None:
    rank = rep.rank
    rank_text = "not computed" if rank.rank is None else f"{rank.rank} ({rank.method})"
    rows = [
        ("Rows × columns", f"{rep.rows:,} × {rep.columns:,}"),
        ("Nonzeros", f"{rep.nonzeros:,} (density {rep.density:.4%})"),
        ("Rank of A", rank_text),
        (
            "Row senses",
            ", ".join(f"{k}: {v}" for k, v in rep.row_senses.items()) or "none",
        ),
        ("Column types", ", ".join(f"{k}: {v}" for k, v in rep.column_types.items())),
        ("Dependent rows", ", ".join(rank.dependent_rows) or "none"),
        ("Redundant equality rows", ", ".join(rank.redundant_rows) or "none"),
        ("Empty rows", ", ".join(rep.empty_rows) or "none"),
        (
            "Duplicate rows",
            "; ".join(" = ".join(g) for g in rep.duplicate_rows) or "none",
        ),
        (
            "Two-sided pairs",
            "; ".join(f"{a} and {b}" for a, b in rep.two_sided_pairs) or "none",
        ),
        ("Unused columns", ", ".join(rep.empty_columns) or "none"),
        ("Free variables", ", ".join(rep.free_variables) or "none"),
        ("Fixed variables", ", ".join(rep.fixed_variables) or "none"),
        ("Integer columns", ", ".join(rep.integer_columns[:40]) or "none"),
    ]
    st.markdown(f"**{label}**")
    st.table(pd.DataFrame(rows, columns=["Item", "Value"]).set_index("Item"))
    if rank.note:
        st.caption(rank.note)


def _show_mapping(conv) -> None:
    mp = conv.mapping
    changed = [j for j in range(len(mp.original)) if not mp.is_identity(j)]
    if not changed:
        st.caption(
            "Every original variable is a column of the standard form unchanged."
        )
        return
    st.markdown("**Back to the original variables**")
    shown = changed[:30]
    st.latex(
        "\\begin{aligned}"
        + " \\\\ ".join(mp.expression_latex(j).replace(" = ", " &= ", 1) for j in shown)
        + "\\end{aligned}"
    )
    if len(changed) > 30:
        st.caption(
            f"… and {len(changed) - 30:,} more substitutions (see the JSON export)."
        )
    if mp.objective_sign == -1:
        st.caption(
            "The original optimum is minus the standard-form optimum (max → min)."
        )


def _show_checks(data: Dict[str, Any]) -> None:
    stated: MatrixForm = data["stated"]
    st.markdown(
        "Solve the model as stated and each converted form with SciPy (HiGHS), map the "
        "converted solution back to the original variables, and compare."
    )
    big = stated.nnz > _CHECK_MAX_NNZ
    if big:
        st.warning(
            f"This model has {stated.nnz:,} nonzeros; the check solves it three times and "
            "may take a while (30 s limit per solve)."
        )
    if st.button(
        "Run the check", key="algebraic_run_check", icon=":material/fact_check:"
    ):
        with st.spinner("Solving the stated, canonical and standard forms…"):
            data["checks"] = {
                "Canonical": check_conversion(data["canonical"]),
                "Standard": check_conversion(data["standard"]),
            }
        st.session_state[_CACHE_KEY]["by_ub"][data["upper_bounds"]]["checks"] = data[
            "checks"
        ]
    checks = data.get("checks")
    if not checks:
        return
    rows = []
    for name, chk in checks.items():
        rows.append(
            {
                "Form": name,
                "Stated status": chk.original.status,
                "Stated optimum": chk.original.objective,
                "Converted status": chk.converted.status,
                "Converted optimum (original sense)": chk.converted_as_original,
                "Worst violation after mapping back": chk.max_violation,
                "Agree": "yes" if chk.agree else "no",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if all(chk.agree for chk in checks.values()):
        st.success("All forms agree: " + next(iter(checks.values())).message + ".")
    else:
        for name, chk in checks.items():
            if not chk.agree:
                st.error(f"{name} form: {chk.message}")


def render_algebraic_tab() -> None:
    st.header("🔢 Algebraic form")
    st.caption(
        "The built model as matrices: as stated, in canonical form (Ax ≤ b) and in "
        "standard form (Ax = b, x ≥ 0, b ≥ 0), with every conversion step, and as a "
        "general form with sets and sums. Exact arithmetic, no AI."
    )

    model = st.session_state.get("model")
    if model is None:
        st.info(
            "**No model yet.** Build a problem in the *Solve Problem* tab or load an MPS "
            "file; its algebraic form appears here."
        )
        return
    if isinstance(model, dict):
        st.info(
            "**Not available for CVXPY models.** This model was built for a CVXPY solver, "
            "and the algebraic form is read from PuLP models only for now. Choose a PuLP "
            "solver (or auto-detect) in the sidebar and solve again to see it."
        )
        return

    upper_bounds = st.segmented_control(
        "Upper bounds in the converted forms",
        options=list(_UB_LABELS),
        format_func=_UB_LABELS.get,
        default="rows",
        key="algebraic_upper_bounds",
        help=(
            "Textbooks differ: an upper bound x ≤ u can become its own row (with a slack), "
            "or stay a bound on the variable."
        ),
    )
    upper_bounds = upper_bounds or "rows"

    try:
        data = _forms(model, upper_bounds)
    except Exception as exc:  # keep the rest of the app usable
        st.error(f"Could not read the model's matrix form: {exc}")
        return
    data["upper_bounds"] = upper_bounds
    stated: MatrixForm = data["stated"]
    rep = data["report"]

    with st.container(horizontal=True):
        st.metric("Rows", f"{stated.m:,}", border=True)
        st.metric("Columns", f"{stated.n:,}", border=True)
        st.metric("Nonzeros", f"{stated.nnz:,}", border=True)
        st.metric("Density", f"{stated.density:.2%}", border=True)
        st.metric(
            "Rank of A",
            "—" if rep.rank.rank is None else f"{rep.rank.rank:,}",
            border=True,
        )
        st.metric("Integer columns", f"{len(stated.integer_columns):,}", border=True)

    for msg in rep.messages:
        if msg.startswith("Infeasible"):
            st.warning(msg)
        else:
            st.info(msg)
    for note in stated.notes:
        st.caption(f"Model note: {note}")

    can, std = data["canonical"], data["standard"]
    t_stated, t_can, t_std, t_gen, t_steps, t_rep, t_check, t_exp = st.tabs(
        [
            "As stated",
            "Canonical (Ax ≤ b)",
            "Standard (Ax = b)",
            "General form",
            "Step log",
            "Reports",
            "Check",
            "Export",
        ]
    )
    with t_stated:
        _show_form(stated, "The model exactly as built, each row with its own sense.")
        if stated.tidy_steps:
            with st.expander("How the rows were read"):
                _show_steps(stated.tidy_steps, "")
    with t_can:
        _show_form(
            can.result,
            "Every row written as ≤ and every variable ≥ 0; the objective keeps its sense.",
        )
    with t_std:
        _show_form(
            std.result,
            "Minimize, every row an equation with a nonnegative right side, every "
            "variable ≥ 0. Slack and surplus columns sit to the right of the bar.",
        )
        _show_mapping(std)
    with t_gen:
        render_general_form(st.session_state[_CACHE_KEY], stated)
    with t_steps:
        st.subheader("Stated → standard")
        _show_steps(std.steps, "Already in standard form; no steps needed.")
        st.subheader("Stated → canonical")
        _show_steps(can.steps, "Already in canonical form; no steps needed.")
    with t_rep:
        _show_report(rep, "As stated")
        _show_report(data["standard_report"], "Standard form")
    with t_check:
        _show_checks(data)
    with t_exp:
        st.markdown(
            '**JSON** keeps every number exact (fractions as `"p/q"`); **NumPy** (`.npz`) '
            "holds float arrays per form; **LaTeX** is a complete document with the three "
            "forms and the step logs."
        )
        base = (stated.name or "model").replace(" ", "_")
        if "exports" not in data and stated.nnz > _EAGER_EXPORT_MAX_NNZ:
            st.caption(
                f"With {stated.nnz:,} nonzeros the files are large; they are built on request."
            )
            if not st.button(
                "Prepare exports",
                key="algebraic_prepare_exports",
                icon=":material/build:",
            ):
                return
        if "exports" not in data:
            data["exports"] = {
                "json": to_json(stated, can, std),
                "npz": to_npz_bytes(stated, can, std),
                "tex": to_latex(stated, can, std),
            }
            st.session_state[_CACHE_KEY]["by_ub"][upper_bounds]["exports"] = data[
                "exports"
            ]
        exp = data["exports"]
        with st.container(horizontal=True):
            st.download_button(
                "JSON",
                exp["json"],
                file_name=f"{base}_algebraic.json",
                mime="application/json",
                icon=":material/data_object:",
                on_click="ignore",
            )
            st.download_button(
                "NumPy (.npz)",
                exp["npz"],
                file_name=f"{base}_algebraic.npz",
                mime="application/octet-stream",
                icon=":material/grid_on:",
                on_click="ignore",
            )
            st.download_button(
                "LaTeX (.tex)",
                exp["tex"],
                file_name=f"{base}_algebraic.tex",
                mime="application/x-tex",
                icon=":material/functions:",
                on_click="ignore",
            )
