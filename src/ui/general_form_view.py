"""
The "General form" view inside the Algebraic form tab: sets, parameters,
variables, objective and constraint families in LaTeX, the data in tables
next to them, the regenerate-and-compare check, and exports.
"""

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from src.algebraic.general_check import CheckedForm, GeneralForms, general_forms
from src.algebraic.general_latex import (
    general_latex,
    param_table,
    params_latex,
    sets_latex,
    to_json,
    to_latex,
    variables_latex,
)
from src.algebraic.matrix_form import MatrixForm

_FORM_LABELS = {
    "structured": "From the template",
    "generic": "Generic (from the matrix)",
}


def get_general_forms(cache: Dict[str, Any], stated: MatrixForm) -> GeneralForms:
    """Build once per model (the cache is the Algebraic form tab's)."""
    if "general" not in cache:
        cache["general"] = general_forms(stated, st.session_state.get("problem_data"))
    return cache["general"]


def _status(form: CheckedForm, kind: str, forms: GeneralForms) -> None:
    if form.error:
        st.error(f"**Not verified.** {form.error}")
        return
    check = form.check
    if check.equal:
        label = "Verified" if kind == "structured" else "Verified generic form"
        st.success(f"**{label}.** {check.summary}", icon=":material/verified:")
        if kind == "generic":
            st.info(
                "This is the **generic** form: the matrix written with sets and sums, one "
                "row set per sense. It is always correct for a linear model but says nothing "
                "about the problem's structure. "
                + (
                    f"No structured form: {forms.structured_note}."
                    if forms.structured_note
                    else ""
                ),
                icon=":material/info:",
            )
        return
    st.error(
        f"**Not verified.** {check.summary} The form below is shown for inspection only; "
        "it does not describe the model the app built.",
        icon=":material/error:",
    )
    if kind == "structured" and forms.generic is not None and forms.generic.verified:
        st.caption("The generic form (switch above) is verified for this model.")
    diffs = check.difference_lines(limit=200)
    if diffs:
        st.dataframe(
            pd.DataFrame({"Difference": diffs}),
            hide_index=True,
            width="stretch",
        )


def _show_model(form: CheckedForm) -> None:
    desc, data = form.model.description, form.model.data
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Model**")
        st.latex(general_latex(desc))
        for label, lines in (
            ("Sets", sets_latex(desc, data)),
            ("Parameters", params_latex(desc)),
            ("Variables", variables_latex(desc)),
        ):
            st.markdown(f"**{label}**")
            st.latex("\\begin{array}{l}" + " \\\\[2pt] ".join(lines) + "\\end{array}")
        if form.instance is not None:
            mf = form.instance.matrix
            st.caption(
                f"Filled with the data: {mf.m:,} rows and {mf.n:,} columns, "
                f"{mf.nnz:,} nonzeros."
            )
    with right:
        st.markdown("**Data**")
        for p in desc.params:
            frame = param_table(data, p)
            with st.container(border=True):
                st.markdown(f"`{p.name}` · {p.description}")
                if frame is None:
                    entries = len(data.params.get(p.name, {}))
                    st.caption(
                        f"{entries:,} entries; too large to show here (see the JSON)."
                    )
                else:
                    st.dataframe(frame, width="stretch")


def render_general_form(cache: Dict[str, Any], stated: MatrixForm) -> None:
    st.markdown(
        "The general algebraic form: sets, parameters, indexed variables and constraint "
        "families, with the data kept separately. It is filled with its data and compared "
        "with the model the app built; only a form that reproduces that model exactly is "
        "marked verified."
    )
    try:
        forms = get_general_forms(cache, stated)
    except Exception as exc:  # keep the rest of the tab usable
        st.error(f"Could not build the general form: {exc}")
        return

    options = [k for k in ("structured", "generic") if getattr(forms, k) is not None]
    if not options:
        st.warning(f"No general form: {forms.structured_note or forms.generic_note}")
        return
    default: Optional[str] = "structured" if "structured" in options else "generic"
    if len(options) > 1:
        kind = st.segmented_control(
            "Form",
            options=options,
            format_func=_FORM_LABELS.get,
            default=default,
            key="general_form_kind",
        )
        kind = kind or default
    else:
        kind = options[0]
    form: CheckedForm = getattr(forms, kind)

    st.subheader(form.model.title or form.model.description.name)
    _status(form, kind, forms)

    if form.model.steps:
        st.markdown("**Steps the app's model builder applies to the data**")
        for k, step in enumerate(form.model.steps, start=1):
            st.markdown(f"{k}. **{step.title}** · {step.target}: {step.effect}")

    _show_model(form)

    base = (stated.name or "model").replace(" ", "_")
    key = f"general_exports_{kind}"
    if key not in cache:
        cache[key] = {
            "json": to_json(form.model, form.check),
            "tex": to_latex(form.model, form.check),
        }
    exp = cache[key]
    st.markdown("**Export the description and the data**")
    with st.container(horizontal=True):
        st.download_button(
            "JSON",
            exp["json"],
            file_name=f"{base}_general_{kind}.json",
            mime="application/json",
            icon=":material/data_object:",
            on_click="ignore",
            key=f"general_json_{kind}",
        )
        st.download_button(
            "LaTeX (.tex)",
            exp["tex"],
            file_name=f"{base}_general_{kind}.tex",
            mime="application/x-tex",
            icon=":material/functions:",
            on_click="ignore",
            key=f"general_tex_{kind}",
        )
