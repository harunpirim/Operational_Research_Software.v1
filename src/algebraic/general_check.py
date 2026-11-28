"""
Build the general form(s) of the model the app built and check them.

The structured form comes from a template when one applies; the generic
form is read off the matrix and always exists for a linear model.  Each is
instantiated with its data and compared with the built model's matrix
form; only a form whose check passes is presented as verified.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .compare import Comparison, compare
from .general_form import BoundModel
from .instantiate import Instance, instantiate_bound
from .matrix_form import MatrixForm
from .templates import TemplateNotApplicable, from_problem_data, generic, template_name


@dataclass
class CheckedForm:
    model: BoundModel
    instance: Optional[Instance]
    check: Optional[Comparison]
    error: str = ""

    @property
    def verified(self) -> bool:
        return self.check is not None and self.check.equal


@dataclass
class GeneralForms:
    #: from a template, when one applies
    structured: Optional[CheckedForm]
    #: why there is no structured form
    structured_note: str
    generic: Optional[CheckedForm]
    generic_note: str = ""

    @property
    def best(self) -> Optional[CheckedForm]:
        """The form to show first: a verified structured form, else the generic one."""
        if self.structured is not None and self.structured.verified:
            return self.structured
        return self.generic or self.structured


def check_bound(model: BoundModel, built: MatrixForm) -> CheckedForm:
    try:
        inst = instantiate_bound(model)
    except ValueError as exc:
        return CheckedForm(model, None, None, f"could not instantiate: {exc}")
    return CheckedForm(model, inst, compare(inst.matrix, built))


def general_forms(
    built: MatrixForm, problem_data: Optional[Dict[str, Any]]
) -> GeneralForms:
    structured: Optional[CheckedForm] = None
    name = template_name(problem_data)
    if name is None:
        if problem_data and (
            problem_data.get("mps_file_path")
            or problem_data.get("source") in ("mps_file", "miplib")
        ):
            note = "the model was read from an MPS file, which has no problem structure"
        else:
            ptype = (problem_data or {}).get("problem_type", "unknown")
            note = f"no template for problem type {ptype!r}"
    else:
        try:
            structured = check_bound(from_problem_data(problem_data), built)
            note = ""
        except TemplateNotApplicable as exc:
            note = f"the {name.replace('_', ' ')} template does not apply: {exc}"
    try:
        gen = check_bound(generic(built), built)
        gen_note = ""
    except ValueError as exc:
        gen, gen_note = None, str(exc)
    return GeneralForms(structured, note, gen, gen_note)
