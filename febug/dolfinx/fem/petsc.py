import ufl
import dolfinx.fem.petsc
from petsc4py import PETSc

import febug

from dolfinx.fem.petsc import *


def _object_count_check(obj_str, count, limit):
    if count >= limit:
        febug.report_issue(
            f"{obj_str} creation count = {count}. Reuse data structures "
            f"whenever possible.")


class LinearProblem(dolfinx.fem.petsc.LinearProblem):

    _count = 0
    _limit = 10

    def __init__(self, a, L, *, petsc_options_prefix: str = "febug_ksp_",
                 **kwargs):
        super().__init__(a, L, petsc_options_prefix=petsc_options_prefix,
                         **kwargs)
        LinearProblem._count += 1
        _object_count_check("LinearProblem", LinearProblem._count,
                            LinearProblem._limit)


def _forms_flat(forms):
    if isinstance(forms, (ufl.Form, dolfinx.fem.Form)):
        return [forms]
    flat = []
    for form in forms:
        if form is not None:
            flat.extend(_forms_flat(form))
    return flat


class NonlinearProblem(dolfinx.fem.petsc.NonlinearProblem):

    _count = 0
    _limit = 10

    def __init__(self, F, u, *, petsc_options_prefix: str = "febug_snes_",
                 **kwargs):
        super().__init__(F, u, petsc_options_prefix=petsc_options_prefix,
                         **kwargs)
        for form in _forms_flat(self.F) + _forms_flat(self.J):
            febug.dolfinx.nls.search_for_potential_singularity(form)
        NonlinearProblem._count += 1
        _object_count_check("NonlinearProblem", NonlinearProblem._count,
                            NonlinearProblem._limit)


class NewtonSolverNonlinearProblem(
        dolfinx.fem.petsc.NewtonSolverNonlinearProblem):

    _count = 0
    _limit = 10

    def __init__(self, F: ufl.form.Form, u: dolfinx.fem.Function, **kwargs):
        super().__init__(F, u, **kwargs)
        febug.dolfinx.nls.search_for_potential_singularity(self.L)
        febug.dolfinx.nls.search_for_potential_singularity(self.a)
        NewtonSolverNonlinearProblem._count += 1
        _object_count_check(
            "NewtonSolverNonlinearProblem",
            NewtonSolverNonlinearProblem._count,
            NewtonSolverNonlinearProblem._limit)


# -- Matrix instantiation ----------------------------------------------------
class _MatrixCount:
    _count = 0
    _limit = 10


def create_matrix(a, kind=None) -> PETSc.Mat:
    _MatrixCount._count += 1
    _object_count_check("Matrix", _MatrixCount._count, _MatrixCount._limit)
    return dolfinx.fem.petsc.create_matrix(a, kind)
