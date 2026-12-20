import sys

from .plot import (
    create_plottable_ufl_expression,
    plot_dofmap,
    plot_entity_indices,
    plot_entity_indices_global,
    plot_entity_indices_original,
    plot_function,
    plot_function_dofs,
    plot_geometry_indices,
    plot_mesh,
    plot_mesh_quality,
    plot_meshtags,
    plot_meshtags_values,
    plot_point_cloud,
    plot_quiver,
    plot_streamlines_evenly_spaced_2D,
    plot_streamlines_from_source,
    plot_ufl_expression,
    plot_warp,
)


def overload_dolfinx():
    import febug.dolfinx
    sys.modules["dolfinx"] = febug.dolfinx


class FebugError(Exception):

    def __init__(self, message):
        super().__init__(message)


error_on_issue = False


def report_issue(msg):
    import dolfinx
    dolfinx.log.log(dolfinx.log.LogLevel.WARNING, msg)
    if error_on_issue:
        raise FebugError(msg)
