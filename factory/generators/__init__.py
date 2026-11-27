"""Deterministic visual task generators for VisForge."""

from factory.generators.blueprint_cad import generate_blueprint_cad
from factory.generators.circuit_schematic import generate_circuit_schematic
from factory.generators.financial_chart import generate_financial_chart
from factory.generators.invoice_doc import generate_invoice_doc
from factory.generators.kanban_board import generate_kanban_board
from factory.generators.medical_monitor import generate_medical_monitor
from factory.generators.retail_shelf import generate_retail_shelf
from factory.generators.spatial_grid import generate_spatial_grid
from factory.generators.topology_graph import generate_topology_graph
from factory.generators.traffic_scene import generate_traffic_scene
from factory.generators.visual_3d import generate_visual_3d
from factory.schemas import VisualFamily

GENERATOR_REGISTRY = {
    VisualFamily.financial_chart: generate_financial_chart,
    VisualFamily.topology_graph: generate_topology_graph,
    VisualFamily.spatial_grid: generate_spatial_grid,
    VisualFamily.visual_3d: generate_visual_3d,
    VisualFamily.circuit_schematic: generate_circuit_schematic,
    VisualFamily.medical_monitor: generate_medical_monitor,
    VisualFamily.blueprint_cad: generate_blueprint_cad,
    VisualFamily.invoice_doc: generate_invoice_doc,
    VisualFamily.traffic_scene: generate_traffic_scene,
    VisualFamily.retail_shelf: generate_retail_shelf,
    VisualFamily.kanban_board: generate_kanban_board,
}

__all__ = [
    "GENERATOR_REGISTRY",
    "generate_financial_chart",
    "generate_topology_graph",
    "generate_spatial_grid",
    "generate_visual_3d",
    "generate_circuit_schematic",
    "generate_medical_monitor",
    "generate_blueprint_cad",
    "generate_invoice_doc",
    "generate_traffic_scene",
    "generate_retail_shelf",
    "generate_kanban_board",
]
