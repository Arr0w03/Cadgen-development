"""
inventor_builder.py
====================================================================
InventorBuilder: Deterministic Native Autodesk Inventor CAD Emitter.

Converts a validated CAD Feature Graph or IR Tree into:
  1. Native Autodesk Inventor VBA code (modularized <64KB, CM unit conversion,
     native Extrude/Revolve/Hole/Pattern/Fillet features).
  2. Live Autodesk Inventor API COM execution.
  3. Direct native .ipt model generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from .feature_graph import FeatureGraph
from .ir import Tree
from . import emit_vba, inventor_live, inventor_desktop


class InventorBuilder:
    """Builds native Autodesk Inventor models and VBA macros from Feature Graphs."""

    def __init__(self, mode: str = "vba"):
        """
        mode: 'vba' (generate macro code) or 'live' (direct COM execution).
        """
        self.mode = mode

    def to_ir_tree(self, model: Union[FeatureGraph, Tree]) -> Tree:
        """Ensure model is in Tree IR representation."""
        if isinstance(model, FeatureGraph):
            return model.to_ir_tree()
        return model

    def build_vba(self, model: Union[FeatureGraph, Tree]) -> str:
        """Emit native Autodesk Inventor VBA macro code."""
        tree = self.to_ir_tree(model)
        return emit_vba.emit(tree)

    def build_live(self, model: Union[FeatureGraph, Tree],
                   timeout_sec: float = 60.0,
                   save_path: Optional[Union[Path, str]] = None) -> Dict[str, Any]:
        """Execute feature construction directly in running Autodesk Inventor via COM bridge."""
        tree = self.to_ir_tree(model)
        # Execute via desktop bridge to live Inventor session
        return inventor_desktop.build_tree_on_desktop(
            tree, time_budget_s=timeout_sec,
            save_path=str(save_path) if save_path else None
        )

    def save_vba_file(self, model: Union[FeatureGraph, Tree], output_path: Path | str) -> Path:
        """Write the generated VBA code to a .vba file."""
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        code = self.build_vba(model)
        out_p.write_text(code, encoding="utf-8")
        return out_p


def build_vba(model: Union[FeatureGraph, Tree]) -> str:
    """Convenience helper to generate VBA code."""
    builder = InventorBuilder()
    return builder.build_vba(model)


def build_live(model: Union[FeatureGraph, Tree]) -> Dict[str, Any]:
    """Convenience helper to execute live in Autodesk Inventor."""
    builder = InventorBuilder()
    return builder.build_live(model)
