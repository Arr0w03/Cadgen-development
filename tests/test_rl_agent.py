"""
test_rl_agent.py
====================================================================
Tests for the Reinforcement Learning CAD Optimization Agent:
  1. CADEnvironment initialization, state observation, and metrics evaluation.
  2. Action space step transitions (parameter adjustments, feature additions, pruning).
  3. Multi-objective reward calculation.
  4. RLCadAgent optimization loop execution with policy search.
  5. Hermes and Gemini provider configuration checks.
"""

from pathlib import Path
import pytest
import numpy as np
import trimesh

from cadgen.core.ir import Tree, Group, Prism, Hole
from cadgen.core.rl_agent import CADEnvironment, RLCadAgent, load_ipt_ground_truth
from cadgen import llm


def test_load_ipt_ground_truth():
    """Verify loading of authentic ground truth files from cad_dataset/parts/."""
    ipt_data = load_ipt_ground_truth("model_2000")
    assert ipt_data is not None
    assert "feature_tree" in ipt_data
    assert len(ipt_data["feature_tree"]) >= 1


def test_cad_environment_state_and_reward():
    """Verify environment calculates valid state, metrics, and multi-objective reward."""
    # Create a simple box mesh
    box = trimesh.creation.box(extents=[20.0, 20.0, 10.0])

    # Initial tree with 1 group
    outline = [[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]
    prism = Prism(outline=outline, z_from=-5.0, z_to=5.0)
    tree = Tree(part_id="test_part", groups=[
        Group(name="Base", op="join", features=[prism], confidence=0.9)
    ])

    ipt_data = {
        "part_id": "test_part",
        "feature_tree": [
            {"type": "Extrusion", "operation": "Join", "name": "Extrusion1"},
            {"type": "Hole", "operation": "Cut", "name": "Hole1"},
        ],
    }

    env = CADEnvironment(tree, box, ipt_data)
    state = env.get_state()

    assert state["step"] == 0
    assert "metrics" in state
    assert 0.0 <= state["metrics"]["iou"] <= 1.0
    assert 0.0 <= state["reward"] <= 100.0


def test_cad_environment_actions():
    """Verify applying actions mutates the tree and steps the environment."""
    box = trimesh.creation.box(extents=[20.0, 20.0, 10.0])
    outline = [[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]
    prism = Prism(outline=outline, z_from=-5.0, z_to=5.0)
    tree = Tree(part_id="test_part", groups=[
        Group(name="Base", op="join", features=[prism], confidence=0.9)
    ])

    ipt_data = {
        "part_id": "test_part",
        "feature_tree": [
            {"type": "Extrusion", "operation": "Join", "name": "Extrusion1"},
            {"type": "Hole", "operation": "Cut", "name": "Hole1"},
        ],
    }

    env = CADEnvironment(tree, box, ipt_data)

    # 1. Action: add_ipt_feature (hole)
    action_hole = {
        "type": "add_ipt_feature",
        "details": {"kind": "hole", "radius": 2.0, "cx": 0.0, "cy": 0.0},
    }
    next_state, reward, done, info = env.apply_action(action_hole)
    assert info["applied"] is True
    assert len(env.current_tree.groups) >= 2

    # 2. Action: adjust_parameter
    action_param = {
        "type": "adjust_parameter",
        "details": {"group_name": "Base", "delta_z": 1.0},
    }
    next_state, reward, done, info = env.apply_action(action_param)
    assert info["applied"] is True


def test_rl_cad_agent_optimization_policy_search():
    """Verify RLCadAgent completes an iterative optimization run with policy search."""
    box = trimesh.creation.box(extents=[30.0, 30.0, 10.0])
    outline = [[-15, -15], [15, -15], [15, 15], [-15, 15], [-15, -15]]
    prism = Prism(outline=outline, z_from=-5.0, z_to=5.0)
    tree = Tree(part_id="test_rl_part", groups=[
        Group(name="Base", op="join", features=[prism], confidence=0.9)
    ])

    ipt_data = {
        "part_id": "test_rl_part",
        "feature_tree": [
            {"type": "Extrusion", "operation": "Join", "name": "Extrusion1"},
            {"type": "Hole", "operation": "Cut", "name": "Hole1"},
        ],
    }

    env = CADEnvironment(tree, box, ipt_data)
    agent = RLCadAgent(backend="policy_search", max_episodes=4)
    res = agent.optimize(env)

    assert res["status"] == "success"
    assert len(res["episodes"]) <= 4
    assert res["best_reward"] >= 0.0
    assert res["best_tree"] is not None


def test_hermes_provider_registration():
    """Verify Hermes provider is registered and active in llm.py."""
    providers = llm.available()
    assert "hermes" in providers
    assert providers["hermes"]["model"] == "nousresearch/hermes-3-llama-3.1-70b"


def test_inventor_harness_structure():
    """Verify InventorHarness initialization and configuration."""
    from cadgen.core.inventor_harness import InventorHarness
    harness = InventorHarness(time_budget_per_trial=15.0)
    assert harness.time_budget == 15.0
    assert harness._connected is False

