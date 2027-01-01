"""
SteinerPy: A Python package for solving Steiner Tree and Steiner Forest Problems.

This package provides tools to solve Steiner Tree and Steiner Forest problems
using the HiGHS solver with NetworkX graphs.
"""

from .objects import (
    SteinerProblem,
    Solution,
    OptimalSolutionPool,
    AlternativeSolutionPool,
    PrizeCollectingProblem,
    PrizeCollectingSolution,
    DirectedPrizeCollectingProblem,
    NodeWeightedSteinerProblem,
    NodeWeightedSolution,
    MaxWeightConnectedSubgraph,
    DegreeConstrainedSteinerProblem,
    BudgetConstrainedSteinerProblem,
    BudgetSolution,
    DirectedSteinerProblem,
    PartialTerminalSteinerProblem,
    FullTerminalSteinerProblem,
    GroupSteinerProblem,
    DirectedGroupSteinerProblem,
    HopConstrainedSteinerProblem,
    RectilinearSteinerProblem,
    RectilinearSolution,
    BudgetedMaxWeightConnectedSubgraph,
)
from .mathematical_model import build_model, run_model, build_model_gurobi, run_model_gurobi
from ._version import __version__
from .problem import Problem
__author__ = "Berend Markhorst, Joost Berkhout, Alessandro Zocca, Jeroen Pruyn, Rob van der Mei"
__email__ = "berend.markhorst@cwi.nl" 

__all__ = [
    "Problem",
    "SteinerProblem",
    "Solution",
    "OptimalSolutionPool",
    "AlternativeSolutionPool",
    "PrizeCollectingProblem",
    "PrizeCollectingSolution",
    "DirectedPrizeCollectingProblem",
    "NodeWeightedSteinerProblem",
    "NodeWeightedSolution",
    "MaxWeightConnectedSubgraph",
    "DegreeConstrainedSteinerProblem",
    "BudgetConstrainedSteinerProblem",
    "BudgetSolution",
    "DirectedSteinerProblem",
    "PartialTerminalSteinerProblem",
    "FullTerminalSteinerProblem",
    "GroupSteinerProblem",
    "DirectedGroupSteinerProblem",
    "HopConstrainedSteinerProblem",
    "RectilinearSteinerProblem",
    "RectilinearSolution",
    "BudgetedMaxWeightConnectedSubgraph",
    "build_model",
    "run_model",
    "build_model_gurobi",
    "run_model_gurobi",
]
