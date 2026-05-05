"""Engine module for rLLM.

This module contains the core execution infrastructure for agent trajectory rollout.
"""

from .workflow import TerminationEvent, TerminationReason, Workflow

__all__ = [
    "Workflow",
    "TerminationReason",
    "TerminationEvent",
    "BaselineWorkflow",
    "StrataWorkflow",
]


def __getattr__(name):
    if name == "BaselineWorkflow":
        from .baseline_workflow import BaselineWorkflow as _Baseline

        return _Baseline
    if name == "StrataWorkflow":
        from .strata_workflow import StrataWorkflow as _Strategy

        return _Strategy
    raise AttributeError(name)
