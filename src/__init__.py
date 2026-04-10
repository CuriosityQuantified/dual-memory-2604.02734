"""
Neuro-Symbolic Dual Memory Framework for Long-Horizon LLM Agents
Paper: Aligning Progress and Feasibility (arXiv:2604.02734)

This package implements the dual memory architecture described in the paper,
with proper citation anchoring for reproducibility.
"""

__version__ = "0.1.0"
__paper__ = "2604.02734"

from .model import DualMemoryOrchestrator  # §3.1, §3.4
from .progress_memory import ProgressMemory  # §3.3
from .feasibility_memory import FeasibilityMemory  # §3.2
from .dual_memory_agent import DualMemoryAgent  # Unified agent
from .trajectory_extractor import TrajectoryExtractor  # Success/failure analysis
from .verification_generator import VerificationGenerator  # Python function synthesis

__all__ = [
    "DualMemoryOrchestrator",
    "ProgressMemory",
    "FeasibilityMemory",
    "DualMemoryAgent",
    "TrajectoryExtractor",
    "VerificationGenerator",
]