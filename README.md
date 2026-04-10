# Neuro-Symbolic Dual Memory Framework for Long-Horizon LLM Agents

**Paper:** [Aligning Progress and Feasibility: A Neuro-Symbolic Dual Memory Framework for Long-Horizon LLM Agents](https://arxiv.org/abs/2604.02734)  
**Authors:** Bin Wen, Ruoxuan Zhang, Yang Chen, Hongxia Xie, Lan-Zhe Guo  
**Institutions:** Nanjing University, Jilin University

## Paper Summary

This paper addresses two fundamental failure modes in long-horizon LLM agents:

1. **Progress Drift** (§1, §3.3): Global error arising from fuzzy semantic planning, where agents lose track of task objectives in complex environments.
2. **Feasibility Violation** (§1, §3.2): Local error due to strict logical constraints, where agents attempt invalid actions that violate environment preconditions.

The key insight is that these two challenges are fundamentally distinct: progress alignment relies on fuzzy semantic generalization best handled by neural mechanisms, while feasibility alignment requires strict logical validation best enforced by symbolic mechanisms.

### Core Architecture

The **Neuro-Symbolic Dual Memory Framework** (§3.1) decouples these capabilities:

- **Neural Progress Memory** (§3.3): Extracts semantic blueprints from successful trajectories to guide global task advancement. Uses a two-level neural indexing architecture over task instructions and progress anchors.

- **Symbolic Feasibility Memory** (§3.2): Synthesizes executable Python verification functions from failed transitions to perform strict logical validation before action execution.

### Experimental Domains

- **ALFWorld** (§4.1): Text-based embodied household tasks with 6 task types (134 test tasks)
- **WebShop** (§4.1): E-commerce web navigation with filtering and purchase decisions (100 tasks)
- **TextCraft** (§4.1): Minecraft-style compositional crafting requiring recursive material construction (100 tasks)

### Key Results

| Method | ALFWorld SR | WebShop SR | TextCraft SR |
|--------|-------------|------------|--------------|
| ReAct | 76.87% | 32% | 62% |
| AWM | 88.81% | 32% | 66% |
| **Ours** | **94.78%** | **51%** | **94%** |

The framework achieves consistent improvements across all domains by reducing invalid action rates (IAR) from 26.33% to 11.81% and average trajectory length (ATL) from 20.49 to 14.60 steps (§4.3, Table 2).

## Repository Structure

```
dual-memory-2604.02734/
├── README.md                      # This file
├── REPRODUCTION_NOTES.md         # Ambiguity audit and implementation notes
├── configs/
│   └── base.yaml                 # Configuration with [SPECIFIED]/[UNSPECIFIED] tags
├── src/
│   ├── __init__.py
│   ├── model.py                  # Main orchestrator (§3.1, §3.4)
│   ├── progress_memory.py        # Neural Progress Memory (§3.3)
│   ├── feasibility_memory.py     # Symbolic Feasibility Memory (§3.2)
│   ├── dual_memory_agent.py      # Unified agent integration
│   ├── trajectory_extractor.py   # Success/failure analysis
│   ├── verification_generator.py # Python function synthesis
│   ├── environment_wrappers.py   # ALFWorld/WebShop/TextCraft interfaces
│   └── utils.py                  # Helper utilities
├── notebooks/
│   └── walkthrough.ipynb         # Interactive demonstration
└── tests/
    └── test_dual_memory.py       # Unit tests
```

## Implementation Notes

All non-trivial code decisions are annotated with citation anchors:
- `§X.Y` - Direct reference to paper section
- `[SPECIFIED]` - Value explicitly stated in paper
- `[UNSPECIFIED]` - Value not stated; using reasonable default
- `[ASSUMPTION]` - Design decision made for implementation

## Citation

```bibtex
@article{wen2026dual,
  title={Aligning Progress and Feasibility: A Neuro-Symbolic Dual Memory Framework for Long-Horizon LLM Agents},
  author={Wen, Bin and Zhang, Ruoxuan and Chen, Yang and Xie, Hongxia and Guo, Lan-Zhe},
  journal={arXiv preprint arXiv:2604.02734},
  year={2026}
}
```

## License

This implementation is for research and educational purposes. Please cite the original paper when using this code.