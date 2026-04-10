"""
Unified Dual Memory Agent
Integration of Neural Progress Memory and Symbolic Feasibility Memory

This module provides the high-level agent interface that coordinates both memory
systems during task execution.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

from .model import DualMemoryOrchestrator, POMDPState
from .progress_memory import ProgressMemory
from .feasibility_memory import FeasibilityMemory


@dataclass
class AgentStepResult:
    """Result of a single agent step."""
    action: str
    observation: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    done: bool = False
    success: bool = False


class DualMemoryAgent:
    """
    Unified agent combining neural progress guidance with symbolic feasibility verification.
    
    [SPECIFIED] §3.1: "we explicitly decouple these two objectives with a neuro-symbolic 
    dual memory design: a symbolic Feasibility Memory ℳ_f induced from failed transitions 
    for executable action verification, and a neural Progress Memory ℳ_p built from 
    successful trajectories for stage-aware semantic guidance"
    
    [SPECIFIED] §3.4: "During inference, Progress Memory proposes progress-consistent 
    actions, while Feasibility Memory verifies and refines them before execution, 
    yielding a unified decision loop with decoupled knowledge representations"
    """
    
    def __init__(
        self,
        progress_memory: ProgressMemory,
        feasibility_memory: FeasibilityMemory,
        llm_client,
        config: Dict[str, Any],
        environment: str = "alfworld"  # [SPECIFIED] §4.1: ALFWorld, WebShop, TextCraft
    ):
        """
        Initialize the dual memory agent.
        
        Args:
            progress_memory: Neural Progress Memory ℳ_p [§3.3]
            feasibility_memory: Symbolic Feasibility Memory ℳ_f [§3.2]
            llm_client: Language model client (gpt-4o-2024-11-20) [§B.2]
            config: Configuration dictionary
            environment: Target environment name
        """
        self.progress_memory = progress_memory
        self.feasibility_memory = feasibility_memory
        self.llm = llm_client
        self.config = config
        self.environment = environment
        
        # Initialize orchestrator
        self.orchestrator = DualMemoryOrchestrator(
            progress_memory=progress_memory,
            feasibility_memory=feasibility_memory,
            llm_client=llm_client,
            config=config
        )
        
        # [SPECIFIED] §B.3: Interaction budgets
        self.max_steps = self._get_max_steps(environment)
        
        self.logger = logging.getLogger(__name__)
        self.current_step = 0
        self.history: List[Tuple[str, str]] = []  # (observation, action) pairs
        self.task_instruction: Optional[str] = None
        
    def _get_max_steps(self, environment: str) -> int:
        """Get maximum steps for environment. [SPECIFIED] §B.3"""
        budgets = self.config.get('interaction_budgets', {})
        return budgets.get(environment, 50)  # [UNSPECIFIED] Default fallback
    
    def reset(self, task_instruction: str) -> None:
        """
        Reset agent for new task.
        
        [SPECIFIED] §3.4: "Given a new task x*, the system first retrieves 
        the set of semantically most relevant historical blueprints"
        """
        self.current_step = 0
        self.history = []
        self.task_instruction = task_instruction
        
        # Initialize task with blueprint generation
        blueprint = self.orchestrator.initialize_task(task_instruction)
        
        self.logger.info(
            f"Task initialized: {task_instruction[:60]}...\n"
            f"Blueprint: {len(blueprint)} anchors"
        )
    
    def step(self, observation: str) -> AgentStepResult:
        """
        Execute one step of the dual-alignment inference loop.
        
        [SPECIFIED] §3.4, Eq. 12-13: Combined inference and progress monitoring
        
        Args:
            observation: Current environment observation o_t
            
        Returns:
            AgentStepResult with action and metadata
        """
        if self.current_step >= self.max_steps:
            return AgentStepResult(
                action="",
                observation=observation,
                done=True,
                success=False,
                metadata={'reason': 'max_steps_reached'}
            )
        
        # Execute dual-alignment step [§3.4]
        action, metadata = self.orchestrator.step(observation, self.history)
        
        # Update history
        self.history.append((observation, action))
        self.current_step += 1
        
        return AgentStepResult(
            action=action,
            observation=observation,
            metadata=metadata,
            done=False,
            success=False  # Set by environment
        )
    
    def run_episode(
        self,
        environment_interface,
        max_steps: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Run a complete episode in the environment.
        
        [SPECIFIED] §3.1: "The agent selects an action according to 
        π(a_t | h_t, ℳ_p, ℳ_f)"
        
        Args:
            environment_interface: Environment wrapper with reset() and step()
            max_steps: Override maximum steps (optional)
            
        Returns:
            Episode results dictionary
        """
        if max_steps is None:
            max_steps = self.max_steps
        
        # Reset environment
        obs, info = environment_interface.reset()
        
        # [SPECIFIED] §3.1: "when the episode ends, the environment returns 
        # a binary reward R(τ) ∈ {0,1}"
        done = False
        step_results = []
        
        # Initialize task with observation
        if self.task_instruction is None:
            self.task_instruction = info.get('task', obs)
        
        self.reset(self.task_instruction)
        
        while not done and self.current_step < max_steps:
            # Agent step
            result = self.step(obs)
            
            # Environment step
            obs, reward, done, truncated, info = environment_interface.step(
                result.action
            )
            
            result.observation = obs
            result.done = done or truncated
            result.success = reward > 0 if done else False
            
            step_results.append({
                'step': self.current_step,
                'action': result.action,
                'observation': result.observation[:200],  # Truncate for logging
                'metadata': result.metadata,
                'reward': reward,
                'done': result.done
            })
            
            if done or truncated:
                break
        
        # Compile episode results
        episode_result = {
            'task': self.task_instruction,
            'success': reward > 0 if done else False,
            'n_steps': self.current_step,
            'max_steps': max_steps,
            'truncated': truncated if done else False,
            'final_observation': obs,
            'step_history': step_results,
            'blueprint': self.orchestrator.current_blueprint,
            'final_anchor_idx': self.orchestrator.current_anchor_idx,
            'total_anchors': len(self.orchestrator.current_blueprint) if self.orchestrator.current_blueprint else 0
        }
        
        # Calculate metrics
        if episode_result['success']:
            episode_result['efficiency'] = 1.0 / max(self.current_step, 1)
        
        return episode_result
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics for both memory systems."""
        return {
            'progress_memory': self.progress_memory.get_memory_stats(),
            'feasibility_memory': self.feasibility_memory.get_rule_summary(),
            'environment': self.environment,
            'max_steps': self.max_steps,
            'current_task': self.task_instruction
        }

