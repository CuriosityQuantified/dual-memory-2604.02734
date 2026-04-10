"""
Trajectory Extraction and Analysis
Success/Failure Analysis for Memory Construction

This module extracts and analyzes trajectories from agent-environment interactions
to populate Progress Memory and Feasibility Memory.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class ExtractedTrajectory:
    """Structured representation of an extracted trajectory."""
    task_id: str
    task_instruction: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    success: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # [SPECIFIED] §3.2: "pre-action observations, reconstructed scene graphs, 
    # actions, and next observations"
    transitions: List[Dict] = field(default_factory=list)


class TrajectoryExtractor:
    """
    Extracts trajectories from agent rollouts and prepares them for memory construction.
    
    [SPECIFIED] §3.1, Eq. 2: "We first collect trajectories through the online 
    interaction of a base agent... yielding a trajectory dataset"
    
    [SPECIFIED] §3.2: "Based on the trajectory dataset 𝒟, we extract all pre-action 
    observations, reconstructed scene graphs, actions, and next observations"
    """
    
    def __init__(
        self,
        base_agent_type: str = "react",  # [SPECIFIED] §3.1: "employ the ReAct strategy"
        n_training_tasks: int = 50  # [SPECIFIED] §3.1, §B.1
    ):
        """
        Initialize trajectory extractor.
        
        Args:
            base_agent_type: Strategy for initial trajectory collection
            n_training_tasks: Number of training tasks to collect
        """
        self.base_agent_type = base_agent_type
        self.n_training_tasks = n_training_tasks
        
        self.logger = logging.getLogger(__name__)
        self.trajectories: List[ExtractedTrajectory] = []
        
    def extract_from_rollouts(
        self,
        rollouts: List[Dict[str, Any]]
    ) -> Tuple[List[ExtractedTrajectory], List[ExtractedTrajectory]]:
        """
        Extract trajectories from agent rollouts and partition into success/failure.
        
        [SPECIFIED] §3.2, Eq. 4: "partition the transition pool 𝒵 into a 
        positive set 𝒵+ and a negative set 𝒵−"
        
        [SPECIFIED] §3.3, Eq. 7: "filter out all trajectories that successfully 
        completed the task to form the positive experience set"
        
        Args:
            rollouts: List of rollout dictionaries from agent episodes
            
        Returns:
            Tuple of (successful_trajectories, failed_trajectories)
        """
        successful = []
        failed = []
        
        for rollout in rollouts:
            trajectory = self._process_rollout(rollout)
            
            if trajectory.success:
                successful.append(trajectory)
                self.logger.info(
                    f"Successful trajectory: {trajectory.task_id} "
                    f"({len(trajectory.steps)} steps)"
                )
            else:
                failed.append(trajectory)
                self.logger.info(
                    f"Failed trajectory: {trajectory.task_id} "
                    f"({len(trajectory.steps)} steps, "
                    f"{len(trajectory.transitions)} invalid transitions)"
                )
            
            self.trajectories.append(trajectory)
        
        self.logger.info(
            f"Extracted {len(successful)} successful and {len(failed)} failed trajectories"
        )
        
        return successful, failed
    
    def _process_rollout(
        self,
        rollout: Dict[str, Any]
    ) -> ExtractedTrajectory:
        """Process a single rollout into structured trajectory."""
        task_id = rollout.get('task_id', f"task_{len(self.trajectories)}")
        task_instruction = rollout.get('task', '')
        
        steps = []
        transitions = []
        
        # Process each step
        for i, step_data in enumerate(rollout.get('steps', [])):
            step = {
                'step_idx': i,
                'observation': step_data.get('observation', ''),
                'action': step_data.get('action', ''),
                'next_observation': step_data.get('next_observation', ''),
                'scene_graph': step_data.get('scene_graph', {}),
                'valid': step_data.get('valid', True)  # [SPECIFIED] §B.5
            }
            steps.append(step)
            
            # Create transition record [§3.2, Eq. 3]
            transition = {
                'transition_id': f"{task_id}_t{i}",
                'observation': step['observation'],
                'scene_graph': step['scene_graph'],
                'action': step['action'],
                'next_observation': step['next_observation'],
                'valid': step['valid']
            }
            
            if not step['valid']:
                transitions.append(transition)
        
        # Determine success
        success = rollout.get('success', False)
        final_reward = rollout.get('reward', 0)
        
        # [SPECIFIED] §3.1: "environment returns a binary reward R(τ) ∈ {0,1}"
        if final_reward > 0:
            success = True
        
        return ExtractedTrajectory(
            task_id=task_id,
            task_instruction=task_instruction,
            steps=steps,
            success=success,
            metadata={
                'final_reward': final_reward,
                'n_steps': len(steps),
                'n_invalid_steps': len(transitions),
                'environment': rollout.get('environment', 'unknown')
            },
            transitions=transitions
        )
    
    def build_transition_pool(
        self,
        trajectories: Optional[List[ExtractedTrajectory]] = None
    ) -> Dict[str, List[Dict]]:
        """
        Build global transition pool from trajectories.
        
        [SPECIFIED] §3.2, Eq. 3: "𝒵 = ⋃_{i=1}^{50} {z_t^(i)}"
        
        [SPECIFIED] §3.2: "Based on whether the subsequent observation o_{t+1} 
        indicates a successful action execution, we partition the transition pool"
        
        Returns:
            Dictionary with 'positive' and 'negative' transition lists
        """
        if trajectories is None:
            trajectories = self.trajectories
        
        positive_transitions = []
        negative_transitions = []
        
        for traj in trajectories:
            for step in traj.steps:
                transition = {
                    'task_id': traj.task_id,
                    'observation': step['observation'],
                    'scene_graph': step['scene_graph'],
                    'action': step['action'],
                    'next_observation': step['next_observation'],
                    'valid': step['valid']
                }
                
                # [SPECIFIED] §3.2, Eq. 4: Valid(o) indicator
                if step['valid']:
                    positive_transitions.append(transition)
                else:
                    negative_transitions.append(transition)
        
        self.logger.info(
            f"Transition pool: {len(positive_transitions)} positive, "
            f"{len(negative_transitions)} negative"
        )
        
        return {
            'positive': positive_transitions,
            'negative': negative_transitions,
            'all': positive_transitions + negative_transitions
        }
    
    def analyze_failure_patterns(
        self,
        failed_trajectories: List[ExtractedTrajectory]
    ) -> Dict[str, Any]:
        """
        Analyze patterns in failed trajectories for debugging and analysis.
        
        [ASSUMPTION] Helper method for understanding failure modes
        """
        patterns = defaultdict(list)
        
        for traj in failed_trajectories:
            for transition in traj.transitions:
                action_type = self._classify_action(transition['action'])
                patterns[action_type].append({
                    'task_id': traj.task_id,
                    'action': transition['action'],
                    'observation': transition['observation'][:100]
                })
        
        # Calculate statistics
        stats = {
            'n_failed_trajectories': len(failed_trajectories),
            'failure_patterns': {
                pattern: len(instances)
                for pattern, instances in patterns.items()
            },
            'most_common_failure': max(patterns.keys(), key=lambda k: len(patterns[k]))
            if patterns else None,
            'pattern_details': dict(patterns)
        }
        
        return stats
    
    def _classify_action(self, action: str) -> str:
        """Classify action type for pattern analysis. [ASSUMPTION]"""
        action_lower = action.lower()
        
        if 'go to' in action_lower:
            return 'navigation'
        elif 'pick' in action_lower or 'take' in action_lower:
            return 'pickup'
        elif 'put' in action_lower or 'place' in action_lower:
            return 'placement'
        elif 'open' in action_lower:
            return 'open'
        elif 'close' in action_lower:
            return 'close'
        elif 'clean' in action_lower or 'wash' in action_lower:
            return 'cleaning'
        elif 'heat' in action_lower or 'microwave' in action_lower:
            return 'heating'
        elif 'cool' in action_lower or 'fridge' in action_lower:
            return 'cooling'
        else:
            return 'other'
    
    def get_extraction_summary(self) -> Dict[str, Any]:
        """Return summary of extracted trajectories."""
        if not self.trajectories:
            return {'status': 'no_trajectories'}
        
        successful = sum(1 for t in self.trajectories if t.success)
        failed = len(self.trajectories) - successful
        
        total_steps = sum(len(t.steps) for t in self.trajectories)
        total_invalid = sum(t.metadata.get('n_invalid_steps', 0) for t in self.trajectories)
        
        return {
            'n_trajectories': len(self.trajectories),
            'n_successful': successful,
            'n_failed': failed,
            'success_rate': successful / len(self.trajectories) if self.trajectories else 0,
            'total_steps': total_steps,
            'avg_steps_per_trajectory': total_steps / len(self.trajectories) if self.trajectories else 0,
            'total_invalid_transitions': total_invalid,
            'invalid_rate': total_invalid / total_steps if total_steps else 0
        }

