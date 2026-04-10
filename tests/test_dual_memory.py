"""
Unit tests for Dual Memory Framework components.

Tests verify correct implementation of paper-specified functionality.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock

import sys
sys.path.insert(0, '/Users/halgorithm/.openclaw/workspace/paper2code-output/dual-memory-2604.02734/src')

from progress_memory import ProgressMemory
from feasibility_memory import FeasibilityMemory, Transition
from model import DualMemoryOrchestrator
from trajectory_extractor import TrajectoryExtractor, ExtractedTrajectory
from verification_generator import VerificationGenerator


class TestProgressMemory:
    """Tests for Neural Progress Memory (§3.3)."""
    
    def test_initialization(self):
        """Test Progress Memory initialization with specified parameters."""
        # [SPECIFIED] §B.4: all-mpnet-base-v2, cosine similarity
        pm = ProgressMemory(
            embedding_model="all-mpnet-base-v2",
            task_retrieval_k=3,
            anchor_retrieval_k=3,
            similarity_metric="cosine"
        )
        
        assert pm.embedding_model == "all-mpnet-base-v2"
        assert pm.task_retrieval_k == 3
        assert pm.anchor_retrieval_k == 3
        assert pm.similarity_metric == "cosine"
    
    def test_add_successful_trajectory(self):
        """Test adding trajectory creates proper blueprint (Eq. 8)."""
        pm = ProgressMemory(task_retrieval_k=3)
        
        # [SPECIFIED] §3.3, Eq. 8: 𝒫 = {x, {(p_l, c_l)}_{l=1}^L}
        trajectory = {
            'task_id': 'test_task_1',
            'task': 'Put a clean mug on the countertop',
            'steps': [
                {'observation': 'In kitchen', 'action': 'go to sink'},
                {'observation': 'At sink', 'action': 'pick up mug'},
                {'observation': 'Holding mug', 'action': 'clean mug'},
                {'observation': 'Clean mug', 'action': 'go to countertop'},
                {'observation': 'At countertop', 'action': 'put mug on countertop'}
            ],
            'success': True
        }
        
        blueprint = pm.add_successful_trajectory(trajectory)
        
        assert blueprint.task_instruction == 'Put a clean mug on the countertop'
        assert len(blueprint.anchors) > 0  # Should have extracted anchors
        assert blueprint.embedding is not None
        
    def test_retrieve_task_blueprints(self):
        """Test task-level retrieval (§3.4, §B.4)."""
        pm = ProgressMemory(task_retrieval_k=3)
        
        # Add some trajectories
        for i in range(5):
            pm.add_successful_trajectory({
                'task_id': f'task_{i}',
                'task': f'Place object {i} on table',
                'steps': [
                    {'observation': 'Start', 'action': 'go to object'},
                    {'observation': 'At object', 'action': 'pick object'},
                    {'observation': 'Holding object', 'action': 'go to table'},
                    {'observation': 'At table', 'action': 'put object on table'}
                ],
                'success': True
            })
        
        # [SPECIFIED] §3.4: "TopK_ℳ_p(x*)"
        results = pm.retrieve_task_blueprints('Put cup on table', k=3)
        
        assert len(results) <= 3  # [SPECIFIED] §B.4
        if len(results) > 0:
            assert 'similarity' in results[0]
            assert 'anchors' in results[0]


class TestFeasibilityMemory:
    """Tests for Symbolic Feasibility Memory (§3.2)."""
    
    def test_initialization(self):
        """Test Feasibility Memory initialization."""
        # [UNSPECIFIED] Reasonable defaults
        fm = FeasibilityMemory(
            max_rules=100,
            strict_no_false_positives=True  # [SPECIFIED] §3.2
        )
        
        assert fm.max_rules == 100
        assert fm.strict_no_false_positives is True
    
    def test_check_validity(self):
        """Test validity indicator Valid(o) (§B.5)."""
        fm = FeasibilityMemory()
        
        # [SPECIFIED] §B.5: Explicit environmental rejection
        assert fm._check_validity("You picked up the object.") is True
        assert fm._check_validity("You can't see that object.") is False
        assert fm._check_validity("Nothing happens.") is False
    
    def test_add_trajectories(self):
        """Test processing trajectories and extracting transitions (Eq. 3, 4)."""
        fm = FeasibilityMemory()
        
        # [SPECIFIED] §3.2, Eq. 3: 𝒵 = ⋃ z_t^(i)
        trajectories = [
            {
                'task_id': 'test_1',
                'task': 'Test task',
                'steps': [
                    {
                        'observation': 'Start',
                        'action': 'pick up invisible_object',
                        'next_observation': "You don't see that object.",
                        'scene_graph': {'entities': ['table', 'chair']},
                        'valid': False
                    },
                    {
                        'observation': "You don't see that object.",
                        'action': 'look around',
                        'next_observation': 'You see a table and chair.',
                        'scene_graph': {'entities': ['table', 'chair']},
                        'valid': True
                    }
                ],
                'success': False
            }
        ]
        
        fm.add_trajectories(trajectories)
        
        # [SPECIFIED] §3.2, Eq. 4: Partition into 𝒵+ and 𝒵−
        assert len(fm.positive_transitions) == 1
        assert len(fm.negative_transitions) == 1
    
    def test_rule_coverage_calculation(self):
        """Test coverage calculation (Eq. 6)."""
        fm = FeasibilityMemory()
        
        # Add test transitions
        fm.negative_transitions = [
            Transition('t1', 'obs1', {}, 'action1', 'next1', False),
            Transition('t2', 'obs2', {}, 'action2', 'next2', False),
        ]
        
        # Create mock rule
        mock_rule = Mock()
        mock_rule.verify = Mock(side_effect=[
            (False, "Error", "Fix it"),  # Covers t1
            (True, "OK", None),          # Doesn't cover t2
        ])
        mock_rule.coverage = set()
        
        coverage = fm._calculate_coverage(mock_rule)
        
        # [SPECIFIED] §3.2, Eq. 6: Cover(r) = {(o,g,a,o') ∈ 𝒵− | ...}
        assert len(coverage) == 1
        assert 't1' in coverage


class TestTrajectoryExtractor:
    """Tests for Trajectory Extraction (§3.1, Eq. 2)."""
    
    def test_initialization(self):
        """Test extractor initialization with specified parameters."""
        # [SPECIFIED] §3.1, §B.1: "50 training tasks"
        extractor = TrajectoryExtractor(
            base_agent_type="react",  # [SPECIFIED] §3.1
            n_training_tasks=50
        )
        
        assert extractor.base_agent_type == "react"
        assert extractor.n_training_tasks == 50
    
    def test_process_rollout(self):
        """Test processing single rollout."""
        extractor = TrajectoryExtractor()
        
        rollout = {
            'task_id': 'test_task',
            'task': 'Put clean mug on table',
            'steps': [
                {
                    'observation': 'In kitchen',
                    'action': 'go to sink',
                    'next_observation': 'At sink',
                    'scene_graph': {'entities': ['sink', 'counter']},
                    'valid': True
                }
            ],
            'reward': 1.0,
            'success': True
        }
        
        trajectory = extractor._process_rollout(rollout)
        
        assert trajectory.task_id == 'test_task'
        assert trajectory.success is True  # [SPECIFIED] §3.1: R(τ) ∈ {0,1}
        assert len(trajectory.steps) == 1


class TestVerificationGenerator:
    """Tests for Verification Function Synthesis (§3.2, Eq. 5)."""
    
    def test_initialization(self):
        """Test generator initialization."""
        mock_llm = Mock()
        gen = VerificationGenerator(mock_llm)
        
        assert gen.llm == mock_llm
        assert gen.validate_syntax is True
    
    def test_extract_code_from_response(self):
        """Test parsing code from LLM response."""
        gen = VerificationGenerator(Mock())
        
        # Test with code block
        response1 = "```python\ndef verify_action(o, g, a):\n    return True, 'OK', None\n```"
        code1 = gen._extract_code(response1)
        assert "def verify_action" in code1
        
        # Test without code block
        response2 = "def verify_action(o, g, a):\n    return True, 'OK', None"
        code2 = gen._extract_code(response2)
        assert code2 is not None
    
    def test_validate_syntax(self):
        """Test Python syntax validation."""
        gen = VerificationGenerator(Mock())
        
        valid_code = "def verify_action(o, g, a):\n    return True, 'OK', None"
        assert gen._validate_syntax(valid_code) is True
        
        invalid_code = "def verify_action(o, g, a):\n    return True 'OK' None"  # Missing commas
        assert gen._validate_syntax(invalid_code) is False


class TestDualMemoryOrchestrator:
    """Tests for Main Orchestrator (§3.1, §3.4)."""
    
    def test_initialization(self):
        """Test orchestrator initialization."""
        mock_pm = Mock()
        mock_fm = Mock()
        mock_llm = Mock()
        config = {'inference': {'max_refinement_iterations': 3}}
        
        orchestrator = DualMemoryOrchestrator(mock_pm, mock_fm, mock_llm, config)
        
        assert orchestrator.progress_memory == mock_pm
        assert orchestrator.feasibility_memory == mock_fm
        assert orchestrator.max_refinement_iterations == 3
    
    def test_initialize_task(self):
        """Test task initialization with blueprint generation (Eq. 10)."""
        mock_pm = Mock()
        mock_pm.retrieve_task_blueprints.return_value = [
            {'task': 'Similar task', 'anchors': ['Navigate', 'Pick', 'Place']}
        ]
        
        mock_fm = Mock()
        mock_llm = Mock()
        mock_llm.generate.return_value = """ANCHOR 1: Navigate to kitchen
ANCHOR 2: Pick up the mug
ANCHOR 3: Clean the mug
ANCHOR 4: Place on counter"""
        
        config = {'progress_memory': {'task_retrieval_k': 3}}
        orchestrator = DualMemoryOrchestrator(mock_pm, mock_fm, mock_llm, config)
        
        blueprint = orchestrator.initialize_task("Put clean mug on counter")
        
        # [SPECIFIED] §3.4, Eq. 10: P̂ = [p̂_1, p̂_2, ..., p̂_L̂]
        assert len(blueprint) == 4
        assert all('ANCHOR' not in anchor for anchor in blueprint)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])