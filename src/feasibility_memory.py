"""
Symbolic Feasibility Memory Implementation
§3.2 Feasibility Alignment via Symbolic Memory

This module implements the symbolic memory component that synthesizes executable 
Python verification functions from failed transitions to perform strict logical 
validation.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib


@dataclass
class VerificationRule:
    """
    Executable verification rule.
    
    [SPECIFIED] §3.2, Eq. 5: "f_r(o_t, g_t, a_t) → (c_r, m_r, u_r)"
    
    Where:
    - o_t: pre-action observation
    - g_t: reconstructed scene graph
    - a_t: candidate action
    - c_r ∈ {0, 1}: binary legality decision
    - m_r: error message string
    - u_r: correction suggestion string
    """
    rule_id: str
    rule_function: Callable  # Executable Python function
    source_code: str  # Original source for inspection
    coverage: Set[str] = field(default_factory=set)  # IDs of negative examples covered
    false_positives: Set[str] = field(default_factory=set)  # IDs of positive examples blocked
    
    def verify(
        self, 
        observation: str, 
        scene_graph: Dict, 
        action: str
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Execute verification rule.
        
        [SPECIFIED] §3.2, Eq. 5
        
        Returns: (permitted, message, suggestion)
        """
        try:
            return self.rule_function(observation, scene_graph, action)
        except Exception as e:
            # [ASSUMPTION] Rule execution failure = not permitted
            return False, f"Rule execution error: {str(e)}", None


@dataclass
class Transition:
    """Single environment transition."""
    transition_id: str
    observation: str  # o_t
    scene_graph: Dict  # g_t
    action: str  # a_t
    next_observation: str  # o_{t+1}
    valid: bool  # Valid(o_{t+1}) [§3.2, Eq. 4]


class FeasibilityMemory:
    """
    Symbolic Feasibility Memory for executable action verification.
    
    [SPECIFIED] §3.2: "we model it with symbolic executable verifiers that 
    filter invalid actions before execution"
    
    [SPECIFIED] §3.2: "fragmented failure experiences are transformed into 
    verifiable, interpretable, and directly executable local symbolic constraints"
    """
    
    def __init__(
        self,
        max_rules: int = 100,  # [UNSPECIFIED] §3.2: "predefined rule budget"
        min_coverage_gain: float = 0.01,  # [UNSPECIFIED] §3.2: "marginal gain threshold"
        strict_no_false_positives: bool = True  # [SPECIFIED] §3.2
    ):
        """
        Initialize Feasibility Memory.
        
        [SPECIFIED] §3.2: "The final retained set of rules constitutes the 
        Feasibility Memory, denoted as ℳ_f"
        """
        self.max_rules = max_rules
        self.min_coverage_gain = min_coverage_gain
        self.strict_no_false_positives = strict_no_false_positives
        
        # [SPECIFIED] §3.2: "The final retained set of rules"
        self.rules: Dict[str, VerificationRule] = {}
        
        # Training data storage
        self.positive_transitions: List[Transition] = []
        self.negative_transitions: List[Transition] = []
        
        self.logger = logging.getLogger(__name__)
    
    def add_trajectories(
        self, 
        trajectories: List[Dict[str, Any]]
    ) -> None:
        """
        Process trajectories and extract transitions.
        
        [SPECIFIED] §3.2, Eq. 3: "𝒵 = ⋃_{i=1}^{50} {z_t^(i) = (o_t^(i), g_t^(i), a_t^(i), o_{t+1}^(i))}"
        """
        for traj in trajectories:
            self._process_trajectory(traj)
        
        self.logger.info(
            f"Processed {len(self.positive_transitions)} positive and "
            f"{len(self.negative_transitions)} negative transitions"
        )
    
    def _process_trajectory(self, trajectory: Dict[str, Any]) -> None:
        """Extract transitions from a single trajectory."""
        task_id = trajectory.get('task_id', 'unknown')
        steps = trajectory.get('steps', [])
        
        for i, step in enumerate(steps):
            obs = step.get('observation', '')
            action = step.get('action', '')
            next_obs = step.get('next_observation', '')
            scene_graph = step.get('scene_graph', {})
            
            # [SPECIFIED] §3.2, Eq. 4: Valid(o) indicator
            valid = self._check_validity(next_obs)
            
            trans_id = f"{task_id}_step_{i}"
            transition = Transition(
                transition_id=trans_id,
                observation=obs,
                scene_graph=scene_graph,
                action=action,
                next_observation=next_obs,
                valid=valid
            )
            
            # Partition into positive and negative sets [§3.2, Eq. 4]
            if valid:
                self.positive_transitions.append(transition)
            else:
                self.negative_transitions.append(transition)
    
    def _check_validity(self, observation: str) -> bool:
        """
        Check if observation indicates valid action execution.
        
        [SPECIFIED] §B.5: "explicit environmental rejection rather than 
        general lack of progress"
        
        [SPECIFIED] §B.5: "Invalid if: (1) Environment refuses to execute 
        or (2) Environment fails to recognize action"
        """
        # [ASSUMPTION] Common failure patterns in text-based environments
        failure_patterns = [
            r"can't\s+\w+",
            r"cannot\s+\w+",
            r"unable\s+to",
            r"don't\s+see",
            r"not\s+(?:visible|present|available)",
            r"nothing\s+happened",
            r"no\s+such",
            r"invalid\s+action",
            r"you\s+don't\s+have",
            r"you\s+are\s+not",
            r"you\s+cannot",
        ]
        
        obs_lower = observation.lower()
        for pattern in failure_patterns:
            if re.search(pattern, obs_lower):
                return False
        
        return True
    
    def induce_rules(self, llm_client) -> List[VerificationRule]:
        """
        Induce verification rules from negative transitions.
        
        [SPECIFIED] §3.2: "we perform rule induction on the negative set 𝒵−. 
        The Inductor Agent contrasts the contexts of positive and negative examples 
        to summarize the natural language constraints responsible for action failures"
        """
        if not self.negative_transitions:
            self.logger.warning("No negative transitions to induce rules from")
            return []
        
        induced_rules = []
        
        # [ASSUMPTION] Induce rules from batches of similar failures
        # Group negative transitions by action type
        failure_groups = self._group_failures_by_pattern()
        
        for failure_type, transitions in failure_groups.items():
            # [SPECIFIED] §3.2: "The Inductor Agent contrasts positive and negative examples"
            rule = self._induce_rule_for_pattern(
                failure_type, 
                transitions, 
                llm_client
            )
            if rule:
                induced_rules.append(rule)
        
        self.logger.info(f"Induced {len(induced_rules)} candidate rules")
        return induced_rules
    
    def _group_failures_by_pattern(self) -> Dict[str, List[Transition]]:
        """Group negative transitions by action pattern. [ASSUMPTION]"""
        groups = defaultdict(list)
        
        for trans in self.negative_transitions:
            action_type = self._extract_action_type(trans.action)
            groups[action_type].append(trans)
        
        return dict(groups)
    
    def _extract_action_type(self, action: str) -> str:
        """Extract action type from action string. [ASSUMPTION]"""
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
    
    def _induce_rule_for_pattern(
        self,
        failure_type: str,
        negative_examples: List[Transition],
        llm_client
    ) -> Optional[VerificationRule]:
        """
        Induce a verification rule for a specific failure pattern.
        
        [SPECIFIED] §3.2: "which are then compiled into executable Python 
        verification functions f_r"
        """
        # Sample negative examples for the prompt
        sample_negatives = negative_examples[:5]
        
        # [ASSUMPTION] Build prompt for Inductor Agent
        prompt = self._build_inductor_prompt(failure_type, sample_negatives)
        
        # Generate rule
        response = llm_client.generate(prompt, temperature=0.0)
        
        # Parse and compile rule
        rule = self._parse_and_compile_rule(response, failure_type)
        return rule
    
    def _build_inductor_prompt(
        self,
        failure_type: str,
        negative_examples: List[Transition]
    ) -> str:
        """Build prompt for Inductor Agent. [ASSUMPTION]"""
        prompt_parts = [
            f"You are an Inductor Agent. Create a Python verification rule for '{failure_type}' actions.\n\n",
            "The rule function should have the signature:\n",
            "def verify_action(observation: str, scene_graph: dict, action: str) -> tuple:\n",
            "    # Returns: (permitted: bool, message: str, suggestion: str or None)\n\n",
            "Analyze these failure examples and create a rule that detects similar violations:\n\n"
        ]
        
        for i, trans in enumerate(negative_examples, 1):
            prompt_parts.append(f"Example {i}:\n")
            prompt_parts.append(f"  Observation: {trans.observation[:100]}...\n")
            prompt_parts.append(f"  Action: {trans.action}\n")
            prompt_parts.append(f"  Result: {trans.next_observation[:100]}...\n\n")
        
        prompt_parts.extend([
            "Generate a complete Python function that:\n",
            "1. Checks if an action is feasible given the observation and scene graph\n",
            "2. Returns (True, 'OK', None) if permitted\n",
            "3. Returns (False, 'Error message', 'Suggestion') if not permitted\n",
            "\nProvide ONLY the Python function, no explanation:"
        ])
        
        return "".join(prompt_parts)
    
    def _parse_and_compile_rule(
        self,
        response: str,
        rule_name: str
    ) -> Optional[VerificationRule]:
        """Parse LLM response and compile into executable rule. [ASSUMPTION]"""
        # Extract code block
        code_match = re.search(r'```python\s*(.*?)\s*```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1)
        else:
            # Assume entire response is code
            code = response.strip()
        
        # Clean up the code
        code = code.replace('def verify_action(', 'def _rule_func(')
        
        # Generate unique rule ID
        rule_id = f"rule_{rule_name}_{hashlib.md5(code.encode()).hexdigest()[:8]}"
        
        try:
            # Compile the function
            namespace = {}
            exec(code, namespace)
            rule_func = namespace.get('_rule_func')
            
            if rule_func is None:
                self.logger.warning(f"Could not extract rule function from: {code[:200]}")
                return None
            
            return VerificationRule(
                rule_id=rule_id,
                rule_function=rule_func,
                source_code=code
            )
        except Exception as e:
            self.logger.error(f"Failed to compile rule: {e}")
            return None
    
    def select_rules(self, candidate_rules: List[VerificationRule]) -> None:
        """
        Select rules via greedy coverage-based selection.
        
        [SPECIFIED] §3.2, Eq. 6: "Cover(r) = {(o,g,a,o') ∈ 𝒵− | f_r(o,g,a) = (0, m_r, u_r)}"
        
        [SPECIFIED] §3.2: "The system iteratively and greedily selects the rule 
        that covers the maximum number of previously uncovered negative examples"
        
        [SPECIFIED] §3.2: "any rule that incorrectly blocks a positive example 
        is strictly discarded"
        """
        # Evaluate each candidate rule
        valid_rules = []
        
        for rule in candidate_rules:
            # Check for false positives [SPECIFIED] §3.2
            if self.strict_no_false_positives:
                false_positives = self._check_false_positives(rule)
                if false_positives:
                    self.logger.debug(
                        f"Discarding rule {rule.rule_id}: blocks {len(false_positives)} positive examples"
                    )
                    rule.false_positives = false_positives
                    continue
            
            # Calculate coverage [SPECIFIED] §3.2, Eq. 6
            coverage = self._calculate_coverage(rule)
            rule.coverage = coverage
            
            if coverage:
                valid_rules.append(rule)
        
        # Greedy selection [SPECIFIED] §3.2
        self._greedy_selection(valid_rules)
    
    def _check_false_positives(self, rule: VerificationRule) -> Set[str]:
        """Check if rule incorrectly blocks any positive transitions."""
        false_positives = set()
        
        for trans in self.positive_transitions:
            permitted, _, _ = rule.verify(
                trans.observation,
                trans.scene_graph,
                trans.action
            )
            if not permitted:
                false_positives.add(trans.transition_id)
        
        return false_positives
    
    def _calculate_coverage(self, rule: VerificationRule) -> Set[str]:
        """Calculate which negative transitions this rule covers."""
        covered = set()
        
        for trans in self.negative_transitions:
            permitted, _, _ = rule.verify(
                trans.observation,
                trans.scene_graph,
                trans.action
            )
            if not permitted:
                covered.add(trans.transition_id)
        
        return covered
    
    def _greedy_selection(self, valid_rules: List[VerificationRule]) -> None:
        """
        Greedily select rules by coverage.
        
        [SPECIFIED] §3.2: "iteratively and greedily selects the rule that covers 
        the maximum number of previously uncovered negative examples, until a predefined 
        rule budget or marginal gain threshold is reached"
        """
        uncovered = set(t.transition_id for t in self.negative_transitions)
        selected_rules = []
        
        while uncovered and len(selected_rules) < self.max_rules:
            # Find rule with max coverage of uncovered
            best_rule = None
            best_coverage = set()
            best_score = 0
            
            for rule in valid_rules:
                if rule.rule_id in [r.rule_id for r in selected_rules]:
                    continue
                
                new_coverage = rule.coverage & uncovered
                score = len(new_coverage)
                
                # [UNSPECIFIED] Prefer rules with higher precision
                if rule.false_positives:
                    score -= len(rule.false_positives) * 0.5
                
                if score > best_score:
                    best_score = score
                    best_rule = rule
                    best_coverage = new_coverage
            
            # Check marginal gain threshold [UNSPECIFIED]
            if best_score < self.min_coverage_gain * len(self.negative_transitions):
                break
            
            if best_rule is None:
                break
            
            selected_rules.append(best_rule)
            uncovered -= best_coverage
            
            self.logger.info(
                f"Selected rule {best_rule.rule_id}: covers {len(best_coverage)} new failures"
            )
        
        # Store selected rules
        self.rules = {r.rule_id: r for r in selected_rules}
        
        self.logger.info(
            f"Final Feasibility Memory: {len(self.rules)} rules covering "
            f"{len(set().union(*[r.coverage for r in selected_rules]))} failures"
        )
    
    def verify_action(
        self,
        observation: str,
        scene_graph: Dict,
        action: str
    ) -> List[Dict]:
        """
        Verify action against all rules in Feasibility Memory.
        
        [SPECIFIED] §3.4: "Feasibility Memory acts as an interception module"
        
        Returns list of verification results, each containing:
        - permitted: bool
        - message: str
        - suggestion: Optional[str]
        - rule_id: str
        """
        results = []
        
        for rule_id, rule in self.rules.items():
            permitted, message, suggestion = rule.verify(
                observation, scene_graph, action
            )
            
            results.append({
                'rule_id': rule_id,
                'permitted': permitted,
                'message': message,
                'suggestion': suggestion,
                'source_code': rule.source_code if not permitted else None
            })
        
        return results
    
    def get_rule_summary(self) -> Dict[str, Any]:
        """Return summary of rules in memory."""
        return {
            'n_rules': len(self.rules),
            'n_positive_transitions': len(self.positive_transitions),
            'n_negative_transitions': len(self.negative_transitions),
            'total_coverage': len(set().union(*[r.coverage for r in self.rules.values()]))
            if self.rules else 0
        }

