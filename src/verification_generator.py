"""
Python Verification Function Synthesis
Symbolic Rule Generation for Feasibility Memory

This module handles the synthesis of executable Python verification functions
from failure analysis, as described in §3.2.
"""

import logging
import re
import ast
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
import hashlib


@dataclass
class GeneratedRule:
    """A generated verification rule with metadata."""
    rule_id: str
    rule_type: str
    source_code: str
    compiled_function: Callable
    natural_language_description: str
    coverage_examples: List[str] = None
    
    def __post_init__(self):
        if self.coverage_examples is None:
            self.coverage_examples = []


class VerificationGenerator:
    """
    Generates executable Python verification functions from failure patterns.
    
    [SPECIFIED] §3.2: "The Inductor Agent contrasts the contexts of positive and 
    negative examples to summarize the natural language constraints responsible for 
    action failures, which are then compiled into executable Python verification 
    functions f_r"
    
    [SPECIFIED] §3.2, Eq. 5: "f_r(o_t, g_t, a_t) → (c_r, m_r, u_r)"
    """
    
    def __init__(
        self,
        llm_client,
        validate_syntax: bool = True,
        max_rule_length: int = 2000  # [UNSPECIFIED] Reasonable default
    ):
        """
        Initialize verification generator.
        
        Args:
            llm_client: Language model for rule generation
            validate_syntax: Whether to validate generated code syntax
            max_rule_length: Maximum characters in generated rule
        """
        self.llm = llm_client
        self.validate_syntax = validate_syntax
        self.max_rule_length = max_rule_length
        
        self.logger = logging.getLogger(__name__)
    
    def generate_rule(
        self,
        failure_examples: List[Dict],
        success_examples: List[Dict],
        rule_type: str = "general"
    ) -> Optional[GeneratedRule]:
        """
        Generate a verification rule from failure examples.
        
        [SPECIFIED] §3.2: "contrasts the contexts of positive and negative 
        examples to summarize the natural language constraints"
        
        Args:
            failure_examples: List of failed transitions
            success_examples: List of successful transitions for contrast
            rule_type: Type of rule (e.g., 'navigation', 'pickup', 'placement')
            
        Returns:
            GeneratedRule if successful, None otherwise
        """
        # Build generation prompt
        prompt = self._build_generation_prompt(
            failure_examples, success_examples, rule_type
        )
        
        # Generate rule code
        try:
            response = self.llm.generate(prompt, temperature=0.0)  # [SPECIFIED] §B.2
        except Exception as e:
            self.logger.error(f"LLM generation failed: {e}")
            return None
        
        # Parse and validate
        rule = self._parse_rule_response(response, rule_type)
        
        if rule and self.validate_syntax:
            if not self._validate_syntax(rule.source_code):
                self.logger.warning(f"Generated rule has syntax errors: {rule.rule_id}")
                return None
        
        return rule
    
    def _build_generation_prompt(
        self,
        failure_examples: List[Dict],
        success_examples: List[Dict],
        rule_type: str
    ) -> str:
        """
        Build prompt for rule generation.
        
        [ASSUMPTION] Based on paper's description of Inductor Agent
        """
        prompt_parts = [
            f"You are an Inductor Agent. Generate a Python verification rule for '{rule_type}' actions.\n\n",
            "The rule must implement this function signature exactly:\n",
            "def verify_action(observation: str, scene_graph: dict, action: str) -> tuple:\n",
            "    '''\n",
            "    Verify if an action is feasible.\n",
            "    \n",
            "    Args:\n",
            "        observation: Current environment observation (text)\n",
            "        scene_graph: Structured representation of visible environment\n",
            "        action: The proposed action to verify\n",
            "    \n",
            "    Returns:\n",
            "        tuple: (permitted: bool, message: str, suggestion: str or None)\n",
            "            - permitted: True if action is valid, False otherwise\n",
            "            - message: Error message if not permitted, 'OK' if permitted\n",
            "            - suggestion: Correction suggestion if not permitted, None if permitted\n",
            "    '''\n\n"
        ]
        
        # Add failure examples
        prompt_parts.append("FAILURE EXAMPLES (actions that were invalid):\n")
        for i, example in enumerate(failure_examples[:5], 1):
            prompt_parts.append(f"\nExample {i}:\n")
            prompt_parts.append(f"  Observation: {example.get('observation', '')[:150]}...\n")
            prompt_parts.append(f"  Action: {example.get('action', '')}\n")
            prompt_parts.append(f"  Scene entities: {example.get('scene_graph', {}).get('entities', [])}\n")
        
        # Add success examples for contrast
        prompt_parts.append("\n\nSUCCESS EXAMPLES (similar actions that were valid):\n")
        for i, example in enumerate(success_examples[:3], 1):
            prompt_parts.append(f"\nExample {i}:\n")
            prompt_parts.append(f"  Observation: {example.get('observation', '')[:150]}...\n")
            prompt_parts.append(f"  Action: {example.get('action', '')}\n")
        
        prompt_parts.extend([
            "\n\nGenerate a COMPLETE Python function that:\n",
            "1. Checks preconditions required for the action type\n",
            "2. Verifies object availability using observation text and scene_graph\n",
            "3. Returns appropriate error messages and suggestions\n",
            "4. Uses simple string matching and dictionary lookups (no complex NLP)\n",
            "\nProvide ONLY the Python function, no explanation or markdown formatting."
        ])
        
        return "".join(prompt_parts)
    
    def _parse_rule_response(
        self,
        response: str,
        rule_type: str
    ) -> Optional[GeneratedRule]:
        """Parse LLM response into GeneratedRule."""
        # Extract code
        code = self._extract_code(response)
        
        if not code:
            self.logger.warning("No code found in response")
            return None
        
        # Clean up the code
        code = self._clean_code(code)
        
        # Generate ID
        rule_id = f"rule_{rule_type}_{hashlib.md5(code.encode()).hexdigest()[:8]}"
        
        # Compile function
        compiled_func = self._compile_function(code)
        if compiled_func is None:
            return None
        
        # Extract description
        description = self._extract_description(code)
        
        return GeneratedRule(
            rule_id=rule_id,
            rule_type=rule_type,
            source_code=code,
            compiled_function=compiled_func,
            natural_language_description=description
        )
    
    def _extract_code(self, response: str) -> Optional[str]:
        """Extract Python code from LLM response."""
        # Try to find code block
        patterns = [
            r'```python\s*(.*?)\s*```',
            r'```\s*(.*?)\s*```',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.DOTALL)
            if match:
                return match.group(1).strip()
        
        # If no code block, assume entire response is code
        if 'def verify_action(' in response:
            return response.strip()
        
        return None
    
    def _clean_code(self, code: str) -> str:
        """Clean and normalize generated code."""
        # Ensure function name is consistent
        code = re.sub(r'def\s+\w+\s*\(', 'def verify_action(', code)
        
        # Remove any leading/trailing whitespace per line
        lines = code.split('\n')
        cleaned_lines = []
        for line in lines:
            cleaned = line.rstrip()
            if cleaned or cleaned_lines:  # Don't add empty lines at start
                cleaned_lines.append(cleaned)
        
        return '\n'.join(cleaned_lines)
    
    def _compile_function(self, code: str) -> Optional[Callable]:
        """Compile code into callable function."""
        try:
            namespace = {}
            exec(code, namespace)
            func = namespace.get('verify_action')
            
            if func is None:
                self.logger.warning("Function 'verify_action' not found in compiled code")
                return None
            
            return func
        except Exception as e:
            self.logger.error(f"Compilation error: {e}")
            return None
    
    def _validate_syntax(self, code: str) -> bool:
        """Validate Python syntax using AST."""
        try:
            ast.parse(code)
            return True
        except SyntaxError as e:
            self.logger.warning(f"Syntax error: {e}")
            return False
    
    def _extract_description(self, code: str) -> str:
        """Extract natural language description from docstring or comments."""
        # Try to find docstring
        docstring_match = re.search(r'"""(.*?)"""', code, re.DOTALL)
        if docstring_match:
            return docstring_match.group(1).strip()[:200]
        
        # Try single quotes
        docstring_match = re.search(r"'''(.*?)'''", code, re.DOTALL)
        if docstring_match:
            return docstring_match.group(1).strip()[:200]
        
        # Extract first comment
        comment_match = re.search(r'#\s*(.+)', code)
        if comment_match:
            return comment_match.group(1).strip()[:200]
        
        return "No description available"
    
    def generate_rules_batch(
        self,
        failure_groups: Dict[str, List[Dict]],
        success_examples: List[Dict],
        max_rules_per_type: int = 3
    ) -> List[GeneratedRule]:
        """
        Generate multiple rules for different failure types.
        
        Args:
            failure_groups: Dict mapping failure type to examples
            success_examples: Positive examples for contrast
            max_rules_per_type: Max rules to generate per failure type
            
        Returns:
            List of successfully generated rules
        """
        generated_rules = []
        
        for failure_type, failures in failure_groups.items():
            self.logger.info(f"Generating rules for failure type: {failure_type}")
            
            for i in range(min(max_rules_per_type, 1)):  # At least try once per type
                rule = self.generate_rule(
                    failure_examples=failures,
                    success_examples=success_examples,
                    rule_type=failure_type
                )
                
                if rule:
                    generated_rules.append(rule)
                    self.logger.info(f"Generated rule: {rule.rule_id}")
            
            if not any(r.rule_type == failure_type for r in generated_rules):
                self.logger.warning(f"Failed to generate rule for type: {failure_type}")
        
        return generated_rules
    
    def refine_rule(
        self,
        existing_rule: GeneratedRule,
        false_positive_examples: List[Dict],
        additional_failures: List[Dict]
    ) -> Optional[GeneratedRule]:
        """
        Refine an existing rule to reduce false positives.
        
        [ASSUMPTION] Iterative refinement based on validation feedback
        """
        prompt = f"""Refine the following verification rule to fix issues:

CURRENT RULE:
{existing_rule.source_code}

This rule is incorrectly blocking these valid actions:
"""
        for i, example in enumerate(false_positive_examples[:3], 1):
            prompt += f"\n{i}. Action: {example.get('action', '')}"
            prompt += f"\n   Context: {example.get('observation', '')[:100]}..."
        
        prompt += "\n\nAlso ensure it still catches these failure cases:\n"
        for i, example in enumerate(additional_failures[:3], 1):
            prompt += f"\n{i}. Action: {example.get('action', '')}"
        
        prompt += "\n\nProvide the complete corrected function:"
        
        try:
            response = self.llm.generate(prompt, temperature=0.0)
            refined = self._parse_rule_response(response, existing_rule.rule_type)
            
            if refined:
                refined.rule_id = f"{existing_rule.rule_id}_refined"
                return refined
        except Exception as e:
            self.logger.error(f"Rule refinement failed: {e}")
        
        return None

