"""
Main Orchestrator for the Neuro-Symbolic Dual Memory Framework
§3.1 Overview and §3.4 Dual-Alignment Inference

This module implements the unified inference loop that combines neural progress
guidance with symbolic feasibility verification.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

# [SPECIFIED] §3.1: POMDP formulation
@dataclass
class POMDPState:
    """Represents the agent's view of the environment state."""
    # [SPECIFIED] §3.1: ℰ = (𝒮, 𝒜, 𝒪, 𝒯, Ω)
    observation: str  # o_t ∈ 𝒪 (observation space)
    history: List[Tuple[str, str]]  # h_t = interaction history
    scene_graph: Optional[Dict] = None  # g_t = Γ(h_t) [§3.2, Eq. 3]


@dataclass
class ActionProposal:
    """Candidate action with metadata."""
    action: str  # a_t ∈ 𝒜 (action space)
    source: str  # "neural" | "symbolic" | "refined"
    confidence: float  # §3.4: progress-consistent confidence
    iteration: int = 0  # §3.4, Eq. 12: refinement iteration count


class DualMemoryOrchestrator:
    """
    Main orchestrator implementing the dual-alignment inference loop.
    
    [SPECIFIED] §3.1: "We therefore explicitly decouple these two objectives 
    with a neuro-symbolic dual memory design"
    
    [SPECIFIED] §3.4: "We combine the two memories in a unified reasoning loop 
    with explicit functional separation"
    """
    
    def __init__(
        self,
        progress_memory,  # Neural Progress Memory ℳ_p [§3.3]
        feasibility_memory,  # Symbolic Feasibility Memory ℳ_f [§3.2]
        llm_client,  # Backbone model [§B.2: gpt-4o-2024-11-20]
        config: Dict[str, Any]
    ):
        """
        Initialize the orchestrator.
        
        [SPECIFIED] §3.1: "maximize 𝔼_τ∼π(·|ℳ_p,ℳ_f)[R(τ)]"
        """
        self.progress_memory = progress_memory
        self.feasibility_memory = feasibility_memory
        self.llm = llm_client
        self.config = config
        
        # [UNSPECIFIED] Default from config
        self.max_refinement_iterations = config.get(
            'inference', {}
        ).get('max_refinement_iterations', 3)  # [ASSUMPTION]
        
        self.logger = logging.getLogger(__name__)
        self.current_blueprint: Optional[List[str]] = None  # [§3.4, Eq. 10]
        self.current_anchor_idx: int = 0
        
    def initialize_task(self, task_instruction: str) -> List[str]:
        """
        Initialize task execution by generating procedural blueprint.
        
        [SPECIFIED] §3.4: "Given a new task x*, the system first retrieves 
        the set of semantically most relevant historical blueprints"
        
        [SPECIFIED] §3.4, Eq. 10: "P̂ = [p̂_1, p̂_2, ..., p̂_L̂]"
        """
        # Retrieve relevant blueprints from Progress Memory
        retrieved_blueprints = self.progress_memory.retrieve_task_blueprints(
            task_instruction,
            k=self.config.get('progress_memory', {}).get('task_retrieval_k', 3)  # [SPECIFIED] §B.4
        )
        
        # [SPECIFIED] §3.4: "The Blueprint Planner Agent takes x* and the 
        # retrieved prior blueprints as conditions to generate a structured blueprint"
        self.current_blueprint = self._generate_blueprint(
            task_instruction, 
            retrieved_blueprints
        )
        self.current_anchor_idx = 0
        
        self.logger.info(f"Generated blueprint with {len(self.current_blueprint)} anchors")
        return self.current_blueprint
    
    def _generate_blueprint(
        self, 
        task: str, 
        retrieved_blueprints: List[Dict]
    ) -> List[str]:
        """
        Generate structured procedural blueprint with progress anchors.
        
        [SPECIFIED] §3.3: "decouple it along the temporal dimension into 
        a task-level procedural blueprint"
        
        [SPECIFIED] §3.3, Eq. 8: "𝒫 = {x, {(p_l, c_l)}_{l=1}^L}"
        """
        # [ASSUMPTION] Using LLM to generate blueprint structure
        # Paper mentions "Blueprint Planner Agent" but no prompt template provided
        prompt = self._build_blueprint_prompt(task, retrieved_blueprints)
        
        # [SPECIFIED] §B.2: "temperature set to 0"
        response = self.llm.generate(prompt, temperature=0.0)
        
        # Parse response into ordered list of progress anchors
        anchors = self._parse_blueprint_response(response)
        return anchors
    
    def _build_blueprint_prompt(
        self, 
        task: str, 
        retrieved_blueprints: List[Dict]
    ) -> str:
        """Build prompt for blueprint generation. [ASSUMPTION]"""
        prompt_parts = [
            "You are a Blueprint Planner Agent. Generate a structured procedural blueprint",
            "for the following task with clear progress anchors.\n\n",
            f"Task: {task}\n\n",
            "Retrieved similar task blueprints for reference:\n"
        ]
        
        for i, bp in enumerate(retrieved_blueprints, 1):
            prompt_parts.append(f"{i}. {bp.get('task', 'N/A')}\n")
            if 'anchors' in bp:
                prompt_parts.append(f"   Anchors: {' → '.join(bp['anchors'])}\n")
        
        prompt_parts.extend([
            "\nGenerate a blueprint with progress anchors in the format:\n",
            "ANCHOR 1: [description of first stage]\n",
            "ANCHOR 2: [description of second stage]\n",
            "..."
        ])
        
        return "".join(prompt_parts)
    
    def _parse_blueprint_response(self, response: str) -> List[str]:
        """Parse LLM response into ordered anchor list. [ASSUMPTION]"""
        anchors = []
        for line in response.strip().split('\n'):
            line = line.strip()
            if line.upper().startswith('ANCHOR'):
                # Extract anchor description
                parts = line.split(':', 1)
                if len(parts) > 1:
                    anchors.append(parts[1].strip())
                else:
                    anchors.append(line)
            elif line and not anchors:
                # First non-empty line might be the first anchor
                anchors.append(line)
        
        # [UNSPECIFIED] If no anchors found, treat entire response as single anchor
        if not anchors:
            anchors = [response.strip()]
            
        return anchors
    
    def step(
        self, 
        observation: str, 
        history: List[Tuple[str, str]]
    ) -> Tuple[str, Dict]:
        """
        Execute one step of the dual-alignment inference loop.
        
        [SPECIFIED] §3.4, Eq. 12: "ã_t = π_θ(h_t, p̂_j, c_j*), 
                                     a_t = Refine(π_θ, h_t, g_t, p̂_j, c_j*, ℳ_f)"
        
        Returns:
            action: The selected action a_t
            metadata: Step metadata for logging/analysis
        """
        if not self.current_blueprint:
            raise RuntimeError("Task not initialized. Call initialize_task() first.")
        
        # Get current progress anchor [§3.4, Eq. 10]
        current_anchor = self.current_blueprint[self.current_anchor_idx]
        
        # [SPECIFIED] §3.4, Eq. 11: "c_j* = Retrieve_ℳ_p(p̂_j)"
        reference_chunk = self.progress_memory.retrieve_anchor_chunk(
            current_anchor,
            k=self.config.get('progress_memory', {}).get('anchor_retrieval_k_alfworld', 3)
            # [SPECIFIED] §B.4: "top 3 similar anchors in ALFWorld and WebShop"
        )
        
        # Reconstruct scene graph [§3.2, Eq. 3: g_t = Γ(h_t)]
        scene_graph = self._reconstruct_scene_graph(history)
        
        # [SPECIFIED] §3.4: "Actor Agent synthesizes h_t, x*, p̂_j, c_j* to generate ã_t"
        candidate = self._generate_candidate_action(
            observation, history, current_anchor, reference_chunk
        )
        
        # [SPECIFIED] §3.4: "Feasibility Memory acts as interception module"
        # Iterative refinement under symbolic rules
        action, refinement_info = self._refine_action(
            candidate, observation, scene_graph, current_anchor
        )
        
        # [SPECIFIED] §3.4, Eq. 13: "u_t = ψ_ϕ(p̂_j, a_t, o_{t+1}, h_t)"
        # Progress Monitor evaluates stage completion
        stage_complete = self._evaluate_stage_completion(
            current_anchor, action, observation, history
        )
        
        # [SPECIFIED] §3.4, Eq. 13: "j_{t+1} = j_t + u_t"
        if stage_complete:
            if self.current_anchor_idx < len(self.current_blueprint) - 1:
                self.current_anchor_idx += 1
                self.logger.info(f"Advanced to anchor {self.current_anchor_idx + 1}")
        
        metadata = {
            'anchor': current_anchor,
            'anchor_idx': self.current_anchor_idx,
            'scene_graph': scene_graph,
            'candidate': candidate,
            'refinement_info': refinement_info,
            'stage_complete': stage_complete,
            'total_anchors': len(self.current_blueprint)
        }
        
        return action, metadata
    
    def _reconstruct_scene_graph(
        self, 
        history: List[Tuple[str, str]]
    ) -> Dict[str, Any]:
        """
        Reconstruct agent-visible scene graph from interaction history.
        
        [SPECIFIED] §3.2, Eq. 3: "g_t = Γ(h_t) where Γ(·) denotes a deterministic 
        reconstruction operator that only uses information available under POMDP setting"
        
        [SPECIFIED] §3.2: "lightweight environment-specific structured representation 
        that records only the entities, relations, and interface affordances revealed 
        by the trajectory itself"
        """
        # [ASSUMPTION] Basic scene graph structure
        # Paper references Appendix B.6 for details but content truncated
        scene_graph = {
            'entities': [],      # Objects visible in environment
            'relations': [],     # Spatial/object relationships
            'affordances': [],   # Available actions per object
            'agent_state': {},  # Agent's current state/position
            'history_summary': self._summarize_history(history)
        }
        
        # Extract entities and affordances from history
        # [ASSUMPTION] Simple extraction based on action patterns
        for obs, action in history[-5:]:  # Recent context window
            # Parse observation for entities
            entities = self._extract_entities_from_observation(obs)
            scene_graph['entities'].extend(entities)
            
            # Infer affordances from successful actions
            if 'pick' in action.lower():
                scene_graph['affordances'].append('pickable')
            if 'go to' in action.lower():
                scene_graph['affordances'].append('navigable')
        
        # Deduplicate
        scene_graph['entities'] = list(set(scene_graph['entities']))
        scene_graph['affordances'] = list(set(scene_graph['affordances']))
        
        return scene_graph
    
    def _summarize_history(self, history: List[Tuple[str, str]]) -> str:
        """Create compressed history summary. [ASSUMPTION]"""
        if not history:
            return "No prior actions"
        
        # [UNSPECIFIED] Simple truncation-based summarization
        summary_parts = []
        for obs, action in history[-10:]:  # Last 10 steps
            summary_parts.append(f"Action: {action[:50]}... → Obs: {obs[:100]}...")
        
        return "\n".join(summary_parts)
    
    def _extract_entities_from_observation(self, observation: str) -> List[str]:
        """Extract entity names from observation text. [ASSUMPTION]"""
        # [UNSPECIFIED] Simple keyword-based extraction
        # Full implementation would use NLP parsing
        entities = []
        
        # Common patterns in embodied environments
        import re
        # Look for object mentions (capitalized words following articles)
        pattern = r'\b(?:a|an|the|some)\s+([A-Z][a-z]+(?:\s+[a-z]+)*)\b'
        matches = re.findall(pattern, observation, re.IGNORECASE)
        entities.extend(matches)
        
        return entities
    
    def _generate_candidate_action(
        self,
        observation: str,
        history: List[Tuple[str, str]],
        anchor: str,
        reference_chunk: Optional[List[Dict]]
    ) -> ActionProposal:
        """
        Generate progress-consistent candidate action.
        
        [SPECIFIED] §3.4: "Actor Agent synthesizes the historical observation h_t, 
        the original task x*, the current anchor p̂_j, and the reference action c_j* 
        to generate a candidate action ã_t"
        """
        # [ASSUMPTION] Build actor prompt
        prompt = self._build_actor_prompt(
            observation, history, anchor, reference_chunk
        )
        
        # [SPECIFIED] §B.2: temperature=0
        action_text = self.llm.generate(prompt, temperature=0.0).strip()
        
        return ActionProposal(
            action=action_text,
            source="neural",
            confidence=0.8,  # [UNSPECIFIED] Default confidence
            iteration=0
        )
    
    def _build_actor_prompt(
        self,
        observation: str,
        history: List[Tuple[str, str]],
        anchor: str,
        reference_chunk: Optional[List[Dict]]
    ) -> str:
        """Build prompt for actor agent. [ASSUMPTION]"""
        prompt_parts = [
            "You are an Actor Agent. Generate the next action to progress toward the current stage.\n\n",
            f"Current Progress Anchor: {anchor}\n",
            f"Current Observation: {observation}\n\n"
        ]
        
        if history:
            prompt_parts.append(f"Recent History:\n{self._summarize_history(history[-3:])}\n\n")
        
        if reference_chunk:
            prompt_parts.append("Reference actions from similar stages:\n")
            for i, ref in enumerate(reference_chunk[:3], 1):
                prompt_parts.append(f"  {i}. {ref.get('action', 'N/A')}\n")
            prompt_parts.append("\n")
        
        prompt_parts.append("Generate a single, specific action:")
        
        return "".join(prompt_parts)
    
    def _refine_action(
        self,
        candidate: ActionProposal,
        observation: str,
        scene_graph: Dict,
        anchor: str
    ) -> Tuple[str, Dict]:
        """
        Refine action through symbolic feasibility verification.
        
        [SPECIFIED] §3.4, Eq. 12: "a_t = Refine(π_θ, h_t, g_t, p̂_j, c_j*, ℳ_f)"
        
        [SPECIFIED] §3.4: "The system repeats this process until it either generates 
        an action free of physical and logical violations, or reaches a predefined 
        iteration limit"
        """
        iteration = 0
        current_action = candidate.action
        refinement_log = []
        
        while iteration < self.max_refinement_iterations:
            # [SPECIFIED] §3.2, Eq. 5: "f_r(o_t, g_t, a_t) → (c_r, m_r, u_r)"
            verification_results = self.feasibility_memory.verify_action(
                observation=observation,
                scene_graph=scene_graph,
                action=current_action
            )
            
            # Check if action passes all rules
            all_passed = all(r['permitted'] for r in verification_results)
            
            if all_passed:
                refinement_log.append({
                    'iteration': iteration,
                    'action': current_action,
                    'status': 'accepted',
                    'checks': verification_results
                })
                return current_action, {'iterations': iteration + 1, 'log': refinement_log}
            
            # [SPECIFIED] §3.2: Collect error feedback and correction suggestions
            error_messages = [r['message'] for r in verification_results if not r['permitted']]
            corrections = [r['suggestion'] for r in verification_results if not r['permitted'] and r['suggestion']]
            
            # [ASSUMPTION] Attempt to correct the action
            current_action = self._attempt_correction(
                current_action, error_messages, corrections, observation, anchor
            )
            
            refinement_log.append({
                'iteration': iteration,
                'action': current_action,
                'status': 'refined',
                'errors': error_messages,
                'suggestions': corrections
            })
            
            iteration += 1
        
        # [UNSPECIFIED] If max iterations reached, return last attempt with warning
        self.logger.warning(f"Max refinement iterations ({iteration}) reached")
        return current_action, {'iterations': iteration, 'log': refinement_log, 'max_reached': True}
    
    def _attempt_correction(
        self,
        action: str,
        errors: List[str],
        suggestions: List[str],
        observation: str,
        anchor: str
    ) -> str:
        """Attempt to correct action based on feasibility feedback. [ASSUMPTION]"""
        prompt = f"""The following action was rejected due to feasibility violations:

Action: {action}

Errors:
{chr(10).join(f'- {e}' for e in errors)}

Suggestions:
{chr(10).join(f'- {s}' for s in suggestions if s)}

Current observation: {observation}
Current goal anchor: {anchor}

Generate a corrected action that addresses these issues:"""

        # [SPECIFIED] §B.2: temperature=0
        return self.llm.generate(prompt, temperature=0.0).strip()
    
    def _evaluate_stage_completion(
        self,
        anchor: str,
        action: str,
        observation: str,
        history: List[Tuple[str, str]]
    ) -> bool:
        """
        Evaluate if current stage/anchor is complete.
        
        [SPECIFIED] §3.4, Eq. 13: "u_t = ψ_ϕ(p̂_j, a_t, o_{t+1}, h_t)"
        
        [SPECIFIED] §3.4: "u_t ∈ {0,1} is a binary switching signal. When u_t = 1, 
        the system determines the current anchor task is completed"
        """
        # [ASSUMPTION] Use LLM-based evaluation as specified
        prompt = f"""You are a Progress Monitor Agent. Evaluate whether the current 
progress anchor has been completed based on the recent action and observation.

Progress Anchor: {anchor}
Last Action: {action}
Current Observation: {observation}

Respond with only one word:
- "COMPLETE" if the anchor objective has been achieved
- "INCOMPLETE" if more actions are needed to achieve this anchor

Your assessment:"""

        # [SPECIFIED] §B.2: temperature=0
        response = self.llm.generate(prompt, temperature=0.0).strip().upper()
        
        return response.startswith("COMPLETE") or response == "YES" or response == "TRUE"

