"""
Neural Progress Memory Implementation
§3.3 Progress Alignment via Neural Memory

This module implements the neural memory component that extracts semantic blueprints
from successful trajectories to guide global task advancement.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict

# [SPECIFIED] §3.3: "we model it with a neural memory distilled from successful trajectories"
@dataclass
class TaskBlueprint:
    """
    Structured representation of a successful trajectory.
    
    [SPECIFIED] §3.3, Eq. 8: "𝒫 = {x, {(p_l, c_l)}_{l=1}^L}"
    """
    task_instruction: str  # x: natural language task instruction
    anchors: List[str] = field(default_factory=list)  # [p_1, p_2, ..., p_L]
    action_chunks: Dict[int, List[Dict]] = field(default_factory=dict)  # {l: [(o_i, a_i)]}
    embedding: Optional[np.ndarray] = None  # e_x: task-level embedding
    anchor_embeddings: Dict[int, np.ndarray] = field(default_factory=dict)  # {l: e_l}


@dataclass
class ProgressAnchor:
    """Individual progress anchor with metadata."""
    description: str  # p_l: semantic description of stage
    action_chunk: List[Tuple[str, str]]  # c_l: [(o_i, a_i)] from b_l to e_l
    embedding: Optional[np.ndarray] = None  # e_l = ϕ_p(p_l)


class ProgressMemory:
    """
    Neural Progress Memory for stage-aware semantic guidance.
    
    [SPECIFIED] §3.3: "we design a neural-based Progress Memory, which transforms 
    successful historical trajectories into semantic blueprints with progress anchors"
    
    [SPECIFIED] §3.3: "we construct a two-level neural indexing architecture over 
    task instructions and progress anchors"
    """
    
    def __init__(
        self,
        embedding_model: str = "all-mpnet-base-v2",  # [SPECIFIED] §B.4
        task_retrieval_k: int = 3,  # [SPECIFIED] §B.4
        anchor_retrieval_k: int = 3,  # [SPECIFIED] §B.4 (ALFWorld/WebShop)
        similarity_metric: str = "cosine"  # [SPECIFIED] §B.4
    ):
        """
        Initialize Progress Memory.
        
        [SPECIFIED] §3.3, Eq. 9: "ℳ_p ← ℳ_p ∪ {(e_x, {(e_l, c_l)}_{l=1}^L)}"
        """
        self.embedding_model = embedding_model
        self.task_retrieval_k = task_retrieval_k
        self.anchor_retrieval_k = anchor_retrieval_k
        self.similarity_metric = similarity_metric
        
        # [SPECIFIED] §3.3: "two-level neural indexing"
        self.task_memory: Dict[str, TaskBlueprint] = {}  # task_id → blueprint
        self.anchor_memory: Dict[str, ProgressAnchor] = {}  # anchor_id → anchor
        
        # [ASSUMPTION] Embedding cache for efficiency
        self._embedding_cache: Dict[str, np.ndarray] = {}
        
        # [UNSPECIFIED] Embedding dimension depends on model
        self._embedding_dim: Optional[int] = None
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize embedding model
        self._init_embedding_model()
    
    def _init_embedding_model(self):
        """Initialize sentence transformer model. [ASSUMPTION]"""
        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.embedding_model)
            self._embedding_dim = self._embedder.get_sentence_embedding_dimension()
            self.logger.info(f"Loaded embedding model: {self.embedding_model} (dim={self._embedding_dim})")
        except ImportError:
            self.logger.warning("sentence_transformers not available, using mock embeddings")
            self._embedder = None
            self._embedding_dim = 768  # [ASSUMPTION] Default dimension
    
    def _compute_embedding(self, text: str) -> np.ndarray:
        """Compute embedding for text."""
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        
        if self._embedder is not None:
            embedding = self._embedder.encode(text)
        else:
            # [ASSUMPTION] Mock embedding for testing
            np.random.seed(hash(text) % 2**32)
            embedding = np.random.randn(self._embedding_dim)
            embedding = embedding / np.linalg.norm(embedding)
        
        self._embedding_cache[text] = embedding
        return embedding
    
    def _cosine_similarity(
        self, 
        vec1: np.ndarray, 
        vec2: np.ndarray
    ) -> float:
        """Compute cosine similarity. [SPECIFIED] §B.4"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def add_successful_trajectory(
        self,
        trajectory: Dict[str, Any]
    ) -> TaskBlueprint:
        """
        Process and add successful trajectory to memory.
        
        [SPECIFIED] §3.3: "Given any successful trajectory τ+ ∈ 𝒟+, we introduce a 
        Distiller Agent to decouple it along the temporal dimension into a task-level 
        procedural blueprint"
        
        [SPECIFIED] §3.3, Eq. 7: "𝒟+ = {(x^(i), ..., y^(i)) ∈ 𝒟 | y^(i) = 1}"
        """
        task_id = trajectory.get('task_id', f"task_{len(self.task_memory)}")
        task_instruction = trajectory['task']
        
        # Extract progress anchors
        # [ASSUMPTION] Distiller Agent extracts anchors from trajectory
        anchors, action_chunks = self._distill_blueprint(trajectory)
        
        # Compute embeddings
        # [SPECIFIED] §3.3: "Let the task-level embedding and the anchor-level embedding 
        # be denoted as e_x = ϕ_x(x) and e_l = ϕ_p(p_l) respectively"
        task_embedding = self._compute_embedding(task_instruction)
        
        anchor_embeddings = {}
        for idx, anchor in enumerate(anchors):
            anchor_embeddings[idx] = self._compute_embedding(anchor)
        
        # Create blueprint
        blueprint = TaskBlueprint(
            task_instruction=task_instruction,
            anchors=anchors,
            action_chunks={i: chunk for i, chunk in enumerate(action_chunks)},
            embedding=task_embedding,
            anchor_embeddings=anchor_embeddings
        )
        
        # Store in memory [§3.3, Eq. 9]
        self.task_memory[task_id] = blueprint
        
        # Also index anchors separately
        for idx, anchor in enumerate(anchors):
            anchor_id = f"{task_id}_anchor_{idx}"
            self.anchor_memory[anchor_id] = ProgressAnchor(
                description=anchor,
                action_chunk=action_chunks[idx] if idx < len(action_chunks) else [],
                embedding=anchor_embeddings[idx]
            )
        
        self.logger.info(f"Added trajectory {task_id} with {len(anchors)} anchors")
        return blueprint
    
    def _distill_blueprint(
        self, 
        trajectory: Dict[str, Any]
    ) -> Tuple[List[str], List[List[Tuple[str, str]]]]:
        """
        Distill trajectory into blueprint with anchors and action chunks.
        
        [SPECIFIED] §3.3: "This blueprint consists of a strictly ordered sequence of 
        progress anchors, denoted as p_1 → p_2 → ... → p_L"
        
        [SPECIFIED] §3.3: "the system synchronously extracts a continuous action chunk 
        corresponding to each anchor from the original trajectory, defined as 
        c_l = {(o_i, a_i)}_{i=b_l}^{e_l}"
        
        [NOTE] This is a simplified implementation. The paper describes a "Distiller Agent"
        but doesn't provide the exact algorithm.
        """
        # [ASSUMPTION] Extract steps from trajectory
        steps = trajectory.get('steps', [])
        
        if not steps:
            # [UNSPECIFIED] Fallback: single anchor with all actions
            return ["Complete task"], [[]]
        
        # [ASSUMPTION] Simple heuristic: split into anchors based on state changes
        # Full implementation would use LLM-based distillation
        anchors = []
        action_chunks = []
        
        current_chunk = []
        current_anchor = None
        
        for i, step in enumerate(steps):
            obs = step.get('observation', '')
            action = step.get('action', '')
            
            # [ASSUMPTION] Detect anchor transitions based on action type changes
            action_type = self._classify_action_type(action)
            
            if action_type != current_anchor and current_anchor is not None:
                # Start new anchor
                anchors.append(current_anchor)
                action_chunks.append(current_chunk)
                current_chunk = []
            
            current_anchor = action_type
            current_chunk.append((obs, action))
        
        # Add final anchor
        if current_anchor and current_chunk:
            anchors.append(current_anchor)
            action_chunks.append(current_chunk)
        
        # [UNSPECIFIED] Ensure at least one anchor
        if not anchors:
            anchors = ["Execute task"]
            action_chunks = [steps]
        
        return anchors, action_chunks
    
    def _classify_action_type(self, action: str) -> str:
        """
        Classify action into semantic type for anchor creation. [ASSUMPTION]
        
        [NOTE] Full implementation would use LLM to generate meaningful anchor descriptions
        """
        action_lower = action.lower()
        
        if any(word in action_lower for word in ['go to', 'navigate', 'move to']):
            return "Navigate to target location"
        elif any(word in action_lower for word in ['pick', 'take', 'grab']):
            return "Acquire target object"
        elif any(word in action_lower for word in ['put', 'place', 'drop']):
            return "Place object in target location"
        elif any(word in action_lower for word in ['clean', 'wash', 'wipe']):
            return "Clean the object"
        elif any(word in action_lower for word in ['heat', 'warm', 'microwave']):
            return "Heat the object"
        elif any(word in action_lower for word in ['cool', 'freeze', 'refrigerate']):
            return "Cool the object"
        elif any(word in action_lower for word in ['look', 'examine', 'inspect']):
            return "Examine the environment"
        elif any(word in action_lower for word in ['search', 'find', 'locate']):
            return "Search for target"
        else:
            return f"Execute: {action[:30]}..."
    
    def retrieve_task_blueprints(
        self, 
        task_instruction: str,
        k: Optional[int] = None
    ) -> List[Dict]:
        """
        Retrieve k most semantically similar task blueprints.
        
        [SPECIFIED] §3.4: "retrieve the set of semantically most relevant historical 
        blueprints from the progress memory bank ℳ_p"
        
        [SPECIFIED] §3.4: "ℛ(x*) = TopK_ℳ_p(x*)"
        
        [SPECIFIED] §B.4: "retrieve the top 3 similar tasks by default"
        """
        if k is None:
            k = self.task_retrieval_k
        
        if not self.task_memory:
            return []
        
        # Compute query embedding
        query_embedding = self._compute_embedding(task_instruction)
        
        # Calculate similarities
        similarities = []
        for task_id, blueprint in self.task_memory.items():
            if blueprint.embedding is not None:
                sim = self._cosine_similarity(query_embedding, blueprint.embedding)
                similarities.append((task_id, sim, blueprint))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k
        results = []
        for task_id, sim, blueprint in similarities[:k]:
            results.append({
                'task_id': task_id,
                'task': blueprint.task_instruction,
                'similarity': sim,
                'anchors': blueprint.anchors,
                'n_anchors': len(blueprint.anchors)
            })
        
        return results
    
    def retrieve_anchor_chunk(
        self,
        current_anchor: str,
        k: Optional[int] = None,
        environment: str = "alfworld"  # For environment-specific k values
    ) -> List[Dict]:
        """
        Retrieve action chunks matching the current progress anchor.
        
        [SPECIFIED] §3.4, Eq. 11: "c_j* = Retrieve_ℳ_p(p̂_j)"
        
        [SPECIFIED] §3.3: "retrieve anchor-aligned demonstrations matched to the 
        current stage, providing cleaner progress signals and less irrelevant context"
        
        [SPECIFIED] §B.4: Environment-specific k values
            - ALFWorld: top 3 similar anchors
            - WebShop: top 3 similar anchors  
            - TextCraft: top 0 anchors (disabled)
        """
        # [SPECIFIED] §B.4: TextCraft doesn't use anchor-level retrieval
        if environment == "textcraft":
            return []
        
        if k is None:
            k = self.anchor_retrieval_k
        
        if not self.anchor_memory:
            return []
        
        # Compute query embedding
        query_embedding = self._compute_embedding(current_anchor)
        
        # Calculate similarities
        similarities = []
        for anchor_id, anchor in self.anchor_memory.items():
            if anchor.embedding is not None:
                sim = self._cosine_similarity(query_embedding, anchor.embedding)
                similarities.append((anchor_id, sim, anchor))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k action chunks
        results = []
        for anchor_id, sim, anchor in similarities[:k]:
            results.append({
                'anchor_id': anchor_id,
                'anchor_description': anchor.description,
                'similarity': sim,
                'action_chunk': anchor.action_chunk,
                'chunk_length': len(anchor.action_chunk)
            })
        
        return results
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Return statistics about memory contents."""
        return {
            'n_tasks': len(self.task_memory),
            'n_anchors': len(self.anchor_memory),
            'embedding_model': self.embedding_model,
            'embedding_dim': self._embedding_dim,
            'avg_anchors_per_task': (
                sum(len(bp.anchors) for bp in self.task_memory.values()) / 
                len(self.task_memory) if self.task_memory else 0
            )
        }

