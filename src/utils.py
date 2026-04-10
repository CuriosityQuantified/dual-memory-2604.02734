"""
Utility Functions for Dual Memory Framework
Helper utilities for logging, configuration, and common operations.
"""

import logging
import json
import yaml
from typing import Dict, Any, Optional, List
from pathlib import Path
from datetime import datetime
import hashlib


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> logging.Logger:
    """Setup logging configuration."""
    logger = logging.getLogger("dual_memory")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """Save configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def save_results(
    results: Dict[str, Any],
    output_path: str,
    format: str = "json"
) -> None:
    """Save experiment results to file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    if format == "json":
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    elif format == "yaml":
        with open(output_path, 'w') as f:
            yaml.dump(results, f, default_flow_style=False)
    else:
        raise ValueError(f"Unsupported format: {format}")


class LLMClient:
    """
    Wrapper for LLM API calls.
    
    [SPECIFIED] §B.2: "backbone model gpt-4o-2024-11-20, temperature set to 0"
    """
    
    def __init__(
        self,
        model: str = "gpt-4o-2024-11-20",  # [SPECIFIED] §B.2
        temperature: float = 0.0,  # [SPECIFIED] §B.2
        api_key: Optional[str] = None
    ):
        self.model = model
        self.temperature = temperature
        self.api_key = api_key
        
        # [ASSUMPTION] Try to initialize actual OpenAI client if available
        self._client = None
        self._try_initialize_client()
    
    def _try_initialize_client(self):
        """Try to initialize OpenAI client. [ASSUMPTION]"""
        try:
            import openai
            if self.api_key:
                self._client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            pass
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: int = 1000
    ) -> str:
        """
        Generate text from LLM.
        
        [SPECIFIED] §B.2: "temperature set to 0"
        """
        if temperature is None:
            temperature = self.temperature
        
        if self._client:
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"LLM API error: {e}")
                return self._mock_generate(prompt)
        else:
            return self._mock_generate(prompt)
    
    def _mock_generate(self, prompt: str) -> str:
        """Generate mock response for testing. [ASSUMPTION]"""
        # Simple heuristic responses based on prompt content
        prompt_lower = prompt.lower()
        
        if "blueprint" in prompt_lower:
            return """ANCHOR 1: Navigate to target location
ANCHOR 2: Acquire necessary objects
ANCHOR 3: Process objects as required
ANCHOR 4: Place objects in target location"""
        
        elif "actor" in prompt_lower or "action" in prompt_lower:
            return "go to kitchen"
        
        elif "monitor" in prompt_lower or "complete" in prompt_lower:
            return "INCOMPLETE"
        
        elif "inductor" in prompt_lower or "verification" in prompt_lower:
            return """def verify_action(observation, scene_graph, action):
    # Check if object exists in scene
    if 'pick' in action.lower():
        target = action.split()[-1] if len(action.split()) > 1 else ""
        if target and target not in str(scene_graph.get('entities', [])):
            return False, f"Cannot pick {target}: not visible", "Look around to find it"
    return True, "OK", None"""
        
        else:
            return "Mock LLM response for: " + prompt[:50]


def calculate_metrics(
    episodes: List[Dict[str, Any]]
) -> Dict[str, float]:
    """
    Calculate evaluation metrics from episode results.
    
    [SPECIFIED] §4.2, §4.3: Three metrics:
        - Success Rate (SR)
        - Invalid Action Rate (IAR)
        - Average Trajectory Length (ATL)
    """
    if not episodes:
        return {}
    
    n_episodes = len(episodes)
    n_success = sum(1 for ep in episodes if ep.get('success', False))
    
    # Success Rate
    success_rate = n_success / n_episodes if n_episodes > 0 else 0.0
    
    # Average Trajectory Length
    total_steps = sum(ep.get('n_steps', 0) for ep in episodes)
    avg_length = total_steps / n_episodes if n_episodes > 0 else 0.0
    
    # Invalid Action Rate [SPECIFIED] §4.3
    total_actions = sum(ep.get('n_steps', 0) for ep in episodes)
    invalid_actions = sum(
        len([s for s in ep.get('step_history', []) if not s.get('valid', True)])
        for ep in episodes
    )
    invalid_rate = invalid_actions / total_actions if total_actions > 0 else 0.0
    
    return {
        'success_rate': success_rate,
        'avg_trajectory_length': avg_length,
        'invalid_action_rate': invalid_rate,
        'n_episodes': n_episodes,
        'n_success': n_success,
        'total_steps': total_steps,
        'invalid_actions': invalid_actions
    }


def format_episode_summary(episode: Dict[str, Any]) -> str:
    """Format episode results for display."""
    lines = [
        f"Task: {episode.get('task', 'Unknown')[:60]}...",
        f"Success: {episode.get('success', False)}",
        f"Steps: {episode.get('n_steps', 0)}",
        f"Blueprint anchors: {episode.get('total_anchors', 0)}",
        f"Final anchor: {episode.get('final_anchor_idx', 0)}"
    ]
    return "\n".join(lines)


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generate_id(text: str) -> str:
    """Generate short hash ID from text."""
    return hashlib.md5(text.encode()).hexdigest()[:8]


def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text to max length with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def merge_dicts(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


class MetricsLogger:
    """Logger for tracking metrics across experiments."""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.metrics_history: List[Dict] = []
    
    def log_episode(self, episode: Dict[str, Any]) -> None:
        """Log single episode results."""
        self.metrics_history.append({
            'timestamp': get_timestamp(),
            'task': episode.get('task', 'unknown'),
            'success': episode.get('success', False),
            'n_steps': episode.get('n_steps', 0),
            'total_anchors': episode.get('total_anchors', 0)
        })
    
    def save_metrics(self, filename: Optional[str] = None) -> None:
        """Save metrics to file."""
        if filename is None:
            filename = f"metrics_{get_timestamp()}.json"
        
        output_path = self.log_dir / filename
        save_results(self.metrics_history, str(output_path))

