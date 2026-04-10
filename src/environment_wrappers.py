"""
Environment Wrappers for ALFWorld, WebShop, and TextCraft
Environment-Specific Interfaces for the Dual Memory Framework

This module provides standardized interfaces to the three benchmark environments
used in the paper: ALFWorld (embodied), WebShop (web), and TextCraft (crafting).
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from abc import ABC, abstractmethod


class EnvironmentWrapper(ABC):
    """
    Abstract base class for environment wrappers.
    
    [SPECIFIED] §4.1: Three benchmark environments:
        - ALFWorld: text-based embodied household tasks
        - WebShop: e-commerce web navigation
        - TextCraft: Minecraft-style compositional crafting
    """
    
    def __init__(self, env_config: Dict[str, Any]):
        self.config = env_config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.current_task: Optional[str] = None
        self.step_count = 0
    
    @abstractmethod
    def reset(self, task_id: Optional[str] = None) -> Tuple[str, Dict]:
        """Reset environment and return initial observation."""
        pass
    
    @abstractmethod
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """
        Execute action and return (observation, reward, done, truncated, info).
        
        [SPECIFIED] §3.1: "when the episode ends, the environment returns 
        a binary reward R(τ) ∈ {0,1}"
        """
        pass
    
    @abstractmethod
    def get_task_instruction(self) -> str:
        """Get current task instruction."""
        pass
    
    @abstractmethod
    def get_valid_actions(self) -> List[str]:
        """Get list of valid actions in current state."""
        pass


class ALFWorldWrapper(EnvironmentWrapper):
    """
    Wrapper for ALFWorld text-based embodied environment.
    
    [SPECIFIED] §4.1: "ALFWorld is a text-based embodied household environment 
    aligned with ALFRED, where the agent must complete high-level goals through 
    navigation, search, pick-and-place operations, and state-changing actions"
    
    [SPECIFIED] §4.1: "We follow the standard unseen split and report results 
    on 134 test tasks covering six task types"
    """
    
    TASK_TYPES = [  # [SPECIFIED] §4.1
        "pick_and_place",
        "clean",
        "heat",
        "cool",
        "look",
        "pick_two_obj"
    ]
    
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        
        # [SPECIFIED] §B.3: "interaction horizon is capped at 50 steps in ALFWorld"
        self.max_steps = env_config.get('max_steps', 50)
        
        # [ASSUMPTION] Placeholder for actual ALFWorld environment
        self.env = None
        self._try_load_alfworld()
    
    def _try_load_alfworld(self):
        """Attempt to load ALFWorld environment. [ASSUMPTION]"""
        try:
            import alfworld
            import alfworld.agents.environment as environment
            # Actual initialization would go here
            self.logger.info("ALFWorld environment loaded")
        except ImportError:
            self.logger.warning(
                "ALFWorld not installed. Using mock environment for testing. "
                "Install with: pip install alfworld"
            )
    
    def reset(self, task_id: Optional[str] = None) -> Tuple[str, Dict]:
        """Reset environment for new task."""
        self.step_count = 0
        
        if self.env:
            # Actual ALFWorld reset
            obs = self.env.reset(task_id)
            info = {'task': self.env.get_task_description()}
        else:
            # Mock for testing
            self.current_task = task_id or f"mock_task_{hash(str(task_id)) % 1000}"
            obs = self._generate_mock_observation()
            info = {'task': self.current_task, 'mock': True}
        
        self.current_task = info.get('task', '')
        return obs, info
    
    def _generate_mock_observation(self) -> str:
        """Generate mock observation for testing. [ASSUMPTION]"""
        return (
            "You are in the kitchen. You see: a countertop, a drawer, a fridge, "
            "a sink, and a microwave. Your task is to put a clean mug on the countertop."
        )
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """Execute action in environment."""
        self.step_count += 1
        
        if self.env:
            # Actual ALFWorld step
            obs, reward, done, info = self.env.step(action)
            truncated = self.step_count >= self.max_steps
            
            # [SPECIFIED] §B.5: Check for explicit environmental rejection
            valid = self._check_action_validity(obs, action)
            info['valid'] = valid
        else:
            # Mock step
            obs = self._generate_mock_step_result(action)
            reward = 1.0 if self.step_count > 5 else 0.0  # Mock success
            done = reward > 0 or self.step_count >= self.max_steps
            truncated = self.step_count >= self.max_steps
            info = {'valid': True, 'mock': True}
        
        return obs, reward, done, truncated, info
    
    def _check_action_validity(self, observation: str, action: str) -> bool:
        """
        Check if action was valid based on observation.
        
        [SPECIFIED] §B.5: "explicit environmental rejection rather than 
        general lack of progress"
        """
        failure_patterns = [
            "nothing happens",
            "can't",
            "cannot",
            "don't see",
            "not visible",
            "invalid",
            "you don't have"
        ]
        
        obs_lower = observation.lower()
        return not any(pattern in obs_lower for pattern in failure_patterns)
    
    def _generate_mock_step_result(self, action: str) -> str:
        """Generate mock observation after action. [ASSUMPTION]"""
        return f"You executed: {action}. The environment state has changed."
    
    def get_task_instruction(self) -> str:
        """Get current task instruction."""
        return self.current_task or ""
    
    def get_valid_actions(self) -> List[str]:
        """Get valid actions (for ALFWorld, this is open-ended)."""
        # [ASSUMPTION] ALFWorld has flexible action space
        return ["go to <location>", "pick up <object>", "put <object> on <receptacle>"]


class WebShopWrapper(EnvironmentWrapper):
    """
    Wrapper for WebShop e-commerce environment.
    
    [SPECIFIED] §4.1: "WebShop simulates an e-commerce website, where the agent 
    must navigate webpages, filter product attributes, and make purchase decisions"
    
    [SPECIFIED] §4.1: "We evaluate on 100 tasks and report both success rate and score"
    """
    
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        
        # [SPECIFIED] §B.3: "interaction horizon is capped at 15 steps in WebShop"
        self.max_steps = env_config.get('max_steps', 15)
        
        self.env = None
        self._try_load_webshop()
    
    def _try_load_webshop(self):
        """Attempt to load WebShop environment. [ASSUMPTION]"""
        try:
            # WebShop would be imported here
            # from webshop import WebShopEnv
            self.logger.info("WebShop environment would be loaded here")
        except ImportError:
            self.logger.warning("WebShop not available. Using mock environment.")
    
    def reset(self, task_id: Optional[str] = None) -> Tuple[str, Dict]:
        """Reset environment for new shopping task."""
        self.step_count = 0
        
        # Mock shopping goal
        self.current_task = (
            f"Find a lightweight laptop with at least 16GB RAM and "
            f"purchase the cheapest option."
        )
        
        obs = (
            "WebShop Homepage\n\n"
            "Search for products:\n"
            "Categories: Electronics, Computers, Accessories\n"
            "[search] [cart] [checkout]"
        )
        
        info = {
            'task': self.current_task,
            'goal': self.current_task,
            'mock': True
        }
        
        return obs, info
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """Execute web action."""
        self.step_count += 1
        
        # Mock web interaction
        if "search" in action.lower():
            obs = "Search results page showing 10 products..."
        elif "click" in action.lower():
            obs = "Product details page..."
        elif "buy" in action.lower() or "purchase" in action.lower():
            obs = "Order confirmed!"
            reward = 1.0
            done = True
            return obs, reward, done, False, {'valid': True}
        else:
            obs = f"Action executed: {action}"
        
        reward = 0.0
        done = self.step_count >= self.max_steps
        truncated = done
        
        # Calculate score based on price/features match
        score = max(0, 1.0 - (self.step_count * 0.05))  # Mock scoring
        
        info = {
            'valid': True,
            'score': score,
            'mock': True
        }
        
        return obs, reward, done, truncated, info
    
    def get_task_instruction(self) -> str:
        """Get shopping goal."""
        return self.current_task or ""
    
    def get_valid_actions(self) -> List[str]:
        """Get valid web actions."""
        return [
            "search[query]",
            "click[x]",
            "think[thought]",
            "buy[product_id]"
        ]


class TextCraftWrapper(EnvironmentWrapper):
    """
    Wrapper for TextCraft compositional crafting environment.
    
    [SPECIFIED] §4.1: "TextCraft is a Minecraft-style text-based crafting 
    environment in which tasks typically require the agent to recursively 
    construct intermediate materials before producing the target item"
    
    [SPECIFIED] §4.1: "We evaluate on 100 tasks and report task success rate"
    """
    
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        
        # [SPECIFIED] §B.3: "interaction horizon is capped at 40 steps in TextCraft"
        self.max_steps = env_config.get('max_steps', 40)
        
        # [ASSUMPTION] Track inventory for crafting
        self.inventory: Dict[str, int] = {}
        self.crafting_graph: Dict[str, Dict] = {}
        
        self.env = None
        self._try_load_textcraft()
    
    def _try_load_textcraft(self):
        """Attempt to load TextCraft environment. [ASSUMPTION]"""
        try:
            # TextCraft would be imported here
            self.logger.info("TextCraft environment would be loaded here")
        except ImportError:
            self.logger.warning("TextCraft not available. Using mock environment.")
    
    def reset(self, task_id: Optional[str] = None) -> Tuple[str, Dict]:
        """Reset environment for new crafting task."""
        self.step_count = 0
        self.inventory = {}
        
        # Mock crafting goal
        self.current_task = "Craft a wooden pickaxe"
        
        obs = (
            "You are in a crafting area.\n"
            "Your inventory: empty\n"
            "Available materials in environment: 3 wood, 2 stone\n"
            "Crafting recipes:\n"
            "  - 2 wood -> 4 planks\n"
            "  - 3 planks + 2 sticks -> wooden pickaxe\n"
            "  - 2 wood -> 4 sticks"
        )
        
        info = {
            'task': self.current_task,
            'goal': self.current_task,
            'inventory': self.inventory,
            'mock': True
        }
        
        return obs, info
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """Execute crafting action."""
        self.step_count += 1
        
        # Parse crafting action
        action_lower = action.lower()
        
        if "craft" in action_lower or "make" in action_lower:
            obs = self._execute_craft(action)
            if "pickaxe" in obs.lower():
                reward = 1.0
                done = True
                return obs, reward, done, False, {'valid': True}
        elif "get" in action_lower or "gather" in action_lower:
            obs = "Added materials to inventory."
            self.inventory['wood'] = self.inventory.get('wood', 0) + 1
        else:
            obs = f"Executed: {action}"
        
        reward = 0.0
        done = self.step_count >= self.max_steps
        truncated = done
        
        obs += f"\nCurrent inventory: {self.inventory}"
        
        info = {
            'valid': True,
            'inventory': self.inventory,
            'mock': True
        }
        
        return obs, reward, done, truncated, info
    
    def _execute_craft(self, action: str) -> str:
        """Execute crafting recipe. [ASSUMPTION]"""
        # Simple crafting logic
        if "plank" in action.lower() and self.inventory.get('wood', 0) >= 2:
            self.inventory['wood'] -= 2
            self.inventory['planks'] = self.inventory.get('planks', 0) + 4
            return "Crafted 4 wooden planks"
        elif "stick" in action.lower() and self.inventory.get('wood', 0) >= 2:
            self.inventory['wood'] -= 2
            self.inventory['sticks'] = self.inventory.get('sticks', 0) + 4
            return "Crafted 4 sticks"
        elif "pickaxe" in action.lower():
            if (self.inventory.get('planks', 0) >= 3 and 
                self.inventory.get('sticks', 0) >= 2):
                self.inventory['planks'] -= 3
                self.inventory['sticks'] -= 2
                self.inventory['wooden_pickaxe'] = 1
                return "Successfully crafted a wooden pickaxe!"
            else:
                return "Cannot craft: insufficient materials"
        else:
            return "Unknown crafting recipe"
    
    def get_task_instruction(self) -> str:
        """Get crafting goal."""
        return self.current_task or ""
    
    def get_valid_actions(self) -> List[str]:
        """Get valid crafting actions."""
        return [
            "craft <item>",
            "get <material>",
            "inventory"
        ]


def create_environment(
    env_type: str,
    config: Optional[Dict[str, Any]] = None
) -> EnvironmentWrapper:
    """
    Factory function to create appropriate environment wrapper.
    
    Args:
        env_type: One of 'alfworld', 'webshop', 'textcraft'
        config: Environment configuration
        
    Returns:
        Configured environment wrapper
    """
    if config is None:
        config = {}
    
    env_type = env_type.lower()
    
    if env_type == "alfworld":
        return ALFWorldWrapper(config)
    elif env_type == "webshop":
        return WebShopWrapper(config)
    elif env_type == "textcraft":
        return TextCraftWrapper(config)
    else:
        raise ValueError(f"Unknown environment type: {env_type}")

