import os
from hydra import compose, initialize_config_dir, initialize
from omegaconf import OmegaConf

from typing import Union
from termcolor import cprint

def get_hydra_config(config_name: str, config_path: Union[str,None] = None):
    """
    Initializes the config using Hydra's composition API.
    config_name: The name of the leaf YAML (without .yaml extension)
    """
    # 1. Initialize the Hydra context 
    # (caller_stack_depth=1 allows this to work inside a function)
    if config_path is None:
        config_path = "../../config"
    with initialize(version_base=None, config_path=config_path):
        cprint(f"[HYDRA]: Loading yaml configuration with name: {config_name} from config path: {config_path}","light_cyan")
        
        # 2. Compose the config
        # This processes the 'defaults' list and merges the files
        # 2. Compose the config (This returns a DictConfig object)
        cfg = compose(config_name=config_name)
        # 3. CRITICAL: Resolve interpolations (e.g., ${env.num_envs}) 
        # and convert to a container if you want absolute type consistency.
        # But to keep dot-access, we wrap it back in a Dot-accessible object.
        resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
        
        # We return it as an OmegaConf object again, but now it is "clean"
        # and dictionaries inside it are standard Python dicts.
        return resolved_cfg

class ConfigRegistry:
    def __init__(self):
        self._registry = {}

    def register(self, robot, role, config_name, env_cls, train_cls):
        """Maps a robot and role to a specific config file and classes."""
        self._registry[(robot, role)] = {
            "config_name": config_name,
            "env_cls": env_cls,
            "train_cls": train_cls
        }

    def get_config_and_classes(self, robot, role, config_dir):
        key = (robot, role)
        if key not in self._registry:
            raise ValueError(f"No config registered for Robot: {robot}, Role: {role}")

        reg = self._registry[key]
        
        # Initialize Hydra for this specific directory
        with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base=None):
            cfg = compose(config_name=reg["config_name"])
            full_config = OmegaConf.to_container(cfg, resolve=True)
            
        return full_config, reg["env_cls"], reg["train_cls"]

# Global instance
config_registry = ConfigRegistry()