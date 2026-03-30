import yaml
import os
from legged_gym import LEGGED_GYM_ROOT_DIR


def load_env_cfg(config_name: str = "t1_visual_mimic.yaml"):
    """
    Parses the YAML file and instantiates the Environment and Training configs.
    """
    # 1. Construct the absolute path
    # Removes double slashes and handles OS specifics
    yaml_path = os.path.join(LEGGED_GYM_ROOT_DIR, "config", config_name)
    
    # 2. Read and Parse the YAML
    with open(yaml_path, 'r') as f:
        content = f.read()
        
    # Dynamic String Replacement:
    # Swaps "{LEGGED_GYM_ROOT_DIR}" in the YAML text with the actual python path string
    content = content.replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    
    # Convert to Python Dictionary
    full_config = yaml.safe_load(content)
    
    return full_config

def verify_config(cfg):
    from termcolor import cprint
    
    # List the exact variables you want to verify
    vars_to_check = [
        # --- Standard Environment Dimensions ---
        ("Num Envs", cfg.env.num_envs),
        ("Num Observations (Student)", cfg.env.num_observations),
        ("Num Privileged Obs (Teacher)", cfg.env.num_privileged_obs),
        ("Num Actions (Delta/HL)", cfg.env.num_actions),
        
        # --- Robot & Box Specifics ---
        ("Low Level Actions (DOF)", cfg.env.low_level_num_actions),
        ("n_box_obs", cfg.env.n_box_obs),
        ("n_proprio", cfg.env.n_proprio),
        ("n_obs_single:", cfg.env.n_obs_single),
        ("n_mimic_obs:", cfg.env.n_mimic_obs),

        # --- Privileged & Latent Breakdown ---
        ("Priv Latent Dim", cfg.env.n_priv_latent),
        ("Priv Info Dim", cfg.env.n_priv_info),
        
        # --- Visual & Temporal Settings ---
        ("History Length", cfg.env.history_len),
        ("Use Visual Obs", cfg.env.use_visual_obs),
        ("Visual Obs Dim", cfg.env.n_visual_obs),
        
        # --- Derived Logic Checks ---
        ("Total History Frames", cfg.env.history_len + 1),
    ]

    cprint("\n>>> CONFIG VERIFICATION <<<", "magenta", attrs=["bold"])
    for label, value in vars_to_check:
        # Use cyan for the label and white for the value
        print(f"{label:25} : {value}")
    cprint(">>> END OF VERIFICATION <<<\n", "magenta")

def get_config_dict(obj):
    """Recursively converts class instances or classes into dictionaries."""
    res = {}
    # Use __dict__ for instances or dir() for classes
    source = obj.__dict__ if hasattr(obj, '__dict__') and not isinstance(obj, type) else dir(obj)
    
    for key in (source if isinstance(source, list) else source.keys()):
        if key.startswith('__') or key == 'post_init':
            continue
        
        value = getattr(obj, key)
        
        # If it's a nested class or a nested class instance
        if isinstance(value, type) or (hasattr(value, '__dict__') and not isinstance(value, (list, dict, str, int, float))):
            res[key] = get_config_dict(value)
        else:
            res[key] = value
    return res

def save_config_to_yaml(config_instance,folder_name: str,file_name: str):
    # 2. Convert to dictionary
    config_data = get_config_dict(config_instance)
    
    # 3. Setup Directory and Filename
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    
    file_path = os.path.join(folder_name, file_name)
    
    # 4. Save and Print
    with open(file_path, 'w') as f:
        yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)
    
    print(f"Successfully saved configuration to: {file_path}")