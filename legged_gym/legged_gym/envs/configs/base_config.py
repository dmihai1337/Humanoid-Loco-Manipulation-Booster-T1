# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import inspect
from termcolor import cprint

class BaseConfig:
    # The sentinel value for required fields
    MISSING = "___REQUIRED_PARAMETER_MISSING___"

    def __init__(self, **kwargs) -> None:
        self.init_member_classes(self)
        cprint("-" * 50)
        cprint(f"--- Initializing {self.__class__.__name__} ---\n","light_cyan", attrs=["bold"])
        overwritten_keys = set()
        if kwargs:
            cprint(f"[CONFIG][OVERRIDE] BEGINNING CONFIG OVERRIDE FROM YAML FOR CLASS {self.__class__.__name__}!", "light_cyan", attrs=["bold"])
            overwritten_keys = self._validate_and_update(self, kwargs)
            self._check_for_missing_values()
        else:
            cprint(f"[CONFIG][SKIP] SKIPPING CONFIG OVERRIDE FROM YAML FOR CLASS {self.__class__.__name__}!", "light_cyan", attrs=["bold"])

        cprint("[CONFIG][DEFAULT] THE FOLLOWING VALUES ARE USING SYSTEM DEFAULTS:", "light_cyan", attrs=["bold"])

        # 2. Print everything else
        self._print_default_values(self, overwritten_keys)
            
        cprint(f"[CONFIG] --- {self.__class__.__name__} Initialized ---\n","light_cyan", attrs=["bold"])
        cprint("-" * 50)
        self.post_init()

    def _validate_and_update(self, obj, kwargs, path=""):
        """
        Recursively updates the config structure and prints the full nested path.
        """
        if path != "":
            cprint(f"[CONFIG][OVERRIDE] OVERRIDING {self.__class__.__name__}.{path}!", "light_cyan")
        updated_paths = set()
        for key, value in kwargs.items():
            # Construct the full breadcrumb path (e.g., "env.control.stiffness")
            full_path = f"{path}.{key}" if path else key
            # 1. Direct Match: Check if the key exists in the current object
            if hasattr(obj, key):
                target_attr = getattr(obj, key)
                
                # Check if the existing attribute is one of our nested Config Objects
                # (We identify them by having __dict__ but not being a Class definition)
                is_config_obj = hasattr(target_attr, '__dict__') and not inspect.isclass(target_attr)
                
                # If we are passing a dict into a Config Object, we RECURSE and pass the path
                if isinstance(value, dict) and is_config_obj:
                    # Collect paths from sub-objects
                    updated_paths.update(self._validate_and_update(target_attr, value, path=full_path))
                    continue
                
                # Get the original value before updating
                original_value = getattr(obj, key)
                
                # Otherwise, it's a primitive value (int, float, etc.), so we set it directly
                setattr(obj, key, value)
                updated_paths.add(full_path)

                # Comparison Logic for Colorized Output
                if original_value == value:
                    # Value was in the override, but matches the existing default
                    cprint(f"[CONFIG][UNCHANGED] {full_path:<30} remains: {value}", "green")
                else:
                    # Value has actually changed
                    cprint(f"[CONFIG][OVERRIDE]  {full_path:<30} {original_value} -> {value}", "yellow", attrs=['bold'])

            # 2. Deep Search: If key not found, try to find it in nested objects (Flattened Support)
            else:
                target_obj = self._find_target_config_obj(obj, key)
                if target_obj is not None:
                    # We don't pass the path here because find_target jumps directly,
                    # but _validate_and_update will re-resolve the path once it hits a match.
                    updated_paths.update(self._validate_and_update(target_obj, {key: value}, path=path))
                else:
                    # Key truly doesn't exist
                    cprint(f"[CONFIG][OVERRIDE] WARNING: '{full_path}' not found in config structure.", "yellow")
        return updated_paths

    def _print_default_values(self, obj, updated_paths, path=""):
        """
        Walks the config object and prints attributes that were NOT modified.
        """
        # Get all attributes that don't start with underscore
        attrs = [a for a in dir(obj) if not a.startswith('_')]
        
        for attr in attrs:
            val = getattr(obj, attr)
            full_path = f"{path}.{attr}" if path else attr
            
            # If it's a nested config object, recurse
            is_config_obj = hasattr(val, '__dict__') and not inspect.isclass(val)
            
            if is_config_obj:
                self._print_default_values(val, updated_paths, path=full_path)
            else:
                # If this path wasn't in our 'updated' set, it's a default!
                if full_path not in updated_paths and not callable(val):
                    cprint(f"[CONFIG][DEFAULT]  {full_path:<35} : {val}", "blue")

    def _find_target_config_obj(self, obj, key):
        """Recursively searches for which nested object contains 'key'."""
        if key in dir(obj):
            return obj
        
        for attr_name in dir(obj):
            if attr_name.startswith("__"): continue
            
            attr_val = getattr(obj, attr_name)
            if hasattr(attr_val, '__dict__') and not inspect.isclass(attr_val):
                found = self._find_target_config_obj(attr_val, key)
                if found:
                    return found
        return None

    def _check_for_missing_values(self):
        missing_keys = []

        def recurse(obj, parent_key=""):
            for key in dir(obj):
                if key.startswith("__") or key == "MISSING": continue
                
                val = getattr(obj, key)
                current_path = f"{parent_key}.{key}" if parent_key else key

                if val == self.MISSING:
                    missing_keys.append(current_path)
                
                # Recurse if it is a nested config object
                elif hasattr(val, '__dict__') and not inspect.isclass(val):
                    recurse(val, current_path)

        recurse(self)

        if missing_keys:
            cprint("\n--- CONFIGURATION INCOMPLETE ---", "red", attrs=["bold"])
            raise ValueError(
                f"The following parameters are REQUIRED but were not found in the config file:\n" 
                + "\n".join([f" - {k}" for k in missing_keys])
            )

    @staticmethod
    def init_member_classes(obj):
        # iterate over all attributes names
        for key in dir(obj):
            # disregard builtin attributes
            # if key.startswith("__"):
            if key=="__class__":
                continue
            # get the corresponding attribute object
            var =  getattr(obj, key)
            # check if it the attribute is a class
            if inspect.isclass(var):
                # instantate the class
                i_var = var()
                # set the attribute to the instance instead of the type
                setattr(obj, key, i_var)
                # recursively init members of the attribute
                BaseConfig.init_member_classes(i_var)

    def post_init(self):
        """Placeholder for derived math logic."""
        pass