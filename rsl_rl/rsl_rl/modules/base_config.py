# base_config.py

class Field:
    def __init__(self, expected_type, default=None, required=False):
        self.expected_type = expected_type
        self.default = default
        self.required = required
        
class BaseSchematicConfig:
    SCHEMA = {}
    # List of PyTorch internal names that we must NEVER overwrite via setattr
    FORBIDDEN_KEYS = {"training", "metadata", "buffers", "modules", "parameters"}

    def __init__(self, **kwargs):
        errors = []  # List to collect all issues
        
        # 1. Catch typos (Strict Mode) - Check all at once
        extra = set(kwargs.keys()) - set(self.SCHEMA.keys())
        if extra:
            errors.append(f"Invalid parameters (not in schema): {extra}")

        print(f"\n--- Initializing {self.__class__.__name__} ---")
        
        # 2. Validate and Set attributes
        for key, field in self.SCHEMA.items():
            value = kwargs.get(key, field.default)

            # Check if required
            if value is None and field.required:
                errors.append(f"MISSING: Parameter '{key}' is required.")
                continue # Skip type check if it's missing

            # Validate Type
            if value is not None and not isinstance(value, field.expected_type):
                errors.append(
                    f"TYPE ERROR: '{key}' expected {field.expected_type}, "
                    f"got {type(value).__name__}"
                )

            is_property = isinstance(getattr(type(self), key, None), property)
            if key in self.FORBIDDEN_KEYS or is_property:
                # Instead of setattr on the object, we store it in a dedicated dict 
                # to avoid the AttributeError while keeping the data accessible.
                if not hasattr(self, '_config_data'):
                    self._config_data = {}
                self._config_data[key] = value
                
                source = "[PROT]" # Protected attribute
                print(f"{source} {key}: {value} (Stored in _config_data)")
            else:
                # Safe to set directly
                setattr(self, key, value)
                source = "[USER]" if key in kwargs else "[DFLT]"
                print(f"{source} {key}: {value}")

        # 3. Final Check: If we found any errors, raise them all now
        if errors:
            print("\n--- INITIALIZATION FAILED ---")
            # Join all errors with newlines for a clear report
            report = "\n".join(errors)
            raise ValueError(f"Configuration Errors:\n{report}")
            
        print("--- Initialization Complete ---\n")