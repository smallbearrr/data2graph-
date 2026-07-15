"""Environment variable reading utilities."""

from typing import Optional


def read_env_raw(name: str) -> Optional[str]:
    """Read raw environment variable value.
    
    Args:
        name: Environment variable name.
        
    Returns:
        The value if set, None otherwise.
    """
    import os
    raw = os.getenv(name)
    return raw


def read_bool_env(name: str, default: bool = False) -> bool:
    """Read boolean environment variable.
    
    Args:
        name: Environment variable name.
        default: Default value if not set.
        
    Returns:
        Parsed boolean value.
    """
    raw = read_env_raw(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "y"}


def read_int_env(name: str, default: int) -> int:
    """Read integer environment variable.
    
    Args:
        name: Environment variable name.
        default: Default value if not set or invalid.
        
    Returns:
        Parsed integer value or default.
    """
    raw = read_env_raw(name)
    if raw is None:
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def read_float_env(name: str, default: float) -> float:
    """Read float environment variable.
    
    Args:
        name: Environment variable name.
        default: Default value if not set or invalid.
        
    Returns:
        Parsed float value or default.
    """
    raw = read_env_raw(name)
    if raw is None:
        return default
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


def read_fraction_env(name: str, default: float) -> float:
    """Read fraction environment variable (0.0-1.0 range).
    
    Args:
        name: Environment variable name.
        default: Default value if not set or invalid.
        
    Returns:
        Parsed fraction value clamped to [0.0, 1.0] or default.
    """
    raw = read_env_raw(name)
    if raw is None:
        return default
    try:
        value = float(str(raw).strip())
        return max(0.0, min(1.0, value))
    except (TypeError, ValueError):
        return default


def read_tristate_bool_env(name: str, *, default: bool) -> bool:
    """Read a boolean env var where unrecognized values fall back to default.

    Unlike read_bool_env (anything not truthy is False), this treats only an
    explicit falsy token as False and returns the default for garbage input.
    """
    raw = str(read_env_raw(name) or "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def read_positive_int_env(name: str, default: Optional[int] = None) -> Optional[int]:
    """Read positive integer environment variable.
    
    Args:
        name: Environment variable name.
        default: Default value if not set or invalid.
        
    Returns:
        Positive integer value or default.
    """
    raw = read_env_raw(name)
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default
