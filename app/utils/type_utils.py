"""Type conversion and validation utilities."""

from typing import Any, Optional


def coerce_int(value: Any) -> Optional[int]:
    """Coerce value to integer.
    
    Args:
        value: Input value.
        
    Returns:
        Integer value or None if conversion fails.
    """
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def to_float(value: Any, default: float = 0.0) -> float:
    """Convert value to float with fallback default.
    
    Args:
        value: Input value.
        default: Default value if conversion fails.
        
    Returns:
        Float value or default.
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def coerce_bool(value: Any, default: bool = False) -> bool:
    """Coerce value to boolean.
    
    Args:
        value: Input value.
        default: Default value if conversion fails.
        
    Returns:
        Boolean value or default.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return default


def is_numeric(value: Any) -> bool:
    """Check if value is numeric.
    
    Args:
        value: Input value.
        
    Returns:
        True if value can be converted to float.
    """
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def safe_dict_get(d: Any, key: str, default: Any = None) -> Any:
    """Safely get value from dictionary.
    
    Args:
        d: Input dictionary.
        key: Dictionary key.
        default: Default value if key not found or d is not dict.
        
    Returns:
        Value or default.
    """
    if not isinstance(d, dict):
        return default
    return d.get(key, default)
