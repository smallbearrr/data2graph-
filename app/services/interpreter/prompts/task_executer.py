"""Deprecated module path (misspelled). Use prompts.task_executor instead.

Kept so external scripts importing the old path keep working; will be removed
once no callers remain.
"""

from app.services.interpreter.prompts.task_executor import *  # noqa: F401,F403
from app.services.interpreter.prompts.task_executor import (  # noqa: F401
    ANALYSIS_PLANNING_SYSTEM_PROMPT,
    ANALYSIS_PLANNING_USER_PROMPT_TEMPLATE,
    INFO_GATHERING_SYSTEM_PROMPT,
    INFO_GATHERING_USER_PROMPT_TEMPLATE,
    TASK_TYPE_SYSTEM_PROMPT,
    TASK_TYPE_USER_PROMPT_TEMPLATE,
    TEXT_TASK_PROMPT_TEMPLATE,
)
