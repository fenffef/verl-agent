"""
Projection function for the ToolSafe environment.

ToolSafe is a single-step safety-judgment environment: the model outputs
free-form reasoning text ending with a risk rating.  No discrete action
mapping is required – the raw LLM output is passed through unchanged.
"""

from typing import List, Tuple
import numpy as np


def toolsafe_projection(text_actions: List[str]) -> Tuple[List[str], List[np.ndarray]]:
    """
    Identity projection: pass the model's text output directly to the env.

    Args:
        text_actions: list of model-generated strings (one per sub-env).

    Returns:
        actions: same list of strings unchanged.
        valids:  list of np.ndarray([True]) – every output is considered valid
                 because the env extracts the rating itself and handles
                 missing/invalid ratings by assigning reward 0.
    """
    valids = [np.array(True) for _ in text_actions]
    return text_actions, valids
