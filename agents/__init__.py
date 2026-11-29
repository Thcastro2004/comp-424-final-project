"""The built-in agents. Importing this package registers all of them."""
from . import random_agent, greedy_agent, human_agent, student_agent  # noqa: F401
# Baselines: the previous student agent (v1) and two weakened versions of the current search.
from . import v1_agent, shallow_agent, sloppy_agent  # noqa: F401
# Trained candidates (exported from training/ with their weights, patterns and network embedded).
# They still use the search from before the repetition / extension / trap changes.
from . import spsa1_agent, spsa2_agent, nn_spsa_agent, grad_agent, nn_grad_agent  # noqa: F401
