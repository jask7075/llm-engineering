"""posenc — rediscovering sinusoidal positional encoding from first principles.

Each module is one phase of the build. Run a phase directly, e.g.:

    python src/posenc/_00_attention_is_orderless.py

or, after `pip install -e .`:

    python -m posenc._00_attention_is_orderless
"""

__version__ = "0.1.0"

# Phase 0 helpers are imported so tests can grab them without poking at paths.
from ._00_attention_is_orderless import attention, softmax, permutation_matrix

__all__ = ["attention", "softmax", "permutation_matrix", "__version__"]
