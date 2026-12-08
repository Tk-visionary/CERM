"""Versioned portable inference for the structured CERM engine."""
from ._portable.codec import read_state


def load_portable(path):
    """Load a data-only v1 artifact; return an inference-only estimator.

    The checksum is corruption detection, not authentication. Only use
    files from trusted sources; inference can allocate substantial memory.
    No pickle, dynamic class resolution or training is performed.
    """
    from ._portable.runtime import PortableRegressor, PortableClassifier
    state=read_state(path)
    try:
        if not isinstance(state,dict):
            raise ValueError("Expected model state object")
        cls=PortableRegressor if state["task"]=="regression" else PortableClassifier
        return cls(state)
    except (KeyError,IndexError,TypeError,ValueError,AttributeError,ArithmeticError,RecursionError) as exc:
        raise ValueError(f"Invalid portable model state: {exc}") from exc
