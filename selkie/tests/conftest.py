"""Read-only inputs shared by the offline simulation matrices."""
from functools import cache

import pytest


@pytest.fixture(scope="session")
def reference_model():
    """Build each frozen default ModelSpec once per worker."""
    from selkie import build_model_spec

    return cache(build_model_spec)
