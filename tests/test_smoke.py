"""Smoke tests for the leafcheck package."""

import leafcheck


def test_import_leafcheck() -> None:
    """Verify that the leafcheck package can be imported."""
    assert leafcheck.__name__ == "leafcheck"
