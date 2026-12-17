"""gpucheck: health-check NVIDIA GPUs."""

from __future__ import annotations


def version() -> str:
    """The installed gpucheck version, or "unknown" when it runs from files that were not installed."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as dist_version

    try:
        return dist_version("gpucheck-cli")
    except PackageNotFoundError:
        return "unknown"
