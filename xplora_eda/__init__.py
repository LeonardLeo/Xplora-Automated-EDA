"""Xplora's standalone exploratory data analysis component."""
from .core import Report, analyse
from .streaming import inspect_csv

__all__ = ["Report", "analyse", "inspect_csv"]
