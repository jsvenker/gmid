"""Shared by the example scripts: the technology, ngspice runs and the report."""

from . import spice, tech
from .report import Report, eng, figure, load

__all__ = ["Report", "eng", "figure", "load", "spice", "tech"]
