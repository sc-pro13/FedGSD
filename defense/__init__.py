"""
Defense module for Perception-Poisoning in Federated Object Detection
"""

from .Stage1 import CDGFDetector
from .Stage2 import Stage2Defender

__all__ = ['CDGFDetector', 'Stage2Defender']