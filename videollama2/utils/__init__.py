"""
VideoLLaMA2 utils package
"""
import sys
import os

# disable_torch_init 함수를 직접 정의 (utils.py의 상대 import 문제 회피)
def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    import torch
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

# halluedit도 export
from .halluedit import HalluEdit

__all__ = ['HalluEdit', 'disable_torch_init']

