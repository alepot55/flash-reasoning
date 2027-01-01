"""Flash-Reasoning: Tree-Aware KV-Cache Attention for System-2 Reasoning LLMs.

This library provides high-performance GPU kernels for reasoning models that
generate dense decision trees (e.g., DeepSeek-R1, Tree-of-Thought). Standard
inference engines treat sequences linearly, causing O(n) memory redundancy
when branches share common prefixes.

Flash-Reasoning implements:
1. Physical Block Manager: Radix-tree based KV-cache with shared prefix blocks.
2. Tree-Attention Kernel: Triton kernel that loads shared blocks once into SRAM.
"""

from flash_reasoning.core.memory import PhysicalKVAllocator
from flash_reasoning.core.plan import Tiling, TreePlan, plan_tree
from flash_reasoning.ops.attention import tree_attention

__version__ = "0.2.0"
__all__ = ["PhysicalKVAllocator", "Tiling", "TreePlan", "plan_tree", "tree_attention", "__version__"]
