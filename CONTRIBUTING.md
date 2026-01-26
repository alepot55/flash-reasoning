# Contributing to Flash-Reasoning

Thank you for your interest in contributing to Flash-Reasoning.

## Development Setup

```bash
# Clone the repository
git clone https://github.com/flash-reasoning/flash-reasoning.git
cd flash-reasoning

# Install with development dependencies
uv sync --all-extras

# Verify installation
uv run pytest tests/ -v
```

## Code Quality

### Testing

All changes must pass the existing test suite:

```bash
uv run pytest tests/ -v
```

For numerical correctness, tests validate against PyTorch's `scaled_dot_product_attention` with `atol=1e-2` (FP16 tolerance).

### Benchmarks

When modifying kernels, run benchmarks to verify performance:

```bash
uv run python benchmarks/benchmark_throughput.py --batch-sizes 64 128 256
```

Report any performance regressions in your pull request.

## Kernel Development Guidelines

### Triton Best Practices

1. **Memory Coalescing**: Ensure contiguous memory access patterns. The innermost dimension should be accessed contiguously.

2. **Autotuning**: Add appropriate `num_warps` and `num_stages` configurations:
   ```python
   @triton.autotune(
       configs=[
           triton.Config({}, num_warps=4, num_stages=3),
           triton.Config({}, num_warps=8, num_stages=2),
       ],
       key=["BLOCK_SIZE", "HEAD_DIM"],
   )
   ```

3. **Numerical Stability**: Use online softmax for attention to avoid overflow/underflow.

4. **GQA Optimization**: When possible, fuse operations across the GQA group to reduce memory traffic.

### Documentation

Document all kernel parameters with their shapes and semantics:

```python
def my_kernel(
    Q,  # [batch, num_heads, head_dim]
    K,  # [seq_len, num_heads, head_dim]
    ...
):
    """
    Detailed docstring explaining:
    - Algorithm used
    - Memory access pattern
    - Performance characteristics
    """
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make changes with tests
4. Run the test suite
5. Submit a pull request with a clear description

## Reporting Issues

When reporting bugs, include:

- GPU model and CUDA version
- PyTorch and Triton versions
- Minimal reproduction script
- Error traceback

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
