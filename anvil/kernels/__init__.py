"""
Fused kernels.

Every operation here has two implementations behind one `Function`:
  - a CUDA kernel, compiled at first use with NVRTC (through CuPy) and cached;
  - a NumPy twin, which is both the CPU implementation and the reference the
    tests compare the kernel against.

The kernels read fp16 or fp32 and always compute in fp32 (statistics such as
means, variances, maxima and sums of exponentials are accumulated in fp32
registers), which is what makes fp16 training numerically safe without
materialising fp32 copies of the activations.
"""
