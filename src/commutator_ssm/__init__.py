"""
commutator_ssm: Bulk-Edge Orthogonal State-Space Models with Lie-Commutator Gating.

Modules:
  - reference_numpy: Hardware-accurate (FP64 / simulated BF16) reference kernels & analytical Lie adjoints.
  - pytorch_module:  Drop-in PyTorch nn.Module blocks & 8M / 125M / 350M Hybrid Language Models.
  - triton_scan:     Fused C=64 chunked associative SO(8) scan + 302 B/tok boundary checkpointing in Triton.
  - baselines:       Matched-parameter Mamba-2 (diagonal), Gated DeltaNet (ICLR 2025), & DeltaProduct (NeurIPS 2025).
  - tasks:           Interleaved noisy S5/A5/Dyck/Modulo OOD benchmarks & FineWeb-Edu / WikiText streaming loaders.
"""
__version__ = "0.1.0"
