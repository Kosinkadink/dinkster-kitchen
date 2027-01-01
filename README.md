# Dinkster Kitchen

Dinkster Kitchen is Dinkster's PyTorch kernel library. It selects an implementation
of weight quantization, matrix products, attention and rotary embeddings for the
input tensors and available hardware. Import it as `dinkster_kitchen`.

**To install or update Dinkster, start with [Dinkster](https://github.com/Kosinkadink/Dinkster).**
Check `release-manifest.json` on [your release](https://github.com/Kosinkadink/Dinkster/releases)
for the packages selected for your device. For example, [Dinkster 0.0.27](https://github.com/Kosinkadink/Dinkster/releases/tag/v0.0.27)
and [this main snapshot](https://github.com/Kosinkadink/Dinkster/blob/acd949ac4a1116f54cdc6668472c8c112e9da8c8/pyproject.toml)
pin different builds of `comfy-kitchen`. Installing `dinkster-kitchen`
alongside it does not redirect `comfy_kitchen` imports.

## Try the Python package

Use a fresh Python 3.12 environment on Linux or Windows with an NVIDIA GPU
(Ada or newer for this FP8 example) and a CUDA 13.0-compatible driver.
Install CUDA PyTorch first, then run the example outside the checkout.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install numpy packaging dinkster-kitchen==0.2.35.post1
```

```python
import torch
import dinkster_kitchen as ck

assert torch.cuda.is_available()
x = torch.tensor([[1.0, -2.0], [0.5, 4.0]], device="cuda")
q = ck.quantize_per_tensor_fp8(x, torch.tensor(1.0, device=x.device))
assert q.is_cuda and q.dtype == torch.float8_e4m3fn
torch.testing.assert_close(q.float(), x)  # These values fit exactly in FP8.
print(q.device, q.dtype)
```

The example pins a tested [PyPI build](https://pypi.org/project/dinkster-kitchen/).
The [backend reference](https://github.com/Kosinkadink/dinkster-kitchen/blob/main/docs/backends.md)
describes the source tree, including the operation matrix, quantized tensors,
experimental AMD HIP support and Huawei Ascend. Check `ck.list_backends()`
for your installation.

## What Dinkster develops here

`dinkster_kitchen.allocation` lets each execution register internal kernel
allocations with its own memory manager. This repository also develops the
attention kernels and builds and tests Dinkster's CUDA wheels.

Open [issues](https://github.com/Kosinkadink/dinkster-kitchen/issues) and
pull requests here. Follow the [contribution guide](https://github.com/Kosinkadink/dinkster-kitchen/blob/main/CONTRIBUTING.md)
and test the backends you change.

The dispatch system, quantized tensor layouts and many kernels originated in
[Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) at Comfy Org.
Contributors include comfyanonymous, kijai, DELUXA, contentis, Alexis Rolland
and rattus.

## Wheels and source builds

```bash
# Optional cuBLAS dependency for NVFP4 on Blackwell
python -m pip install "dinkster-kitchen[cublas]"
```

### Package Variants

- **CUDA wheels**: Linux x86_64 and aarch64, Windows x64 and ARM64
- **Pure Python wheel**: No compiled CUDA or HIP extension. Eager uses PyTorch.

This checkout targets `cp312-abi3` for native wheels and `py3-none-any`
for pure Python. Both require Python 3.12+ when built from this tree.

### From Source

Install PyTorch first. Choose one of the following builds from the repository
root. With the CUDA toolkit installed, use a regular or editable installation:

```bash
pip install .

# Or, for development with test dependencies
pip install -e ".[dev]"
```

#### Build Options

These options require using `setup.py` directly (not `pip install`):

| Option | Command | Description | Default                                                                     |
|--------|---------|-------------|-----------------------------------------------------------------------------|
| `--hip` | `python setup.py bdist_wheel --hip` | Add HIP explicitly (including to a CUDA build) | Auto only when CUDA is unavailable                                          |
| `--no-hip` | `python setup.py bdist_wheel --no-hip` | Disable HIP | Disabled                                                                    |
| `--hip-archs=...` | `python setup.py build_ext --hip-archs="gfx1200;gfx1201"` | HIP architectures to build for | Visible supported AMD GPUs, otherwise all supported targets                 |
| `--cuda-archs=...` | `python setup.py build_ext --cuda-archs="80;89"` | CUDA architectures to build for | `75-virtual;80;89;90a;100f;120f` (Linux), `75-virtual;80;89;120f` (Windows) |
| `--debug-build` | `python setup.py build_ext --debug-build` | Build in debug mode with symbols | Disabled (Release)                                                          |
| `--lineinfo` | `python setup.py build_ext --lineinfo` | Enable NVCC line info for profiling | Disabled                                                                    |

```bash
# Build with custom CUDA architectures
python setup.py build_ext --cuda-archs="80;89" bdist_wheel

# Debug build with line info for profiling
python setup.py build_ext --debug-build --lineinfo bdist_wheel
```



### Requirements

- **Python**: >=3.12
- **PyTorch**: ≥2.7.0
- **CUDA Runtime** (for CUDA wheels): ≥13.0
  - Pre-built wheels require NVIDIA Driver r580+
  - Building from source requires CUDA Toolkit ≥12.8 and `CUDA_HOME` environment variable
- **nanobind**: ≥2.0.0 (for building from source)
- **CMake**: ≥3.26 (for building from source; the abi3 modules need FindPython's `Development.SABIModule`)

## Backend System

The library supports multiple backends:
- **eager**: Pure PyTorch implementation
- **cuda**: Custom CUDA C kernels (CUDA only)
- **hip**: Custom HIP kernels (WMMA GEMMs on RDNA3/3.5/4; non-WMMA kernels also on RDNA2)
- **triton**: Triton JIT-compiled kernels
- **ascend**: Huawei NPU operators through torch-npu
- **tilelang**: Optional adapter kernels installed with the source `tilelang` extra

### Automatic Backend Selection

The registry tries enabled backends in priority order for the input device.
The FP8 example checks that the result stays on the GPU. It does not force a
particular kernel. Use `ck.list_backends()` to inspect available backends.

### Constraint System

Each backend declares constraints for its functions:

| Constraint | Description |
|------------|-------------|
| **Device** | Which device types are supported |
| **Dtype** | Allowed input/output dtypes per parameter |
| **Shape** | Shape requirements (e.g., 2D tensors, dimensions divisible by 16) |
| **Compute Capability** | Minimum GPU architecture (e.g., SM 8.0 for FP8, SM 10.0 for NVFP4) |

The registry validates inputs against these constraints **before** calling the backend—no try/except fallback patterns. If no backend can handle the inputs, a `NoCapableBackendError` is raised with details.

```python
# Debug logging to see backend selection
import logging
logging.getLogger("dinkster_kitchen.dispatch").setLevel(logging.DEBUG)
```


## Testing

Run the test suite with pytest on standard GIL Python 3.14. The development
interpreter default is 3.14; native wheels still target the Python 3.12 stable ABI.

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_backends.py

# Run with verbose output
pytest -v

# Run specific test
pytest tests/test_backends.py::TestBackendSystem::test_list_backends
```
