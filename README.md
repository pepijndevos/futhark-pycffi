# futhark-ffi
[![Test](https://github.com/pepijndevos/futhark-pycffi/actions/workflows/ci.yml/badge.svg)](https://github.com/pepijndevos/futhark-pycffi/actions/workflows/ci.yml)

Futhark provides several compiler backends, for example `futhark
opencl` which is a C-based backend, and `futhark pyopencl` which is a Python
backend based on PyOpenCL. However, the host-side code of the Python
backend is quite slow, leading to a lot of overhead when small,
frequent kernels are used.

A solution to reduce this overhead is to use CFFI to use the C-based
backend from Python, greatly reducing the calling overhead. The OpenCL
code is the same, so this is not interesting for long-running kernels.

This library supports the following Futhark backends: `c`, `opencl`, `cuda`,
`hip`, `multicore`.

Futhark arrays are mapped to and from Numpy arrays. Entry points
returning tuples return Python tuples, and multi-dimensional arrays are
supported.

Futhark 0.26.1 or newer is required.

## Installation

[Install Futhark](https://futhark.readthedocs.io/en/latest/installation.html), then simply
```bash
pip install futhark-ffi
```

## Usage

Generate a C library, and build a Python binding for it

```bash
futhark opencl --library test.fut
build_futhark_ffi test
```

This produces a module `_test`. At run-time the wrapper reads the
manifest `test.json`, which it looks for next to the module (where
`build_futhark_ffi` places it). If you move the module, also move the
manifest.

Use the Python wrapper

```python
import numpy as np
import _test
from futhark_ffi import Futhark

test = Futhark(_test)
res = test.test3(np.arange(10))
test.from_futhark(res)
```

## Testing

Use an editable install in a virtual environment:

```bash
python -m venv venv && . venv/bin/activate
pip install -e .
futhark c --library test.fut && build_futhark_ffi test
futhark c --library test_badconsts.fut && build_futhark_ffi test_badconsts
python test.py
```

### On NixOS

Do `nix-shell python3Packages.{numpy,setuptools}`, then create the venv with:

```
$ python -m venv --system-site-packages venv && . venv/bin/activate
```

## Example usage

* https://github.com/mortvest/hastl
