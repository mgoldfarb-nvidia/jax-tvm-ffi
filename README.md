# JAX TVM FFI

JAX TVM FFI is a library that enables seamless integration between JAX and TVM FFI,
allowing you to expose any function that is compatible with TVM FFI ABI to JAX.

## Installation

```bash
pip install .
```

## Quick Start

```bash
python run_example.py
```

## Testing

```bash
python -m pytest -vvs tests
```

## Usage

The API allows users to take a `tvm_ffi.Function` and connect it as a JAX FFI function.
The example below shows how to do this:

```python
import jax
import jax.numpy as jnp
import jax_tvm_ffi
import tvm_ffi.cpp

# Create an inline C++ module
mod = tvm_ffi.cpp.load_inline(
    name="example",
    cpp_sources="""
        void add_one_cpu(tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
            // implementation of a library function
            TVM_FFI_ICHECK(x.ndim() == 1) << "x must be a 1D tensor";
            DLDataType f32_dtype{kDLFloat, 32, 1};
            TVM_FFI_ICHECK(x.dtype() == f32_dtype) << "x must be a float tensor";
            TVM_FFI_ICHECK(y.ndim() == 1) << "y must be a 1D tensor";
            TVM_FFI_ICHECK(y.dtype() == f32_dtype) << "y must be a float tensor";
            TVM_FFI_ICHECK(x.size(0) == y.size(0)) << "x and y must have the same shape";
            for (int i = 0; i < x.size(0); ++i) {
              static_cast<float*>(y.data_ptr())[i] = static_cast<float*>(x.data_ptr())[i] + 1;
            }
        }
    """,
    functions=["add_one_cpu"],
)

# Register the function with JAX
jax_tvm_ffi.register_ffi_target("example.add_one_cpu", mod.add_one_cpu, platform="cpu")

# Use in JAX with JIT compilation
@jax.jit
def add_one_jax(x):
    return jax.ffi.ffi_call(
        "example.add_one_cpu",
        jax.ShapeDtypeStruct(x.shape, x.dtype),
        vmap_method="broadcast_all",
    )(x)

# Run the function
x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
result = add_one_jax(x)
print(f"Result: {result}")  # [2. 3. 4.]
```

### Custom Argument Specifications

You can customize how arguments are passed to your C++ functions:

```python
# Pass attributes as arguments
def my_function(eps, ret, input):
    # eps is passed as an attribute, x and y as tensors
    pass

jax_tvm_ffi.register_ffi_target(
    "my.function",
    my_function,
    arg_spec=["attrs.eps", "ret", "args"],  # eps from attrs, then rets, then args
    platform="cpu"
)

# Call with attributes
result = jax.ffi.ffi_call("my.function", output_shape)(x, y, eps=1e-5)
```

### Object-backed calls

`register_builtin_targets`, `ffi_call_from_payload`, `ffi_call_from_object`,
and `ffi_call_from_serialized` support **CUDA GPUs only**, using `platform="gpu"`.

Export and ahead-of-time deployment are the main use case: compile the TVM-FFI
kernel in a producer process, embed its object bytes in the JAX artifact, and
load it in a consumer without the original kernel source or per-function
registration.
The [CuTe export/AOT example](examples/cutedsl/README.md#export-and-aot-deployment)
provides separate producer and consumer scripts for both artifact formats:

| Artifact | Consumer behavior |
|---|---|
| `jax.export` program | Compile the exported StableHLO with XLA; reuse the embedded CuTe object. |
| Serialized AOT executable | Load the compiled executable directly; reuse the embedded CuTe object. |

Install with CuTe DSL 4.9.0 or newer and the ORCJIT 0.1.3 loader:

```bash
pip install -e ".[cutedsl,orcjit]"
```

The CuTe DSL extra requires `nvidia-cutlass-dsl>=4.9.0`; ORCJIT is pinned to 0.1.3.
JAX 0.9.1 or newer and Python 3.11 or newer are required. Isolated builds use
JAX 0.9.1 headers to keep the native bridge compatible with the minimum
supported FFI ABI.
With uv, use `uv sync --extra cutedsl --extra orcjit`.

`ffi_call_from_object` embeds raw native object bytes and an entry-point name
in the StableHLO custom call. At executable instantiation, a shared TVM-FFI
ORCJIT session loads the object directly from memory. Each custom-call
instantiation loads its own module and resolves the exported host launcher and
optional module-local `module_init` function. The call state retains the module,
resolved functions, and decoded argument mapping until the executable is released.
Separate call instances load independently, including when they use the same
object bytes.

Both payload targets call `module_init()` with no arguments during XLA's
Prepare stage, before execution or CUDA graph capture. The initializer must be
idempotent and thread-safe: preparation can repeat or overlap for the same
module. Without this hook, preparation does nothing; the payload must arrange
any required device initialization before execution or capture.

The native loader resolves C++ runtime symbols from the consuming process. It
leaves ORCJIT's optional C++ runtime-library paths unset and does not perform
the Python wrapper's compiler-specific runtime discovery.
For standalone C++ objects on Linux AArch64, compile with
`-mno-outline-atomics` to avoid dependencies on libgcc's non-exported atomic helpers.

Call `jax_tvm_ffi.register_builtin_targets(platform="gpu")` in each process
before compiling or loading a payload-backed computation. It registers the
state type and both targets through JAX's FFI registration APIs.
Registration does not initialize a JAX backend and can run before
`jax.distributed.initialize()` or backend configuration. The call factories
only construct calls and can be used before registration.

The call factories accept `allow_cuda_graph=False` by default:

| `allow_cuda_graph` | Predefined target | Behavior |
|---|---|---|
| `False` | `jax_tvm_ffi.payload_call` | Executes outside CUDA graphs. |
| `True` | `jax_tvm_ffi.payload_call_cuda_graph` | Eligible for CUDA graph capture and replay. |

Opt in only when the loaded function supports capture and replay on XLA's
CUDA stream. Its device operations must be repeatable, and input buffers may
be uninitialized during capture. XLA's command-buffer settings determine
whether eligible calls are captured.

For CuTe CUDA graphs, use JAX 0.11.1 or newer with Python 3.12 or newer.
Tests on JAX 0.9.1 failed capture, and 0.10.2 produced incorrect batched gradients
with graphs enabled. Ordinary calls keep graph capture disabled by default.

The target name preserves this choice in exported programs and AOT executables.
For JAX export, pass the selected name to
`jax.export.DisabledSafetyCheck.custom_call`, using `jax_tvm_ffi.PAYLOAD_TARGET`
or `jax_tvm_ffi.PAYLOAD_CUDA_GRAPH_TARGET`. Consumers register both targets with
the same `register_builtin_targets()` call.

CUTLASS DSL users can obtain CUDA object bytes and an exported name with
`jax_tvm_ffi.cutlass.compile_to_object`. The helper uses
`cute.compile[EnableTVMFFI]`, then asks the returned compiled handle for its
object bytes. CuTe DSL 4.9.0 includes object dumping and exports
`__tvm_ffi_module_init` while retaining the kernel's lazy CUDA initialization.
CuTe sets up its runtime during compilation. A fresh process that consumes a
previously serialized artifact must explicitly call
`jax_tvm_ffi.cutlass.load_runtime()` first. This loads the CuTe runtime libraries
with process-global symbol visibility for ORCJIT and retains them for module
teardown.

```python
from jax_tvm_ffi.cutlass import compile_to_object

jax_tvm_ffi.register_builtin_targets(platform="gpu")
serialized_function = compile_to_object(
    kernel,
    *compile_args,
    compile_options="--preserve-line-info --opt-level 2",
)
call = jax_tvm_ffi.ffi_call_from_serialized(
    serialized_function,
    jax.ShapeDtypeStruct(output_shape, jnp.float32),
    platform="gpu",
    arg_spec=("args", "rets", "attrs.scale"),
)
result = jax.jit(lambda x: call(x, scale=scale))(input)
```

The object contains a TVM-FFI host export that lazily initializes and unloads
its embedded device code, such as a CUBIN, plus the explicit
`__tvm_ffi_module_init` entry. On Linux this is an ELF relocatable object.
`ffi_call_from_payload` remains
available for other serialized formats through a registered loader with
signature `(Bytes) -> Module`.

Kernels that need scratch storage can take an ordinary tensor output. Include
its shape and dtype in `result_shape_dtypes`; XLA allocates the buffer, and
`arg_spec` passes it with the other `rets` as a TVM-FFI tensor. A Python wrapper
can discard that result. To reuse a JAX input buffer as writable scratch,
declare a matching output and map the input to it with `input_output_aliases`.
Write through the output tensor; unaliased input arrays must remain unmodified.

#### Loading in a fresh process

Only load trusted artifacts. Compiling a payload-backed export or loading its
executable invokes the embedded `payload_loader` and can execute native code.

Before deserializing a compiled executable, initialize the loader and register
the predefined GPU target in the consuming process:

```python
import jax
import jax_tvm_ffi
import tvm_ffi_orcjit

jax_tvm_ffi.register_builtin_targets(platform="gpu")
# For objects compiled by CuTe DSL, also load its runtime libraries:
from jax_tvm_ffi.cutlass import load_runtime
load_runtime()

gpu = jax.devices("gpu")[0]
compiled = gpu.client.deserialize_executable(
    serialized_executable, executable_devices=[gpu]
)
(result,) = compiled.execute([input])
```

The producer obtains `serialized_executable` from
`gpu.client.serialize_executable(compiled.runtime_executable())` and writes
those bytes directly to a file. This interface takes and returns flat buffer
lists; the example has one input and one output and needs no pytree metadata.
The executable contains the object bytes and function name, so the consumer
does not need the original compiler, Python kernel, or per-function target
registration. The consuming environment must support the object's native
architecture and runtime dependencies.

`register_builtin_targets` is idempotent and does not initialize a backend.
For custom payload formats, register their TVM global loader in place of importing
`tvm_ffi_orcjit`. For `jax.export`, pass
`jax.export.DisabledSafetyCheck.custom_call(target_name)` through `export`'s
`disabled_checks` argument, using the selected target from the table above,
and initialize the consumer the same way.

### Python Callback

Because `tvm_ffi` supports Python functions out of the box, you can use the same
mechanism to register a Python function into the JAX system.
This feature is helpful for creating test cases and debugging.

```python
import numpy as np

def process_tensor(x, y):
    # Convert to NumPy arrays for processing
    x_np = np.from_dlpack(x)
    y_np = np.from_dlpack(y)
    y_np[:] = x_np + 1

jax_tvm_ffi.register_ffi_target(
    "process.tensor",
    process_tensor,
    platform="cpu",
    # Enable owned tensor access so from_dlpack can be called
    pass_owned_tensor=True
)
```

## CuTeDSL Integration

For an example of integrating high-performance [CuTeDSL](https://github.com/NVIDIA/cutlass) kernels
with JAX (including JIT, autodiff, and multi-GPU support), see [examples/cutedsl/](examples/cutedsl/).

```bash
pip install jax-tvm-ffi[cutedsl]
python -m examples.cutedsl.jax_softmax
```
