# Spectral State Memory Kernel

Spectral State Memory Kernel is the sequence-core part of the three-kernel AI
stack. It combines stable spectral recurrence with sparse associative memory:
most context lives in compact state, while high-information episodes are written
to external memory.

## What Belongs Here

- TinyStories readers and sequence generators.
- Word-level and byte-level tokenizers for small language-model experiments.
- Information-gain memory write policy: `Delta I_t = base_nll - base_mem_nll`.
- C++17 performance core for 2-D spectral cells and bounded sparse memory.

## Layout

```text
include/spectral_state_memory/   C++17 header-only performance core
python/spectral_state_memory/    Pure-Python reference utilities
tests/cpp/                       C++ tests and microbenchmarks
tests/python/                    Python unit tests
```

## Build And Test

```bash
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

```bash
PYTHONPATH=python python -m unittest discover -s tests/python -v
```

PowerShell:

```powershell
$env:PYTHONPATH='python'; python -m unittest discover -s tests/python -v
```

## Python Example

```python
from spectral_state_memory import ByteTokenizer, iter_tinystories_sequences
from spectral_state_memory import should_write_to_memory

tokenizer = ByteTokenizer()
for batch in iter_tinystories_sequences("TinyStories.jsonl", tokenizer=tokenizer, sequence_length=128):
    break

if should_write_to_memory(base_nll=3.2, base_mem_nll=2.5, tau=0.5):
    pass  # memory.write(key, value)
```

## Numerical Contract

The recurrent decay is always in `[0, 1]` via `exp(-softplus(gate))`. The memory
read path uses bounded capacity, stable top-k softmax, and safe behavior for
empty or zero-capacity memory.

