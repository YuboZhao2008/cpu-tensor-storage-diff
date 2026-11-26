# CPU Tensor Storage Diff

A small PyTorch demo that compares the CPU backing storage reachable from a set of input and output tensors. A four-element slice can represent only 16 bytes and still keep a 48-byte buffer alive. Cloning that slice creates a separate 16-byte buffer.

## Run the demo

Use Python 3.10 or later and a platform with a supported [PyTorch installation](https://pytorch.org/get-started/locally/). The demo uses only CPU tensors, even if your PyTorch installation also supports accelerators.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
cpu-tensor-storage-diff
cpu-tensor-storage-diff --json
```

For Linux, PyTorch's installation picker includes a CPU-only wheel option. Install it in the virtual environment first if you don't want the default PyPI build. Some PyTorch builds warn on stderr if NumPy is absent; the demo does not need NumPy, and the report stays on stdout.

## What to look for

| Output | Logical bytes | Backing bytes | What happens |
| --- | ---: | ---: | --- |
| Reshape view | 48 | 48 | Reuses the input's storage. |
| Slice | 16 | 48 | Reuses the same storage with a nonzero offset. |
| Empty slice | 0 | 48 | Still references the input's storage. |
| Clone of slice | 16 | 16 | Has its own storage. |
| View of clone | 12 | 16 | Reuses the clone's storage. |
| Float64 copy of slice | 32 | 32 | A real dtype change uses separate storage. |
| Independent A and B | 16 each | 16 each | Same shape and values, separate storage. |
| Standalone empty | 0 | 0 | No backing bytes to count or assign an ID to. |

The inputs reach **48 bytes** of unique storage. The outputs reach **128 bytes**, including **48 shared with the inputs** and **80 not found among the inputs**. The combined total is **128 bytes**. Adding the backing column directly would count several buffers more than once.

## How it works and what it measures

- Logical bytes are the tensor's element count times its element size. Backing bytes come from `tensor.untyped_storage().nbytes()`.
- For ordinary nonempty CPU storages, the demo uses the storage's `data_ptr()` as an in-process identity. It keeps both groups of tensors alive while comparing them, uses report-local labels like `S1`, and never prints addresses. Zero-byte storages receive no identity; an empty view into a nonempty storage still receives that storage's label.
- This is a comparison of storage reachable through the tensors you pass in, not an allocator trace. “New relative to inputs” means an output storage doesn't appear among the listed inputs; it doesn't prove when that storage was allocated. The report doesn't include temporary buffers, allocator overhead, peak memory, process RAM, or GPU memory. It is intended for ordinary non-quantized, dense strided CPU tensors with PyTorch-managed storage, not externally backed or unusual overlapping storage.

PyTorch API references: [Storage](https://docs.pytorch.org/docs/stable/storage.html), [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html), and [Tensor.to](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html).

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests run against real PyTorch CPU tensors and cover storage deduplication, empty tensors, copies, and both CLI formats.
