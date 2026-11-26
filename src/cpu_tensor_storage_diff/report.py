"""Size accounting for live, ordinary PyTorch CPU tensors."""

from collections.abc import Mapping
from math import prod
from typing import Literal, TypedDict

import torch


TensorRowRelation = Literal[
    "input", "shared with input", "first output", "shared with output", "no backing bytes"
]


class TensorRow(TypedDict):
    name: str
    shape: tuple[int, ...]
    dtype: str
    logical_bytes: int
    storage_bytes: int
    storage_offset_elements: int
    storage_id: str | None
    relation: TensorRowRelation


class Totals(TypedDict):
    input_backing_bytes: int
    output_backing_bytes: int
    shared_backing_bytes: int
    new_backing_bytes: int
    combined_backing_bytes: int


class StorageReport(TypedDict):
    inputs: list[TensorRow]
    outputs: list[TensorRow]
    totals: Totals


def compare_storage(
    inputs: Mapping[str, torch.Tensor],
    outputs: Mapping[str, torch.Tensor],
) -> StorageReport:
    """Compare both groups while retaining their tensors in one live snapshot.

    Accepts plain, non-quantized, dense strided CPU tensors. Rows follow the
    mappings' iteration order. Labels such as S1 are local to this report.
    Do not resize or rebind a tensor's storage while taking the snapshot.
    """
    input_items = tuple(inputs.items())
    output_items = tuple(outputs.items())
    # Addresses never leave this scope. Keep each tensor alive through both
    # passes so an address cannot be freed and reused between observations.
    storage_labels: dict[int, tuple[str, int]] = {}
    input_sizes: dict[str, int] = {}
    output_sizes: dict[str, int] = {}

    def observe(
        items: tuple[tuple[str, torch.Tensor], ...],
        is_input: bool,
    ) -> list[TensorRow]:
        rows: list[TensorRow] = []
        for name, tensor in items:
            if (
                type(tensor) is not torch.Tensor
                or tensor.device.type != "cpu"
                or tensor.layout != torch.strided
                or tensor.is_quantized
                or tensor.is_nested
            ):
                raise ValueError(
                    "expected a plain, non-quantized, dense strided CPU tensor"
                )

            shape = tuple(tensor.shape)
            storage = tensor.untyped_storage()
            size = storage.nbytes()
            label = None
            relation: TensorRowRelation = "no backing bytes"
            if size:
                address = storage.data_ptr()
                if not address:
                    raise ValueError("nonempty storage has no usable CPU address")
                known = storage_labels.get(address)
                if known is None:
                    known = (f"S{len(storage_labels) + 1}", size)
                    storage_labels[address] = known
                label, known_size = known
                if known_size != size:
                    raise ValueError("one storage address has conflicting byte sizes")

                if is_input:
                    relation = "input"
                    input_sizes[label] = size
                else:
                    if label in input_sizes:
                        relation = "shared with input"
                    elif label in output_sizes:
                        relation = "shared with output"
                    else:
                        relation = "first output"
                    output_sizes[label] = size

            rows.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": str(tensor.dtype).removeprefix("torch."),
                    "logical_bytes": prod(shape) * tensor.element_size(),
                    "storage_bytes": size,
                    "storage_offset_elements": tensor.storage_offset(),
                    "storage_id": label,
                    "relation": relation,
                }
            )
        return rows

    input_rows = observe(input_items, is_input=True)
    output_rows = observe(output_items, is_input=False)
    return {
        "inputs": input_rows,
        "outputs": output_rows,
        "totals": {
            "input_backing_bytes": sum(input_sizes.values()),
            "output_backing_bytes": sum(output_sizes.values()),
            "shared_backing_bytes": sum(
                size for label, size in output_sizes.items() if label in input_sizes
            ),
            "new_backing_bytes": sum(
                size for label, size in output_sizes.items() if label not in input_sizes
            ),
            "combined_backing_bytes": sum(size for _, size in storage_labels.values()),
        },
    }
