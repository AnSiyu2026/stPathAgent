from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Hashable
from typing import TypeVar


T = TypeVar("T")


def balanced_sample_without_replacement(
    items: list[T],
    samples_per_class: int,
    seed: int,
    class_key: Callable[[T], Hashable],
) -> list[T]:
    """Randomly select exactly N items per class while preserving source order."""
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be greater than zero")

    indexed_classes: dict[Hashable, list[tuple[int, T]]] = defaultdict(list)
    for index, item in enumerate(items):
        indexed_classes[class_key(item)].append((index, item))

    insufficient = {
        key: len(group)
        for key, group in indexed_classes.items()
        if len(group) < samples_per_class
    }
    if insufficient:
        details = ", ".join(
            f"{key!r}: available={count}"
            for key, count in sorted(insufficient.items(), key=lambda item: repr(item[0]))
        )
        raise ValueError(
            f"Cannot sample {samples_per_class} records per class without replacement; {details}"
        )

    rng = random.Random(seed)
    selected: list[tuple[int, T]] = []
    for key in sorted(indexed_classes, key=repr):
        group = list(indexed_classes[key])
        rng.shuffle(group)
        selected.extend(group[:samples_per_class])
    selected.sort(key=lambda item: item[0])
    return [item for _, item in selected]
