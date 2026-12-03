from __future__ import annotations

import logging
import os
from typing import Any


logger = logging.getLogger("pathology_agent.runtime")


_THREADPOOL_CONTROLLER: Any = None


def configure_cpu_runtime(config: dict[str, Any]) -> None:
    """Bound native CPU pools so concurrent agent processes do not oversubscribe the host."""
    runtime_config = config.get("runtime", {})
    cpu_threads = int(runtime_config.get("cpu_threads", 0) or 0)
    if cpu_threads <= 0:
        return

    cpu_threads = max(1, cpu_threads)
    interop_threads = max(1, int(runtime_config.get("interop_threads", 1) or 1))
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = str(cpu_threads)

    try:
        import torch

        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            # PyTorch only permits setting this once and may already have initialized it.
            pass
    except ImportError:
        pass

    try:
        from threadpoolctl import threadpool_limits

        global _THREADPOOL_CONTROLLER
        _THREADPOOL_CONTROLLER = threadpool_limits(limits=cpu_threads)
    except ImportError:
        pass

    logger.info(
        "CPU runtime configured cpu_threads=%s interop_threads=%s",
        cpu_threads,
        interop_threads,
    )


def image_loader_worker_init(_: int) -> None:
    """Keep each DataLoader worker single-threaded; parallelism comes from worker count."""
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:
        pass
