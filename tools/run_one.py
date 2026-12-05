#!/usr/bin/env python
"""Run main.py in-process and record wall time, peak RSS and peak CUDA memory.

  python tools/run_one.py --stats STATS.json -- main.py-args...
"""
import json
import os
import resource
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    argv = sys.argv[1:]
    stats_path = argv[argv.index("--stats") + 1]
    rest = argv[argv.index("--") + 1:]
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.argv = ["main.py"] + rest
    start, code = time.time(), 0
    try:
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    stats = dict(exit_code=code, seconds=time.time() - start, args=rest,
                 peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    try:
        import torch
        if torch.cuda.is_available():
            stats["cuda_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    except ImportError:
        pass
    Path(stats_path).write_text(json.dumps(stats, indent=1))
    sys.exit(code)


if __name__ == "__main__":
    main()
