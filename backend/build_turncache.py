"""Build the per-frame crop/motion cache for every solve (or the ids given)."""

import sys
import time

from app import storage, turndata

ids = sys.argv[1:] or [m["id"] for m in sorted(storage.list_solves(), key=lambda m: m["id"])]
for sid in ids:
    t = time.time()
    if turndata.cache_path(sid).is_file():
        print(sid, "cached")
        continue
    d = turndata.build(sid)
    print(f"{sid}: {len(d['crops'])} frames, cube found in {d['found'].mean():.1%}, {time.time() - t:.0f}s", flush=True)
