"""What the Metal fast resource loader does with unaligned file offsets / sizes / destination addresses (prints each case)."""

import os
import tempfile

import numpy as np

from yunshu_engine import estream_io

data = np.random.RandomState(4).randint(0, 256, 8 << 20, dtype=np.uint8)
with tempfile.NamedTemporaryFile(dir=os.environ.get("TMPDIR", "/tmp"), delete=True) as f:
    f.write(data.tobytes())
    f.flush()
    h = estream_io.open_file(f.name)
    base = np.zeros((4 << 20) + 64, np.uint8)
    for label, off, size, dshift in (("aligned", 4096 * 3, 1 << 20, 0), ("file offset 3798", 3798, 1 << 20, 0),
                                     ("size 300001", 8192, 300001, 0), ("both unaligned", 3798 + 4096, 300001, 0),
                                     ("dest +16", 4096 * 3, 1 << 20, 16), ("dest +4", 4096 * 3, 1 << 20, 4)):
        base[:] = 0
        dest = base.ctypes.data + dshift
        try:
            estream_io.read([h], [off], [size], [dest])
            ok = np.array_equal(base[dshift : dshift + size], data[off : off + size])
            print(f"{label:18s}: {'bytes equal' if ok else 'WRONG BYTES'}", flush=True)
        except OSError as e:
            print(f"{label:18s}: refused ({e})", flush=True)
