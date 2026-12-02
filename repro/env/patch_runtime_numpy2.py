"""Patch a copy of the challenge runtime (/app and /opt/havln-challenge from the image) for NumPy 2.

  python repro/env/patch_runtime_numpy2.py RUNTIME_COPY_DIR

Only needed for a Python 3.13 / NumPy 2 environment like ours; the challenge image (NumPy 1.x)
needs nothing. Replaces the removed aliases np.float / np.int / np.bool / np.object by the
builtins and one squeeze that NumPy 2 rejects. This is the exact edit we applied on 2026-11-24.
"""
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
count = 0
for path in root.rglob("*.py"):
    text = path.read_text(errors="ignore")
    new = re.sub(r"\bnp\.(float|int|bool|object)\b(?![_0-9a-zA-Z(])", r"\1", text)
    new = new.replace(").squeeze(1)[:, ::-1]", ").reshape(-1, 3)[:, ::-1]")
    if new != text:
        path.write_text(new)
        count += 1
print("patched files", count)
