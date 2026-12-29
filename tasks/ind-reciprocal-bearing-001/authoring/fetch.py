"""Fetch the pinned public model archive and relevant spans of the Real archive."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

REVISION = "a2c55bf57fbbe7820275a0c34af4b88276448580"
BASE = f"https://huggingface.co/datasets/tzuyuanlin/YCBMultiTrack/resolve/{REVISION}/"
REAL_SIZE = 8948348612
MODEL_SIZE = 84662625
# Half-open spans cover poses, intrinsics, depth and source flags, then the
# selected RGB files, then the ZIP central directory. The local file is sparse.
ARCHIVES = {
    "real.zip": (
        "YCBMultiTrack-Real.zip", REAL_SIZE,
        [
            (3259076557, 3379368604, "a350573f5532e80ad9c5a9406ac2ab388e7b06dc628faf5ac7fb7e903b1b2a4d"),
            (3415591772, 3887597093, "6e5e937ffcd327b9436d3dc296185d23ad80720441148fa7f316b1c8186d7ad5"),
            (8932619972, REAL_SIZE, "6e1c8f087246be672deb2523fe54b37cf49d3ce50606f072941c8cee6108e9b6"),
        ],
    ),
    "models.zip": (
        "YCBMultiTrack-Models.zip", MODEL_SIZE,
        [(0, MODEL_SIZE, "ef77921d3f5b5616dfb9fc58d0f31ae07ec924c5b50316b2bbb400779d4064f6")],
    ),
}


def check(path):
    _, size, spans = ARCHIVES[path.name]
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected logical size for {path}")
    with path.open("rb") as archive:
        for begin, end, expected in spans:
            digest = hashlib.sha256()
            archive.seek(begin)
            while archive.tell() < end:
                data = archive.read(min(1 << 20, end - archive.tell()))
                if not data:
                    raise EOFError(path)
                digest.update(data)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch in {path} [{begin},{end})")


def fetch(path):
    if path.exists():
        check(path)
        return
    name, size, spans = ARCHIVES[path.name]
    with TemporaryDirectory(dir=path.parent) as directory:
        scratch = Path(directory)
        chunk = scratch / "chunk"
        output = scratch / path.name
        with output.open("wb") as archive:
            archive.truncate(size)
            for begin, end, _ in spans:
                archive.seek(begin)
                step = 48 << 20
                for start in range(begin, end, step):
                    stop = min(start + step, end)
                    args = [] if start == 0 and stop == size else ["--range", f"{start}-{stop-1}"]
                    print(name, start, stop, flush=True)
                    subprocess.run([
                        "curl", "-q", "-fsSL", "--retry", "4", "--max-time", "300",
                        *args, "--max-filesize", str(stop - start), BASE + name, "-o", str(chunk),
                    ], check=True)
                    if chunk.stat().st_size != stop - start:
                        raise IOError("Incomplete byte range")
                    archive.write(chunk.read_bytes())
        check(output)
        output.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        fetch(root / name)


if __name__ == "__main__":
    main()
