"""Optional author-side retrieval of the seven HDF5 records from TU Wien."""

import argparse
from hashlib import file_digest
import io
import json
from pathlib import Path
import struct
from time import sleep
from urllib.request import Request, urlopen
import zipfile
import zlib

URL = "https://researchdata.tuwien.ac.at/api/records/0ewrv-8cb44/files/data.zip/content"
SIZE = 58881334586
TAIL = 131072
CHUNK = 4194304
PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text())


def part(start, length, cache, offline):
    file = cache / f"{start}.{length}"
    if file.is_file() and file.stat().st_size == length:
        return file.read_bytes()
    if offline:
        raise FileNotFoundError(file)
    end = start + length - 1
    request = Request(
        URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    for retry in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{SIZE}"
                ):
                    raise ValueError("expected the pinned ZIP range")
                b = response.read(length + 1)
                if len(b) != length:
                    raise IOError("incomplete response")
            file.write_bytes(b)
            return b
        except OSError:
            if retry == 3:
                raise
            sleep(2**retry)


class Directory(io.RawIOBase):
    """Expose the central directory with the original ZIP offsets."""

    def __init__(self, b):
        self.pos = 0
        self.buf = b

    def seekable(self):
        return True

    def seek(self, x, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + x
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        i = self.pos - (SIZE - TAIL)
        if i < 0:
            raise ValueError("unexpected central directory")
        b = self.buf[i:] if n < 0 else self.buf[i : i + n]
        self.pos += len(b)
        return b


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def fetch(out, cache, offline):
    out.mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    blob = part(SIZE - TAIL, TAIL, cache, offline)
    with zipfile.ZipFile(Directory(blob)) as z:
        for name, expected in PLAN["inputs"].items():
            f = out / (name + ".h5")
            if f.exists():
                if digest(f) != expected:
                    raise ValueError(f"Unexpected file {f}")
                continue
            q = z.getinfo("data/" + f.name)
            if q.compress_type != zipfile.ZIP_DEFLATED:
                raise ValueError(q.filename)
            length = q.compress_size + 256
            dec = zlib.decompressobj(-15)
            tmp = f.with_suffix(".partial")
            crc = 0
            remaining = q.compress_size
            with tmp.open("wb") as stream:
                for off in range(0, length, CHUNK):
                    data = part(
                        q.header_offset + off, min(CHUNK, length - off), cache, offline
                    )
                    if not off:
                        if data[:4] != b"PK\x03\x04":
                            raise ValueError("bad ZIP header")
                        a, b = struct.unpack_from("<HH", data, 26)
                        if data[30 : 30 + a] != q.filename.encode() or 30 + a + b > 256:
                            raise ValueError(q.filename)
                        data = data[30 + a + b :]
                    block = data[:remaining]
                    remaining -= len(block)
                    raw = dec.decompress(block)
                    stream.write(raw)
                    crc = zlib.crc32(raw, crc)
            if (
                remaining
                or crc != q.CRC
                or not dec.eof
                or tmp.stat().st_size != q.file_size
                or digest(tmp) != expected
            ):
                raise ValueError("integrity failure on " + q.filename)
            tmp.replace(f)
            print(name, expected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    fetch(args.output, args.cache or args.output / ".ranges", args.offline)
