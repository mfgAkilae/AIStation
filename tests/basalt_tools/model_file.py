"""Test stand-in for Basalt's tools/model_file.py: only the calls the converters make, BASALTMF v2 on disk."""

from __future__ import annotations

import hashlib
import struct

HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")
HEADER_BYTES = 64 << 10
ALIGN = 4096


def _read(path: str, offset: int = 0, size: int | None = None) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(offset)
        data = fh.read() if size is None else fh.read(size)
    if size is not None and len(data) != size:
        raise IOError(f"{path}: short read")
    return data


class Stream:
    def __init__(self, size: int, chunks):
        self.size, self.chunks = size, chunks


class ModelWriter:
    def __init__(self, path: str):
        self.f = open(path, "wb")
        self.f.write(bytes(HEADER_BYTES))
        self.entries: list[tuple[str, int, int, bytes]] = []

    def add_chunks(self, name: str, chunks) -> None:
        if any(entry[0] == name for entry in self.entries):
            raise ValueError(f"duplicate section: {name}")
        self.f.write(bytes(-self.f.tell() % ALIGN))
        start = self.f.tell()
        digest = hashlib.sha256()
        for chunk in chunks:
            digest.update(chunk)
            self.f.write(chunk)
        self.entries.append((name, start, self.f.tell() - start, digest.digest()))

    def add_bytes(self, name: str, data: bytes) -> None:
        self.add_chunks(name, [data])

    def add_file(self, name: str, src: str, offset: int = 0, size: int | None = None) -> None:
        self.add_chunks(name, [_read(src, offset, size)])

    def add_parts(self, name: str, parts, align: int = ALIGN) -> list[int]:
        """One section from bytes, Stream or (path, offset, size) parts; returns each part's offset inside it."""
        offsets: list[int] = []

        def chunks():
            pos = 0
            for part in parts:
                pad = -pos % align
                offsets.append(pos + pad)
                if isinstance(part, (bytes, bytearray)):
                    data = bytes(part)
                elif isinstance(part, Stream):
                    data = b"".join(part.chunks)
                    if len(data) != part.size:
                        raise IOError(f"stream part: {len(data)} bytes, expected {part.size}")
                else:
                    data = _read(*part)
                pos += pad + len(data)
                yield bytes(pad) + data

        self.add_chunks(name, chunks())
        return offsets

    def close(self) -> None:
        end = self.f.tell()
        self.f.seek(0)
        self.f.write(HEADER.pack(b"BASALTMF", 2, len(self.entries), end, b""))
        for name, offset, size, digest in self.entries:
            self.f.write(ENTRY.pack(name.encode(), offset, size, digest, b""))
        self.f.close()


class ModelFile:
    def __init__(self, path: str, one_file: bool = False):
        self.path = path
        head = _read(path, 0, HEADER_BYTES)
        magic, version, count, _, _ = HEADER.unpack_from(head, 0)
        if magic != b"BASALTMF" or version != 2:
            raise ValueError(f"{path}: not a .basalt v2 file")
        self.sections: dict[str, tuple[int, int]] = {}
        for i in range(count):
            name, offset, size, _, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
            self.sections[name.rstrip(b"\0").decode()] = (offset, size)

    def names(self) -> list[str]:
        return list(self.sections)

    def section(self, name: str) -> tuple[int, int]:
        return self.sections[name]

    def at(self, name: str) -> tuple[str, int, int]:
        return (self.path, *self.sections[name])

    def read(self, name: str) -> bytes:
        return _read(self.path, *self.sections[name])
