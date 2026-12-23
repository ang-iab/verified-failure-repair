"""Append complete pairs to JSONL and keep one recoverable in-progress pair."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .committee import ALLOWED_ANSWERS
from .providers import JUDGES


def encode(pair_id, values):
    return (json.dumps(dict(pair_id=pair_id, votes=values)) + "\n").encode()


def decode(line, partial=False):
    record = json.loads(line)
    key, values = record["pair_id"], record["votes"]
    allowed = (*ALLOWED_ANSWERS, "", None) if partial else (*ALLOWED_ANSWERS, "")
    if not isinstance(key, str) or not key or set(values) != set(JUDGES):
        raise ValueError("Invalid vote record")
    for cells in values.values():
        if not isinstance(cells, list) or len(cells) != 2 or any(v not in allowed for v in cells):
            raise ValueError("Invalid saved vote")
    return key, values


def sync(stream):
    stream.flush()
    os.fsync(stream.fileno())


class VoteLog:
    def __init__(self, stream, pending):
        self.stream = stream
        self.pending = pending
        self.saved = {}
        self.current = None
        self.values = None
        if pending.exists():
            self.current, self.values = decode(pending.read_bytes(), partial=True)

        stream.seek(0)
        for line in stream:
            if not line.endswith(b"\n"):
                # Recover a torn final append only when the full record is still on disk.
                if self.current and encode(self.current, self.values).startswith(line):
                    stream.seek(-len(line), os.SEEK_CUR)
                    stream.truncate()
                    break
                decode(line)
                stream.write(b"\n")
                sync(stream)
            key, values = decode(line)
            if key in self.saved:
                raise ValueError("Duplicate pair in vote log")
            self.saved[key] = values
        if self.current in self.saved:
            if self.values != self.saved[self.current]:
                raise ValueError("Conflicting saved and pending votes")
            self.clear()

    def begin(self, key):
        if self.saved or (self.current and self.current != key):
            raise ValueError("Saved votes do not match this run. Check the input, seed and quota.")
        if not self.current:
            self.current = key
            self.values = {judge: [None, None] for judge in JUDGES}
        return self.values

    def checkpoint(self, values):
        scratch = NamedTemporaryFile(dir=self.pending.parent, delete=False)
        try:
            with scratch:
                scratch.write(encode(self.current, values))
                sync(scratch)
            Path(scratch.name).replace(self.pending)
        finally:
            Path(scratch.name).unlink(missing_ok=True)

    def commit(self, values):
        self.stream.write(encode(self.current, values))
        sync(self.stream)
        self.clear()

    def clear(self):
        self.pending.unlink(missing_ok=True)
        self.current = self.values = None
