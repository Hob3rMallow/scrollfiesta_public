"""The table file of strip_unroll (src/flatten/roll_table.h), read and written with numpy.

A table file holds named arrays of plain little-endian records:

    8 bytes   b"ROLLTAB1"
    uint32    number of sections, at most 32
  then for each section
    16 bytes  name, zero padded, at most 15 characters
    uint32    bytes of one record
    uint32    zero
    uint64    number of records
              the records

docs/PLACEMENT.md explains every column.  Copy this file to write tables for your own roll.
"""
import struct

import numpy as np

MAGIC = b"ROLLTAB1"
NO_TURN = -2**31        # patch.own of a piece that brings no turn number
LAYER_TURNS = 12        # columns of layer.chance: 0, 1, 2 ... turns, the last means "that many or more"
OPEN, MESH, PATTERN = 0, 1, 2       # join.kind: a seam left open, a join the mesh made, the fibres at two rims compared


def _record(ints, floats):
    return [(name, "<i4") for name in ints.split()] + [(name, "<f4") for name in floats.split()]


# What strip_unroll reads.  Every section has to be there, with exactly these records.
INPUT = {
    "piece": np.dtype(_record("id", "u v x y angle area")),
    "patch": np.dtype(_record("piece own", "psi z area")),
    "join": np.dtype(_record("a b m kind", "weight length")),
    "layer": np.dtype(_record("p q step hit", "rays") + [("chance", "<f4", (LAYER_TURNS,))]),
    "sample": np.dtype(_record("piece", "psi z radius u v")),
    "contact": np.dtype(_record("p q step", "pu pv qu qv gap_u gap_v")),
    "owner": np.dtype(_record("id piece", "")),
    "row": np.dtype(_record("start end left top", "")),
    "box": np.dtype("<f8"),
}

# What --cut writes to CUT.tab: the input with every part as a piece of its own, and two more sections.  part: which part of
# piece `id` a piece is, 0 = the largest.  torn: the joins of the mesh that were cut, by their patches.
CUT = {**INPUT, "part": np.dtype("<i4"), "torn": np.dtype(_record("a b", "length"))}

# What --plan writes to PREFIX.tab.
PLAN = {
    "place": np.dtype([("id", "<i4"), ("turn", "<i4"), ("x", "<f8"), ("y", "<f8"), ("angle", "<f8"), ("misfit", "<f8"),
                       ("cells", "<u4"), ("hidden", "<u4"), ("parked", "<i4"), ("rank", "<i4")]),
    "cut": np.dtype("<i4"),
    "gap": np.dtype(_record("at taken", "")),
}

# What --turns writes: one number for every record of the input's "patch" section.
TURNS = {"patch": np.dtype("<i4")}


def save(path, sections):
    """Write {name: array of records}."""
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(sections)))
        for name, records in sections.items():
            key = name.encode("ascii")
            if len(key) > 15:
                raise ValueError(f"section name too long: {name}")
            records = np.ascontiguousarray(records)
            f.write(struct.pack("<16sIIQ", key, records.dtype.itemsize, 0, records.size))
            f.write(records.tobytes())


def load(path, layout):
    """Read the sections of `layout` ({name: dtype}); one that is missing or has other records is an error."""
    found = {}
    with open(path, "rb") as f:
        def take(count):
            data = f.read(count)
            if len(data) != count:
                raise ValueError(f"{path} is cut short")
            return data

        if f.read(8) != MAGIC:
            raise ValueError(f"{path} is not a table file")
        for _ in range(struct.unpack("<I", take(4))[0]):
            key, size, _, count = struct.unpack("<16sIIQ", take(32))
            found[key.rstrip(b"\0").decode("ascii")] = size, take(size * count)
    out = {}
    for name, dtype in layout.items():
        if name not in found:
            raise ValueError(f"{path} has no section {name}")
        size, data = found[name]
        if size != dtype.itemsize:
            raise ValueError(f"{path}: section {name} has records of {size} bytes, not {dtype.itemsize}")
        out[name] = np.frombuffer(data, dtype).copy()
    return out
