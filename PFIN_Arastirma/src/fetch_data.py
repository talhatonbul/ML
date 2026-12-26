"""Read only requested test-file ranges and preserve their hashes on disk."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
HF_REV = "61ff60cb76c1fabef90bc8013587f0fb6a4fa142"
HF_URL = f"https://huggingface.co/datasets/dl4phys/top_tagging/resolve/{HF_REV}/test.parquet"
HDF_URL = "https://zenodo.org/records/2603256/files/test.h5?download=1"
SOURCES = {"parquet": (HF_URL, 508_996_736), "hdf5": (HDF_URL, 347_849_376)}
SLOTS = 60
COLUMNS = [f"{axis}_{i}" for axis in ("E", "PX", "PY", "PZ") for i in range(SLOTS)]
LABELS = ["ttv", "is_signal_new"]


class TestRanges(io.RawIOBase):
    def __init__(self, kind):
        self.url, self.size = SOURCES[kind]
        self.kind = kind
        self.pos = 0
        self.block = 512 * 1024
        self.ranges = {}
        self.cache = ROOT / "data" / "ranges" / kind
        self.cache.mkdir(parents=True, exist_ok=True)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        if start + offset < 0:
            raise ValueError("Negative seek")
        self.pos = start + offset
        return self.pos

    def get_block(self, start):
        end = min(start + self.block, self.size) - 1
        path = self.cache / f"{start}-{end}.part"
        if not path.exists():
            if sum(p.stat().st_size for p in self.cache.glob("*.part")) + end - start + 1 > 90_000_000:
                raise RuntimeError("90 MB per-source pilot download limit reached")
            hdr = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with urlopen(Request(self.url, headers=hdr), timeout=35) as res:
                expected = f"bytes {start}-{end}/{self.size}"
                if res.status != 206 or res.headers.get("Content-Range") != expected:
                    raise IOError(f"Expected {expected}. Got {res.status} {res.headers.get('Content-Range')}")
                payload = res.read(end - start + 2)
            if len(payload) != end - start + 1:
                raise IOError("Truncated or oversize range")
            scratch = path.with_suffix(".tmp")
            scratch.write_bytes(payload)
            scratch.replace(path)
        data = path.read_bytes()
        if len(data) != end - start + 1:
            raise IOError(f"Invalid range cache {path}")
        if start not in self.ranges:
            self.ranges[start] = {
                "start": start, "end": end, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "path": str(path.relative_to(ROOT)),
            }
        return data

    def read(self, size=-1):
        available = max(0, self.size - self.pos)
        remaining = available if size < 0 else min(size, available)
        if remaining > 90_000_000:
            raise IOError("Unexpected large read")
        parts = []
        while remaining:
            start = self.pos // self.block * self.block
            chunk = self.get_block(start)
            offset = self.pos - start
            count = min(remaining, len(chunk) - offset)
            parts.append(chunk[offset:offset + count])
            self.pos += count
            remaining -= count
        return b"".join(parts)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def record(self):
        output = {
            "url": self.url, "full_file_bytes": self.size,
            "ranges": list(self.ranges.values()),
            "bytes_in_ranges_used": sum(x["bytes"] for x in self.ranges.values()),
        }
        (ROOT / "logs" / f"{self.kind}_ranges.json").write_text(json.dumps(output, indent=2))


def parquet_metadata(file):
    import pyarrow.parquet as pq
    pqf = pq.ParquetFile(file, pre_buffer=False)
    metadata = pqf.metadata
    groups = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
    info = {"rows": metadata.num_rows, "row_group_sizes": groups,
            "schema_head": str(pqf.schema_arrow.remove_metadata())[:480],
            "footprint_in_columns": metadata.num_columns, "created_by": metadata.created_by}
    assert metadata.num_rows == 404_000
    assert set(COLUMNS + LABELS).issubset(pqf.schema_arrow.names)
    return pqf, groups, info


def parquet_check(file):
    import numpy as np
    import pyarrow.parquet as pq

    pqf, _, info = parquet_metadata(file)
    columns = [f"{axis}_{i}" for axis in ("E", "PX", "PY", "PZ") for i in range(2)] + LABELS
    batch = next(pqf.iter_batches(batch_size=128, columns=columns, use_threads=False))
    exported = pq.read_table(ROOT / "data" / "test_pilot_raw.parquet", columns=columns + ["jet_id"])
    original = exported.filter(np.asarray(exported["jet_id"]) < 128).to_pandas()
    assert np.array_equal(original.jet_id, np.arange(128))
    differences = [column for column in columns
                   if not np.array_equal(np.asarray(batch[column]), original[column].to_numpy())]
    info.update({"compared_rows": 128, "compared_columns": columns, "different_columns": differences,
                 "local_reference": "Zenodo test.h5, original row offsets 0–127"})
    (ROOT / "logs" / "parquet_metadata.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


def hdf_sample(file, rows_per_window):
    import pickletools

    import h5py
    import hdf5plugin  # registers the HDF5 Blosc filter
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    with h5py.File(file, "r") as h5:
        tab = h5["table/table"]
        assert tab.shape == (404_000,)
        # Read column labels from pickle opcodes without deserializing or executing them.
        names = {}
        for field in ("values_block_0", "values_block_1"):
            attr = bytes(tab.attrs[f"{field}_kind"])
            names[field] = [arg for op, arg, _ in pickletools.genops(attr) if op.name == "STRING"]
        info = {"rows": tab.shape[0], "chunk_rows": tab.chunks[0], "schema": names,
                "filters": [str(tab.id.get_create_plist().get_filter(0))]}
        (ROOT / "logs" / "hdf5_metadata.json").write_text(json.dumps(info, indent=2))
        if not rows_per_window:
            return
        selection = []
        parts = []
        for start in np.linspace(0, len(tab) - rows_per_window, num=5, dtype=int):
            rows = tab[start:start + rows_per_window]
            data = {}
            for field, columns in (("values_block_0", COLUMNS), ("values_block_1", LABELS)):
                for column in columns:
                    data[column] = np.ascontiguousarray(rows[field][:, names[field].index(column)])
            data["jet_id"] = np.arange(start, start + len(rows))
            data["hdf_index"] = rows["index"].copy()
            parts.append(pa.table(data))
            selection.append({"start": int(start), "rows": len(rows)})
            print(selection[-1], flush=True)
        pq.write_table(pa.concat_tables(parts), ROOT / "data" / "test_pilot_raw.parquet")
        (ROOT / "logs" / "test_selection.json").write_text(json.dumps(selection, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SOURCES)
    parser.add_argument("--rows-per-window", type=int, default=0)
    args = parser.parse_args()
    with TestRanges(args.kind) as remote:
        try:
            if args.kind == "parquet":
                parquet_check(remote)
            else:
                hdf_sample(remote, args.rows_per_window)
        finally:
            remote.record()


if __name__ == "__main__":
    main()

