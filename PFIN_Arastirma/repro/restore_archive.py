"""Verify or unpack the PFIN research archive into a new directory."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import lzma
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 1024 * 1024


def path_under(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(p == ".." or ":" in p or "\\" in p for p in relative.parts):
        raise ValueError(f"Invalid archive path: {name}")
    full = root.joinpath(*relative.parts).resolve()
    if not full.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes archive directory: {name}")
    return full


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def decoded(entry):
    names = [path_under(ROOT, item["path"]) for item in entry["stored"]]
    for name, item in zip(names, entry["stored"]):
        if name.stat().st_size != item["bytes"] or sha(name) != item["sha256"]:
            raise ValueError(f"Stored file digest differs: {name}")
    with tempfile.TemporaryFile() if len(names) > 1 else names[0].open("rb") as packed:
        if len(names) > 1:
            for name in names:
                with name.open("rb") as part:
                    shutil.copyfileobj(part, packed, BLOCK)
            packed.seek(0)
        codec = entry["codec"]
        if codec == "raw":
            yield packed
        elif codec == "gzip":
            with gzip.GzipFile(fileobj=packed, mode="rb") as data:
                yield data
        elif codec == "xz":
            with lzma.LZMAFile(packed, mode="rb") as data:
                yield data
        else:
            raise ValueError(f"Unknown codec {codec}")


def check_or_unpack(entry, destination):
    original = entry["original_path"]
    read = 0
    checksum = hashlib.sha256()
    out = path_under(destination, original) if destination is not None else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    with decoded(entry) as stream:
        if out is None:
            while data := stream.read(BLOCK):
                checksum.update(data)
                read += len(data)
        else:
            with out.open("xb") as stream_out:
                while data := stream.read(BLOCK):
                    stream_out.write(data)
                    checksum.update(data)
                    read += len(data)
    if checksum.hexdigest() != entry["sha256"] or read != entry["bytes"]:
        raise ValueError(f"Unpacked file digest differs: {original}")


def fetch_pinned(manifest, destination):
    commit = manifest["source_commit"]
    prefix = f"/FAIR4HEP/PFIN4UQAD/{commit}/"
    for item in manifest["reacquire_upstream"]:
        url = urlparse(item["url"])
        if url.scheme != "https" or url.netloc != "raw.githubusercontent.com" or not url.path.startswith(prefix):
            raise ValueError(f"Unexpected source address: {item['url']}")
        out = path_under(destination, item["path"])
        if out.exists():
            if out.stat().st_size != item["bytes"] or sha(out) != item["sha256"]:
                raise ValueError(f"Existing upstream file differs: {out}")
            continue
        with urlopen(item["url"], timeout=45) as f:
            data = f.read(item["bytes"] + 1)
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"] or blob != item["git_blob"]:
            raise ValueError(f"Upstream digest differs: {item['url']}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "restore", "fetch-sources"))
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    if (args.action == "verify") != (args.destination is None):
        parser.error("Specify a destination for restore or fetch-sources only.")
    data = json.loads((ROOT / "archive_manifest.json").read_text(encoding="utf-8"))
    dest = args.destination.resolve() if args.destination is not None else None
    if dest is not None and (dest == ROOT or dest.is_relative_to(ROOT)):
        parser.error("Use a separate directory outside the GitHub archive.")
    if args.action == "fetch-sources":
        if not dest.is_dir():
            parser.error("Run restore before adding upstream dependencies.")
        fetch_pinned(data, dest)
        print(f"Verified {len(data['reacquire_upstream'])} upstream files and local aliases.")
        return
    if args.action == "restore":
        dest.mkdir(parents=True, exist_ok=False)
        for folder in ("data", "models", "sources", "cache", "tmp"):
            (dest / folder).mkdir()
    for row in data["entries"]:
        check_or_unpack(row, dest)
    for row in data["rendered_reports"]:
        if sha(path_under(ROOT, row["path"])) != row["sha256"]:
            raise ValueError(f"Rendered report digest differs: {row['path']}")
    print(f"Verified {len(data['entries'])} original research files and {len(data['rendered_reports'])} GitHub copies.")


if __name__ == "__main__":
    main()

