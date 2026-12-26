"""Record downloaded source identities and verify pinned Git blobs."""

import hashlib
import json
import zipfile
from importlib import metadata

from core import CHECKPOINT, COMMIT, ROOT, SOURCE
from fetch_data import HF_REV, SOURCES
from verify_desy import DESY


def file_info(path, **fields):
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": checksum, **fields}


def main():
    api = f"https://api.github.com/repos/FAIR4HEP/PFIN4UQAD/git/trees/{COMMIT}?recursive=1"
    index = json.loads((ROOT / "sources" / "github_tree.json").read_text(encoding="utf-8-sig"))
    assert index["sha"] == COMMIT and not index["truncated"]
    entries = {item["path"]: item for item in index["tree"] if item["type"] == "blob"}
    files = []
    for path in sorted(SOURCE.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        name = path.relative_to(SOURCE).as_posix()
        payload = path.read_bytes()
        expected = entries[name]
        blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        assert blob == expected["sha"] and len(payload) == expected["size"], name
        files.append(file_info(path, source=f"https://raw.githubusercontent.com/FAIR4HEP/PFIN4UQAD/{COMMIT}/{name}",
                               revision=COMMIT, verified_git_blob=blob))
    assert len(files) == 9
    model = ROOT / "models" / CHECKPOINT
    assert model.read_bytes() == (SOURCE / "model" / "trained_models" / CHECKPOINT).read_bytes()
    files.append(file_info(model, source=f"local copy of pinned {CHECKPOINT}", revision=COMMIT))
    sources = {
        "github_tree.json": (api, COMMIT),
        "zenodo_2603256.json": ("https://zenodo.org/api/records/2603256", "v0 (2018_03_27)"),
        "desy_share.html": ("https://desycloud.desy.de/index.php/s/llbX3zpLhazgPJ6", "v0"),
        "hf_dataset.json": ("https://huggingface.co/api/datasets/dl4phys/top_tagging", HF_REV),
        "hf_tree.json": (f"https://huggingface.co/api/datasets/dl4phys/top_tagging/tree/{HF_REV}?expand=true", HF_REV),
        "hf_data_card.md": (f"https://huggingface.co/datasets/dl4phys/top_tagging/raw/{HF_REV}/README.md", HF_REV),
    }
    for filename, (url, revision) in sources.items():
        files.append(file_info(ROOT / "sources" / filename, source=url, revision=revision))
    df_sources = {"hdf5": (SOURCES["hdf5"][0], "v0 (2018_03_27)"),
                  "desy_hdf5": (DESY, "v0"),
                  "parquet": (SOURCES["parquet"][0], HF_REV)}
    for format_name, (url, revision) in df_sources.items():
        for path in sorted((ROOT / "data" / "ranges" / format_name).glob("*.part")):
            files.append(file_info(path, source=url, revision=revision, inclusive_range=path.stem))
    for filename, kind, interval in (("test_footer_tail.part", "parquet", "508996728-508996735"),
                                     ("zenodo_header.part", "hdf5", "0-7")):
        url, revision = df_sources[kind]
        files.append(file_info(ROOT / "tmp" / filename, source=url, revision=revision, inclusive_range=interval))
    files.append(file_info(ROOT / "data" / "test_pilot_raw.parquet",
                           source="Local selected columns from Zenodo HDF5 pilot windows"))
    files.append(file_info(ROOT / "data" / "test_pilot_processed.h5",
                           source="Local field computation using pinned TopData preprocessing"))
    packages = []
    for cached in sorted((ROOT / "cache" / "http-v2").rglob("*.body")):
        if not zipfile.is_zipfile(cached):
            continue
        with zipfile.ZipFile(cached) as wheel:
            descriptions = [member.split("/")[0] for member in wheel.namelist() if member.count("/") == 1 and member.endswith(".dist-info/WHEEL")]
        for dist in descriptions:
            name, version = dist.removesuffix(".dist-info").rsplit("-", 1)
            if name == "torch":
                registry = "https://download.pytorch.org/whl/cpu/torch/"
            else:
                # PyTorch's index also proxies dependency wheels. Both indexes appear in the pip logs.
                registry = f"https://pypi.org/project/{name}/{version}/"
            packages.append(file_info(cached, name=name, version=version, registry=registry))
    info = {
        "files": files,
        "pip_cached_wheel_archives": packages,
        "pip_installed": sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()),
        "remote_complete_file_checksums": {
            "Zenodo": {"format": "MD5", "digest": "13163479dee30a5fe546e4536cc3d04d",
                       "bytes": 347849376, "verified_whole_file": False},
            "HuggingFace": {"format": "SHA256 LFS OID",
                            "digest": "5948e80742f9e9eae9fdfc72be9c8c786bb6bdf6acedaeddebeb56c4da9e667e",
                            "bytes": 508996736, "verified_whole_file": False},
        },
    }
    path = ROOT / "logs" / "provenance.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Verified {len(entries.keys() & {p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob('*') if p.is_file()})} pinned files.")
    print(f"Recorded {len(files)} source/local files and {len(packages)} cached wheels.")


if __name__ == "__main__":
    main()


