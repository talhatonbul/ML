"""Compare downloaded Zenodo HDF5 bytes against the authors' DESY test file."""

import json

from fetch_data import ROOT, SOURCES, TestRanges

DESY = "https://desycloud.desy.de/index.php/s/llbX3zpLhazgPJ6/download?path=%2F&files=test.h5"


def main():
    SOURCES["desy_hdf5"] = DESY, SOURCES["hdf5"][1]
    source = json.loads((ROOT / "logs" / "hdf5_ranges.json").read_text())
    comparisons = []
    with TestRanges("hdf5") as zenodo, TestRanges("desy_hdf5") as desy:
        try:
            for item in sorted(source["ranges"], key=lambda x: x["start"]):
                start = item["start"]
                a = zenodo.get_block(start)
                b = desy.get_block(start)
                comparisons.append({"start": start, "end": item["end"], "bytes": len(a), "same": a == b})
                print(comparisons[-1], flush=True)
        finally:
            desy.record()
            (ROOT / "logs" / "desy_range_comparison.json").write_text(
                json.dumps({"desy_url": DESY, "zenodo_url": source["url"],
                            "compared_bytes": sum(x["bytes"] for x in comparisons),
                            "compared_ranges": comparisons,
                            "all_zenodo_pilot_ranges_matched": len(comparisons) == len(source["ranges"])
                            and all(x["same"] for x in comparisons)}, indent=2)
            )


if __name__ == "__main__":
    main()

