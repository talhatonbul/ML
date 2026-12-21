"""Independent public bibliography. Python 3.10+, standard library."""
import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

POOL = Path(__file__).with_name("pool.json")
TOPICS = {
    "higgs": ["Higgs", "systematic uncertainties"],
    "jets": ["jet tagging", "flavour tagging", "quark gluon"],
    "reconstruction": ["particle identification", "tracking", "particle flow", "calibration"],
    "trigger": ["trigger", "anomaly detection"],
    "simulation": ["fast simulation", "reweighting", "unfolding"],
}
CONTEXT = ["LHC", "ATLAS", "CMS", "LHCb", "ALICE", "HL-LHC"]
ML = ["machine learning", "neural network", "deep learning", "boosted decision", "transformer"]
SIGNALS = {
    "data": r"open data|publicly available|zenodo|open.source|github",
    "comparison": r"dependen|systematic|uncertaint|robust|bias|mismodell|discrepanc",
    "control": r"ablation|benchmark|baseline|validation|efficien|misidentification",
}

def request(url, params):
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "LHC-literature-pool/1.0 (github.com/talhatonbul/ML)"})
    with urllib.request.urlopen(req, timeout=25) as res:
        return res.read(8000000)

def query(field, terms):
    return "(" + " OR ".join(f'{field}:"{term}"' for term in terms) + ")"

def fetch(terms, source, page):
    groups = (CONTEXT, ML, terms)
    if source == "inspire":
        q = " AND ".join(query("abstract", g) for g in groups)
        raw = request("https://inspirehep.net/api/literature",
                      dict(q=q, size=30, page=page, sort="mostrecent",
                           fields="titles,abstracts,arxiv_eprints,dois"))
        for hit in json.loads(raw)["hits"]["hits"]:
            m = hit["metadata"]
            ax = next((x["value"] for x in m.get("arxiv_eprints", [])), "")
            doi = next((x["value"] for x in m.get("dois", [])
                        if x.get("material", "publication") == "publication"), "")
            yield ax, doi, m["titles"][0]["title"], " ".join(x["value"] for x in m.get("abstracts", []))
    else:
        q = " AND ".join(query("abs", g) for g in groups)
        raw = request("https://export.arxiv.org/api/query",
                      dict(search_query=q, start=(page-1)*30, max_results=30,
                           sortBy="submittedDate", sortOrder="descending"))
        for entry in ET.fromstring(raw).findall("{*}entry"):
            def field(name):
                return entry.findtext("{*}" + name) or ""
            yield field("id").split("/abs/")[-1], field("doi"), field("title"), field("summary")

def merge(rows, topic, record):
    ax, doi, title, abstract = record
    ax = re.sub(r"v\d+$", "", ax.strip())
    doi = doi.strip().lower()
    if not re.fullmatch(r"\d{4}\.\d{4,5}", ax):
        ax = ""
    if not re.fullmatch(r"10\.\d{4,9}/[^\s?#]+", doi):
        doi = ""
    title = " ".join(title.split())[:400]
    if not (ax or doi) or not title:
        return False
    matches = [r for r in rows if (ax and r["arxiv"] == ax) or (doi and r["doi"] == doi)]
    if any((ax and r["arxiv"] and r["arxiv"] != ax) or
           (doi and r["doi"] and r["doi"] != doi) for r in matches):
        print("Check ambiguous identifiers", ax, doi)
        return False
    topics = {topic}
    signals = {k for k, pattern in SIGNALS.items() if re.search(pattern, title+" "+abstract, re.I)}
    for r in matches:
        topics.update(r["topics"])
        signals.update(r["signals"])
        ax, doi = ax or r["arxiv"], doi or r["doi"]
        title = r["title"]
        rows.remove(r)
    url = "https://arxiv.org/abs/"+ax if ax else "https://doi.org/"+doi
    rows.append(dict(title=title, url=url, arxiv=ax, doi=doi,
                     topics=sorted(topics), signals=sorted(signals)))
    return True

def main():
    rows = json.loads(POOL.read_text("utf8")) if POOL.exists() else []
    page = 2 + dt.date.today().toordinal() % 8
    success = 0
    for topic, terms in TOPICS.items():
        for p in (1, page):
            for source in ("inspire", "arxiv"):
                time.sleep(4)
                try:
                    count = sum(merge(rows, topic, rec) for rec in fetch(terms, source, p))
                except Exception as err:
                    print("::warning::", topic, source, type(err).__name__)
                    continue
                print(topic, p, source, count)
                if count:
                    success += count
                    break
    if not success:
        raise SystemExit("No valid metadata. Existing pool preserved.")
    rows.sort(key=lambda r: r["url"])
    tmp = POOL.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    tmp.replace(POOL)
    print("Unique records:", len(rows))

if __name__ == "__main__":
    main()
