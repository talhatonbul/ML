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
    with urllib.request.urlopen(req, timeout=12) as res:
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

import argparse
import random
import signal
from evidence import analyze, pdf, sample

class Deadline(BaseException):
    pass

def stop(*args):
    raise Deadline()

def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(path)

def scan(limit, minutes, mode, root, seed):
    if not 1 <= limit <= 200 or not 1 <= minutes <= 30:
        raise ValueError("Use 1–200 papers and 1–30 minutes")
    pool = root/"pool.json"
    index = root/"evidence.json"
    rows = json.loads(pool.read_text("utf8")) if pool.exists() else []
    cards = json.loads(index.read_text("utf8")) if index.exists() else {}
    rng = random.Random(seed)
    backlog = [r for r in rows if r["url"] not in cards]
    rng.shuffle(backlog)
    retry = [r for r in rows if r["url"] in cards and cards[r["url"]]["scope"]!="pdf"]
    rng.shuffle(retry)
    known = {v for r in rows for v in (r["arxiv"],r["doi"]) if v}
    fresh, batch = [], []
    topics = list(TOPICS)
    rng.shuffle(topics)
    start = time.monotonic()
    end = start+minutes*60
    def check():
        if time.monotonic()>=end:
            stop()
    def discover():
        for topic in topics:
            for source in ("arxiv","inspire"):
                check()
                time.sleep(4)
                try:
                    before = len(fresh)
                    for rec in fetch(TOPICS[topic],source,rng.choice([1,1,2,3,4,5,6,7,8])):
                        check()
                        item = []
                        if not merge(item,topic,rec):
                            continue
                        r = item[0]
                        ids = {r["arxiv"],r["doi"]}-{""}
                        if ids & known:
                            continue
                        known.update(ids)
                        fresh.append((r,rec[3]))
                        if len(fresh)>=limit or len(fresh)-before>=(limit+4)//5:
                            break
                    if len(fresh)>before:
                        break
                except Exception as exc:
                    print("Metadata unavailable",topic,source,type(exc).__name__)
            if len(fresh)>=limit or time.monotonic()-start>minutes*15:
                break
    def process(r,abstract,new):
        check()
        pages = []
        if r["arxiv"]:
            try:
                time.sleep(4)
                check()
                pages = pdf(r["arxiv"])
            except Exception as exc:
                print("PDF unavailable",r["arxiv"],type(exc).__name__)
        item = analyze(r["title"],abstract,pages)
        check()
        url = r["url"]
        if url in cards and cards[url]["axes"]["coverage"]>=item["axes"]["coverage"]:
            item = cards[url]
        item.update(url=url,topics=r["topics"],title=r["title"])
        if new:
            rows.append(r)
        cards[url]=item
        batch.append(item)
        print(len(batch),url,item["scope"],flush=True)
    alarm = hasattr(signal,"setitimer")
    reason = "available records exhausted"
    try:
        if alarm:
            signal.signal(signal.SIGALRM,stop)
            signal.setitimer(signal.ITIMER_REAL,minutes*60)
        if mode!="pool":
            discover()
        if mode=="new":
            backlog = retry = []
        while len(batch)<limit and (fresh or backlog or retry):
            if fresh and (not backlog or len(batch)%2==0):
                r,abstract=fresh.pop(0)
                process(r,abstract,True)
            else:
                process((backlog or retry).pop(),"",False)
        if len(batch)==limit:
            reason="paper limit"
    except Deadline:
        reason="time limit"
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL,0)
    if not batch:
        raise SystemExit("No completed papers. Files preserved. Check network or change mode.")
    rows.sort(key=lambda r:r["url"])
    queue = sample(batch,min(100,max(10,(len(batch)+1)//2)),seed)
    report = dict(stop=reason,processed=len(batch),pdf_count=sum(c["scope"]=="pdf" for c in batch),
                  pool_size=len(rows),queue=[dict(entry,**{k:cards[entry["url"]][k] for k in ("title","topics","scope","axes","groups")}) for entry in queue])
    save(pool,rows)
    save(index,cards)
    save(root/"queue.json",report)
    print({k:v for k,v in report.items() if k!="queue"})
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=50)
    parser.add_argument("--minutes",type=int,default=10)
    parser.add_argument("--mode",choices=["mixed","pool","new"],default="mixed")
    args=parser.parse_args()
    scan(args.limit,args.minutes,args.mode,POOL.parent,time.time_ns())
