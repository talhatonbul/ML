"""Extract evidence locations, never publish article text or private notes."""
import re
import random
import subprocess
import urllib.request
from collections import Counter

AXES = {
    "question": {"gap": r"discrepanc|unexplained|not investigated|unexpected|degrad",
                 "assumption": r"\bassum|neglect|approximat", "shift": r"systematic|dependen|pile.?up"},
    "access": {"data": r"open data|zenodo|publicly available|kaggle|hepdata",
               "code": r"github|gitlab|source code", "weights": r"pre.?trained|model weights|checkpoint"},
    "behavior": {"inputs": r"input (feature|variable)|preprocess|representation",
                 "subgroup": r"as a function of|in bins|versus|misidentif",
                 "ablation": r"ablation|removing|without the|feature importance"},
    "comparison": {"baseline": r"baseline|compared (to|with)|benchmark",
                   "generator": r"pythia|herwig|sherpa", "check": r"cross.check|validation|control region"},
}
TAGS = {
    "models": {"BDT":r"\bbdt|boosted (decision|tree)|xgboost", "GNN":r"\bgnn|graph neural",
               "DNN":r"\bdnn|deep neural", "CNN":r"\bcnn|convolutional", "AE":r"autoencoder",
               "Transformer":r"transformer|attention", "GBR":r"\bgbr|gradient boost"},
    "datasets": {k:re.escape(k) for k in ("JetClass","TrackML","HiggsML","Open Data","CaloChallenge","Zenodo","HepData","JetNet")},
    "metrics": {"AUC":r"\bauc\b|area under", "efficiency":r"efficien", "resolution":r"resolution",
                "rejection":r"rejection", "error":r"rmse|mean squared|uncertaint"},
    "experiments": {k:r"\b"+k+r"\b" for k in ("ATLAS","CMS","ALICE","LHCb")},
}

def pdf(ax):
    if not re.fullmatch(r"\d{4}\.\d{4,5}", ax):
        return []
    with urllib.request.urlopen("https://arxiv.org/pdf/"+ax, timeout=12) as res:
        data = res.read(12000001)
    if not data.startswith(b"%PDF") or len(data)>12000000:
        return []
    out = subprocess.run(["pdftotext","-f","1","-l","40","-","-"], input=data,
                         capture_output=True, check=True, timeout=10)
    return out.stdout.decode("utf8","replace").split("\f")[:40]

def analyze(title, abstract, pages):
    loc, labels = {}, {}
    scope = "title"
    for page, raw in [("title",title),("abstract",abstract),*enumerate(pages,1)]:
        body = " ".join(raw.split())[:18000]
        if not body:
            continue
        if isinstance(page,int) and len(body)<80:
            continue
        scope = "pdf" if isinstance(page,int) else page
        for group, rules in {**AXES, **TAGS}.items():
            for label, regex in rules.items():
                if re.search(regex,body,re.I):
                    labels.setdefault(group,set()).add(label)
                    places = loc.setdefault(label,[])
                    if len(places)<4:
                        places.append(page)
        if isinstance(page,int):
            for caption in re.findall(r"\b(?:Fig(?:ure)?\.?|Table)\s+\d+[a-z]?\s*[:.]",body,re.I):
                if len(loc)<65:
                    loc.setdefault(caption.strip(),[page])
    scores = {k:len(labels.get(k,())) for k in AXES}
    scores["coverage"] = {"title":0,"abstract":1,"pdf":2}[scope]
    return dict(scope=scope,axes=scores,groups={k:sorted(v) for k,v in labels.items()},locations=loc)

def sample(cards, size, seed, missed=()):
    """Feedback is optional and stays local. Reserve audits before priority picks."""
    rng = random.Random(seed)
    left = list(cards)
    rng.shuffle(left)
    n = min(size,len(left))
    choices = []
    def axes(c):
        return c["axes"]
    def total(c):
        return sum(v for k,v in axes(c).items() if k!="coverage")
    def tags(c):
        return set(c["topics"]+c["groups"].get("models",[]))
    boost = set().union(*(tags(c) for c in left if c["url"] in missed))
    freq = Counter()
    weights = {"priority":40,"specialist":20,"diversity":15,"incomplete":10,"audit":15}
    counts = {k:n*v//100 for k,v in weights.items()}
    for k in sorted(weights,key=lambda k:n*weights[k]%100,reverse=True)[:n-sum(counts.values())]:
        counts[k]+=1
    for lane in ("audit","incomplete","specialist","priority","diversity"):
        for i in range(counts[lane]):
            if lane=="audit":
                pick = rng.choice(sorted(left,key=total)[:max(1,(len(left)+2)//3)])
            elif lane=="incomplete":
                pick = min(left,key=lambda c:axes(c)["coverage"])
            elif lane=="specialist":
                pick = max(left,key=lambda c:(axes(c)[list(AXES)[i%4]],-total(c)))
            elif lane=="priority":
                pick = max(left,key=lambda c:(total(c)+2*bool(tags(c)&boost),axes(c)["coverage"]))
            else:
                pick = max(left,key=lambda c:sum(1/(1+freq[t]) for t in tags(c)))
            left.remove(pick)
            freq.update(tags(pick))
            choices.append(dict(lane=lane,url=pick["url"]))
    return choices
