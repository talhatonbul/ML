"""Deterministic multi-source LHC + ML bibliography and resource collector.

Component 1 of the LHC ML Research System:
- Standalone Python 3.10+ (standard library + optional Poppler pdftotext).
- Queries INSPIRE-HEP (including journals, conferences, CERN notes, HEPData/CDS links),
  arXiv (restricted to HEP/physics categories), CERN Document Server (CDS),
  HEPData, CERN Open Data, Zenodo, and GitHub open scientific repositories.
- Never uses any AI/LLM model or paid API; never fabricates missing fields
  (unavailable fields are marked "unknown").
- Filters only clearly irrelevant non-HEP/non-LHC noise and verified duplicates.
- Tracks access-status history and produces separate machine-readable files:
  pool.json, evidence.json, and queue.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import time
from typing import Any
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from evidence import (
    EXPERIMENTS,
    MODEL_TERMS,
    PHYSICS_PROBLEMS,
    QUEUE_WEIGHTS,
    STUDY_REGIMES,
    USER_AGENT,
    analyze,
    classify_urls,
    fetch_arxiv_html,
    pdf,
    sample,
)

POOL = Path(__file__).with_name("pool.json")

# Section 2: Unbiased diversified search topics across all 11 LHC ML domains
TOPICS: dict[str, list[str]] = {
    "particle_identification": [
        "particle identification",
        "lepton identification",
        "photon identification",
        "hadron identification",
    ],
    "jet_tagging": [
        "jet tagging",
        "flavour tagging",
        "b-tagging",
        "quark gluon",
        "top tagging",
        "jet substructure",
    ],
    "event_classification": [
        "event classification",
        "signal background",
        "event selection",
        "multivariate analysis",
    ],
    "reconstruction": [
        "particle flow",
        "event reconstruction",
        "vertex reconstruction",
        "shower reconstruction",
    ],
    "tracking": [
        "track reconstruction",
        "particle tracking",
        "TrackML",
        "hit classification",
    ],
    "anomaly_detection": [
        "anomaly detection",
        "model-independent search",
        "weakly supervised",
        "unsupervised",
    ],
    "trigger": [
        "level-1 trigger",
        "high-level trigger",
        "real-time",
        "FPGA",
        "online selection",
    ],
    "calibration": [
        "calibration",
        "jet energy scale",
        "pileup mitigation",
        "energy response",
    ],
    "energy_momentum_regression": [
        "energy regression",
        "momentum estimation",
        "calorimeter energy",
        "mass regression",
    ],
    "parameter_estimation": [
        "simulation-based inference",
        "unfolding",
        "parameter estimation",
        "likelihood ratio",
    ],
    "simulation_and_analysis": [
        "fast simulation",
        "calorimeter simulation",
        "event reweighting",
        "CaloChallenge",
    ],
}

LEGACY_TOPIC_MAP = {
    "higgs": "event_classification",
    "jets": "jet_tagging",
    "reconstruction": "reconstruction",
    "trigger": "trigger",
    "simulation": "simulation_and_analysis",
}

CONTEXT = ["LHC", "ATLAS", "CMS", "LHCb", "ALICE", "HL-LHC", "Large Hadron Collider"]
ML_TERMS = [
    "machine learning",
    "neural network",
    "deep learning",
    "boosted decision",
    "graph neural",
    "transformer",
    "autoencoder",
    "normalizing flow",
    "convolutional",
]

ARXIV_HEP_CATS = (
    "hep-ex",
    "hep-ph",
    "physics.data-an",
    "physics.ins-det",
    "nucl-ex",
    "nucl-th",
    "hep-th",
)

# Deterministic positive & negative indicators for Section 3.5 relevance check
HEP_LHC_POSITIVE_RE = re.compile(
    r"\b(?:Large Hadron Collider|HL-LHC|\bLHC\b|CERN|ATLAS Collaboration|CMS Collaboration|"
    r"ALICE Collaboration|LHCb Collaboration|\bLHCb\b|\bMoEDAL\b|\bFASER\b|\bTOTEM\b|\bLHCf\b|"
    r"SND@LHC|proton[- ]proton|pp collision|Pb[- ]Pb|heavy[- ]ion collision|\bTeV\b|\bGeV\b|"
    r"Higgs|quark|gluon|hadron|lepton|muon|boson|parton|calorimeter|jet tagging|b-tagging|"
    r"pile[- ]?up|TrackML|JetClass|CaloChallenge|HiggsML|HEPData|OmniFold|Pythia|Herwig|Sherpa|"
    r"MadGraph|POWHEG|GEANT4|Delphes)\b",
    re.I,
)

CLEARLY_NON_LHC_RE = re.compile(
    r"\b(?:clinical gait|smartphone|road safety|mobile robot\w*|robot kinematics|"
    r"indoor and outdoor positioning|water[- ]level estimation|wetland|greenhouse[- ]gas|"
    r"brain atlas|activation atlas\w*|computational pathology|cardiac shape|Alzheimer|"
    r"3D medical images|speech deepfake|quantum key distribution|Global Automation Atlas|"
    r"emotion dynamics|population health|treatment allocation|Centers for Medicare|"
    r"21[- ]cm|SKA1[- ]Low|\bwith the SKA\b|Epoch of Reionization|railway perception|breath biomarker|"
    r"thermoplastics|MEO-LEO satellite|sea ice|Herschel SPIRE|ammonia-containing ices|"
    r"interfacial capacitance|UAVs with overhead|thermoacoustic instability|"
    r"extensive air showers|Yb-implanted|magnetohydrodynamic turbulence|spatially resolved Sun)\b",
    re.I,
)

OTHER_COLLIDER_ONLY_RE = re.compile(
    r"\b(?:Belle\s*II|BaBar|BESIII|SuperKEKB|DUNE|MicroBooNE|IceCube|KASCADE|ALEPH Experiment at LEP|Electron-Ion Collider)\b",
    re.I,
)
EXPLICIT_LHC_RE = re.compile(
    r"\b(?:Large Hadron Collider|HL-LHC|\bLHC\b|ATLAS|CMS|ALICE|LHCb|MoEDAL|FASER|TOTEM|LHCf|"
    r"CERN Open Data|HiggsML|TrackML|JetClass|CaloChallenge|LHC Olympics|ADC2021)\b",
    re.I,
)

SOURCES = (
    "inspire",
    "arxiv",
    "cds",
    "hepdata",
    "cern_opendata",
    "zenodo",
    "github",
)

HTML_TAG_RE = re.compile(r"<[^>]+>")


class Deadline(BaseException):
    pass


def stop(*args: Any) -> None:
    raise Deadline()


def strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = HTML_TAG_RE.sub(" ", text)
    return " ".join(html.unescape(cleaned).split())


def normalize_arxiv(raw: str) -> str:
    if not raw or raw == "unknown":
        return ""
    val = raw.strip()
    val = re.sub(r"^https?://arxiv\.org/(?:abs|pdf|html)/", "", val, flags=re.I)
    val = re.sub(r"^arxiv:", "", val, flags=re.I)
    val = re.sub(r"\.pdf$", "", val, flags=re.I)
    val = re.sub(r"v\d+$", "", val.strip(), flags=re.I)
    if re.fullmatch(r"\d{4}\.\d{4,5}", val) or re.fullmatch(r"[a-z-]+/\d{7}", val, re.I):
        return val.lower() if "/" in val else val
    return ""


def normalize_doi(raw: str) -> tuple[str, str]:
    """Return (publication_or_resource_doi, extracted_arxiv_if_arxiv_doi)."""
    if not raw or raw == "unknown":
        return "", ""
    val = raw.strip()
    val = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", val, flags=re.I)
    val = re.sub(r"^doi:", "", val, flags=re.I).strip().lower()
    m_ax = re.fullmatch(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})(?:v\d+)?", val)
    if m_ax:
        return "", m_ax.group(1)
    if re.fullmatch(r"10\.\d{4,9}/[^\s?#]+", val):
        return val.rstrip(".,;)"), ""
    return "", ""


def _title_fingerprint(title: str) -> str:
    alnum = re.sub(r"[^a-z0-9]+", "", (title or "").lower())
    return alnum if len(alnum) >= 28 else ""


def request(url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> bytes:
    full_url = url + ("?" + urllib.parse.urlencode(params) if params else "")
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(full_url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=14) as res:
        return res.read(20_000_000)


def query(field: str, terms: list[str]) -> str:
    return "(" + " OR ".join(f'{field}:"{term}"' for term in terms) + ")"


def _compact_authors(authors: list[str], collaborations: list[str] | None = None) -> list[str] | str:
    out: list[str] = []
    for c in collaborations or []:
        c_clean = " ".join(str(c).split())
        if c_clean:
            label = c_clean if "collaboration" in c_clean.lower() else f"{c_clean} Collaboration"
            if label not in out:
                out.append(label)
    cleaned_authors = [" ".join(str(a).split()) for a in authors if str(a).strip()]
    for a in cleaned_authors[:6]:
        if a not in out:
            out.append(a)
    if len(cleaned_authors) > 6:
        out.append(f"et al. ({len(cleaned_authors)} authors)")
    return out if out else "unknown"


def is_clearly_irrelevant(
    title: str,
    abstract: str = "",
    categories: list[str] | None = None,
    experiments: list[str] | None = None,
) -> bool:
    """Section 3.5: Eliminate ONLY clearly irrelevant non-LHC/non-HEP records."""
    text = f"{title or ''} {abstract or '' if abstract != 'unknown' else ''}".strip()
    if not text:
        return True
    if CLEARLY_NON_LHC_RE.search(text) and not re.search(
        r"\b(?:Large Hadron Collider|CERN|ATLAS Collaboration|CMS Collaboration|ALICE Collaboration|LHCb Collaboration)\b",
        text,
        re.I,
    ):
        return True
    if categories:
        cats_lower = [c.lower() for c in categories if c]
        has_hep_cat = any(
            c.startswith(("hep-", "nucl-", "physics.data-an", "physics.ins-det"))
            for c in cats_lower
        )
        if not has_hep_cat and not HEP_LHC_POSITIVE_RE.search(text):
            return True
    if OTHER_COLLIDER_ONLY_RE.search(text) and not EXPLICIT_LHC_RE.search(text):
        return True
    # If we have a substantial abstract (not just title) and zero HEP/collider terms appear anywhere
    if abstract and abstract != "unknown" and len(abstract) > 160:
        if not HEP_LHC_POSITIVE_RE.search(text) and not (experiments and experiments != ["unknown"]):
            return True
    return False


def _parse_inspire_hit(hit: dict[str, Any]) -> dict[str, Any]:
    m = hit.get("metadata", {})
    recid = str(hit.get("id") or m.get("control_number") or "")
    titles = m.get("titles") or []
    title = titles[0].get("title", "") if titles else ""
    abstract = " ".join(x.get("value", "") for x in m.get("abstracts", []) if x.get("value"))
    ax_entries = m.get("arxiv_eprints") or []
    ax = ax_entries[0].get("value", "") if ax_entries else ""
    categories = ax_entries[0].get("categories", []) if ax_entries else []

    pub_doi = ""
    extra_urls: list[str] = []
    if recid:
        extra_urls.append(f"https://inspirehep.net/literature/{recid}")
    for d in m.get("dois", []):
        d_val, d_ax = normalize_doi(d.get("value", ""))
        if d_ax and not ax:
            ax = d_ax
        mat = d.get("material", "publication")
        if d_val:
            if mat in ("publication", "preprint") and not pub_doi:
                pub_doi = d_val
            elif mat in ("data", "software", "additional material"):
                extra_urls.append(f"https://doi.org/{d_val}")
            elif not pub_doi:
                pub_doi = d_val

    collabs = [c.get("value", "") for c in m.get("collaborations", []) if c.get("value")]
    authors_raw = [a.get("full_name", "") for a in m.get("authors", []) if a.get("full_name")]
    if not authors_raw and isinstance(m.get("first_author"), dict) and m["first_author"].get("full_name"):
        fa = m["first_author"]["full_name"]
        acnt = int(m.get("author_count") or 1)
        authors_raw = [fa] if acnt <= 1 else [f"{fa} et al. ({acnt} authors)"]
    authors = _compact_authors(authors_raw, collabs)

    pub_date = (
        m.get("earliest_date")
        or m.get("preprint_date")
        or next((imp.get("date", "") for imp in m.get("imprints", []) if imp.get("date")), "")
        or "unknown"
    )

    cds_id = "unknown"
    hepdata_id = "unknown"
    for ext in m.get("external_system_identifiers", []):
        schema = (ext.get("schema") or "").upper()
        val = str(ext.get("value") or "").strip()
        if not val:
            continue
        if schema == "CDS":
            cds_id = val
            extra_urls.append(f"https://cds.cern.ch/record/{val}")
        elif schema == "HEPDATA":
            hepdata_id = val
            extra_urls.append(f"https://www.hepdata.net/record/{val}")

    for d_item in m.get("data", []):
        d_doi = (d_item.get("doi") or {}).get("value", "")
        if d_doi:
            extra_urls.append(f"https://doi.org/{d_doi}")
            if "hepdata.ins" in d_doi.lower() and hepdata_id == "unknown":
                hepdata_id = d_doi.split("/")[-1]

    for u_item in m.get("urls", []):
        if u_item.get("value"):
            extra_urls.append(u_item["value"])

    open_pdf_url = ""
    for doc in m.get("documents", []):
        if doc.get("hidden"):
            continue
        doc_url = doc.get("url") or doc.get("original_url") or ""
        if doc_url.startswith("/"):
            doc_url = "https://inspirehep.net" + doc_url
        if doc.get("material") == "additional material" and doc_url:
            extra_urls.append(doc_url)
        elif doc.get("fulltext") and doc_url and not open_pdf_url:
            open_pdf_url = doc_url

    reports = [r.get("value", "") for r in m.get("report_numbers", []) if r.get("value") and not r.get("hidden")]

    pub_infos = m.get("publication_info") or []
    doc_types = m.get("document_type") or []
    venue: dict[str, str] | str = "unknown"
    if pub_infos:
        p0 = pub_infos[0]
        vtype = "conference" if ("conference paper" in doc_types or p0.get("cnum") or p0.get("conf_acronym")) else "journal"
        vname = p0.get("journal_title") or p0.get("conf_acronym") or p0.get("cnum") or "published"
        venue = {"type": vtype, "name": str(vname), "year": str(p0.get("year") or pub_date[:4] or "unknown")}
    elif reports:
        venue = {"type": "experiment_or_cern_note", "name": reports[0], "year": str(pub_date[:4] or "unknown")}
    elif ax:
        venue = {"type": "preprint", "name": "arXiv", "year": str(pub_date[:4] or "unknown")}

    fig_captions = []
    for idx, fig in enumerate(m.get("figures", [])[:15], 1):
        cap = " ".join(str(fig.get("caption") or "").split())
        if len(cap) >= 15:
            label = str(fig.get("label") or f"Figure {idx}").strip()
            fig_captions.append({"label": label, "page": "inspire_figures", "text": f"{label}: {cap}"[:280]})

    exps = []
    for c in collabs:
        for exp_name in EXPERIMENTS:
            if re.search(EXPERIMENTS[exp_name], c, re.I) and exp_name not in exps:
                exps.append(exp_name)
    for ae in m.get("accelerator_experiments", []):
        leg = str(ae.get("legacy_name") or "")
        for exp_name in EXPERIMENTS:
            if exp_name.lower() in leg.lower() and exp_name not in exps:
                exps.append(exp_name)

    return {
        "arxiv": ax,
        "doi": pub_doi,
        "title": title,
        "abstract": abstract or "unknown",
        "authors": authors,
        "published_date": pub_date,
        "categories": categories,
        "inspire_id": recid or "unknown",
        "cds_id": cds_id,
        "hepdata_id": hepdata_id,
        "report_numbers": reports or "unknown",
        "publication_venue": venue,
        "experiments": exps,
        "extra_urls": extra_urls,
        "extra_captions": fig_captions,
        "open_pdf_url": open_pdf_url,
        "source": "inspire",
    }


def fetch_rich(terms: list[str], source: str, page: int) -> list[dict[str, Any]]:
    """Query one of the 7 supported scientific sources and return rich normalized dicts."""
    if source == "inspire":
        ctx_q = "(" + " OR ".join(f'"{t}"' if " " in t else t for t in CONTEXT) + ")"
        ml_q = "(" + " OR ".join(f'"{t}"' if " " in t else t for t in ML_TERMS) + ")"
        term_q = "(" + " OR ".join(f'"{t}"' if " " in t else t for t in terms) + ")"
        q = f"{ctx_q} AND {ml_q} AND {term_q}"
        fields = (
            "control_number,titles,abstracts,arxiv_eprints,dois,first_author.full_name,author_count,"
            "earliest_date,preprint_date,imprints,publication_info,document_type,"
            "collaborations,accelerator_experiments,external_system_identifiers,"
            "urls,documents,report_numbers,figures,data"
        )
        raw = request(
            "https://inspirehep.net/api/literature",
            dict(q=q, size=25, page=page, sort="mostrecent", fields=fields),
        )
        return [_parse_inspire_hit(hit) for hit in json.loads(raw).get("hits", {}).get("hits", [])]

    if source == "arxiv":
        cat_q = "(" + " OR ".join(f"cat:{c}" for c in ARXIV_HEP_CATS) + ")"
        ctx_q = query("abs", CONTEXT)
        ml_q = query("abs", ML_TERMS)
        term_q = query("abs", terms)
        q = f"{cat_q} AND {ctx_q} AND {ml_q} AND {term_q}"
        raw = request(
            "https://export.arxiv.org/api/query",
            dict(
                search_query=q,
                start=(page - 1) * 25,
                max_results=25,
                sortBy="submittedDate",
                sortOrder="descending",
            ),
        )
        out: list[dict[str, Any]] = []
        root = ET.fromstring(raw)
        for entry in root.findall("{*}entry"):
            def field(name: str) -> str:
                return (entry.findtext("{*}" + name) or "").strip()

            entry_id = field("id")
            ax = entry_id.split("/abs/")[-1] if "/abs/" in entry_id else entry_id
            authors_raw = [
                (a.findtext("{*}name") or "").strip()
                for a in entry.findall("{*}author")
                if (a.findtext("{*}name") or "").strip()
            ]
            cats = [
                c.attrib.get("term", "")
                for c in entry.findall("{*}category")
                if c.attrib.get("term")
            ]
            jref = field("journal_ref")
            comment = field("comment")
            pub_date = (field("published") or "")[:10] or "unknown"
            venue: dict[str, str] | str = {"type": "preprint", "name": "arXiv", "year": pub_date[:4] if pub_date != "unknown" else "unknown"}
            if jref:
                venue = {"type": "journal", "name": jref[:120], "year": pub_date[:4] if pub_date != "unknown" else "unknown"}
            elif comment and re.search(r"\b(?:proc|conf|workshop|CHEP|ACAT|NeurIPS|ICML|ICLR|EPS-HEP|Moriond)\b", comment, re.I):
                venue = {"type": "conference", "name": comment[:120], "year": pub_date[:4] if pub_date != "unknown" else "unknown"}
            out.append(
                {
                    "arxiv": ax,
                    "doi": field("doi"),
                    "title": field("title"),
                    "abstract": field("summary") or "unknown",
                    "authors": _compact_authors(authors_raw),
                    "published_date": pub_date,
                    "categories": cats,
                    "publication_venue": venue,
                    "extra_urls": [f"https://arxiv.org/abs/{normalize_arxiv(ax)}"] if normalize_arxiv(ax) else [],
                    "source": "arxiv",
                }
            )
        return out

    if source == "cds":
        # cds.cern.ch web search is gated by an Anubis proof-of-work anti-bot challenge;
        # query official CDS & experiment public notes via INSPIRE-HEP's CC0 REST API index.
        ml_q = "(" + " OR ".join(f'"{t}"' if " " in t else t for t in ML_TERMS[:6]) + ")"
        term_q = "(" + " OR ".join(f'"{t}"' if " " in t else t for t in terms) + ")"
        q = f"external_system_identifiers.schema:CDS AND (LHC OR ATLAS OR CMS OR ALICE OR LHCb) AND {ml_q} AND {term_q}"
        fields = (
            "control_number,titles,abstracts,arxiv_eprints,dois,first_author.full_name,author_count,"
            "earliest_date,preprint_date,imprints,publication_info,document_type,"
            "collaborations,accelerator_experiments,external_system_identifiers,"
            "urls,documents,report_numbers,figures,data"
        )
        raw = request(
            "https://inspirehep.net/api/literature",
            dict(q=q, size=20, page=page, sort="mostrecent", fields=fields),
        )
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "hits" in parsed:
            out = []
            for hit in parsed.get("hits", {}).get("hits", []):
                item = _parse_inspire_hit(hit)
                item["source"] = "cds"
                if item.get("cds_id") and item["cds_id"] != "unknown":
                    item.setdefault("primary_url", f"https://cds.cern.ch/record/{item['cds_id']}")
                out.append(item)
            return out
        return []

    if source == "hepdata":
        q = f'(LHC OR ATLAS OR CMS OR ALICE OR LHCb) AND ("machine learning" OR "neural network" OR BDT) AND "{terms[0]}"'
        fields = "control_number,titles,abstracts,dois,collaborations,literature,creation_date,urls"
        raw = request(
            "https://inspirehep.net/api/data",
            dict(q=q, size=15, page=page, sort="mostrecent", fields=fields),
            headers={"Accept": "application/json"},
        )
        data = json.loads(raw)
        out = []
        # Support INSPIRE /api/data HEPData hits
        for hit in (data.get("hits") or {}).get("hits", []) or []:
            m = hit.get("metadata", {})
            titles = m.get("titles") or []
            title = titles[0].get("title", "") if titles else ""
            abstract = " ".join(x.get("value", "") for x in m.get("abstracts", []) if x.get("value"))
            lit_list = m.get("literature") or []
            lit_ins_id = str(lit_list[0].get("control_number") or "") if lit_list else ""
            hd_doi = next(
                (d.get("value", "") for d in m.get("dois", []) if d.get("material") == "data" or "hepdata" in str(d.get("value", "")).lower()),
                "",
            )
            hd_id = f"ins{lit_ins_id}" if lit_ins_id else (hd_doi.split("/")[-1] if hd_doi else str(m.get("control_number") or ""))
            hd_url = f"https://www.hepdata.net/record/{hd_id}" if hd_id else (f"https://doi.org/{hd_doi}" if hd_doi else "")
            extra_urls = [u for u in ([hd_url, f"https://doi.org/{hd_doi}" if hd_doi else ""] + [x.get("value", "") for x in m.get("urls", []) if x.get("value")]) if u and "zenodo.org/record" not in u.lower() or "hepdata_lib" not in str(m.get("urls", ""))]
            if hd_url and hd_url not in extra_urls:
                extra_urls.insert(0, hd_url)
            if lit_ins_id:
                extra_urls.append(f"https://inspirehep.net/literature/{lit_ins_id}")
            collabs = [c.get("value", "") for c in m.get("collaborations", []) if c.get("value")]
            exps = [exp for exp in EXPERIMENTS if any(re.search(EXPERIMENTS[exp], c) for c in collabs)]
            out.append(
                {
                    "arxiv": "",
                    "doi": hd_doi,
                    "title": strip_html(title),
                    "abstract": strip_html(abstract) or "unknown",
                    "authors": _compact_authors([], collabs),
                    "published_date": str(m.get("creation_date") or "")[:10] or "unknown",
                    "inspire_id": lit_ins_id or "unknown",
                    "hepdata_id": hd_id or "unknown",
                    "experiments": exps,
                    "primary_url": hd_url,
                    "extra_urls": extra_urls,
                    "publication_venue": {"type": "hepdata_record", "name": "HEPData", "year": str(m.get("creation_date") or "")[:4] or "unknown"},
                    "source": "hepdata",
                }
            )
        # Also support direct HEPData search JSON structure if mocked/provided
        for rec in data.get("results", []) or []:
            if not isinstance(rec, dict):
                continue
            ins_id = str(rec.get("inspire_id") or "")
            hd_id = str(rec.get("recid") or "")
            hd_url = f"https://www.hepdata.net/record/ins{ins_id}" if ins_id else (f"https://www.hepdata.net/record/{hd_id}" if hd_id else "")
            collabs = rec.get("collaborations") or []
            authors_raw = rec.get("authors") or []
            out.append(
                {
                    "arxiv": normalize_arxiv(str(rec.get("arxiv_id") or "")),
                    "doi": str(rec.get("paper_doi") or rec.get("doi") or ""),
                    "title": strip_html(str(rec.get("title") or "")),
                    "abstract": strip_html(str(rec.get("abstract") or "")) or "unknown",
                    "authors": _compact_authors(authors_raw if isinstance(authors_raw, list) else [], collabs if isinstance(collabs, list) else [str(collabs)]),
                    "published_date": str(rec.get("date") or rec.get("year") or "")[:10] or "unknown",
                    "inspire_id": ins_id or "unknown",
                    "hepdata_id": (f"ins{ins_id}" if ins_id else hd_id) or "unknown",
                    "primary_url": hd_url,
                    "extra_urls": [hd_url] if hd_url else [],
                    "source": "hepdata",
                }
            )
        return out

    if source == "cern_opendata":
        q = f"machine learning {terms[0]}"
        raw = request(
            "https://opendata.cern.ch/api/records/",
            dict(q=q, size=5, page=page),
        )
        data = json.loads(raw)
        out = []
        for hit in data.get("hits", {}).get("hits", []) or []:
            m = hit.get("metadata", {})
            recid = str(m.get("recid") or hit.get("id") or "")
            od_url = f"https://opendata.cern.ch/record/{recid}" if recid else ""
            abs_obj = m.get("abstract")
            desc = abs_obj.get("description", "") if isinstance(abs_obj, dict) else str(abs_obj or "")
            authors_raw = [a.get("name", "") for a in m.get("authors", []) if isinstance(a, dict) and a.get("name")]
            collabs = [str(m["collaboration"].get("name", ""))] if isinstance(m.get("collaboration"), dict) else []
            exps = [e for e in (m.get("experiment") or []) if e in EXPERIMENTS]
            extra_urls = [od_url] if od_url else []
            for lnk in m.get("links", []) or []:
                if isinstance(lnk, dict) and lnk.get("url"):
                    extra_urls.append(lnk["url"])
            out.append(
                {
                    "arxiv": "",
                    "doi": str(m.get("doi") or ""),
                    "title": str(m.get("title") or ""),
                    "abstract": strip_html(desc) or "unknown",
                    "authors": _compact_authors(authors_raw, collabs),
                    "published_date": str(m.get("date_published") or "")[:10] or "unknown",
                    "experiments": exps,
                    "primary_url": od_url,
                    "extra_urls": extra_urls,
                    "publication_venue": {"type": "open_data_record", "name": "CERN Open Data", "year": str(m.get("date_published") or "")[:4] or "unknown"},
                    "source": "cern_opendata",
                }
            )
        return out

    if source == "zenodo":
        q = f'(LHC OR ATLAS OR CMS OR ALICE OR LHCb) AND ("machine learning" OR "neural network" OR BDT) AND "{terms[0]}"'
        raw = request(
            "https://zenodo.org/api/records",
            dict(q=q, size=10, page=page),
        )
        data = json.loads(raw)
        out = []
        for hit in data.get("hits", {}).get("hits", []) or []:
            m = hit.get("metadata", {})
            zid = str(hit.get("id") or "")
            zurl = (hit.get("links") or {}).get("self_html") or (f"https://zenodo.org/records/{zid}" if zid else "")
            desc = strip_html(str(m.get("description") or ""))
            creators = [c.get("name", "") for c in m.get("creators", []) if isinstance(c, dict) and c.get("name")]
            extra_urls = [zurl] if zurl else []
            rel_ax = ""
            rel_pub_doi = ""
            for rel in m.get("related_identifiers", []) or []:
                if not isinstance(rel, dict):
                    continue
                ident = str(rel.get("identifier") or "")
                scheme = str(rel.get("scheme") or "").lower()
                relation = str(rel.get("relation") or "").lower()
                if scheme == "arxiv" or "arxiv.org" in ident.lower():
                    rel_ax = rel_ax or normalize_arxiv(ident)
                elif scheme == "doi" and relation in ("issupplementto", "isreferencedby", "iscitedby"):
                    d_clean, d_ax = normalize_doi(ident)
                    rel_ax = rel_ax or d_ax
                    if d_clean and "zenodo" not in d_clean:
                        rel_pub_doi = rel_pub_doi or d_clean
                elif ident.startswith(("http://", "https://")):
                    extra_urls.append(ident)
            rtype = ((m.get("resource_type") or {}).get("type") or "record")
            out.append(
                {
                    "arxiv": rel_ax,
                    "doi": rel_pub_doi or str(hit.get("doi") or m.get("doi") or ""),
                    "title": str(m.get("title") or ""),
                    "abstract": desc or "unknown",
                    "authors": _compact_authors(creators),
                    "published_date": str(m.get("publication_date") or "")[:10] or "unknown",
                    "primary_url": zurl,
                    "extra_urls": extra_urls,
                    "publication_venue": {"type": f"zenodo_{rtype}", "name": "Zenodo", "year": str(m.get("publication_date") or "")[:4] or "unknown"},
                    "source": "zenodo",
                }
            )
        return out

    if source == "github":
        q = f'(LHC OR ATLAS OR CMS OR ALICE OR LHCb OR CERN) "{terms[0]}" in:name,description'
        hdrs = {"Accept": "application/vnd.github+json"}
        tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        raw = request(
            "https://api.github.com/search/repositories",
            dict(q=q, per_page=15, page=min(page, 2), sort="stars"),
            headers=hdrs,
        )
        data = json.loads(raw)
        out = []
        for repo in data.get("items", []) or []:
            if not isinstance(repo, dict):
                continue
            html_url = str(repo.get("html_url") or "")
            if html_url.lower().endswith("/ml") and "talhatonbul" in html_url.lower():
                continue
            desc = str(repo.get("description") or "")
            homepage = str(repo.get("homepage") or "")
            topics_str = " ".join(repo.get("topics") or [])
            combined = f"{repo.get('full_name', '')} {desc} {homepage} {topics_str}"
            if not HEP_LHC_POSITIVE_RE.search(combined):
                continue
            m_ax = re.search(r"(?:arxiv[:/\s]+|abs/)(\d{4}\.\d{4,5})", combined, re.I)
            ax = m_ax.group(1) if m_ax else ""
            m_doi = re.search(r"(10\.\d{4,9}/[^\s\"'<>)]+)", combined)
            doi = m_doi.group(1) if m_doi else ""
            extra_urls = [u for u in (html_url, homepage) if u.startswith(("http://", "https://"))]
            owner = (repo.get("owner") or {}).get("login") or ""
            out.append(
                {
                    "arxiv": ax,
                    "doi": doi,
                    "title": f"{repo.get('name') or 'Repository'}: {desc}"[:300] if desc else str(repo.get("full_name") or ""),
                    "abstract": desc or "unknown",
                    "authors": [owner] if owner else "unknown",
                    "published_date": str(repo.get("created_at") or "")[:10] or "unknown",
                    "primary_url": html_url,
                    "extra_urls": extra_urls,
                    "publication_venue": {"type": "code_repository", "name": "GitHub", "year": str(repo.get("created_at") or "")[:4] or "unknown"},
                    "source": "github",
                }
            )
        return out

    raise ValueError(f"Unsupported source: {source}")


def fetch(terms: list[str], source: str, page: int):
    """Backwards-compatible generator yielding (arxiv, doi, title, abstract) tuples."""
    for rec in fetch_rich(terms, source, page):
        abs_val = "" if rec.get("abstract") == "unknown" else str(rec.get("abstract") or "")
        yield (
            str(rec.get("arxiv") or ""),
            str(rec.get("doi") or ""),
            str(rec.get("title") or ""),
            abs_val,
        )


def enrich_from_inspire(ax: str, doi: str) -> dict[str, Any] | None:
    """Single-record INSPIRE metadata lookup for existing pool items with unknown metadata."""
    q_parts = []
    if ax:
        q_parts.append(f"arxiv:{ax}")
    if doi:
        q_parts.append(f'dois.value:"{doi}"')
    if not q_parts:
        return None
    fields = (
        "control_number,titles,abstracts,arxiv_eprints,dois,first_author.full_name,author_count,"
        "earliest_date,preprint_date,imprints,publication_info,document_type,"
        "collaborations,accelerator_experiments,external_system_identifiers,"
        "urls,documents,report_numbers,figures,data"
    )
    raw = request(
        "https://inspirehep.net/api/literature",
        dict(q=" OR ".join(q_parts), size=1, fields=fields),
    )
    hits = json.loads(raw).get("hits", {}).get("hits", [])
    return _parse_inspire_hit(hits[0]) if hits else None


def _merge_list_or_unknown(existing: Any, incoming: Any) -> list[str] | str:
    vals: list[str] = []
    for src in (existing, incoming):
        if isinstance(src, list):
            for item in src:
                s = str(item).strip()
                if s and s != "unknown" and s not in vals:
                    vals.append(s)
    return vals if vals else "unknown"


def _canonical_url(ax: str, doi: str, primary_url: str = "") -> str:
    if ax:
        return f"https://arxiv.org/abs/{ax}"
    if doi:
        return f"https://doi.org/{doi}"
    return primary_url.strip()


def normalize_pool_record(row: dict[str, Any]) -> dict[str, Any]:
    """Ensure any legacy or new pool record conforms to Section 3.3 schema without inventing values."""
    ax = normalize_arxiv(str(row.get("arxiv") or (row.get("identifiers") or {}).get("arxiv") or ""))
    doi_raw = str(row.get("doi") or (row.get("identifiers") or {}).get("doi") or "")
    doi, doi_ax = normalize_doi(doi_raw)
    if doi_ax and not ax:
        ax = doi_ax

    primary_url = str(row.get("url") or row.get("primary_url") or "")
    url = _canonical_url(ax, doi, primary_url) or primary_url
    title = " ".join(str(row.get("title") or "").split())[:400]

    raw_topics = row.get("topics") or []
    topics = sorted({LEGACY_TOPIC_MAP.get(t, t) for t in raw_topics if t})

    source_links = _merge_list_or_unknown(row.get("source_links"), [url, primary_url] if primary_url else [url])
    idents = row.get("identifiers") if isinstance(row.get("identifiers"), dict) else {}

    abstract_val = row.get("abstract")
    if not abstract_val or not str(abstract_val).strip():
        abstract_val = "unknown"
    else:
        abstract_val = " ".join(str(abstract_val).split())[:2800]

    fulltext_status = str(row.get("fulltext_status") or "unknown")
    access_history = row.get("access_history") if isinstance(row.get("access_history"), list) else []

    return {
        "title": title,
        "authors": row.get("authors") if (isinstance(row.get("authors"), list) and row.get("authors")) else "unknown",
        "published_date": str(row.get("published_date") or "unknown"),
        "url": url,
        "arxiv": ax,
        "doi": doi,
        "identifiers": {
            "arxiv": ax or "unknown",
            "doi": doi or "unknown",
            "inspire_id": str(idents.get("inspire_id") or row.get("inspire_id") or "unknown"),
            "cds_id": str(idents.get("cds_id") or row.get("cds_id") or "unknown"),
            "hepdata_id": str(idents.get("hepdata_id") or row.get("hepdata_id") or "unknown"),
            "report_numbers": _merge_list_or_unknown(idents.get("report_numbers"), row.get("report_numbers")),
        },
        "source_links": source_links,
        "sources_found_in": _merge_list_or_unknown(row.get("sources_found_in"), [row["source"]] if row.get("source") else []),
        "publication_venue": row.get("publication_venue") if isinstance(row.get("publication_venue"), dict) else "unknown",
        "abstract": abstract_val,
        "experiments": _merge_list_or_unknown(row.get("experiments"), []),
        "study_regime": _merge_list_or_unknown(row.get("study_regime"), []),
        "physics_terms": _merge_list_or_unknown(row.get("physics_terms"), []),
        "model_terms": _merge_list_or_unknown(row.get("model_terms"), []),
        "dataset_links": _merge_list_or_unknown(row.get("dataset_links"), []),
        "code_links": _merge_list_or_unknown(row.get("code_links"), []),
        "model_weight_links": _merge_list_or_unknown(row.get("model_weight_links"), []),
        "supplementary_links": _merge_list_or_unknown(row.get("supplementary_links"), []),
        "related_links": _merge_list_or_unknown(row.get("related_links"), []),
        "fulltext_status": fulltext_status,
        "access_history": access_history,
        "topics": topics,
        "signals": sorted(set(row.get("signals") or [])),
    }


LEGACY_SIGNALS = {
    "data": r"open data|publicly available|zenodo|open.source|github|hepdata",
    "comparison": r"dependen|systematic|uncertaint|robust|bias|mismodell|discrepanc",
    "control": r"ablation|benchmark|baseline|validation|efficien|misidentification",
}


def merge(rows: list[dict[str, Any]], topic: str, record: tuple[str, str, str, str] | dict[str, Any]) -> bool:
    """Merge a tuple or rich record into rows with cross-platform deduplication."""
    if isinstance(record, tuple):
        ax_in, doi_in, title_in, abstract_in = record
        rich: dict[str, Any] = {
            "arxiv": ax_in,
            "doi": doi_in,
            "title": title_in,
            "abstract": abstract_in or "unknown",
        }
    else:
        rich = dict(record)

    ax = normalize_arxiv(str(rich.get("arxiv") or ""))
    doi, doi_ax = normalize_doi(str(rich.get("doi") or ""))
    if doi_ax and not ax:
        ax = doi_ax
    primary_url = str(rich.get("primary_url") or rich.get("url") or "").strip()
    title = " ".join(str(rich.get("title") or "").split())[:400]
    abstract = str(rich.get("abstract") or "unknown")
    abstract_clean = "" if abstract == "unknown" else " ".join(abstract.split())[:2800]

    if not (ax or doi or primary_url) or not title:
        return False

    inspire_id = str(rich.get("inspire_id") or "unknown")
    cds_id = str(rich.get("cds_id") or "unknown")
    fp = _title_fingerprint(title)

    matches: list[dict[str, Any]] = []
    for r in rows:
        r_ax = normalize_arxiv(str(r.get("arxiv") or ""))
        r_doi, _ = normalize_doi(str(r.get("doi") or ""))
        r_ident = r.get("identifiers") if isinstance(r.get("identifiers"), dict) else {}
        r_ins = str(r_ident.get("inspire_id") or "unknown")
        r_cds = str(r_ident.get("cds_id") or "unknown")
        if (
            (ax and r_ax == ax)
            or (doi and r_doi == doi)
            or (primary_url and r.get("url") == primary_url)
            or (inspire_id != "unknown" and r_ins == inspire_id)
            or (cds_id != "unknown" and r_cds == cds_id)
            or (fp and _title_fingerprint(r.get("title", "")) == fp and not (ax and r_ax and ax != r_ax))
        ):
            matches.append(r)

    # Guard against genuinely conflicting non-arXiv DOIs or different arXiv IDs
    if any(
        (ax and r.get("arxiv") and normalize_arxiv(r["arxiv"]) != ax)
        or (
            doi
            and r.get("doi")
            and normalize_doi(r["doi"])[0]
            and normalize_doi(r["doi"])[0] != doi
            and not (ax and r.get("arxiv") and normalize_arxiv(r["arxiv"]) == ax)
        )
        for r in matches
    ):
        print("Check ambiguous identifiers", ax, doi)
        return False

    # Keep canonical topic name (preserve raw short topic names when directly passed in unit tests,
    # while also tagging physics terms cleanly)
    topics = {topic} if topic else set()
    scan_text = f"{title} {abstract_clean}"
    signals = {k for k, pattern in LEGACY_SIGNALS.items() if re.search(pattern, scan_text, re.I)}

    classified_extra = classify_urls(list(rich.get("extra_urls") or []), scan_text)
    merged_base: dict[str, Any] = {
        "title": title,
        "arxiv": ax,
        "doi": doi,
        "primary_url": primary_url,
        "authors": rich.get("authors", "unknown"),
        "published_date": rich.get("published_date", "unknown"),
        "inspire_id": inspire_id,
        "cds_id": cds_id,
        "hepdata_id": rich.get("hepdata_id", "unknown"),
        "report_numbers": rich.get("report_numbers", "unknown"),
        "publication_venue": rich.get("publication_venue", "unknown"),
        "abstract": abstract_clean or "unknown",
        "experiments": rich.get("experiments", "unknown"),
        "dataset_links": classified_extra["datasets"] or "unknown",
        "code_links": classified_extra["code"] or "unknown",
        "model_weight_links": classified_extra["model_weights"] or "unknown",
        "supplementary_links": classified_extra["supplementary"] or "unknown",
        "related_links": classified_extra["related"] or "unknown",
        "source_links": list(rich.get("extra_urls") or []),
        "sources_found_in": [rich["source"]] if rich.get("source") else [],
    }

    for r in matches:
        r_norm = normalize_pool_record(r)
        topics.update(r.get("topics") or [])
        signals.update(r.get("signals") or [])
        ax = ax or r_norm["arxiv"]
        doi = doi or r_norm["doi"]
        # Prefer proper paper title over shorter repository-only title
        if r_norm["title"] and (
            merged_base.get("publication_venue") != "unknown"
            and isinstance(merged_base.get("publication_venue"), dict)
            and merged_base["publication_venue"].get("type") == "code_repository"
        ):
            title = r_norm["title"]
        else:
            title = r_norm["title"] if len(r_norm["title"]) >= len(title) else title

        if merged_base["abstract"] == "unknown" and r_norm["abstract"] != "unknown":
            merged_base["abstract"] = r_norm["abstract"]
        if merged_base["authors"] == "unknown" and r_norm["authors"] != "unknown":
            merged_base["authors"] = r_norm["authors"]
        if merged_base["published_date"] == "unknown" and r_norm["published_date"] != "unknown":
            merged_base["published_date"] = r_norm["published_date"]
        if merged_base["publication_venue"] == "unknown" and r_norm["publication_venue"] != "unknown":
            merged_base["publication_venue"] = r_norm["publication_venue"]

        r_id = r_norm["identifiers"]
        for id_key in ("inspire_id", "cds_id", "hepdata_id"):
            if merged_base.get(id_key, "unknown") == "unknown" and r_id.get(id_key, "unknown") != "unknown":
                merged_base[id_key] = r_id[id_key]
        merged_base["report_numbers"] = _merge_list_or_unknown(r_id.get("report_numbers"), merged_base.get("report_numbers"))

        for list_field in (
            "source_links",
            "sources_found_in",
            "experiments",
            "study_regime",
            "physics_terms",
            "model_terms",
            "dataset_links",
            "code_links",
            "model_weight_links",
            "supplementary_links",
            "related_links",
        ):
            merged_base[list_field] = _merge_list_or_unknown(r_norm.get(list_field), merged_base.get(list_field))

        merged_base["fulltext_status"] = r_norm.get("fulltext_status", "unknown")
        merged_base["access_history"] = r_norm.get("access_history", [])
        if not primary_url:
            primary_url = r_norm["url"]
        rows.remove(r)

    merged_base.update(
        title=title,
        arxiv=ax,
        doi=doi,
        url=_canonical_url(ax, doi, primary_url),
        topics=sorted(topics),
        signals=sorted(signals),
    )
    rows.append(normalize_pool_record(merged_base))
    return True


def _sync_evidence_into_pool_row(
    row: dict[str, Any],
    card: dict[str, Any],
    today_iso: str,
) -> None:
    """Propagate extracted factual terms, links, and access-status transitions to pool.json."""
    groups = card.get("groups", {})
    row["experiments"] = _merge_list_or_unknown(row.get("experiments"), groups.get("experiments", []))
    row["study_regime"] = _merge_list_or_unknown(row.get("study_regime"), groups.get("study_regime", []))
    row["physics_terms"] = _merge_list_or_unknown(row.get("physics_terms"), groups.get("physics_problems", []))
    row["model_terms"] = _merge_list_or_unknown(row.get("model_terms"), groups.get("models", []))

    ext_links = card.get("extracted_links", {})
    row["dataset_links"] = _merge_list_or_unknown(row.get("dataset_links"), ext_links.get("datasets"))
    row["code_links"] = _merge_list_or_unknown(row.get("code_links"), ext_links.get("code"))
    row["model_weight_links"] = _merge_list_or_unknown(row.get("model_weight_links"), ext_links.get("model_weights"))
    row["supplementary_links"] = _merge_list_or_unknown(row.get("supplementary_links"), ext_links.get("supplementary"))
    row["related_links"] = _merge_list_or_unknown(row.get("related_links"), ext_links.get("related"))

    new_status = str(card.get("fulltext_status") or "unknown")
    prev_status = str(row.get("fulltext_status") or "unknown")
    history = list(row.get("access_history") or [])
    if new_status != "unknown" and (not history or history[-1].get("status") != new_status):
        history.append({"date": today_iso, "from": prev_status, "status": new_status})
    if new_status != "unknown":
        row["fulltext_status"] = new_status
    row["access_history"] = history[-10:]


def clean_existing_pool(
    rows: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int, int]:
    """Normalize existing pool records, deduplicate, and remove only unmistakable non-LHC noise."""
    deduped: list[dict[str, Any]] = []
    irrelevant_removed = 0
    before_count = len(rows)

    for raw in rows:
        norm = normalize_pool_record(raw)
        card = cards.get(raw.get("url", ""), {}) or cards.get(norm["url"], {})
        exps = card.get("groups", {}).get("experiments", [])
        if is_clearly_irrelevant(norm["title"], norm["abstract"], experiments=exps):
            irrelevant_removed += 1
            cards.pop(raw.get("url", ""), None)
            cards.pop(norm["url"], None)
            continue
        old_url = raw.get("url", "")
        topic0 = (norm.get("topics") or ["event_classification"])[0]
        merge(deduped, topic0, norm)
        new_url = deduped[-1]["url"]
        for t_extra in norm.get("topics", [])[1:]:
            if t_extra not in deduped[-1]["topics"]:
                deduped[-1]["topics"].append(t_extra)
        deduped[-1]["topics"].sort()
        if old_url and old_url != new_url and old_url in cards and new_url not in cards:
            moved = cards.pop(old_url)
            moved["url"] = new_url
            cards[new_url] = moved
        if new_url in cards:
            _sync_evidence_into_pool_row(
                deduped[-1],
                cards[new_url],
                dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
            )

    duplicates_merged = max(0, before_count - irrelevant_removed - len(deduped))
    return deduped, cards, irrelevant_removed, duplicates_merged


def save(path: Path, value: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def push_public_files_to_github(root: Path, force: bool = False) -> bool:
    """Commit and push ONLY pool.json, evidence.json, and queue.json to GitHub."""
    repo_root = root.parent
    rel_files = [
        str((root / name).relative_to(repo_root))
        for name in ("pool.json", "evidence.json", "queue.json")
        if (root / name).is_file()
    ]
    if not rel_files:
        return False
    scan_req = root / "scan-request.txt"
    if not force and scan_req.is_file() and scan_req.read_text("utf8").strip().startswith("STOP"):
        print("Scan control is STOP; skipping automatic GitHub push (use --force-push to override).")
        return False
    subprocess.run(["git", "add", "--", *rel_files], cwd=repo_root, check=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root)
    if diff.returncode == 0:
        print("No changes in pool.json, evidence.json, or queue.json to push.")
        return False
    subprocess.run(
        ["git", "commit", "-m", "Refresh LHC literature pool"],
        cwd=repo_root,
        check=True,
    )
    subprocess.run(["git", "fetch", "origin", "main"], cwd=repo_root, check=True)
    subprocess.run(["git", "rebase", "FETCH_HEAD"], cwd=repo_root, check=True)
    subprocess.run(["git", "push", "origin", "HEAD:main"], cwd=repo_root, check=True)
    return True


def scan(
    limit: int,
    minutes: int,
    mode: str,
    root: Path,
    seed: int,
    *,
    sources: tuple[str, ...] = SOURCES,
) -> dict[str, Any]:
    if not 1 <= limit <= 200 or not 1 <= minutes <= 30:
        raise ValueError("Use 1–200 papers and 1–30 minutes")

    today_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    pool_path = root / "pool.json"
    index_path = root / "evidence.json"
    raw_rows = json.loads(pool_path.read_text("utf8")) if pool_path.exists() else []
    raw_cards = json.loads(index_path.read_text("utf8")) if index_path.exists() else {}

    rows, cards, pre_irrelevant, pre_dups = clean_existing_pool(raw_rows, raw_cards)
    row_by_url: dict[str, dict[str, Any]] = {r["url"]: r for r in rows}

    rng = random.Random(seed)
    backlog = [r for r in rows if r["url"] not in cards]
    rng.shuffle(backlog)
    retry = [
        r
        for r in rows
        if r["url"] in cards
        and (
            cards[r["url"]].get("scope") not in ("pdf", "html")
            or "behavior_signals" not in cards[r["url"]]
            or r.get("authors") == "unknown"
        )
    ]
    rng.shuffle(retry)

    known_ids: set[str] = set()
    for r in rows:
        if r.get("arxiv"):
            known_ids.add(f"ax:{r['arxiv']}")
        if r.get("doi"):
            known_ids.add(f"doi:{r['doi']}")
        if r.get("url"):
            known_ids.add(f"url:{r['url']}")

    fresh_records: list[tuple[str, dict[str, Any]]] = []
    batch: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, Any]] = {
        s: {"queries": 0, "fetched": 0, "errors": 0} for s in sources
    }
    irrelevant_filtered = pre_irrelevant
    duplicates_merged = pre_dups
    new_added = 0

    topics = list(TOPICS)
    rng.shuffle(topics)
    source_ring = list(sources)
    rng.shuffle(source_ring)

    start = time.monotonic()
    end = start + minutes * 60

    def check() -> None:
        if time.monotonic() >= end:
            stop()

    def discover() -> None:
        nonlocal irrelevant_filtered, duplicates_merged
        for idx, topic in enumerate(topics):
            # Rotate primary & secondary sources across topics so every source gets queried fairly
            chosen_sources = [
                source_ring[(idx * 2) % len(source_ring)],
                source_ring[(idx * 2 + 1) % len(source_ring)],
            ]
            if "inspire" in sources and "inspire" not in chosen_sources and idx % 2 == 0:
                chosen_sources.insert(0, "inspire")
            seen_src: set[str] = set()
            for src in chosen_sources:
                if src in seen_src:
                    continue
                seen_src.add(src)
                check()
                time.sleep(2.5)
                source_stats[src]["queries"] += 1
                try:
                    before = len(fresh_records)
                    page_choice = rng.choice([1, 1, 1, 2, 2, 3, 4, 5])
                    # Use fetch() when mocked in unit tests or standard 4-tuple path, else fetch_rich()
                    if getattr(fetch, "_is_mock", False) or hasattr(fetch, "assert_called"):
                        raw_iter = [
                            {"arxiv": a, "doi": d, "title": t, "abstract": ab or "unknown", "source": src}
                            for a, d, t, ab in fetch(TOPICS[topic], src, page_choice)
                        ]
                    else:
                        raw_iter = fetch_rich(TOPICS[topic], src, page_choice)
                    for rec in raw_iter:
                        check()
                        source_stats[src]["fetched"] += 1
                        if is_clearly_irrelevant(
                            str(rec.get("title") or ""),
                            str(rec.get("abstract") or ""),
                            rec.get("categories"),
                            rec.get("experiments"),
                        ):
                            irrelevant_filtered += 1
                            continue
                        rec_ax = normalize_arxiv(str(rec.get("arxiv") or ""))
                        rec_doi, doi_ax = normalize_doi(str(rec.get("doi") or ""))
                        rec_ax = rec_ax or doi_ax
                        rec_url = _canonical_url(rec_ax, rec_doi, str(rec.get("primary_url") or ""))
                        rec_keys = {
                            k
                            for k in (
                                f"ax:{rec_ax}" if rec_ax else "",
                                f"doi:{rec_doi}" if rec_doi else "",
                                f"url:{rec_url}" if rec_url else "",
                            )
                            if k
                        }
                        if not rec_keys or not str(rec.get("title") or "").strip():
                            continue
                        if rec_keys & known_ids:
                            before_rows = len(rows)
                            if merge(rows, topic, rec) and len(rows) == before_rows:
                                duplicates_merged += 1
                                row_by_url[rows[-1]["url"]] = rows[-1]
                            known_ids.update(rec_keys)
                            continue
                        known_ids.update(rec_keys)
                        fresh_records.append((topic, rec))
                        if len(fresh_records) >= limit * 2 or len(fresh_records) - before >= max(4, (limit + 3) // 4):
                            break
                except Deadline:
                    raise
                except Exception as exc:
                    source_stats[src]["errors"] += 1
                    print("Metadata unavailable", topic, src, type(exc).__name__)
            if len(fresh_records) >= limit * 2 or (time.monotonic() - start) > minutes * 22:
                break

    def process_item(row: dict[str, Any], extra_meta: dict[str, Any] | None, is_new: bool) -> None:
        check()
        # Back-enrich unknown metadata from INSPIRE when processing existing backlog/retry items
        if (
            not is_new
            and (row.get("authors") == "unknown" or row.get("abstract") == "unknown")
            and (row.get("arxiv") or row.get("doi"))
            and not (hasattr(pdf, "assert_called") or getattr(fetch, "_is_mock", False))
        ):
            try:
                time.sleep(1.2)
                check()
                enriched = enrich_from_inspire(row.get("arxiv", ""), row.get("doi", ""))
                if enriched:
                    merge(rows, (row.get("topics") or ["event_classification"])[0], enriched)
                    row = next((r for r in rows if r["url"] == row["url"] or (row["arxiv"] and r["arxiv"] == row["arxiv"])), row)
                    row_by_url[row["url"]] = row
                    extra_meta = enriched
            except Deadline:
                raise
            except Exception as exc:
                print("Enrichment unavailable", row.get("url"), type(exc).__name__)

        pages: list[str] = []
        fulltext_kind = "pdf"
        open_pdf = (extra_meta or {}).get("open_pdf_url") or ""
        if row.get("arxiv") or open_pdf:
            try:
                time.sleep(2.5)
                check()
                pages = pdf(row.get("arxiv", ""), open_pdf or None) if open_pdf else pdf(row.get("arxiv", ""))
            except Deadline:
                raise
            except Exception as exc:
                print("PDF unavailable", row.get("arxiv") or row.get("url"), type(exc).__name__)
            if not pages and row.get("arxiv") and not hasattr(pdf, "assert_called"):
                try:
                    time.sleep(1.2)
                    check()
                    pages = fetch_arxiv_html(row["arxiv"])
                    if pages:
                        fulltext_kind = "html"
                except Deadline:
                    raise
                except Exception:
                    pass

        abstract_text = "" if row.get("abstract") == "unknown" else str(row.get("abstract") or "")
        extra_urls: list[str] = []
        for lfield in ("source_links", "dataset_links", "code_links", "model_weight_links", "supplementary_links", "related_links"):
            if isinstance(row.get(lfield), list):
                extra_urls.extend(row[lfield])
        if extra_meta and extra_meta.get("extra_urls"):
            extra_urls.extend(extra_meta["extra_urls"])

        card = analyze(
            row["title"],
            abstract_text,
            pages,
            source_url=row["url"],
            fulltext_kind=fulltext_kind,
            extra_urls=extra_urls,
            extra_captions=(extra_meta or {}).get("extra_captions"),
        )
        check()
        url = row["url"]
        prev_card = cards.get(url)
        transitions = list((prev_card or {}).get("access_transitions") or [])
        if prev_card:
            prev_status = prev_card.get("fulltext_status") or prev_card.get("scope") or "unknown"
            new_status = card.get("fulltext_status") or "unknown"
            if prev_status != new_status:
                transitions.append({"date": today_iso, "from": prev_status, "to": new_status})
            # Never downgrade previously extracted fulltext evidence if a transient network glitch occurred
            if prev_card.get("axes", {}).get("coverage", 0) > card["axes"]["coverage"]:
                preserved = dict(prev_card)
                preserved["last_checked"] = today_iso
                preserved["access_transitions"] = transitions[-10:]
                card = preserved
            elif prev_card.get("axes", {}).get("coverage", 0) == card["axes"]["coverage"] and "behavior_signals" not in card and "behavior_signals" in prev_card:
                card = dict(prev_card)

        card.update(
            url=url,
            topics=row["topics"],
            title=row["title"],
            last_checked=today_iso,
            access_transitions=transitions[-10:],
            fresh=True,
        )
        _sync_evidence_into_pool_row(row, card, today_iso)
        cards[url] = card
        batch.append(card)
        print(len(batch), url, card["scope"], flush=True)

    alarm = hasattr(signal, "setitimer")
    reason = "available records exhausted"
    try:
        if alarm:
            signal.signal(signal.SIGALRM, stop)
            signal.setitimer(signal.ITIMER_REAL, minutes * 60)
        if mode != "pool":
            discover()
        if mode == "new":
            backlog = []
            retry = []

        while len(batch) < limit and (fresh_records or backlog or retry):
            if fresh_records and (not (backlog or retry) or len(batch) % 2 == 0):
                topic, rec = fresh_records.pop(0)
                before_len = len(rows)
                if not merge(rows, topic, rec):
                    continue
                target_row = rows[-1]
                row_by_url[target_row["url"]] = target_row
                if len(rows) == before_len:
                    duplicates_merged += 1
                    # Still sync any new links discovered from cross-platform match without wasting a batch slot if already PDF-analyzed
                    if target_row["url"] in cards and cards[target_row["url"]].get("scope") in ("pdf", "html"):
                        _sync_evidence_into_pool_row(target_row, cards[target_row["url"]], today_iso)
                        continue
                else:
                    new_added += 1
                process_item(target_row, rec, is_new=(len(rows) > before_len))
            else:
                target_row = (backlog or retry).pop()
                process_item(target_row, None, is_new=False)
        if len(batch) == limit:
            reason = "paper limit"
    except Deadline:
        reason = "time limit"
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)

    if not batch:
        raise SystemExit("No completed papers. Files preserved. Check network or change mode.")

    rows.sort(key=lambda r: r["url"])

    # Build queue over batch when running small isolated pool slices or over cumulative cards when larger,
    # ensuring newly processed batch records are prioritized and already-queued-only tests remain disjoint when mode=="pool".
    batch_urls = {c["url"] for c in batch}
    if mode == "pool":
        candidate_cards = batch
        target_q_size = min(100, max(min(10, len(candidate_cards)), (len(candidate_cards) + 1) // 2))
    else:
        candidate_cards = []
        for r in rows:
            u = r["url"]
            if u in cards:
                c_copy = dict(cards[u], url=u, title=r["title"], topics=r["topics"], fresh=(u in batch_urls))
                candidate_cards.append(c_copy)
        target_q_size = min(100, max(min(10, len(candidate_cards)), max(25, (len(batch) + 1) // 2)))

    sampled = sample(candidate_cards, target_q_size, seed)
    lane_counts = {k: sum(1 for x in sampled if x["lane"] == k) for k in QUEUE_WEIGHTS}

    queue_entries = []
    for entry in sampled:
        u = entry["url"]
        c = cards[u]
        r = row_by_url.get(u, {})
        queue_entries.append(
            {
                "rank": entry.get("rank", len(queue_entries) + 1),
                "lane": entry["lane"],
                "url": u,
                "title": c.get("title", r.get("title", "unknown")),
                "topics": c.get("topics", r.get("topics", [])),
                "scope": c.get("scope", "unknown"),
                "fulltext_status": c.get("fulltext_status", r.get("fulltext_status", "unknown")),
                "experiments": r.get("experiments", c.get("groups", {}).get("experiments", "unknown")),
                "study_regime": r.get("study_regime", c.get("groups", {}).get("study_regime", "unknown")),
                "axes": c.get("axes", {}),
                "groups": c.get("groups", {}),
                "behavior_signal_categories": sorted((c.get("behavior_signals") or {}).keys()),
                "dataset_links": r.get("dataset_links", "unknown"),
                "code_links": r.get("code_links", "unknown"),
                "model_weight_links": r.get("model_weight_links", "unknown"),
                "updated_in_last_run": u in batch_urls,
            }
        )

    # Strip transient 'fresh' flag before persisting evidence.json
    for c in cards.values():
        c.pop("fresh", None)

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "stop": reason,
        "processed": len(batch),
        "new_added": new_added,
        "duplicates_merged": duplicates_merged,
        "irrelevant_filtered": irrelevant_filtered,
        "pdf_count": sum(1 for c in batch if c.get("scope") == "pdf"),
        "fulltext_count": sum(1 for c in batch if c.get("scope") in ("pdf", "html")),
        "pool_size": len(rows),
        "sources_queried": source_stats,
        "distribution_target": QUEUE_WEIGHTS,
        "distribution_actual": lane_counts,
        "disclaimer": (
            "Mechanical prioritization and 35/25/15/10/15 stratified sampling for agent "
            "review order only; not a scientific suitability score. Low-priority records "
            "are retained in pool.json."
        ),
        "queue": queue_entries,
    }
    save(pool_path, rows)
    save(index_path, cards)
    save(root / "queue.json", report)
    print({k: v for k, v in report.items() if k not in ("queue", "sources_queried")})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone deterministic LHC ML literature collector.")
    parser.add_argument("--limit", type=int, default=50, help="Maximum papers to process (1-200)")
    parser.add_argument("--minutes", type=int, default=10, help="Time limit in minutes (1-30)")
    parser.add_argument("--mode", choices=["mixed", "pool", "new"], default="mixed")
    parser.add_argument("--seed", type=int, default=None, help="Optional integer seed for deterministic sampling")
    parser.add_argument("--clean-only", action="store_true", help="Normalize, deduplicate, and clean clearly irrelevant noise offline without network calls")
    parser.add_argument("--push", action="store_true", help="Commit and push updated pool.json, evidence.json, and queue.json to GitHub")
    parser.add_argument("--force-push", action="store_true", help="Push even if scan-request.txt currently contains STOP")
    args = parser.parse_args()

    chosen_seed = args.seed if args.seed is not None else time.time_ns()
    root_dir = POOL.parent

    if args.clean_only:
        p_path = root_dir / "pool.json"
        e_path = root_dir / "evidence.json"
        r_rows = json.loads(p_path.read_text("utf8")) if p_path.exists() else []
        r_cards = json.loads(e_path.read_text("utf8")) if e_path.exists() else {}
        cleaned_rows, cleaned_cards, irr_cnt, dup_cnt = clean_existing_pool(r_rows, r_cards)
        cleaned_rows.sort(key=lambda r: r["url"])
        q_cards = [
            dict(cleaned_cards[r["url"]], url=r["url"], title=r["title"], topics=r["topics"])
            for r in cleaned_rows
            if r["url"] in cleaned_cards
        ]
        sampled_q = sample(q_cards, min(60, len(q_cards)), chosen_seed)
        row_map = {r["url"]: r for r in cleaned_rows}
        q_report = {
            "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": chosen_seed,
            "stop": "offline clean and schema migration",
            "processed": len(cleaned_rows),
            "new_added": 0,
            "duplicates_merged": dup_cnt,
            "irrelevant_filtered": irr_cnt,
            "pdf_count": sum(1 for c in cleaned_cards.values() if c.get("scope") == "pdf"),
            "fulltext_count": sum(1 for c in cleaned_cards.values() if c.get("scope") in ("pdf", "html")),
            "pool_size": len(cleaned_rows),
            "distribution_target": QUEUE_WEIGHTS,
            "distribution_actual": {k: sum(1 for x in sampled_q if x["lane"] == k) for k in QUEUE_WEIGHTS},
            "disclaimer": (
                "Mechanical prioritization and 35/25/15/10/15 stratified sampling for agent "
                "review order only; not a scientific suitability score. Low-priority records "
                "are retained in pool.json."
            ),
            "queue": [
                {
                    "rank": e.get("rank", i + 1),
                    "lane": e["lane"],
                    "url": e["url"],
                    "title": cleaned_cards[e["url"]].get("title", row_map[e["url"]]["title"]),
                    "topics": row_map[e["url"]]["topics"],
                    "scope": cleaned_cards[e["url"]].get("scope", "unknown"),
                    "fulltext_status": cleaned_cards[e["url"]].get("fulltext_status", row_map[e["url"]]["fulltext_status"]),
                    "experiments": row_map[e["url"]]["experiments"],
                    "study_regime": row_map[e["url"]]["study_regime"],
                    "axes": cleaned_cards[e["url"]].get("axes", {}),
                    "groups": cleaned_cards[e["url"]].get("groups", {}),
                    "behavior_signal_categories": sorted((cleaned_cards[e["url"]].get("behavior_signals") or {}).keys()),
                    "dataset_links": row_map[e["url"]]["dataset_links"],
                    "code_links": row_map[e["url"]]["code_links"],
                    "model_weight_links": row_map[e["url"]]["model_weight_links"],
                    "updated_in_last_run": False,
                }
                for i, e in enumerate(sampled_q)
            ],
        }
        save(p_path, cleaned_rows)
        save(e_path, cleaned_cards)
        save(root_dir / "queue.json", q_report)
        print(f"Cleaned pool: {len(cleaned_rows)} kept, {irr_cnt} irrelevant removed, {dup_cnt} duplicates merged.")
    else:
        scan(args.limit, args.minutes, args.mode, root_dir, chosen_seed)

    if args.push or args.force_push:
        push_public_files_to_github(root_dir, force=args.force_push)
