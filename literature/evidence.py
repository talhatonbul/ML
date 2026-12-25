"""Deterministic textual evidence extractor and stratified queue sampler.

Designed for Component 1 of the LHC ML Research System:
- Extracts factual metadata, URLs, section pointers, figure/table captions,
  and 13 categories of mechanical model-behavior signals (with snippet,
  location, and source link).
- Never fabricates missing data; inaccessible items are marked "unknown".
- Does not make scientific originality judgments or use any AI/LLM API.
- Samples the agent review queue using the 35/25/15/10/15 distribution.
"""
from __future__ import annotations

import html
from html.parser import HTMLParser
import random
import re
import shutil
import subprocess
import urllib.request
from collections import Counter
from typing import Any

USER_AGENT = "LHC-literature-pool/2.0 (github.com/talhatonbul/ML)"

# Section 2: LHC experiments (4 main + specialized LHC detectors)
EXPERIMENTS = {
    "ATLAS": r"\bATLAS\b",
    "CMS": r"\bCMS\b",
    "ALICE": r"\bALICE\b",
    "LHCb": r"\bLHCb\b",
    "TOTEM": r"\bTOTEM\b",
    "LHCf": r"\bLHCf\b",
    "MoEDAL": r"\bMoEDAL\b",
    "FASER": r"\bFASER\b",
    "SND@LHC": r"\bSND@LHC\b",
}

# Section 2: Research problem areas (unbiased coverage across all 11 domains)
PHYSICS_PROBLEMS = {
    "particle_identification": (
        r"\b(?:particle identification|particle classification|lepton identification|"
        r"photon identification|pion|kaon|electron identification|muon identification|"
        r"tau identification|hadron identification|\bPID\b)"
    ),
    "jet_tagging": (
        r"\b(?:jet tagging|flavour tagging|flavor tagging|b-tagging|b-jet|c-tagging|"
        r"quark[- /]gluon|top tagging|boosted (?:jet|boson|top|Higgs|W|Z)|jet substructure|"
        r"large-R jet|fat jet)"
    ),
    "event_classification": (
        r"\b(?:event classification|signal[- ]background|signal versus background|"
        r"background rejection|event selection|categorization|multivariate classification)"
    ),
    "reconstruction": (
        r"\b(?:particle[- ]flow|event reconstruction|shower reconstruction|"
        r"clustering|vertex reconstruction|primary vertex|secondary vertex|"
        r"jet assignment|combinatorial assignment)"
    ),
    "tracking": (
        r"\b(?:track reconstruction|particle tracking|track finding|hit classification|"
        r"edge classification|doublet|triplet|trajectory|silicon tracker|TrackML)"
    ),
    "anomaly_detection": (
        r"\b(?:anomaly detection|model[- ]independent search|unsupervised search|"
        r"weakly supervised|CWoLa|bump hunt|out-of-distribution detection|new physics detection)"
    ),
    "trigger": (
        r"\b(?:level-1 trigger|L1 trigger|high[- ]level trigger|\bHLT\b|online selection|"
        r"real[- ]time|40\s*MHz|\bFPGA\b|hls4ml|low[- ]latency)"
    ),
    "calibration": (
        r"\b(?:detector calibration|energy calibration|jet energy scale|\bJES\b|"
        r"jet energy resolution|\bJER\b|pile[- ]?up mitigation|PUPPI|scale factor|"
        r"response correction)"
    ),
    "energy_momentum_regression": (
        r"\b(?:energy regression|momentum estimation|momentum regression|"
        r"energy estimation|calorimeter energy|mass regression|transverse momentum regression)"
    ),
    "parameter_estimation": (
        r"\b(?:parameter estimation|simulation[- ]based inference|\bSBI\b|"
        r"likelihood[- ]free|likelihood ratio|unfolding|OmniFold|profile likelihood|"
        r"effective field theory|\bEFT\b|CP[- ]violation|coupling measurement)"
    ),
    "simulation_and_analysis": (
        r"\b(?:fast simulation|calorimeter simulation|shower simulation|CaloChallenge|"
        r"event reweighting|neural reweighting|generative model|surrogate model|"
        r"Monte Carlo generation)"
    ),
}

# Section 3.3: Model & architecture expressions
MODEL_TERMS = {
    "BDT": r"\b(?:BDT|boosted decision tree|gradient boosted|XGBoost|LightGBM|CatBoost|TMVA)\b",
    "DNN_MLP": r"\b(?:DNN|deep neural network|multilayer perceptron|\bMLP\b|fully connected network|feed[- ]?forward network)\b",
    "CNN": r"\b(?:CNN|convolutional neural network|ResNet|jet image|2D convolution)\b",
    "GNN": r"\b(?:GNN|graph neural network|message passing|edge convolution|ParticleNet|Interaction Network|GravNet)\b",
    "Transformer": r"\b(?:transformer|self[- ]attention|multi[- ]head attention|cross[- ]attention|ParT|Particle Transformer|SPA-Net)\b",
    "Autoencoder": r"\b(?:autoencoder|\bVAE\b|variational autoencoder|latent space compression)\b",
    "DeepSets_PointCloud": r"\b(?:Deep\s*Sets|Energy Flow Network|\bEFN\b|\bPFN\b|Particle Flow Network|point cloud|permutation invariant)\b",
    "Generative_Flow_Diffusion": r"\b(?:normalizing flow|diffusion model|score[- ]based generative|\bGAN\b|generative adversarial|conditional flow)\b",
    "RNN": r"\b(?:RNN|recurrent neural network|\bLSTM\b|\bGRU\b)\b",
    "Likelihood_SBI": r"\b(?:neural likelihood|density ratio|carl| parameterized classifier|simulation[- ]based inference)\b",
    "Quantum_Hybrid": r"\b(?:quantum machine learning|variational quantum|quantum circuit|quantum kernel)\b",
    "Symbolic_Linear": r"\b(?:logistic regression|symbolic regression|random forest|support vector machine|\bSVM\b|Gaussian mixture)\b",
}

# Section 2: Distinguish real collision data, LHC simulation, and benchmark studies
STUDY_REGIMES = {
    "collision_data": (
        r"\b(?:pp collision data|proton[- ]proton collision data|Pb[- ]Pb collision data|"
        r"recorded by (?:the )?(?:ATLAS|CMS|ALICE|LHCb)|collected by (?:the )?(?:ATLAS|CMS|ALICE|LHCb)|"
        r"integrated luminosity of \d|fb\^?\{?-1\}?|fb⁻¹|Run\s*[123] data|data[- ]to[- ]simulation|"
        r"collision events recorded)"
    ),
    "lhc_simulation": (
        r"\b(?:Monte Carlo simulation|simulated events|\bGEANT4\b|\bDelphes\b|"
        r"\bPythia\s*8?\b|\bHerwig\b|\bSherpa\b|\bMadGraph\b|\bPOWHEG\b|"
        r"detector simulation|simulated (?:pp|proton-proton|ATLAS|CMS|ALICE|LHCb))"
    ),
    "benchmark": (
        r"\b(?:benchmark dataset|JetClass|TrackML|HiggsML|Higgs Boson Machine Learning Challenge|"
        r"CaloChallenge|LHC Olympics|ADC2021|Top Quark Tagging Reference|JetNet|"
        r"FAIR Universe|public benchmark|Kaggle challenge|EnergyFlow dataset)"
    ),
}

# Section 3.4: All 13 mechanical indicators of noteworthy model behavior
BEHAVIOR_SIGNALS = {
    "conditional_variation": (
        r"\b(?:high[- ]p_?T|low[- ]p_?T|high pile[- ]?up|kinematic regime|"
        r"performance degrad\w*|varies (?:strongly |significantly )?with|"
        r"phase[- ]space region|regime[- ]dependent|across kinematic)"
    ),
    "unexpected_results": (
        r"\b(?:unexpected\w*|surprising\w*|counter[- ]?intuitive|unexplained|"
        r"contrary to expectation|anomalous behavior|peculiar|intriguing|"
        r"not yet understood|remarkable that)"
    ),
    "feature_sensitivity": (
        r"\b(?:sensitive to|sensitivity to|dominated by|heavily relies on|"
        r"driven by|feature importance|most informative|most important (?:feature|variable|input)|"
        r"strong dependence on|susceptible to)"
    ),
    "subgroup_behavior": (
        r"\b(?:as a function of|in bins of|across categories|per[- ]category|"
        r"sub[- ]?population|subgroup|resolved versus boosted|quark versus gluon|"
        r"misidentification rate|working point|efficiency loss in)"
    ),
    "input_perturbation": (
        r"\b(?:input perturbation|smearing|energy scaling|rotated|rotation|"
        r"masking|missing (?:input|data|value|variable)|noise injection|"
        r"corrupted input|shifted input|zero[- ]padded)"
    ),
    "ablation_experiment": (
        r"\b(?:ablation|removing (?:the )?(?:feature|variable|input|layer)|"
        r"without (?:the )?(?:feature|variable|b-tag|track|calorimeter)|"
        r"excluding|subset of (?:features|inputs|variables)|drop in (?:AUC|accuracy|performance)|"
        r"when adding)"
    ),
    "error_analysis": (
        r"\b(?:error analysis|failure mode|misclassif\w+|false positive|"
        r"false negative|confusion matrix|tail of the|outlier|fake rate|"
        r"mistag\w* rate|where the model fails)"
    ),
    "model_representations": (
        r"\b(?:latent (?:space|representation|variable)|learned representation|"
        r"internal representation|embedding space|hidden layer|attention (?:weight|map)|"
        r"decision (?:path|boundary|tree split)|feature space)"
    ),
    "generalization_issues": (
        r"\b(?:out[- ]of[- ]distribution|domain shift|generalization gap|"
        r"transferability|cross[- ]generator|extrapolat\w+|overfit\w*|"
        r"fails to generalize|portability across)"
    ),
    "sim_data_discrepancy": (
        r"\b(?:data/MC|data[- ]MC|data and simulation|simulation and data|"
        r"mis[- ]?modell\w+|discrepanc\w+ between (?:data|simulation|generators|Pythia|Herwig)|"
        r"Pythia\s*(?:vs\.?|versus|and)\s*Herwig|generator dependence|scale factor)"
    ),
    "systematic_uncertainties": (
        r"\b(?:systematic uncertaint\w+|nuisance parameter|mass sculpting|"
        r"mass decorrelation|background sculpting|jet energy scale uncertaint\w+|"
        r"calibration uncertaint\w+|bias in the)"
    ),
    "learned_physics_relations": (
        r"\b(?:Lorentz (?:invarian\w+|equivarian\w+|symmetry)|rotational symmetry|"
        r"permutation (?:invarian\w+|symmetry)|infrared and collinear|\bIRC[- ]safe\w*|"
        r"conservation of|invariant mass|spin correlation|color flow|angular correlation|"
        r"physical (?:symmetry|constraint|observable))"
    ),
    "author_limitations": (
        r"\b(?:limitation\w*|caveat\w*|beyond the scope|left for future work|"
        r"future investigation|not accounted for|shortcoming|drawback|"
        r"bottleneck|remains an open question)"
    ),
}

# Legacy compatibility mapping for existing metrics/datasets tags
KNOWN_DATASETS = (
    "JetClass",
    "TrackML",
    "HiggsML",
    "CERN Open Data",
    "Open Data",
    "CaloChallenge",
    "Zenodo",
    "HEPData",
    "JetNet",
    "LHC Olympics",
    "ADC2021",
    "FAIR Universe",
    "EnergyFlow",
)

URL_RE = re.compile(r"https?://[^\s<>\"'`)\]]+", re.I)
IGNORED_GITHUB_PREFIXES = (
    "https://github.com/inspirehep",
    "https://github.com/latex",
    "https://github.com/citation-style-language",
)

METHOD_HEADING_RE = re.compile(
    r"(?:^|\s)(?:[1-9IVX]+(?:\.\d+)*\.?\s+)?"
    r"(Method(?:s|ology)?|Model(?:s|\s+Architecture)?|Network\s+Architecture|"
    r"Machine\s+Learning\s+(?:Model|Approach|Setup)|Training\s+(?:Procedure|Setup)|"
    r"Dataset\s+and\s+(?:Model|Preprocessing)|Experimental\s+Setup)\b",
    re.I,
)
RESULT_HEADING_RE = re.compile(
    r"(?:^|\s)(?:[1-9IVX]+(?:\.\d+)*\.?\s+)?"
    r"(Result(?:s|\s+and\s+Discussion)?|Performance(?:\s+Evaluation)?|"
    r"Physics\s+Performance|Discussion|Comparison\s+with\s+Baselines|"
    r"Systematic\s+Uncertainties|Ablation\s+Stud(?:y|ies))\b",
    re.I,
)
SUPP_HEADING_RE = re.compile(
    r"(?:^|\s)(Appendix\s*[A-Z0-9]?|Supplementary\s+Material(?:s)?|Additional\s+Material(?:s)?)\b",
    re.I,
)
CAPTION_RE = re.compile(
    r"\b((?:Fig(?:ure)?\.?|Table)\s+\d+[a-zA-Z]?)\s*[:.]\s*([^.]{15,240}(?:\.[^.]{0,120})?)",
    re.I,
)

# Section 3.6 exact sampling weights (must sum to 100)
QUEUE_WEIGHTS = {
    "behavior_signals": 35,
    "resource_access": 25,
    "diversity": 15,
    "incomplete_info": 10,
    "low_priority_audit": 15,
}


class _ArxivHTMLParser(HTMLParser):
    """Lightweight stdlib parser for arXiv experimental HTML fulltext."""

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "nav", "footer"):
            self._skip_depth += 1
        elif tag in ("section", "h1", "h2", "h3", "p", "figcaption", "caption"):
            self.chunks.append("\n")
        if tag == "a":
            href = dict(attrs).get("href") or ""
            if href.startswith(("http://", "https://")):
                self.chunks.append(f" {href} ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "nav", "footer") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.chunks.append(data)


def _clean_url(raw: str) -> str:
    url = raw.strip().rstrip(".,;:!?)}\"]'")
    # Balance parentheses (e.g. JHEP DOIs like 10.1007/JHEP11(2025)119)
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    return url


def pdf(ax: str, pdf_url: str | None = None) -> list[str]:
    """Download PDF (arXiv or open-access URL) and extract up to 45 pages via pdftotext."""
    target = pdf_url
    if not target:
        if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})", ax):
            return []
        target = "https://arxiv.org/pdf/" + ax
    if not shutil.which("pdftotext"):
        return []
    req = urllib.request.Request(target, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=14) as res:
        data = res.read(14_000_001)
    if not data.startswith(b"%PDF") or len(data) > 14_000_000:
        return []
    out = subprocess.run(
        ["pdftotext", "-f", "1", "-l", "45", "-", "-"],
        input=data,
        capture_output=True,
        check=True,
        timeout=12,
    )
    return out.stdout.decode("utf8", "replace").split("\f")[:45]


def fetch_arxiv_html(ax: str) -> list[str]:
    """Fallback stdlib full-text reader via arXiv HTML when PDF/pdftotext is unavailable."""
    if not re.fullmatch(r"\d{4}\.\d{4,5}", ax):
        return []
    req = urllib.request.Request(
        "https://arxiv.org/html/" + ax,
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=12) as res:
        ctype = res.headers.get("Content-Type", "")
        if "html" not in ctype.lower():
            return []
        raw = res.read(6_000_000).decode("utf8", "replace")
    parser = _ArxivHTMLParser()
    parser.feed(raw)
    text = html.unescape("".join(parser.chunks))
    if len(text.strip()) < 400:
        return []
    # Split into ~4000-character pseudo-pages so location pointers stay compact
    words = text.split()
    pages, cur, cur_len = [], [], 0
    for w in words:
        cur.append(w)
        cur_len += len(w) + 1
        if cur_len >= 4000:
            pages.append(" ".join(cur))
            cur, cur_len = [], 0
            if len(pages) >= 40:
                break
    if cur and len(pages) < 40:
        pages.append(" ".join(cur))
    return pages


def _extract_snippet(body: str, match: re.Match[str], window: int = 110) -> str:
    start = max(0, match.start() - window)
    end = min(len(body), match.end() + window)
    snippet = body[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(body):
        snippet = snippet + "..."
    return snippet[:260]


def classify_urls(
    urls: list[str],
    context_text: str = "",
) -> dict[str, list[str]]:
    """Deterministically categorize discovered URLs without fabricating any link."""
    buckets: dict[str, set[str]] = {
        "datasets": set(),
        "code": set(),
        "model_weights": set(),
        "supplementary": set(),
        "related": set(),
    }
    lower_ctx = context_text.lower()
    weight_cue = bool(
        re.search(
            r"pre[- ]?trained|model weight|trained model|checkpoint|saved model|\.onnx|\.keras|\.pt\b",
            lower_ctx,
        )
    )
    for raw in urls:
        u = _clean_url(raw)
        ul = u.lower()
        if not u.startswith(("http://", "https://")) or len(u) < 12:
            continue
        if any(ul.startswith(p) for p in IGNORED_GITHUB_PREFIXES):
            continue
        if re.search(r"\.(?:keras|onnx|pt|pth|ckpt|safetensors|pb)(?:$|\?)", ul) or (
            "/models/" in ul and ul.endswith((".json", ".h5", ".bin"))
        ):
            buckets["model_weights"].add(u)
        if any(
            host in ul
            for host in (
                "opendata.cern.ch",
                "hepdata.net",
                "10.17182/hepdata",
                "kaggle.com/competitions",
                "kaggle.com/datasets",
                "energyflow.network",
                "huggingface.co/datasets",
            )
        ):
            buckets["datasets"].add(u)
        elif "zenodo.org/" in ul or "10.5281/zenodo" in ul:
            buckets["datasets"].add(u)
            if weight_cue:
                buckets["model_weights"].add(u)
        elif any(
            host in ul
            for host in (
                "github.com/",
                "gitlab.com/",
                "gitlab.cern.ch/",
                "bitbucket.org/",
                "codeberg.org/",
            )
        ):
            buckets["code"].add(u)
            if weight_cue and ("model" in ul or "weight" in ul or "checkpoint" in ul):
                buckets["model_weights"].add(u)
        elif "huggingface.co/" in ul:
            buckets["model_weights"].add(u)
        elif "/anc/" in ul or "supplement" in ul:
            buckets["supplementary"].add(u)
        elif any(
            host in ul
            for host in (
                "cds.cern.ch",
                "repository.cern",
                "atlas.web.cern.ch",
                "cms-results.web.cern.ch",
                "lhcbproject.web.cern.ch",
                "alice-publications.web.cern.ch",
                "twiki.cern.ch",
                "lss.fnal.gov",
            )
        ):
            buckets["related"].add(u)
    return {k: sorted(v) for k, v in buckets.items()}


def analyze(
    title: str,
    abstract: str,
    pages: list[str],
    *,
    source_url: str = "",
    fulltext_kind: str = "pdf",
    extra_urls: list[str] | None = None,
    extra_captions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract deterministic mechanical evidence, locations, sections, captions, and links."""
    loc: dict[str, list[int | str]] = {}
    labels: dict[str, set[str]] = {}
    behavior_matches: dict[str, list[dict[str, Any]]] = {}
    captions: list[dict[str, Any]] = []
    seen_captions: set[str] = set()
    discovered_urls: list[str] = list(extra_urls or [])

    methods_info: dict[str, Any] = {"headings": [], "pages": [], "excerpts": []}
    results_info: dict[str, Any] = {"headings": [], "pages": [], "excerpts": []}
    supp_info: dict[str, Any] = {"headings": [], "pages": []}

    scope = "title"
    current_section = "frontmatter"

    # Legacy 4-axis counters preserved alongside detailed Section-3.4 categories
    legacy_axes_rules = {
        "question": ("unexpected_results", "author_limitations", "sim_data_discrepancy", "systematic_uncertainties"),
        "behavior": ("conditional_variation", "feature_sensitivity", "subgroup_behavior", "input_perturbation", "ablation_experiment", "error_analysis", "model_representations", "learned_physics_relations"),
        "comparison": ("generalization_issues", "sim_data_discrepancy", "ablation_experiment"),
    }

    segments: list[tuple[int | str, str]] = [("title", title), ("abstract", abstract)]
    segments.extend(enumerate(pages, 1))

    full_context_parts: list[str] = []

    for page, raw in segments:
        if not raw or raw == "unknown":
            continue
        body = " ".join(str(raw).split())[:18000]
        if not body:
            continue
        if isinstance(page, int) and len(body) < 80:
            continue
        scope = fulltext_kind if isinstance(page, int) else str(page)
        full_context_parts.append(body[:4000])

        # URL extraction
        for u in URL_RE.findall(body):
            discovered_urls.append(u)

        # Section detection on fulltext pages
        if isinstance(page, int):
            m_meth = METHOD_HEADING_RE.search(body)
            if m_meth:
                heading = m_meth.group(1).strip()
                current_section = heading
                if heading not in methods_info["headings"] and len(methods_info["headings"]) < 6:
                    methods_info["headings"].append(heading)
                if page not in methods_info["pages"] and len(methods_info["pages"]) < 8:
                    methods_info["pages"].append(page)
                if len(methods_info["excerpts"]) < 3:
                    methods_info["excerpts"].append(
                        {"page": page, "snippet": _extract_snippet(body, m_meth, 130)}
                    )
            m_res = RESULT_HEADING_RE.search(body)
            if m_res:
                heading = m_res.group(1).strip()
                current_section = heading
                if heading not in results_info["headings"] and len(results_info["headings"]) < 6:
                    results_info["headings"].append(heading)
                if page not in results_info["pages"] and len(results_info["pages"]) < 8:
                    results_info["pages"].append(page)
                if len(results_info["excerpts"]) < 3:
                    results_info["excerpts"].append(
                        {"page": page, "snippet": _extract_snippet(body, m_res, 130)}
                    )
            m_supp = SUPP_HEADING_RE.search(body)
            if m_supp:
                heading = m_supp.group(1).strip()
                if heading not in supp_info["headings"] and len(supp_info["headings"]) < 6:
                    supp_info["headings"].append(heading)
                if page not in supp_info["pages"] and len(supp_info["pages"]) < 6:
                    supp_info["pages"].append(page)

        # Tag extraction: experiments, physics problems, models, study regimes, datasets
        tag_groups = {
            "experiments": EXPERIMENTS,
            "physics_problems": PHYSICS_PROBLEMS,
            "models": MODEL_TERMS,
            "study_regime": STUDY_REGIMES,
            "datasets": {k: r"\b" + re.escape(k) + r"\b" for k in KNOWN_DATASETS},
        }
        for group_name, rules in tag_groups.items():
            flags = 0 if group_name == "experiments" else re.I
            for label, regex in rules.items():
                if re.search(regex, body, flags):
                    labels.setdefault(group_name, set()).add(label)
                    places = loc.setdefault(label, [])
                    if page not in places and len(places) < 4:
                        places.append(page)

        # Section 3.4: 13 mechanical behavior signals with snippet + location + source_url
        for cat, regex in BEHAVIOR_SIGNALS.items():
            m = re.search(regex, body, re.I)
            if m:
                labels.setdefault("behavior_signals", set()).add(cat)
                places = loc.setdefault(cat, [])
                if page not in places and len(places) < 4:
                    places.append(page)
                cat_list = behavior_matches.setdefault(cat, [])
                if len(cat_list) < 3:
                    page_link = source_url or "unknown"
                    if (
                        isinstance(page, int)
                        and fulltext_kind == "pdf"
                        and "arxiv.org/abs/" in page_link
                    ):
                        page_link = page_link.replace("/abs/", "/pdf/") + f"#page={page}"
                    cat_list.append(
                        {
                            "matched_term": m.group(0),
                            "snippet": _extract_snippet(body, m, 105),
                            "location": {
                                "part": "page" if isinstance(page, int) else str(page),
                                "page": page if isinstance(page, int) else None,
                                "section": current_section if isinstance(page, int) else str(page),
                            },
                            "source_url": page_link,
                        }
                    )

        # Figure & Table captions
        if isinstance(page, int):
            for m_cap in CAPTION_RE.finditer(body):
                cap_label = " ".join(m_cap.group(1).split())
                cap_key = cap_label.lower().rstrip(".:")
                if cap_key not in seen_captions and len(captions) < 25:
                    seen_captions.add(cap_key)
                    cap_text = " ".join(m_cap.group(0).split())[:280]
                    captions.append({"label": cap_label, "page": page, "text": cap_text})
                if len(loc) < 75:
                    loc.setdefault(cap_label + ":", [page])

    for extra_cap in extra_captions or []:
        cap_label = str(extra_cap.get("label") or "Figure").strip()
        cap_key = (cap_label + ":" + str(extra_cap.get("text", ""))[:40]).lower()
        if cap_key not in seen_captions and len(captions) < 25:
            seen_captions.add(cap_key)
            captions.append(
                {
                    "label": cap_label,
                    "page": extra_cap.get("page", "metadata"),
                    "text": str(extra_cap.get("text", ""))[:280],
                }
            )

    classified_links = classify_urls(discovered_urls, " ".join(full_context_parts))
    if classified_links["datasets"] or labels.get("datasets"):
        labels.setdefault("access", set()).add("data")
    if classified_links["code"]:
        labels.setdefault("access", set()).add("code")
    if classified_links["model_weights"]:
        labels.setdefault("access", set()).add("weights")

    # Also detect textual open-access cues even when URL was shortened/omitted in abstract
    joined_sample = " ".join(full_context_parts)
    if re.search(r"\b(?:open data|zenodo|publicly available|hepdata|kaggle)\b", joined_sample, re.I):
        labels.setdefault("access", set()).add("data")
    if re.search(r"\b(?:github|gitlab|open[- ]source code|code is available)\b", joined_sample, re.I):
        labels.setdefault("access", set()).add("code")
    if re.search(r"\b(?:pre[- ]?trained|model weights|trained weights|checkpoint)\b", joined_sample, re.I):
        labels.setdefault("access", set()).add("weights")

    b_set = labels.get("behavior_signals", set())
    coverage_num = {"title": 0, "abstract": 1, "html": 2, "pdf": 2}.get(scope, 0)
    axes = {
        "behavior_signals": len(b_set),
        "access": len(labels.get("access", ())),
        "question": len(b_set.intersection(legacy_axes_rules["question"])),
        "behavior": len(b_set.intersection(legacy_axes_rules["behavior"])),
        "comparison": len(b_set.intersection(legacy_axes_rules["comparison"])),
        "coverage": coverage_num,
    }

    has_fulltext = scope in ("pdf", "html")
    sections_out = {
        "methods": methods_info if (has_fulltext and methods_info["pages"]) else "unknown",
        "results": results_info if (has_fulltext and results_info["pages"]) else "unknown",
        "supplementary": supp_info if (has_fulltext and supp_info["pages"]) else "unknown",
    }
    captions_out: list[dict[str, Any]] | str = captions if captions else ("unknown" if not has_fulltext else [])

    fulltext_status = {
        "pdf": "fulltext_pdf",
        "html": "fulltext_html",
        "abstract": "abstract_only",
        "title": "title_only",
    }.get(scope, "unknown")

    return {
        "scope": scope,
        "fulltext_status": fulltext_status,
        "axes": axes,
        "groups": {k: sorted(v) for k, v in labels.items()},
        "behavior_signals": behavior_matches,
        "sections": sections_out,
        "captions": captions_out,
        "extracted_links": {
            k: (v if v else ("unknown" if not has_fulltext else []))
            for k, v in classified_links.items()
        },
        "locations": loc,
    }


def _behavior_score(card: dict[str, Any]) -> tuple[int, int, int]:
    axes = card.get("axes", {})
    b_count = axes.get("behavior_signals", axes.get("behavior", 0) + axes.get("question", 0))
    has_captions = 1 if isinstance(card.get("captions"), list) and len(card.get("captions", [])) > 0 else 0
    return (b_count, has_captions, axes.get("coverage", 0))


def _access_score(card: dict[str, Any]) -> tuple[int, int, int]:
    axes = card.get("axes", {})
    links = card.get("extracted_links", {})
    verified_url_types = sum(
        1
        for k in ("datasets", "code", "model_weights")
        if isinstance(links.get(k), list) and len(links.get(k, [])) > 0
    )
    has_weights = 1 if "weights" in card.get("groups", {}).get("access", []) else 0
    return (verified_url_types + axes.get("access", 0), has_weights, axes.get("coverage", 0))


def _total_mechanical_score(card: dict[str, Any]) -> int:
    axes = card.get("axes", {})
    b_count = axes.get("behavior_signals", axes.get("behavior", 0) + axes.get("question", 0))
    return b_count + 2 * axes.get("access", 0) + len(card.get("groups", {}).get("models", []))


def _diversity_tags(card: dict[str, Any]) -> set[str]:
    groups = card.get("groups", {})
    tags: set[str] = set()
    for exp in groups.get("experiments", []) or ["exp:unspecified"]:
        tags.add(f"exp:{exp}")
    for prob in groups.get("physics_problems", []) or card.get("topics", []):
        tags.add(f"phys:{prob}")
    for mod in groups.get("models", []):
        tags.add(f"mod:{mod}")
    for reg in groups.get("study_regime", []):
        tags.add(f"reg:{reg}")
    return tags or {"general"}


def sample(
    cards: list[dict[str, Any]],
    size: int,
    seed: int,
    missed: tuple[str, ...] | list[str] = (),
) -> list[dict[str, Any]]:
    """Sample review queue according to Section 3.6 distribution:
    - 35% behavior_signals: mechanical signals of noteworthy model behavior
    - 25% resource_access: positive data, model/weight, or code access signals
    - 15% diversity: diverse experiments, physics problems, and model approaches
    - 10% incomplete_info: missing/incomplete info but potentially relevant
    - 15% low_priority_audit: low-priority studies mechanical scoring might miss
    """
    if not cards or size <= 0:
        return []
    rng = random.Random(seed)
    left = list(cards)
    rng.shuffle(left)
    n = min(size, len(left))

    missed_set = set(missed)
    boost_tags: set[str] = set()
    for c in left:
        if c.get("url") in missed_set:
            boost_tags.update(_diversity_tags(c))

    counts = {k: (n * w) // 100 for k, w in QUEUE_WEIGHTS.items()}
    remainder = n - sum(counts.values())
    for k in sorted(
        QUEUE_WEIGHTS,
        key=lambda key: (n * QUEUE_WEIGHTS[key]) % 100,
        reverse=True,
    )[:remainder]:
        counts[k] += 1

    freq: Counter[str] = Counter()
    picked_by_lane: dict[str, list[dict[str, Any]]] = {k: [] for k in QUEUE_WEIGHTS}

    # Draw audit & incomplete first so high-priority picks don't distort bottom-third audit pool,
    # then behavior_signals and resource_access, then diversity to fill uncovered experiment/physics/model niches.
    draw_order = (
        "low_priority_audit",
        "incomplete_info",
        "behavior_signals",
        "resource_access",
        "diversity",
    )
    for lane in draw_order:
        for _ in range(counts[lane]):
            if not left:
                break
            if lane == "low_priority_audit":
                ranked_low = sorted(left, key=_total_mechanical_score)
                bottom_pool = ranked_low[: max(1, (len(ranked_low) + 2) // 3)]
                pick = rng.choice(bottom_pool)
            elif lane == "incomplete_info":
                pick = min(
                    left,
                    key=lambda c: (
                        c.get("axes", {}).get("coverage", 0),
                        len(c.get("groups", {}).get("models", [])),
                        _total_mechanical_score(c),
                    ),
                )
            elif lane == "behavior_signals":
                pick = max(
                    left,
                    key=lambda c: (
                        _behavior_score(c),
                        1 if (_diversity_tags(c) & boost_tags) else 0,
                        1 if c.get("fresh") else 0,
                    ),
                )
            elif lane == "resource_access":
                pick = max(
                    left,
                    key=lambda c: (
                        _access_score(c),
                        _behavior_score(c)[0],
                        1 if c.get("fresh") else 0,
                    ),
                )
            else:  # diversity
                pick = max(
                    left,
                    key=lambda c: (
                        sum(1.0 / (1 + freq[t]) for t in _diversity_tags(c)),
                        1 if c.get("groups", {}).get("models") else 0,
                    ),
                )
            left.remove(pick)
            if lane in ("behavior_signals", "resource_access", "diversity"):
                freq.update(_diversity_tags(pick))
            picked_by_lane[lane].append({"lane": lane, "url": pick["url"]})

    # Interleave lanes in round-robin priority order so early queue positions already mix all 5 groups
    ordered_lanes = (
        "behavior_signals",
        "resource_access",
        "diversity",
        "incomplete_info",
        "low_priority_audit",
    )
    interleaved: list[dict[str, Any]] = []
    idx = 0
    while len(interleaved) < n:
        added = False
        for lane in ordered_lanes:
            items = picked_by_lane[lane]
            if idx < len(items):
                entry = dict(items[idx], rank=len(interleaved) + 1)
                interleaved.append(entry)
                added = True
        if not added:
            break
        idx += 1
    return interleaved
