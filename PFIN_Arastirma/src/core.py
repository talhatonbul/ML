"""Verified upstream CPU model, exact input preparation and decomposed forward pass."""

import ast
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch

from fetch_data import COLUMNS, LABELS, ROOT, SLOTS

COMMIT = "2796c575b207b34d5833ee24e69011e6660132ba"
SOURCE = ROOT / "sources" / COMMIT
CHECKPOINT = "UQPFIN_best_topdata_nominal_1.0_baseline"
CHECKPOINT_BLOB = "f1edee53c9915e3c2d58f1060c2659c43c0b8d7f"
CONFIG = "UQPFIN_topdata_nominal_1.0_baseline.json"
PAIRWISE = SOURCE / "evaluation" / "EvalTools.py"
RAW = ROOT / "data" / "test_pilot_raw.parquet"
PROCESSED = ROOT / "data" / "test_pilot_processed.h5"
DEVICE = torch.device("cpu")
EVIDENCE_ATOL, EVIDENCE_RTOL = 1e-4, 1e-5
PROB_ATOL = 1e-5


def original_modules():
    sys.path.insert(0, str(SOURCE / "model"))
    from PFINDataset import PFINDataset
    from UQPFIN import UQPFIN
    return PFINDataset, UQPFIN


def load_model():
    payload = (ROOT / "models" / CHECKPOINT).read_bytes()
    blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    assert len(payload) == 395479 and blob == CHECKPOINT_BLOB
    config = json.loads((SOURCE / "model" / "trained_model_dicts" / CONFIG).read_text())
    _, model_class = original_modules()
    model = model_class(
        particle_feats=3, interaction_feats=4, num_classes=2,
        n_consts=config["Np"], PhiI_nodes=config["n_phiI"],
        Phi_sizes=tuple(map(int, config["phi_nodes"].split(","))),
        F_sizes=tuple(map(int, config["f_nodes"].split(","))),
        interaction_mode=config["x_mode"], use_softmax=config["use_softmax"],
        use_dropout=config["use_dropout"], device=DEVICE,
    ).to(DEVICE)
    assert (model.Np, model.Nz, model.x_mode, model.use_softmax, model.use_dropout) == (
        60, 64, "sum", False, False)
    state = torch.load(ROOT / "models" / CHECKPOINT, map_location=DEVICE, weights_only=True)
    state_cpu = {key.removeprefix("module."): val for key, val in state.items()}
    assert len(state) == len(state_cpu)
    status = model.load_state_dict(state_cpu, strict=True)
    assert not status.missing_keys and not status.unexpected_keys
    assert all(torch.equal(value, state_cpu[key]) for key, value in model.state_dict().items())
    assert all(p.device == DEVICE for p in model.parameters())
    model.eval()
    return model, {
        "checkpoint_bytes": len(payload), "checkpoint_git_blob": blob,
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
        "strict": True, "keys": len(state), "missing": list(status.missing_keys),
        "unexpected": list(status.unexpected_keys),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "config": config,
    }


def compile_nodes(path, nodes, namespace):
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def prepare_data():
    raw = pd.read_parquet(RAW, columns=COLUMNS + LABELS + ["jet_id", "hdf_index"])
    assert raw.jet_id.is_unique and set(raw.is_signal_new) == {0, 1}
    assert len(set(raw.ttv)) == 1
    path = SOURCE / "datasets" / "topdata" / "topdata_preprocess.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    (file_loop,) = (x for x in tree.body if isinstance(x, ast.For))
    statements = [x for x in file_loop.body if x.lineno >= 52 and x.end_lineno <= 103]
    assert statements[0].lineno == 52 and statements[-1].end_lineno == 103
    convert = next(x for x in tree.body if isinstance(x, ast.FunctionDef)
                   and x.name == "get_pt_eta_phi_v")
    # Execute the unchanged math of the pinned script on the selected test frame.
    transformed = compile_nodes(path, [convert, *statements], {
        "pd": pd, "np": np, "df": raw.loc[:, COLUMNS + LABELS].copy(),
    })
    with h5py.File(PROCESSED, "w") as file:
        file["particles"] = transformed.data
        file["masks"] = transformed.mask
        file["labels"] = transformed.labels
        file["aug_data"] = transformed.aug_data
    return raw


def inputs():
    dataset_class, _ = original_modules()
    data = dataset_class(PROCESSED)
    raw = pd.read_parquet(RAW)
    array = raw[COLUMNS].to_numpy().reshape(len(raw), 4, SLOTS)
    energy, px, py, _ = array.transpose(1, 0, 2)
    pt = np.sqrt(px**2 + py**2)
    valid = data.masks[:, 0].numpy().astype(bool)
    assert np.array_equal(valid, pt != 0)
    assert np.array_equal(valid, (array != 0).any(axis=1))
    assert np.array_equal(valid.sum(axis=1), data.aug_data[:, 6].numpy())
    assert np.array_equal(data.labels.argmax(1).numpy(), raw.is_signal_new.to_numpy())
    np.testing.assert_allclose(data.data[:, :, 0].sum(1).numpy(), 1, atol=1e-6, rtol=0)
    assert torch.isfinite(data.data).all() and torch.isfinite(data.aug_data).all()
    assert (data.data[~data.masks[:, 0].bool()] == 0).all()
    assert np.all(valid.sum(axis=1) >= 2)
    order = {
        "source_ab": np.argsort(~valid, axis=1, kind="stable")[:, :2],
        "pt_ab": np.argsort(-np.where(valid, pt, -np.inf), axis=1, kind="stable")[:, :2],
        "energy_ab": np.argsort(-np.where(valid, energy, -np.inf), axis=1, kind="stable")[:, :2],
        "pt_sorted": np.all(pt[:, :-1] >= pt[:, 1:], axis=1),
        "energy_sorted": np.all(energy[:, :-1] >= energy[:, 1:], axis=1),
    }
    return data, raw, order


class CpuOnly(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            assert not node.args and not node.keywords
            node.func.attr = "to"
            node.args = [ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                       attr="device", ctx=ast.Load())]
        return node


def evaluator_parts():
    tree = ast.parse(PAIRWISE.read_text(encoding="utf-8-sig"))
    keep = {"getprobs", "getTrackID", "interaction_features", "interaction_embeddings_calc"}
    nodes = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in keep]
    klass = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "PairwiseEvaluator")
    method = next(x for x in klass.body if isinstance(x, ast.FunctionDef) and x.name == "evaluate")
    return compile_nodes(PAIRWISE, [*nodes, CpuOnly().visit(method)], {
        "torch": torch, "np": np, "nn": torch.nn,
    })


def edl(evidence):
    alpha = evidence + 1
    strength = alpha.sum(1, keepdim=True)
    return alpha / strength, (2 / strength)[:, 0]


def assert_edl(e, p, u):
    assert all(torch.isfinite(x).all() for x in (e, p, u))
    assert (e >= 0).all() and ((p > 0) & (p <= 1)).all()
    assert ((u > 0) & (u <= 1)).all()
    torch.testing.assert_close(p.sum(1), torch.ones_like(u), atol=2e-7, rtol=0)


def equivalence(e, reference_e, reference_p=None, reference_u=None):
    p, u = edl(e)
    p0, u0 = edl(reference_e)
    if reference_p is not None:
        p0, u0 = reference_p, reference_u
    torch.testing.assert_close(e, reference_e, atol=EVIDENCE_ATOL, rtol=EVIDENCE_RTOL)
    torch.testing.assert_close(p, p0, atol=PROB_ATOL, rtol=0)
    torch.testing.assert_close(u, u0, atol=PROB_ATOL, rtol=0)
    return {f"{name}_max_abs": (a - b).abs().max().item()
            for name, a, b in (("e", e, reference_e), ("p", p, p0), ("u", u, u0))}


@dataclass
class InteractionInputs:
    particle_features: torch.Tensor
    aug: torch.Tensor
    mask: torch.Tensor
    phi: torch.Tensor
    pair_features: torch.Tensor
    raw_edges: torch.Tensor
    valid_edges: torch.Tensor
    edges: torch.Tensor


@dataclass
class Trace:
    edges: torch.Tensor
    neighborhood: torch.Tensor
    phi_i2_unmasked: torch.Tensor
    phi_i2: torch.Tensor
    phi: torch.Tensor
    latent: torch.Tensor
    f_logits: torch.Tensor
    evidence: torch.Tensor


def compute_inputs(model, features, aug, mask):
    particles = features.transpose(1, 2).contiguous()
    pair_input = torch.cat([model.tmul(particles, mat) for mat in (model.Rr, model.Rs)], 1)
    pair_features = model.get_interaction_features(pair_input, aug, mask)
    mlp_input = pair_features.transpose(1, 2).contiguous().view(-1, model.Ni)
    raw_edges = model.phiInt(mlp_input).view(-1, model.Npp, model.Nz)
    valid_edges = (model.tmul(mask, model.Rr) * model.tmul(mask, model.Rs)).transpose(1, 2)
    edges = raw_edges * valid_edges.contiguous()
    return InteractionInputs(particles, aug, mask, model.get_particle_embeddings(features, mask),
                             pair_features, raw_edges, valid_edges[:, :, 0].bool(), edges)


def propagate(model, shared, edges):
    edge_vectors = edges.transpose(1, 2).contiguous()
    rr, rs = (mat.T.contiguous() for mat in (model.Rr, model.Rs))
    neighborhood = (model.tmul(edge_vectors, rr) + model.tmul(edge_vectors, rs))
    neighborhood = neighborhood / shared.aug[:, 6].reshape(-1, 1, 1)
    neighborhood = neighborhood * shared.mask.bool().float()
    joined = torch.cat([shared.particle_features, neighborhood], 1).transpose(1, 2).contiguous()
    raw = model.phiInt2(joined.view(-1, model.Nx + model.Nz))
    raw = raw.view(-1, model.Np, model.Nz).transpose(1, 2).contiguous()
    return neighborhood, raw, raw * shared.mask.bool().float()


def readout(model, edges, neighborhood, raw_phi_i2, phi_i2, phi):
    latent = phi.sum(-1) + phi_i2.sum(-1)
    logits = model.fc[:-1](latent)
    return Trace(edges, neighborhood, raw_phi_i2, phi_i2, phi, latent, logits, model.fc[-1](logits))


def observe(model, shared, remove_edges=None, remove_endpoints=None, remove_direct=None,
            restore_endpoints=None, nominal=None):
    edges = shared.edges
    if remove_edges is not None:
        edges = edges.masked_fill(remove_edges[:, :, None], 0)
    neighborhood, raw_phi_i2, phi_i2 = propagate(model, shared, edges)
    if remove_endpoints is not None:
        phi_i2 = phi_i2.masked_fill(remove_endpoints[:, None, :], 0)
    if restore_endpoints is not None:
        phi_i2 = torch.where(restore_endpoints[:, None, :], nominal.phi_i2, phi_i2)
    phi = shared.phi
    if remove_direct is not None:
        phi = phi.masked_fill(remove_direct[:, None, :], 0)
    return readout(model, edges, neighborhood, raw_phi_i2, phi_i2, phi)

