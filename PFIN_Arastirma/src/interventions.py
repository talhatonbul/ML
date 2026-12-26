"""Independent edge and node interventions on the fixed EDL-PFIN."""

from time import perf_counter, process_time

import numpy as np
import torch

from core import edl, equivalence, observe, propagate, readout

SEED = 20261226


def edge_masks(model, shared, ab, energy_ab, jet_ids):
    valid_nodes = shared.mask[:, 0].bool()
    valid_edges = shared.valid_edges
    r = model.Rr.argmax(0)
    s = model.Rs.argmax(0)
    ab_nodes = torch.zeros_like(valid_nodes).scatter_(1, ab, True)
    energy_nodes = torch.zeros_like(valid_nodes).scatter_(1, energy_ab, True)
    both = ab_nodes[:, r] & ab_nodes[:, s] & valid_edges
    incident = (ab_nodes[:, r] | ab_nodes[:, s]) & valid_edges
    other = incident & ~both
    e_both = energy_nodes[:, r] & energy_nodes[:, s] & valid_edges
    e_incident = (energy_nodes[:, r] | energy_nodes[:, s]) & valid_edges
    padding = torch.zeros_like(valid_edges)
    random_one = torch.zeros_like(valid_edges)
    random_many = torch.zeros_like(valid_edges)
    random_neighbors = torch.zeros_like(valid_edges)
    for i, jet_id in enumerate(jet_ids):
        rng = np.random.default_rng([SEED, int(jet_id)])
        invalid = torch.where(~valid_edges[i])[0]
        if len(invalid):
            padding[i, invalid[0]] = True
        disjoint = torch.where(valid_edges[i] & ~incident[i])[0].numpy()
        if len(disjoint):
            random_one[i, rng.choice(disjoint)] = True
        valid = torch.where(valid_edges[i])[0].numpy()
        random_many[i, rng.choice(valid, size=int(incident[i].sum()), replace=False)] = True
        eligible_nodes = torch.where(valid_nodes[i] & ~ab_nodes[i])[0].numpy()
        if len(eligible_nodes) >= 2:
            a, b = rng.choice(eligible_nodes, size=2, replace=False)
            random_neighbors[i] = valid_edges[i] & ((r == a) | (s == a) | (r == b) | (s == b))
    n = valid_nodes.sum(1)
    assert torch.equal(valid_edges.sum(1), n * (n - 1) // 2)
    assert (both.sum(1) == 1).all() and (e_both.sum(1) == 1).all()
    assert torch.equal(other.sum(1), 2 * n - 4)
    assert torch.equal(incident.sum(1), 2 * n - 3)
    assert torch.equal(e_incident.sum(1), 2 * n - 3)
    assert torch.equal(random_many.sum(1), 2 * n - 3)
    assert torch.equal(random_neighbors.sum(1), torch.where(n >= 4, 2 * n - 3, 0))
    assert torch.equal(random_one.sum(1), (n >= 4).long())
    assert not (padding & valid_edges).any()
    return ab_nodes, both, other, incident, e_both, e_incident, padding, random_one, random_many, random_neighbors


def patch(model, shared, ablated, nominal, *, edges_to_restore=None, suppressed_nodes=None,
          nodes_to_restore=None):
    edges = ablated.edges
    if edges_to_restore is not None:
        edges = torch.where(edges_to_restore[:, :, None], nominal.edges, edges)
    neighborhood, raw, phi_i2 = propagate(model, shared, edges)
    if suppressed_nodes is not None:
        phi_i2 = phi_i2.masked_fill(suppressed_nodes[:, None, :], 0)
    if nodes_to_restore is not None:
        phi_i2 = torch.where(nodes_to_restore[:, None, :], nominal.phi_i2, phi_i2)
    return readout(model, edges, neighborhood, raw, phi_i2, ablated.phi)


def check_unchanged(a, b, excluded=None):
    changed = a != b
    if excluded is not None:
        changed = changed & ~excluded
    assert not changed.any()


def run_interventions(model, shared, ab, energy_ab, jet_ids):
    nodes, ab_edge, other, incident, energy_edge, energy_incident, padding, one, many, neighbors = (
        edge_masks(model, shared, ab, energy_ab, jet_ids)
    )
    outputs = {}
    masks = {}
    timings = {}

    def run(name, operation, edge_mask=None):
        wall, cpu = perf_counter(), process_time()
        outputs[name] = operation()
        timings[name] = (perf_counter() - wall, process_time() - cpu)
        masks[name] = edge_mask if edge_mask is not None else torch.zeros_like(ab_edge)
        return outputs[name]

    baseline = run("B0", lambda: observe(model, shared))
    e1 = run("E1", lambda: observe(model, shared, remove_edges=ab_edge), ab_edge)
    run("E2", lambda: observe(model, shared, remove_edges=other), other)
    e3 = run("E3", lambda: observe(model, shared, remove_edges=incident), incident)
    p = run("P", lambda: observe(model, shared, remove_edges=incident, remove_endpoints=nodes), incident)
    run("D", lambda: observe(model, shared, remove_direct=nodes))
    run("R_E1_full", lambda: patch(model, shared, e1, baseline, edges_to_restore=ab_edge))
    run("R_E3_AB", lambda: patch(model, shared, e3, baseline, edges_to_restore=ab_edge), other)
    run("R_E3_other", lambda: patch(model, shared, e3, baseline, edges_to_restore=other), ab_edge)
    run("R_P_AB", lambda: patch(model, shared, p, baseline, edges_to_restore=ab_edge,
                               suppressed_nodes=nodes), other)
    run("R_P_nodes", lambda: patch(model, shared, p, baseline, nodes_to_restore=nodes), incident)
    run("R_P_edges", lambda: patch(model, shared, p, baseline, edges_to_restore=incident,
                                  suppressed_nodes=nodes))
    run("R_full", lambda: patch(model, shared, p, baseline, edges_to_restore=incident,
                               nodes_to_restore=nodes))
    for name, mask in (("padding", padding), ("random_one", one), ("random_many", many),
                       ("random_neighbors", neighbors), ("E1_energy", energy_edge),
                       ("E3_energy", energy_incident)):
        run(name, lambda: observe(model, shared, remove_edges=mask), mask)

    for name, out in outputs.items():
        mask = masks[name]
        check_unchanged(out.edges, baseline.edges, mask[:, :, None])
        assert not out.edges[mask].any()
        if name == "D":
            check_unchanged(out.phi, baseline.phi, nodes[:, None, :])
            assert not out.phi.transpose(1, 2)[nodes].any()
            check_unchanged(out.phi_i2, baseline.phi_i2)
        else:
            check_unchanged(out.phi, baseline.phi)
    if one.any():
        assert not (one & incident).any()
    check_unchanged(e1.phi_i2, baseline.phi_i2, nodes[:, None, :])
    check_unchanged(e1.neighborhood, baseline.neighborhood, nodes[:, None, :])
    assert not e3.neighborhood.transpose(1, 2)[nodes].any()
    check_unchanged(p.neighborhood, e3.neighborhood)
    check_unchanged(p.phi_i2_unmasked, e3.phi_i2_unmasked)
    check_unchanged(p.phi_i2, e3.phi_i2, nodes[:, None, :])
    assert not p.phi_i2.transpose(1, 2)[nodes].any()
    for name, reference in (("D", "B0"), ("padding", "B0"), ("R_full", "B0"),
                            ("R_E1_full", "B0"), ("R_E3_AB", "E2"), ("R_E3_other", "E1"),
                            ("R_P_AB", "P")):
        target = outputs[reference]
        check_unchanged(outputs[name].neighborhood if name == "D" else outputs[name].phi_i2,
                        target.neighborhood if name == "D" else target.phi_i2)
        if name != "D":
            equivalence(outputs[name].evidence, target.evidence)
    return outputs, masks, timings


def check_source_mask(model, evaluator, shared, x, aug, mask, y, ab, outputs):
    assert (ab == torch.tensor([0, 1])).all(), "Actual source mask_index=(0,1) requires AB slots 0,1"
    device = torch.device("cpu")
    from types import SimpleNamespace
    opts = SimpleNamespace(device=device, model=model, use_softmax=False, label_indices=[0, 1])
    modified = mask.clone()
    modified[:, :, (0, 1)] = 0
    m_r, m_s = (model.tmul(modified, mat) for mat in (model.Rr, model.Rs))
    remaining = (m_r * m_s)[:, 0].bool()
    n = mask[:, 0].sum(1).to(torch.int64)
    assert torch.equal((shared.valid_edges & ~remaining).sum(1), 2 * n - 3)
    assert torch.equal((mask.bool() & ~modified.bool()).sum((1, 2)), torch.full_like(n, 2))
    pair_feats = evaluator.interaction_features(model, x, aug, mask)
    check_unchanged(pair_feats, shared.pair_features)
    upstream_nodes = evaluator.interaction_embeddings_calc(model, pair_feats, x, aug, modified)
    check_unchanged(upstream_nodes, outputs["P"].phi_i2)
    assert (upstream_nodes[:, :, (0, 1)] == 0).all()
    result = {}
    for name, indices in (("B0", None), ("P", (0, 1))):
        input_batch = [(x, mask.clone(), aug, y.numpy())]
        latent, labels, feat, e, p, track, u = evaluator.evaluate(opts, input_batch, indices)
        assert np.array_equal(labels, y.argmax(1).numpy())
        assert track is None if indices is None else track == 0
        check_unchanged(torch.from_numpy(feat), shared.pair_features)
        check_unchanged(torch.from_numpy(latent), outputs[name].latent)
        result[name] = equivalence(outputs[name].evidence, torch.from_numpy(e),
                                   torch.from_numpy(p), torch.from_numpy(u))
    base_p, base_u = edl(outputs["B0"].evidence)
    check_unchanged(base_p, evaluator.getprobs(outputs["B0"].evidence))
    assert torch.isfinite(base_u).all()
    return result

