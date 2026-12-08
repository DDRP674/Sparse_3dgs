"""Parameterized clone/split/prune for flat i3dgs Gaussian root buffers.

The caller supplies selection masks; this module deliberately does not select
thresholds, intervals or a training protocol. It preserves Adam moments of
survivors and initializes moments of newly created Gaussians to zero.
"""

import torch

PRIMITIVES = ("xyz", "f_dc", "f_rest", "scaling", "rotation", "opacity")


def quaternion_rotation(q):
    q = torch.nn.functional.normalize(q, dim=-1)
    r, x, y, z = q.unbind(-1)
    values = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - r * z),
        2 * (x * z + r * y),
        2 * (x * y + r * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - r * x),
        2 * (x * z - r * y),
        2 * (y * z + r * x),
        1 - 2 * (x * x + y * y),
    )
    return torch.stack(values, dim=-1).reshape(-1, 3, 3)


@torch.no_grad()
def clone_split_prune(hierarchy, clone_mask, split_mask, prune_mask, generator=None):
    """Update active roots; split children sample their parent's 3D Gaussian.

    `prune_mask` applies to old Gaussians and dominates clone/split. New
    children inherit non-geometry attributes and receive zero Adam moments.
    As all nodes must be roots, the active list becomes authoritative for PLY
    export: CPU nodes are emptied and active hierarchy ids set to -1.
    """
    nodes = hierarchy.active_gaussians
    n = hierarchy.active_gaussians_count
    for mask in (clone_mask, split_mask, prune_mask):
        assert mask.dtype == torch.bool and mask.shape == (n,)
    assert not bool((clone_mask & split_mask).any())
    assert bool((nodes["parent"]["val"][:n] == -1).all())
    clone_mask = clone_mask & ~prune_mask
    split_mask = split_mask & ~prune_mask
    keep = ~(split_mask | prune_mask)
    clones = clone_mask.nonzero().flatten()
    splits = split_mask.nonzero().flatten()
    new_source = torch.cat((clones, splits, splits))
    n_clones = len(clones)
    n_splits = len(splits)
    selected_xyz = nodes["xyz"]["val"][splits].detach()
    selected_logscale = nodes["scaling"]["val"][splits].detach()
    selected_rotation = nodes["rotation"]["val"][splits].detach()
    if n_splits:
        scale = torch.exp(selected_logscale).repeat(2, 1)
        noise = (
            torch.randn(
                scale.shape, device=scale.device, dtype=scale.dtype, generator=generator
            )
            * scale
        )
        offset = torch.bmm(
            quaternion_rotation(selected_rotation).repeat(2, 1, 1), noise.unsqueeze(-1)
        ).squeeze(-1)
        child_xyz = selected_xyz.repeat(2, 1) + offset
        child_logscale = selected_logscale.repeat(2, 1) - torch.log(
            torch.tensor(1.6, device=scale.device, dtype=scale.dtype)
        )
    old_count = n
    new_count = int(keep.sum()) + len(new_source)
    for key, node in nodes.items():
        old = node["val"][:n].detach()
        new = torch.cat((old[keep], old[new_source]), dim=0).contiguous()
        if key == "xyz" and n_splits:
            new[-2 * n_splits :] = child_xyz
        if key == "scaling" and n_splits:
            new[-2 * n_splits :] = child_logscale
        if key in ("parent", "children", "id_in_hierarchy"):
            new.fill_(-1)
        if key in PRIMITIVES:
            new.requires_grad_(True)
        node["val"] = new
        if key in PRIMITIVES:
            for name in ("exp_avg", "exp_avg_sq"):
                old_state = node[name][:n]
                node[name] = torch.cat(
                    (old_state[keep], torch.zeros_like(old_state[new_source])), dim=0
                ).contiguous()
    hierarchy.active_gaussians_count = new_count
    hierarchy.active_gaussians_capacity = new_count
    hierarchy.cpu_nodes_count = 0
    return dict(
        old_count=old_count,
        clone_count=n_clones,
        split_parent_count=n_splits,
        split_child_count=2 * n_splits,
        pruned_count=int(prune_mask.sum()),
        new_count=new_count,
    )
