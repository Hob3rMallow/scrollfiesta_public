"""Schedule all installed seams after freezing the complete island partition."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from global_closeup import read, require, sha
from global_closeup_extend import verify_edge_usage
from global_closeup_metrics import ISLAND, MAP
from global_closeup_rounds import plan, replay


def incoming_depths(source, parts):
    """Match native section ordinals to the pre-stitch assembly's section IDs."""
    sections = np.loadtxt(source/'result/sections.csv', delimiter=',', skiprows=1,
                          usecols=0, dtype='<i4', ndmin=1)
    rows = np.loadtxt(source/'active/placements.csv', delimiter=',', skiprows=1,
                      usecols=(1, -1), dtype='<i4', ndmin=2)
    require(len(sections) and len(rows) and len(parts) and
            np.array_equal(np.unique(rows[:, 0]), np.sort(sections)) and
            np.all((rows[:, 1] >= 0) & (rows[:, 1] <= 6)) and
            parts['section'].min() >= 0 and parts['section'].max() < len(sections),
            'Missing original section or invalid incoming depth')
    order = np.argsort(sections)
    owners = order[np.searchsorted(sections[order], rows[:, 0])]
    levels = np.full(len(sections), -1, dtype='<i4')
    levels[owners] = rows[:, 1]
    require(np.array_equal(levels[owners], rows[:, 1]), 'Conflicting starting depths')
    return levels[parts['section']]


def minimal(values):
    """Drop histories that can only block additional arrivals above this node."""
    use = []
    for mask in sorted(values):
        if all(mask & other != other for other in use):
            use.append(mask)
    return tuple(use)


@lru_cache(maxsize=16384)
def union_masks(left, right):
    """Histories of disjoint sets of branches at one receiver."""
    if left == (0,):
        return right
    if right == (0,):
        return left
    return minimal({a | b for a in left for b in right})


@lru_cache(maxsize=4096)
def parent_masks(histories, start):
    """Each donor loses its earlier history, keeping all later arrivals."""
    return minimal({(mask & -bit) | bit for mask in histories for bit in (1,2,4,8,16,32)
                    if bit >= 1 << start and not mask & bit})


def completion_rounds(nodes, adj, local, levels):
    """Earliest finish for every orientation of a tree, or seven when impossible.

    For fixed incoming depths the transitions in plan() are monotone under
    inclusion. Any parent arrival possible for a mask is also possible for
    any subset of it, and the resulting visible mask can only shrink. The
    highest set bit at the root gives the last round of the entire tree.
    Compute each directed subtree once, then run plan on the selected root
    to obtain its original deterministic event order and witnesses.
    """
    require(len(nodes)>0 and all(0 <= levels[v] <= 6 for v in nodes), 'Invalid incoming depth')
    order = [nodes[0]]
    parent = {nodes[0]: None}
    for u in order:
        for v in adj[u]:
            if v != parent[u]:
                require(v not in parent, 'Cycle in the arrival graph')
                parent[v] = u
                order.append(v)
    require(len(order)==len(nodes) and set(order)==set(nodes),'Disconnected arrival graph')
    own = {u:parent_masks((0,),levels[u]) if u in local else (0,) for u in nodes}
    toward = {}
    for u in reversed(order[1:]):
        a = own[u]
        for v in adj[u]:
            if v != parent[u]:
                a = union_masks(a,toward[v])
        toward[u] = parent_masks(a,max(levels[u],levels[parent[u]]))
    away = {order[0]:(0,)}
    result = {}
    for u in order:
        children = [v for v in adj[u] if v != parent[u]]
        prefix = [union_masks(own[u],away[u])]
        for v in children:
            prefix.append(union_masks(prefix[-1],toward[v]))
        history = prefix[-1]
        result[u] = history[0].bit_length() if history else 7
        suffix = (0,)
        for i in reversed(range(len(children))):
            v = children[i]
            away[v] = parent_masks(union_masks(prefix[i],suffix),max(levels[u],levels[v]))
            suffix = union_masks(suffix,toward[v])
    return result


def select_root(nodes, adj, local, levels, preferred, ceiling):
    finishes = completion_rounds(nodes,adj,local,levels)
    best = None
    stop = max(3,max(levels.values())+1)
    for root in sorted(nodes,key=lambda k:(k!=preferred,-len(adj[k]),-levels[k],k)):
        last = finishes[root]
        if 0 < last <= min(6,ceiling) and (best is None or last < best[0]):
            best = last,root
            if last <= stop:
                break
    require(best is not None,'No compatible root in the available rounds')
    return best


def schedule_tree(nodes, adj, local, depths, preferred, ceiling):
    """Try alternate roots of a fixed tree. No new edge or pose is inferred."""
    levels = {k: int(depths[k]) for k in nodes}
    # A local link joins two physical islands that are already on the
    # same rigid page. Its page must be a receiver in that round. A leaf
    # marker reserves this bit in the solver, then disappears. The checker
    # below replays actual internal events without any marker components.
    internal = [k for k in nodes if k in local]
    levels.update({-k-1: levels[k] for k in internal})
    last,root = select_root(nodes,adj,local,levels,preferred,ceiling)
    order = [root]
    seen = {root}
    edges = []
    for a in order:
        for b in adj[a]:
            if b not in seen:
                seen.add(b)
                order.append(b)
                edges.append((a,b))
    edges.extend((k,-k-1) for k in internal)
    steps = plan(levels,edges)
    require(max(steps)==last,'Tree finish changed during scheduling')
    return last,root,[(a,b if b>=0 else a,r) for (a,b),r in zip(edges,steps,strict=True)]


def schedule_pages(parts, target, pairs, incoming):
    """Recover the rigid units of the frozen cut and conserve every installed joint.

    Pieces with identical source coordinates and the same final page and
    rigid transform travel together. This does not connect their material.
    Qualification still uses the actual mixed-source faces and pixel masks.
    """
    n = len(parts)
    frame = target['frame']
    require(n and len(target) == n == len(incoming) and len(pairs) and
            frame.min() >= 0 and frame.max() < n and np.array_equal(frame[frame], frame)
            and pairs.min() >= 0 and pairs.max() < n and np.all(pairs[:, 0] != pairs[:, 1])
            and np.all(frame[pairs[:, 0]] == frame[pairs[:, 1]])
            and np.all(target['root'][pairs[:, 0]] == target['root'][pairs[:, 1]])
            and np.isfinite(target['pose']).all() and np.all(incoming >= 0)
            and np.all(incoming <= target['depth']) and target['depth'].max() <= 6
            and np.array_equal(target['depth'][frame], target['depth']), 'Invalid nomination')
    pose = target['pose'].copy()
    pose[pose == 0.] = 0.  # Signed zero is the same rigid placement.
    fields = np.ascontiguousarray(np.column_stack((frame, parts['section'], pose)))
    keys = fields.view(np.dtype(('V', fields.shape[1]*fields.itemsize))).ravel()
    _, first, ix = np.unique(keys, return_index=True, return_inverse=True)
    unit = first[ix].astype('<i4')
    require(np.array_equal(incoming[unit], incoming), 'Mixed starting depths on one rigid unit')
    edges = np.unique(np.sort(unit[pairs], axis=1), axis=0)
    adj = defaultdict(list)
    local = set()
    for a, b in edges.tolist():
        if a == b:
            local.add(a)
        else:
            adj[a].append(b)
            adj[b].append(a)
    active = set(adj) | local
    seen = set()
    roots = {}
    selected = {}
    trees = 0
    for origin in sorted(active):
        if origin in seen:
            continue
        nodes = [origin]
        seen.add(origin)
        for a in nodes:
            for b in adj[a]:
                if b not in seen:
                    nodes.append(b)
                    seen.add(b)
        require(sum(len(adj[k]) for k in nodes) == 2*(len(nodes)-1),
                'Cannot contract a cyclic placement graph')
        last, root, events = schedule_tree(nodes, adj, local, incoming, int(unit[frame[origin]]),
                                           int(target['depth'][origin]))
        for k in nodes:
            roots[k] = (root, last)
        for a, b, r in events:
            selected[min(a, b), max(a, b)] = (a, b, r)
        trees += int(len(nodes) > 1)
    require(set(selected) == set(map(tuple, edges.tolist())), 'Incomplete seam schedule')
    events = list(selected.values())
    final, counts = replay({k: int(incoming[k]) for k in active},
                           [(a, b) for a, b, _ in events if a != b],
                           [r for a, b, r in events if a != b],
                           internal=[(a, r) for a, b, r in events if a == b])
    require(final == roots, 'Replayed different components or depths')
    levels = incoming.copy()
    for k, (_, depth) in final.items():
        levels[k] = depth
    page = np.zeros(n, dtype='<i4')
    np.maximum.at(page, frame[first], levels[first])
    result = target.copy()
    result['depth'] = page[frame]
    require(np.all(result['depth'] >= incoming) and np.all(result['depth'] <= target['depth']),
            'Lost source depth or delayed a page')
    # Consecutive blocks record a precise position and count in joints.bin.
    # Keep actual island endpoints on disk, even for a page-internal event.
    blocks = []
    times = []
    start = 0
    boundaries = np.flatnonzero(np.any(pairs[1:] != pairs[:-1], axis=1))+1
    for end in [*boundaries.tolist(), len(pairs)]:
        x, y = map(int, pairs[start])
        a, b = int(unit[x]), int(unit[y])
        receiver, donor, r = selected[min(a, b), max(a, b)]
        if receiver != a:
            x, y = y, x
        require((unit[x], unit[y]) == (receiver, donor), 'Changed endpoint ownership')
        blocks.append((x, y, start, end-start, -1))
        times.append(r)
        start = end
    notes = dict(all_joins=True, units=len(first), trees=trees, internal=len(local),
                 contractions=len(edges)-len(local), attachments=len(blocks), rounds=counts,
                 original_pieces=n, pieces=n, joints=len(pairs),
                 earlier=int((result['depth'] < target['depth']).sum()), later=0,
                 released=int(((target['depth'] == 6) & (result['depth'] < 6)).sum()),
                 depth_before=np.bincount(target['depth'], minlength=7).tolist(),
                 depth_after=np.bincount(result['depth'], minlength=7).tolist(),
                 incoming=np.bincount(incoming, minlength=7).tolist())
    return result, unit, times, blocks, notes


def assemble_all(atlas, seam_dtype):
    source = Path(read(atlas.parent/'source.json')['parent'])
    parts = np.fromfile(atlas.parent/'components.bin', ISLAND)
    target = np.fromfile(atlas/'map.bin', MAP)
    joints = np.fromfile(atlas/'joints.bin', seam_dtype)
    require(len(joints) == read(atlas/'plan.json')['joints']
            and sha(source/'result/summary.json') == read(atlas.parent/'source.json')['summary_hash'],
            'Missing joints or changed assembly')
    checks = verify_edge_usage(atlas, joints, len(joints), len(joints))
    result = schedule_pages(parts, target, joints['pair'], incoming_depths(source, parts))
    result[-1]['checks'] = checks
    return result
