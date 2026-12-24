"""Shared-edge connectivity under whole-chart cuts in a Global section.

Contract a pair of faces only if they share an edge and have identical
chart dependencies. For a proposed set of moved charts this gives the
same components as deleting every incident face. A surviving half of a
grid cell recovers the diagonal pixels if the other half was removed.
"""
import csv
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from global_closeup import require
from global_closeup_extract import header


def connect(a, b, n):
    if not len(a):
        return np.arange(n, dtype='<i4')
    adj = coo_matrix((np.ones(len(a), 'u1'), (a, b)), shape=(n, n))
    return connected_components(adj, directed=False)[1]


@dataclass
class Graph:
    labels: np.ndarray
    area: np.ndarray
    edges: np.ndarray
    step: int

    def pack(self, file):
        require(self.area.sum() < 2**31 and len(self.edges) < 2**31, 'Oversized graph')
        np.array([len(self.area), len(self.edges)], '<i4').tofile(file)
        np.column_stack([self.labels, self.area]).astype('<i4').tofile(file)
        self.edges.astype('<i4', copy=False).tofile(file)

    def components(self, present=None):
        active = np.ones(len(self.area), bool) if present is None else present[self.labels].all(1)
        a, b, overlap = self.edges.T
        used = active[a] & active[b]
        groups = connect(a[used], b[used], len(active))
        mass = np.bincount(groups[active], weights=self.area[active], minlength=len(active))
        mass -= np.bincount(groups[b[used]], weights=overlap[used], minlength=len(active))
        return active, groups, mass.astype(np.int64)

    def measure(self, present=None):
        _, _, m = self.components(present)
        return int(m.sum()), int(m[m < 250000].sum()), int(np.count_nonzero(m))

    def compact(self):
        """Combine parallel edges and sum their diagonal corrections."""
        if not len(self.edges):
            return self
        a, b = np.sort(self.edges[:, :2], axis=1).T
        n = len(self.area)
        key, inv = np.unique(a.astype('i8')*n + b, return_inverse=True)
        overlap = np.bincount(inv, weights=self.edges[:, 2])
        data = np.column_stack((key//n, key%n, overlap)).astype('<i4')
        return Graph(self.labels, self.area, data, self.step)


def grid_edges(faces, uv, step):
    """Pairs of faces incident on one complete grid edge and its diagonal flag."""
    n = len(faces)
    require(n and faces.min() >= 0 and faces.max() < len(uv) and n < 2**29 and
            len(uv) < 2**29 and 1 <= step <= 4, 'Bad section indices or pitch')
    order = np.sort(faces, axis=1)
    keys = []
    for i, j in [(0,1), (0,2), (1,2)]:
        start, end = order[:, i], order[:, j]
        du = uv[end, 0]-uv[start, 0]
        dv = uv[end, 1]-uv[start, 1]
        require(((du == 0) | (abs(du) == step)).all() and ((dv == 0) | (dv == step)).all()
                and ((du != 0) | (dv != 0)).all(), 'Expected a regular section grid')
        side = np.where(dv==0, 0, np.where(du==0, 1, np.where(du>0, 2, 3)))
        keys.append(start*4 + side.astype('<i4'))
    # Match the four outgoing directions in SectionCount. Never connect a
    # point contact, including a corner that happens to be shared by cuts.
    code = np.concatenate(keys)
    index = np.argsort(code, kind='stable').astype('<i4')
    rep = code[index]
    v = np.flatnonzero(rep[1:]==rep[:-1])
    require((np.diff(v)>1).all(), 'Non-manifold section')
    a, b = index[v] % n, index[v+1] % n
    diagonal = rep[v] % 4 >= 2
    return a,b,diagonal


def compress(chart, faces, uv, step):
    n = len(faces)
    if not n:
        return Graph(np.empty((0,3),'i4'), np.empty(0,'i8'), np.empty((0,3),'i4'), step)
    require(len(chart)==len(uv), 'Wrong grid label count')
    a,b,diagonal = grid_edges(faces,uv,step)
    labels = np.sort(chart[faces], axis=1)
    # Make {a,a,b} identical to {a,b,b}. Two-chart faces depend on both.
    same = labels[:, 0] == labels[:, 1]
    labels[same, 1] = labels[same, 2]
    same = (labels[a]==labels[b]).all(1)
    group = connect(a[same], b[same], n)
    count = int(group.max())+1
    reduced = np.empty((count,3),'<i4')
    reduced[group] = labels
    weight = np.bincount(group)*(step*(step+1)//2)
    weight -= step*np.bincount(group[b[same & diagonal]], minlength=count)
    edges = np.column_stack([group[a[~same]], group[b[~same]], step*diagonal[~same]]).astype('<i4')
    return Graph(reduced, weight, edges, step)


def graphs(folder, sections):
    """Read only requested sections and check the uncut graph against native coverage."""
    base = folder/'result'
    mesh = base/'global_surface.vmesh'
    n, m = header(mesh)
    uv = np.memmap(mesh,'<f8','r',64+12*n,(n,2))
    faces = np.memmap(mesh,'<i4','r',64+28*n,(m,3))
    labels = np.memmap(base/'global_surface_chart.i32','<i4','r',0,(n,))
    with (folder/'coverage.csv').open(newline='') as f:
        counts = {int(r['section']):tuple(int(r[k]) for k in ('pixels','connected_tray','components'))
                  for r in csv.DictReader(f)}
    result = {}
    with (base/'sections.csv').open(newline='') as stream:
        for r in csv.DictReader(stream):
            sec, v, w, j, k, step = (int(r[t]) for t in
                                    ('region','v_begin','v_end','f_begin','f_end','grid_step'))
            if sec not in sections:
                continue
            require(sec not in result and 0<=v<=w<=n and 0<=j<=k<=m, 'Invalid section table')
            graph = compress(labels[v:w], faces[j:k]-v, uv[v:w], step).compact()
            require(graph.measure()==counts[sec], f'Original coverage mismatch on section {sec}')
            result[sec] = graph
    require(set(result)==set(sections), 'Missing donor or receiving section')
    return result


def cell_keys(uv, faces, step):
    """Identify a grid triangle across changes in atlas offset and vertex order."""
    require(1 <= step <= 4 and uv.size and np.isfinite(uv).all() and
            np.all(np.abs(uv) < 2**29) and not np.any(np.mod(uv,step)),
            'Misaligned donor grid')
    xy = (uv/step).astype('<i4')[faces]
    cell = xy.min(axis=1)
    corners = xy-cell[:,None,:]
    require(not np.any(corners>1), 'Triangle spans multiple cells')
    codes = corners[:,:,0] + 2*corners[:,:,1]
    require(np.all(np.diff(np.sort(codes,axis=1),axis=1)>0), 'Collapsed donor triangle')
    missing = 6-codes.sum(axis=1)
    keys = (cell[:,1].astype('i8')*2**30+cell[:,0])*4+missing
    require(len(np.unique(keys))==len(keys), 'Duplicate donor triangle')
    return keys


def donor_grid(folder, section):
    """Map only the requested donor. The atlas offset can change on republish."""
    base = folder/'result'
    with (base/'sections.csv').open(newline='') as stream:
        row, = [r for r in csv.DictReader(stream) if int(r['region'])==section]
    v,w,j,k,h,offset = (int(row[name]) for name in
                        ('v_begin','v_end','f_begin','f_end','grid_step','offset_u'))
    mesh = base/'global_surface.vmesh'
    n,m = header(mesh)
    require(0<=v<w<=n and 0<=j<k<=m, 'Invalid donor bounds')
    uv = np.memmap(mesh,'<f8','r',64+12*n,(n,2))[v:w]-[offset,0]
    faces = np.memmap(mesh,'<i4','r',64+28*n,(m,3))[j:k]-v
    chart = np.memmap(base/'global_surface_chart.i32','<i4','r',0,(n,))[v:w]
    require(faces.min()>=0 and faces.max()<w-v and chart.min()>=0, 'Invalid donor labels')
    return chart,faces,uv,h


def observed_cut(before, after, moved):
    """Suppress missing bridges the previous native ownership pass disproved.

    Keep the old triangles that depend on moved charts so returning a chart
    can reconnect a donor. A predicted recovery always needs a new export.
    """
    chart,faces,uv,h = before
    _,other,placed,step = after
    require(h==step and chart.max()<len(moved), 'Incompatible donor grids')
    old = cell_keys(uv,faces,h)
    observed = cell_keys(placed,other,h)
    missing = ~np.isin(old,observed) & ~moved[chart[faces]].any(axis=1)
    return compress(chart,faces[~missing],uv,h).compact(), int(missing.sum())
