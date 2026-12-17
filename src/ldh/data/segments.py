import heapq
import math
import numpy as np
from scipy import ndimage as ndi

DEFAULT_AREAS = (128,)

def thin(mask):
    """Zhang--Suen thinning, avoiding an additional scikit-image dependency."""
    z = np.pad(np.asarray(mask, dtype=bool), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [z[:-2, 1:-1], z[:-2, 2:], z[1:-1, 2:], z[2:, 2:],
                 z[2:, 1:-1], z[2:, :-2], z[1:-1, :-2], z[:-2, :-2]]
            count = sum(a.astype(np.uint8) for a in p)
            transitions = sum((~p[i] & p[(i+1) % 8]).astype(np.uint8) for i in range(8))
            if step == 0:
                allowed = ~(p[0] & p[2] & p[4]) & ~(p[2] & p[4] & p[6])
            else:
                allowed = ~(p[0] & p[2] & p[6]) & ~(p[0] & p[4] & p[6])
            remove = z[1:-1, 1:-1] & (count >= 2) & (count <= 6) & (transitions == 1) & allowed
            if remove.any():
                z[1:-1, 1:-1][remove] = False
                changed = True
        if not changed:
            return z[1:-1, 1:-1].copy()


def skeleton_graph(skeleton):
    points = [tuple(p) for p in np.argwhere(skeleton)]
    lookup = {p: i for i, p in enumerate(points)}
    graph = [[] for _ in points]
    for i, (y, x) in enumerate(points):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (y+dy, x+dx)
                if q not in lookup or not (dy or dx):
                    continue
                # Do not add diagonal shortcuts around an orthogonal corner.
                if dy and dx and ((y, x+dx) in lookup or (y+dy, x) in lookup):
                    continue
                graph[i].append(lookup[q])
        graph[i].sort()
    return points, graph


def branch_paths(points, graph, excluded):
    remaining = {i for i, p in enumerate(points) if not excluded[p]}
    paths = []
    while remaining:
        seed = min(remaining)
        component, stack = set(), [seed]
        while stack:
            i = stack.pop()
            if i in component:
                continue
            component.add(i)
            stack.extend(j for j in graph[i] if j in remaining and j not in component)
        remaining -= component
        ends = sorted(i for i in component if sum(j in component for j in graph[i]) <= 1)
        closed = not ends and len(component) > 1
        current, previous = (ends[0] if ends else min(component)), None
        path = []
        visited = set()
        while current not in visited:
            path.append(current); visited.add(current)
            neighbors = [j for j in graph[current] if j in component and j != previous and j not in visited]
            if not neighbors:
                break
            previous, current = current, min(neighbors)
        if len(path) != len(component):
            raise RuntimeError("Skeleton branch contains an unresolved junction")
        paths.append((path, closed))
    return paths


def geodesic_owners(mask, seeds):
    """Multi-source shortest paths inside the vessel, never across background."""
    h, w = mask.shape
    distance = np.full(mask.shape, np.inf)
    owner = np.full(mask.shape, -1, dtype=np.int32)
    queue = []
    for index, (y, x) in enumerate(seeds):
        distance[y, x] = 0.; owner[y, x] = index
        queue.append((0., index, y, x))
    heapq.heapify(queue)
    while queue:
        d, index, y, x = heapq.heappop(queue)
        if d != distance[y, x] or index != owner[y, x]:
            continue
        for dy, dx in ((-1,0),(0,-1),(0,1),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)):
            yy, xx = y+dy, x+dx
            if not (0 <= yy < h and 0 <= xx < w and mask[yy, xx]):
                continue
            if dy and dx and not (mask[y, xx] or mask[yy, x]):
                continue
            nd = d + (math.sqrt(2) if dy and dx else 1.)
            if nd < distance[yy, xx] - 1e-12:
                distance[yy, xx] = nd; owner[yy, xx] = index
                heapq.heappush(queue, (nd, index, yy, xx))
    return owner


def partition(weights, arc, target, max_length):
    """Balanced equal-area cuts, subdivided wherever the length cap requires it."""
    total = int(np.sum(weights)); n = len(weights)
    count = max(1, int(np.floor(total/target + .5)))
    count = min(count, n)
    cumulative = np.cumsum(weights)
    cuts = [0]
    for j in range(1, count):
        cut = int(np.searchsorted(cumulative, total*j/count)) + 1
        cuts.append(min(n, max(cuts[-1], cut)))
    cuts = sorted(set(cuts + [n]))
    pieces = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        while lo < hi:
            end = min(hi, int(np.searchsorted(arc, arc[lo]+max_length, side="right")))
            end = max(lo+1, end)
            pieces.append((lo, end)); lo = end
    return pieces


def segment_mask(mask, target_areas=DEFAULT_AREAS, max_length=64., junction_radius=3., min_area=16):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not target_areas or any(a < min_area for a in target_areas):
        raise ValueError("Expected a 2D mask and target areas >= minimum area")
    if min_area < 1 or not np.isfinite(max_length) or max_length <= 0 or not np.isfinite(junction_radius) or junction_radius < 0:
        raise ValueError("Invalid segment length, junction radius or minimum area")
    skeleton = thin(mask)
    points, graph = skeleton_graph(skeleton)
    junctions = np.zeros(mask.shape, bool)
    for i, p in enumerate(points):
        if len(graph[i]) > 2:
            junctions[p] = True
    excluded = (ndi.distance_transform_edt(~junctions) <= junction_radius) & mask if junctions.any() else np.zeros_like(mask)
    paths = branch_paths(points, graph, excluded)
    seed_points = [points[i] for path, _ in paths for i in path]
    owner = geodesic_owners(mask & ~excluded, seed_points)
    widths = 2*ndi.distance_transform_edt(mask)
    branches = np.zeros(mask.shape, np.int32)
    offset = 0; definitions = []
    for branch_id, (path, closed) in enumerate(paths, 1):
        xy = np.array([points[i] for i in path])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        support = (owner >= offset) & (owner < offset+len(path))
        branches[support] = branch_id
        weights = np.bincount(owner[support]-offset, minlength=len(path))
        definitions.append((branch_id, xy, arc, weights, offset, closed))
        offset += len(path)
    output = {}
    for target in sorted(set(target_areas)):
        labels = np.zeros(mask.shape, np.int32); rows = []
        for branch_id, xy, arc, weights, offset, closed in definitions:
            for lo, hi in partition(weights, arc, target, max_length):
                support = (owner >= offset+lo) & (owner < offset+hi)
                components, count = ndi.label(support, structure=np.ones((3,3)))
                for component in range(1, count+1):
                    selected = components == component
                    area = int(selected.sum())
                    if area < min_area:
                        continue
                    segment_id = len(rows)+1
                    labels[selected] = segment_id
                    y, x = np.nonzero(selected)
                    row = dict(segment_id=segment_id, branch_id=branch_id, area_pixels=area,
                               target_area=target, area_ratio=area/target,
                               centerline_length=float(arc[hi-1]-arc[lo]),
                               median_width=float(np.median(widths[tuple(xy[lo:hi].T)])),
                               centroid_y=float(y.mean()), centroid_x=float(x.mean()),
                               min_y=int(y.min()), max_y=int(y.max()), min_x=int(x.min()), max_x=int(x.max()),
                               closed_branch=closed, fragment=count > 1,
                               below_half_target=area < target*.5, above_1_5_target=area > target*1.5)
                    rows.append(row)
        output[target] = (labels, rows)
    return output, branches, skeleton, excluded
