"""Conservative bitset polygon construction; output retains original vertices.

Cells intersecting a polygon are reserved, so raster search cannot introduce
positive-area overlap. This pass trades a little clearance for fast full layouts.
"""
import math
import random
import time
from dataclasses import replace
from functools import lru_cache
import numpy as np
import shapely
from shapely.geometry import box


def _spread(value, count):
    """OR value >> k for k in [0, count), in logarithmic work."""
    result = value
    covered = 1
    while covered * 2 <= count:
        result |= result >> covered
        covered *= 2
    if covered < count:
        result |= result >> (count-covered)
    return result


def _mask(polygon, step):
    x0, y0, x1, y1 = polygon.bounds
    width, height = math.ceil((x1-x0)/step), math.ceil((y1-y0)/step)
    if width*height <= 1024:
        # For many tiny outlines, vectorized cell predicates beat per-strip
        # geometry traversal. Keep this fast path bounded in memory.
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        cells = shapely.box(x0+xx*step, y0+yy*step, x0+(xx+1)*step, y0+(yy+1)*step)
        filled = shapely.intersects(polygon, cells)
        rows, spans = [], []
        for row in filled:
            bits, runs = 0, []
            for index in np.flatnonzero(row):
                index = int(index)
                bits |= 1 << index
                if runs and runs[-1][1] == index:
                    runs[-1] = (runs[-1][0], index+1)
                else:
                    runs.append((index, index+1))
            rows.append(bits)
            spans.append(runs)
        scan = sorted(range(height), key=lambda i: rows[i].bit_count(), reverse=True)
        return width, height, rows, spans, scan
    # Intersect horizontal strips rather than allocating width*height cell
    # polygons. Each connected strip component reserves its entire x interval;
    # this remains conservative, including holes and disconnected row spans.
    yy = np.arange(height)
    strips = shapely.box(x0, y0+yy*step, x0+width*step, y0+(yy+1)*step)
    sections = shapely.intersection(polygon, strips)
    rows, spans = [], []
    def components(geometry):
        if geometry.is_empty:
            return
        if hasattr(geometry, 'geoms'):
            for part in geometry.geoms:
                yield from components(part)
        else:
            yield geometry
    for section in sections:
        bits = 0
        intervals = sorted((max(0, math.floor((part.bounds[0]-x0)/step)),
                            min(width, math.floor((part.bounds[2]-x0)/step)+1))
                           for part in components(section))
        runs = []
        for a, b in intervals:
            if runs and a <= runs[-1][1]:
                runs[-1] = (runs[-1][0], max(b, runs[-1][1]))
            else:
                runs.append((a, b))
        for a, b in runs:
            bits |= ((1 << (b-a))-1) << a
        rows.append(bits)
        spans.append(runs)
    # Most occupied rows reject candidate positions first.
    scan = sorted(range(height), key=lambda i: rows[i].bit_count(), reverse=True)
    return width, height, rows, spans, scan


def raster_layout(boards, items, deadline, *, resolution=512, order_mode='area',
                  order=None, mask_cache=None):
    valid = [i for i,b in enumerate(boards) if b.polygon.equals(box(*b.bounds))]
    if not valid:
        return []
    step = max(max(boards[i].bounds[2]-boards[i].bounds[0], boards[i].bounds[3]-boards[i].bounds[1])
               for i in valid) / resolution
    grids = {i: (math.floor((boards[i].bounds[2]-boards[i].bounds[0])/step),
                 [0] * math.floor((boards[i].bounds[3]-boards[i].bounds[1])/step)) for i in valid}
    masks = {} if mask_cache is None else mask_cache
    placed = []
    def order_key(key):
        item = items[key]
        a,b,c,d = item.rotation_variants[0].bounds
        if order_mode == 'long_side':
            return (max(c-a,d-b), item.area)
        if order_mode == 'bbox':
            return (item.bbox_area, item.area)
        if order_mode == 'height':
            return (d-b, c-a)
        return (item.area, item.bbox_area)
    order = sorted(items, key=order_key, reverse=True) if order is None else order
    for key in order:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        best = None
        for variant in items[key].rotation_variants:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            a, b, c, d = variant.bounds
            if not any(c-a <= boards[bi].bounds[2]-boards[bi].bounds[0] and
                       d-b <= boards[bi].bounds[3]-boards[bi].bounds[1] for bi in valid):
                continue
            cache_key = (variant.polygon.wkb, step)
            if cache_key not in masks:
                masks[cache_key] = _mask(variant.polygon, step)
            width, height, rows, spans, scan = masks[cache_key]
            for bi in valid:
                nx, occupied = grids[bi]
                if width > nx or height > len(occupied):
                    continue
                allowed = (1 << (nx-width+1)) - 1
                for y in range(len(occupied)-height+1):
                    if best is not None and y+height > best[0][0]:
                        break
                    if y % 16 == 0 and deadline is not None and time.perf_counter() >= deadline:
                        break
                    available = allowed
                    for r in scan:
                        occupied_row = occupied[y+r]
                        if not occupied_row:
                            continue
                        for a, b in spans[r]:
                            available &= ~_spread(occupied_row >> a, b-a)
                        if not available:
                            break
                    if available:
                        x = (available & -available).bit_length()-1
                        rank = (y+height, x, bi)
                        if best is None or rank < best[0]:
                            best = (rank, bi, variant, x, y, rows)
                        break
        if best is None:
            continue
        _, bi, v, x, y, rows = best
        occupied = grids[bi][1]
        for r, bits in enumerate(rows):
            occupied[y+r] |= bits << x
        b = boards[bi].bounds
        placed.append((key, bi, v, b[0]+x*step-v.bounds[0], b[1]+y*step-v.bounds[1]))
    return placed


def raster_search(boards, items, deadline, *, seed, resolution=192):
    """Bounded joint search over order and permitted angular variants.

    Greedily choosing each part's lowest orientation can block later parts.
    Small chromosomes fix one angle per part, while shared strip masks make
    hundreds of mutations inexpensive. Returned geometry is still vector data.
    """
    if not any(b.polygon.equals(box(*b.bounds)) for b in boards):
        return
    rng = random.Random(seed)
    masks, seen, elite = {}, set(), []
    keys = list(items)
    best = None
    best_stock = None
    for _ in range(4000):
        if deadline is not None and time.perf_counter() >= deadline:
            return
        if elite and rng.random() < .8:
            _, parent_order, parent_angles = rng.choice(elite[:8])
            order, angles = list(parent_order), dict(parent_angles)
            if len(order) > 1 and rng.random() < .5:
                a, b = rng.sample(range(len(order)), 2)
                order[a], order[b] = order[b], order[a]
            for key in rng.sample(order, rng.randint(1, min(2, len(order)))):
                angles[key] = rng.randrange(len(items[key].rotation_variants))
        else:
            order = keys[:]
            rng.shuffle(order)
            angles = {k: rng.randrange(len(items[k].rotation_variants)) for k in keys}
        signature = tuple((k, angles[k]) for k in order)
        if signature in seen:
            continue
        seen.add(signature)
        pool = {k: replace(i, rotation_variants=(i.rotation_variants[angles[k]],))
                for k, i in items.items()}
        raw = raster_layout(boards, pool, deadline, resolution=resolution,
                            order=order, mask_cache=masks)
        area = sum(items[k].area for k, _, _, _, _ in raw)
        # Preserve order-search diversity even when pieces cannot all fit.
        height = max((v.bounds[3]+y for _, _, v, _, y in raw), default=0.)
        rank = (round(area, 6), -height)
        elite.append((rank, order, angles))
        elite.sort(key=lambda entry: entry[0], reverse=True)
        del elite[16:]
        # A taller but narrower layout can leave a larger right-hand strip.
        # Keep the fast height-based elite search, but never filter out an
        # improvement of the actual per-board remainder objective.
        stock, bbox_area = [], 0.
        for bi, board in enumerate(boards):
            bounds = [(v.bounds[0]+x, v.bounds[1]+y, v.bounds[2]+x, v.bounds[3]+y)
                      for _, index, v, x, y in raw if index == bi]
            if not bounds:
                stock.append(board.area if board.polygon.equals(box(*board.bounds)) else 0.)
                continue
            a, b = min(r[0] for r in bounds), min(r[1] for r in bounds)
            c, d = max(r[2] for r in bounds), max(r[3] for r in bounds)
            x0, y0, x1, y1 = board.bounds
            stock.extend(((a-x0)*(y1-y0), (x1-c)*(y1-y0),
                          (b-y0)*(x1-x0), (y1-d)*(x1-x0)))
            bbox_area += (c-a)*(d-b)
        stock_rank = (round(area, 6), round(max(stock, default=0.), 6), -bbox_area)
        if best is None or rank > best or best_stock is None or stock_rank > best_stock:
            best = max(rank, best) if best is not None else rank
            best_stock = max(stock_rank, best_stock) if best_stock is not None else stock_rank
            yield raw


def _column_profile(polygon, step):
    """Conservative lower/upper support in each vertical slab, in board units."""
    x0, y0, x1, y1 = polygon.bounds
    count = max(1, math.ceil((x1-x0)/step))
    edges = np.asarray(polygon.exterior.coords) - (x0, y0)
    left, right = edges[:-1], edges[1:]
    dx = right[:, 0] - left[:, 0]
    # A column's extrema occur at a vertex or where an edge crosses its sides.
    # Vertical edges are covered by the adjacent nonvertical edges' endpoints.
    active = dx != 0
    x, y = left[active].T
    dx = dx[active]
    dy = (right[:, 1]-left[:, 1])[active]
    boundaries = np.arange(count+1)[:, None] * step
    lower = np.full(count, np.inf)
    upper = np.full(count, -np.inf)
    # Bound temporary memory even for imported outlines with many vertices.
    batch = max(1, 65536 // count)
    for start in range(0, len(x), batch):
        edges = slice(start, start + batch)
        t = (boundaries - x[edges]) / dx[edges]
        ta = np.maximum(0, np.minimum(t[:-1], t[1:]))
        tb = np.minimum(1, np.maximum(t[:-1], t[1:]))
        intersects = ta <= tb
        ya = y[edges] + ta * dy[edges]
        yb = y[edges] + tb * dy[edges]
        lower = np.minimum(lower, np.where(intersects, np.minimum(ya, yb), np.inf).min(axis=1))
        upper = np.maximum(upper, np.where(intersects, np.maximum(ya, yb), -np.inf).max(axis=1))
    # Rounding at an exact grid boundary can create one empty trailing slab.
    empty = ~np.isfinite(lower)
    lower[empty], upper[empty] = 0., y1-y0
    return lower, upper


def _profile_drop(windows, roof_mean, lower, upper_mean, height, board_height, waste_weight):
    """Find the best feasible horizontal offset for this orientation."""
    lift = np.maximum((windows - lower).max(axis=1), 0.)
    top = lift + height
    feasible = top <= board_height
    if not feasible.any():
        return None
    # Skyline area gained includes space trapped under ledges. Charging for
    # this reduces gaps that a lowest-height-only choice would leave behind.
    gain = (lift + upper_mean - roof_mean) * len(lower)
    scores = np.where(feasible, top + waste_weight * gain, np.inf)
    column = int(scores.argmin())
    return scores[column], column, lift[column]


def _fill_profile_gaps(layout, board, columns, items, profile, deadline):
    """Move the highest parts into gaps below the skyline, preserving a full fit."""
    x0, y0, x1, y1 = board.bounds
    width, height = x1-x0, y1-y0
    step = width / columns
    placed = list(layout)
    supports = []
    tops = []
    for key, _, v, x, y in placed:
        if time.perf_counter() >= deadline:
            return placed
        wid = items[key].widget_id
        _, (lower, upper, _) = profile(wid, v.angle_degrees, width)
        col = round((x + v.bounds[0] - x0) / step)
        lift = y + v.bounds[1] - y0
        supports.append((col, lower + lift, upper + lift))
        tops.append(y + v.bounds[3] - y0)
    boundary = sorted(range(len(placed)), key=tops.__getitem__, reverse=True)
    probes = np.linspace(0., max(tops), 12)[:, None]
    for index in boundary[:min(48, max(6, len(placed)//6))]:
        if time.perf_counter() >= deadline:
            break
        floors = np.zeros((len(probes), columns))
        ceilings = np.full_like(floors, height)
        # At each probe height, partition every fixed column interval into a
        # blocker below or above. A shape fitting between both envelopes
        # clears all blockers, including parts that straddle the probe.
        for j, (col, lower, upper) in enumerate(supports):
            if j == index:
                continue
            interval = slice(col, col+len(lower))
            below = lower <= probes
            np.maximum(floors[:, interval], upper, out=floors[:, interval], where=below)
            np.minimum(ceilings[:, interval], lower, out=ceilings[:, interval], where=~below)
        key, bi, incumbent, _, _ = placed[index]
        wid = items[key].widget_id
        best = tops[index]
        angles = (v.angle_degrees for v in items[key].rotation_variants)
        for angle in dict.fromkeys((incumbent.angle_degrees, *angles)):
            if time.perf_counter() >= deadline:
                break
            variant, support = profile(wid, angle, width)
            if support is None:
                continue
            lower, upper, _ = support
            if len(lower) > columns:
                continue
            floor_windows = np.lib.stride_tricks.sliding_window_view(floors, len(lower), axis=1)
            ceiling_windows = np.lib.stride_tricks.sliding_window_view(ceilings, len(lower), axis=1)
            lifts = np.maximum(0., (floor_windows - lower).max(axis=-1))
            fits = lifts <= (ceiling_windows - upper).min(axis=-1)
            top = np.where(fits, lifts + variant.bounds[3] - variant.bounds[1], np.inf)
            row, col = np.unravel_index(top.argmin(), top.shape)
            if top[row, col] < best - 1e-8:
                best = top[row, col]
                lift = lifts[row, col]
                placed[index] = (key, bi, variant, x0+col*step-variant.bounds[0], y0+lift-variant.bounds[1])
                supports[index] = (col, lower + lift, upper + lift)
    return placed


def profile_layouts(boards, items, deadline, *, seed, partial_deadline=None):
    """Drop vector outlines onto a skyline, keeping continuous vertical contact.

    Each column reserves the complete outer support of the outline within that
    slab. Ignoring holes in this pass is conservative. Other constructors can
    exploit them. Refinement searches both sides of the locally winning angle.
    """
    stop_at = deadline if partial_deadline is None else min(partial_deadline, deadline)
    if time.perf_counter() >= stop_at:
        return
    board_indices = [i for i, b in enumerate(boards) if b.polygon.equals(box(*b.bounds))]
    if not board_indices:
        return
    columns = min(768, max(160, int(40 * math.sqrt(len(items)))))
    sizes = {}
    for bi in board_indices:
        x0, y0, x1, y1 = boards[bi].bounds
        sizes[bi] = (x1-x0, y1-y0, (x1-x0)/columns)
    widgets = {i.widget_id: i for i in items.values()}
    seeds = {wid: {v.angle_degrees: v for v in i.rotation_variants} for wid, i in widgets.items()}

    @lru_cache(maxsize=8192)
    def profile(widget_id, angle, width):
        variant = seeds[widget_id].get(angle)
        if variant is None:
            variant = widgets[widget_id].variant_at(angle)
        if variant.bounds[2]-variant.bounds[0] > width:
            return variant, None
        lower, upper = _column_profile(variant.polygon, width / columns)
        return variant, (lower, upper, upper.mean())

    rng = random.Random(seed)
    best_order = None
    best_rank = None
    best_layout = None
    improved_at = 0
    for attempt in range(100):
        roofs = {i: np.zeros(columns) for i in board_indices}
        jitter = .35 if attempt else 0.
        order = sorted(items, key=lambda k: items[k].area * (1 + jitter*rng.random()), reverse=True)
        fit_weight = .25 + .25*(attempt % 4)
        refine = attempt % 4 >= 2
        if attempt % 3 == 2 and best_order is not None and len(order) >= 2:
            order, fit_weight, refine = best_order
            order = order.copy()
            for _ in range(max(1, len(order)//32)):
                first, second = rng.sample(range(len(order)), 2)
                order[first], order[second] = order[second], order[first]
        placed = []
        for key in order:
            if time.perf_counter() >= stop_at:
                yield placed
                return
            item = items[key]
            weight = fit_weight / math.sqrt(item.area)
            window_cache = {}

            def best_drop(angles, best):
                for angle in angles:
                    if time.perf_counter() >= stop_at:
                        break
                    for bi in board_indices:
                        width, height, step = sizes[bi]
                        variant, support = profile(item.widget_id, angle, width)
                        a, b, c, d = variant.bounds
                        if support is None or c-a > width or d-b > height:
                            continue
                        lower, upper, upper_mean = support
                        count = len(lower)
                        if count > columns:
                            continue
                        if (bi, count) not in window_cache:
                            windows = np.lib.stride_tricks.sliding_window_view(roofs[bi], count)
                            window_cache[bi, count] = (windows, windows.mean(axis=1))
                        windows, roof_mean = window_cache[bi, count]
                        drop = _profile_drop(windows, roof_mean, lower, upper_mean, d-b, height, weight*step)
                        if drop is None:
                            continue
                        score, column, lift = drop
                        if best is None or score < best[0]:
                            best = (score, bi, column, lift, upper, variant)
                return best

            best = best_drop(seeds[item.widget_id], None)
            if best is None:
                continue
            if item.free_rotation and refine:
                for delta in (7.5, 3.75):
                    angle = best[-1].angle_degrees
                    best = best_drop(((angle-delta) % 360, (angle+delta) % 360), best)
            _, bi, column, lift, upper, variant = best
            roofs[bi][column:column+len(upper)] = lift + upper
            x0, y0, _, _ = boards[bi].bounds
            placed.append((key, bi, variant, x0+column*sizes[bi][2]-variant.bounds[0],
                           y0+lift-variant.bounds[1]))
        top_strip = max((sizes[bi][1] - roofs[bi].max()) * sizes[bi][0] for bi in board_indices)
        rank = (round(sum(items[k].area for k, *_ in placed), 6), top_strip)
        if best_rank is None or rank > best_rank:
            best_order, best_rank = (order, fit_weight, refine), rank
            best_layout = placed
            improved_at = attempt
        if len(placed) == len(items):
            stop_at = deadline
        yield placed
        if len(board_indices) == 1 and len(best_layout) == len(items) and attempt - improved_at >= 6:
            # After six unproductive complete restarts, compact the boundary.
            # Partial layouts retain the remaining search budget for feasibility.
            for _ in range(2):
                if time.perf_counter() >= deadline:
                    break
                best_layout = _fill_profile_gaps(best_layout, boards[board_indices[0]], columns,
                                                 items, profile, deadline)
                yield best_layout
            return
