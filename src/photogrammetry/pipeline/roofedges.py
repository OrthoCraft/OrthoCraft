"""Straighten ragged roof edges in the height model (grid in metres, rows south to north).

The cloud ends unevenly at an eave, and photos laid over a sawtoothed edge come out wavy. Each
even-faced raised region gets straight sides fitted through its boundary. Trees are uneven and
are left alone.
"""
import numpy as np
from osgeo import gdal, ogr
from scipy import ndimage

RISE = 1.8  # metres above the ground around: a roof, or a tree
AROUND = 24.0  # metres: wider than a building
LEAST = 12.0  # square metres
FLAT = 0.75  # share of a roof's cells that lie on an even face
OFF = 0.4  # metres: how ragged an edge may be and still be one straight side
MOST = 0.6  # metres: a corner never moves further than this
GROW = 0.15  # metres the drawing surface reaches past the cloud's edge, to carry the gutter
NICK = 1.5  # metres: a shorter side that only cuts a corner off is left out
RIM = 0.5  # metres in from the eave: the cloud is unsure here, so the roof's face carries on
PITCH = 1.5  # rise over run: steeper than this is a step, not the slope of a roof


def roofs(grid, cell):
    """Labelled even-faced raised regions."""
    step = max(int(round(0.5 / cell)), 1)
    coarse = grid[::step, ::step]
    size = int(round(AROUND / (step * cell))) | 1
    ground = ndimage.maximum_filter(ndimage.minimum_filter(coarse, size), size)
    ground = np.repeat(np.repeat(ground, step, 0), step, 1)[:grid.shape[0], :grid.shape[1]]
    raised = grid - ground > RISE
    high = ndimage.binary_opening(raised, np.ones((5, 5)))
    # Roofs that meet at a step are told apart, so that the step gets straightened too.
    jump = ndimage.maximum_filter(grid, 3) - ndimage.minimum_filter(grid, 3) > 0.2
    labels, n = ndimage.label(high & ~jump)
    for _ in range(8):  # back over the steps themselves and the tips of the teeth
        empty = raised & (labels == 0)
        labels[empty] = ndimage.grey_dilation(labels, 3)[empty]
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        mine = labels[box] == i
        if mine.sum() * cell ** 2 >= LEAST:
            inner = ndimage.binary_erosion(mine, iterations=int(round(0.5 / cell)))
            z = grid[box]
            if inner.any() and (np.abs(z - ndimage.median_filter(z, 9))[inner] < 0.04).mean() >= FLAT:
                continue
        labels[box][mine] = 0
    return labels


def _ring(mask):
    """The outer boundary of a mask as (n, 2) column, row points one cell apart."""
    h, w = mask.shape
    source = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
    source.GetRasterBand(1).WriteArray(mask.astype(np.uint8))
    store = ogr.GetDriverByName("Memory").CreateDataSource("")
    layer = store.CreateLayer("o", geom_type=ogr.wkbPolygon)
    gdal.Polygonize(source.GetRasterBand(1), source.GetRasterBand(1), layer, -1)
    best = max((f.GetGeometryRef().GetGeometryRef(0).Clone() for f in layer),
               key=lambda r: abs(r.GetArea()))
    pts = np.array(best.GetPoints())[:, :2]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)))), 1)
        out.append(a + (b - a) * (np.arange(n) / n)[:, None])
    return np.vstack(out)


def _simplify(ring, off):
    """Indexes of the corners of a closed ring (Douglas and Peucker)."""
    far = int(np.argmax(((ring - ring[0]) ** 2).sum(1)))
    keep = {0, far}
    stack = [(0, far), (far, len(ring))]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p, q = ring[a], ring[b % len(ring)]
        d = q - p
        rel = ring[a + 1:b] - p
        dist = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / max(np.hypot(*d), 1e-9)
        k = int(np.argmax(dist))
        if dist[k] > off:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def _meet(p, u, q, v):
    """Where the line through p along u crosses the one through q along v, or None."""
    det = u[0] * -v[1] + v[0] * u[1]
    if abs(det) <= 0.25 * np.hypot(*u) * np.hypot(*v):
        return None
    return p + u * (((q - p)[0] * -v[1] + v[0] * (q - p)[1]) / det)


def _sharpen(corners, short, most):
    """Corners without the short sides that only cut a corner off: its neighbours run on."""
    corners = list(corners)
    while len(corners) > 4:
        n = len(corners)
        for i in sorted(range(n), key=lambda i: np.hypot(*(corners[(i + 1) % n] - corners[i]))):
            a, b, c, d = (corners[(i + k) % n] for k in (-1, 0, 1, 2))
            if np.hypot(*(c - b)) >= short:
                return np.array(corners)
            new = _meet(a, b - a, d, c - d)
            if new is not None and max(np.hypot(*(new - b)), np.hypot(*(new - c))) <= most:
                corners[i] = new
                del corners[(i + 1) % n]
                break
        else:
            break
    return np.array(corners)


def _widen(corners, by):
    """The polygon with every side moved out this far, its corners staying sharp."""
    x, y = corners.T
    turn = np.sign((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
    along = np.roll(corners, -1, 0) - corners
    along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    out = turn * np.column_stack([along[:, 1], -along[:, 0]])
    moved = corners + out * by
    wide = []
    for i, corner in enumerate(corners):
        new = _meet(moved[i - 1], along[i - 1], moved[i], along[i])
        if new is None or np.hypot(*(new - corner)) > 3 * by:
            new = corner + (out[i - 1] + out[i]) / 2 * by
        wide.append(new)
    return np.array(wide)


def straight(ring, off, most):
    """The ring as straight sides fitted through its ragged points."""
    at = _simplify(ring, off)
    sides = []
    for a, b in zip(at, at[1:] + [at[0] + len(ring)]):
        part = ring[np.arange(a, b + 1) % len(ring)]
        cut = len(part) // 10  # corners are rounded: fit without them
        core = part[cut:len(part) - cut] if len(part) > 12 else part
        middle = core.mean(0)
        _, _, v = np.linalg.svd(core - middle, full_matrices=False)
        sides.append((middle, v[0]))
    corners = []
    for i, index in enumerate(at):
        (p, u), (q, v) = sides[i - 1], sides[i]
        here = ring[index]
        det = u[0] * -v[1] + v[0] * u[1]
        if abs(det) > 0.25:
            t = ((q - p)[0] * -v[1] + v[0] * (q - p)[1]) / det
            new = p + u * t
        else:
            new = (p + u * ((here - p) @ u) + q + v * ((here - q) @ v)) / 2
        if np.hypot(*(new - here)) > most:
            new = here
        corners.append(new)
    return np.array(corners)


def _inside(corners, shape):
    """Which cells have their middle inside the polygon (corners as column, row edges)."""
    source = gdal.GetDriverByName("MEM").Create("", shape[1], shape[0], 1, gdal.GDT_Byte)
    store = ogr.GetDriverByName("Memory").CreateDataSource("")
    layer = store.CreateLayer("p", geom_type=ogr.wkbPolygon)
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for column, row in [*corners, corners[0]]:
        ring.AddPoint_2D(float(column), float(row))
    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetGeometry(polygon)
    layer.CreateFeature(feature)
    gdal.RasterizeLayer(source, [1], layer, burn_values=[1])
    return source.ReadAsArray().astype(bool)


def _face(z, known, cell):
    """The roof's height and slope at its known cells, none of it taken from beyond them."""
    smooth = ndimage.median_filter(z, 5)
    # A step to another roof or to the ground is no slope: carried outwards it dives.
    dr, dc = np.gradient(smooth)
    known = known & (np.hypot(dr, dc) <= PITCH * cell)
    weight = ndimage.gaussian_filter(known.astype(np.float32), 3)
    slopes = [ndimage.gaussian_filter(np.where(known, d, 0).astype(np.float32), 3)
              / np.maximum(weight, 1e-6) for d in np.gradient(smooth)]
    return smooth, slopes


def _carried(z, known, where, cell):
    """Heights for the cells picked by where, on the face of the nearest known cell."""
    smooth, (dr, dc) = _face(z, known, cell)
    _, (r, c) = ndimage.distance_transform_edt(~known, return_indices=True)
    rows, cols = np.nonzero(where)
    rr, cc = r[rows, cols], c[rows, cols]
    return smooth[rr, cc] + dr[rr, cc] * (rows - rr) + dc[rr, cc] * (cols - cc)


def straighten(grid, cell):
    """The grid with the edges of its roofs made straight; which cells changed; and the grid to
    lay photos on, whose roofs also reach over the gutter. Heights are measured from the first."""
    out = grid.copy()
    labels = roofs(grid, cell)
    changed = np.zeros(grid.shape, bool)
    past = []  # (where, mask, heights) of each gutter
    band = int(round(MOST / cell))
    boxes = ndimage.find_objects(labels)
    present = [i for i, box in enumerate(boxes, 1) if box is not None]
    heights = ndimage.median(grid, labels, present) if present else []
    for _, i in sorted(zip(heights, present)):  # the higher roof has the last word at a step
        box = boxes[i - 1]
        box = tuple(slice(max(s.start - 2 * band, 0), min(s.stop + 2 * band, n))
                    for s, n in zip(box, grid.shape))
        mine = ndimage.binary_fill_holes(labels[box] == i)
        if not mine.any():
            continue
        corners = straight(_ring(mine), OFF / cell, MOST / cell)
        corners = _sharpen(corners, NICK / cell, NICK / cell)
        wanted = _inside(corners, mine.shape)
        near = ndimage.binary_dilation(mine, iterations=band) & ~ndimage.binary_erosion(
            mine, iterations=band)
        add, take = wanted & ~mine & near, mine & ~wanted & near
        z = out[box]
        # Added roof carries the roof's face outwards; removed roof becomes the ground beside.
        core = ndimage.binary_erosion(mine, iterations=4)
        add &= z < np.median(z[mine]) + 1.0  # never cut down what stands higher
        if add.any() and core.any():
            z[add] = _carried(grid[box], core, add, cell)
        if take.any():
            outside = ~ndimage.binary_dilation(mine | wanted, iterations=2)
            if outside.any():
                _, (r, c) = ndimage.distance_transform_edt(~outside, return_indices=True)
                z[take] = grid[box][r[take], c[take]]
        changed[box] |= add | take
        # The outermost roof is measured poorly, and photos laid over it bend. Carry the face
        # measured just inside straight out to the edge.
        depth = ndimage.distance_transform_edt(wanted) * cell
        inner = wanted & (depth > RIM) & (depth < 2 * RIM)
        rim = wanted & (depth <= RIM) & near
        if inner.any() and rim.any():
            z[rim] = _carried(grid[box], inner, rim, cell)
            changed[box] |= rim
        gutter = _inside(_widen(corners, GROW / cell), mine.shape) & ~wanted
        gutter &= z < np.median(z[mine]) + 1.0
        known = inner if inner.any() else core
        if gutter.any() and known.any():
            past.append((box, gutter, _carried(grid[box], known, gutter, cell)))
    drawn = out.copy()
    for box, gutter, heights in past:
        drawn[box][gutter] = np.maximum(drawn[box][gutter], heights)
    return out, changed, drawn
