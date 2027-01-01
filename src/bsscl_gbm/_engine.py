"""
Numba engine of BSSCL-GBM: binning, tree growing, prediction, losses.

Data layout
-----------
* The training matrix is stored column by column (``XT[feature, row]``), so building one
  histogram reads memory in order.
* Bin codes of feature ``j`` are ``0 .. nb[j]-1``. The code ``nb[j]`` means "missing".
  A row goes left at a node when ``code <= threshold``; a missing value follows the
  direction that was learned for this node.
* In raw units the same rule is ``x <= raw threshold`` (largest number below the cut), so prediction
  needs no binning, and ONNX and SHAP use exactly the same rule.

A tree is a pair of tables with one line per node (see ``grow_tree``):
    ti = feature (-1 = leaf), threshold, left child (right = left + 1), missing goes left, 3 more words, first row, last row
    tf = value, gain, number of rows, lower limit, upper limit
For a categorical feature the threshold and the 3 words are a set of 256 bits: bit c is 1 when category c goes left.
"""
from time import perf_counter

import numpy as np
from numba import get_num_threads, njit, prange

NO_SPLIT = -1.0e300
CAT_BINS = 255                # 254 categories + all others
CAT_SMOOTH, CAT_L2 = 10.0, 10.0   # groups of categories: weight of the mean gradient 0 when sorting; extra lambda
CAT_RARE, CAT_GROUP = 10, 100     # categories with fewer rows stay on the other side; rows between two tried cuts
PAR_WORK = 60_000             # least work for several cores: about one unit (a nanosecond) per cell of the table
FAST = {"cache": True, "nogil": True, "error_model": "numpy"}
INNER = dict(FAST, no_cpython_wrapper=True, no_cfunc_wrapper=True)      # never called from Python: compiles faster
CHUNK = 4096                  # rows per block in parallel loops; fixed, so results do not depend on the number of cores


@njit(parallel=True, **FAST)
def _wake(spots):
    for c in prange(len(spots)):
        spots[c] += 1.0


def least_work():
    """
    How much work a step needs before it pays to share it between the cores. Waking the others costs a few microseconds
    on a quiet computer, about 50 with numba's simple "workqueue" threads (a Mac without OpenMP) and milliseconds when
    another program uses the cores. So the price is measured now and then, not guessed. It never changes a result.
    """
    spots = np.zeros(get_num_threads())
    _wake(spots)
    clock = perf_counter()
    for _ in range(5):
        _wake(spots)
    price = (perf_counter() - clock) / 5 * 1e9
    return max(PAR_WORK, int(3 * price * len(spots) / max(len(spots) - 1, 1)))


# ─────────────────────────────────────────────────────────────────────────────
# Binning
# ─────────────────────────────────────────────────────────────────────────────
@njit(**FAST)
def greedy_cuts(vals, counts, max_bins):
    """Positions k (cut between vals[k-1] and vals[k]) that give bins of about equal size.
    A value that alone fills a bin gets its own bin (typical for columns with many zeros)."""
    m = len(vals)
    n = 0.0
    for i in range(m):
        n += counts[i]
    out = np.empty(max_bins, dtype=np.int64)
    size = n / max_bins
    rest, rest_bins, big = n, max_bins, np.zeros(m, dtype=np.bool_)
    for i in range(m):
        if counts[i] >= size:
            big[i] = True
            rest -= counts[i]
            rest_bins -= 1
    size = rest / max(rest_bins, 1)
    k, cur = 0, 0.0
    for i in range(m - 1):
        if not big[i]:
            rest -= counts[i]
        cur += counts[i]
        if big[i] or cur >= size or (big[i + 1] and cur >= max(1.0, 0.5 * size)):
            if k == max_bins - 1:
                break
            out[k] = i + 1
            k += 1
            cur = 0.0
            if not big[i]:
                rest_bins -= 1
                size = rest / max(rest_bins, 1)
    return out[:k]


@njit(**FAST)
def _cell_table(cuts, nb, cells):
    """Hybrid binning, step 1: cut the range of each column into equal cells and note where the cuts of each cell start.
    Cell numbers never decrease with the value, so the search inside one cell gives exactly the result of a full search."""
    p = len(nb)
    table, low, scale = np.zeros((p, cells + 2), dtype=np.int32), np.zeros(p), np.zeros(p)
    for j in range(p):
        m = nb[j] - 1
        width = cuts[j, m - 1] - cuts[j, 0] if m > 1 else 0.0
        if width > 0.0 and np.isfinite(width) and np.isfinite(cells / width):
            low[j], scale[j] = cuts[j, 0], cells / width
            k = 0
            for g in range(cells + 2):
                while k < m and np.int64((cuts[j, k] - low[j]) * scale[j]) < g:
                    k += 1
                table[j, g] = k
    return table, low, scale


@njit(**INNER)
def _bin_block(X, cuts, nb, table, low, scale, out, a, b):
    """Code = number of cuts <= value."""
    cells = table.shape[1] - 2
    for j in range(X.shape[1]):
        c, m, t, o, l, z = cuts[j], nb[j], table[j], out[j], low[j], scale[j]
        for i in range(a, b):
            v = X[i, j]
            if v != v:
                o[i] = m
                continue
            x, y = 0, m - 1
            if z > 0.0:                                # step 2: look only at the cuts of the value's own cell
                k = np.int64(min(max((v - l) * z, 0.0), float(cells)))
                x, y = np.int64(t[k]), np.int64(t[k + 1])
            while y - x > 4:
                mid = (x + y) >> 1
                if c[mid] <= v:
                    x = mid + 1
                else:
                    y = mid
            while x < y and c[x] <= v:
                x += 1
            o[i] = x


@njit(parallel=True, **FAST)
def _bin_par(X, cuts, nb, table, low, scale, out, step):
    n = X.shape[0]
    for c in prange((n + step - 1) // step):
        _bin_block(X, cuts, nb, table, low, scale, out, c * step, min(n, (c + 1) * step))


@njit(**FAST)
def _bin_ser(X, cuts, nb, table, low, scale, out, step):
    n = X.shape[0]
    for c in range((n + step - 1) // step):
        _bin_block(X, cuts, nb, table, low, scale, out, c * step, min(n, (c + 1) * step))


def bin_columns(X, cuts, nb, par=None):
    """Codes as (features, rows), uint8 whenever no column has more than 255 bins."""
    n, p = X.shape
    out = np.empty((p, n), dtype=np.uint8 if int(nb.max()) <= 255 else np.uint16)
    grid = _cell_table(cuts, nb, 4096) if n > 10_000 else (np.zeros((p, 2), dtype=np.int32), np.zeros(p), np.zeros(p))
    (_bin_par if par and n * p * 4 > par else _bin_ser)(X, cuts, nb, *grid, out, max(64, 16384 // max(p, 1)))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Split search
# ─────────────────────────────────────────────────────────────────────────────
# A histogram segment h[b] = (sum of gradients, sum of hessians, number of rows) of bin b; h[nb] = missing values.
# ``occ`` holds the bins that contain rows, in order. Small nodes fill few bins, so walking this list instead of
# all 255 bins makes small data 2 to 3 times faster and changes no result.

@njit(**INNER)
def _scan_plain(h, occ, m, G, H, C, lam, mcw, min_leaf):
    """Best threshold of a column without missing values in this node. Maximises GL²/(HL+λ) + GR²/(HR+λ);
    fractions are compared by cross-multiplication, which saves the two divisions per bin."""
    num, den, at = -1.0, 1.0, -1
    bG = bH = bC = 0.0
    GL = HL = CL = 0.0
    total = H + lam
    for i in range(m - 1):
        b = occ[i]
        GL += h[b, 0]
        HL += h[b, 1]
        CL += h[b, 2]
        if CL < min_leaf or HL < mcw or H - HL < mcw:
            continue
        if C - CL < min_leaf:
            break
        x, y, GR = HL + lam, total - HL, G - GL
        u, v = GL * GL * y + GR * GR * x, x * y
        if u * den > num * v:
            num, den, at = u, v, i
            bG, bH, bC = GL, HL, CL
    return (num / den if at >= 0 else NO_SPLIT), at, bG, bH, bC


@njit(**INNER)
def _bounded_gain(GL, HL, GR, HR, lam, lo, hi, sign):
    """Loss reduction of two children whose values must stay in [lo, hi] and keep the monotone order."""
    wl = min(max(-GL / (HL + lam), lo), hi)
    wr = min(max(-GR / (HR + lam), lo), hi)
    if sign * (wr - wl) < 0.0:
        return NO_SPLIT
    return -(2.0 * GL * wl + (HL + lam) * wl * wl) - (2.0 * GR * wr + (HR + lam) * wr * wr)


@njit(**INNER)
def _scan_full(h, occ, m, nb, G, H, C, lam, mcw, min_leaf, lo, hi, sign):
    """Best threshold with missing values (both directions are tried at every threshold) and value limits."""
    Gm, Hm, Cm = h[nb, 0], h[nb, 1], h[nb, 2]
    best, at, side = NO_SPLIT, -1, False
    bG = bH = bC = 0.0
    GL = HL = CL = 0.0
    for i in range(m):
        b = occ[i]
        GL += h[b, 0]
        HL += h[b, 1]
        CL += h[b, 2]
        for d in range(2 if Cm > 0.0 else 1):          # d = 0: missing values go right, d = 1: left
            gl, hl, cl = GL + d * Gm, HL + d * Hm, CL + d * Cm
            if cl < min_leaf or C - cl < min_leaf or hl < mcw or H - hl < mcw:
                continue
            gain = _bounded_gain(gl, hl, G - gl, H - hl, lam, lo, hi, sign)
            if gain > best:
                best, at, side = gain, i, d == 1
                bG, bH, bC = gl, hl, cl
    return best, at, side, bG, bH, bC


@njit(**INNER)
def _scan_category(h, occ, m, G, H, C, lam, mcw, min_leaf, lo, hi, bits):
    """Best two groups of categories. Two ways, the larger gain wins:
    one category against all others, and, for larger groups, the categories sorted by mean gradient and cut in two
    (Fisher 1958). The second way can choose among very many groups, so it has a penalty, leaves categories with few
    rows on the other side and does not try every cut."""
    key = np.empty(CAT_BINS, dtype=np.float64)
    ids = np.empty(CAT_BINS, dtype=np.int64)
    best, at, way, u = NO_SPLIT, -1, 0, 0
    bG = bH = bC = 0.0
    for i in range(m):
        b = np.int64(occ[i])
        GL, HL, CL = h[b, 0], h[b, 1], h[b, 2]
        if CL >= min_leaf and C - CL >= min_leaf and HL >= mcw and H - HL >= mcw:
            gain = _bounded_gain(GL, HL, G - GL, H - HL, lam, lo, hi, 0)
            if gain > best:
                best, at, bG, bH, bC = gain, b, GL, HL, CL
        if CL >= CAT_RARE:                             # insertion sort, stable
            k = GL / (HL + CAT_SMOOTH)
            j = u - 1
            while j >= 0 and key[j] > k:
                key[j + 1], ids[j + 1] = key[j], ids[j]
                j -= 1
            key[j + 1], ids[j + 1] = k, b
            u += 1
    for w in range(2 if u > 2 else 0):                 # from the low end, from the high end
        GL = HL = CL = since = 0.0
        for i in range(u):
            b = ids[i] if w == 0 else ids[u - 1 - i]
            GL += h[b, 0]
            HL += h[b, 1]
            CL += h[b, 2]
            since += h[b, 2]
            if CL < min_leaf or HL < mcw or H - HL < mcw or since < CAT_GROUP:
                continue
            if C - CL < min_leaf:
                break
            since = 0.0
            gain = _bounded_gain(GL, HL, G - GL, H - HL, lam + CAT_L2, lo, hi, 0)
            if gain > best:
                best, at, way, bG, bH, bC = gain, i, w + 1, GL, HL, CL
    big_left = bC > C - bC                             # categories without rows here follow the larger child
    for k in range(4):
        bits[k] = -1 if big_left else 0
    for i in range(m):
        b = np.int64(occ[i])
        bits[b >> 6] &= ~(np.int64(1) << (b & 63))
    for i in range(u if way > 0 else 0):
        if (i <= at) if way == 1 else (i >= u - 1 - at):
            bits[ids[i] >> 6] |= np.int64(1) << (ids[i] & 63)
    if way == 0 and at >= 0:
        bits[at >> 6] |= np.int64(1) << (at & 63)
    return best, big_left, way > 0, bG, bH, bC


@njit(**INNER)
def _column(c, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job):
    """One column of one step: histogram of the smaller child, larger child = parent - smaller child, best splits."""
    j, o, nb = info[c, 0], info[c, 1], info[c, 2]
    s, e, small, large = job[1], job[2], job[3], job[4]
    x = XT[j]
    h, L = hist[small, o:o + nb + 1], occ[small, o:o + nb + 1]        # L[nb] = number of entries in L
    q, P = (hist[large, o:o + nb + 1], occ[large, o:o + nb + 1]) if large >= 0 else (h, L)
    filled = np.int64(P[nb]) if large >= 0 else nb
    for i in range(filled + 1):
        b = nb if i == filled else np.int64(P[i]) if large >= 0 else i
        h[b, 0] = h[b, 1] = h[b, 2] = 0.0
    for k in range(e - s):
        b = x[idx[s + k]]
        h[b, 0] += gh[k, 0]
        h[b, 1] += gh[k, 1]
        h[b, 2] += 1.0
    m = z = 0
    if large >= 0:
        for i in range(filled):
            b = P[i]
            L[m] = b
            m += 1 if h[b, 2] > 0.0 else 0
            q[b, 0] -= h[b, 0]
            q[b, 1] -= h[b, 1]
            q[b, 2] -= h[b, 2]
            P[z] = b
            z += 1 if q[b, 2] > 0.0 else 0
        P[nb] = z
        q[nb, 0] -= h[nb, 0]
        q[nb, 1] -= h[nb, 1]
        q[nb, 2] -= h[nb, 2]
    else:
        for b in range(nb):
            L[m] = b
            m += 1 if h[b, 2] > 0.0 else 0
    L[nb] = m

    lam, mcw, min_leaf = stat[2, 0], stat[2, 1], stat[2, 2]
    for w in range(job[5], job[6]):                    # 0 = smaller child, 1 = larger child
        R[c, w, 0] = NO_SPLIT
        if not allowed[j]:
            continue
        u, O, m = (h, L, m) if w == 0 else (q, P, z)
        G, H, C, lo, hi = stat[w, 0], stat[w, 1], stat[w, 2], stat[w, 3], stat[w, 4]
        missing = u[nb, 2] > 0.0
        if info[c, 3] != 0:                            # left: bit 0 = side of unknown categories, bit 1 = with penalty
            gain, big, extra, gl, hl, cl = _scan_category(u, O, m, G, H, C, lam, mcw, min_leaf, lo, hi, T[c, w])
            side = (1.0 if big else 0.0) + (2.0 if extra else 0.0)
        else:
            if missing or job[7] != 0:
                gain, at, left, gl, hl, cl = _scan_full(u, O, m, nb, G, H, C, lam, mcw, min_leaf, lo, hi, info[c, 4])
            else:
                gain, at, gl, hl, cl = _scan_plain(u, O, m, G, H, C, lam, mcw, min_leaf)
                left = False
            if at < 0:
                continue
            if not missing:                            # nothing to learn here: a missing value follows the larger child
                left = cl > C - cl
            T[c, w, 0], side = np.int64(O[at]), 1.0 if left else 0.0
        R[c, w, 0], R[c, w, 1], R[c, w, 2], R[c, w, 3], R[c, w, 4] = gain, side, gl, hl, cl


@njit(**INNER)
def _goes_left(code, node, nb, cat):
    """node = one line of ti."""
    if cat != 0:
        c = np.int64(code)
        return (node[1 if c < 64 else 3 + (c >> 6)] >> (c & 63)) & 1 == 1
    if code == nb:
        return node[3] == 1
    return code <= node[1]


@njit(**INNER)
def _divide(x, src, a, e, rule, nb, ml, cat, left, right, l, r):
    """Stable: left[l..] and right[r..] get the row numbers of both sides in their old order.
    rule = threshold, or the set of categories that go left."""
    thr, miss = rule[0], nb if ml else -1
    for k in range(a, e):
        i = src[k]
        v = np.int64(x[i])
        if cat:
            go = (rule[v >> 6] >> (v & 63)) & 1
        else:
            go = np.int64(v <= thr) | np.int64(v == miss)
        left[l] = i
        right[r] = i
        l += go
        r += 1 - go
    return l


@njit(**INNER)
def _block(c, XT, idx, job, gh, GH, buf):
    """Piece c of the steps that work on rows."""
    op, a = job[0], job[1] + c * CHUNK
    e = min(job[2], a + CHUNK)
    n = 16 + 4 * c                                     # counters of this block: rows left, rows right, their places
    if op == 1:                                        # copy the gradients in the order of the rows
        for k in range(a, e):
            i = idx[k]
            gh[k - job[1], 0] = GH[i, 0]
            gh[k - job[1], 1] = GH[i, 1]
    elif op == 2:                                      # divide one block of rows
        job[n] = _divide(XT[job[3]], idx, a, e, job[9:13], job[5], job[6] != 0, job[7] != 0, buf[0], buf[1], a, a) - a
        job[n + 1] = e - a - job[n]
    else:                                              # move the two parts of the block to their places
        for k in range(job[n]):
            idx[job[n + 2] + k] = buf[0, a + k]
        for k in range(job[n + 1]):
            idx[job[n + 3] + k] = buf[1, a + k]


@njit(parallel=True, **INNER)
def _parallel(op, s, e, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job, GH, buf):
    """One step on all cores: op 0 works on the columns, the others on blocks of rows. A single parallel function
    for all steps keeps the compile time low."""
    job[0], job[1], job[2] = op, s, e
    count = len(info) if op == 0 else (e - s + CHUNK - 1) // CHUNK
    for c in prange(count):
        if op == 0:
            _column(c, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job)
        else:
            _block(c, XT, idx, job, gh, GH, buf)


# ─────────────────────────────────────────────────────────────────────────────
# Growing one tree
# ─────────────────────────────────────────────────────────────────────────────
@njit(**INNER)
def _keep_best(q, w, node, depth, order, slot, stat, bounded, R, T, ci, cf, ct):
    """Best column for one leaf; the leaf enters the list of open leaves at place q when it can be split."""
    best, at = NO_SPLIT, -1
    for c in range(R.shape[0]):
        if R[c, w, 0] > best:
            best, at = R[c, w, 0], c
    if at < 0:
        return False
    G, H = stat[w, 0], stat[w, 1] + stat[2, 0]
    z = -G / H
    if bounded:
        z = min(max(z, stat[w, 3]), stat[w, 4])
    ci[q, 0], ci[q, 1], ci[q, 2], ci[q, 3], ci[q, 4], ci[q, 5] = node, depth, order, slot, at, np.int64(R[at, w, 1])
    cf[q, 0] = best + 2.0 * G * z + H * z * z
    for k in range(4):
        ct[q, k] = T[at, w, k]
    cf[q, 1], cf[q, 2], cf[q, 3] = G, stat[w, 1], stat[w, 2]
    cf[q, 4], cf[q, 5], cf[q, 6] = R[at, w, 2], R[at, w, 3], R[at, w, 4]
    return True


@njit(**INNER)
def _take_slot(used, ci, cf):
    """An unused histogram, or the one of the least promising open leaf (counted again if that leaf is split after all)."""
    for k in range(len(used)):
        if not used[k]:
            used[k] = True
            return k
    low, at = np.inf, 0
    for q in range(len(ci)):
        if ci[q, 0] >= 0 and ci[q, 3] >= 0 and cf[q, 0] < low:
            low, at = cf[q, 0], q
    k = ci[at, 3]
    ci[at, 3] = -1
    return k


@njit(**FAST)
def grow_tree(XT, GH, idx, info, groups, max_leaves, max_depth, min_leaf, mcw, lam, gamma, level, hist, occ, buf, gh, par):
    """
    level = False: always split the leaf with the largest gain, at most max_leaves leaves.
    level = True : split every node down to max_depth (nearest to the root first), then cut back splits with gain <= gamma.

    GH     (rows, 2)   gradient and hessian of every row
    idx    rows of this tree; reordered here: node v owns idx[first row:last row]
    info   one line per column: column, first bin, number of bins, is a category, monotone direction
    groups interaction limits, one line per group of columns that may work together
    min_leaf, mcw, lam, gamma: min_samples_leaf, min_child_weight, reg_lambda, gamma
    hist, occ, buf, gh: working memory

    Returns ti = (feature, threshold, left child, missing goes left, 3 more words of the set of categories, first row, last row)
        and tf = (value, gain, rows, lower limit, upper limit) of every node, and the depth of the tree.
    par is None or the least work for several cores. With None the parallel code is not even compiled, so small data start faster.
    """
    n, m, p = len(idx), len(info), XT.shape[0]
    min_leaf = max(min_leaf, 1.0)
    full = 2.0 ** min(max_depth, 40)
    top_leaves = min(float(max_leaves), full, n // min_leaf + 1.0)
    ti = np.full((int(2 * top_leaves + 1), 9), -1, dtype=np.int64)
    tf = np.zeros((int(2 * top_leaves + 1), 5))
    depth_first = level and max_leaves >= full         # the order does not matter then, and few histograms stay open
    Q = int(min(top_leaves, max_depth + 1.0) if depth_first else top_leaves) + 2
    ci = np.full((Q, 6), -1, dtype=np.int64)           # open leaves: node, depth, order, histogram, column, missing left
    cf = np.zeros((Q, 7))                              # gain; G, H, rows of the leaf; G, H, rows of its left child
    ct = np.zeros((Q, 4), dtype=np.int64)              # threshold or set of categories
    used = np.zeros(hist.shape[0], dtype=np.bool_)
    ng = len(groups)
    alive = np.ones((Q, max(ng, 1)), dtype=np.bool_)
    here = np.ones(max(ng, 1), dtype=np.bool_)
    bounded = False
    for c in range(m):
        bounded = bounded or info[c, 4] != 0
    R, T = np.zeros((m, 2, 5)), np.zeros((m, 2, 4), dtype=np.int64)
    stat, allowed = np.zeros((3, 5)), np.ones(p, dtype=np.bool_)
    job = np.zeros(16 + 4 * (n // CHUNK + 1), dtype=np.int64)
    stat[2, 0], stat[2, 1], stat[2, 2] = lam, mcw, min_leaf

    G = H = 0.0
    for k in range(n):
        i = idx[k]
        gh[k, 0], gh[k, 1] = GH[i, 0], GH[i, 1]
        G += gh[k, 0]
        H += gh[k, 1]
    ti[0, 7], ti[0, 8] = 0, n
    tf[0, 0], tf[0, 2], tf[0, 3], tf[0, 4] = -G / (H + lam) if H + lam > 0 else 0.0, n, -np.inf, np.inf
    nodes, leaves, order, d, s, e, small, large, node0, node1 = 1, 1, 0, 0, 0, n, 0, -1, 0, -1
    deepest = 0
    stat[0, 0], stat[0, 1], stat[0, 2], stat[0, 3], stat[0, 4] = G, H, n, -np.inf, np.inf
    first, last = 0, 1 if max_depth > 0 and n >= 2 * min_leaf and H >= 2 * mcw else 0
    used[0] = last == 1

    while leaves < max_leaves:
        # ── histograms and best splits of the new leaves: w = 0 the smaller one, w = 1 the larger one ──
        if last > first:
            job[1], job[2], job[3], job[4], job[5], job[6], job[7] = s, e, small, large, first, last, bounded
            if par is not None and (e - s + 800) * m > par:
                _parallel(0, s, e, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job, GH, buf)
            else:
                for c in range(m):
                    _column(c, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job)
            for w in range(2 if large >= 0 else 1):
                slot, kept = small if w == 0 else large, False
                if first <= w < last:
                    q = 0
                    while ci[q, 0] >= 0:
                        q += 1
                    order += 1
                    kept = _keep_best(q, w, node0 if w == 0 else node1, d, order, slot, stat, bounded, R, T, ci, cf, ct)
                    for g in range(ng):
                        alive[q, g] = here[g]
                used[slot] = kept
        # ── which leaf next? ──
        q, top = -1, gamma
        for c in range(Q):
            if ci[c, 0] >= 0:
                if level:
                    if q < 0 or (ci[c, 2] > ci[q, 2]) == depth_first:
                        q = c
                elif cf[c, 0] > top:
                    q, top = c, cf[c, 0]
        if q < 0:
            break
        v, d = ci[q, 0], ci[q, 1] + 1
        deepest = max(deepest, d)
        c, rule, ml, large = ci[q, 4], ct[q], ci[q, 5], ci[q, 3]
        j, nb, cat, sign = info[c, 0], info[c, 2], info[c, 3], info[c, 4]
        s, e = ti[v, 7], ti[v, 8]
        ci[q, 0] = -1
        # ── divide its rows ──
        middle = s
        if par is not None and e - s > max(8 * CHUNK, par // 3):
            job[3], job[5], job[6], job[7] = j, nb, ml & 1, cat
            for k in range(4):
                job[9 + k] = rule[k]
            _parallel(2, s, e, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job, GH, buf)
            for w in range(2):
                for k in range(16, 16 + 4 * ((e - s + CHUNK - 1) // CHUNK), 4):
                    job[k + 2 + w] = middle
                    middle += job[k + w]
            middle = job[19]
            _parallel(3, s, e, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job, GH, buf)
        else:
            middle = _divide(XT[j], idx, s, e, rule, nb, ml & 1 == 1, cat != 0, idx, buf[1], s, 0)
            for k in range(e - middle):
                idx[middle + k] = buf[1, k]
        # ── the two children ──
        a, b = nodes, nodes + 1
        nodes += 2
        leaves += 1
        ti[v, 0], ti[v, 1], ti[v, 2], ti[v, 3], tf[v, 1] = j, rule[0], a, ml & 1, cf[q, 0]
        for k in range(1, 4):
            ti[v, 3 + k] = rule[k]
        ti[a, 7], ti[a, 8], ti[b, 7], ti[b, 8] = s, middle, middle, e
        GL, HL, CL = cf[q, 4], cf[q, 5], cf[q, 6]
        GR, HR, CR = cf[q, 1] - GL, cf[q, 2] - HL, cf[q, 3] - CL
        lo, hi = tf[v, 3], tf[v, 4]
        L2 = lam + CAT_L2 if ml > 1 else lam
        wl = min(max(-GL / (HL + L2), lo), hi)
        wr = min(max(-GR / (HR + L2), lo), hi)
        tf[a, 0], tf[a, 2], tf[a, 3], tf[a, 4] = wl, CL, lo, hi
        tf[b, 0], tf[b, 2], tf[b, 3], tf[b, 4] = wr, CR, lo, hi
        if sign != 0:                                  # monotone rule: nothing below may cross the middle of the two values
            half = 0.5 * (wl + wr)
            tf[a, 4 if sign > 0 else 3] = half
            tf[b, 3 if sign > 0 else 4] = half
        # ── can they be split again? ──
        node0, node1 = (b, a) if CL > CR else (a, b)
        for w in range(2):
            u = node0 if w == 0 else node1
            stat[w, 0], stat[w, 1], stat[w, 2] = (GL, HL, CL) if u == a else (GR, HR, CR)
            stat[w, 3], stat[w, 4] = tf[u, 3], tf[u, 4]
        first = 0 if stat[0, 2] >= 2 * min_leaf and stat[0, 1] >= 2 * mcw else 1
        last = 2 if stat[1, 2] >= 2 * min_leaf and stat[1, 1] >= 2 * mcw else 1
        if last <= first or leaves >= max_leaves or d >= max_depth:
            first = last = 0
            if large >= 0:
                used[large] = False
            continue
        if ng > 0:                                     # interaction limits: groups that hold every column used so far
            allowed[:] = False
            for g in range(ng):
                here[g] = alive[q, g] and groups[g, j]
                if here[g]:
                    for f in range(p):
                        allowed[f] = allowed[f] or groups[g, f]
        # ── the smaller child is counted, the larger one is parent - smaller ──
        small = _take_slot(used, ci, cf)
        u = node0
        if large < 0:                                  # the parent's histogram was given away: count it again first
            large, u = _take_slot(used, ci, cf), v
        while True:
            s, e = ti[u, 7], ti[u, 8]
            if par is not None and e - s > max(8 * CHUNK, par // 3):
                _parallel(1, s, e, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job, GH, buf)
            else:
                for k in range(s, e):
                    i = idx[k]
                    gh[k - s, 0], gh[k - s, 1] = GH[i, 0], GH[i, 1]
            if u == node0:
                break
            job[1], job[2], job[3], job[4], job[5], job[6] = s, e, large, -1, 0, 0
            for c in range(m):
                _column(c, XT, idx, gh, info, hist, occ, stat, allowed, R, T, job)
            u = node0

    if level:                                          # cut back, children before parents
        for v in range(nodes - 1, -1, -1):
            if ti[v, 0] >= 0 and ti[ti[v, 2], 0] < 0 and ti[ti[v, 2] + 1, 0] < 0 and tf[v, 1] <= gamma:
                ti[v, 0], ti[v, 2], tf[v, 1] = -1, -1, 0.0
    return ti[:nodes], tf[:nodes], deepest


@njit(**INNER)
def _median(v, w):
    """Median, or the point where half of the weight is reached when w has entries."""
    o, m = np.argsort(v), len(v)
    if len(w) == 0:
        return v[o[m // 2]] if m % 2 else 0.5 * (v[o[m // 2 - 1]] + v[o[m // 2]])
    total, c = w.sum(), 0.0
    for i in range(m):
        c += w[o[i]]
        if c >= 0.5 * total:
            return v[o[i]]
    return v[o[m - 1]]


@njit(**FAST)
def median_leaves(ti, tf, idx, gap, weight):
    """Absolute error: the best value of a leaf is the median of its errors, not the mean of their signs."""
    for v in range(len(ti)):
        rows = idx[ti[v, 7]:ti[v, 8]]
        if len(rows):
            z = _median(gap[rows], weight[rows] if len(weight) else weight)
            tf[v, 0] = min(max(z, tf[v, 3]), tf[v, 4])


# ─────────────────────────────────────────────────────────────────────────────
# Using a tree on the training matrix.  F is (rows, classes), k the class of the tree
# ─────────────────────────────────────────────────────────────────────────────
@njit(**FAST)
def add_leaves(ti, tf, idx, F, k, lr):
    """F += lr * tree for the rows that grew the tree. No search needed: idx is sorted by leaf."""
    stack, top = np.zeros(len(ti) + 1, dtype=np.int64), 1
    while top > 0:
        top -= 1
        v = stack[top]
        if ti[v, 0] >= 0:
            stack[top], stack[top + 1] = ti[v, 2], ti[v, 2] + 1
            top += 2
        else:
            z = lr * tf[v, 0]
            for i in range(ti[v, 7], ti[v, 8]):
                F[idx[i], k] += z


@njit(**FAST)
def _add_block(XT, rows, a, b, ti, tf, nb, is_cat, F, k, lr):
    for i in range(a, b):
        r, v = rows[i], 0
        while ti[v, 0] >= 0:
            j = ti[v, 0]
            v = ti[v, 2] + (0 if _goes_left(XT[j, r], ti[v], nb[j], is_cat[j]) else 1)
        F[r, k] += lr * tf[v, 0]


@njit(parallel=True, **FAST)
def _add_par(XT, rows, ti, tf, nb, is_cat, F, k, lr):
    n = len(rows)
    for c in prange((n + CHUNK - 1) // CHUNK):
        _add_block(XT, rows, c * CHUNK, min(n, (c + 1) * CHUNK), ti, tf, nb, is_cat, F, k, lr)


def add_rows(XT, rows, ti, tf, nb, is_cat, F, k, lr, par=None):
    """F += lr * tree for any rows of a binned matrix."""
    if par and len(rows) > max(4 * CHUNK, par // 15):
        _add_par(XT, rows, ti, tf, nb, is_cat, F, k, lr)
    elif len(rows):
        _add_block(XT, rows, 0, len(rows), ti, tf, nb, is_cat, F, k, lr)


# ─────────────────────────────────────────────────────────────────────────────
# Drawing rows
# ─────────────────────────────────────────────────────────────────────────────
@njit(**FAST)
def draw(u, k):
    """k of len(u) numbers without repetition, every set equally likely, in increasing order. Also returns the others."""
    n = len(u)
    a, b = np.empty(k, dtype=np.int32), np.empty(n - k, dtype=np.int32)
    x = y = 0
    for i in range(n):
        if u[i] * (n - i) < k - x:
            a[x] = i
            x += 1
        else:
            b[y] = i
            y += 1
    return a, b


# ─────────────────────────────────────────────────────────────────────────────
# Losses: GH[class, row] = (gradient, hessian) and the mean loss of the current scores in one pass.
# 16 probabilities are multiplied before one logarithm is taken; they are at least 1e-15 each, so nothing underflows.
# ─────────────────────────────────────────────────────────────────────────────
@njit(**INNER)
def _binary_block(y, F, w, focal, GH, a, b):
    s, q = 0.0, 1.0
    for i in range(a, b):
        p = 1.0 / (1.0 + np.exp(-min(max(F[i, 0], -500.0), 500.0)))
        t = p if y[i] > 0 else 1.0 - p                 # probability of the true class
        q *= min(max(t, 1e-15), 1.0 - 1e-15)
        if i % 16 == 15:
            s -= np.log(q)
            q = 1.0
        z = w[i]
        if focal > 0.0:
            z *= (1.0 - t) ** focal
        GH[0, i, 0] = z * (p - 1.0 if y[i] > 0 else p)
        GH[0, i, 1] = z * p * (1.0 - p)
    return s - np.log(q)


@njit(**INNER)
def _softmax_block(y, F, w, focal, GH, a, b):
    K = F.shape[1]
    s, q = 0.0, 1.0
    p = np.empty(K)
    for i in range(a, b):
        top = F[i, 0]
        for k in range(1, K):
            top = max(top, F[i, k])
        t = 0.0
        for k in range(K):
            p[k] = np.exp(F[i, k] - top)
            t += p[k]
        for k in range(K):
            z = p[k] / t
            GH[k, i, 0] = w[i] * z
            GH[k, i, 1] = max(w[i] * z * (1.0 - z), 1e-8)
        GH[y[i], i, 0] -= w[i]
        q *= min(max(p[y[i]] / t, 1e-15), 1.0 - 1e-15)
        if i % 16 == 15:
            s -= np.log(q)
            q = 1.0
    return s - np.log(q)


@njit(**INNER)
def _loss_block(y, F, w, focal, GH, a, b):
    return _softmax_block(y, F, w, focal, GH, a, b) if F.shape[1] > 1 else _binary_block(y, F, w, focal, GH, a, b)


@njit(parallel=True, **FAST)
def _loss_par(y, F, w, focal, GH):
    n = len(y)
    s = np.zeros((n + CHUNK - 1) // CHUNK)
    for c in prange(len(s)):
        s[c] = _loss_block(y, F, w, focal, GH, c * CHUNK, min(n, (c + 1) * CHUNK))
    return s


@njit(**FAST)
def _loss_ser(y, F, w, focal, GH):
    n = len(y)
    s = np.zeros((n + CHUNK - 1) // CHUNK)
    for c in range(len(s)):
        s[c] = _loss_block(y, F, w, focal, GH, c * CHUNK, min(n, (c + 1) * CHUNK))
    return s


def class_loss(y, F, w, focal, GH, par=None):
    """Log loss. y holds 0 .. K-1; F has one column for two classes and K columns for K > 2 classes."""
    return (_loss_par if par and F.size > max(8 * CHUNK, par // 10) else _loss_ser)(y, F, w, focal, GH).sum() / len(y)


@njit(**FAST)
def number_loss(y, F, w, mae, GH):
    """Squared error, or absolute error when mae is true."""
    s = 0.0
    for i in range(len(y)):
        r = F[i, 0] - y[i]
        s += abs(r) if mae else r * r
        GH[0, i, 0] = w[i] * ((1.0 if r > 0.0 else -1.0 if r < 0.0 else 0.0) if mae else r)
        GH[0, i, 1] = w[i]
    return s / len(y)


@njit(**FAST)
def ndcg(y, F, start):
    """Mean NDCG over the queries that have a relevant row. start = first row of every query, then the end."""
    total, used = 0.0, 0
    for q in range(len(start) - 1):
        a, b = y[start[q]:start[q + 1]], F[start[q]:start[q + 1], 0]
        if len(a) < 2:
            continue
        o, best = np.argsort(-b), np.sort(a)[::-1]
        dcg = ideal = 0.0
        for i in range(len(a)):
            z = 1.0 / np.log2(i + 2.0)
            dcg += (2.0 ** a[o[i]] - 1.0) * z
            ideal += (2.0 ** best[i] - 1.0) * z
        if ideal > 0.0:
            total += dcg / ideal
            used += 1
    return total / used if used else 0.0


@njit(**INNER)
def _lambda_query(y, F, GH, top):
    """
    Gradients of the pairs with a row among the first ``top`` places. As in LightGBM, a pair counts less when its scores
    already lie far apart, and queries with a large sum are damped, so that no single query rules a tree.
    """
    n = len(y)
    o, best = np.argsort(-F), np.sort(y)[::-1]
    ideal, total = 0.0, 0.0
    for i in range(min(n, top)):
        ideal += (2.0 ** best[i] - 1.0) / np.log2(i + 2.0)
    if ideal == 0.0:
        return
    apart = F[o[0]] != F[o[n - 1]]
    for i in range(min(n, top)):
        for k in range(i + 1, n):
            a, b = o[i], o[k]
            if y[a] == y[b]:
                continue
            hi, lo = (a, b) if y[a] > y[b] else (b, a)
            z = F[hi] - F[lo]
            delta = (2.0 ** y[hi] - 2.0 ** y[lo]) * (1.0 / np.log2(i + 2.0) - 1.0 / np.log2(k + 2.0)) / ideal
            if apart:
                delta /= 0.01 + abs(z)
            rho = 1.0 / (1.0 + np.exp(min(max(z, -50.0), 50.0)))
            GH[hi, 0] -= delta * rho
            GH[lo, 0] += delta * rho
            GH[hi, 1] += delta * rho * (1.0 - rho)
            GH[lo, 1] += delta * rho * (1.0 - rho)
            total += 2.0 * delta * rho
    if total > 0.0:
        damp = np.log2(1.0 + total) / total
        for i in range(n):
            GH[i, 0] *= damp
            GH[i, 1] *= damp


@njit(**INNER)
def _rank_block(y, F, start, GH, u, v):
    for q in range(u, v):
        a, b = start[q], start[q + 1]
        if b - a >= 2:
            _lambda_query(y[a:b], F[a:b, 0], GH[0, a:b], 15)


@njit(parallel=True, **FAST)
def _rank_par(y, F, start, GH):
    for q in prange(len(start) - 1):
        _rank_block(y, F, start, GH, q, q + 1)


@njit(**FAST)
def _rank_ser(y, F, start, GH):
    _rank_block(y, F, start, GH, 0, len(start) - 1)


def rank_loss(y, F, start, GH, par=None):
    """LambdaMART gradients."""
    GH[:] = 0.0
    (_rank_par if par and len(y) > par // 20 else _rank_ser)(y, F, start, GH)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction on raw values
# ─────────────────────────────────────────────────────────────────────────────
# All trees in flat arrays. A leaf points to itself, so every row takes the same number of steps and the processor
# can work on many rows at once: about 4 times faster than one row after the other.

@njit(**FAST)
def _score_block(X, a, b, feat, thr, bits, kind, left, val, off, depth, cls, F, any_cat):
    """kind: 0 = missing values go right, 1 = missing values go left, 2 = category."""
    n = b - a
    node = np.empty(n, dtype=np.int32)
    for t in range(len(depth)):
        node[:] = np.int32(off[t])
        for _ in range(depth[t]):
            if any_cat:
                for i in range(n):
                    v = np.uint32(node[i])
                    x = X[a + i, np.uint32(feat[v])]
                    if kind[v] == 2:
                        c = np.int64(x)
                        go = 1 - ((bits[v, c >> 6] >> (c & 63)) & 1)
                    else:
                        go = 0 if (x <= thr[v]) | ((x != x) & (kind[v] == 1)) else 1
                    node[i] = left[v] + go
            else:
                for i in range(n):
                    v = np.uint32(node[i])
                    x = X[a + i, np.uint32(feat[v])]
                    node[i] = left[v] + (0 if (x <= thr[v]) | ((x != x) & (kind[v] == 1)) else 1)
        k = cls[t]
        for i in range(n):
            F[a + i, k] += val[np.uint32(node[i])]


@njit(parallel=True, **FAST)
def _score_par(X, feat, thr, bits, kind, left, val, off, depth, cls, F, any_cat):
    n = X.shape[0]
    for c in prange((n + 255) // 256):
        _score_block(X, c * 256, min(n, (c + 1) * 256), feat, thr, bits, kind, left, val, off, depth, cls, F, any_cat)


def score(X, pack, F, par=False):
    """F[row, class] += sum of the trees. pack = the arrays feat ... cls of _score_block, then any_cat."""
    if par:
        _score_par(X, *pack[:-1], F, pack[-1])
    else:
        for a in range(0, len(X), 256):
            _score_block(X, a, min(len(X), a + 256), *pack[:-1], F, pack[-1])


@njit(**INNER)
def _path_block(X, a, b, feat, thr, bits, kind, left, val, off, depth, cls, out):
    p = X.shape[1]
    for i in range(a, b):
        for t in range(len(depth)):
            v, k = np.int64(off[t]), cls[t]
            out[k, i, p] += val[v]
            while left[v] != v:
                x = X[i, feat[v]]
                if kind[v] == 2:
                    c = np.int64(x)
                    go = 1 - ((bits[v, c >> 6] >> (c & 63)) & 1)
                else:
                    go = 0 if (x <= thr[v]) | ((x != x) & (kind[v] == 1)) else 1
                u = np.int64(left[v] + go)
                out[k, i, feat[v]] += val[u] - val[v]
                v = u


@njit(parallel=True, **FAST)
def _path_par(X, feat, thr, bits, kind, left, val, off, depth, cls, out):
    n = X.shape[0]
    for c in prange((n + 255) // 256):
        _path_block(X, c * 256, min(n, (c + 1) * 256), feat, thr, bits, kind, left, val, off, depth, cls, out)


@njit(**FAST)
def _path_ser(X, feat, thr, bits, kind, left, val, off, depth, cls, out):
    _path_block(X, 0, X.shape[0], feat, thr, bits, kind, left, val, off, depth, cls, out)


def path_contributions(X, pack, out, par=False):
    """out[class, row, column]: change of the node value along the path (Saabas); the last column gets the root values."""
    (_path_par if par else _path_ser)(X, *pack, out)
