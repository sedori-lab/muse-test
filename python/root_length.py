#!/usr/bin/env python3
"""根の長さ一括測定スクリプト

黒い背景（黒画用紙＋水）に写った明るい根の画像から、
  背景ムラ除去 → 二値化 → ゴミ除去 → 細線化 → 塊ごとに最長経路
を求め、左右それぞれ最も長い根の長さを CSV に出力する。

使い方の例:
  python root_length.py images/ --mark-mm 100 --roi 110,1000,1190,1100 --overlay-dir overlays
  python root_length.py a.jpg --mode total   # 側根も含めた総延長
"""
from __future__ import annotations

import argparse
import csv
import heapq
import sys
from pathlib import Path

import numpy as np
from skimage import color, filters, io, measure, morphology
from skimage.util import img_as_float, img_as_ubyte

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_chains(sk: np.ndarray) -> list[np.ndarray]:
    """スケルトンを「端点・分岐点の間をつなぐ点列」に分解する。

    斜めの隣は、同じ角が縦横でもつながっている場合は隣とみなさない
    (m-連結)。こうすると階段状の線でも各画素の隣は2つになり、迷わずたどれる。
    """
    S = np.pad(sk.astype(bool), 1)

    def nbrs(r: int, c: int) -> list[tuple[int, int]]:
        out = []
        for dr, dc in OFFSETS:
            if S[r + dr, c + dc]:
                if dr and dc and (S[r + dr, c] or S[r, c + dc]):
                    continue
                out.append((r + dr, c + dc))
        return out

    nb = {(int(r), int(c)): nbrs(r, c) for r, c in np.argwhere(S)}
    nodes = {p for p, n in nb.items() if len(n) != 2}
    seen: set[tuple[int, int]] = set()
    chains: list[list[tuple[int, int]]] = []

    def walk(start, first):
        path, prev, cur = [start, first], start, first
        while cur not in nodes:
            seen.add(cur)
            nxt = [x for x in nb[cur] if x != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
            if cur == start or (cur in seen and cur not in nodes):
                break
        return path

    for n in nodes:
        for q in nb[n]:
            if q in nodes:
                if n < q:
                    chains.append([n, q])
            elif q not in seen:
                chains.append(walk(n, q))
    for p, n in nb.items():  # 輪になっていて端も分岐もない部分
        if p not in seen and p not in nodes:
            seen.add(p)
            chains.append(walk(p, n[0]))

    return [np.array(ch) - 1 for ch in chains]  # パディング分を戻す


def chain_length(pts: np.ndarray, step: int) -> float:
    """点列を step 画素おきに間引いた折れ線の長さ。

    1画素ずつ数えると階段のギザギザ分だけ長くなる（中間の角度で最大約8%）。
    数画素おきに結ぶと、手でトレースした線に近い値になる。
    """
    if len(pts) < 2:
        return 0.0
    idx = list(range(0, len(pts), max(1, step)))
    if idx[-1] != len(pts) - 1:
        idx.append(len(pts) - 1)
    d = np.diff(pts[idx].astype(float), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def remove_small(mask: np.ndarray, min_size: int, connectivity: int = 1) -> np.ndarray:
    """min_size 未満の塊を除去（scikit-image の新旧どちらの版でも動くように）。
    connectivity=2 なら斜めに接する画素も同じ塊とみなす（幅 1 px の斜めの葉先を消さないため）。"""
    if min_size <= 1:
        return mask
    try:
        return morphology.remove_small_objects(mask, max_size=min_size - 1, connectivity=connectivity)
    except TypeError:
        return morphology.remove_small_objects(mask, min_size=min_size, connectivity=connectivity)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[..., :3]
        return img_as_float(color.rgb2gray(img))
    return img_as_float(img)


def load_image(path: Path) -> np.ndarray:
    """スマホ写真の回転情報(EXIF)を反映して読み込む。"""
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            return np.asarray(ImageOps.exif_transpose(im))
    except Exception:
        return io.imread(path)


def resolve_crossings(chains: list[np.ndarray], r: float = 12.0, min_straight: float = 0.77):
    """2 本の根（葉）が交差して X 字になった所を、まっすぐ続く線どうしの組に分ける。

    戻り値: 線 k の両端の節点 ID のリスト [(id_a, id_b), ...]。ふだんは座標のタプル。
    交差点では、まっすぐ続く 2 本ずつに別の ID を与えるので、交差した 2 本は別々の線としてたどられる。
    """
    from collections import Counter

    ids = [[tuple(ch[0]), tuple(ch[-1])] for ch in chains]
    deg = Counter()
    for a, b in ids:
        deg[a] += 1
        deg[b] += 1
    junc = {n for n, c in deg.items() if c >= 3}
    parent = {n: n for n in junc}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    lens = [chain_length(ch, 1) for ch in chains]
    internal = set()
    for k, (a, b) in enumerate(ids):   # 短い線で結ばれた分岐点どうしは 1 つの交差点とみなす
        if a in junc and b in junc and a != b and lens[k] <= r:
            parent[find(a)] = find(b)
            internal.add(k)
    groups: dict = {}
    for n in junc:
        groups.setdefault(find(n), []).append(n)
    for g, members in groups.items():
        ms = set(members)
        ext = [(k, e) for k, (a, b) in enumerate(ids) if k not in internal
               for e, n in ((0, a), (1, b)) if n in ms]
        if len(ext) != 4 or len({k for k, _ in ext}) != 4:
            continue
        if min(lens[k] for k, _ in ext) < 2.5 * r:   # 短い枝（根毛・細い側根）の分かれ目は交差とみなさない
            continue
        c = np.mean(np.array(members, float), axis=0)
        dirs = []
        for k, e in ext:
            ch = chains[k] if e == 0 else chains[k][::-1]
            q = np.asarray(ch[min(15, len(ch) - 1)], float) - c
            n = np.hypot(*q)
            dirs.append(q / n if n > 0 else q)
        best = None
        for pairs in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            st = [-float(dirs[i] @ dirs[j]) for i, j in pairs]
            if min(st) >= min_straight and (best is None or sum(st) > best[0]):
                best = (sum(st), pairs)
        if best is None:
            continue
        for t, (i, j) in enumerate(best[1]):
            vid = ("交差", g, t, tuple(np.round(c).astype(int)))
            for idx in (i, j):
                k, e = ext[idx]
                ids[k][e] = vid
    return [tuple(x) for x in ids]


def longest_paths(chains: list[np.ndarray], step: int, from_bottom: bool = False, split: float | None = None,
                  base_ok=None, cross_r: float = 12.0) -> list[dict]:
    """つながった塊ごとに「根元から最も遠い先端まで」の経路を求める。

    根元は塊の中で最も上にある点（根は上から垂れ下がるため。葉は最も下の点＝茎の付け根）。
    そこから枝分かれをたどって最も遠い先端までの長さを「最も長い根」とする。
    側根やヒゲは、主根より長くない限り無視される。

    左右の株の根や葉が中央をまたいで触れ、1 つの塊になったとき（split を渡したとき）は、
    左右それぞれの根元から同時にたどり、各点をたどった距離が近い方の株に割り当ててから、
    株ごとに最も遠い先端を求める。中央で機械的に切らないので、中央をまたいで伸びた根や葉も測れる。
    """
    ends = resolve_crossings(chains, cross_r) if cross_r > 0 else [(tuple(c[0]), tuple(c[-1])) for c in chains]
    pos = lambda n: n[3] if len(n) == 4 and n[0] == "交差" else n   # 節点の座標 (y, x)
    adj: dict[tuple, list] = {}
    for k, ch in enumerate(chains):
        a, b = ends[k]
        if a == b:
            continue
        L = chain_length(ch, step)
        adj.setdefault(a, []).append((b, L, k))
        adj.setdefault(b, []).append((a, L, k))

    def sweep(srcs):
        dist, prev, own = {}, {}, {}
        h = []
        for i, s0 in enumerate(srcs):
            dist[s0], own[s0] = 0.0, i
            h.append((0.0, s0))
        heapq.heapify(h)
        while h:
            d, u = heapq.heappop(h)
            if d > dist[u]:
                continue
            for v, L, k in adj[u]:
                if d + L < dist.get(v, float("inf")):
                    dist[v], prev[v], own[v] = d + L, (u, k), own[u]
                    heapq.heappush(h, (d + L, v))
        return dist, prev, own

    def path_to(a, b, prev):
        pts, v = [], b
        while v != a:  # b から a へ戻りながら点列をつなぐ
            u, k = prev[v]
            ch = chains[k]
            seg = ch if ends[k][0] == u else ch[::-1]
            pts.append(seg)
            v = u
        return np.concatenate(pts[::-1]) if pts else np.array([pos(a)])

    extreme = (lambda ns: max(ns, key=lambda n: (pos(n)[0], -pos(n)[1]))) if from_bottom else \
              (lambda ns: min(ns, key=lambda n: (pos(n)[0], pos(n)[1])))
    out, done = [], set()
    for s in adj:
        if s in done:
            continue
        dist0, _, _ = sweep([s])
        nodes = list(dist0)
        done |= set(nodes)
        srcs = []
        if split is not None:   # 左右それぞれに根元の候補があれば、両方から始める
            for side_nodes in ([n for n in nodes if pos(n)[1] < split], [n for n in nodes if pos(n)[1] >= split]):
                cand = [n for n in side_nodes if base_ok is None or base_ok(pos(n))]
                if cand:
                    srcs.append(extreme(cand))
        if len(srcs) < 2:
            srcs = [extreme(nodes)]
        dist, prev, own = sweep(srcs)
        for i, a in enumerate(srcs):
            mine = [n for n in dist if own[n] == i]
            b = max(mine, key=dist.get)
            path = path_to(a, b, prev)
            out.append({"length": dist[b], "path": path, "base": path[0], "tip": path[-1]})
    return out


def bridge_gaps(chains: list[np.ndarray], max_d: float, max_angle: float = 40.0) -> list[np.ndarray]:
    """途切れた根をつなぎ直す。

    別々の塊の「端点」どうしが max_d px 以内にあり、どちらの端も相手の方を向いている
    （根の向きと、すき間の向きの差が max_angle 度以内）ときだけ、まっすぐな線でつなぐ。
    交差しているだけの別の根や、横を向いた根毛はつながない。
    """
    if max_d <= 0 or len(chains) < 2:
        return chains
    from collections import Counter

    ends = Counter()
    for ch in chains:
        ends[tuple(ch[0])] += 1
        ends[tuple(ch[-1])] += 1
    parent: dict = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ch in chains:
        parent[find(tuple(ch[0]))] = find(tuple(ch[-1]))
    tips = []  # (端点, 外向きの向き)
    for ch in chains:
        if len(ch) < 6:
            continue
        for e, back in ((ch[0], ch[min(10, len(ch) - 1)]), (ch[-1], ch[max(-11, -len(ch))])):
            if ends[tuple(e)] == 1:
                v = np.asarray(e, float) - np.asarray(back, float)
                n = np.hypot(*v)
                if n > 0:
                    tips.append((tuple(e), v / n))
    if len(tips) < 2:
        return chains
    P = np.array([t[0] for t in tips], float)
    cosmax = np.cos(np.radians(max_angle))
    cand = []
    for i in range(len(tips)):
        d = np.hypot(*(P - P[i]).T)
        for j in np.where((d > 0) & (d <= max_d))[0]:
            if j <= i:
                continue
            g = (P[j] - P[i]) / d[j]
            ci, cj = float(tips[i][1] @ g), float(-tips[j][1] @ g)
            if ci >= cosmax and cj >= cosmax and abs(g[0]) >= 0.5:   # 横に近いすき間はつながない（隣の根との誤接続を防ぐ）
                cand.append((d[j] * (3 - ci - cj), i, j))
    # 垂れ下がる根が横に切れた場合: 上の塊の下端付近と、下の塊の上端付近が、ほぼ縦に並んでいればつなぐ
    # （端が根毛で二股になっていて、端の向きが当てにならないときのため）
    comp: dict = {}
    for ch in chains:
        comp.setdefault(find(tuple(ch[0])), []).append(ch[::2])
    info = []
    for r, parts in comp.items():
        pts = np.concatenate(parts)
        y0, y1 = pts[:, 0].min(), pts[:, 0].max()
        if y1 - y0 < 0.5 * max_d:    # 小さな粒は対象外
            continue
        info.append((pts[pts[:, 0] >= y1 - 0.3 * max_d], pts[pts[:, 0] <= y0 + 0.3 * max_d]))
    tanmax = np.tan(np.radians(max_angle))
    for ia, (bot, _) in enumerate(info):
        for ib, (_, top) in enumerate(info):
            if ia == ib:
                continue
            dy = top[None, :, 0].astype(float) - bot[:, None, 0]
            dx = top[None, :, 1].astype(float) - bot[:, None, 1]
            d = np.hypot(dy, dx)
            ok = (dy > 0) & (d <= max_d) & (np.abs(dx) <= tanmax * dy)
            if ok.any():
                k = np.argmin(np.where(ok, d, np.inf))
                i, j = np.unravel_index(k, d.shape)
                cand.append((d[i, j] * 1.5, tuple(bot[i]), tuple(top[j])))
    out = list(chains)
    for c in sorted(cand, key=lambda c: c[0]):
        a, b = (tips[c[1]][0], tips[c[2]][0]) if isinstance(c[1], (int, np.integer)) else (c[1], c[2])
        if find(a) == find(b):
            continue
        parent[find(a)] = find(b)
        for q in (a, b):  # 線の途中の点につなぐときは、そこで線を 2 つに分ける（経路探索の節点にする）
            if ends[q] == 0:
                for k, ch in enumerate(out):
                    hit = np.where((ch[:, 0] == q[0]) & (ch[:, 1] == q[1]))[0]
                    if len(hit) and 0 < hit[0] < len(ch) - 1:
                        out[k] = ch[:hit[0] + 1]
                        out.append(ch[hit[0]:])
                        break
                ends[q] = 2
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        seg = np.round(np.linspace(a, b, n)).astype(chains[0].dtype)
        out.append(seg)
    return out


BLUE_PX = 850  # 青テープの写真を処理するときの 10 cm の長さ(px)。約 8.5 px/mm


def find_blue_tape(rgb: np.ndarray, mark_mm: float) -> dict | None:
    """水槽の横に縦に貼った青いテープを探し、その上端から下端までを mark_mm とする。

    テープはわずかに傾くことがあるので、テープの中央付近の列ごとに上端〜下端の長さを測り、中央値をとる。
    """
    from scipy import ndimage as ndi

    if rgb.ndim != 3:
        return None
    hsv = color.rgb2hsv(rgb[..., :3])
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (hue > 0.55) & (hue < 0.72) & (sat > 0.45) & (val > 0.25)
    blue = ndi.binary_closing(blue, structure=np.ones((5, 5), bool))
    lab, n = ndi.label(blue)
    if n == 0:
        return None
    H, W = blue.shape
    best = None
    for r in measure.regionprops(lab):
        r0, c0, r1, c1 = r.bbox
        h, w = r1 - r0, c1 - c0
        if r.area < 0.002 * H * W or h < 2.5 * w or h < 0.1 * H:   # 縦長の帯だけ
            continue
        if best is None or r.area > best.area:
            best = r
    if best is None:
        return None
    r0, c0, r1, c1 = best.bbox
    m = lab[r0:r1, c0:c1] == best.label
    w = c1 - c0
    cols = range(int(0.2 * w), max(int(0.2 * w) + 1, int(0.8 * w)))
    spans = []
    for j in cols:
        ys = np.where(m[:, j])[0]
        if len(ys):
            spans.append((ys[0], ys[-1] + 1))
    if not spans:
        return None
    L = float(np.median([b - a for a, b in spans]))
    if L < 50:
        return None
    top = float(np.median([a for a, _ in spans])) + r0
    xc = c0 + w / 2
    return {"px_per_mm": L / mark_mm, "length_px": L, "top": (top, xc), "bottom": (top + L, xc),
            "kind": "青テープ", "box": (c0, r0, c1, r1)}


def find_scale_mark(rgb: np.ndarray, mark_mm: float, kind: str = "auto") -> dict | None:
    """10 cm の基準を探す。kind: auto（青テープがあれば青テープ、なければ緑テープの黒線）/ blue / green。"""
    if kind in ("auto", "blue"):
        m = find_blue_tape(rgb, mark_mm)
        if m or kind == "blue":
            return m
    m = find_green_mark(rgb, mark_mm)
    if m:
        m["kind"] = "緑テープの黒線"
    return m


def find_green_mark(rgb: np.ndarray, mark_mm: float) -> dict | None:
    """10 cm の印を探す。まず「はっきり黒い線」として探し、それで短すぎる（線が薄い灰色に写った）
    ときは「テープの地より暗い線」として探した結果を使う。"""
    a = _find_mark(rgb, mark_mm, relative=False)
    b = _find_mark(rgb, mark_mm, relative=True)
    if a and b:
        return a if abs(a["length_px"] - b["length_px"]) <= 0.1 * b["length_px"] else max(
            (a, b), key=lambda m: m["length_px"])
    return a or b


def _find_mark(rgb: np.ndarray, mark_mm: float, relative: bool) -> dict | None:
    """緑のテープに描いた黒い「]」形の印を探し、上下の横線の間隔からスケールを求める。

    印は細くかすれ、テープの横縞で途切れるので、縦方向に穴埋めしてから
    いちばん縦に長い暗い線を印とみなす。上下の横線の中心どうしの距離 = mark_mm。
    """
    from scipy import ndimage as ndi

    if rgb.ndim != 3:
        return None
    hsv = color.rgb2hsv(rgb[..., :3])
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (hue > 0.25) & (hue < 0.5) & (sat > 0.25) & (val > 0.35)
    lab = measure.label(green)
    best = None
    for r in measure.regionprops(lab):
        if r.area < 5000:
            continue
        r0, c0, r1, c1 = r.bbox
        tape = ndi.binary_fill_holes(morphology.closing(lab[r0:r1, c0:c1] == r.label, morphology.disk(15)))
        tape = morphology.erosion(tape, morphology.disk(5))
        # 線の暗さはテープの地に対して決める（明るく写った写真では線が薄い灰色になる）
        tv = float(np.median(val[r0:r1, c0:c1][lab[r0:r1, c0:c1] == r.label]))
        dark = tape & (val[r0:r1, c0:c1] < (max(0.3, 0.6 * tv) if relative else 0.3))
        joined = morphology.closing(dark, np.ones((41, 3), bool))  # 縦の途切れをつなぐ
        for c in measure.regionprops(measure.label(joined, connectivity=2)):
            hgt = c.bbox[2] - c.bbox[0]
            if best is None or hgt > best[0]:
                best = (hgt, c, dark, r0, c0)
    if best is None or best[0] < 50:
        return None
    _, c, dark, oy, ox = best
    a0, b0, a1, b1 = c.bbox
    sub = dark[a0:a1, b0:b1] & c.image
    rows = sub.sum(1).astype(float)
    tick = np.where(rows >= max(10, 0.3 * rows.max()))[0]
    if len(tick) < 2:
        return None
    groups = np.split(tick, np.where(np.diff(tick) > 5)[0] + 1)
    if len(groups) < 2:
        return None
    centers = []
    for gidx in (groups[0], groups[-1]):
        yy = (gidx * rows[gidx]).sum() / rows[gidx].sum()
        xs = np.where(sub[gidx].any(0))[0]
        centers.append((oy + a0 + yy, ox + b0 + xs.mean()))
    (y1, x1), (y2, x2) = centers
    L = float(y2 - y1)
    if L < 50:
        return None
    return {"px_per_mm": L / mark_mm, "length_px": L, "top": (y1, x1), "bottom": (y2, x2)}


def detect_tank_cropped(gray: np.ndarray, tape_box) -> tuple[int, int, int, int] | None:
    """水槽だけにトリミングし、左に青いテープを貼った写真用。

    左: テープの右端のすぐ右 / 上: 画像上端の明るい帯（水槽の縁）のすぐ下
    右: 右のガラスの縦線のすぐ内側 / 下: 水槽の底（急に明るくなる行）のすぐ上
    """
    from scipy import ndimage as ndi

    H, W = gray.shape
    inset = max(3, int(0.006 * W))
    tape_left = (tape_box[0] + tape_box[2]) / 2 < W / 2   # テープが水槽の左右どちらにあるか（画角が変わっても対応）
    left = int(tape_box[2]) + inset if tape_left else 0
    right_lim = W if tape_left else int(tape_box[0]) - inset
    rm = ndi.uniform_filter1d(gray[:, left:right_lim].mean(1), 3)
    bar = find_bar(gray)   # 葉も写っている写真: 白いバー（水槽の縁）の下から測る
    y = y_start = bar[1] if bar and bar[1] < 0.6 * H else 0
    while y < y_start + int(0.1 * H) and rm[y] > 0.6:
        y += 1
    top = y + 3 if y > 0 else int(0.005 * H)
    # 右: 根の少ない中ほどの高さで、縦に長い明るい線（ガラス）が強く出る列
    band = gray[top + int(0.4 * H): top + int(0.7 * H)]
    ct = (band - ndi.grey_opening(band, size=(1, 41))).mean(0)
    thr = max(0.1, 5 * float(np.median(ct)))
    strong = np.where(ct > thr)[0]
    if tape_left:   # テープと反対側: ガラスの縦線のすぐ内側
        rw = strong[strong > 0.7 * W]
        right = int(rw.min()) - inset if len(rw) else W - inset
    else:
        lw = strong[strong < 0.3 * W]
        left = int(lw.max()) + inset if len(lw) else inset
        right = right_lim
    inner = ndi.uniform_filter1d(gray[:, left:right].mean(1), 5)
    start = top + int(0.3 * H)
    base = float(np.median(inner[top:start]))
    up = np.where(inner[start:] > max(0.6, base + 0.2))[0]
    bottom = (start + int(up[0]) if len(up) else H) - max(3, int(0.004 * H))
    if right - left < 0.3 * W or bottom - top < 0.3 * H:
        return None
    return left, top, right - left, bottom - top


def detect_tank(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """水槽の内側（測定範囲）を自動で探す。枠はガラスと縁のすぐ内側に合わせる。

    上: 白いバーの下にある、水面・水槽の縁の明るい横線のすぐ下
    左右: 細く明るい縦線（ガラス）が強く出る列のすぐ内側
    下: 水槽の内側だけで見て、急に明るくなる行（水槽の底）のすぐ上
    """
    from scipy import ndimage as ndi

    H, W = gray.shape
    rm = ndi.uniform_filter1d(gray.mean(1), 5)
    bright = rm > 0.7
    runs, y = [], 0
    while y < H:  # 明るい行のまとまり（上の壁・白いバー・机）
        if bright[y]:
            y0 = y
            while y < H and bright[y]:
                y += 1
            runs.append((y0, y))
        y += 1

    # 水槽の内側 = 黒い紙が透けて見える暗い行のまとまり（中央の列で見る）
    dk = ndi.uniform_filter1d((gray[:, int(0.2 * W):int(0.7 * W)] < 0.5).mean(1), 9)
    inside = np.where(dk > 0.5)[0]
    if len(inside) == 0:
        return None
    parts = np.split(inside, np.where(np.diff(inside) > max(3, int(0.02 * H)))[0] + 1)
    part = max(parts, key=len)
    r0 = int(part[0])
    if part[-1] - r0 < 0.15 * H:
        return None

    # 上: 暗い領域のすぐ上にある明るい帯（白いバーなど）の下端から、水槽の縁の横線を探す
    above = [r for r in runs if r[1] <= r0 + 0.02 * H and r[1] >= r0 - 0.15 * H and r[1] - r[0] >= 10]
    bar_end = above[-1][1] if above else max(0, r0 - int(0.06 * H))
    cx0, cx1 = int(0.15 * W), int(0.6 * W)
    win = gray[bar_end:max(bar_end + int(0.04 * H), r0 + int(0.02 * H)), cx0:cx1]
    hl = (win - ndi.grey_opening(win, size=(15, 1))).mean(1)
    rows = np.where(hl > max(0.1, 5 * float(np.median(hl))))[0]
    if len(rows):  # 縁の線のまとまりのうち一番上のもの（その下の水面の線まで下げると根元が切れる）
        gaps = np.where(np.diff(rows) > max(3, int(0.006 * H)))[0]
        end = rows[gaps[0]] if len(gaps) else rows[-1]
        top = bar_end + int(end) + 4
    else:
        top = max(bar_end + int(0.005 * H), r0)

    # 左右: 縦線の強さ
    band = gray[top + int(0.05 * H): top + int(0.35 * H)]
    ct = (band - ndi.grey_opening(band, size=(1, 41))).mean(0)
    thr = max(0.1, 5 * float(np.median(ct)))
    strong = np.where(ct > thr)[0]
    lw = strong[strong < W / 3]
    rw = strong[strong > W / 2]
    inset = max(3, int(0.006 * W))
    left = int(lw.max()) + inset if len(lw) else 0
    right = int(rw.min()) - inset if len(rw) else W
    if right - left < 0.2 * W:
        return None

    # 下: 水槽の内側の列だけで見た明るさが急に上がる行
    inner = ndi.uniform_filter1d(gray[:, left:right].mean(1), 5)
    start = top + int(0.1 * H)
    base = float(np.median(inner[top:start]))
    up = np.where(inner[start:] > max(0.65, base + 0.2))[0]
    bottom = (start + int(up[0]) if len(up) else H) - max(3, int(0.004 * H))
    if bottom - top < 0.1 * H:
        return None
    if float(np.median(gray[top:bottom, left:right])) > 0.55:  # 内側が明るい＝水槽ではない
        return None
    return left, top, right - left, bottom - top


def crop_box(shape, crop) -> tuple[int, int, int, int]:
    """切り抜く範囲（元の画像に対する割合 x, y, 幅, 高さ）→ 画素の (x, y, 幅, 高さ)。"""
    H, W = shape[:2]
    x, y = int(round(crop[0] * W)), int(round(crop[1] * H))
    x, y = min(max(x, 0), W - 8), min(max(y, 0), H - 8)
    w = max(8, min(W - x, int(round(crop[2] * W))))
    h = max(8, min(H - y, int(round(crop[3] * H))))
    return x, y, w, h


def analyze(path: Path, args) -> dict:
    rgb = load_image(path)
    full_shape = rgb.shape[:2]
    ox = oy = 0
    crop = getattr(args, "crop", None)
    if crop:  # トリミングと同じ。以降の座標は切り抜いた画像のもの（measure_image で元の画像の座標に戻す）
        ox, oy, cw, ch = crop_box(full_shape, crop)
        rgb = rgb[oy:oy + ch, ox:ox + cw]
    f = 1.0
    ww = getattr(args, "work_width", 2000)
    if ww and rgb.shape[1] > ww:  # 大きな画像は縮小して処理する（画素数に関係なく同じ条件で測れるように）
        from PIL import Image
        f = ww / rgb.shape[1]
        im = Image.fromarray(np.ascontiguousarray(rgb[..., :3] if rgb.ndim == 3 else rgb))
        rgb = np.asarray(im.resize((ww, round(rgb.shape[0] * f)), Image.BILINEAR, reducing_gap=2.0))
    mark = find_scale_mark(rgb, args.mark_mm, getattr(args, "mark_kind", "auto")) if args.mark_mm else None
    cropped = bool(mark and mark.get("kind") == "青テープ"
                   and abs((mark["box"][0] + mark["box"][2]) / 2 / rgb.shape[1] - 0.5) > 0.2)  # テープが左右の端寄り
    if cropped:  # 青テープの写真は、10 cm が BLUE_PX になる大きさにそろえて処理する（根毛の消し方などを画像の大きさによらず同じにする）
        g = BLUE_PX / mark["length_px"]
        if abs(g - 1) > 0.03:
            from PIL import Image
            im = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
            rgb = np.asarray(im.resize((round(rgb.shape[1] * g), round(rgb.shape[0] * g)), Image.BILINEAR,
                                       reducing_gap=2.0 if g < 1 else None))
            f *= g
            mark = dict(mark, length_px=mark["length_px"] * g, px_per_mm=mark["px_per_mm"] * g,
                        top=tuple(v * g for v in mark["top"]), bottom=tuple(v * g for v in mark["bottom"]),
                        box=tuple(v * g for v in mark["box"]))
    gray = to_gray(rgb)
    H, W = gray.shape
    work = 1.0 - gray if args.invert else gray
    if args.blur > 0:
        work = filters.gaussian(work, sigma=args.blur)

    leaf = getattr(args, "target", "root") == "leaf"
    roi, roi_from = args.roi, ("指定" if args.roi else "画像全体")
    if roi == "auto" and leaf:   # 葉: 画像全体（切り抜いた範囲）から青いテープの部分だけ除く
        roi, roi_from = leaf_area(W, H, mark, gray), "自動"
    elif roi == "auto":
        if cropped:
            roi, roi_from = detect_tank_cropped(gray, mark["box"]), "自動"
        else:
            roi, roi_from = detect_tank(gray), "自動"
        if roi is None:
            roi_from = "画像全体（水槽が見つからない）"
            print(f"{path.name}: 水槽の位置が分からないため、画像全体を測ります", file=sys.stderr)
    if roi and roi_from == "指定":  # 指定された範囲は元の画像の座標 → 処理する画像の座標へ
        rx, ry, rw, rh = roi
        roi = tuple(int(round(v * f)) for v in (rx - ox, ry - oy, rw, rh))
        roi = (max(0, roi[0]), max(0, roi[1]), roi[2], roi[3])
    x, y, w, h = roi if roi else (0, 0, W, H)
    x, y = max(0, x), max(0, y)
    w, h = min(w, W - x), min(h, H - y)
    if leaf:
        return _analyze_leaf(rgb, gray, args, (x, y, w, h), roi, roi_from, mark, f, (oy, ox), full_shape)
    sub = work[y:y + h, x:x + w]
    raw = sub
    if args.background > 0:  # 映り込みなどゆっくり変わる明るさを差し引き、細く明るいものだけ残す
        sub = morphology.white_tophat(sub, morphology.disk(args.background))

    if args.threshold == "otsu":
        thr = float(filters.threshold_otsu(sub))
    else:
        thr = float(args.threshold) / 255.0
    lo = getattr(args, "hyst", 0)
    if 0 < lo < 1:  # 2 段階のしきい値: はっきり明るい部分につながっている薄い部分（細い根の先など）も根として拾う
        m = filters.apply_hysteresis_threshold(sub, thr * lo, thr)
    else:
        m = sub > thr
    if args.blob > 0:  # 根よりずっと太い明るい塊（種を支えるスポンジなど）を取り除く
        r = max(3, int(args.blob * W))
        blob = morphology.opening(raw > 0.55, morphology.disk(r))
        m &= ~morphology.dilation(blob, morphology.disk(3)).astype(bool)
    hr = getattr(args, "hair", -1)
    if hr < 0:  # 自動: 青テープの撮り方（根毛の多い根）のときだけ、画像の大きさに合わせて消す
        hr = 2 if cropped else 0
    if hr > 0:  # 根毛（主根より細い毛）を消してから中心線をとる（ジグザグや根毛の先からの折り返しを防ぐ）
        from scipy import ndimage as ndi
        m = ndi.binary_opening(m, structure=morphology.disk(hr).astype(bool))
    hl = getattr(args, "hline", 0.06)
    if hl > 0:  # 水面や水槽の縁の、横にまっすぐ伸びた明るい線を取り除く（根は上から下へ垂れる）
        from scipy import ndimage as ndi
        L = max(25, int(hl * W))
        horiz = ndi.binary_opening(m, structure=np.ones((1, L), bool))
        cut = ndi.binary_dilation(horiz, structure=np.ones((5, 5), bool)) & m
        m &= ~cut
        # 線を横切っていた根は、線の上下が残っているのでつなぎ直す
        bridge = ndi.binary_closing(np.pad(m, ((20, 20), (0, 0))), structure=np.ones((21, 1), bool))[20:-20]
        m |= cut & bridge
    m = remove_small(m, args.min_size)
    if args.close > 0:
        m = morphology.closing(m, morphology.disk(args.close)).astype(bool)
    if roi and not args.keep_edge:  # 範囲の左右の端に触れる物（水槽の側面など）を除外
        lab = measure.label(m, connectivity=2)
        edge = np.unique(np.r_[lab[:, 0], lab[:, -1]])
        m &= ~np.isin(lab, edge[edge > 0])

    sk_sub = morphology.skeletonize(m)
    if args.prune > 0:
        sk_sub = prune_spurs(sk_sub, args.prune)
    chains = trace_chains(sk_sub)
    gap = getattr(args, "gap", 3.0)
    if gap > 0:  # 途切れた根をつなぎ直す（gap mm 以内で、向きがそろっているものだけ）
        ppm = mark["px_per_mm"] if mark else 0.006 * W
        chains = bridge_gaps(chains, gap * ppm)
    chains = [ch + (y, x) for ch in chains]
    sk = np.zeros_like(gray, bool)
    sk[y:y + h, x:x + w] = sk_sub
    split = args.split * f if args.split is not None else x + w / 2
    return {"gray": gray, "sk": sk, "chains": chains, "thr": thr, "split": split, "roi": (x, y, w, h), "roi_from": roi_from, "mark": mark, "f": f,
            "off": (oy, ox), "full_shape": full_shape, "mask": m}


def find_bar(gray: np.ndarray):
    """葉（上）と水槽（下）を分ける白いバー（水槽の縁）を探す。横いっぱいに明るい行のまとまり。(上端, 下端) か None。"""
    H, W = gray.shape
    rows = (gray[:, int(0.1 * W):int(0.9 * W)] > 0.6).mean(1)
    y, need = 0, max(3, int(0.008 * H))
    while y < H:
        if rows[y] > 0.8:
            y0 = y
            while y < H and rows[y] > 0.8:
                y += 1
            if y - y0 >= need and 0.1 * H <= y0 <= 0.7 * H:
                return y0, y
        y += 1
    return None


def leaf_area(W, H, mark, gray=None):
    """葉を測る範囲: 白いバーがあればその上だけ。青いテープが範囲にかかっていれば、その部分を除く。"""
    inset = max(3, int(0.006 * W))
    top, bottom, left, right = 0, H, 0, W
    bar = find_bar(gray) if gray is not None else None
    if bar:
        bottom = bar[0] - inset
    if mark and mark.get("kind") == "青テープ" and mark["box"][1] < bottom:
        b = mark["box"]
        if (b[0] + b[2]) / 2 < W / 2:
            left = min(W - 10, int(b[2]) + inset)
        else:
            right = max(10, int(b[0]) - inset)
    if not bar and left == 0 and right == W:
        return None
    return left, top, right - left, bottom - top


def _analyze_leaf(rgb, gray, args, box, roi, roi_from, mark, f, off, full_shape):
    """葉（地上部）: 緑の濃さ (2G−R−B) で葉と茎を抜き出し、輪郭をなめらかにして穴を埋め、中心線をとる。"""
    from scipy import ndimage as ndi

    x, y, w, h = box
    c = rgb[y:y + h, x:x + w, :3].astype(float) / (255.0 if rgb.dtype == np.uint8 else 1.0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    e = np.where((g >= r) & (g >= b), (2 * g - r - b) / 2, 0.0)
    if args.threshold == "otsu":
        thr = max(12 / 255, float(filters.threshold_otsu(e)))
    else:
        thr = float(args.threshold) / 255.0
    # 葉先は細く、色も薄く黄色っぽくなりやすい。はっきり緑の部分につながっている所だけ、
    # 弱いしきい値（黄緑〜黄色も含む）で葉先まで拾う
    yel = np.where((g >= b) & (r >= b), (r + g) / 2 - b, 0.0)
    weak = np.maximum(e, 0.7 * yel)
    lab, _ = ndi.label(weak > 0.5 * thr, structure=np.ones((3, 3), bool))   # 斜めにつながる細い葉先も 1 つとみなす
    keep = np.unique(lab[(e > thr) & (lab > 0)])
    m = np.isin(lab, keep) & (lab > 0) | (e > thr)
    m = ndi.binary_closing(np.pad(m, 3), structure=morphology.disk(2).astype(bool))[3:-3, 3:-3]
    m = ndi.binary_fill_holes(m)
    m = remove_small(m, 4 * args.min_size, connectivity=2)
    m[[0, -1], :] = False
    m[:, [0, -1]] = False
    sk_sub = morphology.skeletonize(m)
    chains = trace_chains(sk_sub)
    gap = getattr(args, "gap", 3.0)
    if gap > 0:  # 細い葉が途中で切れたときにつなぎ直す
        chains = bridge_gaps(chains, gap * (mark["px_per_mm"] if mark else 0.006 * gray.shape[1]))
    chains = [ch + (y, x) for ch in chains]
    sk = np.zeros_like(gray, bool)
    sk[y:y + h, x:x + w] = sk_sub
    split = args.split * f if args.split is not None else x + w / 2
    return {"gray": gray, "sk": sk, "chains": chains, "thr": thr, "split": split, "roi": (x, y, w, h),
            "roi_from": roi_from, "mark": mark, "f": f, "off": off, "full_shape": full_shape, "mask": m}


def snap_trace(res: dict, stroke, step: int = 5, radius_mm: float = 4.0) -> dict | None:
    """なぞって補正: 人が大まかになぞった線（元の画像の座標 (y, x) の列）の近くだけで、
    抽出した根（葉）の中心を通る最短の道をさがし、その長さを測る。

    根の画素の上は進みやすく（中心ほど進みやすい）、根でない所は進みにくくするので、
    なぞった線が多少ずれても根の中心に吸い付く。途切れた所はなぞった線に沿って渡る。
    戻り値の length と path は元の画像の座標。
    """
    from scipy import ndimage as ndi
    from skimage.draw import line as draw_line
    from skimage.graph import route_through_array

    if res.get("mask") is None or len(stroke) < 2:
        return None
    f = res["f"]
    oy, ox = res.get("off", (0, 0))
    rx, ry, rw, rh = res["roi"]
    gw = res["gray"].shape[1] if "gray" in res else res.get("gray_w", 2000)
    ppm = res["mark"]["px_per_mm"] if res.get("mark") else 0.006 * gw * 1.4
    R = max(12.0, radius_mm * ppm)
    st = [((y - oy) * f - ry, (x - ox) * f - rx) for y, x in stroke]       # 測定範囲の中の座標
    ys, xs = [p[0] for p in st], [p[1] for p in st]
    y0, y1 = max(0, int(min(ys) - R)), min(rh - 1, int(max(ys) + R) + 1)
    x0, x1 = max(0, int(min(xs) - R)), min(rw - 1, int(max(xs) + R) + 1)
    if y1 - y0 < 3 or x1 - x0 < 3:
        return None
    m = res["mask"][y0:y1 + 1, x0:x1 + 1]
    line_img = np.zeros(m.shape, bool)
    clip = lambda v, n: int(min(max(round(v), 0), n - 1))
    for (ya, xa), (yb, xb) in zip(st[:-1], st[1:]):
        rr, cc = draw_line(clip(ya - y0, m.shape[0]), clip(xa - x0, m.shape[1]),
                           clip(yb - y0, m.shape[0]), clip(xb - x0, m.shape[1]))
        line_img[rr, cc] = True
    corridor = ndi.distance_transform_edt(~line_img) <= R
    mm = m & corridor
    dt = ndi.distance_transform_edt(mm)
    cost = np.where(mm, 1 + 8 / (1 + dt), 10.0)
    cost[~corridor] = 1e6

    def near(p):
        py, px = p[0] - y0, p[1] - x0
        yy, xx = np.nonzero(mm)
        if len(yy):
            d = np.hypot(yy - py, xx - px)
            i = int(np.argmin(d))
            if d[i] <= R:
                return int(yy[i]), int(xx[i])
        return clip(py, m.shape[0]), clip(px, m.shape[1])

    idx, _ = route_through_array(cost, near(st[0]), near(st[-1]), fully_connected=True, geometric=True)
    raw = np.array(idx, float)
    if len(raw) > 7:   # 画素の階段を均す
        k = np.ones(7) / 7
        raw = np.c_[np.convolve(np.pad(raw[:, 0], 3, mode="edge"), k, "valid"),
                    np.convolve(np.pad(raw[:, 1], 3, mode="edge"), k, "valid")]
    sel = list(range(0, len(raw), step))
    if sel[-1] != len(raw) - 1:
        sel.append(len(raw) - 1)
    pts = raw[sel] + (y0 + ry, x0 + rx)
    path = pts / f + (oy, ox)                                             # 元の画像の座標
    d = np.diff(path, axis=0)
    L = float(np.hypot(d[:, 0], d[:, 1]).sum())
    return {"length": L, "path": path, "base": path[0], "tip": path[-1], "depth": 0.0}


def simplify_line(pts, eps: float) -> np.ndarray:
    """折れ線 (y, x) を、形を保ったまま点の少ない線にする（Douglas-Peucker）。補正線の「動かせる点」に使う。"""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts.copy()
    keep = np.zeros(len(pts), bool)
    keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p1, p2 = pts[a], pts[b]
        v = p2 - p1
        L = np.hypot(*v) or 1.0
        seg = pts[a + 1:b]
        d = np.abs(v[1] * (p1[0] - seg[:, 0]) - (p1[1] - seg[:, 1]) * v[0]) / L
        i = int(np.argmax(d))
        if d[i] > eps:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return pts[keep]


def _near_on(g: np.ndarray, p) -> dict:
    """点 p に最も近い折れ線 g 上の位置: 線分の番号 i、根元からの道のり s、距離 d。"""
    best = {"d": 1e18, "i": 0, "s": 0.0}
    acc = 0.0
    for i in range(len(g) - 1):
        a, b = g[i], g[i + 1]
        v = b - a
        L2 = float(v @ v) or 1e-9
        t = min(1.0, max(0.0, float((np.asarray(p) - a) @ v) / L2))
        d = float(np.hypot(*(a + t * v - p)))
        if d < best["d"]:
            best = {"d": d, "i": i, "s": acc + t * np.sqrt(L2)}
        acc += np.sqrt(L2)
    best["total"] = acc
    return best


def splice_guide(guide, stroke, E: float):
    """補正した線 guide の一部をなぞり直したとき、なぞった部分だけを差し替えた線を返す。
    なぞり始めも終わりも線から E 以上離れていれば None（別の新しい補正）。
    線の上から外へなぞったときは、なぞった向きが先端向きなら先端側を、根元向きなら根元側を差し替える。"""
    g = np.asarray(guide, float)
    st = np.asarray(stroke, float)
    a, b = _near_on(g, st[0]), _near_on(g, st[-1])
    if a["d"] > E and b["d"] > E:
        return None
    if a["d"] > E:
        st, a, b = st[::-1], b, a
    if b["d"] <= E:
        if a["s"] > b["s"]:
            st, a, b = st[::-1], b, a
        return np.vstack([g[:a["i"] + 1], st, g[b["i"] + 1:]])
    v = g[a["i"] + 1] - g[a["i"]]
    if float((st[-1] - st[0]) @ v) >= 0:
        return np.vstack([g[:a["i"] + 1], st])
    return np.vstack([st[::-1], g[a["i"] + 1:]])


def prune_spurs(sk: np.ndarray, n: int) -> np.ndarray:
    """端点から n 回だけ削って戻す簡易的なヒゲ取り。

    分岐から伸びる n px 未満の短い枝は消える。主根の先端は削った分を
    元の画素から復元する。
    """
    from scipy import ndimage as ndi

    sk = sk.copy()
    k = np.ones((3, 3), int)
    k[1, 1] = 0
    orig = sk.copy()
    removed_ends = []
    for _ in range(n):
        nb = ndi.convolve(sk.astype(int), k, mode="constant")
        ends = sk & (nb == 1)
        removed_ends.append(ends)
        sk &= ~ends
    # 残った枝の先端から元の画素を伸ばし直す（本当の根の先端を復元）
    for _ in range(n):
        nb = ndi.convolve(sk.astype(int), k, mode="constant")
        ends = sk & (nb <= 1)
        grow = ndi.binary_dilation(ends, structure=np.ones((3, 3))) & orig & ~sk
        if not grow.any():
            break
        sk |= grow
    return sk


def save_overlay(res: dict, picked: list[dict], out: Path) -> None:
    from skimage.draw import line as draw_line

    gray = res["gray"]
    base = np.clip(gray, 0, 1) * 0.55
    rgb = np.dstack([base, base, base])
    rgb[morphology.dilation(res["sk"], morphology.disk(1)).astype(bool)] = [0.9, 0.25, 0.2]
    green = np.zeros(gray.shape, bool)
    for p in picked:
        pts = (np.asarray(p["path"], float) - np.asarray(res.get("off", (0, 0)), float)) * res.get("f", 1.0)
        for (r0, c0), (r1, c1) in zip(pts[:-1], pts[1:]):
            rr, cc = draw_line(int(r0), int(c0), int(r1), int(c1))
            green[rr, cc] = True
    rgb[morphology.dilation(green, morphology.disk(3)).astype(bool)] = [0.4, 1.0, 0.45]
    x, y, w, h = res["roi"]
    rgb[y:y + h, [x, min(x + w, gray.shape[1]) - 1]] = [1.0, 0.85, 0.3]
    rgb[[y, min(y + h, gray.shape[0]) - 1], x:x + w] = [1.0, 0.85, 0.3]
    sx = int(res["split"])
    rgb[y:y + h:6, sx] = [1.0, 0.85, 0.3]
    if res.get("mark"):  # 検出したスケールの印（水色。処理した画像の座標）
        (y1, x1), (y2, _) = res["mark"]["top"], res["mark"]["bottom"]
        xc = int(x1)
        rgb[int(y1):int(y2) + 1, max(0, xc - 40):xc - 30] = [0.3, 0.9, 1.0]
        for yy in (int(y1), int(y2)):
            rgb[max(0, yy - 1):yy + 2, max(0, xc - 60):xc + 20] = [0.3, 0.9, 1.0]
    out.parent.mkdir(parents=True, exist_ok=True)
    io.imsave(out, img_as_ubyte(rgb), check_contrast=False)


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.exists():
            files.append(p)
        else:
            print(f"見つかりません: {p}", file=sys.stderr)
    return files


def parse_frac(s: str):
    fx, fy = (float(v) for v in s.split(","))
    return fx, fy


def parse_crop(s: str):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4 or not all(0 <= x <= 1 for x in v) or v[2] <= 0 or v[3] <= 0:
        raise argparse.ArgumentTypeError("--crop は 左,上,幅,高さ を画像に対する割合(0〜1)で指定。例 0.17,0.13,0.66,0.72")
    return tuple(v)


def parse_roi(s: str):
    if s in ("auto", "full"):
        return None if s == "full" else "auto"
    v = [int(x) for x in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("--roi は x,y,幅,高さ の4つの整数で指定")
    return tuple(v)  # type: ignore[return-value]


def make_args(**over) -> argparse.Namespace:
    """コマンドラインの既定値で設定を作る（アプリから使う）。"""
    args = build_parser().parse_args(["_"])
    for k, v in over.items():
        setattr(args, k, v)
    if args.dpi:
        args.px_per_mm = args.dpi / 25.4
    return args


def line_key(c) -> tuple:
    """線を見分ける印 (根元と先端の座標)。"""
    return (int(c["base"][0]), int(c["base"][1]), int(c["tip"][0]), int(c["tip"][1]))


def pick_root(lines, side, split, roi, sel, mem=None, excl=()) -> tuple[dict | None, str]:
    """片側の根を 1 本選ぶ。mem = 記憶した根元 (測定範囲に対する割合 fx, fy) があれば、その近くから選ぶ。"""
    rx, ry, rw, rh = roi

    def ok(c):
        return (c["length"] >= sel["min_px"] and c["depth"] >= sel["min_depth"] * c["length"]
                and line_key(c) not in excl)

    if mem:
        mx, my = rx + mem[0] * rw, ry + mem[1] * rh
        R = sel["radius"] * rw
        near = [c for c in lines if ok(c) and np.hypot(c["base"][1] - mx, c["base"][0] - my) <= R]
        best = max(near, key=lambda c: c["length"], default=None)
        return best, ("" if best else "記憶した根元の近くに根がない")
    on_side = (lambda c: c["base"][1] < split) if side == "左" else (lambda c: c["base"][1] >= split)
    cs = [c for c in lines if ok(c) and on_side(c) and sel.get("low", -1) <= c["base"][0] <= sel["band"]]
    best = max(cs, key=lambda c: c["length"], default=None)
    return best, ("" if best else "検出なし")


def extend_tip(c: dict, mask: np.ndarray, oy: int, ox: int, max_px: float) -> dict:
    """中心線は葉先の手前（葉の幅の半分ほど）で止まるので、葉先の向きに葉の中を進んで本当の先端まで伸ばす。
    mask は測定範囲の中の葉の画素、(oy, ox) はその左上。進む向きは ±25°・±50° の中で、葉の中心に近い方を選ぶ。"""
    from scipy import ndimage as ndi

    path = np.asarray(c["path"], float)
    if len(path) < 6:
        return c
    dt = ndi.distance_transform_edt(mask)
    ok = ndi.binary_dilation(mask, np.ones((3, 3), bool))   # 幅 1 px の斜めの葉先でも途切れずにたどれるよう 1 px の余裕
    H, W = mask.shape
    p = path[-1] - (oy, ox)
    v = p - (path[max(0, len(path) - 12)] - (oy, ox))
    n = np.hypot(*v)
    if n == 0:
        return c
    v /= n
    ext, L = [], 0.0
    rot = lambda u, a: np.array([u[0] * np.cos(a) - u[1] * np.sin(a), u[0] * np.sin(a) + u[1] * np.cos(a)])
    while L < max_px:
        best = None
        for a in (0.0, 0.44, -0.44, 0.87, -0.87):
            u = rot(v, a)
            q = p + u
            iy, ix = int(round(q[0])), int(round(q[1]))
            if 0 <= iy < H and 0 <= ix < W and ok[iy, ix]:
                score = dt[iy, ix] - 0.3 * abs(a)
                if best is None or score > best[0]:
                    best = (score, q, u)
        if best is None:
            break
        p = best[1]
        v = 0.7 * v + 0.3 * best[2]
        v /= np.hypot(*v)
        ext.append(p + (oy, ox))
        L += 1.0
    if not ext:
        return c
    ext = np.array(ext)
    seg = np.vstack([path[-1:], ext])
    add = float(np.hypot(*np.diff(seg, axis=0).T).sum())
    out = dict(c)
    out["path"] = np.vstack([path, ext[::max(1, len(ext) // 20)], ext[-1:]])
    out["length"] = float(c["length"]) + add
    out["tip"] = out["path"][-1]
    return out


def _scaled(c: dict, k: float, off=(0, 0), leaf: bool = False) -> dict:
    path = np.asarray(c["path"], float) * k + np.asarray(off, float)
    depth = path[0, 0] - path[:, 0].min() if leaf else path[:, 0].max() - path[0, 0]  # 葉は上へ、根は下へ伸びた高さ
    return {"length": float(c["length"]) * k, "path": path, "base": path[0], "tip": path[-1], "depth": float(depth)}


def root_list(name, cands, picked, split, mm) -> list[dict]:
    """検出した根（条件を満たす候補）を左右ごとに長い順に並べた一覧。将来の一覧出力用に全部残す。"""
    out = []
    for side in ("左", "右"):
        cs = [c for c in cands if (c["base"][1] < split) == (side == "左")]
        cs.sort(key=lambda c: -c["length"])
        for i, c in enumerate(cs, 1):
            out.append({"file": name, "side": side, "rank": i, "length_px": round(c["length"], 1),
                        "length_mm": mm(c["length"]), "adopted": "○" if any(c is p for p in picked) else "",
                        "base_x": int(c["base"][1]), "base_y": int(c["base"][0]),
                        "tip_x": int(c["tip"][1]), "tip_y": int(c["tip"][0])})
    return out


def measure_image(path: Path, args) -> dict:
    """1 枚の画像を測る。rows は CSV の行（longest なら左・右の 2 行）。座標と px は元の画像のもの。"""
    res = analyze(path, args)
    k = 1.0 / res["f"]                    # 処理した画像 → 元の画像の倍率
    oy, ox = res.get("off", (0, 0))       # 切り抜いた位置（元の画像の座標）
    thr255 = round(res["thr"] * 255, 1)
    mark = None
    if res["mark"]:
        m0 = res["mark"]
        L = m0["length_px"] * k
        mark = {"length_px": L, "px_per_mm": L / args.mark_mm,
                "top": (m0["top"][0] * k + oy, m0["top"][1] * k + ox),
                "bottom": (m0["bottom"][0] * k + oy, m0["bottom"][1] * k + ox), "kind": m0.get("kind", "")}
    rx, ry, rw, rh = res["roi"]
    roi = (int(round(rx * k + ox)), int(round(ry * k + oy)), int(round(rw * k)), int(round(rh * k)))
    split = res["split"] * k + ox
    mark_px = ""
    if args.mark_mm:  # 画像ごとに印を測る。見つからなければ mm は空欄（別の値で代用しない）
        if mark:
            scale, source, mark_px = mark["px_per_mm"], mark.get("kind") or "印", round(mark["length_px"], 1)
        else:
            scale, source = None, "印が見つからない"
    else:
        scale, source = args.px_per_mm, ("指定値" if args.px_per_mm else "")
    min_px = args.min_mm * scale if scale else args.min_px
    mm = lambda px: round(px / scale, 2) if scale else ""
    extra = {"mark_px": mark_px, "px_per_mm": round(scale, 4) if scale else "",
             "mm_per_px": round(1 / scale, 5) if scale else "", "scale_from": source}
    rows, picked, cands, lines = [], [], [], []
    leaf = getattr(args, "target", "root") == "leaf"
    sel = {"min_px": min_px,
           "band": roi[1] + roi[3] * args.top_band if args.top_band > 0 and not leaf else float("inf"),
           "low": roi[1] + roi[3] * 0.75 if leaf else -1.0,   # 葉: 茎の付け根は範囲の下の方にある
           "min_depth": getattr(args, "min_depth", 0.25), "radius": getattr(args, "base_radius", 0.08)}
    if args.mode == "total":
        L = sum(chain_length(ch, args.step) for ch in res["chains"]) * k
        rows.append({"file": path.name, "length_px": round(L, 1), "length_mm": mm(L), **extra, "threshold": thr255})
    else:
        rx, ry, rw, rh = res["roi"]   # 処理した画像の座標
        if leaf:
            base_ok = lambda n: n[0] >= ry + 0.75 * rh
        else:
            band_w = ry + rh * args.top_band if args.top_band > 0 else float("inf")
            base_ok = lambda n: n[0] <= band_w
        paths = longest_paths(res["chains"], args.step, leaf, res["split"], base_ok,
                              max(8.0, 1.5 * res["mark"]["px_per_mm"]) if res["mark"] else 12.0)
        if leaf and res.get("mask") is not None:   # 葉先まで伸ばす（最大 15 mm）
            ppm = res["mark"]["px_per_mm"] if res["mark"] else 0.006 * res["gray"].shape[1]
            def both(c):   # 葉先と、茎の付け根（根元）の両方を伸ばす
                c = extend_tip(c, res["mask"], ry, rx, 15 * ppm)
                r = extend_tip({**c, "path": np.asarray(c["path"])[::-1]}, res["mask"], ry, rx, 3 * ppm)
                return {**r, "path": np.asarray(r["path"])[::-1], "base": np.asarray(r["path"])[-1],
                        "tip": np.asarray(r["path"])[0]}
            paths = [both(c) for c in paths]
        lines = [_scaled(c, k, (oy, ox), leaf) for c in paths]
        lines = [c for c in lines if c["length"] >= max(15.0, min_px * 0.3)]
        cands = [c for c in lines if c["length"] >= min_px and c["depth"] >= sel["min_depth"] * c["length"]
                 and sel["low"] <= c["base"][0] <= sel["band"]]
        mems = {} if leaf else (getattr(args, "bases", None) or {})
        for side in ("左", "右"):
            best, note = pick_root(lines, side, split, roi, sel, mems.get(side))
            row = {"file": path.name, "side": side, "length_px": "", "length_mm": "", **extra,
                   "base_x": "", "base_y": "", "tip_x": "", "tip_y": "", "threshold": thr255, "note": note}
            if best:
                picked.append(best)
                best["side"] = side
                row.update(length_px=round(best["length"], 1), length_mm=mm(best["length"]),
                           base_x=int(best["base"][1]), base_y=int(best["base"][0]),
                           tip_x=int(best["tip"][1]), tip_y=int(best["tip"][0]))
            rows.append(row)
    roots = root_list(path.name, cands, picked, split, mm)
    return {"rows": rows, "roots": roots, "picked": picked, "cands": cands, "lines": lines, "res": res, "scale": scale,
            "roi": roi, "roi_from": res["roi_from"], "split": split, "mark": mark, "sel": sel,
            "shape": tuple(res.get("full_shape", (round(res["gray"].shape[0] * k), round(res["gray"].shape[1] * k))))}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="根の長さを一括測定して CSV に出力")
    ap.add_argument("inputs", nargs="+", help="画像ファイルまたはフォルダ")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--px-per-mm", type=float, help="1 mm あたりのピクセル数（ブラウザ版の校正値をそのまま使える）")
    g.add_argument("--dpi", type=float, help="スキャナの解像度。px/mm = dpi / 25.4")
    ap.add_argument("--mark-mm", type=float, default=100.0,
                    help="緑のテープの黒い印の長さ(mm)。画像ごとに印を測ってスケールを決める（既定 100 = 10 cm）。"
                         "撮影距離が変わっても毎回測り直すので、前の画像の値は使わない。0 で無効にし --px-per-mm を使う")
    ap.add_argument("--mode", choices=["longest", "total"], default="longest",
                    help="longest: 左右それぞれ最も長い根（既定） / total: 写っている根の総延長")
    ap.add_argument("--crop", type=parse_crop, default=None,
                    help="測る前に画像を切り抜く（トリミングと同じ）。左,上,幅,高さを画像に対する割合で。例 0.17,0.13,0.66,0.72")
    ap.add_argument("--roi", type=parse_roi, default="auto",
                    help="測定範囲。auto（既定）: 水槽の内側を自動で探す / x,y,幅,高さ で指定 / full: 画像全体")
    ap.add_argument("--split", type=float, help="左右を分ける x 座標(px)。既定は測定範囲の中央")
    ap.add_argument("--min-mm", type=float, default=3.0, help="これより短いものは根とみなさない(mm)。スケール未指定時は --min-px")
    ap.add_argument("--min-px", type=float, default=60, help="スケール未指定時の最短の長さ(px)")
    ap.add_argument("--top-band", type=float, default=0.2,
                    help="根元(最も上の端)が測定範囲の上からこの割合以内にあるものだけを根とみなす。0で無効")
    ap.add_argument("--threshold", default="otsu", help="二値化しきい値 0-255、または otsu（既定）")
    ap.add_argument("--background", type=int, default=15,
                    help="背景ムラ除去の半径(px)。根の太さの倍程度。映り込み対策。0で無効")
    ap.add_argument("--mark-kind", choices=["auto", "blue", "green"], default="auto",
                    help="10 cm の基準: auto=青テープがあれば青テープ（上端〜下端）、なければ緑テープの黒線")
    ap.add_argument("--hair", type=int, default=-1,
                    help="根毛を消す強さ(px)。この半径より細いものを消してから中心線をとる。0で無効、"
                         "-1=自動（青テープの写真では 2、それ以外は無効）")
    ap.add_argument("--target", choices=["root", "leaf"], default="root",
                    help="測るもの: root=根（水中、上から垂れる） / leaf=葉（地上部、下の茎の付け根から葉先まで、葉の中心をたどる）")
    ap.add_argument("--gap", type=float, default=3.0,
                    help="途切れた根をつなぐ最大のすき間(mm)。向きがそろった端どうしだけつなぐ。0で無効")
    ap.add_argument("--hyst", type=float, default=0,
                    help="2段階しきい値の低い方（高い方に対する比）。明るい部分につながる薄い部分も拾う。0で無効")
    ap.add_argument("--hline", type=float, default=0.06,
                    help="水面・縁の横線とみなす長さ（処理画像の幅に対する割合）。これより長い水平な明るい線を除去。0で無効")
    ap.add_argument("--min-depth", type=float, default=0.25,
                    help="根元から下へ垂れている深さが、長さのこの割合以上のものだけを根とみなす（横線を除外）")
    ap.add_argument("--base-left", type=parse_frac, help="左の根元の位置。測定範囲に対する割合 fx,fy（例 0.15,0.02）")
    ap.add_argument("--base-right", type=parse_frac, help="右の根元の位置。測定範囲に対する割合 fx,fy")
    ap.add_argument("--base-radius", type=float, default=0.08, help="記憶した根元からの許容距離（測定範囲の幅に対する割合）")
    ap.add_argument("--work-width", type=int, default=2000, help="これより幅の大きい画像は縮小して処理する(px)。0で無効")
    ap.add_argument("--blob", type=float, default=0.004,
                    help="この太さ(画像の幅に対する割合、半径)を超える明るい塊（スポンジなど）を除外。0で無効")
    ap.add_argument("--invert", action="store_true", help="明るい背景に暗い根の場合に指定")
    ap.add_argument("--blur", type=float, default=1.0, help="ガウスぼかしの sigma。0で無効")
    ap.add_argument("--min-size", type=int, default=80, help="これより小さい塊(px)はゴミとして除去")
    ap.add_argument("--close", type=int, default=0, help="途切れた根をつなぐクロージング半径(px)。0で無効")
    ap.add_argument("--prune", type=int, default=0, help="この長さ(px)未満のヒゲ状の枝を除去（total 用）。0で無効")
    ap.add_argument("--keep-edge", action="store_true", help="測定範囲(--roi)の左右の端に触れる物も残す")
    ap.add_argument("--step", type=int, default=5, help="長さを測るときに線を結ぶ間隔(px)。既定5")
    ap.add_argument("--out", default="root_lengths.csv", help="結果 CSV")
    ap.add_argument("--all-out", help="検出したすべての根の長さ一覧 CSV（左右ごとに長い順）")
    ap.add_argument("--overlay-dir", help="確認用画像の保存先（緑＝採用した根、赤＝その他）")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.dpi:
        args.px_per_mm = args.dpi / 25.4
    args.bases = {k: v for k, v in (("左", args.base_left), ("右", args.base_right)) if v}
    if args.mark_mm and args.px_per_mm:
        print("注意: --mark-mm が有効なので --px-per-mm / --dpi は使いません（画像ごとに印を測ります）", file=sys.stderr)
    if not args.mark_mm and not args.px_per_mm:
        print("注意: スケールの指定がないため、長さは px のみ出力します", file=sys.stderr)

    files = collect(args.inputs)
    if not files:
        print("画像がありません", file=sys.stderr)
        return 1

    rows, roots = [], []
    for f in files:
        r = measure_image(f, args)
        rows += r["rows"]
        roots += r.get("roots", [])
        if args.mark_mm and not r["mark"]:
            print(f"{f.name}: スケールの印が見つかりません。mm は空欄になります", file=sys.stderr)
        for row in r["rows"]:
            side = f" {row['side']}" if "side" in row else ""
            if row["length_px"] == "":
                print(f"{f.name}{side}: 検出なし")
            else:
                print(f"{f.name}{side}: {row['length_px']} px {row['length_mm']}{' mm' if row['length_mm'] != '' else ''}")
        res, picked = r["res"], r["picked"]
        if args.overlay_dir:
            save_overlay(res, picked, Path(args.overlay_dir) / f"{f.stem}_overlay.png")

    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:  # Excel で文字化けしないよう BOM 付き
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {out}")
    if args.all_out and roots:
        with Path(args.all_out).open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(roots[0]))
            w.writeheader()
            w.writerows(roots)
        print(f"→ {args.all_out}（検出したすべての根）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
