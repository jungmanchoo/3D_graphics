#!/usr/bin/env python3
"""치마를 상품 사진과 실측으로 만든다. 화면(skirt.js)이 치수대로 재단해 물리로 늘어뜨리므로, 여기서는 치마 통에 두를 무늬 그림과 재단 치수를 만든다.

무늬 그림: 가로는 몸 둘레 한 바퀴(왼쪽 절반이 앞, 오른쪽 절반이 뒤), 세로는 허리에서 밑단까지. 사진 속 A라인 윤곽을 반듯한 네모로 편다
"""
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from scipy import ndimage

W, H = 1024, 1024                                         # 앞판 또는 뒤판 한 장의 크기
SIDE = .028                                               # 옆선에서 안쪽으로 이만큼(폭의 비율) 들어간 곳부터 쓴다. 가장자리에는 접힌 솔기의 밝은 줄이 있어 앞뒤가 만나는 곳에 흰 줄이 남는다


def views(path):
    """앞, 뒤 순서로 (사진, 윤곽)"""
    im = np.asarray(Image.open(path).convert("RGB")); a = im.astype(int); bg = np.median(np.vstack([a[2:8].reshape(-1, 3), a[-8:-2].reshape(-1, 3)]), 0)
    m = ndimage.binary_opening(np.abs(a - bg).max(2) > 28, iterations=2); lab, n = ndimage.label(m); size = ndimage.sum(m, lab, range(1, n + 1))
    if not n: raise ValueError("사진에서 옷을 찾지 못함")
    box = ndimage.find_objects(lab); out = []
    for i in sorted([i for i in np.argsort(-size)[:2] if size[i] > .4 * size.max()], key=lambda i: box[i][0].start):
        r, c = box[i]; out.append((im[r, c], ndimage.binary_fill_holes(lab[r, c] == i + 1)))
    return out


def body_only(k):
    """허리끈이나 고리처럼 옆으로 삐져나온 가는 것은 치마의 윤곽에서 뺀다"""
    n = max(3, k.shape[1] // 25); o = ndimage.binary_opening(np.pad(k, n), np.ones((1, n))); o = ndimage.binary_opening(o, np.ones((n, 1)))[n:-n, n:-n]
    return o if o.sum() > .9 * k.sum() else k


def front_line(im, top, l, r, h):
    """앞 허리선. 펼쳐 찍은 앞 사진에는 앞 허리 위로 뒤 허리의 안쪽이 같이 찍힌다. 양 끝에서 가운데로 처지는 선 가운데, 선을 따라 색이 가장 한결같이 바뀌는 것을 찾는다. 못 찾으면 0"""
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); G = [[z * d for d in np.gradient(cv2.GaussianBlur(lab[..., c], (0, 0), max(h / 350, 1)))] for c, z in ((0, 1.), (1, 1.5), (2, 1.5))]
    m, half = (l + r) / 2, (r - l) / 2; u = np.linspace(-.88, .88, 81); x = m + u * half; edge = np.interp(x, np.arange(len(top)), ndimage.uniform_filter1d(top, 9)); best = (0, None)
    for D in np.arange(.012, .10, .002) * h:
        for p in (1.5, 2, 2.6, 3.4):
            add = D * (1 - np.abs(u) ** p); y = edge + add; on = add > .008 * h
            if on.mean() < .55: continue
            dy = np.gradient(y, x); n = np.hypot(dy, 1); v = np.stack([(ndimage.map_coordinates(gy, [y, x], order=1) - dy * ndimage.map_coordinates(gx, [y, x], order=1)) / n for gy, gx in G], -1); a = np.array([v[j][on[j]].mean(0) for j in np.array_split(np.arange(81), 9) if on[j].any()]); size = np.linalg.norm(a, axis=1, keepdims=True); d = (a / (size + .3)).mean(0); d /= np.linalg.norm(d) + 1e-9; t = a @ d; cap = 1.5 * np.median(np.abs(t)); t = np.clip(t, -cap, cap); s = t.mean() - .7 * t.std()
            if s > best[0]: best = (float(s), (float(D), p))
    front_line.last = best
    return np.zeros(len(top)) if best[0] < FRONT else np.maximum(best[1][0] * np.maximum(1 - np.minimum(np.abs((np.arange(len(top)) - m) / half), 1) ** best[1][1], 0) - .003 * h, 0)


FRONT = 1.5                                               # 앞 허리선으로 볼 만큼 색이 뚜렷이 바뀌는 정도


def unwrap(rgb, k, front=False):
    """윤곽 안쪽을 네모로 편다. 허리와 밑단이 휘어 있어도 위아래 끝이 맞는다"""
    k = body_only(k); h, w = k.shape; rows = np.flatnonzero(k.any(1)); cols = np.flatnonzero(k.any(0)); near = ndimage.distance_transform_edt(~ndimage.binary_erosion(k, iterations=4), return_distances=False, return_indices=True); im = rgb[near[0], near[1]]
    top = np.interp(np.arange(w), cols, np.argmax(k[:, cols], 0)); low = np.interp(np.arange(w), cols, h - 1 - np.argmax(k[::-1][:, cols], 0))
    l = np.array([np.argmax(k[y]) for y in rows], float); r = np.array([w - 1 - np.argmax(k[y, ::-1]) for y in rows], float)
    # 허리는 가운데가 파이고 밑단은 둥글다. 맨 위와 맨 아래의 좁은 줄은 가장 가까운 온전한 줄의 폭을 쓴다
    wide = r - l; a = int(np.argmax(wide > .97 * np.median(wide[: max(4, len(rows) // 12)]))); b = len(rows) - 1 - int(np.argmax(wide[::-1] > .985 * wide[-len(rows) // 6:].max())); s = max(3, h // 60)
    l[:a], r[:a], l[b:], r[b:] = l[a], r[a], l[b], r[b]; l, r = (ndimage.gaussian_filter1d(q, s, mode="nearest") for q in (l, r))
    if front: top = top + front_line(im, top, l[0], r[0], h)
    v, u = np.mgrid[:H, :W].astype(float); v /= H - 1; u /= W - 1; y = rows[0] + v * (rows[-1] - rows[0])
    for _ in range(3):
        L, R = np.interp(y, rows, l), np.interp(y, rows, r); g = 3 + SIDE * (R - L); x = L + g + u * (R - L - 2 * g); t, d = np.interp(x, np.arange(w), top) + 3, np.interp(x, np.arange(w), low) - max(4, .009 * h); y = t + v * (d - t)
    return cv2.remap(im, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def process(image, spec, out):
    """상품 사진 -> 무늬 그림(jpg). 돌려주는 것은 화면이 재단할 치수(둘레 cm)"""
    from pants_pipeline import clean_edge
    v = views(image); a = np.hstack([unwrap(*v[0], True), unwrap(*v[-1])]); Image.fromarray(a).save(out, "JPEG", quality=92)
    return cut(spec)


def cut(spec): return dict(length=spec["length"], **{k: round(2 * spec[k], 1) for k in ("waist", "hip", "hem")})


def fit(glb, spec):
    """몸 둘레와 견준 여유(cm). 허리는 엉덩관절보다 17cm 위에서 잰다. 바지 허리가 걸리는 높이와 같다"""
    from pants_pipeline import GLB, cut as ring, flat
    g = GLB(glb); b = g.prim("Anny_Body"); at = b["attributes"]; v = g.get(at["POSITION"]).astype(float); f = g.get(b["indices"]).reshape(-1, 3).astype(int); J, W_ = g.get(at["JOINTS_0"]), g.get(at["WEIGHTS_0"]).astype(float); sk = g.j["skins"][0]; names = [g.j["nodes"][i]["name"] for i in sk["joints"]]
    arm = np.array([any(t in n for t in ("shoulder", "arm", "wrist", "finger", "metacarpal")) for n in names]); trunk = (W_ * arm[J]).sum(1) < .35; tf = f[trunk[f].all(1)]
    head = dict(zip(names, -g.get(sk["inverseBindMatrices"]).reshape(-1, 4, 4)[:, 3, :3].astype(float))); y = next(head[n][1] for n in names if n.startswith("upperleg01"))
    hip = max(flat(ring(v, tf, q)) for q in np.linspace(y - .08, y + .06, 8)); waist = flat(ring(v, tf, y + .17)); r = lambda q: round(float(q), 1)
    return {k: dict(garment=r(2 * spec[k]), body=r(2 * q), ease=r(2 * (spec[k] - q))) for k, q in (("waist", waist), ("hip", hip))}
