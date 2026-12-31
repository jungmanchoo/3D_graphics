#!/usr/bin/env python3
"""상의(맨투맨·니트)를 실측 옷본으로 만들어 꿰매고, 몸 위에 내려앉혀 저장한다.

  1) 옷본: 총장·어깨·가슴·소매·밑단 실측으로 앞판·뒤판·소매 2개를 평면에 그린다
  2) 무늬: 상품 사진을 옷본 좌표(cm)로 옮긴다. 사진에 안 보이는 옆면은 이웃한 무늬를 이어 채운다
  3) 봉제: 어깨선·옆선·소매 둘레를 같은 점으로 묶는다
  4) 착장: 중력을 주고 몸에 부딪히게 해 주름까지 만든다(PBD). 점 사이 길이는 옷본 길이로 되돌려 늘어나지 않게 한다
옷본 없이 추정하는 값: 목둘레, 소매통, 어깨 기울기 (상품 치수표에 없음)
"""
import io, time
import cv2, numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from pants_pipeline import CM, GLB, cut, flat, normals, weld

RIB = .30                                                 # 밑단 시보리가 늘어나는 한도(가정). 몸판과 소매는 늘리지 않는다
RA, RB, NC, RS = 16, 30, 40, 40                           # 암홀 위 줄, 아래 줄, 가로 칸, 소매 줄
OPEN = 7                                                  # 여는 옷을 입힐 때 앞섶을 양쪽으로 벌려 두는 거리(cm). 그 뒤는 중력과 몸이 정한다
NECK = 6.8                                                # 민소매의 목둘레 반폭이 이보다 좁으면(cm) 목이 들어가지 않는다
SHORT = 45                                                # 소매가 이보다 짧으면(cm) 짧은 소매로 만든다
DEBUG = None
PATTERN = .08       # 이보다 크면 체크나 줄무늬로 본다. 받은 23벌에서 무늬 없는 옷은 .075까지, 체크와 줄무늬는 .087부터였다


# ---------- 사진 ----------
def beside(q, spec):
    """소매가 몸통에 붙어 있어 틈이 안 보이는 쪽: 치수표의 가슴과 밑단 폭으로 몸통의 옆선을 정한다. 옆선 바깥이 소매다"""
    sc = spec["length"] / q["long"]; pit = .28 * max(spec["shoulder"] / 2 - .14 * spec["chest"], 0) + spec.get("armhole", .40 * spec["chest"])
    for s, (O, I, T) in enumerate(q["side"]):
        g = np.flatnonzero(~np.isnan(I))
        if len(g) >= .03 * q["h"] and g[0] < .62 * q["h"]: continue      # 아래쪽에서만 벌어진 것은 셔츠 밑단의 둥근 선이다
        a, b = int(pit / sc), int(np.flatnonzero(O > .8 * O.max()).max()) + 1
        if b - a < .15 * q["h"]: raise ValueError("소매가 몸통 뒤로 접혀 있어 만들 수 없음: 소매를 펼친 사진이 필요함")
        y = np.arange(a, b); t = np.minimum(np.interp(y, [a, q["h"] - 1], [spec["chest"] / 2 / sc, spec["hem"] / 2 / sc]), O[a:b] - 8 / sc)
        T[:], I[:] = np.nan, np.nan; T[a:b], I[a:b] = t, t + 3; q["guess"] = True


def rows_of(spec):
    """소매를 몇 줄로 나눌지. 0이면 민소매다"""
    e = spec.get("sleeve", 0); return 0 if not e else RS if e >= SHORT else max(8, int(round(e / 1.5)))


def corners(q, s, T):
    """짧은 소매의 네 귀퉁이(가운데에서 잰 거리, 줄): 어깨 끝, 소매 끝의 바깥과 안쪽, 겨드랑이. 짧은 소매는 비스듬히 뻗어 있어 긴 소매처럼 위아래로 훑을 수 없다"""
    h, w = q["h"], q["w"]; k = q["mask"][:, ::-1][:, w - w // 2:] if s == 0 else q["mask"][:, w // 2:]; body = np.median(T[int(.55 * h):int(.75 * h)]); d = np.arange(k.shape[1]); arm = k & (d[None] > body + .02 * w); arm[int(.7 * h):] = False
    lab, n = ndimage.label(arm)
    if not n: raise ValueError("사진에서 소매를 찾지 못함")
    size = ndimage.sum(arm, lab, range(1, n + 1)); y, x = np.nonzero(lab == np.argmax(size) + 1)
    if len(y) < .004 * h * w: raise ValueError("사진에서 소매를 찾지 못함: 소매를 펼친 사진이 필요함")
    i, j = np.argmax(.8 * x + .3 * y), np.argmax(.9 * y - .3 * x); edge = x <= x.min() + 2; pit = np.array([body, y[edge].max()], float)
    return np.array([x[i], y[i]], float), np.array([x[j], y[j]], float), pit


def spread(q, spec):
    """짧은 소매와 민소매 사진: 가운데에서 이어진 폭을 몸통으로 보고, 짧은 소매는 네 귀퉁이를 찾아 둔다"""
    h, w = q["h"], q["w"]; q["arm"] = []
    strips = [sum(b - a > .06 * w for a, b in np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)) for row in ndimage.binary_closing(q["mask"][int(.02 * h):int(.25 * h)], np.ones((1, max(3, w // 25)))).astype(int)]
    q["strips"] = float(np.mean(np.array(strips) > 2))
    if not rows_of(spec) and q["strips"] > .3: raise ValueError("어깨에 트임(컷아웃)이 있는 옷은 아직 만들 수 없음")      # 어깨끈이 셋 이상으로 갈라져 보인다
    if not rows_of(spec) and q["mask"][int(.04 * h):int(.12 * h)].sum(1).mean() < .22 * np.median(q["mask"][int(.4 * h):int(.6 * h)].sum(1)): raise ValueError("어깨가 끈으로 된 옷은 아직 만들 수 없음")
    for s, (O, I, T) in enumerate(q["side"]):
        T[:] = np.where(O > 0, O, np.nan)
        if rows_of(spec):
            for y in np.flatnonzero(~np.isnan(I)): T[y] = min(T[y], I[y])
            a, b, p = corners(q, s, np.nan_to_num(T)); T[: int(p[1]) + 1] = np.nan; sc = spec["length"] / q["long"]; tip = np.array([spec["shoulder"] / 2 / sc, 0]); up = q["hi"][int(np.clip(q["mid"] + (-1 if s == 0 else 1) * tip[0], 0, w - 1))]; tip[1] = min(up, a[1]); q["arm"].append(np.array([tip, a, b, p]))
            below = np.arange(h) > p[1]; low = np.arange(h) <= max(a[1], b[1]) + 2; T[below & low] = np.minimum(T[below & low], np.nanmedian(T[int(max(a[1], b[1])) + 3:][: int(.1 * h)]))
        I[:] = T


def photo_views(path, spec=None):
    im = np.asarray(Image.open(path).convert("RGB")); a = im.astype(int)
    bg = np.median(np.vstack([a[2:8].reshape(-1, 3), a[-8:-2].reshape(-1, 3)]), 0)
    m = ndimage.binary_opening(np.abs(a - bg).max(2) > 28, iterations=2); lab, n = ndimage.label(m); size = ndimage.sum(m, lab, range(1, n + 1)); out = []
    for i in sorted([i for i in np.argsort(-size)[:2] if size[i] > .4 * size.max()], key=lambda i: ndimage.find_objects(lab)[i][0].start):
        r, c = ndimage.find_objects(lab)[i]; k = ndimage.binary_fill_holes(lab[r, c] == i + 1); h, w = k.shape
        near = ndimage.distance_transform_edt(~ndimage.binary_erosion(k, iterations=4), return_distances=False, return_indices=True)
        belly = np.flatnonzero(k[:, int(.33 * w):int(.67 * w)].any(1)).max() + 1      # 짧은 옷은 소매가 몸통보다 아래까지 내려온다. 총장은 가운데의 끝까지로 잰다
        q = dict(img=im[r, c][near[0], near[1]], mask=k, h=h, w=w, long=belly, mid=w / 2, hi=np.where(k.any(0), np.argmax(k, 0), h - 1), side=[]); low = h - 1
        for flip in (0, 1):                               # 바깥선 O, 소매 안쪽 I, 몸통 옆선 T (가운데에서 잰 거리, 화소)
            half = k[:, ::-1][:, : w // 2] if flip else k[:, : w // 2]; W = half.shape[1]
            O = np.array([W - np.argmax(x) if x.any() else 0 for x in half], float); I, T = np.full(h, np.nan), np.full(h, np.nan)
            for y in range(int(.4 * h), h):
                gap, g = ndimage.label(~half[y, W - int(O[y]):]) if O[y] else (None, 0)
                if g:
                    s = ndimage.find_objects(gap)[0][0]; a0, a1 = O[y] - s.start, O[y] - s.stop
                    if s.stop - s.start > 2 and a1 > .15 * w: I[y], T[y] = a0, a1
            q["side"].append((O, I, T))
        out.append(q)
    if not out:
        raise ValueError("사진에서 옷을 찾지 못함")
    if spec and rows_of(spec) < RS:
        for q in out: spread(q, spec)
        return out
    for q in out:
        if spec: beside(q, spec)
    f = out[0]; g = [np.flatnonzero(~np.isnan(s[1])) for s in f["side"]]
    if min(map(len, g)) < .03 * f["h"]:
        raise ValueError("소매와 몸통 사이가 보이지 않음: 소매를 벌려 펼친 사진이 필요함")
    return out


def neck_width(q):
    """사진 윤곽에서 목 옆의 두 봉우리를 찾아 가운데에서 잰 폭(화소)을 돌려준다."""
    hi = ndimage.uniform_filter1d(q["hi"].astype(float), 5); m = q["w"] // 2; w = int(.22 * q["w"]); a = m - w + int(np.argmin(hi[m - w: m - 8])); b = m + 8 + int(np.argmin(hi[m + 8: m + w])); return (b - a) / 2


def neckline(q, spec):
    """민소매의 앞 목선. 사진 속 목 안쪽에는 뒤판과 상표가 비쳐 보이므로 윤곽으로는 알 수 없다. 목 양쪽을 잇는 곡선 가운데, 곡선을 따라 색이 가장 한결같이 바뀌는 것을 고른다
    하얀 상표처럼 한 곳만 크게 바뀌는 선에 끌려가지 않게, 조각마다의 크기를 가운데값의 1.5배까지만 센다
    돌려주는 것: 앞 깊이, 뒤 깊이(cm), 모양(1에 가까우면 V, 클수록 둥글다), 목 옆 반폭(cm)"""
    if "neck" in q: return q["neck"]
    sc = spec["length"] / q["long"]; w0 = neck_width(q); hi, h, wd = ndimage.uniform_filter1d(q["hi"].astype(float), 5), q["h"], q["w"]; lab = cv2.cvtColor(q["img"], cv2.COLOR_RGB2LAB).astype(np.float32); base = np.median(lab[int(.4 * h):int(.7 * h), int(.35 * wd):int(.65 * wd)].reshape(-1, 3), 0); tag = ndimage.binary_dilation(np.abs(lab[:int(.4 * h)] - base).max(2) > 60, iterations=max(2, int(.35 / sc)))
    if tag.mean() < .12: lab[:int(.4 * h)][tag] = base      # 목 안쪽의 상표를 지우고 본다
    G = [[z * d for d in np.gradient(cv2.GaussianBlur(lab[..., c], (0, 0), .25 / sc))] for c, z in ((0, 1.), (1, 1.5), (2, 1.5))]; u = np.linspace(-.93, .93, 90); C = []
    for a in np.arange(.9, 1.75, .07) * w0:
        for c in (-1.2, 0, 1.2):
            m = q["mid"] + c / sc; ys = [hi[int(np.clip(m + z * a, 0, wd - 1))] for z in (-1, 1)]; back = max(np.median(hi[int(m - .15 * a):int(m + .15 * a)]) - np.mean(ys), 0)
            if abs(ys[0] - ys[1]) > 2.5 / sc: continue
            for D in np.arange(max(4 / sc, back + 2.5 / sc), min(26 / sc, .5 * h), .4 / sc):
                for k in (1.2, 1.5, 1.9, 2.4, 3): C.append((a, m, np.mean(ys), D, k, back))
    q["neck"] = None
    if not C: return None
    a, m, y0, D, k, back = np.array(C).T[..., None]; x = m + u * a; t = np.abs(u); y = y0 + D * (1 - t ** k); dy = -D * k * t ** (k - 1) * np.sign(u) / a; n = np.hypot(dy, 1); at = [y.ravel(), x.ravel()]
    v = np.stack([(ndimage.map_coordinates(gy, at, order=1).reshape(x.shape) - dy * ndimage.map_coordinates(gx, at, order=1).reshape(x.shape)) / n for gy, gx in G], -1); p = v.reshape(len(C), 10, 9, 3).mean(2)
    size = np.linalg.norm(p, axis=2, keepdims=True); d = (p / (size + .3)).mean(1); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; e = (p * d[:, None]).sum(2); cap = 1.5 * np.median(np.abs(e), 1, keepdims=True); e = np.clip(e, -cap, cap); score = (e.mean(1) - .7 * e.std(1)) * (D[:, 0] * sc + 6) ** .25; i = int(score.argmax()); q["neck_score"] = float(score[i])
    if score[i] <= .1: return None
    a, m, y0, D, k, back = C[i]; q["neck_at"] = m
    if D * sc > 13 and k < 2.2: a, D, k = a - 2.4 / sc, D - 3 / sc, 1.3      # 깊이 파인 것은 V넥이다. 찾은 선은 테두리의 바깥 솔기라 그만큼 안쪽이 트인 곳이다
    ty, tx = np.nonzero(ndimage.binary_erosion(tag, iterations=max(1, int(.25 / sc)))); near = (np.abs(tx - m) < .8 * a) & (ty < y0 + 1.6 * D); ty, tx = ty[near], tx[near]
    for _ in range(12):                                  # 상표는 뒤판에 달린 것이라 앞 목선보다 위에만 보인다. 상표가 다 들어갈 때까지 목선을 넓힌다
        if tag.mean() > .12 or not len(ty) or (ty < y0 + D * (1 - np.minimum(np.abs((tx - m) / a), 1) ** k)).mean() > .995: break
        D += .25 / sc; a *= 1.03
    q["neck"] = D * sc + .4, float(np.clip(back * sc, .15 * a * sc, 1.2 * a * sc)), k, a * sc      # 0.4cm: 찾은 선은 테두리의 가장자리라 그만큼 더 잘라야 안쪽이 남지 않는다
    return q["neck"]


def lines(q, s):
    """행마다 바깥선·소매 안쪽·몸통 옆선. 틈이 안 보이는 위쪽은 틈이 시작되는 곳의 값을 쓴다."""
    O, I, T = q["side"][s]; y = np.arange(q["h"]); g = np.flatnonzero(~np.isnan(I))
    if not len(g): return O, .72 * O, .72 * O
    top = g[: max(3, len(g) // 8)]; return O, np.interp(y, g, I[g], left=np.median(I[top])), np.interp(y, g, T[g], left=np.median(T[top]))


def fold(x, lim):
    """lim 을 넘은 좌표를 거울처럼 되접는다: 사진에 없는 옆면에 같은 무늬가 이어진다."""
    p = 2 * lim; x = np.mod(x, p); return np.where(x > lim, p - x, x)


def side(x, lim):
    """사진 옆선(lim)보다 바깥은 옆구리 쪽 3할만 오가며 채운다. 통째로 되접으면 가슴의 로고가 옆구리에 한 번 더 나온다"""
    b = .3 * lim; return np.where(x > lim, lim - np.abs((x - lim + b) % (2 * b) - b), x)


def vee(q, spec):
    """여는 옷의 앞섶이 갈라지기 시작하는 깊이(cm). 깃 사이로 보이는 안감은 앞판과 색이 다르므로, 가운데 줄에서 앞판 색이 처음 이어지는 곳을 찾는다"""
    h, w, m = q["h"], q["w"], int(q["mid"]); lab = cv2.cvtColor(q["img"], cv2.COLOR_RGB2LAB).astype(float); a, b = int(.10 * w), int(.20 * w); side = np.vstack([lab[int(.45 * h):int(.75 * h), x0:x1].reshape(-1, 3) for x0, x1 in ((m + a, m + b), (m - b, m - a))])
    c = np.median(side, 0); tol = 3 * np.median(np.linalg.norm(side - c, axis=1)) + 8; e = max(2, w // 60); same = np.linalg.norm(np.median(lab[:, m - e:m + e], 1) - c, axis=1) < tol; run = max(3, int(3 * q["long"] / spec["length"]))
    return max(next((y for y in range(int(.02 * h), int(.55 * h)) if same[y:y + run].mean() > .9), 0) / q["long"] * spec["length"], 6.)


def opening(q, views, spec):
    """깃 안쪽 선. 펼쳐 찍은 앞 사진에는 깃 사이로 뒤판의 안감과 상표가 함께 찍혀 있어, 그대로 앞판에 붙이면 깃 안쪽에 안감이 달린 것처럼 보인다
    목 옆에서 한 번 꺾여 가운데로 모이는 선 가운데, 양쪽에서 선을 따라 색이 가장 한결같이 바뀌는 것을 고른다. 돌려주는 것: 목 옆 반폭, 꺾이는 높이, 그곳의 반폭, 깊이(cm). 못 찾으면 None"""
    flat_, inf = pattern(spec, q); hole = np.linalg.norm(np.diff(flat_[0][: RA + 1, -1], axis=0), axis=1).sum(); atlas, slot = bake(views, spec, sleeve(spec, hole, q, spec["length"] / q["long"])[1]); a = atlas[:, :slot["xs"][1]]; m, nw, wide = a.shape[1] / 2, inf["nw"], bool(spec.get("open"))
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32); G = [[w * d for d in np.gradient(cv2.GaussianBlur(lab[..., c], (0, 0), .22 * PX))] for c, w in ((0, 1.), (1, 1.5), (2, 1.5))]; t = np.linspace(0, 1, 24); C = []
    for D in np.arange(10.5 if wide else 8.5, min(42 if wide else 20, .6 * spec["length"]), .5):
        for a0 in np.arange(.9 * nw, max(1.3 * nw, 8.6), .4): C += [(a0, 0., a0, D)] + [(a0, k * D, z * a0, D) for k in (.2, .35, .5, .65) for z in (1, .88, .76, .64)]
    a0, y1, a1, D = np.array(C).T[..., None]; x = np.concatenate([a0 + (a1 - a0) * t, a1 * (1 - t)], 1); y = np.concatenate([y1 * t, y1 + (D - y1) * t], 1); dx, dy = np.gradient(x, axis=1), np.gradient(y, axis=1); n = np.hypot(dx, dy) + 1e-9; nx, ny = dy / n, -dx / n; on = (y > 1.2) & (n > 1e-6); score = []
    for sg in (-1, 1):
        at = [(y * PX + 8).ravel(), (m + sg * x * PX).ravel()]; v = np.stack([(ndimage.map_coordinates(gx, at, order=1).reshape(x.shape) * nx * sg + ndimage.map_coordinates(gy, at, order=1).reshape(x.shape) * ny) * on for gy, gx in G], -1)
        p = np.add.reduceat(v, np.arange(0, 48, 6), axis=1) / np.maximum(np.add.reduceat(on, np.arange(0, 48, 6), axis=1), 1)[..., None]; d = p.mean(1); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; score.append((np.clip((p * d[:, None]).sum(2), -1.5, 1.5), np.add.reduceat(on, np.arange(0, 48, 6), axis=1) > 0))
    e, ok = np.concatenate([z[0] for z in score], 1), np.concatenate([z[1] for z in score], 1); e = np.ma.masked_array(e, ~ok); sc = np.asarray((e.mean(1) - .5 * e.std(1)) * (D[:, 0] + a0[:, 0]) ** .25); i = int(sc.argmax()); a0, y1, a1, D = map(float, C[i]); return (a0 + (g := float(np.clip(8 - a0, .4, 1))), y1, a1 + g, D + .5) if sc[i] > .9 else None      # 선은 어두운 옷에서 조금 안쪽으로 잡히기 쉽다. 1cm 더 자르면 안감이 남지 않고, 깃은 그보다 훨씬 넓어 티가 나지 않는다


# ---------- 옷본 ----------
def pattern(spec, q):
    L, sh, chest, hem = spec["length"], spec["shoulder"] / 2, spec["chest"] / 2, spec["hem"] / 2
    nw = spec.get("neck") or float(np.clip(neck_width(q) * spec["length"] / q["long"], .10 * spec["chest"], .17 * spec["chest"])); nw = nw if rows_of(spec) or spec.get("neck") else float(np.clip(neck_width(q) * spec["length"] / q["long"], NECK, max(sh - 3, NECK)));      # 어깨가 좁은 민소매도 목은 들어가야 한다. 목이 좁으면 어깨끈이 목에 걸려 한쪽으로 흘러내린다
    if not rows_of(spec) and not spec.get("neck") and (n_ := neckline(q, spec)): nw = float(np.clip(n_[3], NECK, max(sh - 3, NECK)))
    v = spec.get("vneck"); nw = min(v[0] + .2, sh - 3) if v else nw      # 깃 안쪽 선을 찾은 옷은 목 옆도 그 선에서 시작한다
    fd = 1.12 * nw; arm = spec.get("armhole", .40 * spec["chest"]); slope = .28
    line = lambda x: slope * np.maximum(np.abs(x) - nw, 0); tip = line(sh); pit = tip + arm; out = []
    for front in (1, 0):
        cut_ = neckline(q, spec) if not rows_of(spec) else None; dip, bend = (cut_[0] if front else min(cut_[1], cut_[0] - 1), cut_[2] if front else 2.4) if cut_ else (fd if front else -2.2 if spec.get("collar") and v else .24 * nw, 0)      # 깃이 있는 옷은 뒷목이 목선보다 위로 선다
        u = np.linspace(-1, 1, NC + 1); nn = int(round(nw / sh * NC / 2)); m = NC // 2; ux = np.r_[np.linspace(-1, -nw / sh, m - nn + 1)[:-1], np.linspace(-nw / sh, nw / sh, 2 * nn + 1), np.linspace(nw / sh, 1, m - nn + 1)[1:]]
        x0 = ux * sh; ve = min(max(vee(q, spec), 11 if spec.get("collar") else 0), .8 * pit) if front and spec.get("open") else 0      # 여는 옷의 앞은 둥근 목선 대신 V자로 파인다
        top = np.where(np.abs(x0) < nw - 1e-9, ve * (1 - np.abs(x0) / nw), line(x0)) if ve else np.where(np.abs(x0) < nw - 1e-9, dip * (np.maximum(1 - (np.abs(x0) / nw) ** bend, 0) if bend else np.sqrt(np.maximum(1 - (np.abs(x0) / nw) ** 2.4, 0))), line(x0)); rows = []; shift, low = 0, pit
        if front and v:                                   # 깃 안쪽 선을 따라 앞판의 목둘레를 자른다. 점은 선의 길이를 따라 고르게 놓는다
            k = np.array([[nw, 0], [min(v[2], nw), v[1]], [0, v[3]]]); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]; i = np.arange(-nn, nn + 1); z = (1 - np.abs(i) / nn) * d[-1]; top = top.copy(); top[m - nn:m + nn + 1] = np.interp(z, d, k[:, 1]); shift = np.zeros(NC + 1); shift[m - nn:m + nn + 1] = np.sign(i) * np.interp(z, d, k[:, 0]) - x0[m - nn:m + nn + 1]
            low = np.maximum(pit, top + 2.5)              # 겨드랑이보다 깊이 파인 곳은 그 아래에서 몸통이 시작된다
        for r in range(RA + 1):
            t = r / RA; rows.append(np.c_[ux * (sh + (chest - sh) * t ** 2) + shift * (1 - t) ** 2, top + (low - top) * t])
        for r in range(1, RB + 1):
            t = r / RB; w = chest if r == 1 else hem + (chest - hem) * (1 - max(0, (t - 1 / RB) / (1 - 1 / RB)) ** 3); rows.append(np.c_[ux * w, np.full(NC + 1, 0.) + low + (L - low) * t])
        out.append(np.array(rows))
    return out, dict(pit=pit, tip=tip, nn=nn, nw=nw)


def sleeve(spec, hole, q, sc):
    """소매 반쪽(앞 또는 뒤): 위 접힌 선에서 잰 폭을 줄마다 정한다. 첫 줄은 암홀 길이와 같다."""
    n = rows_of(spec)
    if n < RS:                                            # 짧은 소매의 끝 폭은 사진에서 잰다. 민소매는 소매가 없다
        s = np.linspace(0, spec.get("sleeve", 0), n + 1); cuff = float(np.clip(np.mean([np.linalg.norm(c[1] - c[2]) for c in q["arm"]]) * sc, 9, .95 * hole)) if n else 0; return s, np.linspace(hole, cuff or hole, n + 1), cuff
    O, I, _ = lines(q, 0); g = np.flatnonzero(~np.isnan(q["side"][0][1])); y1 = np.flatnonzero(O > .8 * O.max()).max()
    w = (O - I) * sc; cuff = float(np.clip(np.median(w[max(y1 - int(2 / sc), 0): y1 - 2]), 7, 14)); low = float(np.clip(np.median(w[g[: max(3, len(g) // 3)]]), cuff, 20))
    s = np.linspace(0, spec["sleeve"], RS + 1); e = spec["sleeve"]
    return s, np.interp(s, [0, .5 * e, e - 7, e - 5, e], [hole, max(.72 * hole, low), max(low, cuff * 1.15), cuff, cuff]), cuff


# ---------- 무늬 ----------
PX = 14
LACE = 2      # 레이스 옷의 그림은 이 배수만큼 촘촘하게 만든다(실의 폭이 1mm쯤이다)


def see_through(views, spec):
    """레이스 소매: 상품 사진의 소매에서 무늬가 가장 또렷한 띠를 골라 실과 구멍을 나눈다. 돌려주는 것은 소매 조각을 채울 그림(RGBA). 구멍은 투명하다
    구멍은 둘레의 실보다 어둡고(뒤쪽 천이 비침) 폭이 좁거나, 사진 배경이 그대로 보여 아주 밝다. 그늘은 구멍보다 넓으므로 섞이지 않는다"""
    best = None
    for q in (views[0], views[-1]):
        sc = spec["length"] / q["long"]; K = PX * LACE
        for s in (0, 1):
            O, I, _ = lines(q, s); ok = np.flatnonzero(~np.isnan(I) & ((O - I) * sc > 3.5)); ok = ok[ok < np.flatnonzero(O > .8 * O.max()).max() - 6]
            if len(ok) * sc < 15: continue
            y0, y1 = ok[0], ok[-1]; H = int((y1 - y0) * sc * K); yy, xx = np.mgrid[:H, :int(5 * K)].astype(np.float32); my = y0 + yy / K / sc
            for at in (.08, .3, .5):       # 소매 폭에서 안쪽·가운데·바깥쪽 5cm 띠. 안쪽 끝에서 at 만큼 들어간 곳부터
                o, i = np.interp(my, np.arange(q["h"]), O), np.interp(my, np.arange(q["h"]), I); d = i + at * (o - i) + 3 + xx / K / sc; mx = q["mid"] + (-d if s == 0 else d); good = (d < o - 3).all(1)
                if good.mean() < .6: continue
                r = np.flatnonzero(good); im = cv2.remap(q["img"], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[r[0]:r[-1] + 1]
                L = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), .035 * K).astype(np.float32); n = int(.75 * K) | 1; near = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))), (0, 0), .2 * K)
                hole = (near - L > .085 * near) | (L > 249); c = hole.mean(); burnt = (L > 249).mean(); sharp = np.median((near - L)[hole]) / np.median(near) if hole.any() else 0; dark = np.std(near) / np.mean(near)
                score = sharp - 2 * burnt - .8 * dark - abs(c - .22)
                if best is None or score > best[0]: best = score, im, near, hole
    if best is None: return None
    _, im, near, hole = best; K = PX * LACE; hole = ndimage.binary_opening(hole, iterations=1); lab, m = ndimage.label(hole); big = np.r_[0, ndimage.sum(hole, lab, range(1, m + 1))]; hole = big[lab] > (.09 * K) ** 2
    r = cv2.blur(hole.mean(1).astype(np.float32)[:, None], (1, int(1.5 * K) | 1))[:, 0] < .34; r = np.flatnonzero(r); im, near, hole = (z[r[0]:r[-1] + 1] for z in (im, near, hole))      # 소매가 접혀 통째로 어두운 끝부분은 뺀다
    thread = np.median(im[~hole], 0); f = im.astype(np.float32) / near[..., None] * near[~hole].mean(); f = np.where(hole[..., None], thread, f)            # 그늘을 빼고, 구멍 자리의 색은 실 색으로 채워 가장자리에 검은 테가 생기지 않게 한다
    t = np.dstack([np.clip(f, 0, 255), 255 - 255 * cv2.GaussianBlur(hole.astype(np.float32), (0, 0), .7)]).astype(np.uint8); t = np.concatenate([t, t[:, ::-1]], 1); return np.concatenate([t, t[::-1]], 0)


def lace_atlas(atlas, xs, views, spec):
    """소매가 레이스인 상의의 그림. 몸판은 그대로 두고 소매 넉 장을 투명한 구멍이 있는 무늬로 채운다"""
    t = see_through(views, spec)
    if t is None: raise ValueError("사진에서 레이스 무늬를 찾지 못했습니다. 소매가 펼쳐진 사진이 필요합니다")
    k = int(LACE); big = cv2.resize(atlas, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); big = np.dstack([big, np.full(big.shape[:2], 255, np.uint8)]); body = np.median(atlas[int(.2 * len(atlas)):int(.7 * len(atlas)), xs[0]:xs[1]], (0, 1)); c = t[..., :3].astype(np.float32); t = t.copy(); t[..., :3] = np.clip(c * (body / np.median(c[t[..., 3] > 200], 0)), 0, 255)
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        if i in (0, 3): continue
        w = (b - a) * k; h = len(big); big[:, a * k:b * k] = np.roll(np.tile(t, (h // len(t) + 1, w // t.shape[1] + 1, 1)), -i * 37, 1)[:h, :w]
    return big


def cloth_patch(views, spec):
    """소매가 사진에 좁게만 보이는 체크와 줄무늬 옷: 소매에 쓸 깨끗한 무늬를 뒤판에서 고른다. 무늬가 없으면 None"""
    q = views[-1]; sc = spec["length"] / q["long"]; y0, y1 = int(.62 * spec["chest"] / sc), int(q["long"] - 7 / sc); x0 = int(3 / sc); x1 = int((min(spec["chest"], spec["hem"]) / 2 - 4) / sc)
    if y1 - y0 < 12 / sc or x1 - x0 < 9 / sc: return None
    L = cv2.cvtColor(q["img"], cv2.COLOR_RGB2GRAY).astype(float); m = int(q["mid"]); score = []
    for part in (L[y0:y1, m + x0:m + x1], L[y0:y1, m - x1:m - x0]):
        for ax in (0, 1):                                 # 가로세로로 평균을 내도 남는 밝기 차이가 무늬다. 주름과 그늘은 넓게 퍼지므로 빼고 본다
            v = part.mean(ax); score.append((v - ndimage.gaussian_filter1d(v, 5 / sc)).std() / 100)
    return dict(q=q, sc=sc, y=(y0, y1), x=(x0, x1), score=max(min(score[0], score[2]), min(score[1], score[3])))


def clean_patch(views, spec):
    """셔츠와 재킷의 소매 위쪽과 옆구리를 채울 깨끗한 천. 주머니·봉제선·글자가 가장 적은 네모를 앞뒤 사진의 몸통에서 고른다"""
    best = None
    for i, q in ((1, views[-1]), (0, views[0])):
        sc = spec["length"] / q["long"]; L = cv2.cvtColor(q["img"], cv2.COLOR_RGB2LAB).astype(np.float32); e = np.abs(cv2.GaussianBlur(L, (0, 0), .22 / sc) - cv2.GaussianBlur(L, (0, 0), 1.6 / sc)).max(2); w, half = int(8 / sc), (min(spec["chest"], spec["hem"]) / 2 - 5) / sc
        for y0 in range(int(20 / sc), int(q["long"] - 20 / sc), max(1, int(2 / sc))):
            for h in (13, 20):
                y1 = y0 + int(h / sc)
                if y1 > q["long"] - 7 / sc: continue
                for x0 in range(int(2 / sc), int(half - w), max(1, int(1 / sc))):
                    for z in (-1, 1):
                        a = int(q["mid"] + (x0 if z > 0 else -x0 - w)); b = e[y0:y1, a:a + w]
                        v = np.percentile(b, 99) + .5 * b.mean() + abs(float(np.median(L[y0:y1, a:a + w, 0])) - float(np.median(L[int(.35 * q["h"]):int(.8 * q["h"]), int(q["mid"] - .6 * half):int(q["mid"] + .6 * half), 0]))) * .3 + (1.5 if h == 13 else 0) + (1 if i == 0 else 0)
                        if best is None or v < best[0]: best = v, q, sc, (y0, y1), (a, a + w)
    if best is None: return None
    _, q, sc, y, x = best; return dict(q=q, sc=sc, y=y, x=x)


def cloth(patch, x, y):
    """깨끗한 천을 거울처럼 이어 붙여 옷본 자리(cm)를 채운다"""
    go = lambda v, a, b: a + np.abs((v + (b - a)) % (2 * (b - a)) - (b - a)); c = patch["sc"]
    return cv2.remap(patch["q"]["img"], go(x / c, *patch["x"]).astype(np.float32), go(y / c - patch["y"][0], *patch["y"]).astype(np.float32), cv2.INTER_CUBIC)


def cuff_photo(q, s, sc, W, t, v):
    """사진 속 소매 끝을 비스듬한 대로 따라가며 편다. t: 소매 끝에서 올라온 거리, v: 바깥 접힌 선에서 안쪽까지(0~1), W(t): 그 자리의 소매 폭. 모두 cm
    줄마다 옆으로만 훑으면 기울어진 소매 끝이 지그재그가 되고, 모자란 폭을 거울로 채우면 단추와 트임이 두 번 나온다"""
    m = q["mid"]; O = q["side"][s][0]; y1 = int(np.flatnonzero(O > .8 * O.max()).max()); r = np.arange(int(.5 * q["h"]), int(y1 - 2 / sc)); d = O[r] - O[r + int(1 / sc)]; laid = len(r) and d.max() > 1.2 / sc      # 소매 끝이 몸통 위에 얹혀 찍힌 사진: 바깥선이 갑자기 안으로 들어가는 곳이 소매 끝이다
    if laid: y1 = int(r[d.argmax()] + .5 / sc)
    cuff_photo.laid = False      # 몸통 위에 비스듬히 놓인 소매는 끝이 말려 있어 펴도 찢어져 보인다. 사진을 쓰지 않는다
    y = np.arange(max(int(y1 - 16 / sc), 0), int(y1 - 3 / sc)); k = np.polyfit(y, O[y], 1); k = np.polyfit(y[(r := np.abs(O[y] - np.polyval(k, y))) <= np.percentile(r, 80)], O[y][r <= np.percentile(r, 80)], 1)
    cuff_photo.laid = bool(k[0] < -.2)
    u = np.array([k[0], 1.]); u /= np.linalg.norm(u); n = np.array([-u[1], u[0]]); o = np.array([np.polyval(k, y1), y1], float)      # u: 소매 끝 쪽, n: 안쪽. (가운데에서 잰 거리, 줄)
    P = np.arange(-24, 5, .1); C = np.arange(-4, 14, .1); g = o + (P[:, None, None] * u + C[None, :, None] * n) / sc; M = ndimage.map_coordinates(q["mask"].astype(np.float32), [g[..., 1], m + (-g[..., 0] if s == 0 else g[..., 0])], order=1) > .5
    out = np.array([C[np.argmax(r)] if r.any() else np.nan for r in M]); w = float(W(0.)); c0 = np.nanmedian(out[(P > -8) & (P < -4)])
    e = np.array([P[np.flatnonzero(M[:, i])[-1]] if M[:, i].any() else np.nan for i in np.flatnonzero((C > c0 + .12 * w) & (C < c0 + .62 * w))]); x = C[(C > c0 + .12 * w) & (C < c0 + .62 * w)]; ok = ~np.isnan(e); x, e = x[ok], e[ok]
    if laid: z = np.array([0., 0.])                       # 몸통에 가려 끝선이 안 보인다. 소매와 직각으로 끝난다고 본다
    else: z = np.polyfit(x, e, 1); r = np.abs(e - np.polyval(z, x)); z = np.polyfit(x[r <= np.percentile(r, 70)], e[r <= np.percentile(r, 70)], 1)
    z[0], at = np.clip(z[0], -.45, .45), np.polyval(z, x.mean()); end = lambda c: at + z[0] * (c - x.mean())
    out = ndimage.uniform_filter1d(np.where(np.isnan(out) | (P > at - 1.5), np.interp(P, P[(P < at - 1.5) & ~np.isnan(out)], out[(P < at - 1.5) & ~np.isnan(out)]), out), 15)
    c = c0 + v * w; p = end(c) - np.maximum(t, .6); c = np.interp(p, P, out) + .35 + v * (W(np.maximum(t, 0)) - .9); p = end(c) - np.maximum(t, .6)
    X = o[0] + (p * u[0] + c * n[0]) / sc; Y = o[1] + (p * u[1] + c * n[1]) / sc
    return cv2.remap(q["img"], (m + (-X if s == 0 else X)).astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def bake(views, spec, S, lace=False):
    """옷본 좌표(cm) 그대로의 무늬 그림. 앞판·뒤판·소매 4장을 한 장에 모은다."""
    nw_ = pattern(spec, views[0])[1]["nw"]; H = int(np.ceil(max(spec["length"], spec.get("sleeve", 0)) * PX)) + 16; Wb = int(np.ceil(max(spec["chest"], spec["shoulder"]) * PX)) + 24; Ws = int(np.ceil(S.max() * PX)) + 24 if rows_of(spec) else 0      # 민소매는 소매 자리를 두지 않는다
    n = rows_of(spec); plain = cloth_patch(views, spec) if n == RS else None; plain = plain if plain and plain["score"] > PATTERN else None
    tidy = clean_patch(views, spec) if n == RS and not lace and (spec.get("open") or spec.get("collar")) else None
    atlas = np.zeros((H, 2 * Wb + 4 * Ws, 3), np.uint8); slot = {}; x0 = 0; xs = [0]
    for f, q in enumerate((views[0], views[-1])):
        sc = spec["length"] / q["long"]; L = [lines(q, 0), lines(q, 1)]; X = np.arange(q["w"])
        yy, xx = np.mgrid[:H, :Wb].astype(float); cx = (xx - Wb / 2) / PX / sc; cy = (yy - 8) / PX / sc; row = np.clip(cy, 0, q["h"] - 1); mx = np.zeros_like(cx); past = np.full_like(cx, -9)
        for s, (_, _, T) in enumerate(L):
            g0 = np.flatnonzero(~np.isnan(q["side"][s][1])); g0 = g0[0] if len(g0) else .4 * q["h"]; dark = np.clip(1 - (row - g0) / (9 / sc), 0, 1)   # 소매와 몸통이 맞닿은 곳의 그림자가 무늬로 접혀 들어가지 않게 안쪽에서 접는다
            lim = np.interp(row, np.arange(q["h"]), T) - 5 - (0 if q.get("guess") else 3.2 / sc * dark); k = (cx < 0) if s == 0 else (cx >= 0); ax = np.abs(cx)
            if q.get("guess"):                            # 사진 속 몸통이 치수보다 좁게 접혀 있으면 무늬를 조금 늘려 맞춘다. 되접으면 가슴의 로고가 두 개가 된다
                half = np.interp(row * sc, [0, .5 * spec.get("armhole", .4 * spec["chest"]), .5 * spec["chest"], spec["length"]], [spec["shoulder"] / 2, spec["shoulder"] / 2, spec["chest"] / 2, spec["hem"] / 2]) / sc; ax = ax * np.clip(lim / half, .72, 1)
            mx[k] = ((-1 if s == 0 else 1) * side(ax, lim))[k]; past[k] = (ax - lim)[k] * sc
            if tidy:                                      # 소매가 몸통 위에 얹혀 찍힌 줄: 바깥선에서 소매 폭만큼 안쪽까지는 소매다
                O = q["side"][s][0]; y1 = np.flatnonzero(O > .8 * O.max()).max(); inward = np.polyfit(g_ := np.arange(int(.5 * q["h"]), max(int(y1 - 2 / sc), int(.5 * q["h"]) + 9)), O[g_], 1)[0] < -.12; over = np.interp(row, np.arange(q["h"]), ndimage.minimum_filter1d(O, max(3, int(3 / sc)))) - np.interp(row, [.5 * spec["chest"] / sc, max(y1 - 10 / sc, .6 * spec["chest"] / sc)], [13, 14] if inward else [4, 11]) / sc; past[k] = np.where((row > .5 * spec["chest"] / sc) & (row < y1 + 1 / sc), np.maximum(past, (ax - over) * sc), past)[k]
                pit_ = .5 * spec["chest"]; near_ = np.interp(row * sc, [.12 * spec["chest"], .3 * spec["chest"], pit_, pit_ + 16], [spec["shoulder"] / 2 - 1, spec["shoulder"] / 2 - 2, spec["chest"] / 2 - 5, spec["chest"] / 2 - 2]); past[k] = np.where(row * sc < pit_ + 16, np.maximum(past, np.abs(cx) * sc - near_), past)[k]      # 진동 둘레의 그림자가 겨드랑이에 얼룩으로 남지 않게 한다
        top_ = q["hi"].astype(float)
        if f == 0 and (spec.get("open") or not n and neckline(q, spec)): w_ = int(neckline(q, spec)[3] / sc if not n and neckline(q, spec) else neck_width(q)); m_ = int(q["mid"]); top_[m_ - w_:m_ + w_] = np.linspace(top_[m_ - w_], top_[m_ + w_], 2 * w_)      # 앞 사진의 목 가운데는 뒤판의 깃이다. 앞판의 무늬가 그만큼 밀리지 않게 두 목점을 잇는다
        mx += q["mid"]; hi = np.interp(mx, X, ndimage.uniform_filter1d(top_, 7)) + (max(5, 1.4 / sc) if f and tidy else 5); line = .28 * np.maximum(np.abs(cx * sc) - nw_, 0) / sc
        my = cy + np.maximum(hi - line, 0) * np.clip(1 - (cy - line) / (22 / sc), 0, 1); my = np.minimum(np.maximum(my, hi), q["h"] - 5)
        low = q["h"] - 1 - np.argmax(q["mask"][::-1], 0)
        if tidy:                                          # 밑단 아래로 반대쪽 판이 내려와 보이는 사진: 그 안감과 그림자가 시작되는 줄 위에서 자른다. 가운데는 단추와 지퍼가 있어 양옆에서 본다
            m_ = int(q["mid"]); lab_ = cv2.cvtColor(q["img"], cv2.COLOR_RGB2LAB).astype(np.float32); mid_ = np.median(lab_[int(.5 * q["h"]):int(.8 * q["h"]), m_ - int(14 / sc):m_ + int(14 / sc)], (0, 1)); cols_ = np.r_[np.arange(m_ - int(14 / sc), m_ - int(4 / sc)), np.arange(m_ + int(4 / sc), m_ + int(14 / sc))]; cols_ = cols_[(cols_ >= 0) & (cols_ < q["w"])]; up_ = np.arange(int(1 / sc), int(6.5 / sc)); band_ = lab_[np.clip(low[cols_][None] - up_[:, None], 0, q["h"] - 1), cols_[None]]
            out_ = np.abs(band_[..., 0] - mid_[0]) > np.maximum(.28 * mid_[0], 20); out_ = ndimage.uniform_filter1d(out_.astype(float), max(3, int(.25 / sc)), axis=0) > .6; hit_ = out_.any(0)      # 밑단은 가운데로 가며 휘므로 칸마다 따로 찾는다
            if hit_.mean() > .4:
                h_ = np.where(hit_, up_[len(up_) - 1 - np.argmax(out_[::-1], 0)], np.nan); x_ = cols_[hit_]; y_ = ndimage.median_filter(h_[hit_], max(5, len(x_) // 6) | 1, mode="nearest"); low = low - np.interp(np.arange(q["w"]), x_, ndimage.gaussian_filter1d(y_, 1.2 / sc, mode="nearest") + .7 / sc).astype(int)
        if not lace:                                      # 밑단은 사진에서 둥글게 휘어 있다. 짧은 쪽도 밑단 재봉선이 옷본의 끝에 오도록 마지막 12cm를 조금 늘린다
            lift = np.clip(q["long"] - np.interp(mx, X, np.where(q["mask"].any(0), ndimage.uniform_filter1d(low.astype(float), max(3, int(2 / sc))), 0)) + .5 / sc, 0, 6 / sc); my = my - lift * np.clip((cy - q["long"] + 12 / sc) / (12 / sc), 0, 1) ** 1.5
        my = np.minimum(my, np.interp(mx, X, np.where(q["mask"].any(0), low, 0)) - max(.5 / sc, 4)) if f in (0, 1) else my
        atlas[:, x0:x0 + Wb] = cv2.remap(q["img"], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if tidy:                                          # 사진 속 옆선 바깥은 깨끗한 천으로 채운다. 되비추면 주머니가 두 개가 된다
            k = np.clip((past + 1.2) / 1.2, 0, 1)[..., None]; atlas[:, x0:x0 + Wb] = (cloth(tidy, xx / PX, yy / PX) * k + atlas[:, x0:x0 + Wb] * (1 - k)).astype(np.uint8)
            if f == 0:                                    # 앞섶이 둥글게 벌어진 재킷: 그 사이로 비치는 뒤판의 안감을 지운다
                part = atlas[:, x0:x0 + Wb]; lum = cv2.cvtColor(part, cv2.COLOR_RGB2LAB)[..., 0].astype(float); bare = (lum - np.median(lum[int(.5 * H):int(.8 * H)]) > 45) & (np.abs(xx - Wb / 2) < 9 * PX) & (yy > (spec["length"] - 9) * PX); bare = cv2.GaussianBlur(ndimage.binary_dilation(ndimage.binary_opening(bare, iterations=3), iterations=8).astype(np.float32), (0, 0), 2)[..., None]; atlas[:, x0:x0 + Wb] = (cloth(tidy, xx / PX, yy / PX) * bare + part * (1 - bare)).astype(np.uint8)
        slot["body", f] = (x0 + Wb / 2, 8); x0 += Wb; xs.append(x0)
        for s, (O, I, _) in enumerate(L if n else ()):
            if n < RS:                                    # 짧은 소매: 네 귀퉁이 사이를 고르게 펴서 옷본에 옮긴다
                yy, xx = np.mgrid[:H, :Ws].astype(float); u = np.clip((yy - 8) / PX / spec["sleeve"], 0, 1); v = np.clip((xx - 8) / PX / np.interp(u, np.linspace(0, 1, len(S)), S), 0, 1); u, v = .02 + .96 * u, .04 + .92 * v; c = q["arm"][s]
                at = [(1 - u) * ((1 - v) * c[0][k] + v * c[3][k]) + u * ((1 - v) * c[1][k] + v * c[2][k]) for k in (0, 1)]
                atlas[:, x0:x0 + Ws] = cv2.remap(q["img"], (q["mid"] + (-1 if s == 0 else 1) * at[0]).astype(np.float32), at[1].astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); slot["sleeve", f, s] = (x0 + 8, 8); x0 += Ws; xs.append(x0); continue
            if tidy:                                      # 셔츠와 재킷: 소매 끝 9cm는 사진을 펴서 쓰고, 그 위는 깨끗한 천으로 채운다
                yy, xx = np.mgrid[:H, :Ws].astype(float); e = spec["sleeve"]; W = lambda t: np.interp(e - t, np.linspace(0, e, len(S)), S); t = e - (yy - 8) / PX; v = np.clip((xx - 8) / PX / W(np.maximum(t, 0)), 0, 1)
                end = cuff_photo(q, s, sc, W, t, v).astype(np.float32); body = cloth(tidy, (xx - 8) / PX, (yy - 8) / PX).astype(np.float32); on = (v > .1) & (v < .9); wide = lambda z: cv2.GaussianBlur(z, (0, 0), 1.3 * PX); near = ((v < 1) & (t > 0) & (t < 15)).astype(np.float32)[..., None]; end *= np.clip(np.median(body[on], 0) / np.maximum(wide(end * near) / np.maximum(wide(near)[..., None], 1e-3), 1), .55, 1.8)      # 사진에 찍힌 그늘을 지워 위쪽 천과 색을 맞춘다
                k = np.clip((t - 7.5) / 1.5, 0, 1)[..., None] if not cuff_photo.laid else np.ones_like(t)[..., None]; atlas[:, x0:x0 + Ws] = np.clip(body * k + end * (1 - k), 0, 255).astype(np.uint8); slot["sleeve", f, s] = (x0 + 8, 8); x0 += Ws; xs.append(x0); continue
            y1 = np.flatnonzero(O > .8 * O.max()).max() - 3; ya = np.flatnonzero(O * sc >= .97 * min(spec["shoulder"] / 2, O.max() * sc)).min(); yy, xx = np.mgrid[:H, :Ws].astype(float); g0 = np.flatnonzero(~np.isnan(I)); snug = len(g0) and ya > g0[0]
            if snug: ya = np.flatnonzero(O >= .72 * O.max()).min()   # 늘려 입는 옷은 사진 속 어깨가 옷본보다 좁다. 어깨 끝을 사진에서 찾고 소매 폭도 옷본에 맞춰 늘린다
            my = np.clip(ya + (yy - 8) / PX / spec["sleeve"] * (y1 - ya), 0, y1); Y = np.arange(q["h"])
            if q.get("guess"):                            # 어깨 끝에서는 사진에 보이는 소매가 거의 없다. 폭이 6cm가 되는 곳부터 쓰고, 그 위는 거울처럼 되비춘다
                wide = np.flatnonzero((O - I) * sc > 6); y6 = int(wide[wide > ya].min()) if (wide > ya).any() else ya; my = np.where(my < y6, np.minimum(2 * y6 - my, y1), my)
            o = np.interp(my, Y, O) - 5; lim = np.maximum(o - np.interp(my, Y, I) - 4, 8)
            d = o - fold(np.maximum(xx - 8, 0) / PX / sc * (np.minimum(1, lim * sc / np.interp((yy - 8) / PX, np.linspace(0, spec["sleeve"], len(S)), S)) if snug else 1), lim); mx = q["mid"] + (-d if s == 0 else d)
            atlas[:, x0:x0 + Ws] = cv2.remap(q["img"], mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if q.get("guess") and plain:                  # 소매 끝 7cm는 단추와 커프스가 있으므로 사진 그대로 둔다
                bounce = lambda v, a, b: a + np.abs((v + (b - a)) % (2 * (b - a)) - (b - a)); c = plain["sc"]
                bx = plain["q"]["mid"] + (1 if s else -1) * bounce(np.maximum(xx - 8, 0) / PX / c, *plain["x"]); by = bounce((yy - 8) / PX / c, *plain["y"]); body = cv2.remap(plain["q"]["img"], bx.astype(np.float32), by.astype(np.float32), cv2.INTER_CUBIC)
                k = np.clip((spec["sleeve"] - 7 - (yy - 8) / PX) / .6, 0, 1)[..., None]; atlas[:, x0:x0 + Ws] = (body * k + atlas[:, x0:x0 + Ws] * (1 - k)).astype(np.uint8)
            slot["sleeve", f, s] = (x0 + 8, 8); x0 += Ws; xs.append(x0)
    slot["xs"] = xs
    if lace:                                              # 소매는 레이스 무늬로 따로 채우므로, 몸판의 그림자만 지운다
        for i, (a, b) in enumerate(zip(xs, xs[1:])):
            if i not in (0, 3): atlas[:, a:b] = np.median(atlas[int(.2 * H):int(.7 * H), xs[0]:xs[1]], (0, 1))
    return unshade(atlas, xs), slot


def relief(path, width_cm):
    """가까이 찍은 원단 사진 -> 이어 붙일 수 있는 요철 그림(normal map)과 한 장의 실제 크기(cm)."""
    g = cv2.cvtColor(np.asarray(Image.open(path).convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32); h, w = g.shape; k = width_cm / w
    g -= cv2.GaussianBlur(g, (0, 0), .35 / k); g = cv2.GaussianBlur(g, (0, 0), 1.2); g /= g.std() + 1e-6      # 조명 차이는 빼고 실 굵기만 남긴다
    m = h // 5, w // 5; t = np.linspace(0, 1, m[0], dtype=np.float32)[:, None]; g[:m[0]] = g[:m[0]] * np.sqrt(t) + g[-m[0]:] * np.sqrt(1 - t); g = g[:-m[0]]
    t = np.linspace(0, 1, m[1], dtype=np.float32)[None]; g[:, :m[1]] = g[:, :m[1]] * np.sqrt(t) + g[:, -m[1]:] * np.sqrt(1 - t); g = g[:, :-m[1]]; size = g.shape[1] * k, g.shape[0] * k
    g = cv2.resize(np.clip(g, -3, 3), (512, 512), interpolation=cv2.INTER_AREA); dx = np.roll(g, -1, 1) - np.roll(g, 1, 1); dy = np.roll(g, -1, 0) - np.roll(g, 1, 0)
    n = np.dstack([-dx, dy, np.full_like(g, 1.6)]); n /= np.linalg.norm(n, axis=2, keepdims=True); return np.uint8(n * 127.5 + 127.5), size


# ---------- 봉제 ----------
def plain(atlas):
    """무늬 없는 옷인가. 색이 여러 가지이거나 줄무늬처럼 밝기가 자주 바뀌면 아니다"""
    H, W = atlas.shape[:2]; q = cv2.resize(atlas, (W // 16, H // 16), interpolation=cv2.INTER_AREA)[int(.12 * H / 16):int(.88 * H / 16)]; q = cv2.cvtColor(q.astype(np.float32) / 255, cv2.COLOR_RGB2LAB); c = q[..., 1:].reshape(-1, 2)
    return np.percentile(np.linalg.norm(c - np.median(c, 0), axis=1), 90) < 8 and np.mean(np.abs(np.diff(q[..., 0], axis=0)) > 12) < .06 and np.mean(np.abs(np.diff(q[..., 0], axis=1)) > 12) < .06


def unshade(atlas, xs):
    """상품 사진에 찍힌 그림자를 지운다. 그림자는 넓고 흐릿하고 로고·단추·봉제선은 좁고 또렷하므로, 크게 흐린 밝기로 나누면 그림자만 빠진다. xs: 앞판·소매·뒤판 조각의 경계"""
    if not plain(atlas): return atlas
    f = np.log(atlas.astype(np.float32) + 6); H, W = atlas.shape[:2]; ref = np.median(f[int(.1 * H):int(.9 * H)], axis=(0, 1)); out = f.copy(); y = np.arange(H) / H
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        L = f[:, a:b].mean(2)
        def low(s, w): g = lambda z: cv2.GaussianBlur(z, (0, 0), s, borderType=cv2.BORDER_REFLECT_101); return g(L * w) / np.maximum(g(w), 1e-3)
        one = np.ones_like(L); w = 1 - cv2.dilate((np.abs(L - low(W * .022, one)) > .6).astype(np.float32), np.ones((7, 7)))      # 밝은 글자 로고는 그림자로 세지 않는다
        fine, wide = low(W * .0045, w), low(W * .022, w); top = np.clip((.38 - y) / .05, 0, 1)[:, None] if i in (0, (len(xs) - 1) // 2) else np.zeros((H, 1)); l = fine * (1 - top) + wide * top      # 가슴 위쪽은 옷깃과 로고가 있어 넓은 그림자만 지운다
        r = f[:, a:b] - l[..., None]; out[:, a:b] = ref + r - np.median(r, axis=(0, 1))
    return np.clip(np.exp(out) - 6, 0, 255).astype(np.uint8)


def assemble(spec, views, lace=False, need=None):
    """need: 어깨에서 내려온 거리(cm)마다 몸이 필요로 하는 폭. 주면 그보다 좁은 줄을 몸에 닿을 만큼 옆으로 늘린다. 어깨선은 그대로 두고 무늬는 함께 늘어난다"""
    q = views[0]; sc = spec["length"] / q["long"]; flat_, info = pattern(spec, q); P = [g.copy() for g in flat_]
    wide = np.ones(RA + RB + 1)
    if need:
        k = np.array([need(g[0, 1]) / g[-1, 0] for g in P[0][RA + 1:]]); k = ndimage.uniform_filter1d(np.maximum(k, 1), 5); wide = np.r_[1 + (k[0] - 1) * (np.arange(RA + 1) / RA) ** 2, k]
        for g in P: g[..., 0] *= wide[:, None]
    hole = np.linalg.norm(np.diff(P[0][: RA + 1, -1], axis=0), axis=1).sum()
    s_, W, cuff = sleeve(spec, hole, q, sc); atlas, slot = bake(views, spec, W, lace); xs = slot.pop("xs"); AH, AW = atlas.shape[:2]
    V2, UV, F, E, real = [], [], [], {}, []                # 화면용 점은 판마다 따로, 물리용 점은 봉제선에서 공유
    phys = []; pid = {}
    def node(key):
        if key not in pid: pid[key] = len(pid)
        return pid[key]
    def put(grid, uv, keys, flip, wide=0):
        b = len(phys); R, C = grid.shape[:2]; V2.append(grid.reshape(-1, 2)); UV.append(uv.reshape(-1, 2)); real.append((grid if wide else grid[..., ::-1]).reshape(-1, 2)); phys.extend(node(k) for k in keys); I = np.arange(R * C).reshape(R, C) + b
        A, B, C_, D = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(); f = np.r_[np.c_[A, C_, B], np.c_[B, C_, D]]; F.append(f[:, ::-1] if flip else f)
        g2 = grid.reshape(-1, 2)
        for a, c, kind in ((I[:-1], I[1:], 0), (I[:, :-1], I[:, 1:], 0), (I[:-1, :-1], I[1:, 1:], 1), (I[:-1, 1:], I[1:, :-1], 1), (I[:-2], I[2:], 2), (I[:, :-2], I[:, 2:], 2), *([] if wide else [(I[:-3], I[3:], 4), (I[:-5], I[5:], 4)]), *[(I[:-m], I[m:], 3) for m in (4, 12)], *[(I[wide:, :-m], I[wide:, m:], 3) for m in (4, 12) if m < C]):   # 3 = 멀리 떨어진 두 점. 옷본 거리보다 멀어지지만 않게 해 적은 반복으로 치수를 맞춘다
            a, c = a.ravel(), c.ravel(); d = np.linalg.norm(g2[a - b] - g2[c - b], axis=1)
            for i, j, l in zip(a, c, d):
                m, n = phys[i], phys[j]
                if m != n: E.setdefault((min(m, n), max(m, n)), []).append((l, kind))
    n0 = NC // 2 - info["nn"]; n1 = NC // 2 + info["nn"]
    def bk(f, r, c):                                      # 어깨선(목 바깥)과 옆선에서 앞뒤가 만난다
        edge = c in (0, NC) and r > RA; sh = r == 0 and (c <= n0 or c >= n1); pit = c in (0, NC) and r == RA
        return ("s", r, c) if edge or sh or pit else ("b", f, r, c)
    mid, slit = NC // 2, bool(spec.get("open"))
    for f in (0, 1):
        ox, oy = slot["body", f]; g, g0 = P[f], flat_[f]; sx = 1 if f == 0 else -1   # 앞 사진 오른쪽 = 착용자 왼쪽(+x)
        uv = np.stack([(ox + sx * g0[..., 0] * PX) / AW, (oy + g[..., 1] * PX) / AH], -1)
        for c0, c1 in ((0, mid), (mid, NC)) if slit and f == 0 else ((0, NC),):      # 여는 옷은 앞판이 두 장이다. 가운데 줄의 점을 따로 두어 이어지지 않게 한다. 3은 왼쪽 앞판의 앞섶
            put(g[:, c0:c1 + 1], uv[:, c0:c1 + 1], [("b", 3, r, c) if slit and f == 0 and c0 == c == mid else bk(f, r, c) for r in range(RA + RB + 1) for c in range(c0, c1 + 1)], f == 1, RA)
    rs = rows_of(spec)
    for side, c in ((0, 0), (1, NC)) if rs else ():       # side 0 = -x 팔
        for f in (0, 1):
            t = np.linspace(0, 1, RA + 1); g = np.stack([np.repeat(s_[:, None], RA + 1, 1), W[:, None] * t[None]], -1); ps = side if f == 0 else 1 - side; ox, oy = slot["sleeve", f, ps]
            keys = [bk(f, k, c) if r == 0 else ("a", side, r, k if f == 0 else (2 * RA - k) % (2 * RA)) for r in range(rs + 1) for k in range(RA + 1)]
            put(g, np.stack([(ox + g[..., 1] * PX) / AW, (oy + g[..., 0] * PX) / AH], -1), keys, (side == 1) ^ (f == 1))
    keys = np.array([np.mean([l for l, _ in v]) * CM for v in E.values()]); kind = np.array([min(k for _, k in v) for v in E.values()])
    rib = np.zeros(len(pid), bool)
    for k, i in pid.items(): rib[i] = (k[0] in "bs" and P[0][k[-2], 0, 1] > spec["length"] - 6) or (k[0] == "a" and rs == RS and s_[k[2]] > spec["sleeve"] - 6)
    return dict(wide=float(wide[RA + 1]), rs=rs, slit=slit, xs=xs, real=np.vstack(real), rib=rib, phys=np.array(phys), pat=np.vstack(V2), uv=np.vstack(UV), f=np.vstack(F), e=np.array(list(E)), rest=keys, kind=kind, pid=pid, bk=bk, P=P, info=info, W=W, s=s_, cuff=cuff, hole=hole, atlas=atlas)


# ---------- 착장 ----------
try:                                                      # numba가 있으면 같은 계산을 기계어로 바꿔 빠르게 한다. 없으면 numpy로 계산한다
    from numba import njit
except ImportError:
    njit = None


def _springs(x, a, b, l, ks, kc, wa, wb, m):
    """점 사이 길이를 옷본 길이로 되돌리기를 m번. 묶음 순서대로 하나씩 풀어 numpy 계산과 결과가 같다."""
    for _ in range(m):
        for i in range(len(a)):
            p, q = a[i], b[i]; dx, dy, dz = x[q, 0] - x[p, 0], x[q, 1] - x[p, 1], x[q, 2] - x[p, 2]; d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
            s = (d - l[i]) / d * (ks[i] if d > l[i] else kc[i]); u, v = s * wa[i], s * wb[i]
            x[p, 0] += dx * u; x[p, 1] += dy * u; x[p, 2] += dz * u; x[q, 0] -= dx * v; x[q, 1] -= dy * v; x[q, 2] -= dz * v


springs = njit(cache=True)(_springs) if njit else None
WORKERS = -1                                              # 몸 표면 찾기에 쓸 CPU 코어 수(-1이면 전부)


def pack(G, pin=None):
    """묶음들을 한 줄로 이어 붙인다. 고정점(pin)은 움직이지 않고 상대 점이 그만큼 더 움직인다."""
    a, b, l, ks, kc = (np.concatenate([np.asarray(g[k]) for g in G]) for k in range(5)); f = np.ones(int(max(a.max(), b.max())) + 1) if pin is None else (~pin).astype(float); t = np.maximum(f[a] + f[b], 1)
    return a.astype(np.int64), b.astype(np.int64), l.astype(float), ks.astype(float), kc.astype(float), f[a] / t, f[b] / t


def colors(e, n):
    """점을 공유하지 않는 묶음으로 나눠, 묶음 안은 한꺼번에 계산해도 순서대로 푼 것과 같게 한다."""
    seen = [0] * n; c = np.zeros(len(e), int)
    for i, (a, b) in enumerate(e.tolist()):
        m = seen[a] | seen[b]; k = 0
        while m >> k & 1: k += 1
        c[i] = k; seen[a] |= 1 << k; seen[b] |= 1 << k
    return [np.flatnonzero(c == k) for k in range(c.max() + 1)]


def start(A, bv, head, girth):
    """옷본을 몸 앞뒤에 세우고 소매는 팔에 끼운 상태에서 시작한다."""
    x = np.zeros((len(A["pid"]), 3)); P = A["P"]; tor = bv[(np.abs(bv[:, 0]) < .13) & (bv[:, 1] > head["spine05"][1]) & (bv[:, 1] < head["neck01"][1] - .06)]
    zc = (tor[:, 2].min() + tor[:, 2].max()) / 2; D = np.ptp(tor[:, 2]) / 2 + .015; near = bv[(np.abs(np.abs(bv[:, 0]) - A["info"]["nw"] * CM) < .012) & (bv[:, 1] > head["clavicle.L"][1])]; top = np.median(near[:, 1]) + .02 if len(near) else head["neck01"][1]
    top = max(np.max(bv[(np.abs(np.abs(bv[:, 0]) - A["info"]["nw"] * CM) < .012) & (bv[:, 1] < head["neck02"][1]), 1]) + .012, head["neck01"][1] - .02)
    zt = head["neck01"][2]; L = A["P"][0][-1, 0, 1] * CM; low = top - L; need = abs(A["P"][0][-1, 0, 0]) * 2; lo_y = low   # 밑단이 엉덩이보다 좁으면 들어가는 높이까지만 내려온다
    ys = np.arange(head["spine03"][1], low, -.01); wide = [y for y in ys if girth(y) > need * (1 + RIB)]
    if len(wide): lo_y = max(low, wide[0] + .01)
    lo_y = low if A["slit"] else lo_y; squeeze = (top - lo_y - A["info"]["pit"] * CM) / (L - A["info"]["pit"] * CM);      # 앞이 열린 옷은 밑단이 좁아도 끝까지 내려온다
    A["rib_by"] = float(np.clip((max(girth(y) for y in np.arange(lo_y, lo_y + .06, .01)) + 2) / need, 1, 1 + RIB)); row = {i: k[-2] for k, i in A["pid"].items() if k[0] in "bs" and A["rib"][i]}
    if A["slit"] or A["wide"] > 1: A["rib_by"] = 1.      # 몸에 맞게 늘려 둔 옷은 밑단을 더 늘리지 않는다
    for j, (a, b) in enumerate(A["e"].tolist()):
        if a in row and b in row: A["rest"][j] *= A["rib_by"] if row[a] == row[b] else 1 + (A["rib_by"] - 1) * .6 * (A["kind"][j] == 1)
    pit = A["info"]["pit"] * CM; rib = L - 6 * CM; squeeze = (top - lo_y - pit - 6 * CM) / (rib - pit)   # 시보리는 접지 않고, 남는 길이는 그 위에서 접힌다
    fy = lambda y: y if y < pit else pit + (min(y, rib) - pit) * squeeze + max(y - rib, 0)
    for key, i in A["pid"].items():
        if key[0] in "bs":
            f = key[1] % 3 if key[0] == "b" else 0; r, c = key[-2:]; p = P[f][r, c] * CM; w = np.abs(P[f][r, -1, 0]) * CM; u = abs(p[0]) / w; k = np.sqrt(max(1 - u ** 4, 0)); down = np.clip(p[1] / .12, 0, 1); z0 = zt * (1 - down) + zc * down
            z = 0 if key[0] == "s" else (1 if f == 0 else -1) * D * k * np.sqrt(down); side = 1 if key[1] == 3 or c > NC // 2 else -1; x[i] = [p[0] * .9 + (side * OPEN * CM * (1 - u) * down if A["slit"] and f == 0 and key[0] == "b" else 0), top - fy(p[1]), z0 + z]
    cuffs = []
    for side, sg, L in ((0, -1, ".R"), (1, 1, ".L")) if A["rs"] else ():
        c = 0 if side == 0 else NC; ring = np.array([x[A["pid"][A["bk"](0, k, c)]] for k in range(RA + 1)]); c0 = ring.mean(0)
        path = np.array([head["upperarm02" + L], head["lowerarm01" + L], head["lowerarm02" + L], head["wrist" + L]]); path = path[np.abs(path[:, 0]) > abs(c0[0]) + .02]; path = np.vstack([c0, path])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; arm = d[-1]; full = A["s"][-1] * CM; reach = full
        ax = path[-1] - path[-2]; ax /= np.linalg.norm(ax)
        for r in range(1, A["rs"] + 1):
            sl = A["s"][r] * CM; s = sl if full <= reach else (sl * (reach - 5 * CM) / (full - 5 * CM) if sl < full - 5 * CM else reach - (full - sl)); o = np.array([np.interp(s, d, path[:, j]) for j in range(3)]) + ax * max(s - arm, 0); s2 = min(s + .02, d[-1]); s1 = max(s2 - .05, 0)
            tan = np.array([np.interp(s2, d, path[:, j]) - np.interp(s1, d, path[:, j]) for j in range(3)]); tan /= np.linalg.norm(tan); up = np.array([-sg * tan[1] * sg * sg, abs(tan[0]), 0]) * [1, 1, 1]; up = np.array([0, 1., 0]) - tan * tan[1]; up /= np.linalg.norm(up); fw = np.array([0, 0, 1.]) - tan * tan[2]; fw -= up * (fw @ up); fw /= np.linalg.norm(fw)
            rad = max(2 * A["W"][r] * CM / (2 * np.pi), .028)
            for k in range(2 * RA):
                key = ("a", side, r, k)
                if key in A["pid"]:
                    a = np.pi * k / RA; x[A["pid"][key]] = o + rad * (np.cos(a) * up + np.sin(a) * fw)
        cuffs.append((np.array([A["pid"][("a", side, A["rs"], k)] for k in range(2 * RA)]), A["rs"] == RS, full - arm))
    return x, cuffs


def dense_surface(v, n, f):
    """몸 표면에 점을 더 촘촘히 놓는다(면 가운데, 모서리 가운데). 어깨처럼 굽은 곳에서 옷이 뜨지 않는다."""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); u = np.unique(f); p = np.vstack([v[u], v[e].mean(1), v[f].mean(1)]); m = np.vstack([n[u], n[e].mean(1), n[f].mean(1)])
    return p, m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


TOL = .05                                                 # 허용 오차(cm)


def groups(A):
    """치수마다 그 길이를 만드는 실(간선)의 번호. 계산 순서대로 늘어놓은 fine 묶음의 번호와 같다."""
    e, kind = A["e"], A["kind"]; order = np.concatenate(colors(e, len(A["pid"]))); near = np.array([kind[i] in (0, 3) for i in order]); inv = {i: k for k, i in A["pid"].items()}
    out = {k: [] for k in ("length", "chest", "sleeve")}; body = lambda k: k[0] in "bs"
    for j, i in enumerate(order):
        if not near[j]: continue
        a, b = inv[e[i, 0]], inv[e[i, 1]]
        if body(a) and body(b):
            if a[-1] == b[-1] and a[-2] != b[-2]: out["length"].append(j)
            elif a[-2] == b[-2] and abs(a[-2] - RA - 1) <= 3: out["chest"].append(j)
        elif a[0] == b[0] == "a" and a[3] == b[3] and a[2] != b[2]: out["sleeve"].append(j)
    return {k: np.array(v) for k, v in out.items()}


def _pierced(x, e, F, lo, hi, start, items, cell, base, dims, count):
    for i in range(len(e)):
        p, q = e[i, 0], e[i, 1]; seen = 0
        g0 = [int((min(x[p, k], x[q, k]) - base[k]) / cell) for k in range(3)]; g1 = [int((max(x[p, k], x[q, k]) - base[k]) / cell) for k in range(3)]
        for a in range(g0[0], g1[0] + 1):
            for b in range(g0[1], g1[1] + 1):
                for c in range(g0[2], g1[2] + 1):
                    g = (a * dims[1] + b) * dims[2] + c
                    for m in range(start[g], start[g + 1]):
                        t = items[m]; u, v, w = F[t, 0], F[t, 1], F[t, 2]
                        if p == u or p == v or p == w or q == u or q == v or q == w: continue
                        # 여러 칸에 걸친 짝은 겹치는 상자의 첫 칸에서 한 번만 센다
                        own = True
                        for k, now in ((0, a), (1, b), (2, c)):
                            l = max(min(x[p, k], x[q, k]), lo[t, k])
                            if l > min(max(x[p, k], x[q, k]), hi[t, k]) or int((l - base[k]) / cell) != now: own = False; break
                        if not own: continue
                        ux, uy, uz = x[v, 0] - x[u, 0], x[v, 1] - x[u, 1], x[v, 2] - x[u, 2]; wx, wy, wz = x[w, 0] - x[u, 0], x[w, 1] - x[u, 1], x[w, 2] - x[u, 2]
                        nx, ny, nz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
                        d0 = (x[p, 0] - x[u, 0]) * nx + (x[p, 1] - x[u, 1]) * ny + (x[p, 2] - x[u, 2]) * nz; d1 = (x[q, 0] - x[u, 0]) * nx + (x[q, 1] - x[u, 1]) * ny + (x[q, 2] - x[u, 2]) * nz
                        if d0 * d1 >= 0: continue
                        r = d0 / (d0 - d1); sx, sy, sz = x[p, 0] + (x[q, 0] - x[p, 0]) * r, x[p, 1] + (x[q, 1] - x[p, 1]) * r, x[p, 2] + (x[q, 2] - x[p, 2]) * r; plus = minus = True
                        for m0, m1 in ((u, v), (v, w), (w, u)):
                            ex, ey, ez = x[m1, 0] - x[m0, 0], x[m1, 1] - x[m0, 1], x[m1, 2] - x[m0, 2]; fx, fy, fz = sx - x[m0, 0], sy - x[m0, 1], sz - x[m0, 2]
                            z = (ey * fz - ez * fy) * nx + (ez * fx - ex * fz) * ny + (ex * fy - ey * fx) * nz; plus &= z >= 0; minus &= z <= 0
                        if plus or minus: seen += 1
        count[i] = seen


def _boxes(lo, hi, base, cell, dims, start, items):
    """삼각형이 걸친 칸마다 번호를 적는다"""
    for step in range(2):
        at = start.copy()
        for t in range(len(lo)):
            for a in range(int((lo[t, 0] - base[0]) / cell), int((hi[t, 0] - base[0]) / cell) + 1):
                for b in range(int((lo[t, 1] - base[1]) / cell), int((hi[t, 1] - base[1]) / cell) + 1):
                    for c in range(int((lo[t, 2] - base[2]) / cell), int((hi[t, 2] - base[2]) / cell) + 1):
                        g = (a * dims[1] + b) * dims[2] + c
                        if step: items[at[g]] = t; at[g] += 1
                        else: start[g + 1] += 1
        if not step:
            for g in range(1, len(start)): start[g] += start[g - 1]
            if start[-1] > len(items): return start[-1]
    return start[-1]


if njit: _pierced, _boxes = njit(cache=True)(_pierced), njit(cache=True)(_boxes)


def pierced(x, e, F, cell=.02):
    """천끼리 뚫고 지나간 곳: 실(e)마다 자기와 이어지지 않은 삼각형(F)을 몇 개 지나가는지 센다. 공간을 2cm 칸으로 나눠 가까운 것만 본다"""
    base = x.min(0) - 1e-6; dims = ((x.max(0) - base) / cell).astype(np.int64) + 2; T_ = x[F]; lo, hi = T_.min(1), T_.max(1); items = np.zeros(len(F) * 12, np.int64)
    while True:
        start = np.zeros(int(np.prod(dims)) + 1, np.int64); need = _boxes(lo, hi, base, cell, dims, start, items)
        if need <= len(items): break
        items = np.zeros(int(need) + 1, np.int64)
    count = np.zeros(len(e), np.int64); _pierced(x, e, F, lo, hi, start, items, cell, base, dims, count); return count


def untie(x, e, F, link, heat, zone):
    """소매와 옆구리처럼 천끼리 뚫은 곳을 푼다: 뚫은 곳 둘레의 두 줄만 이웃의 가운데로 조금씩 옮겨 편다. 길이와 몸에 닿는 것은 부르는 쪽에서 되돌린다
    zone: 겨드랑이 둘레의 점. 손목에 쌓인 긴 소매까지 펴면 소매 끝이 가늘게 오그라든다"""
    c = pierced(x, e, F) * zone[e].any(1); h = np.zeros(len(x)); h[e[c > 0].ravel()] = 1
    for _ in range(2): h = np.maximum(h, link @ h > 0)
    h *= zone
    heat[:] = np.maximum(heat * .85, h) * (heat * .85 + h > .05)
    for _ in range(3): x += (heat * .5)[:, None] * (link @ x - x)
    return int(c.sum())


def drape(A, bv, bn, x, cuffs, spec=None, steps=170, sweeps=12):
    e, rest, kind = A["e"], A["rest"], A["kind"]; bend = np.where(A["rib"][e].all(1), .8, .3); n = len(x); tree = cKDTree(bv); C = colors(e, n)
    pick = lambda c, w: np.choose(kind[c], [np.full(len(c), w[0]), np.full(len(c), w[1]), np.minimum(bend[c], 1) * w[2], np.full(len(c), w[3]), np.full(len(c), w[4])])      # 늘어남 / 눌림을 되돌리는 세기: 실선, 대각선, 굽힘
    G = [(e[c, 0], e[c, 1], rest[c], pick(c, (1., .5, 1, .8, 0)), pick(c, (.35, .1, 1, 0, .22))) for c in C]; fine = [(e[c, 0], e[c, 1], rest[c], pick(c, (1., .05, 0, 1, 0)), pick(c, (.3, .02, .03, 0, .05))) for c in C]
    v = np.zeros_like(x); h = 1 / 60; hold = [(i, x[i].copy()) for i, far, _ in cuffs if far]
    fast = {id(q): pack(q) for q in (G, fine)} if springs else None
    def solve(m, G=G):
        if fast: return springs(x, *fast[id(G)], m)
        for _ in range(m):
            for a, b, l, ks, kc in G:
                d = x[b] - x[a]; q = np.sqrt((d * d).sum(1)) + 1e-9; s = (q - l) / q * .5; d *= (s * np.where(s > 0, ks, kc))[:, None]; x[a] += d; x[b] -= d
    last = [None]
    NRM = lambda c: bn[last[0][c]]
    def hit(gap=.004):
        d, i = tree.query(x, workers=WORKERS); last[0] = i; w = x - bv[i]; g = (w * bn[i]).sum(1); k = (g < gap) & (d < .09) & (d * d - g * g < .025 ** 2);          # 몸 표면 바로 위아래에 있을 때만(손목 끝처럼 표면이 끊긴 곳에서 걸리지 않게)
        x[k] += bn[i[k]] * (gap - g[k])[:, None]; return k
    strap = np.array([i for k, i in A["pid"].items() if k[0] == "s" and k[1] == 0]) if not A["rs"] else np.array([], int); rest_x = x[strap, 0].copy()      # 민소매의 어깨선. 소매가 잡아 주지 않아 한쪽으로 흘러내리므로, 처음 놓은 자리에서 옆으로 미끄러지지 않게 한다
    for t in range(steps):
        p = x.copy(); v[:, 1] -= 9.8 * h * .2; v *= .93 if t < steps * .7 else .8; x += v * h; k = np.zeros(n, bool)
        for _ in range(3):
            solve(sweeps // 3)
            for i, to in hold: x[i] += to.mean(0) - x[i].mean(0)
            if len(strap): x[strap, 0] = rest_x
            c = hit(); x[c] -= .5 * (x[c] - p[c] - ((x[c] - p[c]) * NRM(c)).sum(1)[:, None] * NRM(c)); k |= c
        v = (x - p) / h; v[k] *= .55; sp = np.linalg.norm(v, axis=1); v *= np.minimum(1, 1.5 / np.maximum(sp, 1e-9))[:, None]
    # 마무리: 잰 치수와 실측의 차이를 그 부위 실 길이에 되먹여, 0.05cm 안으로 맞을 때까지
    span = {k: v for k, v in groups(A).items() if len(v)} if spec else {}; best = (9, x.copy()); r0 = fast[id(fine)] if fast else None
    F = A["phys"][A["f"]]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; wire = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); heat = np.zeros(n); tied = 1; zone = np.zeros(n, bool)
    for k, i in A["pid"].items(): zone[i] = k[2] <= (14 if A["rs"] == RS else A["rs"] - 2) if k[0] == "a" else 3 <= k[-2] <= RA + 8 and min(k[-1], NC - k[-1]) <= 10
    keep = np.concatenate(list(span.values())) if span else []
    link = coo_matrix((np.ones(2 * len(wire)), (np.r_[wire[:, 0], wire[:, 1]], np.r_[wire[:, 1], wire[:, 0]])), shape=(n, n)).tocsr(); link = diags(1 / np.maximum(np.asarray(link.sum(1)).ravel(), 1)) @ link
    for t in range(420):
        if tied and t < 200 or t % 10 == 9:
            tied = untie(x, wire, F, link, heat, zone)
            if fast: near = (heat[r0[0]] > .3) | (heat[r0[1]] > .3); near[keep] = False; r0[4][near] = 0      # 푼 자리의 실은 줄어든 채로 둔다. 다시 펴면 또 뚫는다
        solve(12, fine); hit()
        if spec and t % 10 == 9 and t >= 19:
            got = measure(A, x); bad = max(abs(got[k] - spec[k]) for k in span)
            bad += .05 * ((pierced(x, wire, F) * zone[wire].any(1)).sum() > 10)      # 뚫린 곳이 남은 모양은 뒤로 미룬다
            if bad < best[0] - .005: best = (bad, x.copy())
            if bad < TOL: break
            if fast:
                for k, m in span.items(): r0[2][m] *= np.clip(spec[k] / got[k], .985, 1.015) ** .7
        elif not spec and t >= 59: break
    if spec and best[0] < 9: x[:] = best[1]
    if A["rs"] < RS: trim(A, x, lambda: (solve(2, fine), hit()))
    return x


def trim(A, x, settle):
    """짧은 소매의 끝과 민소매의 소매 구멍을 고르게 다듬는다. 앞뒤 판이 만나는 접힌 줄에서 천 끝이 뾰족하게 접히므로, 둘레를 따라 이웃한 점의 가운데로 옮긴다"""
    pid, bk = A["pid"], A["bk"]; loops = []
    for side, c in ((0, 0), (1, NC)):
        for row in range(3):
            if A["rs"]: loops.append([pid["a", side, A["rs"] - row, k] for k in range(2 * RA)])
            else: q = [bk(0, k, abs(c - row)) for k in range(RA + 1)] + [bk(1, k, abs(c - row)) for k in range(RA, -1, -1)]; loops.append([pid[k] for k in dict.fromkeys(q)])
    for t in range(12):
        for l in loops: p = x[l]; x[l] = .5 * p + .25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0))
        if t % 4 == 3: settle()
    for l in loops: p = x[l]; x[l] = .5 * p + .25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0))


# ---------- 전체 ----------
def out_sign(v, n):
    k = v[:, 1] > np.percentile(v[:, 1], 80); return 1 if ((v[k] - v[k].mean(0)) * n[k])[:, [0, 2]].sum() > 0 else -1


KO = dict(length="총장", shoulder="어깨", chest="가슴", sleeve="소매", hem="밑단")


def measure(A, x):
    """완성된 3D에서 실측 부위를 다시 잰다(cm)."""
    i = A["pid"]; bk = A["bk"]; ln = lambda k: np.linalg.norm(np.diff(x[[i[q] for q in k]], axis=0), axis=1).sum() / CM; n1 = NC // 2 + A["info"]["nn"]; R = RA + RB; m = NC // 2; flat = lambda r: abs(A["P"][0][r, -1, 0] - A["P"][0][r, 0, 0]) / np.linalg.norm(np.diff(A["P"][0][r], axis=0), axis=1).sum(); front = lambda r: flat(r) * (ln([bk(0, r, c) for c in range(m + 1)]) + ln([("b", 3, r, m)] + [bk(0, r, c) for c in range(m + 1, NC + 1)])) if A["slit"] else flat(r) * ln([bk(0, r, c) for c in range(NC + 1)]); ring = lambda r: (front(r) + ln([bk(1, r, c) for c in range(NC + 1)])) / 2
    arm = [ln([bk(0, 0, c)] + [("a", s, r, 0) for r in range(1, A["rs"] + 1)]) for s, c in ((0, 0), (1, NC))]
    return dict(length=ln([bk(1, r, n1) for r in range(R + 1)]), chest=ring(RA + 1), hem=ring(R), **(dict(sleeve=float(np.mean(arm))) if A["rs"] else {}))


def flat_shoulder(A):
    return abs(A["P"][0][0, -1, 0]) * 2


def process(image, spec, base, out, stretch=0, fabric=None, fabric_cm=8., lace=False):
    """상품 사진 + 실측(cm) + 바지까지 입은 아바타 GLB -> 상의를 덧입힌 GLB"""
    t0 = time.perf_counter(); g = GLB(base); b = g.prim("Anny_Body"); at = b["attributes"]; bv = g.get(at["POSITION"]).astype(float); bf = g.get(b["indices"]).reshape(-1, 3).astype(int); bn = normals(bv, bf, bv, bf).astype(float)
    J, W = g.get(at["JOINTS_0"]), g.get(at["WEIGHTS_0"]).astype(float); sk = g.j["skins"][0]; names = [g.j["nodes"][i]["name"] for i in sk["joints"]]; head = dict(zip(names, -g.get(sk["inverseBindMatrices"]).reshape(-1, 4, 4)[:, 3, :3].astype(float)))
    pp = g.prim("pants_clean"); pv = g.get(pp["attributes"]["POSITION"]).astype(float); pf = g.get(pp["indices"]).reshape(-1, 3).astype(int); pn = normals(pv, pf, *weld(pv, pf)).astype(float); pn *= out_sign(pv, pn)
    # 몸과 비교 (팔 제외 몸통 가슴둘레의 절반)
    arm = np.array([any(t in n for t in ("shoulder", "arm", "wrist", "finger", "metacarpal")) for n in names]); trunk = (W * arm[J]).sum(1) < .35; tf = bf[trunk[bf].all(1)]
    body = max(flat(cut(bv, tf, y)) for y in np.linspace(head["spine01"][1] - .06, head["spine01"][1] + .02, 6))
    aw = (W * np.array([any(t in n for t in ("shoulder", "arm", "wrist", "finger", "metacarpal")) for n in names])[J]).sum(1) < .35; tb = bf[aw[bf].all(1)]
    girth = lambda y: flat(np.vstack([cut(bv, tb, y), cut(pv, pf, y)]))
    views = photo_views(image, spec); q = views[0]
    if (spec.get("open") or spec.get("collar")) and rows_of(spec) and not lace and (v := opening(q, views, spec)): spec = dict(spec, vneck=v)
    nw = pattern(spec, q)[1]["nw"] * CM; top = np.max(bv[(np.abs(np.abs(bv[:, 0]) - nw) < .012) & (bv[:, 1] < head["neck02"][1]), 1])
    # 가슴이 몸보다 작은 옷은 입으면 몸 둘레까지 늘어난다. 안 늘리면 어깨가 한쪽으로 끌려 내려간다
    A = assemble(spec, views, lace, (lambda d: max(flat(cut(bv, tb, top - d * CM)), body if d < 32 else 0) / 2 + .4) if spec["chest"] < body else None); goal = dict(spec, chest=spec["chest"] * A["wide"])
    x, cuffs = start(A, bv, head, girth); hand = (W * np.array([any(t in n for t in ("wrist", "finger", "metacarpal")) for n in names])[J]).sum(1) > .5; see = ~(aw & (bv[:, 1] < pv[:, 1].max() - .004)) & ~hand
    if not A["rs"] and A["wide"] > 1: see &= (W * np.array([any(t in n for t in ("lowerarm", "upperarm")) for n in names])[J]).sum(1) < .5      # 민소매는 팔에 닿을 일이 없다. 팔을 두면 붙는 옷의 옆선이 팔 바깥에 걸려 한쪽으로 끌려간다
    x = drape(A, *map(np.vstack, zip(dense_surface(bv, bn, bf[see[bf].all(1)]), dense_surface(pv, pn, pf))), x, cuffs, goal)   # 바지에 가려진 몸은 빼서 상의가 바지 안으로 들어가지 않게
    if DEBUG is not None: DEBUG.update(A=A, x=x)
    got = measure(A, x); err = {k: round(float(got[k] - goal[k]), 2) for k in got if k != "hem"}; notes = ["목둘레·소매통·어깨 기울기는 치수표에 없어 추정"]
    fit = dict(chest=(round(2 * spec["chest"], 1), round(2 * body, 1)))
    if 2 * spec["chest"] * (1 + stretch / 100) < 2 * body - .5: notes.append(f"안 맞음: 가슴 {2 * (spec['chest'] - body):.1f}cm")
    if cuffs and cuffs[0][2] > .03: notes.append(f"소매가 손목보다 {cuffs[0][2] / CM:.0f}cm 길게 내려옴")
    if got["hem"] > spec["hem"] + .5: notes.append(f"밑단 시보리 둘레 {spec['hem'] * 2:g}cm가 바지 위에서 {got['hem'] * 2:.0f}cm로 늘어남")
    v = x[A["phys"]]; f = A["f"]; wv, wf = x, A["phys"][f]
    dense = np.zeros((len(bv), len(names))); np.add.at(dense, (np.arange(len(bv))[:, None], J), W); d, i = cKDTree(bv).query(x, k=4); k = 1 / (d + 1e-3); k /= k.sum(1, keepdims=True); pw = np.einsum("nk,nkj->nj", k, dense[i])
    e = A["e"][A["kind"] == 0]; M = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(x),) * 2).tocsr(); M = diags(1 / np.asarray(M.sum(1)).ravel()) @ M
    for _ in range(30): pw = .4 * pw + .6 * (M @ pw)
    pw_ = pw; pw = pw[A["phys"]]; ti = np.argsort(-pw, 1)[:, :4]; tw = np.take_along_axis(pw, ti, 1); tw /= tw.sum(1, keepdims=True)
    nv = normals(v, f, wv, wf); uvs, real = A["uv"], A["real"]
    buf = io.BytesIO(); Image.fromarray(lace_atlas(A["atlas"], A["xs"], views, spec)).save(buf, "WEBP", quality=90) if lace else Image.fromarray(A["atlas"]).save(buf, "JPEG", quality=92); g.bin += b"\0" * (-len(g.bin) % 4); g.j["bufferViews"].append(dict(buffer=0, byteOffset=len(g.bin), byteLength=len(buf.getvalue()))); g.bin += buf.getvalue()
    g.j["images"].append(dict(bufferView=len(g.j["bufferViews"]) - 1, mimeType="image/webp" if lace else "image/jpeg")); g.j["textures"].append(dict(extensions=dict(EXT_texture_webp=dict(source=len(g.j["images"]) - 1))) if lace else dict(source=len(g.j["images"]) - 1)); g.j["materials"].append(dict(name="top_open" if A["slit"] else "top_bare" if not A["rs"] else "top_short" if A["rs"] < RS else "top_shirt" if spec.get("collar") else "top_mat", doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(g.j["textures"]) - 1), metallicFactor=0, roughnessFactor=.95)))
    if lace:                                              # 구멍은 그리지 않는다. 겹치는 순서와 상관없이 뒤의 팔이 보인다
        g.j["materials"][-1].update(alphaMode="MASK", alphaCutoff=.5); g.j["extensionsUsed"] = sorted({*g.j.get("extensionsUsed", []), "EXT_texture_webp"}); g.j["extensionsRequired"] = sorted({*g.j.get("extensionsRequired", []), "EXT_texture_webp"})
    P = dict(POSITION=g.add(v.astype(np.float32), "VEC3"), NORMAL=g.add(nv, "VEC3"), TEXCOORD_0=g.add(uvs.astype(np.float32), "VEC2"), JOINTS_0=g.add(ti.astype(np.uint16), "VEC4"), WEIGHTS_0=g.add(tw.astype(np.float32), "VEC4"))
    if fabric:
        nm, (tw_, th_) = relief(fabric, fabric_cm); buf = io.BytesIO(); Image.fromarray(nm).save(buf, "JPEG", quality=90); g.bin += b"\0" * (-len(g.bin) % 4); g.j["bufferViews"].append(dict(buffer=0, byteOffset=len(g.bin), byteLength=len(buf.getvalue()))); g.bin += buf.getvalue()
        g.j["images"].append(dict(bufferView=len(g.j["bufferViews"]) - 1, mimeType="image/jpeg")); g.j.setdefault("samplers", []).append(dict(wrapS=10497, wrapT=10497, magFilter=9729, minFilter=9987)); g.j["textures"].append(dict(source=len(g.j["images"]) - 1, sampler=len(g.j["samplers"]) - 1))
        g.j["materials"][-1]["normalTexture"] = dict(index=len(g.j["textures"]) - 1, texCoord=1, scale=1.0); P["TEXCOORD_1"] = g.add((real / [tw_, th_]).astype(np.float32), "VEC2")
    g.j["meshes"].append(dict(name="top_clean", primitives=[dict(attributes=P, indices=g.add(f.astype(np.uint32).ravel(), "SCALAR", 34963), material=len(g.j["materials"]) - 1)])); ref = next(i for i, n in enumerate(g.j["nodes"]) if n.get("name") == "pants_clean"); g.j["nodes"].append(dict(name="top_clean", mesh=len(g.j["meshes"]) - 1, skin=0)); new = len(g.j["nodes"]) - 1
    (next((n["children"] for n in g.j["nodes"] if ref in n.get("children", [])), None) or g.j["scenes"][0]["nodes"]).append(new); g.save(out)
    loose = A["wide"] > 1 and got["chest"] <= 1.06 * body      # 몸에 맞춰 늘어난 가슴 폭은 몸이 정한 것이라 잘못 만든 것으로 세지 않는다. 몸보다 6% 넘게 늘어났으면 센다
    return dict(size_error_cm=err, max_size_error_cm=max(abs(z) for k, z in err.items() if k != "chest" or not loose), fit=fit, notes=notes, seconds=round(time.perf_counter() - t0, 1), points=len(x))
