"""재킷과 셔츠의 접힌 깃. 사진 속 깃은 납작한 그림이라, 목둘레를 따라 깃 천을 따로 재단해 세웠다가 바깥으로 접어 옷 위에 얹는다
깃의 폭은 치수표에 없어 흔한 값(뒤 5.5cm, 앞 8cm, 세움 2.5cm)으로 가정한다. 색과 결은 그 옷 뒤판에서 가져온다"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

BACK, FRONT, STAND = 5.5, 8.0, 2.5


def path(A):
    """목둘레를 한쪽 앞섶에서 뒤를 지나 반대쪽 앞섶까지 잇는 점 번호"""
    pid, bk, nn = A["pid"], A["bk"], A["info"]["nn"]; NC = A["P"][0].shape[1] - 1; m = NC // 2; slit = A["slit"]
    left = [pid[bk(0, 0, c)] for c in range(m, m - nn - 1, -1)]; back = [pid[bk(1, 0, c)] for c in range(m - nn + 1, m + nn)]; right = [pid[bk(0, 0, c)] for c in range(m + nn, m, -1)] + [pid[("b", 3, 0, m)] if slit else pid[bk(0, 0, m)]]
    return left + back + right


def build(A, x, cloth_n, cm=.01, start=.02):
    """(점, 삼각형, 무늬 좌표(cm), 붙은 천의 점 번호). 첫 줄은 옷의 목둘레 점과 같은 자리라 화면의 물리 계산에서 이어 붙는다. start: 앞섶 끝에서 깃이 시작하는 자리(반쪽 길이의 비율)"""
    L = path(A); p = x[L]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; keep = np.flatnonzero((s >= s[-1] * start / 2) & (s <= s[-1] * (1 - start / 2))); L = [L[i] for i in keep]; q = s[keep] - s[keep[0]]; n = len(L); edge = p[keep]; e = ndimage.gaussian_filter1d(edge, 1.5, axis=0, mode="nearest")
    f = np.abs(2 * q / q[-1] - 1); mid = e[n // 2]; tan = np.gradient(e, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True); tree = cKDTree(x); N = np.stack([cloth_n[tree.query(v, k=6)[1]].mean(0) for v in e]); N = ndimage.gaussian_filter1d(N, 2, axis=0, mode="nearest"); N /= np.linalg.norm(N, axis=1, keepdims=True)
    out = np.cross(tan, N); c = np.r_[p[:, 0].mean(), mid[1], e[:, 2].mean()]; flip = np.sign(((e - c) * out)[:, [0, 2]].sum()) or 1; out *= flip      # 목에서 멀어지는 쪽, 천 위를 따라
    out[:, 1] -= .9 * np.clip((f - .45) / .4, 0, 1); out -= (out * N).sum(1, keepdims=True) * N; out = ndimage.gaussian_filter1d(out, 2, axis=0, mode="nearest"); out /= np.linalg.norm(out, axis=1, keepdims=True)      # 앞쪽 깃 끝은 아래로 내려온다
    up = np.array([0, 1., 0]); neck = c - e; neck[:, 1] = 0; neck /= np.maximum(np.linalg.norm(neck, axis=1, keepdims=True), 1e-6); U = up + .15 * neck; U /= np.linalg.norm(U, axis=1, keepdims=True)
    st = STAND * (1 - np.clip((f - .35) / .55, 0, 1) ** 1.5) * cm; leaf = (BACK + (FRONT - BACK) * np.clip((f - .3) / .6, 0, 1)) * cm; rows, v = [], []
    for t in np.linspace(0, 1, 4): rows.append(e + U * (st * t)[:, None]); v.append(st * t)
    rows[0] = edge; top = rows[-1]; rows.append(top + U * .003 + N * .004 - neck * .002); v.append(st + .004)
    for t in np.linspace(.12, 1, 9):
        d = leaf * t; fall = np.minimum(d, st); lay = d - fall; g = top - U * fall[:, None] + (out * .7 + N * .3) * (.007 + .25 * fall)[:, None] + out * lay[:, None]
        k = tree.query(g, k=6)[1]; base = x[k].mean(1); nn = cloth_n[k].mean(1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); h = ((g - base) * nn).sum(1); need = .007 + .004 * (1 - t); near = lay > 0
        g = np.where((near | (h < need))[:, None], g + nn * (need - h)[:, None], g); rows.append(g); v.append(st + .006 + d)
    G = np.array(rows)
    for r in range(5, len(G)): G[r] = ndimage.gaussian_filter1d(G[r], 1.6, axis=0, mode="nearest")
    for r in range(6, len(G)):                            # 어깨처럼 굽은 곳에서 깃이 옷 속으로 들어가지 않게 밖으로 밀어낸다
        for _ in range(3): k = tree.query(G[r], k=4)[1]; nn = cloth_n[k].mean(1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); h = ((G[r][:, None] - x[k]) * nn[:, None]).sum(2).min(1); G[r] += nn * np.maximum(.006 - h, 0)[:, None]
    R = len(G); I = np.arange(R * n).reshape(R, n); a, b, c_, d = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(); F = np.r_[np.c_[a, c_, b], np.c_[b, c_, d]]; uv = np.stack([np.tile(q / cm, (R, 1)), np.array(v) / cm], -1)
    return G.reshape(-1, 3), F, uv.reshape(-1, 2), np.array(L)
