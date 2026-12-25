"""옷을 저장할 때 우리 천 엔진(engine/cloth.c)으로 자연스럽게 떨어진 모양을 만든다. CPU만 쓴다(코어 하나로 한 벌에 약 1분).

  python wrinkle/drape.py out out/m/goldenbear_golf_L.glb [더 많은 GLB]       -> out/drape/m/goldenbear_golf_L.bin

1. 처음 만든 옷의 울퉁불퉁한 자국을 펴고, 줄어든 둘레를 높이마다 원래대로 되돌린다.
2. 허리를 몸에 붙이고 5초 동안 떨어뜨린다. 점은 화면의 네 배(wrinkle.py 의 split 한 번).
3. 원래 GLB는 고치지 않는다. 화면이 .bin 을 읽어 모양만 바꾼다.
파일: i32 n, f32 n*3(원래 점의 새 위치), i16 N(나눈 점마다 표면에서 나온 높이, 0.05mm 단위)
"""
import json, sys, time; from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
HERE = Path(__file__).resolve().parent; R = HERE.parent; sys.path[:0] = [str(HERE), str(R), str(R / "comfort"), str(R / "study")]
ROUND, IN, OUT_, BINS = 160, .5, -.51, 45                 # 다듬기 횟수와 세기. 밀고 당겨 부피가 줄지 않게 한다
FRAMES, SUB, K, BEND, MU = 300, 24, 2500., 5e-6, .3       # 5초. 천 뻣뻣함은 착용감 계산(comfort/press.py)과 같은 값
MAX_GIRTH_CM, MAX_IN = 2.5, .002                          # 검사: 같은 천 줄의 둘레 변화, 몸을 2mm 넘게 뚫은 점의 비율

class Rings:
    """옷 위의 한 줄(처음 높이가 같은 점들)의 길이. 옷이 내려가도 같은 줄을 잰다"""
    def __init__(s, X, t):
        q = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); s.e, i, s.count = np.unique(q, axis=0, return_inverse=True, return_counts=True); s.id = i.ravel().reshape(3, -1).T; s.y = X[:, 1]
    def __call__(s, P, y):
        a, b = s.e.T; d = s.y - y; k = d[a] * d[b] < 0; u = np.zeros(len(a)); u[k] = d[a][k] / (d[a][k] - d[b][k]); c = k[s.id]; w = c.sum(1) == 2; j = s.id[w][c[w]].reshape(-1, 2)
        at = lambda i: P[a[i]] + (P[b[i]] - P[a[i]]) * u[i][:, None]; return 100 * np.linalg.norm(at(j[:, 0]) - at(j[:, 1]), axis=1).sum()

def iron(X, t, ring):
    n = len(X); e = ring.e; rim = np.zeros(n, bool); r = e[ring.count == 1]; rim[r] = True; a = e[~rim[e[:, 0]]]; b = e[~rim[e[:, 1]]][:, ::-1]; ee = np.r_[a, b, r, r[:, ::-1]]      # 끝단은 끝단끼리만
    W = coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), (n, n)).tocsr(); A = diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1)) @ W; P = X.copy()
    for _ in range(ROUND):
        for c in (IN, OUT_): P = P + c * (A @ P - P)
    y = X[:, 1]; ys = np.linspace(y.min() + .01, y.max() - .012, BINS); mid = np.abs(X[:, 0]) < .012; crotch = y[mid].min() if mid.any() else y.min() + .7 * np.ptp(y); leg = np.clip((crotch + .03 - y) / .06, 0, 1); leg = leg * leg * (3 - 2 * leg)
    near = lambda v, m: np.array([v[m & (np.abs(y - u) < .03)].mean() if (m & (np.abs(y - u) < .03)).any() else 0. for u in ys]); cx = np.zeros(n)
    for m in (X[:, 0] > 0, X[:, 0] <= 0): cx[m] = np.interp(y[m], ys, near(X[:, 0], m))
    cz = np.interp(y, ys, near(X[:, 2], np.ones(n, bool))); g0 = np.array([ring(X, u) for u in ys])
    for _ in range(4):
        k = g0 / np.array([ring(P, u) for u in ys]); k = np.convolve(np.pad(k, 1, mode="edge"), [.25, .5, .25], "valid"); k = np.interp(y, ys, k) - 1; P[:, 0] += k * (P[:, 0] - cx * leg); P[:, 2] += k * (P[:, 2] - cz)
    return P

def drape(glb, gsm=200):
    import press as PR; from press import FM, L, F, f, i4, ptr
    from wrinkle import load, pins; from tools import push_out, depths_cm; from pants_pipeline import normals
    _, _, top, v, _, ff, X, t, inv, B, T = load(glb)
    if top: raise ValueError("바지만 됩니다")
    ring = Rings(X, t); P = iron(X, t, ring); S = np.asarray(push_out(P * 100, B * 100, T)) / 100; pin = pins(X, t, B, T)["cloth_vertex_ids"]; S[pin] = X[pin]
    c = PR.cloth(P, t, corner=P[t], gsm=gsm); L.cloth_set(0, F(K), F(K * .12), F(BEND), F(MU), F(.0025), F(.3), F(8), F(0), F(1.15)); c.x[:] = S; c.w[pin] = 0
    N = len(B); W = np.zeros((N, 4)); W[:, 0] = 1; keep = f(B), np.zeros((N, 4), np.uint16), f(W), i4(T), f(np.where(PR.Body(str(glb)).arm > .3, -1., 0.)), f(np.eye(4)[None])
    L.body_init(N, len(T), *(ptr(q) for q in keep[:5])); L.body_pose(ptr(keep[5])); L.body_pose(ptr(keep[5]))
    for _ in range(FRAMES): L.cloth_step(0, F(1 / 60), SUB, F(9.81))
    Z = c.x.astype(float).copy()
    if not np.isfinite(Z).all(): raise ValueError("계산이 터졌다")
    for _ in range(2): Z = np.asarray(push_out(Z * 100, B * 100, T)) / 100
    h = np.ptp(X[:, 1]); d = [round(float(ring(Z, X[:, 1].min() + h * q) - ring(X, X[:, 1].min() + h * q)), 1) for q in (.15, .35, .62, .75, .90)]; ins = float((depths_cm(Z * 100, B * 100, T) > .2).mean())
    r = dict(둘레_변화_cm=dict(zip(("밑단쪽", "종아리", "허벅지", "엉덩이", "허리쪽"), d)), 몸을_뚫은_점_퍼센트=round(100 * ins, 2)); ok = max(map(abs, d)) <= MAX_GIRTH_CM and ins <= MAX_IN
    # 화면용: 원래 점의 위치 + 나눈 점의 높이
    from pants_pipeline import GLB
    g = GLB(glb); p = g.prim("pants_clean"); bf = g.get(p["indices"]).reshape(-1, 3).astype(np.int64); n = g.j["accessors"][p["attributes"]["POSITION"]]["count"]; Q = Z[inv]; P0 = Q[:n]; w = inv[:n]; pos = np.zeros((len(X), 3)); pos[w] = P0
    M = np.zeros((len(X), 3)); a, b, cc = (pos[w[bf[:, k]]] for k in range(3)); fn = np.cross(b - a, cc - a); [np.add.at(M, w[bf[:, k]], fn) for k in range(3)]; M = M[w]; M /= np.maximum(np.linalg.norm(M, axis=1), 1e-12)[:, None]
    e = np.sort(np.vstack([bf[:, [0, 1]], bf[:, [1, 2]], bf[:, [2, 0]]]), 1); e = np.unique(e, axis=0); assert n + len(e) == len(v), "두 번 나눈 옷은 아직 안 된다"
    m = M[e[:, 0]] + M[e[:, 1]]; m /= np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None]; H = np.r_[np.zeros(n), ((Q[n:] - (P0[e[:, 0]] + P0[e[:, 1]]) / 2) * m).sum(1)]
    return np.int32(n).tobytes() + P0.astype("<f4").tobytes() + np.clip(np.round(H / 5e-5), -32767, 32767).astype("<i2").tobytes(), r, ok, (X, Z, v, inv, ff, t)

if __name__ == "__main__":
    out = Path(sys.argv[1]); I = json.loads((out / "items.json").read_text())["items"]
    for g in map(Path, sys.argv[2:]):
        t0 = time.time(); k = f"{g.parent.name}/{g.stem}"; fab = str(I.get(k, {}).get("fabric"))
        try: b, r, ok, _ = drape(g, 400 if "denim" in fab else 200)
        except Exception as e: print(k, "실패:", e, flush=True); continue
        o = out / "drape" / f"{k}.bin"; o.parent.mkdir(parents=True, exist_ok=True)
        if ok: o.write_bytes(b)
        print(k, "저장" if ok else "검사 탈락(원래 모양을 쓴다)", json.dumps(r, ensure_ascii=False), f"{time.time() - t0:.0f}초", flush=True)
