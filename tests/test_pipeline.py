"""상품이 들어오고 바뀌는 상황을 실제 3D 생성까지 돌려 확인한다. 상품 사진 대신 그려 만든 바지를 쓴다.  실행: pytest -q"""
import json, sys
from pathlib import Path
import numpy as np, pytest
from scipy import ndimage
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pipeline as P
from preprocess import Reject, read_sizes, read_fabric

HEAD = "사이즈\t허리단면\t엉덩이단면\t밑위\t허벅지단면\t밑단단면\t총장\n"
S, M, L = "S\t38\t51\t28.4\t32.4\t21.5\t104\n", "M\t40.5\t53.5\t29.2\t33.7\t22\t105.5\n", "L\t43\t56\t30\t35\t22.5\t107\n"


def pants(color=(40, 50, 80), bg=(240, 240, 240)):
    im = Image.new("RGB", (640, 1200), bg); d = ImageDraw.Draw(im)
    d.polygon([(190, 60), (450, 60), (500, 380), (530, 1140), (350, 1140), (322, 430), (318, 430), (290, 1140), (110, 1140), (140, 380)], fill=color)
    return im


@pytest.fixture
def shop(tmp_path):
    f = tmp_path / "products"; d = f / "a"; d.mkdir(parents=True); pants().save(d / "front.png")
    (d / "size.txt").write_text(HEAD + S + M); (d / "product.json").write_text(json.dumps(dict(name="A", gender="f", material="면 100%")))
    st = P.Store(tmp_path / "store"); cfg = [b for b in json.loads((ROOT / "config.json").read_text())["bodies"] if b["id"] == "f"]
    bodies = [dict(P.body_glb(b), standard=True) for b in cfg]; log = []
    run = lambda: P.sync(st, f, bodies, 2, log.append)
    return d, st, bodies[0], run, log


def test_changes(shop):
    d, st, body, run, log = shop; act = lambda: st.product("a")["active"]; state = lambda: st.product("a")["state"]
    r = run(); assert (r["built"], act(), state()) == (2, 1, "active")
    assert run()["skipped"] == 1                                               # 그대로면 아무것도 안 함
    (d / "size.txt").write_text(HEAD + S + M + L); r = run()                   # 사이즈 추가 -> 그것만
    assert (r["built"], r["reused"], act()) == (1, 2, 2) and "사이즈 추가 L" in log[-2]
    (d / "size.txt").write_text(HEAD + S + M.replace("40.5", "41") + L); r = run()   # 치수 정정 -> 그 사이즈만
    assert (r["built"], act()) == (1, 3) and "허리 40.5→41.0" in log[-2]
    info = json.loads((d / "product.json").read_text()); info["name"] = "B"; (d / "product.json").write_text(json.dumps(info)); r = run()
    assert (r["built"], act()) == (0, 4) and P.get(st, "a", "M", body)["name"] == "B"      # 이름만 -> 3D 안 만듦
    good = (d / "size.txt").read_text(); (d / "size.txt").write_text(HEAD + "M\t400\t53\t29\t33\t22\t105\n"); run()
    assert (state(), act()) == ("failed", 4)                                   # 잘못된 값 -> 이전 버전 유지, 표시
    g = P.get(st, "a", "M", body); assert g["outdated"] and Path(g["glb"]).exists()
    (d / "size.txt").write_text(good); run(); assert (state(), act()) == ("active", 4)
    pants((120, 40, 40)).save(d / "front.png"); r = run(); assert (r["built"], act()) == (3, 5)     # 사진 교체 -> 전부
    pants().save(d / "front.png"); r = run(); assert (r["built"], r["reused"], act()) == (0, 3, 6)  # 원래 사진 -> 재사용
    pants((250, 250, 250), (232, 232, 232)).save(d / "front.png"); run()       # 자신 없는 입력 -> 사람이 승인해야 공개
    assert (state(), act()) == ("review", 6)
    d.rename(d.parent.parent / "gone"); run(); assert state() == "inactive"    # 판매 종료
    with pytest.raises(ValueError):
        P.get(st, "a", "M", body)
    (d.parent.parent / "gone").rename(d); r = run(); assert r["built"] == 0 and act() == 6 and state() == "review"   # 재판매


def test_one_bad_product_does_not_stop_others(shop):
    d, st, body, run, log = shop; b = d.parent / "b"; b.mkdir(); (b / "product.json").write_text("{")
    run(); assert st.product("a")["state"] == "active" and st.product("b")["state"] == "failed"


def test_exact_size(shop):
    d, st, body, run, log = shop; run(); g = P.get(st, "a", "M", body)
    assert g["cached"] and abs(g["fit"]["waist"]["garment"] - 81) < .11 and abs(g["fit"]["hip"]["garment"] - 107) < .11


def test_size_tables():
    a, _ = read_sizes(HEAD + S); assert a["S"] == dict(waist=38, hip=51, rise=28.4, thigh=32.4, hem=21.5, length=104)
    b, _ = read_sizes("부위,S\n허리둘레,76\n엉덩이 단면,51\n앞밑위,28.4\n뒷밑위,38\n허벅지,32.4\n밑단,21.5\n총장,104"); assert b == a      # 세로 표, 둘레, 뒷밑위 무시
    c, n = read_sizes("사이즈|허리|힙|총장\nS|76|102|104"); assert (c["S"]["waist"], c["S"]["hip"]) == (38, 51) and any("확인 필요" in x for x in n)
    e, _ = read_sizes("size(inch),waist,hip,length\nS,15,20,41"); assert abs(e["S"]["waist"] - 38.1) < .01
    for bad in ("", "안녕하세요", HEAD + "M\t40\t\t\t\t\t\n", HEAD + S + S):
        with pytest.raises(Reject):
            read_sizes(bad)


def test_odd_sizes_need_review():
    bad = lambda row, **k: [x for x in read_sizes("사이즈,허리,엉덩이,밑위,총장\n" + row, **k)[1] if "확인 필요" in x]
    assert not bad("S,38,51,28,104") and not bad("S,38,51,26,104")      # 정상, 딱 25%
    assert bad("S,38,38,28,104")                                        # 엉덩이가 허리와 같음
    assert "(S)" in bad("S,38,51,25.9,104\nM,40,53,28,105")[0]          # 밑위가 짧은 사이즈만 적는다
    assert not bad("120,26,36,15,70", kid=True)                         # 밑위 기준은 성인 바지로 정했으므로 아동은 제외


def test_waist_only():
    fits = lambda *x: [dict(waist=dict(ease=w), hip=dict(ease=h)) for w, h in x]
    assert "9.0cm" in P.waist_only(fits((-24.7, .4), (-9, 10.4)), "여자")
    assert not P.waist_only(fits((-10, 2), (3, 14)), "여자")             # 큰 사이즈는 맞음
    assert not P.waist_only(fits((-30, -12), (-20, -4)), "여자")          # 엉덩이도 작음: 그냥 작은 옷
    assert not P.waist_only(fits((-14, 6), (-4.1, 17)), "여자")           # 조금만 부족함
    assert not P.waist_only(fits((-9, 5)), "여자")                        # 한 사이즈로는 알 수 없음


def test_waist_only_is_held(shop):
    d, st, body, run, log = shop; (d / "size.txt").write_text(HEAD + S.replace("38", "29", 1) + M.replace("40.5", "30")); run()
    p = st.product("a"); assert p["state"] == "review" and not p["active"] and "허리만" in p["message"]


def test_waist_banding(shop):
    d, st, body, run, log = shop; info = json.loads((d / "product.json").read_text())
    def put(w): (d / "product.json").write_text(json.dumps(dict(info, waist_banding=w))); return run()
    (d / "size.txt").write_text(HEAD + S.replace("38", "29", 1) + M.replace("40.5", "30")); r = put("없음")
    assert r["built"] == 2 and st.product("a")["state"] == "review"            # 고무줄이 없으면 전처럼 확인 필요
    r = put("일부"); assert r["built"] == 0 and st.product("a")["state"] == "review"          # 일부만 고무줄이면 아직 고무줄 없이 만든다
    r = put("전체"); assert r["built"] == 2 and st.product("a")["state"] == "active" and "허리 고무줄" in log[-2]
    assert abs(P.get(st, "a", "M", body)["fit"]["waist"]["garment"] - 60) < .11      # 핏에는 늘어나기 전 치수를 적는다
    put("모름"); assert st.product("a")["state"] == "failed"


def test_top_too_small_or_wrong(tmp_path, monkeypatch):
    import top_pipeline
    def why(garment, body, stretch=0, **err):
        e = dict(length=0, chest=0, sleeve=0) | err
        monkeypatch.setattr(top_pipeline, "process", lambda *a: dict(size_error_cm=e, max_size_error_cm=max(map(abs, e.values())), fit=dict(chest=(garment, body)), notes=[]))
        with pytest.raises(ValueError) as x: P.make_top(tmp_path, dict(photo="p", sizes=dict(S={}), stretch=stretch, fabric="cotton"), "S", {}, "k")
        return str(x.value)
    monkeypatch.setattr(P, "dressed", lambda *a: None)
    assert why(98, 102.2, chest=2.58) == f"{P.SMALL}: 가슴 4.2cm 부족"
    assert why(105, 102.2, chest=2.58).startswith("치수 오차")                 # 몸보다 큰데 틀림
    assert why(98, 102.2, chest=2.58, sleeve=1).startswith("치수 오차")        # 다른 치수도 틀림
    assert why(98, 102.2, chest=-2.58).startswith("치수 오차")                 # 작게 만들어짐
    assert why(98, 102.2, stretch=10, chest=2.58).startswith("치수 오차")      # 늘어나면 맞는 옷


def test_only_small_sizes_are_left_out(shop, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    d, st, body, run, log = shop; monkeypatch.setattr(P, "ProcessPoolExecutor", ThreadPoolExecutor); err = {"S": f"{P.SMALL}: 가슴 4.2cm 부족"}      # 가짜 3D가 통하도록 같은 프로세스에서 돈다
    def fake(job):
        store, data, size, b, key = job
        if size in err: return key, err[size]
        A = Path(store) / "assets"; (A / f"{key}.glb").write_bytes(b""); (A / f"{key}.json").write_text(json.dumps(dict(fit=dict(waist=dict(ease=1), hip=dict(ease=1)), fabric="cotton", reason="", notes=[]))); return key, None
    monkeypatch.setattr(P, "make_asset", fake); run(); p = st.product("a"); x = st.data("a", p["active"])
    assert p["state"] == "active" and list(x["assets"]) == ["f/M"] and "뺌 f/S" in log[-2]
    with pytest.raises(ValueError, match="몸보다 작아"): P.get(st, "a", "S", body)
    assert P.demo(st, [body], tmp_path / "out")[0]["by"] == {"f": ["M"]}
    def again(**e): err.clear(); err.update(e); (d / "size.txt").write_text((d / "size.txt").read_text() + "\n"); [f.unlink() for f in (st.path / "assets").iterdir()]; run(); return st.product("a")
    p = again(S=err["S"], M="치수 오차 2cm"); assert p["state"] == "failed" and "치수 오차" in p["message"] and p["active"] == 1    # 다른 실패가 섞이면 전처럼 보류
    p = again(S=f"{P.SMALL}: 1", M=f"{P.SMALL}: 1"); assert p["state"] == "failed"                                            # 모두 작으면 공개할 것이 없음
    p = again(); assert p["state"] == "active" and p["active"] == 2 and "small" not in st.data("a", 2)                        # 만들 수 있게 되면 다시 들어간다


def test_fabric():
    assert read_fabric(dict(name="와이드 데님", material="면 100%"))[0] == "denim" and read_fabric(dict(material="폴리에스터 65"))[0] == "poly"
    assert read_fabric({})[1]


def test_missing_sizes_are_estimated():
    """엉덩이나 허벅지, 상의 밑단이 없으면 계산하고 추정이라고 적는다. 허벅지도 엉덩이도 없으면 만들지 않는다"""
    from preprocess import read_top_sizes
    full = read_sizes(HEAD + M)[0]["M"]
    head, row = "사이즈\t허리단면\t{}\t밑위\t밑단단면\t총장\n", "M\t40.5\t{}\t29.2\t22\t105.5\n"
    for have, miss, v in (("허벅지단면", "hip", 33.7), ("엉덩이단면", "thigh", 53.5)):
        d, notes = read_sizes(head.format(have) + row.format(v))
        assert abs(d["M"][miss] - full[miss]) < 3 and any("추정" in n for n in notes)
    with pytest.raises(Reject):
        read_sizes("사이즈\t허리단면\t밑위\t총장\nM\t40.5\t29.2\t105.5\n")
    top = "사이즈\t총장\t어깨\t가슴\t소매\nM\t70\t50\t56\t60\n"
    assert read_top_sizes(top, name="오버핏 티셔츠")[0]["M"]["hem"] == 56 and read_top_sizes(top, name="로고 맨투맨")[0]["M"]["hem"] == 44.2


def shirt(plaid):
    """소매를 몸통에 붙여 놓은 셔츠 그림. 앞과 뒤를 위아래로 붙인 한 장"""
    y, x = np.mgrid[:900, :800]; a = np.full((900, 800, 3), (60, 80, 110)); a[((x % 80 < 30) | (y % 80 < 30)) & plaid] = (200, 90, 60); m = Image.new("L", (800, 900)); d = ImageDraw.Draw(m)
    d.polygon([(320, 60), (480, 60), (585, 110), (590, 860), (210, 860), (215, 110)], fill=255)
    for s in (1, -1): d.polygon([(400 + s * v, h) for v, h in ((180, 105), (225, 160), (285, 780), (185, 790), (180, 400))], fill=255)
    o = Image.new("RGB", (800, 900), "white"); o.paste(Image.fromarray(a.astype(np.uint8)), (0, 0), m); two = Image.new("RGB", (800, 1840), "white"); two.paste(o, (0, 0)); two.paste(o, (0, 920)); return two


def test_top_from_closed_sleeves(tmp_path):
    import top_pipeline as T
    from preprocess import read_top_sizes
    sizes, notes = read_top_sizes("사이즈\t총장\t화장\t가슴\t밑단\nM\t72\t84\t56\t55\n", False, "셔츠"); q = sizes["M"]
    assert abs(q["shoulder"] / 2 + q["sleeve"] - 84) < .11 and any("화장" in n for n in notes)      # 어깨 절반 + 소매 = 화장
    for plaid in (True, False):
        shirt(plaid).save(tmp_path / "a.png"); views = T.photo_views(tmp_path / "a.png", q); c = T.cloth_patch(views, q)
        assert len(views) == 2 and all(v.get("guess") for v in views) and (c["score"] > T.PATTERN) == plaid


def test_pierced_counts_crossings():
    """서로 엇갈린 삼각형 두 장은 세고, 떨어뜨리면 세지 않는다"""
    import top_pipeline as T
    x = np.array([[0, 0, 0], [.03, 0, 0], [0, .03, 0], [.008, .008, -.01], [.008, .008, .01], [.05, .05, .01]]); F = np.array([[0, 1, 2], [3, 4, 5]]); e = np.array([[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5]])
    assert T.pierced(x, e, F)[3] == 1
    x[3:] += [0, 0, .05]; assert T.pierced(x, e, F).sum() == 0


def tee(short):
    """소매가 비스듬히 뻗은 반팔 그림. short가 아니면 민소매. 앞과 뒤를 위아래로 붙인 한 장"""
    m = Image.new("L", (900, 900)); d = ImageDraw.Draw(m); body = [(60, 60), (200, 95), (225, 290), (230, 850), (0, 860), (0, 90)] if short else [(70, 60), (150, 80), (165, 180), (225, 300), (230, 850), (0, 860), (0, 110)]
    for s in (1, -1):
        d.polygon([(450 + s * x, y) for x, y in body], fill=255)
        if short: d.polygon([(450 + s * x, y) for x, y in [(195, 93), (240, 120), (370, 300), (265, 360), (225, 290)]], fill=255)
    o = Image.new("RGB", (900, 900), "white"); o.paste((60, 80, 110), (0, 0), m); two = Image.new("RGB", (900, 1840), "white"); two.paste(o, (0, 0)); two.paste(o, (0, 920)); return two


def test_short_sleeves_and_sleeveless(tmp_path):
    import top_pipeline as T
    from preprocess import read_top_sizes, Reject
    q = read_top_sizes("사이즈\t총장\t어깨\t가슴\t소매\nM\t69\t42\t48\t20\n", False, "반팔 티셔츠")[0]["M"]; bare = read_top_sizes("사이즈\t총장\t어깨\t가슴\nM\t64\t34\t48\n", False, "슬리브리스 탑")[0]["M"]
    with pytest.raises(Reject): read_top_sizes("사이즈\t총장\t어깨\t가슴\nM\t64\t34\t48\n", False, "셔츠")      # 민소매가 아닌데 소매 치수가 없으면 만들지 않는다
    for spec, short in ((q, True), (bare, False)):
        tee(short).save(tmp_path / "a.png"); views = T.photo_views(tmp_path / "a.png", spec); A = T.assemble(spec, views); arms = [k for k in A["pid"] if k[0] == "a"]
        assert len(views) == 2 and bool(arms) == short and A["rs"] == (13 if short else 0)
        if short: assert 9 < A["cuff"] < 13 and abs(A["s"][-1] - 20) < 1e-6


def test_small_knit_stretches_to_body(tmp_path):
    """몸보다 작은 민소매: 어깨선은 치수 그대로 두고, 좁은 줄만 몸 폭까지 늘린다. 안 늘리면 한쪽 어깨에서 흘러내린다"""
    import top_pipeline as T
    from preprocess import read_top_sizes
    spec = read_top_sizes("사이즈\t총장\t어깨\t가슴\nS\t45\t23\t32\n", False, "슬리브리스 니트")[0]["S"]; tee(False).save(tmp_path / "a.png"); views = T.photo_views(tmp_path / "a.png", spec)
    a, b = T.assemble(spec, views), T.assemble(spec, views, need=lambda d: 21.5); w = lambda A, r: 2 * A["P"][0][r, -1, 0]
    assert a["wide"] == 1 and abs(w(b, 0) - 23) < 1e-6 and abs(w(b, T.RA + 1) - 43) < .1 and b["xs"] == a["xs"] and len(set(a["xs"])) == 3


def test_skirt_from_photo(tmp_path):
    """A라인 윤곽을 네모로 편 그림에 배경이 남지 않고, 표의 단면이 둘레로 바뀐다"""
    import skirt_pipeline as S
    from PIL import Image, ImageDraw
    from preprocess import read_skirt_sizes, Reject
    z, notes = read_skirt_sizes("사이즈\t허리단면\t엉덩이단면\t밑단단면\t총장\nS\t35\t48\t60\t43\n"); im = Image.new("RGB", (900, 1400), (245, 245, 245)); d = ImageDraw.Draw(im)
    for y in (60, 740): d.polygon([(280, y), (620, y), (780, y + 560), (450, y + 590), (120, y + 560)], fill=(120, 30, 50))
    im.save(tmp_path / "a.png"); c = S.process(tmp_path / "a.png", z["S"], tmp_path / "a.jpg"); a = np.asarray(Image.open(tmp_path / "a.jpg")).astype(int)
    assert not notes and c == dict(length=43, waist=70, hip=96, hem=120) and a.shape == (S.H, 2 * S.W, 3) and np.abs(a - [120, 30, 50]).max() < 12
    assert "추정" in read_skirt_sizes("사이즈\t허리\t밑단\t총장\nS\t35\t60\t43\n")[1][0]
    with pytest.raises(Reject): read_skirt_sizes("사이즈\t허리\t엉덩이\nS\t35\t48\n")


def test_shirt_sides_and_cuffs_are_not_mirrored(tmp_path):
    """주머니가 한 번만 나오고, 소매 끝의 단추가 두 번 나오지 않고, 깃 안쪽의 안감이 옷에 남지 않는다"""
    import top_pipeline as T
    from preprocess import read_top_sizes
    q = dict(read_top_sizes("사이즈\t총장\t어깨\t가슴\t밑단\t소매\nM\t72\t46\t56\t55\t60\n", False, "셔츠")[0]["M"], collar=1); im = shirt(False); d = ImageDraw.Draw(im)
    for y in (0, 920):
        d.rectangle((470, y + 260, 540, y + 340), fill=(230, 60, 60))
        for s in (1, -1): d.ellipse((400 + s * 235 - 8, y + 740, 400 + s * 235 + 8, y + 756), fill=(240, 230, 60))
    im.save(tmp_path / "a.png"); v = T.photo_views(tmp_path / "a.png", q); hole = 24.; a, slot = T.bake(v, q, T.sleeve(q, hole, v[0], q["length"] / v[0]["long"])[1]); xs = slot["xs"]; a = a.astype(int)
    red = (a[..., 0] - a[..., 1] > 90) & (a[..., 0] - a[..., 2] > 90); yellow = (a[..., 0] - a[..., 2] > 80) & (a[..., 1] - a[..., 2] > 80); many = lambda m: sum(ndimage.sum(m, l, range(1, n + 1)) > 60) if (l := ndimage.label(m)[0]) is not None and (n := l.max()) else 0
    assert many(red[:, xs[0]:xs[1]]) == 1 and not many(red[:, xs[1]:xs[3]]) and all(many(yellow[:, xs[i]:xs[i] + 170]) <= 1 for i in (1, 2, 4, 5))


def test_dress_without_shoulder():
    """어깨 치수가 없는 민소매 원피스는 가슴에서 어깨를 어림하고, 어림했다고 적는다. 상의는 그대로 거절한다"""
    from preprocess import read_top_sizes
    t = "사이즈\t총장\t가슴\t밑단\nS\t82\t48\t54\n"; z, notes = read_top_sizes(t, False, "슬리브리스 원피스", True)
    assert z["S"]["length"] == 82 and abs(z["S"]["shoulder"] - .72 * 48) < .1 and any("어깨" in n and "추정" in n for n in notes)


def test_skirt_front_waist_is_cut(tmp_path):
    """앞 허리 위로 찍힌 뒤 허리의 안쪽은 앞판 그림에 남지 않는다"""
    import skirt_pipeline as S
    im = Image.new("RGB", (900, 1400), (245, 245, 245)); d = ImageDraw.Draw(im)
    for y in (60, 740): d.polygon([(280, y), (620, y), (780, y + 560), (450, y + 590), (120, y + 560)], fill=(120, 30, 50))
    d.polygon([(290, 60), (610, 60)] + [(450 + 160 * u, 60 + 34 * (1 - abs(u) ** 2)) for u in np.linspace(1, -1, 41)], fill=(215, 205, 180)); im.save(tmp_path / "a.png")
    S.process(tmp_path / "a.png", dict(waist=35, hip=48, hem=60, length=43), tmp_path / "a.jpg"); a = np.asarray(Image.open(tmp_path / "a.jpg")).astype(int); assert (np.abs(a[:, :S.W] - [120, 30, 50]).max(2) > 40).mean() < .003


def test_pleats_match_the_screen(tmp_path):
    """주름치마 그림의 어두운 골이 화면이 접는 주름과 같은 수로, 같은 간격으로 나온다"""
    import skirt_pipeline as S
    im = Image.new("RGB", (900, 1400), (245, 245, 245)); d = ImageDraw.Draw(im)
    for y in (60, 740):
        d.polygon([(280, y), (620, y), (780, y + 560), (450, y + 590), (120, y + 560)], fill=(120, 60, 70))
        for x in (-60, 5, 90): d.line([(450 + x, y + 120), (450 + 2 * x, y + 560)], fill=(60, 25, 30), width=6)      # 사진 속 주름. 간격이 고르지 않다
    im.save(tmp_path / "a.png"); S.process(tmp_path / "a.png", dict(waist=32, hip=45, hem=60, length=41), tmp_path / "a.jpg", True); row = np.asarray(Image.open(tmp_path / "a.jpg").convert("L")).astype(float)[int(.6 * S.H):int(.8 * S.H)].mean(0)
    dark = row < row.mean() - 1.2 * row.std(); at = np.flatnonzero(dark & ~np.r_[False, dark[:-1]]); assert len(at) == S.PLEATS and np.ptp(np.diff(at)) <= 6


def test_round_hem_is_straightened():
    """밑단이 둥글어 옆 모서리에 배경이 비치는 바지: 밑단 줄까지 천으로 찬다."""
    import pants_pipeline as B
    h, w = 1000, 600; img = np.full((h, w, 3), 240, np.uint8); mask = np.zeros((h, w), bool); yy, xx = np.mgrid[:h, :w]; legs = ((40, 280), (320, 560))
    for a, b in legs: mask |= (xx >= a) & (xx < b) & (yy < h - 1 - 40 * np.abs((xx - (a + b) / 2) / ((b - a) / 2)) ** 4)
    img[mask] = (40, 60, 120); q = dict(img=img, mask=mask, h=h, ed=np.tile([40., 280, 320, 560], (h, 1))); B.level_hem(q)
    for a, b in legs: assert np.abs(q["img"][h - 3, a + 15:b - 15].astype(int) - (40, 60, 120)).max() < 30
