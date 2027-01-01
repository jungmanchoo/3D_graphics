import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import publish as U

A, B = "01a2cfff-0000-7000-8000-000000000001", "01a2cfff-0000-7000-8000-000000000002"


def made(pid, name="wool jacket", sizes=("S-28", "M-30")):
    return dict(bodies=[], skirts=[], products=[dict(id=pid, kind="top", name=name, sizes=list(sizes), by=dict(f=list(sizes)))], items={f"f/{pid}_{z}": dict(sku=f"{pid}_{z}") for z in sizes})


def lists():
    return dict(bodies=[dict(id="p", sex="female", heightCm=163)], products={B: dict(garment="old", bodies=["p"])}), dict(products=[dict(id="old")], items={"p/old_M": {}}), dict(outer=["old"])


def test_사이즈_이름을_사이트가_찾는_이름으로_줄인다(tmp_path):
    (tmp_path / "f").mkdir(); D = made(A)
    for k in D["items"]: (tmp_path / f"{k}.glb").write_bytes(b"x")
    (tmp_path / "items.json").write_text(json.dumps(D), encoding="utf-8"); D = U.tidy(tmp_path)
    assert D["products"][0]["by"] == {"f": ["S", "M"]} and set(D["items"]) == {f"f/{A}_S", f"f/{A}_M"} and (tmp_path / f"f/{A}_S.glb").is_file()


def test_새_옷을_더하고_있던_옷은_그대로_둔다():
    P, I, F = lists(); U.merge(made(A), [dict(id="f", height=162)], P, I, F)
    assert P["products"] == {B: dict(garment="old", bodies=["p"]), A: dict(garment=A, bodies=["f"])} and "p/old_M" in I["items"]
    assert [b["id"] for b in P["bodies"]] == ["p", "f"] and F["outer"] == ["old", A]


def test_다시_만든_옷은_옛_사이즈를_남기지_않는다():
    P, I, F = lists(); bodies = [dict(id="f", height=162)]; U.merge(made(A), bodies, P, I, F); U.merge(made(A, sizes=("L",)), bodies, P, I, F)
    assert [k for k in I["items"] if A in k] == [f"f/{A}_L"] and len(I["products"]) == 2 and F["outer"].count(A) == 1


def test_목록을_읽지_못하면_빈_목록으로_덮어쓰지_않는다(tmp_path):
    with pytest.raises(OSError): U.Box(str(tmp_path)).get("3d/products.json", tmp_path)


def test_이미_연결된_상품은_새로_만들지_않는다(tmp_path):
    for n in (A, B, ".tmp_x"): (tmp_path / "p" / n).mkdir(parents=True)
    to = U.fresh(tmp_path / "p", {B: dict(garment="satur_4727")}, tmp_path / "todo"); assert [d.name for d in to.iterdir()] == [A]
    to = U.fresh(tmp_path / "p", {B: dict(garment=B)}, tmp_path / "todo"); assert len(list(to.iterdir())) == 2


def test_손님_체형을_더해도_있던_체형은_남는다():
    P, I, F = lists(); U.merge(made(A), [dict(id="f", height=162)], P, I, F); who = U.person("z:f:167:57:84:70:92"); D = made(A); D["products"][0]["by"] = {"z": ["M-30"]}; D["items"] = {f"z/{A}_M-30": {}}; U.merge(D, [who], P, I, F)
    assert P["products"][A]["bodies"] == ["f", "z"] and dict(id="z", sex="female", heightCm=167) in P["bodies"] and {f"f/{A}_S-28", f"z/{A}_M-30"} <= set(I["items"])
    p = next(p for p in I["products"] if p["id"] == A); assert p["g"] == "zf" and set(p["by"]) == {"f", "z"}


def test_손님_치수를_잘못_적으면_알린다():
    for bad in ("f:f:167:57", "zz:f:167:57", "z:x:167:57", "z:f:167"):
        with pytest.raises(ValueError): U.person(bad)


def test_회원이_저장한_치수를_읽는다(monkeypatch):
    import contextlib, types, from_db
    row = dict(sex="female", height_cm=167.0, weight_kg=57.5, cm=dict(chest_girth=86.0, hip_girth=94.2, inseam=75.0))
    fake = lambda got: lambda: contextlib.nullcontext(types.SimpleNamespace(execute=lambda *_: types.SimpleNamespace(fetchone=lambda: got)))
    monkeypatch.setattr(from_db, "connect", fake(row)); who, fit, line = U.member("a@b.c"); assert fit == "relaxed" and line is None
    assert who == "z:f:167:57.5:86::94.2" and U.person(who)["hip"] == 94.2 and "waist" not in U.person(who)
    monkeypatch.setattr(from_db, "connect", fake(None))
    with pytest.raises(ValueError): U.member("a@b.c")


def test_치마_사이즈_이름도_줄인다(tmp_path):
    D = dict(products=[], skirts=[dict(id=A, g=["f"], sizes=["S-25", "M-27"], cut={"S-25": 1, "M-27": 2})], items={f"f/{A}_S-25": {}, f"f/{A}_M-27": {}})
    (tmp_path / "items.json").write_text(json.dumps(D), encoding="utf-8"); D = U.tidy(tmp_path)
    assert D["skirts"][0]["sizes"] == ["S", "M"] and D["skirts"][0]["cut"] == {"S": 1, "M": 2} and set(D["items"]) == {f"f/{A}_S", f"f/{A}_M"}


def test_under_photos_come_from_storage(tmp_path):
    """GitHub에 없는 받쳐 입는 바지 사진은 올려 둔 곳에서 받고, 이미 있으면 건드리지 않는다."""
    import publish as U
    at = tmp_path / "under"; src = tmp_path / "box/3d/under"
    for d in ("adult", "big", "kid"): (at / d).mkdir(parents=True); (src / d).mkdir(parents=True)
    (src / "adult/front.png").write_bytes(b"new"); (src / "adult/back.png").write_bytes(b"back"); (at / "adult/front.png").write_bytes(b"mine"); L = []
    U.under(U.Box(str(tmp_path / "box")), at, L.append)
    assert (at / "adult/front.png").read_bytes() == b"mine" and (at / "adult/back.png").read_bytes() == b"back"
    assert not (at / "big/front.png").exists() and sum("없음" in x for x in L) == 2 and not list(at.rglob("*.tmp"))


def test_near_keeps_the_sizes_the_site_recommends(tmp_path):
    """손님 몸에는 맞는 사이즈부터 정한 개수만 만든다. 받아 둔 원본 치수표는 그대로다."""
    import json, publish as U
    src = tmp_path / "src"; todo = tmp_path / "todo"; todo.mkdir(); L = []
    def put(n, kind, name, text): (src / n).mkdir(parents=True); (src / n / "product.json").write_text(json.dumps(dict(name=name, category=kind))); (src / n / "size.txt").write_text(text); (todo / n).symlink_to(src / n, target_is_directory=True)
    put("a", "top", "shirt", "사이즈\t총장\t어깨\t가슴단면\t소매\n" + "".join(f"{z}\t70\t46\t{c}\t60\n" for z, c in (("S", 48), ("M", 51), ("L", 54), ("XL", 57))))
    put("b", "pants", "slacks", "사이즈\t허리단면\t엉덩이단면\t밑위\t허벅지단면\t밑단단면\t총장\n" + "".join(f"{z}\t{w}\t{w + 14}\t30\t32\t22\t104\n" for z, w in (("S", 34), ("M", 37), ("L", 40), ("XL", 43))))
    who = dict(chest=89., waist=74., hip=94.); U.near(todo, who, 2, L.append); rows = lambda p: [x.split("\t")[0] for x in p.read_text().splitlines()[1:]]
    assert rows(todo / "a/size.txt") == ["M", "L"] and rows(todo / "b/size.txt") == ["M", "L"] and len(rows(src / "a/size.txt")) == 4
    assert min(("S", "M", "L", "XL"), key=lambda z: U.score("top", True, dict(chest=dict(S=48, M=51, L=54, XL=57)[z]), who)) == "L"      # 겉옷은 8cm 더 넉넉해야 한다
    best = lambda fit: min(("S", "M", "L", "XL"), key=lambda z: U.score("top", False, dict(chest=dict(S=48, M=51, L=54, XL=57)[z]), who, fit))
    assert [best(x) for x in ("snug", "relaxed", "oversized")] == ["S", "M", "L"]      # 손님이 고른 핏에 따라 달라진다


def test_one_size_first_then_the_rest(monkeypatch):
    """맞는 사이즈 하나를 먼저 올리고 나머지를 만든다. 그사이 새 손님이 재면 앞 손님의 나머지는 만들지 않는다."""
    import argparse, publish as U
    ns = lambda **k: argparse.Namespace(**{**dict(person="z:f:163:58:89:74:96", member=None, fit="relaxed", outline=None, near=3), **k})
    assert [n.get("near") for n in U.rounds(ns())] == [1, None] and list(U.rounds(ns(near=0))) == [{}] and list(U.rounds(ns(person=None))) == [{}]
    monkeypatch.setattr(U, "member", lambda _: ("z:f:170:60:90:75:97", "snug", None)); assert [n.get("near") for n in U.rounds(ns(member="a@b.c"))] == [1]


def test_사진을_찍은_뒤에_키나_몸무게를_고쳤으면_윤곽을_쓰지_않는다():
    import pipeline as P
    L = dict(levels=[.2 + .05 * i for i in range(20)], frontWidthCm=[30.0] * 20, sideDepthCm=[20.0] * 20); info = dict(sex="female", heightCm=167, weightKg=57.5, age=30)
    row = dict(sex="female", height_cm=167.0, weight_kg=57.5, age=30, photo=dict(info=info, armLengthCm=None, outline=L)); assert U.outline(row) == L
    assert U.outline(dict(row, weight_kg=60.0)) is None and U.outline(dict(row, photo=None)) is None
    assert U.outline(dict(row, photo=dict(info=info, outline=dict(L, levels=[1])))) is None and U.outline(dict(row, photo=dict(info=info, outline=None))) is None
    b = U.person("z:f:167:57:84:70:92"); assert P.body_path(b) != P.body_path(b | dict(outline=L)) != P.body_path(b | dict(outline=dict(L, sideDepthCm=[21.0] * 20)))      # 사진을 다시 찍으면 몸도 새로 만든다


def test_윤곽은_몸통_모양만_바꾸고_팔과_머리는_그대로_둔다():
    import numpy as np
    pytest.importorskip("anny"); from make_body import torso
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False); y = np.arange(0, 1.7, .01); v = np.array([[.15 * np.cos(q), h, .10 * np.sin(q)] for h in y for q in a]); arm = v + [.5, 0, 0]
    line = dict(levels=[.2 + .05 * i for i in range(20)], frontWidthCm=[33.0] * 20, sideDepthCm=[18.0] * 20)
    o = torso(np.vstack([v, arm]), np.r_[np.ones(len(v)), np.zeros(len(arm))], 1.35, .9, line); n = len(v); at = np.abs(v[:, 1] - 1.05) < .005
    assert np.allclose(o[n:], arm) and np.allclose(o[:n][v[:, 1] > 1.35], v[v[:, 1] > 1.35], atol=1e-3)
    w, d = np.ptp(o[:n][at], 0)[[0, 2]]; assert abs(w / d - 33 / 18) < .05      # 사진의 납작한 정도를 따른다


def test_고른_사이즈를_가운데로_옆_사이즈를_고른다():
    assert U.around(["S", "M", "L", "XL"], "M") == ["M", "L", "S", "XL"] and U.around(["S", "M"], "M") == ["M", "S"] and U.tidy_size("S(28)") == "S-28"


def test_다음_손님에게_앞_손님의_옷이_남지_않는다(tmp_path):
    p, i, f = lists(); p["products"][A] = dict(garment=A, bodies=["z"]); p["products"][B] = dict(garment=B, bodies=["f", "z"]); p["bodies"].append(dict(id="z", sex="female", heightCm=165)); i["items"] |= {f"z/{A}_M": {}, f"f/{B}_M": {}}
    i["products"] = [dict(id=A, by=dict(z=["M"]), g="z"), dict(id=B, by=dict(f=["M"], z=["M"]), g="zf")]; i["skirts"] = [dict(id="s", g=["f", "z"]), dict(id="t", g=["z"])]
    (tmp_path / "3d/out").mkdir(parents=True); (tmp_path / "3d/products.json").write_text(json.dumps(p)); (tmp_path / "3d/out/items.json").write_text(json.dumps(i)); U.forget(U.Box(str(tmp_path)), "z", tmp_path)
    P, I = (json.loads((tmp_path / "3d" / n).read_text()) for n in ("products.json", "out/items.json"))
    assert A not in P["products"] and P["products"][B]["bodies"] == ["f"] and "z" not in [b["id"] for b in P["bodies"]] and not [k for k in I["items"] if k[0] == "z"]
    assert [x["id"] for x in I["products"]] == [B] and I["skirts"] == [dict(id="s", g=["f"])]
