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
