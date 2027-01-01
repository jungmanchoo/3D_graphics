"""DB 줄 -> 3D 입력. DB와 네트워크 없이 돈다."""
import json, sys
from pathlib import Path
import pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import from_db as F
from preprocess import Reject, read_sizes, read_top_sizes

M = lambda **k: {a: b if isinstance(b, tuple) else (b, False) for a, b in k.items()}
PANTS = dict(id="p1", name="와이드 팬츠", kind="pants", gender="unisex", fabric="겉감: 면 80%, 폴리에스터 20% / 안감: 폴리에스터 100%", note="",
             colors=[dict(id="c" * 12, name="블랙")], images=[dict(kind="front", color_id=None, url="/f.jpg")],
             sizes={"M(30)": M(waist_flat=(40, True), hip_flat=52, length=104, inseam=75, back_rise=40), "L": M(waist_flat=42.5, hip_flat=54, length=105)})
TOP = dict(PANTS, name="니트", kind="top", sizes={"M": M(length=66, shoulder=50, chest_flat=57.5, sleeve=59)})


@pytest.mark.parametrize("text, want", [
    ("DATABASE_URL=\nPHOTO_BASE=https://x\n", ""), ("DATABASE_URL=  \r\nPHOTO_BASE=https://x\r\n", ""),      # 비워 두면 다음 줄을 읽지 않는다
    ("DATABASE_URL = 'pg://a' \nPHOTO_BASE=https://x\n", "pg://a"), ("PHOTO_BASE=https://x\n", "")])
def test_setting(tmp_path, monkeypatch, text, want):
    monkeypatch.delenv("DATABASE_URL", raising=False); monkeypatch.setattr(F, "ROOT", tmp_path); (tmp_path / ".env").write_bytes(text.encode())
    assert F.setting("DATABASE_URL") == want


def test_pants():
    info, text, notes = F.convert(PANTS); s, _ = read_sizes(text)
    s = {z: {k: v for k, v in d.items() if k != "thigh"} for z, d in s.items()}      # 표에 없는 허벅지는 엉덩이로 추정해 채운다
    assert s == {"M-30": dict(waist=40, hip=52, length=104), "L": dict(waist=42.5, hip=54, length=105)}
    assert info["gender"] == "fm" and info["fabric"] == "cotton" and info["estimated"] == {"M-30": ["허리단면"]}
    assert any("추정한 치수: 허리단면" in n for n in notes)


def test_waist_banding():
    assert F.convert(dict(PANTS, waist_banding="전체"))[0]["waist_banding"] == "전체"
    assert all("waist_banding" not in F.convert(p)[0] for p in (PANTS, dict(PANTS, waist_banding=None), dict(TOP, waist_banding="전체")))


def test_top():
    assert read_top_sizes(F.convert(TOP)[1])[0]["M"]["chest"] == 57.5


@pytest.mark.parametrize("p, why", [
    (dict(PANTS, kind="dress"), "옷 종류"), (dict(PANTS, gender=None), "성별"), (dict(PANTS, sizes={"M": {}}), "치수가 하나도"),
    (dict(PANTS, sizes={"M": M(waist_flat=40, length=104)}), "엉덩이"), (dict(TOP, sizes={"M": M(length=66, shoulder=50, chest_flat=57, sleeve=3)}), "소매"),
    (dict(TOP, name="로고 후드 집업"), "후드"), (dict(TOP, name="니트 가디건"), "가디건"), (dict(PANTS, sizes={"M 1": M(length=1), "M-1": M(length=1)}), "구분")])
def test_reject(p, why):
    with pytest.raises(Reject, match=why): F.convert(p)


@pytest.mark.parametrize("name", ["긴팔 티셔츠", "아치 스웻셔츠", "LOGO T-SHIRT", "sweatshirt", "맨투맨"])
def test_supported_tops(name): F.convert(dict(TOP, name=name))


def test_fabric():
    assert F.shell_fabric("팬츠", "POLYESTER 50%, COTTON 45%, POLYURETHANE 5%") == "poly"
    assert F.shell_fabric("데님 팬츠", "면 100%") == "denim" and F.shell_fabric("팬츠", "") is None


def test_colors():
    two = dict(PANTS, colors=[dict(id="a" * 12, name="A"), dict(id="b" * 12, name="B")], images=[dict(kind="front", color_id="a" * 12, url="a"), dict(kind="front", color_id=None, url="x")])
    assert [(n, f) for n, _, f, _ in F.looks(two)] == [("p1_aaaaaaaa", "a"), ("p1_bbbbbbbb", None)]
    assert F.looks(PANTS) == [("p1", "블랙", "/f.jpg", None)]


def test_failed_photo_keeps_old_folder(tmp_path, monkeypatch):
    import io
    b = io.BytesIO(); Image.new("RGB", (4, 4)).save(b, "PNG"); monkeypatch.setattr(F, "photo", lambda u: (b.getvalue(), ".png")); log = []
    assert F.run([PANTS], tmp_path, log.append) == (1, 0) and sorted(p.name for p in (tmp_path / "p1").iterdir()) == ["front.png", "product.json", "size.txt"]
    def bad(u): raise Reject("사진을 받지 못함")
    monkeypatch.setattr(F, "photo", bad)
    assert F.run([dict(PANTS, name="새 이름")], tmp_path, log.append) == (0, 1) and json.loads((tmp_path / "p1/product.json").read_text())["name"] == "와이드 팬츠" and len(list(tmp_path.iterdir())) == 1


def test_new_and_prune(tmp_path, monkeypatch):
    import io
    b = io.BytesIO(); Image.new("RGB", (4, 4)).save(b, "PNG"); got = []; log = []
    monkeypatch.setattr(F, "photo", lambda u: (got.append(u), (b.getvalue(), ".png"))[1])
    A, B, C = (f"0000000{n}-0000-7000-8000-000000000000" for n in "123"); P = lambda i, u: dict(PANTS, id=i, images=[dict(kind="front", color_id=None, url=u)])
    assert F.run([P(A, "a")], tmp_path, log.append, new=True) == (1, 0)
    assert F.run([P(A, "a"), P(B, "b")], tmp_path, log.append, new=True) == (1, 0) and got == ["a", "b"]      # 있던 옷은 사진도 받지 않는다
    (tmp_path / C).mkdir(); (tmp_path / f"{A}_aaaaaaaa").mkdir(); (tmp_path / "내가만든옷").mkdir()
    assert F.prune([], tmp_path, log.append) == 0 and (tmp_path / C).exists()                                # DB가 비어 보이면 아무것도 지우지 않는다
    assert F.prune([P(A, "a"), P(B, "b")], tmp_path, log.append) == 2 and sorted(x.name for x in tmp_path.iterdir()) == [A, B, "내가만든옷"]


def test_겉옷은_상의처럼_만들고_두꺼운_겉옷은_건너뛴다():
    info = F.convert(dict(TOP, kind="outer", name="wool harrington jacket"))[0]; assert info["category"] == "top"
    for name in ("덕다운 점퍼", "padded jacket", "쉐르파 자켓", "후드 자켓"):
        with pytest.raises(Reject): F.convert(dict(TOP, kind="outer", name=name))


def test_photo_from_s3(tmp_path, monkeypatch):
    """사이트가 로그인을 물을 때는 aws CLI로 S3에서 사진을 받는다."""
    import io, pytest, from_db as D
    from PIL import Image
    b = io.BytesIO(); Image.new("RGB", (4, 4)).save(b, "JPEG"); (tmp_path / "a b.jpg").write_bytes(b.getvalue())
    aws = tmp_path / "aws"; aws.write_text(f'#!/bin/sh\n[ "$4" = "s3://통/original/photos/옷/a b.jpg" ] && cat "{tmp_path}/a b.jpg" || {{ echo 없음 >&2; exit 1; }}\n'); aws.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin"); monkeypatch.setenv("PHOTO_BASE", "s3://통/original/photos")
    assert D.photo("/photos/옷/a%20b.jpg") == (b.getvalue(), ".jpg")
    with pytest.raises(D.Reject): D.photo("/photos/없는것.jpg")


def test_zip_tee_waits_for_a_person_and_leggings_stop():
    """20벌 시험에서 반집업 티셔츠가 앞이 다 열린 재킷으로 통과했고, 레깅스는 띠만 남았다."""
    t = "사이즈\t총장\t어깨\t가슴단면\t소매\nM\t70\t46\t55\t60\n"; ask = lambda n: any("반집업인지" in x for x in read_top_sizes(t, False, n)[1])
    assert ask("남성 기본형 집업 티셔츠") and not ask("반집업 티셔츠") and not ask("wool sport zip-up jacket") and not ask("기본 티셔츠")
    p = dict(id="x", kind="pants", name="여성 클라이밍 릿지 레깅스", gender="female", fabric="", note="", sizes={"M": dict(waist_flat=(30., False), hip_flat=(40., False), length=(90., False))}, colors=[], images=[])
    with pytest.raises(Reject, match="레깅스"): F.convert(p)
