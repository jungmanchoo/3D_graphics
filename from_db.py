"""서비스 DB의 상품을 3D 입력 폴더(products_db/)로 바꾼다. DB는 읽기만 한다.

  python from_db.py <상품번호> [<상품번호> ...]    고른 상품만
  python from_db.py --new                         판매 중인 옷 가운데 아직 폴더가 없는 것만
  python from_db.py --all                         판매 중인 바지, 상의, 치마 전부. 바뀐 치수와 사진도 다시 받고, 판매가 끝난 옷의 폴더는 지운다
  python pipeline.py --store store_db sync --products products_db    이어서 3D 만들기

.env에 적을 값
  DATABASE_URL=postgresql://계정:비밀번호@주소:5432/이름
  PHOTO_BASE=https://주소        사진 주소가 /photos/...처럼 앞부분 없이 저장되어 있을 때만. 사이트가 로그인을 물으면 s3://버킷/original/photos

3D로 만들 수 없는 옷은 건너뛰고 까닭을 알린다. 없는 치수를 지어내지 않는다.
"""
import argparse, io, json, os, re, shutil, subprocess, sys, tempfile, urllib.request, uuid
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit
from PIL import Image
from preprocess import Reject, read_sizes, read_skirt_sizes, read_top_sizes

ROOT = Path(__file__).resolve().parent
GENDER = dict(female="f", male="m", unisex="fm")
# garment_part -> size.txt의 부위 이름. DB의 _flat은 이미 단면이다
PARTS = dict(pants=dict(waist_flat="허리단면", hip_flat="엉덩이단면", front_rise="밑위", thigh_flat="허벅지단면", hem_flat="밑단단면", length="총장"),
             top=dict(length="총장", shoulder="어깨", chest_flat="가슴단면", sleeve="소매", hem_flat="밑단단면"),
             skirt=dict(waist_flat="허리단면", hip_flat="엉덩이단면", hem_flat="밑단단면", length="총장"))
# 상의로 등록되지만 top_pipeline이 아직 만들 수 없는 옷 (README의 한계)
OUTER_UNSUPPORTED = r"패딩|다운|구스|덕다운|puffer|padded|padding|\bdown\b|인슐레이션|insulat|무스탕|시어링|shearling|퍼\b|\bfur\b|플리스|fleece|쉐르파|sherpa|베스트|\bvest\b|케이프|판초"     # 두께가 있거나 털이 있는 겉옷은 납작해 보인다
PANTS_UNSUPPORTED = r"레깅스|leggings?\b|타이즈|\btights\b"     # 몸에 붙게 늘어나는 바지는 천이 뭉개져 띠만 남는다
UNSUPPORTED = r"후드|후디|hood|가디건|카디건|cardigan|블라우스|blouse"
EXT = dict(JPEG=".jpg", PNG=".png", WEBP=".webp")


def setting(name):
    """환경 변수, 없으면 .env에서 읽는다."""
    if os.environ.get(name): return os.environ[name]
    f = ROOT / ".env"; m = re.search(rf"^\s*{name}\s*=[ \t]*(.*?)\s*$", f.read_text(encoding="utf-8"), re.M) if f.exists() else None
    return m[1].strip("\"'") if m else ""


# ---------- DB ----------
def connect():
    import psycopg
    from psycopg.rows import dict_row
    url = setting("DATABASE_URL")
    if not url: sys.exit(".env에 DATABASE_URL이 없음")
    u = urlsplit(url); url = urlunsplit(u._replace(query=urlencode([(k, v) for k, v in parse_qsl(u.query) if k != "schema"])))   # schema는 Prisma만 쓰는 값
    try:
        db = psycopg.connect(url, connect_timeout=10, row_factory=dict_row)
    except psycopg.Error as e:
        sys.exit(f"DB에 접속하지 못함: {e}")
    db.read_only = True                                   # 실수로도 쓰지 못하게 한다
    return db


def fetch(db, ids=None, review=False):
    """상품마다 dict(id, name, kind, gender, fabric, note, waist_banding, colors, images, sizes). ids가 없으면 판매 중인 바지, 상의, 치마 전부.
    waist_banding(허리 고무줄: 전체/일부/없음) 열이 아직 없는 DB에서는 None이다."""
    where = "id = any(%s)" if ids else f"status::text in ({"'selling', 'review'" if review else "'selling'"}) and kind::text in ('pants', 'top', 'outer', 'skirt')"
    P = {p["id"]: dict(p, colors=[], images=[], sizes={}) for p in db.execute(
        f"select id::text, name, kind::text, gender::text, fabric, note, to_jsonb(products)->>'waist_banding' waist_banding from products where {where} order by id", [ids] if ids else None)}
    for c in db.execute("select id::text, product_id::text pid, name from product_colors where product_id = any(%s::uuid[]) order by sort_order, id", [list(P)]):
        P[c["pid"]]["colors"].append(c)
    for i in db.execute("select product_id::text pid, color_id::text, kind::text, url from product_images where product_id = any(%s::uuid[]) order by sort_order, id", [list(P)]):
        P[i["pid"]]["images"].append(i)
    for m in db.execute("""select s.product_id::text pid, s.label, m.part::text, m.cm, m.is_estimated from product_sizes s
                           left join garment_measurements m on m.size_id = s.id where s.product_id = any(%s::uuid[]) order by s.sort_order, s.id""", [list(P)]):
        d = P[m["pid"]]["sizes"].setdefault(m["label"], {})
        if m["part"]: d[m["part"]] = (m["cm"], m["is_estimated"])
    return list(P.values())


# ---------- 바꾸기 ----------
def shell_fabric(name, text):
    """겉감에서 비율이 가장 큰 소재로 원단을 정한다. 안감이나 조금 섞인 소재에 끌려가지 않게 한다. 비율이 없으면 None(preprocess가 정함)."""
    if re.search("데님|denim|청바지|jean", f"{name} {text}", re.I): return "denim"
    s = re.split(r"겉감\s*\d*\)?", text, maxsplit=1)[-1]; s = re.split("겉감|안감|배색|충전재|주머니감|포켓감|속감|부자재|lining|padding", s, flags=re.I)[0]; n = dict(cotton=0., poly=0.)
    for a, x in re.findall(r"([A-Za-z가-힣]+)\s*[:(]?\s*(\d+(?:\.\d+)?)\s*%", s): n["cotton" if re.search("면|코튼|cotton|린넨|linen|마$", a, re.I) else "poly"] += float(x)
    return max(n, key=n.get) if any(n.values()) else None


def convert(p):
    """상품 하나 -> (product.json 내용, size.txt 글, 메모). 만들 수 없으면 Reject."""
    kind = p["kind"]
    if kind == "outer":                                   # 재킷과 점퍼는 상의와 같은 방법으로 만든다
        if m := re.search(OUTER_UNSUPPORTED, p["name"], re.I): raise Reject(f"아직 만들 수 없는 겉옷: {m[0]}")
        kind = "top"
    if kind not in PARTS: raise Reject(f"아직 만들 수 없는 옷 종류: {kind}")
    if kind == "top" and (m := re.search(UNSUPPORTED, p["name"], re.I)): raise Reject(f"아직 만들 수 없는 상의: {m[0]}")
    if kind == "pants" and (m := re.search(PANTS_UNSUPPORTED, p["name"], re.I)): raise Reject(f"아직 만들 수 없는 바지: {m[0]}")
    if p["gender"] not in GENDER: raise Reject("성별이 비어 있음")
    parts = PARTS[kind]; sizes, guess, notes = {}, {}, []
    for label, d in p["sizes"].items():
        d = {k: d[k] for k in parts if k in d}
        if not d: notes.append(f"{label} 사이즈는 치수가 없어 뺌"); continue
        z = re.sub(r"inch|인치|\bin\b", "", label, flags=re.I); z = re.sub(r"[^\w.]+", "-", z).strip("-")   # 표를 나누는 글자와 단위로 읽히는 글자를 없앤다
        if not z or z in sizes: raise Reject(f"사이즈 이름을 구분할 수 없음: {label}")
        sizes[z] = {k: v for k, (v, _) in d.items()}; guess[z] = [parts[k] for k, (_, e) in d.items() if e]
    if not sizes: raise Reject("치수가 하나도 없음")
    use = [k for k in parts if any(k in d for d in sizes.values())]
    text = "\n".join(["\t".join(["사이즈", *(parts[k] for k in use)])] + ["\t".join([z, *(f"{d[k]:g}" if k in d else "" for k in use)]) for z, d in sizes.items()]) + "\n"
    notes += (read_sizes(text) if kind == "pants" else read_skirt_sizes(text) if kind == "skirt" else read_top_sizes(text, False, p["name"]))[1]       # 필수 치수와 범위는 3D 단계와 같은 규칙으로 본다
    guess = {z: g for z, g in guess.items() if g}
    if guess: notes.append("추정한 치수: " + "·".join(dict.fromkeys(x for g in guess.values() for x in g)))
    info = dict(name=p["name"], category=kind, gender=GENDER[p["gender"]], material=p["fabric"], note=p["note"], source_id=p["id"], estimated=guess)
    if kind == "pants" and p.get("waist_banding"): info["waist_banding"] = p["waist_banding"]
    if f := shell_fabric(p["name"], p["fabric"]): info["fabric"] = f
    return info, text, notes


def looks(p):
    """색마다 (폴더 이름, 색 이름, 앞면 주소, 뒷면 주소). 색이 하나면 폴더 이름은 상품 번호다."""
    out = []; C = p["colors"] or [dict(id=None, name="")]; many = len(C) > 1
    for c in C:
        # 색이 여럿인데 어느 색인지 모르는 사진은 쓰지 않는다. 다른 색의 옷이 될 수 있다
        u = {k: next((i["url"] for i in p["images"] if i["kind"] == k and (i["color_id"] == c["id"] or not many)), None) for k in ("front", "back")}
        out.append((f"{p['id']}_{c['id'][-8:]}" if many else p["id"], c["name"], u["front"], u["back"]))
    return out


def photo(url):
    """사진 주소 -> (내용, 확장자)."""
    base = setting("PHOTO_BASE")
    if not urlsplit(url).scheme and not base: raise Reject(f"사진 주소에 앞부분이 없음({url.split('/')[1] if '/' in url else ''}/...): .env에 PHOTO_BASE를 적어 주세요")
    if base and base.startswith("s3://"): b = from_s3(base, url)
    else: b = from_web(urljoin(base, url))
    try: kind = Image.open(io.BytesIO(b)).format
    except OSError as e: raise Reject(f"사진을 읽지 못함: {e}")
    if kind not in EXT: raise Reject(f"읽을 수 없는 사진 형식: {kind}")
    return b, EXT[kind]


def from_s3(base, url):
    """사이트는 로그인해야 사진을 준다. PHOTO_BASE가 s3://버킷/original/photos이면 aws CLI의 로그인으로 S3에서 바로 받는다."""
    path = unquote(urlsplit(url).path); key = path.split("photos/", 1)[-1].lstrip("/")
    r = subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{base.rstrip('/')}/{key}", "-"], capture_output=True)
    if r.returncode: raise Reject(f"S3에서 사진을 받지 못함: {r.stderr.decode(errors='replace').strip()[-160:]}")
    return r.stdout


def from_web(url):
    if urlsplit(url).scheme not in ("http", "https"): raise Reject("사진 주소가 http가 아님")
    try:
        with urllib.request.urlopen(url, timeout=30) as r: return r.read()
    except OSError as e:
        raise Reject(f"사진을 받지 못함: {e}" + (". 사이트가 로그인을 물으면 PHOTO_BASE를 s3://버킷/original/photos로 적어 주세요" if getattr(e, "code", 0) == 401 else ""))


def save(folder, info, text, front, back):
    """다 받은 뒤에만 제 이름을 얻는다. 중간에 실패하면 전에 만든 폴더가 그대로 남는다."""
    files = {"product.json": json.dumps(info, ensure_ascii=False, indent=2).encode(), "size.txt": text.encode()}
    for n, u in (("front", front), ("back", back)):
        if u: b, ext = photo(u); files[n + ext] = b
    folder.parent.mkdir(parents=True, exist_ok=True); t = Path(tempfile.mkdtemp(prefix=".tmp_", dir=folder.parent))
    try:
        for n, b in files.items(): (t / n).write_bytes(b)
        t.chmod(0o755); shutil.rmtree(folder, ignore_errors=True); os.replace(t, folder)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def prune(products, out, log=print):
    """판매 목록에 없는 상품의 폴더를 지운다. 다음 sync가 그 옷을 내린다. 상품번호로 된 폴더만 건드린다."""
    keep = {p["id"]: {x[0] for x in looks(p)} for p in products}; gone = []
    if not keep: log("판매 중인 옷이 0벌이라 폴더를 지우지 않음: DB를 확인해 주세요"); return 0
    for f in sorted(out.iterdir()) if out.exists() else []:
        m = re.fullmatch(r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(?:_[0-9a-f]{8})?", f.name)
        if m and f.is_dir() and f.name not in keep.get(m[1], ()): gone.append(f)
    for f in gone: shutil.rmtree(f); log(f"지움   {f.name}: 판매 중이 아니거나 없어진 색")
    return len(gone)


def run(products, out, log=print, new=False):
    """(만든 폴더 수, 건너뛴 수). new면 이미 있는 폴더는 사진도 받지 않고 그대로 둔다."""
    made = skipped = 0
    for p in products:
        todo = [x for x in looks(p) if not (new and (out / x[0]).exists())]
        if not todo: continue
        try:
            info, text, notes = convert(p)
        except Reject as e:
            log(f"건너뜀 {p['id']} {p['name']}: {e}"); skipped += 1; continue
        for name, color, front, back in todo:
            who = f"{name} {p['name']}" + (f" ({color})" if color else "")
            try:
                if not front: raise Reject("옷만 나온 앞면 사진이 없음")
                save(out / name, dict(info, color=color), text, front, back)
            except Reject as e:
                log(f"건너뜀 {who}: {e}"); skipped += 1; continue
            made += 1; log(f"만듦   {who}" + "".join(f"\n         - {n}" for n in notes + ([] if back else ["뒷면 사진이 없어 앞면을 씀"])))
    return made, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", metavar="상품번호"); ap.add_argument("--all", action="store_true", help="판매 중인 바지, 상의, 치마 전부. 판매가 끝난 옷의 폴더는 지움"); ap.add_argument("--review", action="store_true", help="아직 확인 전(review)인 상품도 함께"); ap.add_argument("--new", action="store_true", help="아직 폴더가 없는 옷만"); ap.add_argument("--out", type=Path, default=ROOT / "products_db"); a = ap.parse_args()
    if bool(a.ids) + a.all + a.new != 1: ap.error("상품번호, --new, --all 중 하나만 쓰세요")
    try: ids = [uuid.UUID(i) for i in a.ids]
    except ValueError: ap.error("상품번호는 products.id(UUID)여야 함")
    with connect() as db: products = fetch(db, ids, a.review)
    for i in {str(i) for i in ids} - {p["id"] for p in products}: print(f"건너뜀 {i}: DB에 없는 상품")
    made, skipped = run(products, a.out, new=a.new); gone = prune(products, a.out) if a.all else 0
    print(f"\n만든 폴더 {made}개, 건너뜀 {skipped + len(set(ids)) - (len(products) if ids else 0)}개" + (f", 지운 폴더 {gone}개" if a.all else "") + f" -> {a.out}")
    return 0 if made or a.new else 1                      # 새 옷이 없는 것은 실패가 아니다


if __name__ == "__main__":
    sys.exit(main())
