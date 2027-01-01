"""DB에 올라온 옷을 3D로 만들고 착용감까지 계산해 사이트에 올린다.

    python publish.py --s3 s3://버킷/original/photos                새 옷만 한 번
    python publish.py --s3 s3://버킷/original/photos --watch 10     10분마다 새 옷을 찾아 되풀이
    python publish.py --s3 s3://버킷/original/photos --person z:f:167:57:84:70:92    손님 치수로 만든 몸에 입히기
    python publish.py --s3 s3://버킷/original/photos --member 이메일 --only 상품번호 --no-comfort --watch 0.1    회원이 체형을 재면 저절로
    python publish.py --s3 s3://버킷/original/photos --quick        착용감을 서기와 앉기만 계산(시간이 절반쯤)
    python publish.py --s3 s3://버킷/original/photos --member 이메일 --near 3        맞는 사이즈 하나를 먼저 올리고, 이어서 옆 사이즈까지 3개
    python publish.py --s3 s3://버킷/original/photos --member 이메일 --live        손님이 체형을 재면 몸을, 사이즈를 고르면 그 옷을 바로 만들기
    python publish.py --s3 ./어느폴더 --no-db                       S3 대신 폴더에 올려 보기(시험용)

순서: from_db.py(사진과 치수) -> pipeline.py sync(옷 만들기) -> 3D와 목록 올리기 -> comfort/shop.py(착용감) -> 착용감 올리기.
이미 만든 옷과 이미 올린 파일, 사이트에 이미 3D가 있는 상품은 건너뛴다. "확인 필요"로 멈춘 옷은 눈으로 보고 `--ok 상품번호`를 붙여야 올라간다.
목록은 올리기 바로 전에 내려받아 새 옷만 더한다. 다른 팀원이 올린 옷은 지우지 않는다. AWS 로그인은 aws CLI의 것을 쓴다.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import pipeline as P
from preprocess import Reject, read_sizes, read_skirt_sizes, read_top_sizes

ROOT = Path(__file__).resolve().parent
OUTER = re.compile(r"jacket|blazer|coat|jumper|parka|trucker|재킷|자켓|점퍼|코트|무스탕|블레이저", re.I)
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SEX = dict(f="female", m="male")
short = lambda z: re.sub(r"-\d+$", "", z)          # 사이트는 "S(28)"을 3D 목록에서 "S"로 찾는다


class Box:
    """파일을 두는 곳. s3://로 시작하면 S3이고, 아니면 내 컴퓨터의 폴더다."""
    def __init__(self, where): self.s3 = where.startswith("s3://"); self.at = where.rstrip("/")

    def put(self, src, name):
        if self.s3: subprocess.run(["aws", "s3", "cp", "--only-show-errors", str(src), f"{self.at}/{name}"], check=True)
        else: p = Path(self.at) / name; p.parent.mkdir(parents=True, exist_ok=True); shutil.copy(src, p)

    def get(self, name, tmp):
        """목록을 읽는다. 읽지 못하면 멈춘다. 빈 목록으로 알고 덮어쓰면 있던 옷이 모두 사라진다."""
        src = Path(self.at) / name
        if self.s3: src = tmp / "now.json"; subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{self.at}/{name}", str(src)], check=True)
        return json.loads(src.read_text(encoding="utf-8"))


def tidy(out):
    """사이즈 이름을 사이트가 찾는 이름으로 줄인다. 줄이면 겹치는 옷은 그대로 둔다."""
    D = json.loads((out / "items.json").read_text(encoding="utf-8"))
    for p in D["products"]:
        if len({short(z) for z in p["sizes"]}) < len(p["sizes"]): continue
        for b, sizes in p["by"].items():
            for z in sizes:
                a, c = f"{b}/{p['id']}_{z}", f"{b}/{p['id']}_{short(z)}"
                if a == c: continue
                os.replace(out / f"{a}.glb", out / f"{c}.glb"); D["items"][c] = dict(D["items"].pop(a), sku=c.split("/", 1)[1])
        p["sizes"] = [short(z) for z in p["sizes"]]; p["by"] = {b: [short(z) for z in s] for b, s in p["by"].items()}
    for k in D["skirts"]:                                # 치마는 3D 파일 대신 재단 치수가 사이즈마다 있다
        if len({short(z) for z in k["sizes"]}) < len(k["sizes"]): continue
        for b in k["g"]:
            for z in k["sizes"]:
                a, c = f"{b}/{k['id']}_{z}", f"{b}/{k['id']}_{short(z)}"
                if a != c and a in D["items"]: D["items"][c] = dict(D["items"].pop(a), sku=c.split("/", 1)[1])
        k["sizes"] = [short(z) for z in k["sizes"]]; k["cut"] = {short(z): v for z, v in k["cut"].items()}
    (out / "items.json").write_text(json.dumps(D, ensure_ascii=False), encoding="utf-8"); return D


def extra(bodies):
    """손님 몸처럼 나중에 더한 체형. 같은 글자로 다시 올리면 새 몸으로 바꾼다."""
    return {b["id"] for b in bodies if b["id"] not in SEX}


def join(old, new, mine):
    """같은 옷에 다른 체형으로 만든 것이 있으면 남긴다."""
    if not old or "by" not in old: return new
    by = {b: z for b, z in old["by"].items() if b not in mine} | new["by"]; return dict(new, by=by, g="".join(sorted(by, reverse=True)), sizes=list(dict.fromkeys([z for s in by.values() for z in s])))


def person(text):
    """"z:f:167:57:84:70:92" -> 손님 체형. 뒤의 셋(가슴, 허리, 엉덩이)은 비워도 된다."""
    i, sex, *n = text.split(":"); n = [float(x) if x else None for x in n] + [None] * 5
    if not re.fullmatch("[a-z]", i) or i in "fmk" or sex not in SEX or not n[0] or not n[1]: raise ValueError("--person은 글자:성별(f/m):키:몸무게:가슴:허리:엉덩이 꼴. 글자는 f, m, k가 아닌 소문자 하나")
    return dict(id=i, wears=sex, label="손님 체형", gender=int(sex == "f"), height=n[0], weight=n[1], **{k: v for k, v in zip(("chest", "waist", "hip"), n[2:5]) if v})


BODY = """select p.sex::text sex, p.height_cm, p.weight_kg, p.age, p.preference::text fit,
    (select json_object_agg(part, cm) from (select distinct on (part) part::text part, cm from body_measurements where user_id = p.user_id and source in ('tape', 'photo') order by part, (source = 'tape') desc) m) cm
    from body_profiles p join users u on u.id = p.user_id where u.email = %s"""


PHOTO = "select p.photo_only photo from body_profiles p join users u on u.id = p.user_id where u.email = %s"


def member(email, letter="z"):
    """회원이 저장한 치수 -> (--person에 넣는 글, 고른 핏, 사진에서 잰 윤곽). 줄자로 잰 값을 사진으로 잰 값보다 먼저 쓴다. 치수를 화면에 적지 않는다."""
    from from_db import connect
    with connect() as db: p = db.execute(BODY, [email]).fetchone()
    if not p: raise ValueError("그 이메일의 회원이 없거나 체형을 아직 저장하지 않음")
    try:
        with connect() as db: p = dict(p, **(db.execute(PHOTO, [email]).fetchone() or {}))
    except Exception as e: print(f"몸     사진에서 잰 윤곽을 읽지 못해 둘레만 씀 ({type(e).__name__})", flush=True)      # 윤곽이 없어도 옷은 입힌다
    cm = p["cm"] or {}; g = lambda v: f"{v:g}" if v else ""
    return ":".join([letter, p["sex"][0], g(p["height_cm"]), g(p["weight_kg"]), *(g(cm.get(k)) for k in ("chest_girth", "waist_girth", "hip_girth"))]), p.get("fit") or "relaxed", outline(p)


def outline(p):
    """사진에서 잰 몸통의 너비와 두께 20곳. 사진을 찍은 뒤에 키나 몸무게를 고쳤거나 모양이 틀리면 쓰지 않는다."""
    s = p.get("photo") or {}; i, o = s.get("info") or {}, s.get("outline") or {}; L = [o.get(k) for k in ("levels", "frontWidthCm", "sideDepthCm")]
    if (i.get("sex"), i.get("heightCm"), i.get("weightKg"), i.get("age")) != (p["sex"], p["height_cm"], p["weight_kg"], p.get("age")): return None
    if not all(isinstance(x, list) and len(x) == 20 and all(isinstance(v, (int, float)) and v > 0 for v in x) for x in L): return None
    return dict(zip(("levels", "frontWidthCm", "sideDepthCm"), L))


def alias(D, linked, out):
    """이미 다른 번호의 3D로 이어진 상품은 그 번호로 바꾼다. 그래야 있던 옷에 체형만 더해진다."""
    for p in D["products"]:
        g = linked.get(p["id"][:36], {}).get("garment", p["id"])
        if g == p["id"]: continue
        for b, sizes in p["by"].items():
            for z in sizes:
                a, c = f"{b}/{p['id']}_{z}", f"{b}/{g}_{z}"; os.replace(out / f"{a}.glb", out / f"{c}.glb"); D["items"][c] = dict(D["items"].pop(a), sku=f"{g}_{z}")
        p["id"] = g
    for s in D["skirts"]:
        g = linked.get(s["id"][:36], {}).get("garment", s["id"])
        if g == s["id"]: continue
        for k in [k for k in D["items"] if k.split("/", 1)[1].rsplit("_", 1)[0] == s["id"]]: c = k.replace(s["id"], g); D["items"][c] = dict(D["items"].pop(k), sku=c.split("/", 1)[1])
        s["id"] = s["on"] = g
    (out / "items.json").write_text(json.dumps(D, ensure_ascii=False), encoding="utf-8"); return D


def merge(D, bodies, products, items, fitting):
    """세 목록에 새 옷을 더한다. 같은 옷은 새것으로 바꾸고 나머지는 건드리지 않는다. 더한 옷의 번호를 돌려준다."""
    new = {p["id"] for p in D["products"]} | {s["id"] for s in D["skirts"]}; mine = {k.split("/", 1)[0] for k in D["items"]}; old = {p["id"]: p for p in items["products"]}; link = {v["garment"]: k for k, v in products["products"].items()}
    for k in [k for k in items["items"] if k.split("/", 1)[0] in mine and k.split("/", 1)[1].rsplit("_", 1)[0] in new]: del items["items"][k]
    items["products"] = [p for p in items["products"] if p["id"] not in new] + [join(old.get(p["id"]), p, mine) for p in D["products"]]
    was = {s["id"]: s for s in items.get("skirts", [])}
    items["skirts"] = [s for s in was.values() if s["id"] not in new] + [dict(s, g=sorted((set(was[s["id"]]["g"]) - mine) | set(s["g"])), sizes=list(dict.fromkeys([*was[s["id"]]["sizes"], *s["sizes"]])), cut=was[s["id"]]["cut"] | s["cut"]) if s["id"] in was else s for s in D["skirts"]]
    items["items"].update(D["items"])
    have = {b["id"] for b in products["bodies"]}; used = set()
    for p in [dict(id=p["id"], b=sorted(p["by"])) for p in D["products"]] + [dict(id=s["id"], b=s["g"]) for s in D["skirts"]]:
        if p["id"] in link:                                 # 이미 이어진 옷에는 체형만 더한다
            g = products["products"][link[p["id"]]]; g["bodies"] = [b for b in g["bodies"] if b not in mine] + p["b"]; used |= set(p["b"]); continue
        m = UUID.match(p["id"])
        if not m or not p["b"]: continue
        if p["id"] != m[0] and products["products"].get(m[0], {}).get("garment", p["id"]) not in new: continue      # 색이 여럿이면 먼저 올린 색을 지킨다
        if products["products"].get(m[0], {}).get("garment") in new - {p["id"]}: continue
        products["products"][m[0]] = dict(garment=p["id"], bodies=p["b"]); used |= set(p["b"])
    here = {b["id"]: dict(id=b["id"], sex=SEX[b.get("wears", b["id"])], heightCm=b["height"]) for b in bodies if b["id"] in used}
    products["bodies"] = [here.pop(b["id"], b) if b["id"] in extra(bodies) else b for b in products["bodies"]] + [v for k, v in here.items() if k not in have]
    items["bodies"] = [b for b in items.get("bodies", []) if b[0] not in extra(bodies)] + [[b["id"], b["label"]] for b in bodies if b["id"] in extra(bodies)]
    fitting["outer"] = fitting.get("outer", []) + [p["id"] for p in D["products"] if p["kind"] == "top" and OUTER.search(p["name"]) and p["id"] not in fitting.get("outer", [])]
    return new


def fresh(src, linked, to, every=False, only=(), both=False):
    """아직 사이트에 3D가 없는 상품의 폴더만 모은다. 다른 방법으로 이미 연결한 옷을 새로 만들어 바꾸지 않는다."""
    shutil.rmtree(to, ignore_errors=True); to.mkdir(parents=True)
    for d in sorted(src.iterdir()) if src.exists() else []:
        if not d.is_dir() or d.name.startswith("."): continue
        m = UUID.match(d.name); g = linked.get(m[0], {}).get("garment") if m else None
        if only and not (m and m[0] in only) or not (every or g is None or UUID.match(g)): continue
        if not both: (to / d.name).symlink_to(d, target_is_directory=True); continue
        shutil.copytree(d, to / d.name); f = to / d.name / "product.json"; j = json.loads(f.read_text(encoding="utf-8")); f.write_text(json.dumps(dict(j, gender="fm"), ensure_ascii=False), encoding="utf-8")
    return to


EASE = dict(snug=(7, 5), relaxed=(14, 10), oversized=(22, 16))       # 손님이 고른 핏마다 옷이 몸보다 얼마나(cm) 커야 하는지: 가슴, 엉덩이. fit-rules.ts의 chestTarget, hipTarget


def score(kind, outer, size, who, fit="relaxed"):
    """작을수록 잘 맞는다. 사이트가 추천 사이즈를 고르는 식(web/src/features/fit/fit-rules.ts의 measureFit)과 같아야 화면의 추천과 만든 사이즈가 맞는다."""
    if kind == "top": e = 2 * size["chest"] - who["chest"] - 8 * outer; return abs(e - EASE[fit][0]) + 50 * (e < 3)
    w = 2 * size["waist"] - who["waist"]; h = 2 * size["hip"] - who["hip"] if "hip" in size and who.get("hip") else None
    return 2 * abs(w - .5) + (0 if h is None else abs(h - EASE[fit][1])) + 50 * (w < -2 or w >= 8 or (h is not None and h < 1))


tidy_size = lambda z: re.sub(r"[^\w.]+", "-", z).strip("-")      # 사이트의 "S(28)"을 폴더의 "S-28"로. from_db.py와 같은 규칙


def line_of(d):
    """폴더의 사이즈를 작은 것부터. (종류, 상품 정보, 사이즈 이름들, 치수). 읽지 못하면 None이고, 까닭은 pipeline.py가 알린다."""
    info = json.loads((d / "product.json").read_text(encoding="utf-8")); kind = info.get("category"); text = (d / "size.txt").read_text(encoding="utf-8")
    try: sizes = (read_top_sizes(text, False, info["name"]) if kind == "top" else read_skirt_sizes(text) if kind == "skirt" else read_sizes(text))[0]
    except Reject: return None
    return kind, info, sorted(sizes, key=lambda z: sizes[z]["chest" if kind == "top" else "waist"]), sizes


def keep(d, sizes, log=print):
    """치수표에 이 사이즈만 남긴다. 받아 둔 원본은 그대로 둔다."""
    head, *rows = (d / "size.txt").read_text(encoding="utf-8").splitlines(); rows = [x for x in rows if tidy_size(x.split("\t")[0]) in sizes]
    if len(rows) != len(sizes): log(f"사이즈 {d.name}: 치수표를 줄이지 못해 모두 만듦"); return
    if d.is_symlink(): src = d.resolve(); d.unlink(); shutil.copytree(src, d)
    (d / "size.txt").write_text("\n".join([head, *rows]) + "\n", encoding="utf-8"); log(f"사이즈 {d.name}: {', '.join(sizes)}만 만듦")


def near(todo, who, n, log=print, fit="relaxed"):
    """몸에 가장 맞는 사이즈부터 n개만 남긴다. 나머지까지 입히면 손님이 그만큼 더 기다린다."""
    for d in sorted(todo.iterdir()):
        got = line_of(d)
        if not got: continue
        kind, info, line, sizes = got
        if len(sizes) <= n or not who.get("chest" if kind == "top" else "waist"): continue
        outer = bool(OUTER.search(info["name"])); b = line.index(min(line, key=lambda z: score(kind, outer, sizes[z], who, fit)))
        keep(d, around(line, line[b])[:n], log)


def around(line, z):
    """고른 사이즈, 한 치수 큰 것, 한 치수 작은 것 순서"""
    b = line.index(z); return sorted(line, key=lambda y: (abs(line.index(y) - b), line.index(y) < b))


def send(box, out, names, state, log):
    """전에 올린 것과 내용이 같은 파일은 건너뛴다."""
    n = 0
    for name in names:
        f = out / name; h = hashlib.sha256(f.read_bytes()).hexdigest()
        if state.get(name) == h: continue
        box.put(f, f"3d/out/{name}"); state[name] = h; n += 1
    if n: log(f"올림   파일 {n}개")
    return n


def under(box, at=ROOT / "under", log=print):
    """상의는 바지 위에 만든다. 받쳐 입는 바지의 사진은 저작권 때문에 GitHub에 없으니, 없으면 3d/under/에서 받는다."""
    for name in ("adult/front.png", "adult/back.png", "big/front.png", "kid/front.png"):
        f = at / name
        if f.is_file(): continue
        t = f.with_suffix(".tmp"); src = f"{box.at}/3d/under/{name}"
        if box.s3: ok = subprocess.run(["aws", "s3", "cp", "--only-show-errors", src, str(t)], capture_output=True).returncode == 0
        else: ok = Path(src).is_file() and bool(shutil.copy(src, t))
        if ok: os.replace(t, f); log(f"받음   받쳐 입는 바지 사진 {name}")
        else: t.unlink(missing_ok=True); log(f"없음   받쳐 입는 바지 사진 {name}: 상의를 만들지 못할 수 있음")


def once(a, log=print):
    py = sys.executable; run = lambda *c: subprocess.run([py, *map(str, c)], cwd=ROOT, check=True)
    work = a.out; work.mkdir(parents=True, exist_ok=True); note = work / "published.json"; state = json.loads(note.read_text()) if note.is_file() else {}; box = Box(a.s3); save = lambda: note.write_text(json.dumps(state)); t0 = time.time()
    if not a.no_db: run("from_db.py", "--new", *(["--review"] if a.review else []), "--out", a.products)
    under(box, log=log)
    linked = box.get("3d/products.json", work)["products"]; todo = fresh(a.products, linked, work / "todo", a.again or bool(a.person), a.only.split(",") if a.only else (), a.both)
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8")); cfg["bodies"] = bodies = [person(a.person) | (dict(outline=a.outline) if a.outline else {})] if a.person else [b for b in cfg["bodies"] if b["id"] in SEX]; (work / "config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")      # 아동 체형은 아직 사이트에 없다
    pick = getattr(a, "pick", None)
    if pick:                                              # 손님이 고른 옷과 색, 사이즈만
        for d in list(todo.iterdir()):
            if d.name != pick[0]: d.unlink() if d.is_symlink() else shutil.rmtree(d)
            else: keep(d, pick[1], log)
    elif a.near and a.person: near(todo, bodies[0], a.near, log, a.fit)
    pipe = ("pipeline.py", "--store", a.store, "--config", work / "config.json")
    subprocess.run([py, *map(str, (*pipe, "sync", "--products", todo, "--jobs", a.jobs))], cwd=ROOT)      # 한 벌이 실패해도 나머지는 올린다
    st = P.Store(a.store); wait = [p for p in st.products() if p["state"] == "review"]; ok = set(a.ok.split(",")) if a.ok else set()
    for p in [p for p in wait if a.ok == "all" or p["id"] in ok]: run(*pipe, "approve", p["id"])
    for p in st.products():
        if p["state"] in ("review", "failed"): log(f"{'확인 필요' if p['state'] == 'review' else '못 만듦'} {p['id']} {p['message'] or ''}")
    run(*pipe, "demo", "--out", work); D = tidy(work); D = alias(D, linked, work) if a.person else D; t1 = time.time()
    skip = set(a.skip.split(",")) if a.skip else set()
    D["products"] = [p for p in D["products"] if p["id"] not in skip]; D["skirts"] = [s for s in D["skirts"] if s["id"] not in skip]; D["items"] = {k: v for k, v in D["items"].items() if k.split("/", 1)[1].rsplit("_", 1)[0] not in skip}
    if not D["items"]: log("올릴 옷이 없음"); return 0
    names = [f"{b}/{p['id']}_{z}.glb" for p in D["products"] for b, s in p["by"].items() for z in s] + [f"skirt/{s['id']}.jpg" for s in D["skirts"]]
    sent = send(box, work, names, state, log); save(); mark = hashlib.sha256(json.dumps(D, sort_keys=True).encode()).hexdigest()
    if sent or state.get("list") != mark:                 # 옷 파일을 다 올린 뒤에 목록을 바꾼다. 반대로 하면 없는 파일을 찾는다
        L = [box.get(f"3d/{n}", work) for n in ("products.json", "out/items.json", "fitting.json")]; new = merge(D, bodies, *L)
        for n, j in (("out/items.json", L[1]), ("fitting.json", L[2]), ("products.json", L[0])):
            f = work / "list.json"; f.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8"); box.put(f, f"3d/{n}")
        state["list"] = mark; save(); log(f"목록   옷 {len(new)}벌")
    if a.no_comfort: return len(D["products"])
    run("comfort/shop.py", work, "--jobs", a.jobs, *(["--quick"] if a.quick else [])); mine = json.loads((work / "comfort.json").read_text(encoding="utf-8"))
    sent = send(box, work, [f"feel/{k}.bin" for k in mine["items"] if k in D["items"] and (work / "feel" / f"{k}.bin").is_file()], state, log); save()
    if sent:
        J = box.get("3d/out/comfort.json", work)
        for part in ("items", "advice"): J.setdefault(part, {}).update({k: v for k, v in mine.get(part, {}).items() if part == "advice" or k in D["items"]})
        f = work / "list.json"; f.write_text(json.dumps(J, ensure_ascii=False), encoding="utf-8"); box.put(f, "3d/out/comfort.json"); log("목록   착용감")
    log(f"끝     옷 만들기 {t1 - t0:.0f}초, 전체 {time.time() - t0:.0f}초"); return len(D["products"])


TAPS = """select t.product, t.size, t.at, case when (select count(*) from product_colors c where c.product_id::text = t.product) > 1 then right(c.id::text, 8) end color from (
    select product_id::text product, size_label size, color_name, created_at at from product_actions where user_id = (select id from users where email = %(e)s) and action = 'try' and size_label is not null
    union all select v.product_id::text, z.label, c.name, i.created_at from cart_items i join product_variants v on v.id = i.variant_id join product_sizes z on z.id = v.size_id join product_colors c on c.id = v.color_id
        where i.user_id = (select id from users where email = %(e)s)
    ) t left join product_colors c on c.product_id::text = t.product and c.name = t.color_name where t.at > now() - interval '1 hour' order by t.at desc limit 30"""


def taps(email):
    """한 시간 안에 이 회원이 사이즈를 누르거나 장바구니에 담은 옷. 새것부터 (상품번호, 폴더 이름, 사이즈)."""
    from from_db import connect
    with connect() as db: rows = db.execute(TAPS, dict(e=email)).fetchall()
    return list(dict.fromkeys((r["product"], r["product"] + (f"_{r['color']}" if r["color"] else ""), tidy_size(r["size"])) for r in rows))


def forget(box, i, tmp):
    """앞 손님의 옷을 목록에서 뺀다. 남겨 두면 다음 손님이 앞 손님의 몸에 입힌 옷을 본다."""
    P_, I = box.get("3d/products.json", tmp), box.get("3d/out/items.json", tmp)
    if not any(b["id"] == i for b in P_["bodies"]) and not any(k.startswith(f"{i}/") for k in I["items"]): return
    P_["bodies"] = [b for b in P_["bodies"] if b["id"] != i]
    for p in P_["products"].values(): p["bodies"] = [b for b in p["bodies"] if b != i]
    P_["products"] = {k: p for k, p in P_["products"].items() if p["bodies"]}
    I["items"] = {k: v for k, v in I["items"].items() if not k.startswith(f"{i}/")}; I["bodies"] = [b for b in I.get("bodies", []) if b[0] != i]
    for p in I["products"]:
        if i in p.get("by", {}): del p["by"][i]; p["g"] = p.get("g", "").replace(i, "")
    for s in I.get("skirts", []): s["g"] = [b for b in s["g"] if b != i]
    I["products"] = [p for p in I["products"] if p.get("by", True)]; I["skirts"] = [s for s in I.get("skirts", []) if s["g"]]
    for n, j in (("products.json", P_), ("out/items.json", I)): f = tmp / "list.json"; f.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8"); box.put(f, f"3d/{n}")


def live(a, log=lambda *x: print(*x, flush=True)):
    """체형을 재면 몸을 먼저 만들고, 사이즈를 고르면 그 옷을 만든다. 쉬는 동안 그 옷의 옆 사이즈를 만든다."""
    store, out, was, made, done, last = a.store, a.out, None, {}, set(), ""; box = Box(a.s3)
    while True:
        try:
            now = member(a.member)
            if now != was:
                for d in (a.store, a.out) if was else (): shutil.rmtree(d, ignore_errors=True)      # 앞 손님의 몸과 옷은 이 컴퓨터에도 남기지 않는다
                if was: P.body_path(body).unlink(missing_ok=True)
                a.person, a.fit, a.outline = now; h = hashlib.sha256(json.dumps(now).encode()).hexdigest()[:8]; a.store, a.out = (p.with_name(f"{p.name}_{h}") for p in (store, out)); a.out.mkdir(parents=True, exist_ok=True); a.store.mkdir(parents=True, exist_ok=True)
                (a.out / "published.json").unlink(missing_ok=True); t = time.time(); under(box, log=log); forget(box, "z", a.out)      # 같은 이름의 파일을 그사이 다른 손님이 덮었을 수 있어 다시 올린다
                P.Store(a.store); body = person(a.person) | (dict(outline=a.outline) if a.outline else {}); P.dressed(a.store, P.body_glb(body)); was, made, done = now, {}, set(); log(f"몸     새 손님의 몸을 만듦 {time.time() - t:.0f}초. 사이즈를 고르기를 기다림")
            L = taps(a.member); new = next((x for x in L if x not in done), None); job = new and (new, [new[2]])
            for x in [] if new else L:                     # 새로 고른 것이 없을 때만 옆 사이즈를 하나씩
                d = a.products / x[1]; got = d.is_dir() and line_of(d); more = [z for z in around(got[2], x[2])[:3] if z not in made.get(x[1], [])] if got and x[2] in got[2] else []
                if more: job = (x, more[:1]); break
            if job:
                x, z = job; done.add(x); t = time.time(); d = a.products / x[1]
                if not d.is_dir(): subprocess.run([sys.executable, "from_db.py", x[0], "--out", str(a.products)], cwd=ROOT)
                if not d.is_dir() or not (got := line_of(d)) or z[0] not in got[2]: log(f"못 만듦 {x[1]} {z[0]}: 사진이나 치수가 없음"); continue
                if z[0] in made.get(x[1], []): continue
                made.setdefault(x[1], []).append(z[0]); once(argparse.Namespace(**{**vars(a), "pick": (x[1], made[x[1]]), "only": x[0], "no_db": True, "no_comfort": True, "both": True, "ok": "all"}), log)
                log(f"{'고름 ' if new else '옆   '}  {x[1][:8]} {z[0]} {time.time() - t:.0f}초"); continue
        except (subprocess.CalledProcessError, OSError, ValueError, SystemExit) as e:
            if str(e) != last: log(f"멈춤: {e}")
            last = str(e)
        time.sleep(1)


def rounds(a):
    """손님 몸에는 맞는 사이즈 하나를 먼저 만들어 올리고, 손님이 입어 보는 동안 나머지를 만든다. 먼저 만든 것은 다시 만들지 않는다."""
    if not a.person or a.near < 2: yield {}; return
    print("먼저   맞는 사이즈 하나", flush=True); yield dict(near=1, no_comfort=True)
    if a.member and member(a.member) != (a.person, a.fit, a.outline): print("멈춤   그사이 새로 잰 손님이 있어 나머지는 만들지 않음", flush=True); return
    print("보기   사이트를 새로고침하면 나옴. 이어서 옆 사이즈를 만듦", flush=True); yield dict(no_db=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3", required=True, help="s3://버킷/original/photos"); ap.add_argument("--watch", type=float, metavar="분"); ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2)); ap.add_argument("--ok", default="", help="눈으로 확인한 상품번호(쉼표로). all이면 확인 필요인 옷을 모두 올림"); ap.add_argument("--again", action="store_true", help="이미 사이트에 다른 3D가 있는 상품도 새로 만들어 바꿈"); ap.add_argument("--skip", default="", help="올리지 않을 상품번호(쉼표로)")
    ap.add_argument("--person", metavar="z:f:167:57:84:70:92", help="이 치수의 몸을 만들어 옷을 입힘. 글자:성별:키:몸무게:가슴:허리:엉덩이"); ap.add_argument("--member", metavar="이메일", help="이 회원이 저장한 치수로 몸을 만듦. --watch와 함께 쓰면 체형을 다시 잴 때마다 새로 만듦"); ap.add_argument("--only", default="", help="이 상품번호만(쉼표로)"); ap.add_argument("--both", action="store_true", help="남성 옷과 여성 옷을 가리지 않고 입힘")
    ap.add_argument("--review", action="store_true", help="DB에서 아직 확인 전인 상품도 만듦"); ap.add_argument("--no-db", action="store_true", help="products 폴더에 있는 옷만"); ap.add_argument("--no-comfort", action="store_true"); ap.add_argument("--live", action="store_true", help="--member와 함께. 체형을 재면 몸을, 사이즈를 고르면 그 옷을 바로 만듦"); ap.add_argument("--near", type=int, default=0, metavar="개수", help="--person, --member에서 몸에 맞는 사이즈부터 이만큼만 만듦"); ap.add_argument("--fit", choices=list(EASE), default="relaxed", help="--near가 고르는 핏: 딱 맞게, 여유 있게, 넉넉하게. --member는 회원이 고른 핏을 씀"); ap.add_argument("--quick", action="store_true", help="착용감을 서기와 앉기만 계산")
    ap.add_argument("--products", type=Path, default=ROOT / "products_db"); ap.add_argument("--store", type=Path, default=ROOT / "store_db"); ap.add_argument("--out", type=Path, default=ROOT / "out_db"); a = ap.parse_args()
    a.products, a.store, a.out = (p.resolve() for p in (a.products, a.store, a.out))
    a.outline = None
    if a.live:
        if not a.member: ap.error("--live는 --member와 함께 써 주세요")
        return live(a)
    if a.member: a.person = "z"
    if a.person: a.store, a.out = (p.with_name(f"{p.name}_{a.person[0]}") for p in (a.store, a.out))      # 손님 몸은 따로 둔다
    last = None
    while True:
        try:
            if a.member: a.person, a.fit, a.outline = member(a.member); print("몸     사진에서 잰 윤곽까지 씀" if a.outline else "몸     둘레만 씀(사진에서 잰 윤곽이 없음)", flush=True)
            if not a.member or (a.person, a.fit, a.outline) != last:
                for n in rounds(a): once(argparse.Namespace(**{**vars(a), **n}))
                last = (a.person, a.fit, a.outline); print("기다림" if a.watch else "끝남", flush=True)
        except (subprocess.CalledProcessError, OSError, ValueError, SystemExit) as e:
            print(f"멈춤: {e}", file=sys.stderr)
            if not a.watch: return 1
        if not a.watch: return 0
        time.sleep(a.watch * 60)


if __name__ == "__main__":
    sys.exit(main())
