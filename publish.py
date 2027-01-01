"""DB에 올라온 옷을 3D로 만들고 착용감까지 계산해 사이트에 올린다.

    python publish.py --s3 s3://버킷/original/photos                새 옷만 한 번
    python publish.py --s3 s3://버킷/original/photos --watch 10     10분마다 새 옷을 찾아 되풀이
    python publish.py --s3 ./어느폴더 --no-db                       S3 대신 폴더에 올려 보기(시험용)

순서: from_db.py(사진과 치수) -> pipeline.py sync(옷 만들기) -> 3D와 목록 올리기 -> comfort/shop.py(착용감) -> 착용감 올리기.
이미 만든 옷과 이미 올린 파일, 사이트에 이미 3D가 있는 상품은 건너뛴다. "확인 필요"로 멈춘 옷은 눈으로 보고 `--ok 상품번호`를 붙여야 올라간다.
목록은 올리기 바로 전에 내려받아 새 옷만 더한다. 다른 팀원이 올린 옷은 지우지 않는다. AWS 로그인은 aws CLI의 것을 쓴다.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import pipeline as P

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
    (out / "items.json").write_text(json.dumps(D, ensure_ascii=False), encoding="utf-8"); return D


def merge(D, bodies, products, items, fitting):
    """세 목록에 새 옷을 더한다. 같은 옷은 새것으로 바꾸고 나머지는 건드리지 않는다. 더한 옷의 번호를 돌려준다."""
    new = {p["id"] for p in D["products"]} | {s["id"] for s in D["skirts"]}
    for k in [k for k in items["items"] if k.split("/", 1)[1].rsplit("_", 1)[0] in new]: del items["items"][k]
    items["products"] = [p for p in items["products"] if p["id"] not in new] + D["products"]
    items["skirts"] = [s for s in items.get("skirts", []) if s["id"] not in new] + D["skirts"]
    items["items"].update(D["items"])
    have = {b["id"] for b in products["bodies"]}; used = set()
    for p in [dict(id=p["id"], b=sorted(p["by"])) for p in D["products"]] + [dict(id=s["id"], b=s["g"]) for s in D["skirts"]]:
        m = UUID.match(p["id"])
        if not m or not p["b"]: continue
        if p["id"] != m[0] and products["products"].get(m[0], {}).get("garment", p["id"]) not in new: continue      # 색이 여럿이면 먼저 올린 색을 지킨다
        if products["products"].get(m[0], {}).get("garment") in new - {p["id"]}: continue
        products["products"][m[0]] = dict(garment=p["id"], bodies=p["b"]); used |= set(p["b"])
    products["bodies"] += [dict(id=b["id"], sex=SEX[b["id"]], heightCm=b["height"]) for b in bodies if b["id"] in used - have]
    fitting["outer"] = fitting.get("outer", []) + [p["id"] for p in D["products"] if p["kind"] == "top" and OUTER.search(p["name"]) and p["id"] not in fitting.get("outer", [])]
    return new


def fresh(src, linked, to):
    """아직 사이트에 3D가 없는 상품의 폴더만 모은다. 다른 방법으로 이미 연결한 옷을 새로 만들어 바꾸지 않는다."""
    shutil.rmtree(to, ignore_errors=True); to.mkdir(parents=True)
    for d in sorted(src.iterdir()) if src.exists() else []:
        if not d.is_dir() or d.name.startswith("."): continue
        m = UUID.match(d.name); g = linked.get(m[0], {}).get("garment") if m else None
        if g is None or UUID.match(g): (to / d.name).symlink_to(d, target_is_directory=True)
    return to


def send(box, out, names, state, log):
    """전에 올린 것과 내용이 같은 파일은 건너뛴다."""
    n = 0
    for name in names:
        f = out / name; h = hashlib.sha256(f.read_bytes()).hexdigest()
        if state.get(name) == h: continue
        box.put(f, f"3d/out/{name}"); state[name] = h; n += 1
    if n: log(f"올림   파일 {n}개")
    return n


def once(a, log=print):
    py = sys.executable; run = lambda *c: subprocess.run([py, *map(str, c)], cwd=ROOT, check=True)
    work = a.out; work.mkdir(parents=True, exist_ok=True); note = work / "published.json"; state = json.loads(note.read_text()) if note.is_file() else {}; box = Box(a.s3); save = lambda: note.write_text(json.dumps(state)); t0 = time.time()
    if not a.no_db: run("from_db.py", "--new", "--out", a.products)
    todo = a.products if a.again else fresh(a.products, box.get("3d/products.json", work)["products"], work / "todo")
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8")); cfg["bodies"] = bodies = [b for b in cfg["bodies"] if b["id"] in SEX]; (work / "config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")      # 아동 체형은 아직 사이트에 없다
    pipe = ("pipeline.py", "--store", a.store, "--config", work / "config.json")
    subprocess.run([py, *map(str, (*pipe, "sync", "--products", todo, "--jobs", a.jobs))], cwd=ROOT)      # 한 벌이 실패해도 나머지는 올린다
    st = P.Store(a.store); wait = [p for p in st.products() if p["state"] == "review"]; ok = set(a.ok.split(",")) if a.ok else set()
    for p in [p for p in wait if a.ok == "all" or p["id"] in ok]: run(*pipe, "approve", p["id"])
    for p in st.products():
        if p["state"] in ("review", "failed"): log(f"{'확인 필요' if p['state'] == 'review' else '못 만듦'} {p['id']} {p['message'] or ''}")
    run(*pipe, "demo", "--out", work); D = tidy(work); t1 = time.time()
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
    run("comfort/shop.py", work, "--jobs", a.jobs); mine = json.loads((work / "comfort.json").read_text(encoding="utf-8"))
    sent = send(box, work, [f"feel/{k}.bin" for k in mine["items"] if k in D["items"] and (work / "feel" / f"{k}.bin").is_file()], state, log); save()
    if sent:
        J = box.get("3d/out/comfort.json", work)
        for part in ("items", "advice"): J.setdefault(part, {}).update({k: v for k, v in mine.get(part, {}).items() if part == "advice" or k in D["items"]})
        f = work / "list.json"; f.write_text(json.dumps(J, ensure_ascii=False), encoding="utf-8"); box.put(f, "3d/out/comfort.json"); log("목록   착용감")
    log(f"끝     옷 만들기 {t1 - t0:.0f}초, 전체 {time.time() - t0:.0f}초"); return len(D["products"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3", required=True, help="s3://버킷/original/photos"); ap.add_argument("--watch", type=float, metavar="분"); ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2)); ap.add_argument("--ok", default="", help="눈으로 확인한 상품번호(쉼표로). all이면 확인 필요인 옷을 모두 올림"); ap.add_argument("--again", action="store_true", help="이미 사이트에 다른 3D가 있는 상품도 새로 만들어 바꿈"); ap.add_argument("--skip", default="", help="올리지 않을 상품번호(쉼표로)")
    ap.add_argument("--no-db", action="store_true", help="products 폴더에 있는 옷만"); ap.add_argument("--no-comfort", action="store_true")
    ap.add_argument("--products", type=Path, default=ROOT / "products_db"); ap.add_argument("--store", type=Path, default=ROOT / "store_db"); ap.add_argument("--out", type=Path, default=ROOT / "out_db"); a = ap.parse_args()
    a.products, a.store, a.out = a.products.resolve(), a.store.resolve(), a.out.resolve()
    while True:
        try: once(a)
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            print(f"멈춤: {e}", file=sys.stderr)
            if not a.watch: return 1
        if not a.watch: return 0
        time.sleep(a.watch * 60)


if __name__ == "__main__":
    sys.exit(main())
