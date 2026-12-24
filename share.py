"""옷 파일(GLB)을 조각으로 나눠, 같은 조각은 한 번만 저장한다. 몸, 사진, 천의 연결은 사이즈가 달라도 같으므로 좌표만 사이즈마다 남는다.

  python share.py pack   out        out/*/*.glb -> out/*/*.parts + out/parts/<지문>.bin   (다시 합친 것이 원래와 같은지 확인한다. 원래 파일은 그대로 둔다)
  python share.py unpack out        .parts -> .glb   (압력 계산, NeDO처럼 GLB를 읽는 코드를 돌리기 전에)
  python share.py size   out        용량 비교
  python share.py garment out f/slacks_066 옷만.glb      몸을 빼고 옷만 있는 3D로 꺼낸다 (좌표 + 점의 연결 + 사진)

화면은 parts.js 가 조각을 받아 합친다. .parts 가 없으면 예전처럼 .glb 를 읽는다.
"""
import base64, hashlib, json, struct, sys
from pathlib import Path
SMALL = 3000                                              # 이보다 작은 조각은 따로 받지 않게 목록 안에 적는다

def cuts(d):
    """GLB를 자르는 자리: 머리말, 자료 덩어리(bufferView)마다"""
    n = struct.unpack("<I", d[12:16])[0]; j = json.loads(d[20:20 + n]); b = 28 + n; c = {0, b, len(d)}
    for v in j["bufferViews"]: o = b + v.get("byteOffset", 0); c |= {o, o + v["byteLength"]}
    return sorted(x for x in c if x <= len(d))

def pack(f, parts):
    d = f.read_bytes(); c = cuts(d); out = []
    for a, b in zip(c, c[1:]):
        x = d[a:b]
        if len(x) < SMALL: out.append("=" + base64.b64encode(x).decode()); continue
        h = hashlib.sha256(x).hexdigest()[:20]; p = parts / f"{h}.bin"; out.append(h)
        if not p.exists(): p.write_bytes(x)
    r = f.with_suffix(".parts"); r.write_text(json.dumps(dict(size=len(d), parts=out)))
    if join(r, parts) != d: r.unlink(); raise SystemExit(f"다시 합친 것이 원래와 다르다: {f}")

def join(r, parts):
    return b"".join(base64.b64decode(p[1:]) if p[0] == "=" else (parts / f"{p}.bin").read_bytes() for p in json.loads(r.read_text())["parts"])

def garment(d, top=False):
    """GLB 바이트에서 옷 하나만 남긴 새 GLB. 뼈대를 빼므로 움직이지는 않는다"""
    n = struct.unpack("<I", d[12:16])[0]; j = json.loads(d[20:20 + n]); b = d[28 + n:]; want = "top_clean" if top else "pants_clean"
    p = next(p for m in j["meshes"] if m.get("name") == want for p in m["primitives"]); out, V, A = bytearray(), [], []
    def put(x, target=None):
        while len(out) % 4: out.append(0)
        V.append(dict(buffer=0, byteOffset=len(out), byteLength=len(x), **({"target": target} if target else {}))); out.extend(x); return len(V) - 1
    def take(i, target):
        a = dict(j["accessors"][i]); v = j["bufferViews"][a["bufferView"]]; o = v.get("byteOffset", 0); a["bufferView"] = put(b[o:o + v["byteLength"]], target); A.append(a); return len(A) - 1
    at = {k: take(p["attributes"][k], 34962) for k in ("POSITION", "NORMAL", "TEXCOORD_0") if k in p["attributes"]}; ix = take(p["indices"], 34963); mt = j["materials"][p["material"]]; q = mt["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    im = j["images"][j["textures"][q]["source"]]; v = j["bufferViews"][im["bufferView"]]; o = v.get("byteOffset", 0); iv = put(b[o:o + v["byteLength"]])
    J = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name="garment")], meshes=[dict(name="garment", primitives=[dict(attributes=at, indices=ix, material=0)])], accessors=A, bufferViews=V, buffers=[dict(byteLength=len(out))],
             images=[dict(bufferView=iv, mimeType=im["mimeType"])], textures=[dict(source=0)], materials=[dict(doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=.9))])
    t = json.dumps(J).encode(); t += b" " * (-len(t) % 4); out += b"\0" * (-len(out) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(t) + len(out)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(out), 0x004E4942) + bytes(out)

def main():
    cmd, out = sys.argv[1], Path(sys.argv[2]); parts = out / "parts"; parts.mkdir(exist_ok=True); mb = lambda L: round(sum(p.stat().st_size for p in L) / 1e6, 1)
    if cmd == "pack":
        F = sorted(out.glob("*/*.glb"))
        for f in F: pack(f, parts)
        print(len(F), "개를 나눴다. 모두 원래와 같음")
    if cmd == "garment":
        r = out / f"{sys.argv[3]}.parts"; g = out / f"{sys.argv[3]}.glb"; d = join(r, parts) if r.exists() else g.read_bytes(); x = garment(d, b'"top_clean"' in d[:40000]); Path(sys.argv[4]).write_bytes(x); print(sys.argv[4], round(len(d) / 1e6, 2), "->", round(len(x) / 1e6, 2), "MB"); return
    if cmd == "unpack":
        for r in out.glob("*/*.parts"): r.with_suffix(".glb").write_bytes(join(r, parts))
    R = list(out.glob("*/*.parts")); print("GLB", mb(out.glob("*/*.glb")), "MB | 나눈 것", round(mb(R) + mb(parts.glob("*.bin")), 1), "MB, 조각", len(list(parts.glob("*.bin"))), "개, 옷", len(R), "개")

if __name__ == "__main__": main()
