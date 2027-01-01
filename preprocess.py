"""상품 폴더 하나를 읽어 3D 단계가 받을 수 있는 입력으로 바꾼다.

사진: 회전 정보·투명 배경 처리, 배경 제거, 앞/뒤 분리와 배치, 화질·착용컷 검사
치수: 쇼핑몰 표를 그대로 읽어 부위 이름·표 방향·둘레/단면·인치를 통일하고 범위 검사
자신 없는 처리는 notes에 남기고, 쓸 수 없는 입력은 Reject로 돌려보낸다.
치수표에 없는 엉덩이, 허벅지, 상의 밑단은 다른 치수로 계산하고, 계산한 값이라고 notes에 "추정"으로 남긴다.
"""
import json, re
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

IMG = {".jpg", ".jpeg", ".png", ".webp"}
# 부위별 단면(평평하게 눕혀 잰 폭) 또는 길이로 있을 수 있는 범위(cm)
RANGE = dict(waist=(25, 65), hip=(35, 80), rise=(18, 45), thigh=(18, 50), hem=(8, 45), length=(24, 130))
NAMES = [("thigh", "허벅|thigh"), ("hip", "엉덩|힙|hip"), ("rise", "밑위|앞밑위|rise"), ("hem", "밑단|hem|leg ?opening"),
         ("waist", "허리|waist"), ("length", "총장|총 ?길이|기장|outseam|length")]
KID_RANGE = dict(waist=(18, 45), hip=(24, 65), rise=(14, 38), thigh=(13, 42), hem=(8, 40), length=(35, 105))
TOP = dict(length=(35, 90), shoulder=(18, 75), chest=(26, 85), sleeve=(6, 75), hem=(26, 85))
DRESS_SHOULDER = .72      # 민소매 원피스의 어깨너비/가슴. 치수표에 어깨가 없는 상품이 많아 사진 한 벌에서 잰 비율로 어림한다
TOP_KID = dict(length=(30, 70), shoulder=(22, 58), chest=(28, 62), sleeve=(6, 60), hem=(20, 60))
TOP_NAMES = [("yoke", "화장"), ("shoulder", "어깨|shoulder"), ("chest", "가슴|품|chest"), ("sleeve", "소매|sleeve"), ("hem", "밑단|hem"), ("length", "총장|총 ?길이|기장|length")]
# 화장(목 뒤 가운데~소매 끝)만 적힌 옷의 어깨너비를 가슴 단면과 총장으로 어림한다. 어깨·가슴·총장이 모두 적힌 상의 5,599개 사이즈에서 구했고 절반은 2.2cm 안에서 맞는다
SHOULDER_FROM = dict(base=3.48, chest=.905, length=-.08)
# 앞을 열어 입는 겉옷. 셔츠처럼 입는 재킷과 앞이 반만 열리는 옷은 잠근 모양으로 만든다
OPENS = r"재킷|자켓|쟈켓|jacket|블레이저|blazer|코트|\bcoat\b|블루종|blouson|집업|zip[- ]?up|점퍼|jumper|베스트 자켓"
# 접힌 깃이 없는 겉옷: 모자, 시보리 목, 깃 없는 것
SHIRT = r"(?<!티)(?<!티 )(?<!스웻)(?<!스웨트)셔츠|(?<!\bt)(?<!\bt-)(?<!\bt )(?<!sweat)(?<!sweat )shirt"
NO_COLLAR = r"밴드 ?카라|헨리|henley|후드|후디|hood|\bma-?1\b|항공|봄버|bomber|노카라|collarless|라운드|가디건|카디건|cardigan|집업|zip[- ]?up"
CLOSED = r"반집업|하프 ?집업|half[- ]?zip|아노락|anorak|풀오버|pullover|coated|코티드"
TOP_KO = dict(length="총장", shoulder="어깨", chest="가슴", sleeve="소매", hem="밑단")
SHORTS = 72                                               # 총장이 이보다 짧으면(cm) 반바지다
SKIRT = dict(waist=(25, 65), hip=(35, 80), hem=(30, 160), length=(25, 110))
KO = dict(waist="허리", hip="엉덩이", rise="밑위", thigh="허벅지", hem="밑단", length="총장")
NEED = ("waist", "hip", "length")
# 쇼핑몰 9곳의 치수표로 맞춘 계산식(단면 cm, 2026-12-31). 쇼핑몰을 하나씩 빼고 맞혀 본 평균 오차: 엉덩이 1.8cm(바지 516벌), 허벅지 1.5cm(516벌). 성인 옷만 쓴다
HIP_FROM = dict(waist=.316, thigh=.986, base=8.25)
THIGH_FROM = dict(hip=.605, base=1.24)
# 상의 밑단은 가슴의 몇 배인지. 종류는 상품 이름으로 고른다. 평균 오차: 맨투맨 4.0cm, 니트 3.6cm, 티셔츠 2.6cm, 셔츠 7.6cm
TOP_HEM = [(.79, "맨투맨|스웨트|스웻|sweat|후디|후드|hood"), (.82, "니트|knit|스웨터|sweater"), (1.0, "티셔츠|t-?shirt|롱슬리브|long sleeve"), (.96, "셔츠|shirt|블라우스|blouse")]


class Reject(ValueError):
    """이 상품은 처리할 수 없다. 메시지는 사람이 고칠 수 있게 쓴다."""


# ---------- 치수 ----------
def part(text, names=NAMES):
    if re.search("안쪽|인심|inseam|뒤 ?밑위|back ?rise", text, re.I):      # 다른 부위로 잘못 읽히는 이름
        return None
    return next((k for k, p in names if re.search(p, text, re.I)), None)


def number(s):
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:cm|in|inch|인치|\")?\s*", s, re.I)
    return float(m[1]) if m else None


def read_sizes(text, kid=False):
    """붙여넣은 치수표 -> ({사이즈: {부위: cm}}, 메모). 가로/세로 방향 모두 읽는다."""
    rows = [[c.strip() for c in re.split(r"\t|,|\||\s{2,}", ln.strip().strip("|"))] for ln in text.splitlines() if ln.strip()]
    rows = [r for r in rows if len(r) > 1 and not all(re.fullmatch(r":?-*:?", c) for c in r)]
    if not rows:
        raise Reject("치수표를 읽지 못함: 첫 줄에 부위 이름, 그 아래에 사이즈별 숫자를 넣어 주세요")
    if sum(part(c) is not None for c in rows[0][1:]) < 2:                  # 부위가 세로로 적힌 표
        w = max(map(len, rows)); rows = [list(c) for c in zip(*[r + [""] * (w - len(r)) for r in rows])]
    head = [part(c) for c in rows[0]]; raw = rows[0]; notes = []
    if sum(h is not None for h in head[1:]) < 2:
        raise Reject("치수표에서 허리·엉덩이·총장 같은 부위 이름을 찾지 못함")
    inch = bool(re.search(r"inch|인치|\bin\b", text, re.I)); sizes = {}
    for r in rows[1:]:
        name = re.sub(r"[^\w.]+", "-", r[0]).strip("-"); d = {}
        for i, k in enumerate(head[1:], 1):
            x = number(r[i]) if k and i < len(r) else None
            if x is None:
                continue
            x *= 2.54 if inch else 1
            if "둘레" in raw[i]:
                x /= 2
            d.setdefault(k, x)
        if name and d:
            if name in sizes:
                raise Reject(f"사이즈 이름이 겹침: {name}")
            sizes[name] = d
    if not sizes:
        raise Reject("치수표에 사이즈별 숫자가 없음")
    if inch:
        notes.append("인치를 cm로 바꿈")
    for k, (lo, hi) in (KID_RANGE if kid else RANGE).items():
        v = [d[k] for d in sizes.values() if k in d]
        if v and k not in ("rise", "length") and min(v) > hi and all(lo <= x / 2 <= hi for x in v):
            for d in sizes.values():
                if k in d:
                    d[k] /= 2
            notes.append(f"확인 필요: {KO[k]} 값이 단면으로는 너무 커서 둘레로 보고 절반으로 계산"); v = [x / 2 for x in v]
        if any(not lo <= x <= hi for x in v):
            raise Reject(f"{KO[k]} 값이 바지 범위({lo}~{hi}cm)를 벗어남: {', '.join(f'{x:g}' for x in v)}")
    made = set()
    for d in sizes.values():
        if not kid and "hip" not in d and "waist" in d and "thigh" in d:
            d["hip"] = round(HIP_FROM["waist"] * d["waist"] + HIP_FROM["thigh"] * d["thigh"] + HIP_FROM["base"], 1); made.add("hip")
        elif not kid and "thigh" not in d and "hip" in d:
            d["thigh"] = round(THIGH_FROM["hip"] * d["hip"] + THIGH_FROM["base"], 1); made.add("thigh")
    for n, d in sizes.items():
        miss = [KO[k] for k in NEED if k not in d]
        if miss:
            raise Reject(f"{n} 사이즈에 {'·'.join(miss)} 실측이 없음: 핏을 판단할 수 없어 만들지 않음")
        if d["hip"] <= d["waist"] or d.get("hem", 0) > d.get("thigh", 99) * 1.6:
            notes.append(f"확인 필요: {n} 사이즈의 부위별 비율이 이상함")
    if made:
        notes.append(f"{'·'.join(KO[k] for k in RANGE if k in made)} 실측이 없어 다른 치수로 추정")
    low = [n for n, d in sizes.items() if d.get("rise", 99) < d["length"] * .25]   # 성인 바지 25벌로 정한 임시 기준. 밑위가 짧으면 허리가 골반에 걸려 작게 나온다
    if low and not kid:
        notes.append(f"확인 필요: 밑위가 총장의 25%보다 짧음({'·'.join(low)})")
    est = [KO[k] for k in RANGE if any(k not in d for d in sizes.values())]
    if est:
        notes.append(f"{'·'.join(est)} 실측이 없어 사진 비율로 추정")
    return sizes, notes


def read_top_sizes(text, kid=False, name="", dress=False):
    """상의 치수표. 총장·어깨·가슴·소매는 반드시 있어야 하고, 밑단이 없으면 옷 종류마다 정한 비율(TOP_HEM)로 가슴에서 추정해 기록한다."""
    name_ = name; ratio = next((r for r, p in TOP_HEM if re.search(p, name, re.I)), .93); opens = bool(re.search(OPENS, name, re.I)) and not re.search(CLOSED, name, re.I); bare = bool(re.search(r"민소매|슬리브리스|나시|sleeveless|\bvest\b|조끼|베스트(?!셀러)|tank ?top|캐미솔", name, re.I))      # 민소매는 소매 치수가 없는 것이 맞다
    rows = [[c.strip() for c in re.split(r"\t|,|\||\s{2,}", ln.strip().strip("|"))] for ln in text.splitlines() if ln.strip()]; rows = [r for r in rows if len(r) > 1 and not all(re.fullmatch(r":?-*:?", c) for c in r)]; P = lambda t: part(t, TOP_NAMES)
    if not rows: raise Reject("치수표를 읽지 못함")
    if sum(P(c) is not None for c in rows[0][1:]) < 2:
        w = max(map(len, rows)); rows = [list(c) for c in zip(*[r + [""] * (w - len(r)) for r in rows])]
    head = [P(c) for c in rows[0]]; sizes, notes, est, yoked, worn = {}, [], False, False, False
    if opens and re.search(r"집업|zip[- ]?up", name_, re.I) and re.search(r"티셔츠|t-?shirt|\btee\b|맨투맨|스웻|sweat", name_, re.I): notes.append("확인 필요: 이름만으로는 반집업인지 앞이 다 열리는 집업인지 알 수 없음. 사진과 견줘 주세요")
    for r in rows[1:]:
        d = {k: number(r[i]) / (2 if "둘레" in rows[0][i] else 1) for i, k in enumerate(head) if i and k and i < len(r) and number(r[i]) is not None}; name = re.sub(r"[^\w.]+", "-", r[0]).strip("-")
        if (y := d.pop("yoke", None)) and "chest" in d and "length" in d and ("shoulder" not in d or "sleeve" not in d):      # 화장 = 어깨너비의 절반 + 소매
            if "sleeve" in d and "shoulder" not in d and d["sleeve"] < y - 12: d["shoulder"] = round(2 * (y - d["sleeve"]), 1)
            else:
                if "shoulder" not in d: d["shoulder"] = round(SHOULDER_FROM["base"] + SHOULDER_FROM["chest"] * d["chest"] + SHOULDER_FROM["length"] * d["length"], 1); yoked = True
                d["sleeve"] = round(y - d["shoulder"] / 2, 1)
        if dress and "shoulder" not in d and "chest" in d and bare: d["shoulder"] = round(DRESS_SHOULDER * d["chest"], 1); worn = True
        miss = [TOP_KO[k] for k in ("length", "shoulder", "chest", "sleeve") if k not in d and not (k == "sleeve" and bare)]
        if miss: raise Reject(f"{name} 사이즈에 {'·'.join(miss)} 실측이 없음: 핏을 판단할 수 없어 만들지 않음")
        if "hem" not in d: d["hem"] = round(d["chest"] * ratio, 1); est = True
        if opens: d["open"] = 1
        if (opens or re.search(SHIRT, name_, re.I)) and not re.search(NO_COLLAR, name_, re.I): d["collar"] = 1
        for k, (lo, hi) in (TOP_KID if kid else dict(TOP, length=(55, 140), hem=(26, 160)) if dress else TOP).items():
            if k in d and not lo <= d[k] <= hi: raise Reject(f"{TOP_KO[k]} 값이 상의 범위({lo}~{hi}cm)를 벗어남: {d[k]:g}")
        sizes[name] = d
    if not sizes: raise Reject("치수표에 사이즈별 숫자가 없음")
    return sizes, notes + (["밑단 실측이 없어 가슴 치수로 추정"] if est else []) + (["화장만 있어 어깨너비를 가슴과 총장으로 추정"] if yoked else []) + (["어깨너비 실측이 없어 가슴 치수로 추정"] if worn else [])


def read_skirt_sizes(text):
    """치마 치수표. 허리·엉덩이·밑단·총장이 모두 있어야 한다. 엉덩이가 없으면 A라인으로 보고 허리와 밑단 사이에서 어림한다."""
    rows = [[c.strip() for c in re.split(r"\t|,|\||\s{2,}", ln.strip().strip("|"))] for ln in text.splitlines() if ln.strip()]; rows = [r for r in rows if len(r) > 1 and not all(re.fullmatch(r":?-*:?", c) for c in r)]
    if not rows: raise Reject("치수표를 읽지 못함")
    if sum(part(c) is not None for c in rows[0][1:]) < 2:
        w = max(map(len, rows)); rows = [list(c) for c in zip(*[r + [""] * (w - len(r)) for r in rows])]
    head = [part(c) for c in rows[0]]; sizes, est = {}, False
    for r in rows[1:]:
        name = re.sub(r"[^\w.]+", "-", r[0]).strip("-"); d = {k: number(r[i]) / (2 if "둘레" in rows[0][i] else 1) for i, k in enumerate(head) if i and k in SKIRT and i < len(r) and number(r[i]) is not None}
        if "hip" not in d and {"waist", "hem", "length"} <= set(d): d["hip"] = round(d["waist"] + (d["hem"] - d["waist"]) * min(20 / d["length"], 1), 1); est = True
        miss = [KO[k] for k in SKIRT if k not in d]
        if miss: raise Reject(f"{name} 사이즈에 {'·'.join(miss)} 실측이 없음: 치마를 재단할 수 없음")
        for k, (lo, hi) in SKIRT.items():
            if not lo <= d[k] <= hi: raise Reject(f"{KO[k]} 값이 치마 범위({lo}~{hi}cm)를 벗어남: {d[k]:g}")
        sizes[name] = d
    if not sizes: raise Reject("치수표에 사이즈별 숫자가 없음")
    return sizes, ["엉덩이 실측이 없어 허리와 밑단으로 추정"] if est else []


def read_fabric(info):
    """소재 문구 -> 시뮬레이션 원단. 신축성은 숫자로 적힌 경우만 인정한다."""
    text = f"{info.get('name', '')} {info.get('material', '')}"; f = info.get("fabric")
    if f:
        return f, []
    for f, p in (("denim", "데님|denim|청바지|진$|jean"), ("poly", "폴리|poly|레이온|rayon|나일론|nylon|울|wool"), ("cotton", "면|코튼|cotton|린넨|linen")):
        if re.search(p, text, re.I):
            return f, []
    return "cotton", ["확인 필요: 소재를 알 수 없어 면으로 계산"]


def read_cloth(info, fabric):
    """무게·두께·신축률 -> 웹캠에서 흔들리는 정도. 적힌 값만 쓰고, 없으면 소재별 기본값을 쓴다."""
    text = f"{info.get('name', '')} {info.get('material', '')} {info.get('note', '')}"; notes = []
    gsm = info.get("weight_gsm"); oz = re.search(r"(\d+(?:\.\d+)?)\s*(?:oz|온스)", text, re.I)
    if gsm is None and oz:
        gsm = float(oz[1]) * 33.906                       # 데님에 흔한 표기: 제곱야드당 온스
    st = info.get("max_stretch_pct"); out = {}
    if gsm is not None:
        if not 40 <= float(gsm) <= 900:
            raise Reject(f"원단 무게 {gsm:g}g/㎡가 옷감 범위(40~900)를 벗어남")
        thick = info.get("thickness_mm"); t = float(np.clip((float(gsm) - 100) / 400, 0, 1))
        if thick:                                         # 두꺼울수록 덜 펄럭임
            t = float(np.clip(.7 * t + .3 * np.clip((float(thick) - .2) / 1.3, 0, 1), 0, 1))
        out = dict(follow=round(.10 + .07 * t, 3), damp=round(.90 - .05 * t, 3), slack=round(.052 - .024 * t, 3), gsm=round(float(gsm)))
        notes.append(f"원단 무게 {gsm:.0f}g/㎡ 반영")
    if st:
        out["stretch"] = round(min(float(st), 60) / 100, 3); notes.append(f"신축률 {float(st):g}% 반영")
    return out, notes


# ---------- 사진 ----------
def load(path):
    im = ImageOps.exif_transpose(Image.open(path)); im.thumbnail((3000, 4000), Image.LANCZOS)
    alpha = None
    if "A" in im.getbands() or "transparency" in im.info:
        im = im.convert("RGBA"); alpha = np.asarray(im)[..., 3] > 128
        alpha = None if alpha.mean() > .98 else alpha
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return np.asarray(im.convert("RGB")), alpha


def unshadow(rgb, bg, m):
    """옷 옆에 드리운 그림자를 뺀다. 그림자는 배경과 색이 같고(밝기만 어둡고) 옷보다 배경에 가까우며, 바깥에서부터 이어져 있다"""
    a = rgb.astype(np.float32); lum = a.mean(2) / bg.mean(); near = np.abs(a - lum[..., None] * bg).max(2) < 9
    core = ndimage.binary_erosion(m, iterations=12)
    if not core.any(): return m
    mid = np.median(lum[core]); light = lum > mid + .42 * (1 - mid)
    # 색이 뚜렷한 옷(하늘색 셔츠, 청재킷)은 밝기가 비슷해도 색으로 가를 수 있다
    tint = ndimage.gaussian_filter(a, (2, 2, 0)); tint = np.abs(tint - tint.mean(2, keepdims=True) / bg.mean() * bg).max(2); own = np.median(tint[core])
    if own >= 12:
        out = ndimage.binary_propagation(~m, mask=~m | ((tint < .45 * own) & (lum > min(mid, .55)))); k = ndimage.binary_opening(~out, iterations=2); lab, n = ndimage.label(k)
        if n: k = ndimage.binary_fill_holes(lab == 1 + int(np.argmax(ndimage.sum(k, lab, range(1, n + 1)))))
        if k.sum() > .8 * m.sum(): return k
    if mid > .7: return m                                 # 밝고 색이 없는 옷은 그림자와 구별되지 않는다
    out = ndimage.binary_propagation(~m, mask=~m | (near & light)); k = ndimage.binary_opening(~out, iterations=2)
    return k if k.sum() > .7 * m.sum() else m


def smooth_bg(rgb):
    """스튜디오 배경은 자리마다 조금씩 어둡다. 네 변의 색으로 매끄러운 배경을 어림하고, 그 배경과 얼마나 다른지 돌려준다"""
    h, w = rgb.shape[:2]; b = max(4, min(h, w) // 40); e = np.zeros((h, w), bool); e[:b] = e[-b:] = e[:, :b] = e[:, -b:] = True; e[:2] = e[-2:] = e[:, :2] = e[:, -2:] = False
    y, x = np.nonzero(e); k = slice(None, None, max(1, len(y) // 20000)); y, x = y[k] / h, x[k] / w; f = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1)
    c, *_ = np.linalg.lstsq(f(x, y), rgb[e][k].astype(float), rcond=None); Y, X = np.mgrid[:h, :w]; d = np.abs(ndimage.gaussian_filter(rgb.astype(np.float32), (1.2, 1.2, 0)) - f(X / w, Y / h) @ c).max(2)
    return d, max(7, np.percentile(d[e], 98) + 3)


def whole(rgb, bg, m):
    """옷과 배경 색이 비슷해 옷이 뜯겨 나갔으면 더 촘촘한 기준으로 다시 찾는다. 멀쩡하면 그대로 돌려준다"""
    d, t = smooth_bg(rgb); k = ndimage.binary_opening(ndimage.binary_fill_holes(d > t), iterations=3); lab, n = ndimage.label(k)
    if not n: return m
    k = lab == 1 + int(np.argmax(ndimage.sum(k, lab, range(1, n + 1)))); k = unshadow(rgb, bg, k)
    return k if (m & k).sum() < .93 * k.sum() and k.mean() > .08 else m


def fill_small(m):
    """목의 라벨, 로고, 단추처럼 배경색과 비슷해 뚫린 자리를 메운다. 소매와 몸통 사이의 긴 틈은 두고, 가운데나 작은 것만 메운다"""
    lab, n = ndimage.label(ndimage.binary_fill_holes(m) & ~m); m = m.copy(); a = m.sum(); w = m.shape[1]
    for i, s in enumerate(ndimage.find_objects(lab)):
        k = lab[s] == i + 1; c = (s[1].start + s[1].stop) / 2 / w
        if k.sum() < .002 * a or abs(c - .5) < .18: m[s] |= k
    return m


def foreground(rgb, alpha, top=False):
    """(옷 마스크, 배경색, 방법). 단색 배경은 색 차이로, 아니면 GrabCut으로 나눈다."""
    if alpha is not None:
        return alpha, None, "alpha"
    h, w = rgb.shape[:2]; b = max(3, min(h, w) // 100)
    side = [q.reshape(-1, 3).astype(int) for q in (rgb[b:2 * b], rgb[-2 * b:-b], rgb[:, b:2 * b], rgb[:, -2 * b:-b])]
    bg = np.median(np.vstack(side), 0); diff = np.abs(rgb.astype(int) - bg).max(2); side = [np.abs(q - bg).max(1) for q in side]
    flat = [q for q in side if (q < 14).mean() > .85]
    if len(flat) >= 3:                                    # 한 변은 캡처 테두리나 잘린 선이어도 봐준다
        edge = np.concatenate(flat)
        m = ndimage.binary_opening(diff > 28, iterations=2)
        if m.mean() > .08:
            return (whole(rgb, bg, unshadow(rgb, bg, m)) if top else unshadow(rgb, bg, m)), bg, "plain"
        t = max(5, np.percentile(edge, 90) + 3)          # 흰 배경의 흰 바지처럼 차이가 작은 경우
        return ndimage.binary_opening(ndimage.gaussian_filter(diff.astype(float), 1) > t, iterations=2), bg, "low"
    s = min(1, 700 / max(h, w)); sm = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = sm.shape[:2]; mk = np.zeros((H, W), np.uint8); cv2.setRNGSeed(0)
    cv2.grabCut(sm[..., ::-1].copy(), mk, (int(.04 * W), int(.02 * H), int(.92 * W), int(.96 * H)), np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
    m = (mk == 1) | (mk == 3); r = max(3, W // 25)
    # GrabCut이 남긴 테두리 배경: 확실한 안쪽/바깥쪽 색 분포를 비교해 다시 가른다
    core, far = ndimage.binary_erosion(m, iterations=r), ~ndimage.binary_dilation(m, iterations=2)
    if core.any() and far.any():
        q = (sm // 16).astype(int); hist = []
        for z in (core, far):
            c = np.zeros((16,) * 3); np.add.at(c, tuple(q[z].T), 1); hist.append(ndimage.gaussian_filter(c / z.sum(), 1))
        like = [ndimage.gaussian_filter(c[tuple(np.moveaxis(q, 2, 0))], 1) for c in hist]
        m &= core | (like[0] > like[1])
    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > .5
    return ndimage.binary_opening(m, iterations=2), None, "grabcut"


def pieces(rgb, alpha, top=False):
    m, bg, how = foreground(rgb, alpha, top); lab, n = ndimage.label(m)
    if not n:
        raise Reject("사진에서 옷을 찾지 못함")
    size = ndimage.sum(m, lab, range(1, n + 1)); big = [i for i in np.argsort(-size) if size[i] > .4 * size.max()]
    box = ndimage.find_objects(lab)
    return [dict(img=rgb[box[i]], mask=ndimage.binary_fill_holes(lab[box[i]] == i + 1) if how == "low" else lab[box[i]] == i + 1, y=box[i][0], x=box[i][1]) for i in big], bg, how


def skin_ratio(p):
    """피부색 화소의 비율. 갈색 옷은 밝은 곳이 피부색 범위에 들어가므로, 옷의 가운데 색과 색조가 비슷한 화소는 세지 않는다"""
    c = cv2.cvtColor(p["img"], cv2.COLOR_RGB2YCrCb)[p["mask"]].astype(int); m = np.median(c, 0)
    return ((c[:, 0] > 70) & (c[:, 1] > 137) & (c[:, 1] < 175) & (c[:, 2] > 85) & (c[:, 2] < 126) & ~((np.abs(c[:, 1:] - m[1:]).max(1) < 9) & (c[:, 0] < m[0] + 60))).mean()


def prepare_photo(files, out, top=False, flat=False, short=False):
    """사진 1장(앞, 또는 앞+뒤가 한 장) 또는 front/back 두 장 -> 위=앞, 아래=뒤 한 장."""
    notes, got = [], []
    for f in files:
        rgb, alpha = load(f); ps, bg, how = pieces(rgb, alpha, top or short)
        if len(ps) > 2 or (len(files) > 1 and len(ps) > 1):
            raise Reject(f"{f.name}: 옷이 {len(ps)}벌로 보임. 한 벌만 나온 사진이 필요함")
        if how == "grabcut":
            notes.append("확인 필요: 배경이 단색이 아니라 자동으로 분리함")
        if how == "low":
            notes.append("확인 필요: 옷과 배경 색이 비슷함")
        if len(ps) == 2:                                  # 위아래로 붙었으면 위가 앞, 좌우로 붙었으면 왼쪽이 앞
            side = min(ps[0]["y"].stop, ps[1]["y"].stop) - max(ps[0]["y"].start, ps[1]["y"].start) > .5 * ps[0]["img"].shape[0]
            ps.sort(key=lambda p: p["x"].start if side else p["y"].start)
        else:
            side = False
        if top or short: ps = [dict(p, mask=fill_small(p["mask"])) for p in ps]
        got += [dict(p, how=how) for p in ps]; keep = len(files) == 1 and how == "plain" and not side
    for p in got:
        h, w = p["mask"].shape; s = skin_ratio(p); mid = p["mask"][int(.85 * h):int(.97 * h), int(.35 * w):int(.65 * w)]
        if not top and not short and h < 1.15 * w and mid.all(1).mean() > .5:
            raise Reject("바지가 아님(다리 갈라짐 없음): 상의면 product.json의 category를 top으로 적어 주세요")
        if not flat and .05 < s < (.25 if top else .6):                    # 갈색·노란 니트는 옷 전체가 피부색 범위에 들어가므로 상의는 일부만 피부색일 때만 거른다
            raise Reject("모델 착용 사진으로 보임(피부색 감지): 옷만 펼쳐 놓은 상품 사진이 필요함")
        if h < 250:
            raise Reject(f"사진이 너무 작음: 옷 높이 {h}px (250px 이상 필요)")
        if h < 700:
            notes.append(f"확인 필요: 해상도가 낮아 질감이 흐릴 수 있음(옷 높이 {h}px)")
    if keep:                                              # 이미 알맞은 사진은 화소를 건드리지 않는다
        Image.fromarray(rgb).save(out)
        return list(dict.fromkeys(notes))
    # 옷 색과 가장 다른 단색 배경 위에 앞, 뒤 순서로 다시 놓는다
    med = np.median(np.vstack([p["img"][p["mask"]] for p in got]), 0)
    bg = max(((244, 244, 244), (12, 12, 12)), key=lambda c: np.abs(np.array(c) - med).max())
    H = max(p["img"].shape[0] for p in got); tiles = []
    for p in got:
        k = H / p["img"].shape[0]; sz = (max(1, round(p["img"].shape[1] * k)), H)
        im = p["img"].copy(); near = ndimage.distance_transform_edt(~ndimage.binary_erosion(p["mask"], iterations=2), return_distances=False, return_indices=True)
        im = im[near[0], near[1]]                         # 가장자리에 묻은 배경색 제거
        im = cv2.resize(im, sz, interpolation=cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA)
        mk = cv2.resize(p["mask"].astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
        tiles.append(np.where(mk[..., None], im, np.array(bg, np.uint8)))
    pad = max(30, H // 20); W = max(t.shape[1] for t in tiles) + 2 * pad
    sheet = np.full((sum(t.shape[0] + pad for t in tiles) + pad, W, 3), bg, np.uint8); y = pad
    for t in tiles:
        x = (W - t.shape[1]) // 2; sheet[y:y + H, x:x + t.shape[1]] = t; y += H + pad
    Image.fromarray(sheet).save(out)
    return list(dict.fromkeys(notes))


def prepare(folder, out):
    """상품 폴더 -> dict(id, name, gender, sizes, fabric, stretch, image, notes)."""
    folder = Path(folder); j = folder / "product.json"
    if not j.exists():
        raise Reject("product.json이 없음")
    try:
        info = json.loads(j.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise Reject(f"product.json 형식 오류: {e}")
    g = str(info.get("gender", "")).lower(); g = {"여": "f", "여자": "f", "여성": "f", "남": "m", "남자": "m", "남성": "m", "공용": "fm", "남녀공용": "fm", "mf": "fm", "아동": "k", "유아": "k", "키즈": "k", "kids": "k"}.get(g, g)
    if g not in ("f", "m", "fm", "k"):
        raise Reject('gender는 "f", "m", "fm"(공용), "k"(아동) 중 하나여야 함')
    table = next((folder / n for n in ("size.txt", "size.csv", "size.tsv") if (folder / n).exists()), None)
    if table is None:
        raise Reject("치수표(size.txt)가 없음")
    dress = info.get("category") == "dress"; top = dress or info.get("category") == "top"; skirt = info.get("category") == "skirt"
    if info.get("category") not in (None, "pants", "top", "skirt", "dress"): raise Reject(f"아직 지원하지 않는 품목: {info['category']} (가능: pants, top, skirt, dress)")
    text = table.read_text(encoding="utf-8-sig"); sizes, notes = read_top_sizes(text, g == "k", str(info.get("name", "")), dress) if top else read_skirt_sizes(text) if skirt else read_sizes(text, g == "k")
    imgs = {p.stem.lower(): p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG}; close = imgs.pop("fabric", None)
    files = [imgs[k] for k in ("front", "back") if k in imgs] if "front" in imgs else list(imgs.values())
    if not files or ("front" not in imgs and len(files) > 1):
        raise Reject("사진 1장 또는 front.jpg/back.jpg가 필요함")
    fabric, n2 = read_fabric(info); cloth, n3 = read_cloth(info, fabric); n2 = n2 + n3; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    image = out / f"{folder.name}.png"; notes += n2 + prepare_photo(files, image, top or skirt, bool(info.get("flat")), not top and not skirt and max(z["length"] for z in sizes.values()) < SHORTS)
    st = info.get("max_stretch_pct"); w = None if top or skirt else info.get("waist_banding") or None
    if w not in (None, "전체", "일부", "없음"): raise Reject(f"waist_banding은 전체, 일부, 없음 중 하나여야 함: {w}")
    if w == "일부": notes.append("허리 일부만 고무줄: 늘어나는 정도를 몰라 고무줄 없이 계산")
    return dict(**({"band": True} if w == "전체" else {}), **({"dress": True} if dress else {}), id=folder.name, name=info.get("name") or folder.name, gender=g, sizes=sizes, fabric=fabric, cloth=cloth, stretch=st, kind="top" if top else "skirt" if skirt else "pants", closeup=str(close.resolve()) if close else None, closeup_cm=float(info.get("fabric_cm", 8)), lace=info.get("lace") == "소매",
                material=info.get("material", ""), note=info.get("note", ""), image=str(image.resolve()), notes=notes)
