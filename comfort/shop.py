"""등록된 상품(out/items.json)의 옷을 화면에 나오는 몸과 옷 그대로 읽어 동작별 압력을 재고 out/comfort.json 에 쓴다.
  python3 comfort/shop.py out [--body f] [--only slacks] [--jobs 8]     없거나 낡은 것만 계산. --jobs는 함께 계산할 개수(기본은 코어 수)
천 무게는 상품에 적혀 있으면 그 값, 없으면 230 g/m2
"""
import os,sys,json,time,argparse,hashlib; from pathlib import Path; from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parent)); import press as PR; import numpy as np; from advise import advise
from pants_pipeline import GLB,weld
FAB=json.loads((PR.R/"comfort/fabric.json").read_text(encoding="utf-8")); KID=("k","c"); CODE=("comfort/press.py","comfort/shop.py","comfort/fold.py","comfort/gwn.c","engine/cloth.c","study/force.py","study/study_pants.py")
WEAVE=((None,r"양가죽|스웨이드|시어링|무스탕|\bfur\b|퍼 자켓|shearling"),          # 가죽과 털은 둘 다 아니다. 위에서부터 먼저 맞는 것을 쓴다
    ("직물",r"다운|패딩|padded|\bdown\b|인슐레이션|고어텍스|윈드브레이커|바람막이|n2b|파카|parka|더플|duffle|pea coat"),
    ("니트",r"니트|knit|sweater|cardigan|맨투맨|스웻|sweat|후디|hoody|후드\s*집업|풀집업|집업 티셔츠|티셔츠|롱슬리브|플리스|fleece|쉐르파|기모|트레이닝|트랙 탑|레깅스|레이어드|warm touch|이너|테니스 긴팔|저지|메시"),
    ("직물",r"데님|denim|진 블루|플리티드 진|셔츠|shirt|슬랙스|부츠컷|트위드|치노|chino|코듀로이|corduroy|우븐|몰스킨|소프트쉘|카고|메카닉|페인터|카펜터|카펜더|hbt|\bwool\b|울 |utility|wrap dress|patch pocket|루즈스트레이트|테이퍼드|클라이밍 팬츠"))
def weave(q):
    """천을 짠 방식: 직물(실을 가로세로로 엮음. 청바지, 셔츠, 바람막이), 니트(고리를 엮음. 티셔츠, 맨투맨). 상품 이름으로 정하고 모르면 None"""
    import re; return next((k for k,w in WEAVE if re.search(w,q["name"]+" ",re.I)),None)
def guess(q):
    """잰 값이 없는 새 옷의 늘어나는 정도(%). 짠 방식이 먼저이고, 직물일 때만 스판이 크게 바꾼다"""
    import re; w=weave(q); m=re.split(r"배색|안감|주머니감|충전재",q.get("material") or q.get("note") or "")[0]; pu=max([float(a) for a in re.findall(r"(?:폴리우레탄|엘라스틴|엘라스탄|스판덱스|스판|polyurethane|spandex|elastane)\s*(\d+(?:\.\d+)?)\s*%",m,re.I)]+[0])
    if w is None: return {}
    return {"pct":25 if w=="니트" else 20 if pu>=2 else 10 if pu>=1 else 2.5,"from":"추정","weave":w,"why":f"{w}, 스판 {pu:g}%. 상품 이름과 소재 비율로 정함"}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SAME=("0ae3365c6326bf72b04b28d4fdb52a08d067f4cfb188c8e5c61a93d5cff3c4ff","a4c8f32438f7f9d40dd7b8be971d06a3885f060c750315d0b68457dba5cadee9")   # 여러 벌을 함께 계산하기 전의 코드. 결과가 같아 이 코드로 잰 옷은 다시 재지 않는다
def load(glb,kind):
    g=GLB(glb); p=g.prim("top_clean" if kind=="top" else "pants_clean"); a=p["attributes"]; v=g.get(a["POSITION"]).astype(float); t=g.get(p["indices"]).reshape(-1,3).astype(int); X,tri=weld(v,t)
    if kind!="top": return X,tri,None,X[:,1]>X[:,1].max()-.04
    if "TEXCOORD_1" not in a: return X,tri,None,None
    q=g.get(a["TEXCOORD_1"]).astype(float)[t]; e=np.vstack([q[:,k]-q[:,(k+1)%3] for k in range(3)]); l=np.concatenate([np.linalg.norm(v[t[:,k]]-v[t[:,(k+1)%3]],axis=1) for k in range(3)])    # 천 무늬 좌표 = 옷본 위치 / 무늬 크기. 무늬 크기를 되찾아 옷본을 얻는다
    u,w=np.abs(e[:,0]),np.abs(e[:,1]); A,B=(w<.05*u)&(u>1e-4),(u<.05*w)&(w>1e-4); s=np.array([np.median(l[A]/u[A]),np.median(l[B]/w[B])]); return X,tri,q*s,None
# 뻣뻣한 천은 잘게 나눠야 답이 멈춘다. 60으로는 데님이 앉을 때 압력이 다섯 배까지 크게 나왔다
fine=lambda pct: 60 if not pct else 120 if pct>=15 else 160 if pct>=8 else 240
def across(X,tri,cor):
    """삼각형마다 몸을 두르는 쪽(가로)이 천의 원래 좌표에서 어느 방향인지"""
    e=np.stack([X[tri[:,1]]-X[tri[:,0]],X[tri[:,2]]-X[tri[:,0]]],1); r=np.stack([cor[:,1]-cor[:,0],cor[:,2]-cor[:,0]],1); n=np.cross(e[:,0],e[:,1]); h=np.stack([n[:,2],0*n[:,0],-n[:,0]],1); h/=np.linalg.norm(h,axis=1)[:,None]+1e-12
    G=np.einsum("tik,tjk->tij",e,e)+1e-14*np.eye(2); a=np.linalg.solve(G,np.einsum("tik,tk->ti",e,h)[:,:,None])[:,:,0]; d=np.einsum("ti,tik->tk",a,r); return d/(np.linalg.norm(d,axis=1)[:,None]+1e-12)
def snug(X,tri,cor,B,chest):
    """몸보다 작은 상의는 화면에 몸에 맞춰 늘린 모양으로 그려져 있다. 그 모양을 원래 크기로 보면 조임이 0이 되므로, 천의 원래 둘레를 치수표로 되돌린다. 소매는 그대로 둔다"""
    from scipy.spatial import cKDTree
    if not chest or chest["ease"]>=0: return cor
    q=X[tri] if cor is None else cor; arm=B.arm[cKDTree(B.v).query(X)[1]]; y=B.hip+.30*B.k; d=X[tri][:,:,1]-y; m=((d>0).sum(1)%3>0)&(arm[tri].max(1)<.5); L=0.
    for t in np.where(m)[0]:                                    # 가슴 아래 높이에서 자른 천의 원래 둘레. 이미 치수표만 하면 손대지 않는다
        p=[q[t,a]+(q[t,b]-q[t,a])*d[t,a]/(d[t,a]-d[t,b]) for a,b in ((0,1),(1,2),(2,0)) if (d[t,a]>0)!=(d[t,b]>0)]; L+=np.linalg.norm(p[0]-p[1])
    if 100*L<=chest["garment"]*1.03: return cor
    s=1-(1-chest["garment"]/chest["body"])*(1-np.clip(arm[tri].mean(1)/.5,0,1)); h=across(X,tri,q); return q+((s-1)[:,None]*np.einsum("tik,tk->ti",q,h))[:,:,None]*h[:,None]
def one(job):
    glb,kind,gsm,name,pct,*chest=job; t=time.time(); X,tri,cor,band=load(glb,kind); cor=snug(X,tri,cor,PR.Body(glb),chest[0]) if kind=="top" and chest else cor; c=PR.cloth(X,tri,cor,gsm,pct=pct); r=PR.measure(c,PR.Body(glb),name,band,sub=fine(pct)); return name,r,(None if "error" in r else (c.start,c.sm,c.x.copy(),c.stretch,c.pull,c.gap)),time.time()-t
def room(g,x):
    from scipy.spatial import cKDTree
    b=g.prim("Anny_Body"); B=g.get(b["attributes"]["POSITION"]).astype(float); t=g.get(b["indices"]).reshape(-1,3).astype(int); return np.clip(cKDTree(np.vstack([B,B[t].mean(1)])).query(x)[0]*1000,0,255).astype(np.uint8)
def extra(G,i,j):
    """압력 지도 뒤에 붙이는 세 가지 지도(각 8장): 늘어남 0.2%, 당기는 힘 2 N/m, 몸까지의 거리 0.1mm 단위 u8"""
    if any(len(G[n][1])<6 for n in ("서기","걷기","계단","앉기","뛰기")): return b""
    return b"".join(np.clip(G[n][1][k][q]*s,0,255).astype(np.uint8).tobytes() for k,s in ((3,500),(4,.5),(5,1e4)) for n,both in (("서기",0),("걷기",1),("계단",1),("앉기",0),("뛰기",1)) for q in (i,j)[:1+both])
def feel(o,glb,got):
    """화면에서 옷에 물들일 압력 지도와 흘러내린 모양. 화면에 그리는 점 순서로 적는다
    u16 점 수, u16 허리 압력(Pa) 8개, i16 서 있을 때 옮겨 간 거리(0.1mm) xyz, u8 압력(10Pa) 지도 8장: 서기, 걷기 왼/오, 계단 왼/오, 앉기, 뛰기 왼/오, u8 서 있을 때 몸과 옷 사이(mm)"""
    from scipy.spatial import cKDTree
    g=GLB(glb); v=g.get(g.prim("pants_clean")["attributes"]["POSITION"]).astype(float); G=Poses({n:(r,d) for n,r,d,_ in got}); X=G["서기"][1][0]; t=cKDTree(X); i=t.query(v)[1]; j=t.query(v*[-1,1,1])[1]; m=[]; w=[]
    for n,both in (("서기",0),("걷기",1),("계단",1),("앉기",0),("뛰기",1)):
        for q in (i,j)[:1+both]: m.append(np.clip(G[n][1][1][q]*100,0,255).astype(np.uint8)); w.append(int(G[n][0]["허리"]["kPa"]*1000))
    D=np.clip((G["서기"][1][2]-X)[i]*1e4,-32000,32000).astype("<i2"); o.parent.mkdir(parents=True,exist_ok=True); o.write_bytes(np.array([len(v),*w],"<u2").tobytes()+D.tobytes()+np.vstack(m).tobytes()+room(g,v+D/1e4).tobytes()+extra(G,i,j))
def sleeve(glb,v):
    """상의에서 팔꿈치 아래를 덮는 점. 소매통은 치수표에 없어 짐작한 값이라 색을 보여 주지 않는다"""
    from scipy.spatial import cKDTree
    P=PR.Body(glb); m=(P.part["아래팔"]|P.hand)[cKDTree(P.v).query(v)[1]]; t=cKDTree(v[m]); return m|(t.query(v)[0]<.04)      # 경계에 점이 남지 않게 4cm 더 뺀다
def feel_top(o,glb,got):
    """상의의 지도. 파일 꼴은 바지와 같다. 지도 8장 가운데 0 서기, 1 팔 앞으로, 5 앉기를 쓰고 나머지는 서기로 채운다. 옮겨 간 거리와 허리 압력은 0"""
    from scipy.spatial import cKDTree
    g=GLB(glb); v=g.get(g.prim("top_clean")["attributes"]["POSITION"]).astype(float); G=Poses({n:d for n,_,d,_ in got}); i=cKDTree(G["서기"][0]).query(v)[1]; S=["서기","팔 앞으로","서기","서기","서기","앉기","서기","서기"]; n=len(v); no=sleeve(glb,v); pack=lambda k,s:b"".join(np.where(no,255 if k==5 else 0,np.clip(G[p][k][i]*s,0,255)).astype(np.uint8).tobytes() for p in S)
    o.parent.mkdir(parents=True,exist_ok=True); o.write_bytes(np.array([n]+[0]*8,"<u2").tobytes()+np.zeros(3*n,"<i2").tobytes()+pack(1,100)+np.clip(G["서기"][5]*1000,0,255).astype(np.uint8)[i].tobytes()+pack(3,500)+pack(4,.5)+pack(5,1e4))
QUICK=("서기","앉기")   # --quick: 두 동작만 잰다. 나머지 동작의 지도는 서기로 채우고, 숫자는 적지 않는다
class Poses(dict):
    def __missing__(s,k): return s["서기"]
def todo(a,D,J,ver):
    """다시 재야 하는 옷만 고른다. (이름, 3D 파일, 지문, 상품, 등록 정보, 천 무게, 천 정보, 자세)"""
    for q in D["products"]:
        if a.only and q["id"] not in a.only.split(","): continue
        for body,sizes in q["by"].items():
            if body in KID or (a.body and body!=a.body): continue
            for z in sizes:
                k=f"{body}/{q['id']}_{z}"; glb=a.out/f"{k}.glb"; it=D["items"].get(k)
                if not it or not glb.is_file(): continue
                h=sha(glb); old=J["items"].get(k,{}); fb=FAB.get(q["id"]) or guess(q)
                if old.get("glb")==h and old.get("code") in (ver,*SAME) and (a.quick or not old.get("quick")) and old.get("fabric")==(fb or None) and (a.out/"feel"/f"{k}.bin").is_file(): continue
                yield k,glb,h,q,it,(it.get("cloth") or {}).get("gsm",230),fb,QUICK if a.quick else PR.ARM if q["kind"]=="top" else PR.LEG
def main():
    a=argparse.ArgumentParser(); a.add_argument("out",type=Path); a.add_argument("--body"); a.add_argument("--only"); a.add_argument("--quick",action="store_true",help="서기와 앉기만 잼. 옷이 많을 때"); a.add_argument("--jobs",type=int,default=int(os.environ.get("COMFORT_CORES") or os.cpu_count() or 1)); a=a.parse_args(); D=json.loads((a.out/"items.json").read_text()); o=a.out/"comfort.json"; J=json.loads(o.read_text()) if o.is_file() else dict(items={}); ver=hashlib.sha256("".join(sha(PR.R/c) for c in CODE).encode()).hexdigest()
    J["assumed"]=dict(cloth_N_per_m=PR.K,friction=PR.MU,note="fabric이 있는 바지는 늘어남에서 뻣뻣함을 얻었다. 나머지와 마찰은 가정한 값. 입어 보고 확인하지 않았다")
    todos=list(todo(a,D,J,ver)); t0=time.time()
    with get_context("spawn").Pool(max(1,a.jobs)) as pool:
        # 여러 옷의 자세를 한 줄로 세워 나눠 준다. 옷마다 기다리면 자세가 3개인 상의에서 남는 코어가 논다
        line=pool.imap(one,[(str(glb),q["kind"],gsm,n,fb.get("pct"),it["fit"].get("chest")) for _,glb,_,q,it,gsm,fb,poses in todos for n in poses])
        for i,(k,glb,h,q,it,gsm,fb,poses) in enumerate(todos,1):
            got=[next(line) for _ in poses]; pct=fb.get("pct"); r={n:v for n,v,_,_ in got}; (feel_top if q["kind"]=="top" else feel)(a.out/"feel"/f"{k}.bin",glb,got) if all(g[2] for g in got) else None
            fit=it["fit"].get("waist") or it["fit"].get("chest") or {}; J["items"][k]=dict(glb=h,code=ver,gsm=gsm,fabric=fb or None,N_per_m=round(PR.stiff(pct)) if pct else PR.K,ease=fit.get("ease"),poses=r,**(dict(quick=True) if a.quick else {}),seconds=round(sum(g[3] for g in got))); w=o.with_suffix(".tmp"); w.write_text(json.dumps(J,ensure_ascii=False,indent=1)); w.replace(o); print(f"{i}/{len(todos)}",k,r,"계산",round(sum(g[3] for g in got)),"초, 시작부터",round(time.time()-t0),"초",flush=True)
    J["advice"]={}
    for q in D["products"]:                                      # 추천은 사이즈끼리 견준 결과라 다 잰 뒤에 만든다. 치수를 몸에 맞춰 만든 "맞춤"은 파는 사이즈가 아니라 뺀다
        for body,sizes in q["by"].items():
            S={z:J["items"][f"{body}/{q['id']}_{z}"] for z in sizes if z!="맞춤" and f"{body}/{q['id']}_{z}" in J["items"]}
            if len(S)>1: J["advice"][f"{body}/{q['id']}"]=advise(dict(sorted(S.items(),key=lambda k:k[1]["ease"] if k[1]["ease"] is not None else 0)))
    o.write_text(json.dumps(J,ensure_ascii=False,indent=1))
if __name__=="__main__": main()
