"""치마의 압력·늘어남·당기는 힘·닿는 곳. 늘어나는 정도는 fabric.json 에서 결과 파일과 같은 이름(skirt_tennis, skirt_aline 등)을 찾아 쓴다. 화면(skirt.js)이 만든 재단 모양을 그대로 받아 잰다
  python3 comfort/skirt.py skirt.json 몸.glb out/feel/f/skirt_tennis.bin"""
import sys,json; from pathlib import Path; from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parent)); import press as PR, shop as SH; import numpy as np
def held(X,tri,band,gsm,pct,safe=1.3):
    """벨트나 고무줄로 잡은 허리의 재단 모양. 조이는 힘은 표에 없어, 마찰로 치마 무게를 버틸 만큼만 조였다고 본다(안전 1.3배)"""
    u,v=X[tri[:,1]]-X[tri[:,0]],X[tri[:,2]]-X[tri[:,0]]; A=np.linalg.norm(np.cross(u,v),axis=1)/2; B=X[band]; c=np.array([(B[:,0].min()+B[:,0].max())/2,(B[:,2].min()+B[:,2].max())/2]); q=B[:,[0,2]]-c; r=np.linalg.norm(q,axis=1); on=band[tri].all(1)
    p=safe*A.sum()*gsm/1000*9.81/(PR.MU*A[on].sum()); e=p*r.mean()/PR.stiff(pct); Y=X.copy(); Y[np.ix_(band,[0,2])]=c+q*((r-.0035)/r*(1-e))[:,None]; print(f"허리를 누르는 힘 {p:.0f}Pa, 조인 비율 {100*e:.2f}%",flush=True); return Y      # 화면의 치마는 몸에서 6mm 떨어져 있고 천은 2.5mm 까지 붙는다
def one(j):
    src,glb,name,PCT,HOLD=j; K=json.loads(Path(src).read_text()); X=np.array(K["rest"]).reshape(-1,3); tri=np.array(K["tri"]).reshape(-1,3); band=np.zeros(len(X),bool); band[K["waist"]]=1; c=PR.cloth(X,tri,held(X,tri,band,K["gsm"],PCT)[tri] if HOLD else None,K["gsm"],pct=PCT); r=PR.measure(c,PR.Body(glb),name,band,sub=SH.fine(PCT)); return name,r,c.sm,c.stretch,c.pull,c.gap,X
if __name__=="__main__":
    src,glb,o=sys.argv[1:4]; PCT=SH.FAB[Path(o).stem]["pct"]; HOLD=SH.FAB[Path(o).stem].get("hold",False)
    with get_context("spawn").Pool(2) as Q: G={g[0]:g[1:] for g in Q.imap(one,[(src,glb,n,PCT,HOLD) for n in PR.LEG])}
    from scipy.spatial import cKDTree
    X=G["서기"][5]; n=len(X); mir=cKDTree(X*[-1,1,1]).query(X)[1]; S=[(a,q) for a,b in (("서기",0),("걷기",1),("계단",1),("앉기",0),("뛰기",1)) for q in (np.arange(n),mir)[:1+b]]; pack=lambda k,s:b"".join(np.clip(G[a][k][q]*s,0,255).astype(np.uint8).tobytes() for a,q in S)
    o=Path(o); o.parent.mkdir(parents=True,exist_ok=True); o.write_bytes(np.array([n]+[0]*8,"<u2").tobytes()+np.zeros(3*n,"<i2").tobytes()+pack(1,100)+np.clip(G["서기"][4]*1000,0,255).astype(np.uint8).tobytes()+pack(2,500)+pack(3,.5)+pack(4,1e4)); print({a:g[0] for a,g in G.items()})
