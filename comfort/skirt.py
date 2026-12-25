"""테니스 스커트의 압력·늘어남·당기는 힘·닿는 곳. 화면(skirt.js)이 만든 재단 모양을 그대로 받아 잰다
  python3 comfort/skirt.py skirt.json 몸.glb out/feel/f/skirt_tennis.bin"""
import sys,json; from pathlib import Path; from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parent)); import press as PR, shop as SH; import numpy as np
PCT=SH.FAB["skirt_tennis"]["pct"]
def one(j):
    src,glb,name=j; K=json.loads(Path(src).read_text()); X=np.array(K["rest"]).reshape(-1,3); tri=np.array(K["tri"]).reshape(-1,3); band=np.zeros(len(X),bool); band[K["waist"]]=1; c=PR.cloth(X,tri,None,K["gsm"],pct=PCT); r=PR.measure(c,PR.Body(glb),name,band,sub=SH.fine(PCT)); return name,r,c.sm,c.stretch,c.pull,c.gap,X
if __name__=="__main__":
    src,glb,o=sys.argv[1:4]
    with get_context("spawn").Pool(2) as Q: G={g[0]:g[1:] for g in Q.imap(one,[(src,glb,n) for n in PR.LEG])}
    from scipy.spatial import cKDTree
    X=G["서기"][5]; n=len(X); mir=cKDTree(X*[-1,1,1]).query(X)[1]; S=[(a,q) for a,b in (("서기",0),("걷기",1),("계단",1),("앉기",0),("뛰기",1)) for q in (np.arange(n),mir)[:1+b]]; pack=lambda k,s:b"".join(np.clip(G[a][k][q]*s,0,255).astype(np.uint8).tobytes() for a,q in S)
    o=Path(o); o.parent.mkdir(parents=True,exist_ok=True); o.write_bytes(np.array([n]+[0]*8,"<u2").tobytes()+np.zeros(3*n,"<i2").tobytes()+pack(1,100)+np.clip(G["서기"][4]*1000,0,255).astype(np.uint8).tobytes()+pack(2,500)+pack(3,.5)+pack(4,1e4)); print({a:g[0] for a,g in G.items()})
