"""늘려 입는 옷(레깅스)의 착용감. 화면의 옷은 이미 몸에 맞게 늘어난 모양이라, 늘리기 전 크기(rest.npz, pants_pipeline.py가 만든다)와 견줘 잰다
  python3 comfort/cling.py out n/okkane_leggings_3XL 만든폴더/okkane_leggings_3XL.rest.npz --band 48      band: 허리 고무줄이 늘어나는 정도(%)"""
import sys,json,time,argparse; from pathlib import Path; from multiprocessing import get_context
sys.path.insert(0,str(Path(__file__).resolve().parent)); import press as PR, shop as SH; import numpy as np
def one(j):
    glb,rest,gsm,name,pct,band=j; g=SH.GLB(glb); p=g.prim("pants_clean"); v=g.get(p["attributes"]["POSITION"]).astype(float); t=g.get(p["indices"]).reshape(-1,3).astype(int); X,tri=SH.weld(v,t); R=np.load(rest)["rest"][t]
    soft=np.where((X[tri][:,:,1]>X[:,1].max()-.04).all(1),pct/band,1.); c=PR.cloth(X,tri,R,gsm,soft=soft,pct=pct); r=PR.measure(c,PR.Body(glb),name,X[:,1]>X[:,1].max()-.04,sub=SH.fine(pct)); return name,r,(None if "error" in r else (c.start,c.sm,c.x.copy(),c.stretch,c.pull,c.gap)),0
if __name__=="__main__" and len(sys.argv)>1:
    a=argparse.ArgumentParser(); a.add_argument("out",type=Path); a.add_argument("item"); a.add_argument("rest"); a.add_argument("--band",type=float,default=48); a=a.parse_args(); D=json.loads((a.out/"items.json").read_text()); b,s=a.item.split("/"); q=next(p for p in D["products"] if b in p["by"] and s.startswith(p["id"]+"_")); fb=SH.FAB.get(q["id"]) or SH.guess(q); glb=a.out/f"{a.item}.glb"; t=time.time()
    with get_context("spawn").Pool(2) as Q: got=list(Q.imap(one,[(str(glb),a.rest,230,n,fb["pct"],a.band) for n in PR.LEG]))
    r={n:v for n,v,_,_ in got}; SH.feel(a.out/"feel"/f"{a.item}.bin",glb,got); o=a.out/"comfort.json"; J=json.loads(o.read_text()); J["items"][a.item]=dict(glb=SH.sha(glb),code="cling",gsm=230,fabric=fb,N_per_m=round(PR.stiff(fb["pct"])),ease=D["items"][a.item]["fit"]["waist"]["ease"],poses=r,seconds=round(time.time()-t)); o.write_text(json.dumps(J,ensure_ascii=False,indent=1)); print(json.dumps(r,ensure_ascii=False),round(time.time()-t),"초")

def one_top(j):
    """늘려 입는 상의(래시가드): 화면의 옷은 몸에 맞게 늘어난 모양이라, 둘레 방향만 실제 가슴 치수의 비율(k)로 줄인 것을 늘리기 전 크기로 본다. 소매통은 치수표에 없어 같은 비율로 어림했다"""
    glb,k,gsm,name,pct=j; X,tri,_,_=SH.load(glb,"top"); B=PR.Body(glb); C=X[tri].astype(float); m=C.mean(1); R=C.copy()
    for sd in (1,-1):
        S="L" if sd>0 else "R"; a=B.h["upperarm01."+S]; u=B.h["lowerarm01."+S]-a; u=u/np.linalg.norm(u); q=(np.sign(m[:,0])==sd)&(((m-a)@u)>.02)&(np.abs(m[:,0])>abs(a[0])); t=((C[q]-a)@u)[...,None]*u; R[q]=t+(C[q]-a-t)*k; R[q]+=a
        n=(np.sign(m[:,0])==sd)&~q; R[n]=C[n]*[k,1,k]
    c=PR.cloth(X,tri,R,gsm,pct=pct); r=PR.measure(c,B,name,None,sub=SH.fine(pct)); return name,r,(None if "error" in r else (c.start,c.sm,c.x.copy(),c.stretch,c.pull,c.gap))
def top(out,item,k,pct=25,gsm=230):
    """k: 실제 가슴 둘레 / 화면에 그린 가슴 둘레"""
    glb=out/f"{item}.glb"
    with get_context("spawn").Pool(2) as Q: got=list(Q.imap(one_top,[(str(glb),k,gsm,n,pct) for n in PR.ARM]))
    r={n:v for n,v,_ in got}
    if not all(g[2] for g in got): return r
    SH.feel_top(out/"feel"/f"{item}.bin",glb,[(*g,0) for g in got]); o=out/"comfort.json"; J=json.loads(o.read_text()); D=json.loads((out/"items.json").read_text()); J["items"][item]=dict(glb=SH.sha(glb),code="cling",gsm=gsm,fabric={"pct":pct,"from":"추정","weave":"니트","why":"래시가드. 혼용률이 상품 자료에 없어 니트로 봄"},N_per_m=round(PR.stiff(pct)),ease=D["items"][item]["fit"]["chest"]["ease"],poses=r); o.write_text(json.dumps(J,ensure_ascii=False,indent=1)); return r
