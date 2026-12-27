"""등 굽힘 모델: 카메라 한 대로 읽은 어깨, 골반, 무릎 자리만 보고 골반이 얼마나 숙였고 등뼈가 얼마나 굽었는지 맞힌다.
우리 아바타(Anny, Apache-2.0)의 뼈대를 여러 자세로 움직여 만든 자료로만 배운다. 남의 모델, 자료, 코드는 쓰지 않는다.
  python3 spine_train.py 몸1.glb 몸2.glb ... --hold 배울 때 쓰지 않고 확인에만 쓸 몸.glb --out spine.json"""
import sys,json,argparse,time; from pathlib import Path; import numpy as np, torch
ROOT=Path(__file__).resolve().parent.parent; sys.path[:0]=[str(ROOT),str(ROOT/"comfort")]
SP=["spine05","spine04","spine03","spine02","spine01"]; r=np.random.default_rng(7)
def rot(ax,a):
    """축마다 도는 행렬 (n,3,3). 0 x축(앞으로 숙임이 +), 1 y축(비틀기), 2 z축(옆으로)"""
    c,s=np.cos(a),np.sin(a); M=np.zeros((len(a),3,3)); i,j=(ax+1)%3,(ax+2)%3; M[:,ax,ax]=1; M[:,i,i]=c; M[:,j,j]=c; M[:,i,j]=-s; M[:,j,i]=s; return M
def bones(glb):
    import press as PR; B=PR.Body(glb); h=B.h; L=lambda a:np.asarray(h[a],float); hip=(L("upperleg01.L")+L("upperleg01.R"))/2; v=B.v; top=v[:,1].max(); head=L("head"); ear=head+[0,.35*(top-head[1]),.01]; nose=head+[0,.28*(top-head[1]),.11]
    return dict(hip=np.stack([L("upperleg01.L"),L("upperleg01.R")])-hip,sp=np.stack([L(q) for q in SP])-hip,neck=L("neck02")-hip,sh=np.stack([L("upperarm01.L"),L("upperarm01.R")])-hip,ear=np.stack([ear+[.075,0,0],ear-[.075,0,0]])-hip,nose=nose-hip,knee=np.stack([L("lowerleg01.L"),L("lowerleg01.R")])-hip)
def make(B,n):
    """골반 숙임 P, 등뼈 굽힘 S(다섯 뼈의 합), 옆으로 굽힘, 비틀기, 고개, 무릎, 보는 방향을 따로따로 뽑는다"""
    sz=r.uniform(.92,1.08,(n,1,1)); u=lambda a,b:np.radians(r.uniform(a,b,n)); still=r.random(n)<.25
    P,S=u(-15,75),u(-15,75); P[still]=u(-6,6)[still]; S[still]=u(-6,8)[still]; sP,sS,tw=u(-15,15),u(-30,30),u(-40,40)
    w=r.dirichlet([3]*5,n); R=rot(1,u(0,0))@rot(2,sP)@rot(0,P); G=R.copy(); pos=np.einsum("nij,j->ni",R,B["sp"][0]); at=lambda G,p,q0,q:p+np.einsum("nij,j->ni",G,q-q0)
    for k in range(5):
        if k: pos=at(G,pos,B["sp"][k-1],B["sp"][k])
        G=G@rot(1,tw*w[:,k])@rot(2,sS*w[:,k])@rot(0,S*w[:,k])
    C,c0=G,B["sp"][4]; sh=np.stack([at(C,pos,c0,q) for q in B["sh"]],1)+r.normal(0,.012,(n,2,3)); nk=at(C,pos,c0,B["neck"]); H=C@rot(1,u(-50,50))@rot(0,u(-45,35)); ear=[at(H,nk,B["neck"],q) for q in B["ear"]]; nose=at(H,nk,B["neck"],B["nose"]); hip=np.stack([np.einsum("nij,j->ni",R,q) for q in B["hip"]],1)
    kn=[]
    for i in (0,1): a=u(-10,95); a[r.random(n)<.6]*=.12; kn.append(np.einsum("nij,j->ni",rot(2,u(-15,15))@rot(0,-a),B["knee"][i]-B["hip"][i])+hip[:,i])
    X=np.stack([sh[:,0],sh[:,1],hip[:,0],hip[:,1],ear[0],ear[1],nose,*kn],1)*sz; up=np.linalg.norm((B["sh"]).mean(0))*sz[:,0,0]
    X=X+r.normal(0,.012,(n,len(X[0]),3))
    V=rot(1,u(-180,180)); X=np.einsum("nij,nkj->nki",V,X); X[...,2]=X[...,2]*r.uniform(.7,1.15,(n,1))+X[...,1]*np.tan(u(-5,25))[:,None]+r.normal(0,.03,X.shape[:2])   # 앞뒤 깊이는 카메라 한 대로 잘 읽히지 않고, 똑바로 서 있어도 15~20도 앞으로 쏠렸다고 읽힌다(녹화에서 확인)
    return feats(X,up*r.normal(1,.03,n)),np.stack([P,S,sP,sS],1)
def feats(X,up):
    """얼굴이 화면에 없어도 되게 머리 자리는 쓰지 않는다. 보는 방향을 없애고(어깨선+골반선을 가로로 둔다) 서 있을 때의 몸통 길이로 나눈다"""
    hip=(X[:,2]+X[:,3])/2; d=(X[:,0]-X[:,1])+(X[:,2]-X[:,3]); y=np.arctan2(d[:,2],d[:,0]); c,s=np.cos(y),np.sin(y); Q=X-hip[:,None]; x=Q[...,0]*c[:,None]+Q[...,2]*s[:,None]; z=-Q[...,0]*s[:,None]+Q[...,2]*c[:,None]; F=np.stack([x,Q[...,1],z],-1)/up[:,None,None]
    m=(F[:,0]+F[:,1])/2; return np.concatenate([m,F[:,0]-F[:,1],F[:,2]-F[:,3],F[:,7]-F[:,2],F[:,8]-F[:,3],np.linalg.norm(m,axis=1)[:,None],c[:,None],s[:,None]],1)
def rule(F):
    """지금 화면의 계산: 몸통이 기운 각도를 골반 55, 허리 45로 나눈다"""
    a=np.arctan2(F[:,2],F[:,1]); b=np.arctan2(-F[:,0],np.hypot(F[:,1],F[:,2])); return np.stack([a*.55,a*.45,b*.55,b*.45],1)
def rule2(F):
    """화면의 실제 어림: 깊이를 믿지 않고 몸통이 짧아진 정도로 기운 각도를 안다"""
    q=np.clip(np.hypot(F[:,0]*F[:,-2],1*F[:,1]),0,1); w=np.arccos(q); t=np.clip((1-q-.08)/.10,0,1); w=w*t*t*(3-2*t); b=np.arctan2(-F[:,0],np.abs(F[:,1])+1e-6); return np.stack([w*.55,w*.45,b*.55,b*.45],1)
def main():
    a=argparse.ArgumentParser(); a.add_argument("glb",nargs="+"); a.add_argument("--hold",required=True); a.add_argument("--out",required=True); a.add_argument("--n",type=int,default=400000); a=a.parse_args(); torch.manual_seed(7); torch.set_num_threads(2)
    D=[make(bones(g),a.n//len(a.glb)) for g in a.glb]; X=np.concatenate([d[0] for d in D]).astype("f4"); Y=np.concatenate([d[1] for d in D]).astype("f4"); Xt,Yt=make(bones(a.hold),40000); mu,sd=X.mean(0),X.std(0)+1e-6
    N=torch.nn; net=N.Sequential(N.Linear(X.shape[1],48),N.Tanh(),N.Linear(48,48),N.Tanh(),N.Linear(48,4)); T=lambda q:torch.tensor(((q-mu)/sd).astype("f4")); A,B=T(X),torch.tensor(Y); E=40; bs=2048; opt=torch.optim.Adam(net.parameters(),3e-3); sch=torch.optim.lr_scheduler.OneCycleLR(opt,6e-3,total_steps=E*(len(A)//bs)); t=time.time()
    for e in range(E):
        for i in torch.randperm(len(A))[:len(A)//bs*bs].split(bs): l=N.functional.smooth_l1_loss(net(A[i]),B[i],beta=.1); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad(): O=net(T(Xt)).numpy()
    big=np.degrees(Yt[:,0]+Yt[:,1])>30; dg=lambda p,m:np.degrees(np.abs(p-Yt))[m].mean(0).round(1).tolist(); rep={n:dict(all=dg(p,slice(None)),bent=dg(p,big)) for n,p in (("model",O),("now",rule2(Xt)),("split",rule(Xt)))}
    print("배운 시간",round(time.time()-t),"초"); print("평균 오차(도): 골반 숙임, 등 굽힘, 골반 옆, 등 옆"); [print(k,v) for k,v in rep.items()]
    W=[p.detach().numpy().round(4).tolist() for p in net.parameters()]; Path(a.out).write_text(json.dumps(dict(mu=mu.round(5).tolist(),sd=sd.round(5).tolist(),w=W,report=rep)))
if __name__=="__main__": main()
