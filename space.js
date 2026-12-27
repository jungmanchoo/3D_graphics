// 몸과 옷 사이의 빈 공간을 보여 준다: 옷을 비치게 하고, 가슴(또는 허리) 높이에서 가로로 자른 몸 선과 옷 선 사이를 칠한다
// 치수표 숫자가 아니라 지금 화면에 있는 몸과 옷의 점으로 자른다. 그래서 움직이면 공간도 같이 변한다
import * as T from "three";
const N=96,V=()=>new T.Vector3();
const ARM=/upperarm|lowerarm|wrist|finger|metacarpal/;
export class Space{
  constructor(A,scene,where="전체"){this.A=A;this.where=where;this.scene=scene;this.rings=[];const b=A.body,P=b.geometry.attributes.position,I=b.geometry.attributes.skinIndex,W=b.geometry.attributes.skinWeight,arm=b.skeleton.bones.map(o=>ARM.test(o.name)),ix=(b.userData.full??b.geometry.index).array;
    const out=new Uint8Array(P.count);for(let i=0;i<P.count;i++){let w=0;for(let k=0;k<4;k++)if(arm[I.getComponent(i,k)])w+=W.getComponent(i,k);out[i]=w>.35?1:0}
    const add=(name,y,cloth)=>{const tri=[];for(let i=0;i<ix.length;i+=3){const a=ix[i],c=ix[i+1],d=ix[i+2];if(out[a]||out[c]||out[d])continue;const u=Math.min(P.getY(a),P.getY(c),P.getY(d)),v=Math.max(P.getY(a),P.getY(c),P.getY(d));if(v>y-.07&&u<y+.07)tri.push(a,c,d)}
      const use=[...new Set(tri)],at=new Map(use.map((v,k)=>[v,k])),near=use.reduce((m,i)=>Math.abs(P.getY(i)-y)+Math.abs(P.getX(i))<Math.abs(P.getY(m)-y)+Math.abs(P.getX(m))?i:m,use[0]);let bone=0,bw=0;for(let k=0;k<4;k++)if(W.getComponent(near,k)>bw){bw=W.getComponent(near,k);bone=I.getComponent(near,k)}
      const geo=new T.BufferGeometry();geo.setAttribute("position",new T.BufferAttribute(new Float32Array(N*6),3));const f=[];for(let i=0;i<N;i++){const j=(i+1)%N;f.push(2*i,2*i+1,2*j+1,2*i,2*j+1,2*j)}geo.setIndex(f);
      const band=new T.Mesh(geo,new T.MeshBasicMaterial({color:0x2f7bff,transparent:true,opacity:.5,side:T.DoubleSide,depthWrite:false})),line=(c)=>{const g=new T.BufferGeometry();g.setAttribute("position",new T.BufferAttribute(new Float32Array(N*3),3));const l=new T.LineLoop(g,new T.LineBasicMaterial({color:c,depthWrite:false,transparent:true}));return l},inn=line(0xffffff),outl=line(0x0b3fb0);
      for(const o of[band,inn,outl]){o.frustumCulled=false;o.renderOrder=9;scene.add(o)}this.rings.push({name,y,cloth,tri:tri.map(v=>at.get(v)),use,pos:new Float32Array(use.length*3),bone,band,inn,outl,rb:new Float32Array(N),rc:new Float32Array(N)})};
    // 가슴: 어깨 관절에서 키에 비례해 내려온 높이. 허리: 바지 윗선 바로 아래
    const sh=A.limbs[4].home.y;if(A.sway&&A.upper?.visible){const S=A.sway,g=A.upper.geometry.index.array,q=[];for(let i=0;i<g.length;i+=3){const a=S.map[g[i]],b=S.map[g[i+1]],c=S.map[g[i+2]];if(!S.arm[a]&&!S.arm[b]&&!S.arm[c])q.push(a,b,c)}add("가슴",sh*.895,()=>[S.x,q])}
    // 하의: 치마와 원피스는 바지와 다른 점을 쓴다
    const K=A.skirt,hip=A.limbs[0].home.y,k=sh/1.5,low=K?(y,t)=>{const X=K.now??A.phys?.x?.[A.phys.skirt];/* 화면에 그린 치마 자리로 자른다 */return[X?A.scale===1?X:X.map(v=>v*A.scale):[],X?t:[]]}:(y,t)=>[A.x,t],top=K?(K.dress?hip+.17*k:K.top):A.waistY;
    const R=K?K.rest:A.pRest,all=K?K.tri:A.pTri,put=(n,y)=>{const t=[];/* 입었을 때 그 높이에 있던 천만 자른다. 앉으면 허벅지 천이 같은 높이로 올라와 엉덩이 여유로 잘못 세어진다 */for(let i=0;i<all.length;i+=3)if([0,1,2].every(c=>Math.abs(R[3*all[i+c]+1]-y)<.09))t.push(all[i],all[i+1],all[i+2]);add(n,y,()=>low(y,t))};if(K?.dress&&!this.rings.length)put("가슴",sh*.895);if(all){put("허리",top-.02);put("엉덩이",Math.max(hip-.03*k,top-.2*k))}
    this.pick(where);
    this.wear(true)}
  names(){return[...(this.rings.length>1?["전체"]:[]),...this.rings.map(r=>r.name)]}
  pick(n){const one=this.rings.find(r=>r.name===n);this.show=one?[one]:this.rings;this.at=one?n:this.names()[0];for(const r of this.rings)this.see(r)}
  // 아직 자르지 못했거나 고르지 않은 고리는 숨긴다. 그리지 않은 고리가 엉뚱한 곳에 떠 있으면 안 된다
  see(r){for(const o of[r.band,r.inn,r.outl])o.visible=!!r.ok&&this.show.includes(r)}
  wear(on){const A=this.A;for(const o of[A.upper,A.cloth].filter(Boolean)){const m=o.material;m.transparent=on;m.opacity=on?.36:1;m.depthWrite=!on;m.needsUpdate=true}
    if(A.collar)A.collar.mesh.visible=!on;const u=A.body.userData;if(u?.full)A.body.geometry.setIndex(on?u.full:u.hid)}
  // 자른 면: 몸의 등뼈가 기울면 함께 기운다
  step(){const A=this.A,b=A.body,sk=b.skeleton;for(const r of this.show){const M=new T.Matrix4().multiplyMatrices(sk.bones[r.bone].matrixWorld,sk.boneInverses[r.bone]).multiply(b.bindMatrix),o=V().set(0,r.y,0).applyMatrix4(M),X=V().set(1,0,0).transformDirection(M),n=V().set(0,1,0).transformDirection(M),Z=V().crossVectors(X,n),v=V();
      r.use.forEach((i,k)=>{b.getVertexPosition(i,v);v.applyMatrix4(b.matrixWorld);v.toArray(r.pos,3*k)});
      const cut=(x,tri)=>{const s=[],d=i=>(x[3*i]-o.x)*n.x+(x[3*i+1]-o.y)*n.y+(x[3*i+2]-o.z)*n.z,put=(i,j,a,c)=>{const t=a/(a-c),q=[0,1,2].map(m=>x[3*i+m]+(x[3*j+m]-x[3*i+m])*t-o.getComponent(m));s.push(q[0]*X.x+q[1]*X.y+q[2]*X.z,q[0]*Z.x+q[1]*Z.y+q[2]*Z.z)};
        for(let i=0;i<tri.length;i+=3){const t=[tri[i],tri[i+1],tri[i+2]],e=t.map(d);if(e.every(q=>q>0)||e.every(q=>q<=0)||e.some(q=>Math.abs(q)>.12))continue;for(let k=0;k<3;k++){const l=(k+1)%3;if(e[k]>0!==e[l]>0)put(t[k],t[l],e[k],e[l])}}return s},
      B=cut(r.pos,r.tri),C=cut(...r.cloth());if(B.length<40||C.length<40){r.ok=false;this.see(r);continue}
      let x0=9,x1=-9,z0=9,z1=-9;for(let i=0;i<B.length;i+=2){x0=Math.min(x0,B[i]);x1=Math.max(x1,B[i]);z0=Math.min(z0,B[i+1]);z1=Math.max(z1,B[i+1])}const cx=(x0+x1)/2,cz=(z0+z1)/2;
      // 가운데에서 본 방향마다 가장 바깥 거리. 선분을 따라 방향을 채운다
      const polar=(s,out)=>{out.fill(0);for(let i=0;i<s.length;i+=4){const ax=s[i]-cx,az=s[i+1]-cz,bx=s[i+2]-cx,bz=s[i+3]-cz;for(let k=0;k<=6;k++){const t=k/6,x=ax+(bx-ax)*t,z=az+(bz-az)*t,a=Math.round((Math.atan2(z,x)/(2*Math.PI)+1)*N)%N;out[a]=Math.max(out[a],Math.hypot(x,z))}}for(let q=0;q<4;q++)for(let i=0;i<N;i++)if(!out[i]){const a=out[(i+N-1)%N],c=out[(i+1)%N];if(a||c)out[i]=a&&c?(a+c)/2:a||c}const c=out.slice();for(let i=0;i<N;i++)out[i]=(c[(i+N-1)%N]+2*c[i]+c[(i+1)%N])/4};
      polar(B,r.rb);polar(C,r.rc);const g=r.band.geometry.attributes.position,p=r.inn.geometry.attributes.position,q=r.outl.geometry.attributes.position;for(let i=0;i<N;i++){const a=2*Math.PI*i/N,ca=Math.cos(a),sa=Math.sin(a);/* 고리의 뒤쪽은 몸에 가려지게 그린다. 다 비쳐 보이면 몸 앞에 떠 있는 것처럼 보인다. 몸과 천에 파묻히지 않게 조금만 밖으로 뺀다 */[r.rb[i]+.002,Math.max(r.rb[i],r.rc[i])+.005].forEach((h,k)=>{const x=cx+ca*h,z=cz+sa*h,w=[0,1,2].map(m=>o.getComponent(m)+X.getComponent(m)*x+Z.getComponent(m)*z);g.setXYZ(2*i+k,...w);(k?q:p).setXYZ(i,...w)})}g.needsUpdate=p.needsUpdate=q.needsUpdate=true;r.ok=true;this.see(r)}}
  // 위에서 내려다본 그림. 앞이 아래쪽이다. 살색은 몸, 파란색은 빈 공간
  draw(c){const L=this.show.filter(r=>r.ok),x=c.getContext("2d"),m=L.length,W=c.width/m,H=m>1?170:250;if(c.height!==H)c.height=H;x.clearRect(0,0,c.width,H);const s=Math.min(W/.52,(H-(m>1?26:0))/.42);L.forEach((r,k)=>{const X=W*(k+.5),Y=m>1?(H-26)/2:H/2,path=R=>{x.beginPath();for(let i=0;i<=N;i++){const a=2*Math.PI*(i%N)/N,h=Math.max(r.rb[i%N],R[i%N]);x.lineTo(X+Math.cos(a)*h*s,Y+Math.sin(a)*h*s)}x.closePath()};path(r.rc);x.fillStyle="#2f7bff";x.fill();path(r.rb);x.fillStyle="#cdbfb2";x.fill();if(m>1){x.fillStyle="#fff";x.font="20px system-ui,sans-serif";x.textAlign="center";x.fillText(r.name,X,H-2)}})}
  // 둘레를 따라 천이 몸에서 떨어진 거리의 평균(cm)
  gaps(){return this.show.filter(r=>r.ok).map(r=>{let s=0;for(let i=0;i<N;i++)s+=Math.max(0,r.rc[i]-r.rb[i]);return[r.name,s/N*100]})}
  off(){this.wear(false);for(const r of this.rings)for(const o of[r.band,r.inn,r.outl]){this.scene.remove(o);o.geometry.dispose();o.material.dispose()}this.rings=[]}
}
