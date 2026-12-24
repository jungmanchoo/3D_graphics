// 착용감을 눈으로 보여 준다: 조이는 곳은 빨갛게, 여유 있는 곳은 파랗게 물들고, 허리 밴드 위로 살이 올라오고, 큰 바지는 걸음마다 내려간다
// 압력 지도와 내려간 모양은 comfort/shop.py 가 계산한 값이다. 살이 올라오는 높이는 허리 압력에 비례하게 정한 표현이다
import * as T from "three";
// 색 띠: 0 흰색, 파랑, 초록, 노랑, 빨강 순서. 옷과 메시 선과 눈금이 같은 띠를 쓴다
export const RAMP="vec3 ramp(float v){v=clamp(v,0.,1.);vec3 c=mix(vec3(.82),vec3(.1,.42,1.),smoothstep(0.,.12,v));c=mix(c,vec3(.02,.72,.62),smoothstep(.12,.32,v));c=mix(c,vec3(.12,.75,.05),smoothstep(.32,.5,v));c=mix(c,vec3(1.,.72,.01),smoothstep(.5,.72,v));return mix(c,vec3(.9,.02,.01),smoothstep(.72,1.,v));}\n";
// 지도마다 가장 진한 색이 뜻하는 값
export const RANGE={press:2,stretch:12,pull:200};
// 계산에 쓴 메시를 옷 위에 그린다: 선은 값의 색으로, 닿는 곳은 점으로
export function overlay(geo,heat,face=-1,UI=null){const cut=UI&&geo.attributes.ry;const E=new Set(),ix=geo.index.array,L=[];for(let i=0;i<ix.length;i+=3)for(let k=0;k<3;k++){const a=ix[i+k],b=ix[i+(k+1)%3],q=a<b?a*1e6+b:b*1e6+a;if(!E.has(q)){E.add(q);L.push(a,b)}}
  const mk=(pt)=>new T.ShaderMaterial({transparent:true,depthWrite:false,uniforms:cut?{under:UI.under,und:UI.und}:{},vertexShader:(cut?"attribute float ry;attribute vec2 rxz;uniform float und[16];varying float vY;varying float vU;":"")+"attribute float heat;varying float vH;varying float vF;void main(){vH=heat;"+(cut?"vY=ry;{float a=mod(atan(rxz.x,rxz.y)*2.546479+16.,16.);int i=int(a);vU=mix(und[i],und[i==15?0:i+1],fract(a));}":"")+"vec4 p=modelViewMatrix*vec4(position,1.);vF="+face.toFixed(1)+"*dot(normalize(normalMatrix*normal),normalize(-p.xyz));gl_Position=projectionMatrix*p;gl_Position.z-=.0003*gl_Position.w;gl_PointSize="+(pt?"clamp(9./-p.z,2.,6.)":"1.")+";}",
    fragmentShader:RAMP+(cut?"uniform float under;varying float vY;varying float vU;":"")+"varying float vH;varying float vF;void main(){if(vF<0.)discard;"+(cut?"if(vY>under||vY>vU)discard;":"")+(pt?"if(vH<.5||length(gl_PointCoord-.5)>.5)discard;gl_FragColor=vec4(.02,.03,.75,1.);":"gl_FragColor=vec4(ramp(vH)*mix(.45,.8,smoothstep(0.,.1,vH)),mix(.28,.75,smoothstep(0.,.1,vH)));")+"\n#include <colorspace_fragment>\n}"});
  const g=new T.BufferGeometry();g.setAttribute("position",geo.attributes.position);g.setAttribute("normal",geo.attributes.normal);g.setAttribute("heat",heat);if(cut)for(const k of["ry","rxz"])g.setAttribute(k,geo.attributes[k]);const h=g.clone();for(const k in g.attributes)h.setAttribute(k,g.attributes[k]);g.setIndex(L);
  const lines=new T.LineSegments(g,mk(false)),dots=new T.Points(h,mk(true));lines.frustumCulled=dots.frustumCulled=false;dots.visible=false;lines.renderOrder=dots.renderOrder=3;return{lines,dots}}
const sm=T.MathUtils.smoothstep,STEPS=6;
const KIND={walk:1,stairs:3,run:6};
// 지금 동작이 서기·걷기·계단·앉기·뛰기 지도 가운데 어느 것에 얼마나 가까운가
// 다리가 굽은 각도(도)로 저장된 동작의 비율을 어림한다: 두 다리가 함께 굽으면 앉기, 한쪽만 굽으면 계단
export function blend(a,b){const w=[0,0,0,0,0,0,0,0],c=v=>Math.min(1,Math.max(0,v)),d=Math.abs(a-b);w[5]=c(Math.min(a,b)/86);w[a>b?3:4]=c(d/65)*(1-w[5]);w[0]=1-w[5]-w[3]-w[4];return w}
function weights(act,phase,sit){const w=[1,0,0,0,0,0,0,0],k=KIND[act];if(k){const s=Math.sin(phase);w[k]=Math.max(0,s);w[k+1]=Math.max(0,-s);w[0]=1-Math.abs(s)}else if(act==="sit"){w[5]=sit;w[0]=1-sit}return w}
// 원피스는 점마다 색을 직접 바꾼다. 옷은 흰색으로 바꿔 보여 준다
const STOP=[[0,.82,.82,.82],[.12,.1,.42,1],[.32,.02,.72,.62],[.5,.12,.75,.05],[.72,1,.72,.01],[1,.9,.02,.01]];
const ramp=v=>{let i=0;while(i<4&&v>STOP[i+1][0])i++;const a=STOP[i],b=STOP[i+1],t=sm(v,a[0],b[0]);return[1,2,3].map(k=>a[k]+(b[k]-a[k])*t)};
export class DressFeel{
  constructor(K){this.K=K;this.c0=K.mesh.geometry.attributes.color.array.slice();this.w=new Float32Array(8);this.w[0]=1;this.heat=new T.BufferAttribute(new Float32Array(K.n),1);this.over=overlay(K.mesh.geometry,this.heat,1);K.mesh.add(this.over.lines)}
  step(dt,act,phase,sit,now=null){const w=now||weights(act,phase,sit),f=1-Math.exp(-dt*12),W=this.w,{maps,n}=this.K,c=this.K.mesh.geometry.attributes.color,a=c.array,h=this.heat.array;for(let i=0;i<8;i++)W[i]+=(w[i]-W[i])*f;
    for(let i=0;i<n;i++){let p=0;for(let k=0;k<8;k++)if(W[k]>.01)p+=W[k]*maps[k][i];h[i]=Math.min(1,p/100/RANGE.press);const q=ramp(h[i]);for(let k=0;k<3;k++)a[3*i+k]=.82+(q[k]-.82)*.55}c.needsUpdate=this.heat.needsUpdate=true}
  off(){const c=this.K.mesh.geometry.attributes.color;c.array.set(this.c0);c.needsUpdate=true;this.K.mesh.remove(this.over.lines)}
}
export class Feel{
  constructor(buf,A){const n=this.n=new Uint16Array(buf,0,1)[0],P=this.P=A.pants.geometry.attributes.position;if(n!==P.count)throw new Error("압력 지도와 옷의 점 수가 다르다");
    this.waist=Array.from(new Uint16Array(buf,2,8),v=>v/1000);this.D=new Int16Array(buf,18,3*n);this.map=new Uint8Array(buf,18+6*n,8*n);this.gap=new Uint8Array(buf,18+14*n,n);this.more=buf.byteLength>=18+39*n?new Uint8Array(buf,18+15*n,24*n):null;this.mode="press";this.p0=P.array.slice();this.easy=A.cloth.geometry.attributes.easy;this.easy.array.fill(0);this.w=new Float32Array(8);this.w[0]=1;this.u=0;this.steps=0;this.last=null;this.t=9;this.drawn=-1;
    let top=-9;for(let i=0;i<n;i++)top=Math.max(top,this.p0[3*i+1]);this.top=top;let s=0,m=0;for(let i=0;i<n;i++)if(this.p0[3*i+1]>top-.022){s+=this.D[3*i+1];m++}this.down=-s/m/1e4;
    // 허리 둘레의 몸 점: 살이 올라오는 곳
    const B=this.B=A.body.geometry.attributes,q=B.position;this.b0=q.array.slice();this.n0=B.normal.array.slice();this.ids=[];for(let i=0;i<q.count;i++)if(Math.abs(q.getX(i))<.22&&Math.abs(q.getY(i)-top)<.14)this.ids.push(i);this.h=-1}
  // act 동작, phase 걸음 위상(라디안), sit 앉은 정도 0~1
  // now 가 있으면(내 동작을 따라 할 때) 그 비율대로 색만 바꾸고 옷 모양은 건드리지 않는다
  step(dt,act,phase,sit,now=null){const k=KIND[act],w=now||weights(act,phase,sit);
    const f=1-Math.exp(-dt*12);for(let i=0;i<8;i++)this.w[i]+=(w[i]-this.w[i])*f;if(now){this.paint();return}
    // 허리선은 발을 디디는 순간에만 한 칸 내려가고, 그 사이에는 몸에 딱 붙어 있다. 늦게 따라오는 것이 아니라 흘러내리는 것으로 보인다
    if(k){const c=Math.floor(phase/Math.PI-.5);if(this.last!==null&&c!==this.last&&this.steps<STEPS){this.steps++;this.t=0}this.last=c;this.t+=dt;this.u=Math.max(this.u,(this.steps-1+sm(this.t,0,.14))/STEPS)}
    else{this.last=null;if(act==="sit")this.u=Math.max(this.u,sit);else{this.u=Math.max(0,this.u-dt/.5);this.steps=0}if(act==="sit"&&sit>.95)this.steps=STEPS}
    const u=this.down>.015?this.u:1;if(Math.abs(u-this.drawn)>1e-3){this.drawn=u;const a=this.P.array,o=this.p0,D=this.D;for(let i=0;i<this.n;i++){const g=u*1e-4*sm(o[3*i+1],.12,.45);for(let c=0;c<3;c++)a[3*i+c]=o[3*i+c]+g*D[3*i+c]}this.P.needsUpdate=true}
    this.paint();this.flesh(u)}
  // 점마다 0~1 값을 넣는다. 색은 그리는 순간 RAMP 가 정한다
  paint(){const a=this.easy.array,n=this.n,W=this.w,o=this.more?{stretch:0,pull:1,touch:2}[this.mode]:undefined;if(this.over){this.over.dots.visible=o===2;this.over.lines.visible=o!==2}
    if(o!==undefined){const u=[.2,2,.1][o],top=[RANGE.stretch,RANGE.pull][o];for(let i=0;i<n;i++){let p=0;for(let k=0;k<8;k++)if(W[k]>.01)p+=W[k]*this.more[(8*o+k)*n+i];p*=u;a[i]=o===2?(p<=5?1:0):Math.min(1,p/top)}this.easy.needsUpdate=true;return}
    for(let i=0;i<n;i++){let p=0;for(let k=0;k<8;k++)if(W[k]>.01)p+=W[k]*this.map[k*n+i];a[i]=Math.min(1,p/100/RANGE.press)*sm(this.p0[3*i+1],.12,.3)/* 발등에 쌓인 천의 무게는 조임이 아니라서 뺀다 */}this.easy.needsUpdate=true}
  flesh(u){let p=0;for(let k=0;k<8;k++)p+=this.w[k]*this.waist[k];const h=Math.min(.012,Math.max(0,p-.5)*.0095),y=this.top-this.down*u;if(Math.abs(h-this.h)<1e-4&&Math.abs(y-this.y)<1e-3)return;this.h=h;this.y=y;const P=this.B.position.array,N=this.B.normal.array,b=this.b0,m=this.n0;
    for(const i of this.ids){const j=3*i,d=b[j+1]-y,g=(c,s)=>Math.exp(-(((d-c)/s)**2)),e=h*(g(.018,.016)-.45*g(-.02,.016)),k=h*(-2*(d-.018)/.016**2*g(.018,.016)+.9*(d+.02)/.016**2*g(-.02,.016)),l=Math.hypot(m[j],m[j+2])||1;P[j]=b[j]+m[j]/l*e;P[j+2]=b[j+2]+m[j+2]/l*e;const Y=m[j+1]-k*l,L=Math.hypot(m[j],Y,m[j+2]);N[j]=m[j]/L;N[j+1]=Y/L;N[j+2]=m[j+2]/L}this.B.position.needsUpdate=this.B.normal.needsUpdate=true}
}
export const loadFeel=async(url,A)=>{const r=await fetch(url);return r.ok?new Feel(await r.arrayBuffer(),A):null};
