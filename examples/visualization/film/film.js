import * as THREE from 'three';
const V=(x,y,z)=>new THREE.Vector3(x,y,z), clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)), mix=(a,b,t)=>a+(b-a)*t;
const ss=(a,b,x)=>{x=clamp((x-a)/(b-a));return x*x*(3-2*x)};
const smoother=x=>{x=clamp(x);return x*x*x*(x*(6*x-15)+10)};
const halton=(i,b)=>{let f=1,r=0;while(i>0){f/=b;r+=f*(i%b);i=Math.floor(i/b)}return r};
const gl=document.getElementById('gl'), out=document.getElementById('out'), ctx=out.getContext('2d');
const renderer=new THREE.WebGLRenderer({canvas:gl,antialias:false,preserveDrawingBuffer:true});
renderer.shadowMap.enabled=true; renderer.shadowMap.type=THREE.PCFShadowMap; renderer.autoClear=false;
let W=0,H=0,volRT,sceneRT,accRT,mips=[];
const rt=(w,h,depth=false)=>new THREE.WebGLRenderTarget(w,h,{type:THREE.HalfFloatType,depthBuffer:depth,minFilter:THREE.LinearFilter,magFilter:THREE.LinearFilter});
function resize(w,h){ if(w===W&&h===H)return; W=w;H=h; renderer.setPixelRatio(1);renderer.setSize(w,h,false);out.width=w;out.height=h;
  [volRT,sceneRT,accRT,...mips].forEach(r=>r&&r.dispose()); volRT=rt(w>>1,h>>1);sceneRT=rt(w,h,true);accRT=rt(w,h);mips=[];let a=w>>1,b=h>>1;for(let i=0;i<7&&b>6;i++){mips.push(rt(a,b));a>>=1;b>>=1}}

// ---------- full-screen passes
const quadCam=new THREE.OrthographicCamera(-1,1,1,-1,0,1), quad=new THREE.Mesh(new THREE.PlaneGeometry(2,2)), quadScene=new THREE.Scene(); quad.frustumCulled=false; quadScene.add(quad);
const vs='varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}';
const pass=(fs,u,extra={})=>new THREE.ShaderMaterial({vertexShader:vs,fragmentShader:fs,uniforms:u,depthTest:false,depthWrite:false,...extra});
const draw=(m,target,clear=false)=>{quad.material=m;renderer.setRenderTarget(target);if(clear)renderer.clear();renderer.render(quadScene,quadCam)};
const mAcc=pass('uniform sampler2D t;uniform float w;varying vec2 vUv;void main(){gl_FragColor=vec4(min(texture2D(t,vUv).rgb,vec3(40.))*w,1.);}',{t:{value:null},w:{value:1}},{blending:THREE.CustomBlending,blendSrc:THREE.OneFactor,blendDst:THREE.OneFactor,blendEquation:THREE.AddEquation});
const mDown=pass('uniform sampler2D t;uniform vec2 px;uniform float th;varying vec2 vUv;void main(){vec3 c=vec3(0.);for(int i=0;i<4;i++){vec2 o=vec2(i%2==0?-1.:1.,i<2?-1.:1.);c+=texture2D(t,vUv+o*px).rgb;}c*=.25;if(th>0.){float l=max(c.r,max(c.g,c.b));c*=smoothstep(th*.5,th*2.,l);}gl_FragColor=vec4(c,1.);}',{t:{value:null},px:{value:new THREE.Vector2()},th:{value:0}});
const mUp=pass('uniform sampler2D t;uniform vec2 px;uniform float w;varying vec2 vUv;void main(){vec3 c=texture2D(t,vUv).rgb*4.;c+=2.*(texture2D(t,vUv+vec2(px.x,0.)).rgb+texture2D(t,vUv-vec2(px.x,0.)).rgb+texture2D(t,vUv+vec2(0.,px.y)).rgb+texture2D(t,vUv-vec2(0.,px.y)).rgb);c+=texture2D(t,vUv+px).rgb+texture2D(t,vUv-px).rgb+texture2D(t,vUv+px*vec2(1.,-1.)).rgb+texture2D(t,vUv+px*vec2(-1.,1.)).rgb;gl_FragColor=vec4(c/16.*w,1.);}',{t:{value:null},px:{value:new THREE.Vector2()},w:{value:1}},{blending:THREE.CustomBlending,blendSrc:THREE.OneFactor,blendDst:THREE.OneFactor,blendEquation:THREE.AddEquation});
const mPost=pass(`uniform sampler2D t,b;uniform float bloom,expo,seed,fade;uniform vec2 res;varying vec2 vUv;
 vec3 aces(vec3 v){v=mat3(.59719,.076,.0284,.35458,.90834,.13383,.04823,.01566,.83777)*v;vec3 a=v*(v+.0245786)-.000090537,b=v*(.983729*v+.4329510)+.238081;v=a/b;return clamp(mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602)*v,0.,1.);}
 float h(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233))+seed)*43758.5453);}
 void main(){vec3 c=texture2D(t,vUv).rgb+texture2D(b,vUv).rgb*bloom;vec2 q=(vUv-.5)*vec2(1.,res.y/res.x*1.2);c*=1.-.9*smoothstep(.12,.75,dot(q,q)*2.2);
 c=aces(c*expo);c=mix(c*12.92,1.055*pow(max(c,vec3(1e-5)),vec3(1./2.4))-.055,step(.0031308,c));c+=(h(gl_FragCoord.xy)-.5)*.012;gl_FragColor=vec4(c*fade,1.);}`,
 {t:{value:null},b:{value:null},bloom:{value:.1},expo:{value:1},seed:{value:0},fade:{value:1},res:{value:new THREE.Vector2()}});

// ---------- light field volume: emission from the recorded FDTD field
const dummy=new THREE.Data3DTexture(new Uint8Array(4),1,1,1);dummy.needsUpdate=true;
const vol={A:{value:dummy},B:{value:dummy},mixT:{value:0},G:{value:dummy},G2:{value:dummy},bmin:{value:V(0,0,0)},bmax:{value:V(1,1,1)},gmin:{value:V(0,0,0)},gmax:{value:V(1,1,1)},signed_:{value:0},gain:{value:0},spill:{value:0},c1:{value:new THREE.Color()},c2:{value:new THREE.Color()},floorY:{value:-.1},refl:{value:.25},below:{value:0},soft:{value:.06}};
const common=`uniform sampler3D A,B,G,G2;uniform float mixT,signed_,gain,spill;uniform vec3 bmin,bmax,gmin,gmax,c1,c2;
 vec3 toTex(vec3 p,vec3 a,vec3 b){vec3 u=(p-a)/(b-a);return vec3(u.x,1.-u.z,u.y);}`;
const mVol=pass(`precision highp sampler3D;${common}
 uniform mat4 iproj,iview;uniform vec3 eye;uniform float sub,floorY,refl,below,soft;uniform int steps;varying vec2 vUv;
 vec3 emit(vec3 p){vec3 u=toTex(p,bmin,bmax);vec4 s=mix(texture(A,u),texture(B,u),mixT);vec3 e=min(u,1.-u);
  float w=smoothstep(0.,soft,e.x)*smoothstep(0.,soft,e.y)*smoothstep(0.,soft,1.-u.z)*(below>.5?smoothstep(0.,soft,u.z):1.);
  if(signed_>.5){float a=abs(s.r*255.-128.)/127.;vec3 k=mix(vec3(1.,.17,.32),vec3(1.75,.47,.12),smoothstep(.04,.30,a));k=mix(k,c2,smoothstep(.22,.6,a));return k*(pow(a,1.5)*w);}
  return (c1*pow(s.r,2.6)+c2*pow(s.g,2.6))*w;}
 vec2 box(vec3 o,vec3 d){vec3 a=(bmin-o)/d,b=(bmax-o)/d,l=min(a,b),h=max(a,b);return vec2(max(max(l.x,l.y),l.z),min(min(h.x,h.y),h.z));}
 vec3 march(vec3 o,vec3 d,float tmax,float j,int n){vec2 t=box(o,d);t.x=max(t.x,0.);t.y=min(t.y,tmax);if(t.y<=t.x)return vec3(0.);float dt=(t.y-t.x)/float(n);vec3 c=vec3(0.);for(int i=0;i<n;i++)c+=emit(o+d*(t.x+(float(i)+j)*dt));return c*dt;}
 void main(){vec4 q=iproj*vec4(vUv*2.-1.,1.,1.);vec3 d=normalize((iview*vec4(q.xyz/q.w,0.)).xyz);
  float j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+sub);
  float tf=d.y<0.?(floorY-eye.y)/d.y:1e9;vec3 c=march(eye,d,below>.5?1e9:tf,j,steps);
  if(tf<1e8&&refl>0.){vec3 h=eye+d*tf,r=vec3(d.x,-d.y,d.z);float f=refl+(1.-refl)*pow(1.-abs(d.y),5.);c+=f*march(h,r,1e9,j,steps/2);}
  gl_FragColor=vec4(c*gain,1.);}`,{...vol,iproj:{value:new THREE.Matrix4()},iview:{value:new THREE.Matrix4()},eye:{value:V(0,0,0)},sub:{value:0},steps:{value:28}},
  {blending:THREE.CustomBlending,blendSrc:THREE.OneFactor,blendDst:THREE.OneFactor,blendEquation:THREE.AddEquation,glslVersion:THREE.GLSL3});
mVol.vertexShader='out vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position.xy,0.,1.);}';
mVol.fragmentShader=mVol.fragmentShader.replace('varying vec2 vUv','in vec2 vUv;out vec4 oC').replace('gl_FragColor=','oC=');
// light spilled on nearby surfaces, from a blurred copy of the same field
function lit(m,k=1){m.onBeforeCompile=s=>{Object.assign(s.uniforms,vol);s.uniforms.kSpill={value:k};
  s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 vWp;').replace('#include <project_vertex>','#include <project_vertex>\nvec4 wq=vec4(transformed,1.);\n#ifdef USE_INSTANCING\nwq=instanceMatrix*wq;\n#endif\nvWp=(modelMatrix*wq).xyz;');
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>\nprecision highp sampler3D;varying vec3 vWp;uniform float kSpill;${common}`)
   .replace('#include <emissivemap_fragment>',`#include <emissivemap_fragment>\nvec3 gu=toTex(vWp+normalize(cross(dFdx(vWp),dFdy(vWp)))*.05,gmin,gmax);vec4 gs=mix(texture(G,gu),texture(G2,gu),mixT);vec3 ge=smoothstep(vec3(0.),vec3(.1),min(gu,1.-gu));gs*=ge.x*ge.y*smoothstep(0.,.1,1.-gu.z);totalEmissiveRadiance+=(signed_>.5?mix(vec3(1.5,.36,.30),c2,smoothstep(.0,.35,gs.r))*gs.r:c1*gs.r+c2*gs.g)*spill*kSpill;`)};return m}

// ---------- studio
function studio(panels,base=0x05070b){const s=new THREE.Scene();
  // smooth dome: dim floor, brighter band above the horizon, falling off to the zenith
  s.add(new THREE.Mesh(new THREE.SphereGeometry(60,48,32),new THREE.ShaderMaterial({side:THREE.BackSide,uniforms:{c:{value:new THREE.Color(base)}},vertexShader:'varying vec3 p;void main(){p=normalize(position);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec3 p;uniform vec3 c;void main(){float y=normalize(p).y;gl_FragColor=vec4(c*(.35+2.6*smoothstep(-.05,.28,y)*(1.-.75*smoothstep(.3,.95,y))),1.);}'})));
  for(const [p,w,h,c,i] of panels){const m=new THREE.Mesh(new THREE.PlaneGeometry(w,h),new THREE.MeshBasicMaterial({color:new THREE.Color(c).multiplyScalar(i),side:THREE.DoubleSide}));m.position.set(...p);m.lookAt(0,0,0);s.add(m)}
  const g=new THREE.PMREMGenerator(renderer);const t=g.fromScene(s,.03,.1,100).texture;return t}
const bg=new THREE.Color(0x06080d);
function key(scene,c,i,pos,size,spread,map=2048){const l=new THREE.DirectionalLight(c,i);l.castShadow=true;l.shadow.mapSize.set(map,map);Object.assign(l.shadow.camera,{left:-size,right:size,top:size,bottom:-size,near:.5,far:60});l.shadow.bias=-.0004;l.shadow.normalBias=.01;l.shadow.radius=2;l.userData={pos:V(...pos),spread};scene.add(l,l.target);return l}
const json=async u=>(await fetch(u)).json(), bin=async u=>{const r=await fetch(u);if(!r.ok)throw Error(u);return new Uint8Array(await r.arrayBuffer())};
const cache=new Map();
async function tex3(u,dim,ch){if(cache.has(u)){const t=cache.get(u);cache.delete(u);cache.set(u,t);return t}
  const t=new THREE.Data3DTexture(await bin(u),...dim);t.format=ch===2?THREE.RGFormat:THREE.RedFormat;t.type=THREE.UnsignedByteType;t.minFilter=t.magFilter=THREE.LinearFilter;t.unpackAlignment=1;t.wrapS=t.wrapT=t.wrapR=THREE.ClampToEdgeWrapping;t.needsUpdate=true;cache.set(u,t);
  if(cache.size>10){const [k,o]=cache.entries().next().value;cache.delete(k);o.dispose()}return t}
const pad=i=>String(i).padStart(4,'0');
async function setField(m,name,f){const i=clamp(Math.floor(f),0,m.frames-1),j=Math.min(i+1,m.frames-1);
  vol.A.value=await tex3(`data/${name}/${pad(i)}.bin`,m.dim,m.ch);vol.B.value=await tex3(`data/${name}/${pad(j)}.bin`,m.dim,m.ch);
  vol.G.value=await tex3(`data/${name}/g${pad(i)}.bin`,m.gdim,m.ch);vol.G2.value=await tex3(`data/${name}/g${pad(j)}.bin`,m.gdim,m.ch);vol.mixT.value=f-i;
  const b=(k,a,q)=>{vol[k+'min'].value.set(a[0],a[2],-q[1]);vol[k+'max'].value.set(q[0],q[2],-a[1])};b('b',m.lo,m.hi);b('g',m.glo,m.ghi);vol.signed_.value=m.signed?1:0}
const BLUE=[.03,.58,1.8], AMBER=[1.9,.68,.05];

const siMat=()=>new THREE.MeshPhysicalMaterial({color:0x9aa6b8,metalness:1,roughness:.36});
const oxide=()=>new THREE.MeshPhysicalMaterial({color:0x6c7488,metalness:1,roughness:.2,iridescence:.55,iridescenceIOR:1.46,iridescenceThicknessRange:[330,330]});
const S={};
async function loadChip(){
  const s=new THREE.Scene();s.background=bg;s.fog=new THREE.Fog(bg,7,22);
  s.environment=studio([[[0,9,-9],16,5,'#dfeaff',2.6],[[-10,5,3],3,9,'#9dbcff',2],[[9,4,5],2.5,8,'#ffd9b0',2],[[0,14,5],12,8,'#ffffff',.5]],0x2c3444);s.environmentIntensity=.8;
  const T=.2,wafer=new THREE.Mesh(new THREE.PlaneGeometry(80,80),lit(oxide(),.55));wafer.rotation.x=-Math.PI/2;wafer.position.y=-T/2;wafer.receiveShadow=true;s.add(wafer);
  s.userData.lights=[key(s,'#fff1e0',1.5,[-5,9,-4],4.6,1.6),key(s,'#a9c6ff',1.1,[4,11,6],4.6,7,1024)];
  const si=lit(siMat(),.5);
  // finished device: contour of the optimised layout, extruded
  const g=await json('data/device.json'),shapes=g.map(p=>{const sh=new THREE.Shape(p.outer.map(a=>new THREE.Vector2(...a)));sh.holes=p.holes.map(h=>new THREE.Path(h.map(a=>new THREE.Vector2(...a))));return sh});
  const b=.012,geo=new THREE.ExtrudeGeometry(shapes,{depth:T-b,bevelEnabled:true,bevelThickness:b,bevelSize:b*.7,bevelOffset:-b*.7,bevelSegments:2,curveSegments:1});
  const dev=new THREE.Mesh(geo,si);dev.rotation.x=-Math.PI/2;dev.position.y=-T/2;dev.castShadow=dev.receiveShadow=true;s.add(dev);
  // evolving device: height = projected density of the optimiser iterate
  const m=await json('data/design.json'),[nx,ny]=m.dim,hs=[];for(let i=0;i<m.frames;i++)hs.push(new Uint16Array((await bin(`data/design/h${pad(i)}.bin`)).buffer));
  const pg=new THREE.BufferGeometry(),pos=new Float32Array(nx*ny*3),idx=new Uint32Array((nx-1)*(ny-1)*6);let k=0;
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){const o=(j*nx+i)*3;pos[o]=mix(m.lo[0],m.hi[0],i/(nx-1));pos[o+2]=-mix(m.lo[1],m.hi[1],j/(ny-1));if(i<nx-1&&j<ny-1){const a=j*nx+i;idx.set([a,a+1,a+nx+1,a,a+nx+1,a+nx],k);k+=6}}
  pg.setAttribute('position',new THREE.BufferAttribute(pos,3));pg.setIndex(new THREE.BufferAttribute(idx,1));const fm=siMat();fm.flatShading=true;fm.side=THREE.DoubleSide;
  const hf=new THREE.Mesh(pg,lit(fm,.5));hf.castShadow=hf.receiveShadow=true;hf.frustumCulled=false;s.add(hf);
  const ends=new THREE.Group();for(const [x0,x1,y] of [[-40,m.lo[0],0],[m.hi[0],40,.9],[m.hi[0],40,-.9]]){const q=new THREE.Mesh(new THREE.BoxGeometry(x1-x0,T,.45),si);q.position.set((x0+x1)/2,0,-y);q.castShadow=q.receiveShadow=true;ends.add(q)}s.add(ends);
  S.chip={scene:s,dev,hf,ends,m,hs,T,setH(f){const i=clamp(Math.floor(f),0,m.frames-1),j=Math.min(i+1,m.frames-1),w=f-i,a=hs[i],c=hs[j],p=pg.attributes.position.array;for(let n=0;n<nx*ny;n++){const h=(a[n]*(1-w)+c[n]*w)/65535;p[n*3+1]=-T/2-.006+h*(T+.006)}pg.attributes.position.needsUpdate=true}};
  S.cw=await json('data/cw.json');S.pulse=await json('data/pulse.json')}
async function loadLens(){
  const s=new THREE.Scene();s.background=bg;s.fog=new THREE.Fog(bg,15,46);
  s.environment=studio([[[0,14,-16],22,6,'#dfeaff',3.4],[[-16,7,4],6,14,'#7fa8ff',3],[[15,6,6],5,12,'#ffd2a0',2.4]],0x2f3a50);s.environmentIntensity=1.15;
  const w=new THREE.Mesh(new THREE.PlaneGeometry(200,200),lit(new THREE.MeshPhysicalMaterial({color:0x141b27,metalness:.35,roughness:.12,ior:1.46,specularIntensity:1}),.35));w.rotation.x=-Math.PI/2;w.receiveShadow=true;s.add(w);
  s.userData.lights=[key(s,'#fff0de',4.2,[-10,17,-9],9,3,3072),key(s,'#9fc0ff',2.2,[8,20,12],9,13,1024)];
  const P=await json('data/pillars.json'),hp=1.0,b=.02,pts=[[0,0]];pts.length=0;pts.push(new THREE.Vector2(1,0));
  const mk=r=>{const l=[new THREE.Vector2(r,0),new THREE.Vector2(r,hp-b)];for(let i=1;i<=3;i++){const a=i/3*Math.PI/2;l.push(new THREE.Vector2(r-b+b*Math.cos(a),hp-b+b*Math.sin(a)))}l.push(new THREE.Vector2(0,hp));return new THREE.LatheGeometry(l,40)};
  const by={};P.forEach(p=>(by[p[2].toFixed(4)]??=[]).push(p));const mat=lit(new THREE.MeshPhysicalMaterial({color:0x8b95a8,metalness:.75,roughness:.3}),.9);
  for(const r in by){const im=new THREE.InstancedMesh(mk(+r),mat,by[r].length);by[r].forEach((p,i)=>im.setMatrixAt(i,new THREE.Matrix4().makeTranslation(p[0],0,-p[1])));im.castShadow=im.receiveShadow=true;im.frustumCulled=false;s.add(im)}
  S.lens={scene:s};S.lensF=await json('data/lens.json')}

// ---------- camera paths (Catmull-Rom through hand-placed keys)
const path=(keys,u)=>{const n=keys.length-1,x=clamp(u)*n,i=Math.min(Math.floor(x),n-1),t=x-i,g=q=>keys[clamp(q,0,n)];return g(i).map((_,d)=>{const a=g(i-1)[d],b=g(i)[d],c=g(i+1)[d],e=g(i+2)[d];return .5*(2*b+(c-a)*t+(2*a-5*b+4*c-e)*t*t+(3*b-a-3*c+e)*t*t*t)})};
const cam=new THREE.PerspectiveCamera(30,16/9,.05,200);
//                 eye x,y,z        target x,y,z     fov  aperture
const CAM={
 design:[[-4.6,1.5,3.6, -.3,0,.1, 30,.05],[-1.6,3.3,4.3, 0,0,0, 32,.035],[2.6,3.5,3.7, .1,0,.05, 32,.035]],
 pulse:[[-5.6,.75,1.5, -2.2,0,0, 30,.055],[-2.9,1.55,3.0, -.2,0,0, 32,.045],[1.0,2.5,4.2, .5,0,0, 34,.035],[6.6,1.7,2.0, 1.1,0,0, 32,.045]],
 lens:[[-7.6,2.5,6.6, -1.6,.7,0, 32,.08],[-7.5,4.6,13.0, 0,2.9,0, 35,.07],[1.5,5.8,17.6, 0,3.7,0, 35,.06],[8.5,7.2,15.8, 0,3.9,0, 35,.06]]};
let LAY=(shot,u)=>null; // text overlay
const FONT=(w,s)=>`${w} ${Math.round(s*H/1080)}px Inter`;
function text(s,x,y,w,size,a,color='255,255,255',align='left',ls=0){ctx.font=FONT(w,size);ctx.textAlign=align;ctx.letterSpacing=(ls*H/1080)+'px';ctx.fillStyle=`rgba(${color},${a})`;ctx.shadowColor=`rgba(0,0,0,${.6*a})`;ctx.shadowBlur=14*H/1080;ctx.fillText(s,x*W/1920,y*H/1080);ctx.shadowBlur=0}
const cap=(big,small,a)=>{if(a<=0)return;text(big,96,926,600,46,a,'255,255,255','left',-.6);text(small,96,980,400,28,a*.78)};

const DUR={design:9.5,pulse:9.5,lens:9.5,end:3.5};
window.DUR=DUR;
async function setup(shot,t){
  const u=t/DUR[shot];let scene,c;
  if(shot==='design'){const q=S.chip,f=(q.m.frames-1)*Math.pow(clamp((t-.7)/(DUR.design-2.6)),1.15);scene=q.scene;q.dev.visible=false;q.hf.visible=q.ends.visible=true;q.setH(f);await setField(S.cw,'cw',f);
    c=path(CAM.design,.06+.94*smoother(u*.5+.25*u+.25*u*u));vol.gain.value=1.45*ss(0,.9,t);vol.spill.value=.35*ss(0,.9,t);vol.below.value=0;vol.floorY.value=-.1;vol.refl.value=.16;vol.soft.value=.05;vol.c1.value.setRGB(...BLUE);vol.c2.value.setRGB(...AMBER);mVol.uniforms.steps.value=14;q.f=f}
  if(shot==='pulse'){const q=S.chip;scene=q.scene;q.dev.visible=true;q.hf.visible=q.ends.visible=false;await setField(S.pulse,'pulse',(S.pulse.frames-1)*mix(.12,1,clamp(t/(DUR.pulse-.2))));
    c=path(CAM.pulse,mix(u,smoother(u),.5));vol.gain.value=1.9;vol.spill.value=.42;vol.below.value=0;vol.floorY.value=-.1;vol.refl.value=.16;vol.soft.value=.02;vol.c1.value.setRGB(...BLUE);vol.c2.value.setRGB(...AMBER);mVol.uniforms.steps.value=14}
  if(shot==='lens'||shot==='end'){const q=S.lens,T=shot==='end'?DUR.lens+t:t;scene=q.scene;const m=S.lensF,x=clamp(T/(DUR.lens+2.8));await setField(m,'lens',(m.frames-1)*x);
    c=path(CAM.lens,T/(DUR.lens+DUR.end)*1.02);if(shot==='end')c[7]+=.5*ss(0,1.6,t);vol.gain.value=2.1;vol.spill.value=1.4;vol.below.value=1;vol.floorY.value=0;vol.refl.value=.05;vol.soft.value=.06;vol.c1.value.setRGB(...BLUE);vol.c2.value.setRGB(...AMBER);mVol.uniforms.steps.value=30}
  return {scene,c}}
function overlay(shot,t){
  if(shot!=='end'){const g=ctx.createLinearGradient(0,H*.72,0,H);g.addColorStop(0,'rgba(3,5,9,0)');g.addColorStop(1,'rgba(3,5,9,.62)');ctx.fillStyle=g;ctx.fillRect(0,H*.7,W,H*.3)}
  const D=DUR[shot],a=ss(.5,1.2,t)*(1-ss(D-.8,D-.25,t));
  if(shot==='design'){const q=S.chip,i=Math.round(q.f),tr=q.m.T[i];cap('Inverse design with adjoint gradients',`Full 3D FDTD and its discrete adjoint, iteration ${i}`,a);
    text(`${Math.round(tr[0][0]*100)}%`,1640,926,600,46,a,'120,190,255','right',-.6);text('1.31 µm',1640,980,400,28,a*.78,'255,255,255','right');text(`${Math.round(tr[1][1]*100)}%`,1824,926,600,46,a,'255,186,96','right',-.6);text('1.55 µm',1824,980,400,28,a*.78,'255,255,255','right')}
  if(shot==='pulse')cap('Two wavelengths, two waveguides','1.31 µm and 1.55 µm pulses in the optimized silicon device',a);
  if(shot==='lens')cap('A pulse through a metalens',`${S.lensF.pillars} silicon pillars, ${S.lensF.cells} Yee cells, every wavefront computed`,a);
  if(shot==='end'){const b=ss(.3,1.3,t);ctx.fillStyle=`rgba(4,6,10,${.55*ss(0,1.2,t)})`;ctx.fillRect(0,0,W,H);text('TorchFDTD',960,540,600,132,b,'255,255,255','center',-4);text('GPU FDTD for photonics, differentiable with PyTorch',960,614,400,36,ss(.7,1.7,t)*.88,'255,255,255','center');text('pip install torchfdtd',960,700,400,30,ss(1.1,2.1,t)*.75,'255,200,130','center')}}

const shadows=new Map();
window.renderFrame=async(shot,t,N=16,w=1920,h=1080,q=.95)=>{
  resize(w,h);const {scene,c}=await setup(shot,t);
  cam.position.set(c[0],c[1],c[2]);cam.lookAt(c[3],c[4],c[5]);cam.fov=c[6];cam.aspect=w/h;cam.updateProjectionMatrix();cam.updateMatrixWorld();
  const P0=cam.projectionMatrix.clone(),base=cam.position.clone(),X=V(1,0,0).applyQuaternion(cam.quaternion),Y=V(0,1,0).applyQuaternion(cam.quaternion),fd=base.distanceTo(V(c[3],c[4],c[5]));
  renderer.setRenderTarget(accRT);renderer.setClearColor(0,1);renderer.clear();
  for(let n=0;n<N;n++){const r=Math.sqrt((n+.5)/N)*c[7],a=n*2.399963,ox=r*Math.cos(a),oy=r*Math.sin(a);
    cam.position.copy(base).addScaledVector(X,ox).addScaledVector(Y,oy);cam.updateMatrixWorld();cam.projectionMatrix.copy(P0);const e=cam.projectionMatrix.elements;
    e[8]-=e[0]*ox/fd+(halton(n+1,2)-.5)*2/w;e[9]-=e[5]*oy/fd+(halton(n+1,3)-.5)*2/h;cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
    for(const l of scene.userData.lights){const k=(n*7+3)%N,rr=Math.sqrt((k+.5)/N)*l.userData.spread,b=k*2.399963;l.position.copy(l.userData.pos).add(V(rr*Math.cos(b),0,rr*Math.sin(b)))}
    // static scenes reuse one shadow map per light and sample
    const still=shot!=='design',key_=`${shot==='end'?'lens':shot}/${N}/${n}`,hit=still&&shadows.get(key_);
    if(hit)scene.userData.lights.forEach((l,i)=>{l.shadow.map=hit[i].map;l.shadow.matrix.copy(hit[i].matrix)});
    else if(still)scene.userData.lights.forEach(l=>{l.shadow.map=null});
    renderer.shadowMap.autoUpdate=!hit;
    renderer.setRenderTarget(sceneRT);renderer.clear();renderer.render(scene,cam);
    if(still&&!hit)shadows.set(key_,scene.userData.lights.map(l=>({map:l.shadow.map,matrix:l.shadow.matrix.clone()})));
    const m=mVol.uniforms;m.iproj.value.copy(cam.projectionMatrixInverse);m.iview.value.copy(cam.matrixWorld);m.eye.value.copy(cam.position);m.sub.value=(n*.618034)%1;
    mAcc.uniforms.t.value=sceneRT.texture;mAcc.uniforms.w.value=1/N;draw(mAcc,accRT);
    // the glow is smooth, so it is marched at half resolution
    draw(mVol,volRT,true);mAcc.uniforms.t.value=volRT.texture;draw(mAcc,accRT)}
  let src=accRT;mips.forEach((r,i)=>{mDown.uniforms.t.value=src.texture;mDown.uniforms.px.value.set(.5/src.width,.5/src.height);mDown.uniforms.th.value=i?0:.7;draw(mDown,r,true);src=r});
  for(let i=mips.length-1;i>0;i--){mUp.uniforms.t.value=mips[i].texture;mUp.uniforms.px.value.set(1/mips[i].width,1/mips[i].height);mUp.uniforms.w.value=.85;draw(mUp,mips[i-1])}
  const o=mPost.uniforms;o.t.value=accRT.texture;o.b.value=mips[0].texture;o.bloom.value=.10;o.expo.value=1.15;o.seed.value=(t*24)%97;o.res.value.set(w,h);o.fade.value=shot==='design'?ss(0,.8,t):shot==='end'?1-ss(DUR.end-.5,DUR.end-.03,t):1;
  if(shot==='pulse')o.fade.value=ss(0,.3,t)*(1-ss(DUR.pulse-.35,DUR.pulse-.03,t));if(shot==='design')o.fade.value*=1-ss(DUR.design-.35,DUR.design-.03,t);if(shot==='lens')o.fade.value=ss(0,.4,t);
  draw(mPost,null);ctx.drawImage(gl,0,0);overlay(shot,t);return out.toDataURL('image/jpeg',q)};
window.load=async(which)=>{await Promise.all(['300','400','600'].map(w=>document.fonts.load(w+' 40px Inter')));if(which.includes('chip'))await loadChip();if(which.includes('lens'))await loadLens();return true};
window.ready=true;
