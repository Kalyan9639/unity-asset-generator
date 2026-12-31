"""Self-contained zero-CDN offline HTML + vanilla WebGL2 GLB viewer (AssetForge v2.0).

Supports:
- Multi-material PBR glTF 2.0 (`OPAQUE`, `MASK` alpha-cutout, `BLEND` + `KHR_materials_transmission` glass/water)
- `emissiveTexture` + `KHR_materials_emissive_strength`, `doubleSided` normal flip
- True hardware `EXT_mesh_gpu_instancing` via WebGL2 `gl.drawElementsInstanced` AND node TRS transforms!
- Orbit/zoom/pan, PBR shading, Clay AO, Normals, Wireframe overlay — zero npm, zero CDN, works offline!
"""

from __future__ import annotations

import base64
from pathlib import Path

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>AssetForge v2.0 Viewer — __NAME__</title>
<style>
  html,body{margin:0;height:100%;overflow:hidden;background:#1a1d22;color:#e8edf2;font-family:system-ui,Segoe UI,sans-serif;}
  canvas{display:block;width:100%;height:100%;}
  #hud{position:fixed;top:12px;left:12px;background:rgba(16,19,24,.84);padding:10px 14px;border-radius:10px;border:1px solid #303744;backdrop-filter:blur(6px);font-size:13px;line-height:1.5;}
  #hud b{color:#7cc4fa;}
  .btns{margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;}
  button{background:#28303d;color:#e8edf2;border:1px solid #3e4a5e;border-radius:6px;padding:4px 9px;cursor:pointer;font-size:12px;}
  button.active,button:hover{background:#3b82f6;border-color:#60a5fa;}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="hud">
  <div><b>__NAME__</b> · Drag: orbit · Scroll: zoom · Shift+Drag: pan</div>
  <div id="stats">Loading GLB…</div>
  <div class="btns">
    <button data-mode="0" class="active">PBR</button>
    <button data-mode="1">Clay AO</button>
    <button data-mode="2">Normals</button>
    <button id="btnWire">Wireframe</button>
    <button id="btnReset">Reset</button>
  </div>
</div>
<script>
const EMBED_GLB_B64 = "__GLB_B64__";
const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', { antialias: true });
if (!gl) { document.getElementById('stats').textContent = 'WebGL2 unavailable'; throw new Error('No WebGL2'); }

const VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec4 aTan;
layout(location=3) in vec2 aUv;
layout(location=4) in vec3 iTrans;
layout(location=5) in vec4 iRot;
layout(location=6) in vec3 iScale;
uniform mat4 uVP;
uniform mat4 uModel;
uniform int uInstanced;
out vec3 vPos; out vec3 vNrm; out vec4 vTan; out vec2 vUv;
vec3 qrot(vec4 q, vec3 v){
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
void main(){
  vec3 p = aPos; vec3 n = aNrm; vec3 tx = aTan.xyz;
  if(uInstanced == 1){
    p = qrot(iRot, p * iScale) + iTrans;
    n = normalize(qrot(iRot, n));
    tx = normalize(qrot(iRot, tx));
  }
  vec4 wp = uModel * vec4(p, 1.0);
  mat3 m3 = mat3(uModel);
  vPos = wp.xyz;
  vNrm = normalize(m3 * n);
  vTan = vec4(normalize(m3 * tx), aTan.w);
  vUv = aUv;
  gl_Position = uVP * wp;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vNrm; in vec4 vTan; in vec2 vUv;
uniform vec3 uCam; uniform int uMode;
uniform vec4 uMatParams; // x=alphaMode(0,1,2), y=alphaCutoff, z=emissiveStrength, w=transmission
uniform sampler2D tAlb; uniform sampler2D tOrm; uniform sampler2D tNrm; uniform sampler2D tEm;
out vec4 frag;
const float PI = 3.14159265;
vec3 s2l(vec3 c){ return pow(max(c,0.0), vec3(2.2)); }
vec3 l2s(vec3 c){ return pow(clamp(c,0.0,1.0), vec3(1.0/2.2)); }
vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0,1.0); }
float D_GGX(float nh, float r){ float a=r*r; float a2=a*a; float d=nh*nh*(a2-1.0)+1.0; return a2/max(PI*d*d,1e-6); }
float G_Smith(float nv, float nl, float r){ float k=(r+1.0)*(r+1.0)/8.0; return (nv/(nv*(1.0-k)+k))*(nl/(nl*(1.0-k)+k)); }
vec3 F_Schlick(float ct, vec3 f0){ return f0+(1.0-f0)*pow(clamp(1.0-ct,0.0,1.0),5.0); }
vec3 lightEval(vec3 n, vec3 v, vec3 l, vec3 col, vec3 alb, float r, float m, vec3 f0){
  float nl=max(dot(n,l),0.0); if(nl<=0.0) return vec3(0.0);
  vec3 h=normalize(v+l); float nv=max(dot(n,v),1e-4); float nh=max(dot(n,h),0.0); float hv=max(dot(h,v),0.0);
  vec3 F=F_Schlick(hv,f0);
  vec3 spec=(D_GGX(nh,r)*G_Smith(nv,nl,r)*F)/max(4.0*nv*nl,1e-4);
  vec3 kd=(1.0-F)*(1.0-m);
  return (kd*alb/PI+spec)*col*nl;
}
vec3 env(vec3 d){ float t=clamp(d.y*0.5+0.5,0.0,1.0); return t<0.5?mix(vec3(0.11,0.1,0.09),vec3(0.36,0.38,0.42),t*2.0):mix(vec3(0.36,0.38,0.42),vec3(0.55,0.68,0.88),(t-0.5)*2.0); }
void main(){
  int aMode = int(uMatParams.x + 0.5);
  float aCut = uMatParams.y;
  float emStr = uMatParams.z;
  float trans = uMatParams.w;
  vec4 albRgba = texture(tAlb, vUv);
  if(uMode != 3 && aMode == 1 && albRgba.a < aCut) discard;
  vec3 orm = texture(tOrm, vUv).rgb;
  vec3 nt = texture(tNrm, vUv).rgb * 2.0 - 1.0;
  vec3 emS = texture(tEm, vUv).rgb;
  float ao = orm.r; float rough = clamp(orm.g, 0.05, 1.0); float metal = orm.b;
  vec3 wn = normalize(vNrm) * (gl_FrontFacing ? 1.0 : -1.0);
  vec3 wt = normalize(vTan.xyz - wn * dot(wn, vTan.xyz));
  vec3 wb = cross(wn, wt) * vTan.w;
  vec3 n = normalize(wt*nt.x + wb*nt.y + wn*nt.z);
  vec3 v = normalize(uCam - vPos);
  if(uMode==1){ float d=max(dot(wn, normalize(vec3(0.6,0.85,0.5))),0.0)*0.55+0.45; frag=vec4(l2s(aces(vec3(0.78,0.77,0.74)*d*mix(0.22,1.0,ao)*1.15)), aMode==2?0.45:1.0); return; }
  if(uMode==2){ frag=vec4(n*0.5+0.5,1.0); return; }
  if(uMode==3){ frag=vec4(0.1,0.18,0.28,1.0); return; }
  vec3 alb = s2l(albRgba.rgb); vec3 f0 = mix(vec3(0.04), alb, metal);
  vec3 col = lightEval(n,v,normalize(vec3(0.62,0.85,0.52)),vec3(3.0,2.85,2.55),alb,rough,metal,f0);
  col += lightEval(n,v,normalize(vec3(-0.72,0.38,0.58)),vec3(0.95,1.1,1.35),alb,rough,metal,f0);
  col += lightEval(n,v,normalize(vec3(-0.5,0.45,-0.52)),vec3(0.9,0.95,1.15),alb,rough,metal,f0);
  float nv = max(dot(n,v),0.0);
  vec3 diffIbl = env(n)*alb*(1.0-metal)*0.55;
  vec3 refl = reflect(-v,n);
  vec3 specCol = mix(env(refl), env(vec3(0,1,0))*0.6+0.15, rough*rough);
  vec3 specIbl = specCol*F_Schlick(nv,f0)*(1.0-rough*0.7)*0.85;
  col += (diffIbl + specIbl) * mix(0.28, 1.0, ao);
  if(emStr > 0.0) col += s2l(emS) * emStr;
  float outA = 1.0;
  if(aMode == 2){
    float fres = F_Schlick(nv, vec3(0.04)).r;
    col = mix(col, mix(alb*0.35, specCol*1.4, clamp(fres*1.8,0.0,1.0)) + specIbl*2.2, trans*0.55);
    outA = clamp(albRgba.a*(1.0-trans*0.45) + fres*0.75, 0.14, 0.95);
  }
  frag = vec4(l2s(aces(col*1.15)), outA);
}`;

function mkShader(type, src){ const s=gl.createShader(type); gl.shaderSource(s,src); gl.compileShader(s); if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
const prog = gl.createProgram();
gl.attachShader(prog, mkShader(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, mkShader(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
const uVP=gl.getUniformLocation(prog,'uVP'), uModel=gl.getUniformLocation(prog,'uModel'), uInst=gl.getUniformLocation(prog,'uInstanced');
const uCam=gl.getUniformLocation(prog,'uCam'), uMode=gl.getUniformLocation(prog,'uMode'), uMatP=gl.getUniformLocation(prog,'uMatParams');
const uT0=gl.getUniformLocation(prog,'tAlb'), uT1=gl.getUniformLocation(prog,'tOrm'), uT2=gl.getUniformLocation(prog,'tNrm'), uT3=gl.getUniformLocation(prog,'tEm');

function parseGlb(bytes){
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jLen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes.buffer, bytes.byteOffset+20, jLen)));
  const bOff = 20 + jLen + 8;
  return {json, bin: bytes.subarray(bOff)};
}
function getAcc(g, idx){
  const acc = g.json.accessors[idx], bv = g.json.bufferViews[acc.bufferView];
  const off = (bv.byteOffset||0) + (acc.byteOffset||0);
  const comps = acc.type==='VEC4'?4:acc.type==='VEC3'?3:acc.type==='VEC2'?2:1;
  if(acc.componentType===5126) return new Float32Array(g.bin.slice(off, off+acc.count*comps*4).buffer);
  return new Uint32Array(g.bin.slice(off, off+acc.count*comps*4).buffer);
}
function makeSolidTex(r,g,b,a){
  const t=gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D,t);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([r,g,b,a]));
  return t;
}
async function loadTex(g, texIdx){
  const tDef = g.json.textures[texIdx];
  const imgDef = g.json.images[tDef.source], bv = g.json.bufferViews[imgDef.bufferView];
  const samp = (g.json.samplers && g.json.samplers[tDef.sampler||0]) || {};
  const blob = new Blob([g.bin.subarray(bv.byteOffset, bv.byteOffset+bv.byteLength)], {type:'image/png'});
  const bmp = await createImageBitmap(blob, {imageOrientation:'flipY'});
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, samp.wrapS===10497?gl.REPEAT:gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, samp.wrapT===10497?gl.REPEAT:gl.CLAMP_TO_EDGE);
  return t;
}
function matFromTRS(t, q, s){
  const [tx,ty,tz]=t||[0,0,0], [qx,qy,qz,qw]=q||[0,0,0,1], [sx,sy,sz]=s||[1,1,1];
  const xx=qx*qx, yy=qy*qy, zz=qz*qz, xy=qx*qy, xz=qx*qz, yz=qy*qz, wx=qw*qx, wy=qw*qy, wz=qw*qz;
  return [
    (1-2*(yy+zz))*sx, 2*(xy+wz)*sx, 2*(xz-wy)*sx, 0,
    2*(xy-wz)*sy, (1-2*(xx+zz))*sy, 2*(yz+wx)*sy, 0,
    2*(xz+wy)*sz, 2*(yz-wx)*sz, (1-2*(xx+yy))*sz, 0,
    tx, ty, tz, 1
  ];
}
function lookAt(e, t){
  const norm=v=>{const l=Math.hypot(...v)||1; return v.map(x=>x/l);};
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const f=norm(sub(t,e)), s=norm(cross(f,[0,1,0])), u=cross(s,f);
  return [s[0],u[0],-f[0],0, s[1],u[1],-f[1],0, s[2],u[2],-f[2],0, -dot(s,e),-dot(u,e),dot(f,e),1];
}
function persp(fov, aspect, n, f){
  const t=1/Math.tan(fov*Math.PI/360);
  return [t/aspect,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,(2*f*n)/(n-f),0];
}
function mul(a,b){
  const o=new Array(16).fill(0);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++) for(let k=0;k<4;k++) o[c*4+r]+=a[k*4+r]*b[c*4+k];
  return new Float32Array(o);
}

let yaw=0.65, pitch=0.42, dist=2.0, target=[0,0.4,0], baseDist=2.0, baseTarget=[0,0.4,0];
let mode=0, wire=false, draws=[], mats=[];
let drag=false, lastX=0, lastY=0;
canvas.onpointerdown=e=>{drag=true;lastX=e.clientX;lastY=e.clientY;canvas.setPointerCapture(e.pointerId);};
canvas.onpointerup=()=>{drag=false;};
canvas.onpointermove=e=>{
  if(!drag)return; const dx=e.clientX-lastX, dy=e.clientY-lastY; lastX=e.clientX; lastY=e.clientY;
  if(e.shiftKey){ target[1]+=dy*0.002*dist; target[0]-=dx*0.002*dist; }
  else { yaw-=dx*0.008; pitch=Math.max(-1.45,Math.min(1.45,pitch+dy*0.008)); }
};
canvas.onwheel=e=>{ dist=Math.max(0.25, dist*(1+Math.sign(e.deltaY)*0.12)); };
document.querySelectorAll('button[data-mode]').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('button[data-mode]').forEach(x=>x.classList.remove('active'));
  b.classList.add('active'); mode=Number(b.dataset.mode);
});
document.getElementById('btnWire').onclick=e=>{ wire=!wire; e.target.classList.toggle('active',wire); };
document.getElementById('btnReset').onclick=()=>{ yaw=0.65; pitch=0.42; dist=baseDist; target=[...baseTarget]; };

function render(){
  const dpr=window.devicePixelRatio||1, w=canvas.clientWidth*dpr|0, h=canvas.clientHeight*dpr|0;
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  gl.viewport(0,0,w,h); gl.clearColor(0.11,0.12,0.14,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  if(draws.length && mats.length){
    const cam=[target[0]+dist*Math.cos(pitch)*Math.sin(yaw), target[1]+dist*Math.sin(pitch), target[2]+dist*Math.cos(pitch)*Math.cos(yaw)];
    const vp = mul(persp(42, w/Math.max(h,1), 0.02, dist*12), lookAt(cam, target));
    gl.useProgram(prog);
    gl.uniformMatrix4fv(uVP,false,vp); gl.uniform3fv(uCam,new Float32Array(cam)); gl.uniform1i(uMode,mode);
    for(const d of draws){
      const m = mats[d.matIdx] || mats[0];
      if(m.alphaMode === 2){ gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); }
      else { gl.disable(gl.BLEND); gl.depthMask(true); }
      if(m.doubleSided || m.alphaMode !== 0) gl.disable(gl.CULL_FACE); else gl.enable(gl.CULL_FACE);
      gl.uniform4f(uMatP, m.alphaMode, m.alphaCutoff, m.emissiveStrength, m.transmission);
      gl.uniformMatrix4fv(uModel, false, d.model);
      gl.uniform1i(uInst, d.instCount > 0 ? 1 : 0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D,m.tAlb); gl.uniform1i(uT0,0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D,m.tOrm); gl.uniform1i(uT1,1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D,m.tNrm); gl.uniform1i(uT2,2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D,m.tEm); gl.uniform1i(uT3,3);
      gl.bindVertexArray(d.vao);
      if(d.instCount > 0){
        gl.drawElementsInstanced(gl.TRIANGLES, d.count, gl.UNSIGNED_INT, 0, d.instCount);
      } else {
        gl.drawElements(gl.TRIANGLES, d.count, gl.UNSIGNED_INT, 0);
        if(wire && m.alphaMode !== 1){
          gl.uniform1i(uMode,3);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, d.wbo);
          gl.drawElements(gl.LINES, d.wcount, gl.UNSIGNED_INT, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, d.ibo);
          gl.uniform1i(uMode,mode);
        }
      }
    }
    gl.depthMask(true); gl.disable(gl.BLEND);
  }
  requestAnimationFrame(render);
}

(async ()=>{
  const raw = Uint8Array.from(atob(EMBED_GLB_B64), c=>c.charCodeAt(0));
  const g = parseGlb(raw);
  const blackTex = makeSolidTex(0,0,0,255);
  const whiteTex = makeSolidTex(255,255,255,255);
  const flatNrm = makeSolidTex(128,128,255,255);
  const texCache = new Map();
  const getTex = async idx => { if(!texCache.has(idx)) texCache.set(idx, await loadTex(g, idx)); return texCache.get(idx); };

  for(const md of (g.json.materials||[])){
    const pbr = md.pbrMetallicRoughness||{};
    const tAlb = pbr.baseColorTexture ? await getTex(pbr.baseColorTexture.index) : whiteTex;
    const tOrm = pbr.metallicRoughnessTexture ? await getTex(pbr.metallicRoughnessTexture.index) : whiteTex;
    const tNrm = md.normalTexture ? await getTex(md.normalTexture.index) : flatNrm;
    const tEm = md.emissiveTexture ? await getTex(md.emissiveTexture.index) : blackTex;
    const am = md.alphaMode==='MASK'?1:(md.alphaMode==='BLEND'?2:0);
    const exts = md.extensions||{};
    const emStr = md.emissiveTexture ? ((exts.KHR_materials_emissive_strength && exts.KHR_materials_emissive_strength.emissiveStrength) || 1.0) : 0.0;
    const trans = (exts.KHR_materials_transmission && exts.KHR_materials_transmission.transmissionFactor) || 0.0;
    mats.push({tAlb,tOrm,tNrm,tEm,alphaMode:am,alphaCutoff:md.alphaCutoff??0.5,doubleSided:!!md.doubleSided,emissiveStrength:emStr,transmission:trans});
  }
  if(!mats.length) mats.push({tAlb:whiteTex,tOrm:whiteTex,tNrm:flatNrm,tEm:blackTex,alphaMode:0,alphaCutoff:0.5,doubleSided:false,emissiveStrength:0,transmission:0});

  let mn=[1e9,1e9,1e9], mx=[-1e9,-1e9,-1e9], totalTris=0, totalInst=0;
  const expandBounds = (p, m) => {
    const x=m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12], y=m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13], z=m[2]*p[0]+m[6]*p[1]+m[10]*p[2]+m[14];
    mn[0]=Math.min(mn[0],x); mn[1]=Math.min(mn[1],y); mn[2]=Math.min(mn[2],z);
    mx[0]=Math.max(mx[0],x); mx[1]=Math.max(mx[1],y); mx[2]=Math.max(mx[2],z);
  };
  const visitNode = (nodeIdx, parentMat) => {
    const node = g.json.nodes[nodeIdx];
    const localM = matFromTRS(node.translation, node.rotation, node.scale);
    const worldM = mul(parentMat, localM);
    if(node.mesh !== undefined){
      const mesh = g.json.meshes[node.mesh];
      for(const p of mesh.primitives){
        const pos=getAcc(g,p.attributes.POSITION), nrm=getAcc(g,p.attributes.NORMAL), tan=getAcc(g,p.attributes.TANGENT), uv=getAcc(g,p.attributes.TEXCOORD_0), idx=getAcc(g,p.indices);
        const vao=gl.createVertexArray(); gl.bindVertexArray(vao);
        const vbo=(loc,data,sz,div)=>{ const b=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b); gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,sz,gl.FLOAT,false,0,0); if(div) gl.vertexAttribDivisor(loc,div); };
        vbo(0,pos,3,0); vbo(1,nrm,3,0); vbo(2,tan,4,0); vbo(3,uv,2,0);
        const ibo=gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW);
        const lines=new Uint32Array(idx.length*2);
        for(let i=0;i<idx.length;i+=3){ const o=i*2; lines[o]=idx[i];lines[o+1]=idx[i+1];lines[o+2]=idx[i+1];lines[o+3]=idx[i+2];lines[o+4]=idx[i+2];lines[o+5]=idx[i]; }
        const wbo=gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,wbo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,lines,gl.STATIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo);

        let instCount = 0;
        const gExt = node.extensions && node.extensions.EXT_mesh_gpu_instancing;
        if(gExt && gExt.attributes){
          const it=getAcc(g, gExt.attributes.TRANSLATION), ir=getAcc(g, gExt.attributes.ROTATION), isc=getAcc(g, gExt.attributes.SCALE);
          instCount = it.length / 3 | 0;
          totalInst += instCount;
          vbo(4,it,3,1); vbo(5,ir,4,1); vbo(6,isc,3,1);
          for(let k=0;k<it.length;k+=3) expandBounds([it[k],it[k+1],it[k+2]], worldM);
          totalTris += (idx.length/3|0) * instCount;
        } else {
          for(let i=0;i<pos.length;i+=3) expandBounds([pos[i],pos[i+1],pos[i+2]], worldM);
          totalTris += idx.length/3|0;
        }
        draws.push({vao,ibo,wbo,count:idx.length,wcount:lines.length,matIdx:p.material||0,model:worldM,instCount});
      }
    }
    for(const c of (node.children||[])) visitNode(c, worldM);
  };
  const rootNodes = (g.json.scenes && g.json.scenes[g.json.scene||0].nodes) || [0];
  const ident = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  for(const rn of rootNodes) visitNode(rn, ident);
  draws.sort((a,b)=>(mats[a.matIdx].alphaMode - mats[b.matIdx].alphaMode));

  const sz=[mx[0]-mn[0],mx[1]-mn[1],mx[2]-mn[2]];
  baseTarget=[(mn[0]+mx[0])/2,(mn[1]+mx[1])/2,(mn[2]+mx[2])/2];
  target=[...baseTarget];
  baseDist=Math.max(0.6, Math.hypot(...sz)*1.45);
  dist=baseDist;
  const instNote = totalInst ? ` · ${totalInst.toLocaleString()} instances` : '';
  document.getElementById('stats').textContent = `${mats.length} mat(s) · ${totalTris.toLocaleString()} tris${instNote} · ${sz.map(v=>v.toFixed(2)).join('×')} m`;
  requestAnimationFrame(render);
})();
</script>
</body>
</html>
"""


def write_standalone_web_viewer(glb_path: Path, out_html: Path | None = None) -> Path:
    """Write a self-contained offline HTML/WebGL2 viewer embedding `glb_path` as base64."""
    glb_bytes = glb_path.read_bytes()
    b64 = base64.b64encode(glb_bytes).decode("ascii")
    name = glb_path.stem
    html = _HTML_TEMPLATE.replace("__NAME__", name).replace("__GLB_B64__", b64)
    target = out_html if out_html is not None else glb_path.with_name(f"{name}_viewer.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target
