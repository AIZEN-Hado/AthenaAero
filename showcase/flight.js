"use strict";
const el = id => document.getElementById(id);
const lime = "#d2fb80", blue = "#87c9e3", soft = "#a5b1a7";
function surface(id) {
  const canvas = el(id), w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const width = Math.round(w * ratio), height = Math.round(h * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "10px ui-monospace, monospace";
  return {ctx, w, h};
}
function line(ctx, points, color, width = 1, dash = []) {
  if (points.length < 2) return;
  ctx.beginPath();
  points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}
function dot(ctx, x, y, r, color) {
  ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fillStyle=color; ctx.fill();
}
function caption(ctx, text, x, y, color=soft) {
  ctx.fillStyle=color; ctx.fillText(text,x,y);
}
async function init() {
  const response = await fetch("assets/simulation.json");
  if (!response.ok) throw Error("Could not load the simulation.");
  const {rows, events,track} = await response.json();
  const end=rows.at(-1)[0], truth=rows.map(r=>r.slice(1,4)), fused=rows.map(r=>r.slice(4));
  const errors=fused.map((p,i)=>Math.hypot(...p.map((v,k)=>v-truth[i][k])));
  const yMax=Math.ceil(Math.max(...errors)*10)/10;
  let time=0, running=!matchMedia("(prefers-reduced-motion: reduce)").matches, last=null, frame=null;
  const lerp=(a,b,f)=>a.map((v,k)=>v+(b[k]-v)*f);
  function draw() {
    const j=rows.findIndex(r=>r[0]>time), i=j<0?rows.length-1:Math.max(j-1,0);
    const k=Math.min(i+1,rows.length-1), f=k===i?0:(time-rows[i][0])/(rows[k][0]-rows[i][0]);
    const {ctx,w,h}=surface("flight"), scale=Math.min((w-60)/42,(h-64)/20);
    const project=([x,y,z])=>[w*.5+scale*(.93*(y-15)+.37*(x-8)),h*.57+scale*(.38*(x-8)-.24*(y-15)-.9*(z-35))];
    const plane=32;
    for(let x=-10;x<=26;x+=2) line(ctx,[project([x,-6,plane]),project([x,38,plane])],"#3b514133");
    for(let y=-6;y<=38;y+=2) line(ctx,[project([-10,y,plane]),project([26,y,plane])],"#536d5945");
    for(let y=0;y<=30;y+=10) {
      const [px,py]=project([20,y,plane]);caption(ctx,y+" m",px,py+10,"#7b9281");
    }
    const ref=truth.map(project);
    line(ctx,ref,blue,1.6,[3,4]);
    for(let a=0;a<=i;a+=22) {
      const p=fused[a];line(ctx,[project(p),project([p[0],p[1],plane])],"#b9de7d44",1,[2,3]);
    }
    const head=lerp(fused[i],fused[k],f), pos=project(head);
    const history=fused.slice(0,i+1).map(project).concat([pos]);
    line(ctx,history,"#d2fb8026",7);line(ctx,history,lime,2.5);
    dot(ctx,...ref[0],3,blue);dot(ctx,...pos,10,"#d2fb8026");dot(ctx,...pos,4,lime);
    const tx=Math.min(w-103,Math.max(12,pos[0]+17)),ty=Math.max(45,pos[1]-22);
    line(ctx,[pos,[tx,ty+3],[tx+70,ty+3]],"#a4bb83",1);
    caption(ctx,"TRACK  "+String(track).padStart(2,"0"),tx,ty,lime);
    caption(ctx,"Z  "+head[2].toFixed(2)+" m",tx,ty+17);
    const {ctx:s,w:sw,h:sh}=surface("sensors");
    let idx=0;
    for(const [sensor,color] of [["lidar",lime],["radar","#ffbd86"],["camera",blue]]) {
      const y=12+idx++*21;
      caption(s,sensor.toUpperCase(),0,y+2,color);
      for(const t of events[sensor]) {
        const x=58+(sw-62)*t/end;s.fillStyle=t<=time?color:"#405347";s.fillRect(x,y-7,1,10);
      }
    }
    const cursor=58+(sw-62)*time/end;line(s,[[cursor,0],[cursor,sh]],"#ffffff",1.4);
    const {ctx:g,w:gw,h:gh}=surface("residual");
    const gx=t=>38+(gw-40)*t/end, gy=d=>gh-8-(gh-19)*d/yMax;
    for(const value of [0,yMax/2,yMax]){
      caption(g,value.toFixed(2),0,gy(value)+3);
      line(g,[[35,gy(value)],[gw,gy(value)]],"#35443a");
    }
    const graph=errors.map((v,index)=>[gx(rows[index][0]),gy(v)]);
    line(g,graph,"#48594d");line(g,graph.slice(0,i+1),lime,1.5);
    dot(g,...graph[i],2.5,lime);
    el("error").textContent=errors[i].toFixed(3)+" m";
    el("clock").textContent=time.toFixed(2)+" s";el("seek").value=time;
    el("play").textContent=running?"Pause":"Play";el("play").setAttribute("aria-label",running?"Pause replay":"Play replay");
  }
  function animate(now) {
    frame=null;
    if(last!==null) time=(time+Math.min((now-last)/1000,.15)*Number(el("rate").value))%end;
    last=now;draw();
    if(running) frame=requestAnimationFrame(animate);
  }
  function setPlaying(value) {
    running=value;last=null;
    if(frame!==null) cancelAnimationFrame(frame);
    frame=running?requestAnimationFrame(animate):null;draw();
  }
  el("play").onclick=()=>setPlaying(!running);
  el("seek").max=end;
  el("seek").oninput=e=>{time=Number(e.target.value);setPlaying(false);};
  new ResizeObserver(draw).observe(el("replay"));
  document.addEventListener("visibilitychange",()=>{last=null;});
  setPlaying(running);
}
init().catch(()=>{el("notice").textContent="The replay data could not load. Refresh to try again.";el("play").disabled=true;el("seek").disabled=true;});
