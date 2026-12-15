"use strict";
const el = id => document.getElementById(id);
const orange = "#b6411f", indigo = "#403c91", soft = "#56546a";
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
  const response = await fetch("assets/field-study.json");
  if (!response.ok) throw Error("Could not load the recording");
  const {rows, counts, duration:end} = await response.json();
  const truth = rows.map(r => r.slice(1,4));
  const estimates = rows.map(r => r[7] === null ? null : r.slice(4,7));
  const errors = estimates.map((p,i) => p && Math.hypot(...p.map((v,k) => v-truth[i][k])));
  const points = truth.concat(estimates.filter(Boolean));
  const floor = Math.floor(Math.min(...points.map(p=>p[2]))/5)*5;
  const sensors = Object.keys(counts);
  const peak = Math.max(...sensors.flatMap(name=>counts[name]));
  let time=0, running=!matchMedia("(prefers-reduced-motion: reduce)").matches, last=null, frame=null;
  function draw() {
    const next = rows.findIndex(r => r[0] > time);
    const i = next < 0 ? rows.length-1 : next-1;
    const current = rows[i];
    const bin = Math.min(rows.length-1,Math.max(0,i));
    const id = current?.[7], matched = id != null;
    const {ctx,w,h} = surface("flight");
    const view = el("view").value;
    function project([x,y,z]) {
      if(view==="plan") return [y,-x];
      if(view==="side") return [y,-z];
      return [.88*y+.48*x, .27*x-.18*y-.94*z];
    }
    const projected = points.map(project);
    const low = [0,1].map(k=>Math.min(...projected.map(p=>p[k])));
    const high = [0,1].map(k=>Math.max(...projected.map(p=>p[k])));
    const scale = Math.min((w-92)/(high[0]-low[0]),(h-85)/(high[1]-low[1]));
    function pixel(p) {
      const [x,y]=project(p);
      return [w/2+(x-(high[0]+low[0])/2)*scale,h/2+7+(y-(high[1]+low[1])/2)*scale];
    }
    for(let n=-25;n<=25;n+=5) {
      line(ctx,[pixel([n,-25,floor]),pixel([n,25,floor])],"#bdb5a485");
      line(ctx,[pixel([-25,n,floor]),pixel([25,n,floor])],"#bdb5a485");
    }
    line(ctx,truth.map(pixel),indigo,1.8,[3,4]);
    let segment=[];
    for(let j=0;j<=i;j++) {
      if(!estimates[j] || rows[j][7]!==rows[j-1]?.[7]) {
        line(ctx,segment,orange,2.6);segment=[];
      }
      if(estimates[j]) segment.push(pixel(estimates[j]));
    }
    line(ctx,segment,orange,2.6);
    const fraction=current && next>=0 ? (time-current[0])/(rows[next][0]-current[0]) : 0;
    function tween(a,b) {return a.map((v,k)=>v+(b[k]-v)*fraction);}
    const reference=current && next>=0 ? tween(truth[i],truth[next]) : truth[i];
    if(current) dot(ctx,...pixel(reference),4,indigo);
    if(matched) {
      const head=next>=0 && rows[next][7]===id ? tween(estimates[i],estimates[next]) : estimates[i];
      const [x,y]=pixel(head);
      line(ctx,[pixel(estimates[i]),[x,y]],orange,2.6);
      dot(ctx,x,y,10,"#bc472c32");dot(ctx,x,y,4,orange);
      line(ctx,[[x,y],pixel(reference)],orange,1);
      caption(ctx,"ID "+id,Math.min(x+9,w-44),Math.max(42,y-7),orange);
    }
    line(ctx,[[20,h-25],[20+scale*5,h-25]],soft,2);
    caption(ctx,"5 m",20,h-32);
    const {ctx:s,w:sw,h:sh}=surface("sensors");
    const colWidth=(sw-63)/rows.length;
    sensors.forEach((name,index)=>{
      const y=14+index*20;
      caption(s,name.toUpperCase(),0,y,soft);
      counts[name].forEach((n,j)=>{
        s.fillStyle="rgba(63,57,138,"+(.06+.88*n/peak)+")";
        s.fillRect(57+j*colWidth,y-9,colWidth+.1,11);
      });
    });
    const cursor=57+(sw-63)*time/end;
    line(s,[[cursor,0],[cursor,sh]],orange,2);
    const {ctx:g,w:gw,h:gh}=surface("residual");
    const gx=t=>30+(gw-36)*t/end, gy=value=>gh-8-(gh-16)*value/3;
    for(const value of [0,1,2,3]){
      caption(g,value+" m",0,gy(value)+3);
      line(g,[[28,gy(value)],[gw,gy(value)]],"#cec7bc");
    }
    let series=[];
    errors.forEach((error,j)=>{
      if(error===null || rows[j][7]!==rows[j-1]?.[7]){
        line(g,series,indigo,1.2);series=[];
      }
      if(error!==null)series.push([gx(rows[j][0]),gy(error)]);
    });
    line(g,series,indigo,1.2);
    line(g,[[gx(time),0],[gx(time),gh]],"#a44a3288");
    if(matched)dot(g,gx(current[0]),gy(errors[i]),3,orange);
    el("error").textContent=matched?errors[i].toFixed(2)+" m":"—";
    el("match").textContent=!current?"Awaiting first sample":matched?"Matched · track "+id:"No match within 3 m";
    const coords=p=>p?p.map(v=>v.toFixed(1)).join(" / ")+" m":"—";
    el("xyz").textContent=coords(current&&truth[i]);
    el("fused").textContent=coords(current&&estimates[i]);
    el("traffic").textContent=current?sensors.map(name=>counts[name][bin]).join(" / "):"—";
    el("clock").textContent=time.toFixed(2)+" s";el("seek").value=time;
    el("play").textContent=running?"Pause":"Play";el("play").setAttribute("aria-label",running?"Pause replay":"Play replay");
  }
  el("view").onchange=draw;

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
  const landmarks={
    switch:rows.findIndex((r,j)=>j>0 && r[7]!=null && rows[j-1][7]!=null && r[7]!==rows[j-1][7]),
    gap:rows.findIndex(r=>r[7]===null),
    return:rows.findIndex((r,j)=>j>0 && rows[j-1][7]===null && r[7]!=null)
  };
  for(const button of document.querySelectorAll("[data-landmark]")){
    const index=landmarks[button.dataset.landmark];
    button.disabled=index<0;
    button.onclick=()=>{time=rows[index][0];setPlaying(false);};
  }
  el("play").onclick=()=>setPlaying(!running);
  el("seek").max=end;
  el("seek").oninput=e=>{time=Number(e.target.value);setPlaying(false);};
  new ResizeObserver(draw).observe(el("replay"));
  document.addEventListener("visibilitychange",()=>{last=null;});
  setPlaying(running);
}
init().catch(()=>{el("notice").textContent="The replay data could not load. Refresh to try again.";el("play").disabled=true;el("seek").disabled=true;});
