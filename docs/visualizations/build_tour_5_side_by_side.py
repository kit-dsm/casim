"""Build a standalone, synchronized comparison for standard-case instance 1.

The S-shape path is reconstructed by the adjacent research script. Outcomes are
from matching original/CASIM runs, documented in README.md. This does not
pretend that the original simulator recorded a continuous physical trajectory.
"""

import json
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
routes = runpy.run_path(str(HERE / "reconstruct_routes.py"))["routes"]
route = routes["order8"]
route6 = routes["orders9to11"]
assert route[0] == (0, 0) and route[-1] == (1, -1)
assert route.index((2, 13)) == 15
assert route == routes["order8and10"]

def pick_events(path, ordered_picks, start):
    """Unit-edge, unit-pick times; checked against CASIM PickComplete events."""
    remaining = {tuple(pos): order_id for order_id, pos in ordered_picks}
    elapsed = 0.0
    events = []
    for previous, node in zip(path, path[1:]):
        elapsed += abs(node[0] - previous[0]) + abs(node[1] - previous[1])
        if node in remaining:
            events.append({"order": remaining.pop(node), "pos": node,
                           "time": start + elapsed + 1})
            elapsed += 1
    assert not remaining
    return events

tour5_picks = [(8, (2, 12)), (8, (4, 3)), (8, (5, 13))]
tour6_picks = [(9, (1, 1)), (10, (2, 13)), (11, (4, 14)), (11, (5, 15))]
casim_events = pick_events(route, tour5_picks, 248.51492099133355)
casim_events += pick_events(route6, tour6_picks, 329.51492099133355)
assert [round(event["time"], 3) for event in casim_events] == [
    263.515, 285.515, 303.515, 332.515, 354.515, 384.515, 391.515]
original_nominal = pick_events(route, tour5_picks + [(10, (2, 13))],
                               248.51492099133355)

payload = json.dumps({
    "route": route,
    "route6": route6,
    "start": 248.51492099133355,
    "arrival": 295.76738243558043,
    "casimEnd": 329.51492099133355,
    "originalEnd": 330.51492099133355,
    "casimTour6End": 411.51492099133355,
    "casimO10": 354.51492099133355,
    "shelf": [2, 13],
    "picks": [[2, 12], [4, 3], [5, 13]],
    "picksAfterAdmission": [[2, 12], [2, 13], [4, 3], [5, 13]],
    "originalReportedAtArrival": [4, 6],
    "originalBatch": 5,
    "casimTour": 6,
    "casimPicks": casim_events,
    "originalNominalBefore": pick_events(route, tour5_picks, 248.51492099133355),
    "originalNominalPicks": original_nominal,
}, separators=(",", ":"))

html = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Walk or wait: route admission failure</title>
<style>
:root{font-family:Inter,Segoe UI,Arial,sans-serif;color:#e9f0f7;background:#0a111b}
*{box-sizing:border-box}body{margin:0;padding:20px;max-width:1500px;margin-inline:auto}
h1{font-size:clamp(1.5rem,2.4vw,2.35rem);margin:.15rem 0 .35rem}
.sub{color:#9eb0c4;margin:0 0 17px;line-height:1.5}.toolbar,.panel,.note{background:#111e2d;border:1px solid #29405a;border-radius:15px}
.toolbar{padding:15px 17px;margin-bottom:16px}.snapshots{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
button{border:1px solid #4a6685;background:#1b3048;color:#e9f0f7;border-radius:9px;padding:8px 11px;cursor:pointer;font:inherit}
button:hover,button.active{background:#215b79;border-color:#51b6d5}.scrub{display:flex;gap:12px;align-items:center}
input[type=range]{flex:1;min-width:100px;accent-color:#38c9df}.clock{font-variant-numeric:tabular-nums;min-width:94px;text-align:right;font-weight:700;color:#7de5ef}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.panel{padding:14px;min-width:0}
.panel h2{margin:0 0 4px;font-size:1.22rem}.panel .description{color:#9eb0c4;font-size:.89rem;margin:0 0 8px;min-height:2.1em}
svg{width:100%;height:auto;display:block;background:#0c1725;border-radius:10px;border:1px solid #21364d}
.facts{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:10px;font-size:.9rem}.fact{background:#0b1725;border-radius:8px;padding:8px}
.fact span{display:block;color:#90a7be;font-size:.75rem;margin-bottom:2px}.decision{margin-top:9px;padding:10px;border-radius:9px;font-weight:700}
.bad{background:#512630;color:#ffd1d6}.good{background:#163d3b;color:#bff6e3}.neutral{background:#223349;color:#c9d8e9}
.pickbox{margin-top:11px;padding:11px;background:#0b1725;border-radius:9px}.pickbox h3{font-size:.95rem;margin:0 0 7px}
.pickrow{display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-top:1px solid #23384e;font-size:.82rem}
.pickrow:first-of-type{border-top:0}.pickrow strong{white-space:nowrap}.done{color:#76dfaf}.pending{color:#92a8bd}.warning{color:#ff9da4}
.note{margin-top:16px;padding:13px 16px;line-height:1.5;color:#c9d8e9}.note strong{color:#fff}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:11px 0 0;font-size:.8rem;color:#b6c9d9}
.swatch{display:inline-block;width:20px;height:4px;vertical-align:middle;margin-right:5px;border-radius:2px}
@media(max-width:840px){.grid{grid-template-columns:1fr}.panel .description{min-height:0}}
</style>
</head>
<body>
<h1>Order 10 arrives after its shelf was passed</h1>
<p class="sub">Published standard-case instance 1 · tour 5 · wait-1 · S-shape · one picker. Both panels use the same clock and warehouse geometry.</p>
<section class="toolbar" aria-label="Replay controls">
  <div class="snapshots">
    <button type="button" data-at="0">Tour starts</button>
    <button type="button" data-at="16">Shelf passed</button>
    <button type="button" data-at="46.8">Just before arrival</button>
    <button type="button" data-at="arrival">Order 10 arrives</button>
    <button type="button" data-at="casimEnd">CASIM tour 5 ends</button>
    <button type="button" data-at="originalEnd">Original batch 5 completes</button>
    <button type="button" data-at="casimO10">CASIM picks O10</button>
    <button type="button" data-at="casimTour6End">CASIM tour 6 ends</button>
    <button type="button" id="play">▶ Play</button>
  </div>
  <div class="scrub"><span>Simulation time</span><input id="time" type="range" min="0" max="163" step="any" value="47.25246144424688" aria-label="Seconds since tour 5 started"><span class="clock" id="clock"></span></div>
</section>
<div class="grid">
  <section class="panel">
    <h2>Original stochastic waiting simulator</h2>
    <p class="description">One marker follows the nominal route clock. At completion, the simulator resets its vehicle to the start depot node.</p>
    <svg id="original" viewBox="0 0 560 510" role="img" aria-label="Original simulator nominal route and reversed admission suffix"></svg>
    <div class="facts"><div class="fact"><span>Nominal route position</span><b id="original-forward"></b></div><div class="fact"><span>Position used for O10 check</span><b id="original-reverse"></b></div><div class="fact"><span>O10 ahead on forward route?</span><b id="original-true"></b></div><div class="fact"><span>O10 in reversed suffix?</span><b id="original-stored"></b></div></div>
    <div class="decision" id="original-decision"></div>
    <div class="pickbox"><h3>Batch 5 items</h3><div id="original-picks"></div></div>
  </section>
  <section class="panel">
    <h2>CASIM</h2>
    <p class="description">CASIM records each pick. After tour 5, the panel follows tour 6 to show where order 10 is picked.</p>
    <svg id="casim" viewBox="0 0 560 510" role="img" aria-label="CASIM warehouse route and current forward position"></svg>
    <div class="facts"><div class="fact"><span>Picker position</span><b id="casim-forward"></b></div><div class="fact"><span>Current tour</span><b id="casim-status"></b></div><div class="fact"><span>O10 ahead on tour 5 at arrival?</span><b id="casim-remaining"></b></div><div class="fact"><span>O10 pick</span><b id="casim-assignment"></b></div></div>
    <div class="decision" id="casim-decision"></div>
    <div class="pickbox"><h3>Recorded PickComplete events</h3><div id="casim-picks"></div></div>
  </section>
</div>
<div class="legend"><span><i class="swatch" style="background:#75879b"></i>Nominally traveled / completed</span><span><i class="swatch" style="background:#32cadd"></i>Forward route still ahead</span><span><i class="swatch" style="background:#ee6dd4"></i>Reversed suffix used at arrival</span><span><i class="swatch" style="background:#ff6b75"></i>Order 10 shelf (2, 13)</span></div>
<aside class="note"><strong>Order 10 in the original:</strong> its recomputed route places the (2, 13) pick at nominal <strong>t=265.515</strong>, before the order arrives at <strong>t=295.767</strong>. The original simulator records no individual item-pick event; at <strong>t=330.515</strong> it marks every order in batch 5, including O10, fulfilled. The red O10 shelf therefore remains flagged as <strong>credited without a recorded pick</strong>. CASIM records an actual PickComplete for O10 on tour 6 at <strong>t=354.515</strong>. The left moving marker is only a nominal route-clock reconstruction; the magenta line is the reversed suffix used at O10's admission.</aside>
<script>
const DATA = __PAYLOAD__;
const route=DATA.route, reversed=[...route].reverse(), duration=DATA.arrival-DATA.start;
const casimEnd=DATA.casimEnd-DATA.start, originalEnd=DATA.originalEnd-DATA.start;
const casimTour6End=DATA.casimTour6End-DATA.start, casimO10=DATA.casimO10-DATA.start;
const key=p=>p.join(','), picks=new Set(DATA.picks.map(key)), picksAfter=new Set(DATA.picksAfterAdmission.map(key));
const picks6=new Set(DATA.casimPicks.filter(e=>e.time>=DATA.casimEnd).map(e=>key(e.pos)));
const shelf=DATA.shelf, xy=p=>[55+(p[0]-1)*68,445-p[1]*23];
const fmt=p=>`(${p[0].toFixed(p[0]%1?2:0)}, ${p[1].toFixed(p[1]%1?2:0)})`;
const poly=points=>points.map(p=>xy(p).join(',')).join(' ');
function progress(path,t,pickSet){
  let elapsed=0;
  for(let i=0;i<path.length-1;i++){
    const a=path[i],b=path[i+1],dist=Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1]);
    if(elapsed+dist>=t){const f=dist?Math.max(0,Math.min(1,(t-elapsed)/dist)):1;
      return {pos:[a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1])],next:i+1,cut:i+f};}
    elapsed+=dist;
    if(pickSet.has(key(b))){if(elapsed+1>t)return {pos:b,next:i+1,cut:i+1};elapsed+=1;}
  }
  return {pos:path.at(-1),next:path.length-1,cut:path.length-1};
}
function svgMap(el,t,isOriginal){
  const hasArrived=t>=duration-0.0001, onTour6=!isOriginal&&t>=casimEnd-0.0001;
  const activeRoute=onTour6?DATA.route6:route;
  const end=isOriginal?originalEnd:onTour6?casimTour6End:casimEnd;
  const shownTime=onTour6?Math.min(t-casimEnd,casimTour6End-casimEnd):Math.min(t,end);
  const f=progress(activeRoute,shownTime,onTour6?picks6:isOriginal&&hasArrived?picksAfter:picks);
  const complete=t>=end-0.0001;
  const position=complete?(isOriginal?route[0]:activeRoute.at(-1)):f.pos;
  const forwardRemaining=complete?[]:activeRoute.slice(f.next);
  const routeUntil=complete?activeRoute:activeRoute.slice(0,Math.max(1,Math.floor(f.cut)+1));
  const grid=Array.from({length:8},(_,i)=>`<line x1="${xy([i+1,0])[0]}" y1="${xy([i+1,17])[1]}" x2="${xy([i+1,0])[0]}" y2="${xy([i+1,0])[1]}" stroke="#284058" stroke-width="2"/>`).join('')+
    [0,17].map(y=>`<line x1="${xy([1,y])[0]}" y1="${xy([1,y])[1]}" x2="${xy([8,y])[0]}" y2="${xy([8,y])[1]}" stroke="#284058" stroke-width="2"/>`).join('');
  const labels=Array.from({length:8},(_,i)=>`<text x="${xy([i+1,0])[0]}" y="477" text-anchor="middle" fill="#8da7bf" font-size="13">${i+1}</text>`).join('');
  const path=`<polyline points="${poly(activeRoute)}" fill="none" stroke="#31536a" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>`+
    `<polyline points="${poly(routeUntil)}${complete?'':' '+xy(position).join(',')}" fill="none" stroke="#75879b" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>`+
    (complete?'':`<polyline points="${xy(position).join(',')} ${poly(forwardRemaining)}" fill="none" stroke="#32cadd" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>`);
  const reportIndex=reversed.findIndex(p=>key(p)===key(DATA.originalReportedAtArrival));
  const reverseRemaining=reversed.slice(reportIndex);
  const reverseOverlay=isOriginal&&hasArrived?`<polyline points="${poly(reverseRemaining)}" fill="none" stroke="#ee6dd4" stroke-width="4" stroke-dasharray="7 6" opacity=".85"/>`:'';
  const s=xy(shelf),p=xy(position);
  const pickSet=isOriginal?DATA.originalNominalPicks:DATA.casimPicks.filter(e=>onTour6?e.time>=DATA.casimEnd:e.time<DATA.casimEnd);
  const pickMarkers=pickSet.filter(e=>e.order!==10).map(e=>{
    const q=xy(e.pos),done=isOriginal?t>=originalEnd:t>=e.time-DATA.start;
    return `<circle cx="${q[0]}" cy="${q[1]}" r="7" fill="${done?'#60d9a0':'#0c1725'}" stroke="${done?'#60d9a0':'#ffcf70'}" stroke-width="3"/><text x="${q[0]+10}" y="${q[1]+4}" fill="#d8e6f1" font-size="11">O${e.order}</text>`;
  }).join('');
  const o10Done=!isOriginal&&t>=casimO10-0.0001;
  const o10Marker=`<circle cx="${s[0]}" cy="${s[1]}" r="12" fill="${o10Done?'#267958':hasArrived?'#48242b':'#0c1725'}" stroke="${o10Done?'#67e9ac':'#ff6b75'}" stroke-width="4"/><text x="${s[0]}" y="${s[1]+5}" text-anchor="middle" fill="#fff" font-weight="bold" font-size="14">${hasArrived?o10Done?'✓':'!':''}</text><text x="${s[0]+17}" y="${s[1]-13}" fill="${o10Done?'#9aefc8':'#ffc7cb'}" font-size="13" font-weight="bold">O10 shelf${hasArrived?'':' (future)'}</text>`;
  const marker=`<circle cx="${p[0]}" cy="${p[1]}" r="10" fill="#32cadd" stroke="#fff" stroke-width="2"/><text x="${p[0]+12}" y="${p[1]-12}" fill="#adf4f8" font-size="12">${complete?isOriginal?'reset to start':'end depot':isOriginal?'nominal':'picker'}</text>`;
  el.innerHTML=`<title>${isOriginal?'Original simulator':'CASIM'} at t=${(DATA.start+t).toFixed(3)}</title>`+grid+labels+path+reverseOverlay+
    pickMarkers+o10Marker+marker+
    `<text x="18" y="25" fill="#8da7bf" font-size="13">START (0, 0) → END (1, -1)</text>`;
  return {position,complete,hasArrived,onTour6,forwardContains:forwardRemaining.some(p=>key(p)===key(shelf)),reverseContains:reverseRemaining.some(p=>key(p)===key(shelf))};
}
const slider=document.getElementById('time'),clock=document.getElementById('clock');
const set=(id,value)=>document.getElementById(id).textContent=value;
const row=(name,status,css)=>`<div class="pickrow"><span>${name}</span><strong class="${css}">${status}</strong></div>`;
function draw(){
  const t=Number(slider.value),orig=svgMap(document.getElementById('original'),t,true),cas=svgMap(document.getElementById('casim'),t,false);
  const now=DATA.start+t, o10Picked=t>=casimO10-0.0001;
  clock.textContent=`t = ${(DATA.start+t).toFixed(3)} s`;
  set('original-forward',fmt(orig.position));set('original-reverse',orig.hasArrived?'(4, 6) at arrival':'—');
  set('original-true',orig.hasArrived?'No at arrival':'—');set('original-stored',orig.hasArrived&&orig.reverseContains?'Yes at arrival':'—');
  set('casim-forward',fmt(cas.position));set('casim-status',cas.onTour6?cas.complete?'Tour 6 complete':'Tour 6 · O9, O10, O11':'Tour 5 · O8');
  set('casim-remaining',orig.hasArrived?'No at arrival':'—');
  set('casim-assignment',o10Picked?'Done at t=354.515':orig.hasArrived?'Pending on tour 6':'Not arrived yet');
  const od=document.getElementById('original-decision'),cd=document.getElementById('casim-decision');
  od.textContent=orig.complete?'O10 marked fulfilled with batch 5; no individual pick event':orig.hasArrived?'O10 accepted after its nominal shelf passage':'Awaiting order 10';
  cd.textContent=o10Picked?'O10 picked at (2, 13) on tour 6 at t=354.515':cas.onTour6?'Tour 6 is traveling to the O10 shelf':orig.hasArrived?'O10 rejected from tour 5; assigned to tour 6':'Awaiting order 10';
  od.className='decision '+(orig.hasArrived?'bad':'neutral');cd.className='decision '+(orig.hasArrived?'good':'neutral');
  const originalRows=(orig.hasArrived?DATA.originalNominalPicks:[...DATA.originalNominalBefore,DATA.originalNominalPicks.find(e=>e.order===10)]);
  document.getElementById('original-picks').innerHTML=originalRows.map(e=>{
    const place=`O${e.order} at ${fmt(e.pos)}`;
    if(e.order===10){
      if(!orig.hasArrived)return row(place,'not arrived','pending');
      return row(place,orig.complete?'credited at t=330.515; no pick event':'nominal pass t=265.515, before arrival','warning');
    }
    return row(place,orig.complete?'credited at batch completion':now>=e.time?'nominal route passed':'ahead on nominal route',orig.complete?'done':'pending');
  }).join('');
  document.getElementById('casim-picks').innerHTML=DATA.casimPicks.map(e=>{
    const done=now>=e.time-0.0001;
    return row(`Tour ${e.time<DATA.casimEnd?'5':'6'} · O${e.order} at ${fmt(e.pos)}`,done?`picked t=${e.time.toFixed(3)}`:'not yet picked',done?'done':'pending');
  }).join('');
  document.querySelectorAll('[data-at]').forEach(b=>b.classList.toggle('active',Math.abs(t-(DATA[b.dataset.at]?DATA[b.dataset.at]-DATA.start:Number(b.dataset.at)))<.03));
}
document.querySelectorAll('[data-at]').forEach(b=>b.addEventListener('click',()=>{slider.value=DATA[b.dataset.at]?DATA[b.dataset.at]-DATA.start:b.dataset.at;draw()}));
slider.addEventListener('input',draw);
let timer=null;document.getElementById('play').addEventListener('click',()=>{
  const b=document.getElementById('play');if(timer){clearInterval(timer);timer=null;b.textContent='▶ Play';return}
  if(Number(slider.value)>=casimTour6End-.01)slider.value=0;
  b.textContent='❚❚ Pause';timer=setInterval(()=>{slider.value=Math.min(casimTour6End,Number(slider.value)+.4);draw();if(Number(slider.value)>=casimTour6End-.01){clearInterval(timer);timer=null;b.textContent='▶ Play'}},35);
});
draw();
</script>
</body></html>"""

output = HERE / "tour_5_side_by_side.html"
output.write_text(html.replace("__PAYLOAD__", payload), encoding="utf-8")
print(output)
