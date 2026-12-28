"use strict";
const $ = id => document.getElementById(id);
let key, data, stops, showInk = false;
const wind = w => "w" + String(w).padStart(3,"0");
function useSpecimen() {
  key = $("scroll").value;
  data = traces[key];
  $("filter").hidden = key !== "139";
  $("filter").value = "normal";
  choose();
}
function choose() {
  const flags = $("filter").value === "flags";
  stops = data.views.filter(v => (data.flags || []).includes(v[0]) === flags);
  $("move").max = stops.length - 1;
  $("move").value = flags ? 0 : (key === "139" ? 4 : 1);
  display();
}
function mode(ink) {
  showInk = ink;
  $("ct").setAttribute("aria-pressed", String(!ink));
  $("prob").setAttribute("aria-pressed", String(ink));
  display();
}
function display() {
  const num = +$("move").value;
  const [i,l,t] = stops[num];
  const [cx,cy,z,y,x] = data.rows[i];
  const flags = $("filter").value === "flags";
  const base = "views/" + key + "_" + i;
  $("sheet").src = base + (showInk ? "_ink.jpg" : "_ct.jpg");
  $("xy").src = base + "_xy.jpg";
  $("ring").hidden = $("line").hidden = !$("overlay").checked;
  $("step").textContent = (num+1) + " / " + stops.length;
  $("flatNote").textContent = (showInk ? "Ink prediction · grey gaps" : "Unwrapped CT · fibres")
      + "  /  " + (data.um * 3.072).toFixed(1) + " mm wide, native layout orientation";
  $("slice").textContent = "Scanner XY · z " + Math.round(z) + "  /  " + (.416*data.um).toFixed(2)
      + " mm wide" + (key==="139" && i===0 ? " · black edge outside staged CT" : "");
  $("where").textContent = "Point " + i + "   ·   Reader " + (data.origin[0]+cx) + ", " + (data.origin[1]+cy)
      + "   ·   Working XYZ  " + [x,y,z].map(v=>v.toFixed(2)).join("   /   ") + "   ·   " + data.um + " µm";
  const ctx = $("line").getContext("2d");
  ctx.clearRect(0,0,1536,1024);
  ctx.beginPath();
  data.rows.forEach(([a,b]) => ctx.lineTo((a-l)/2,(b-t)/2));
  ctx.lineWidth=10; ctx.strokeStyle="#122d32"; ctx.stroke();
  ctx.lineWidth=5; ctx.strokeStyle="#35efcd"; ctx.stroke();
  const focus = (index,color,r) => {
    const [a,b]=data.rows[index];
    ctx.beginPath(); ctx.arc((a-l)/2,(b-t)/2,r,0,Math.PI*2);
    ctx.lineWidth=5; ctx.strokeStyle=color; ctx.stroke();
  };
  if (data.flags) data.flags.forEach(j=>focus(j,"#ff8059",10));
  focus(i, flags ? "#ffb600":"#36ffd4",23);
  const chart=$("map").getContext("2d");
  const step=2048/(data.rows.length-1);
  chart.fillStyle="#edece6";chart.fillRect(0,0,2048,96);
  function mark(j,top,bottom,colour,width) {
    chart.fillStyle=colour;chart.fillRect(j*step,top,width,bottom-top);
  }
  const legend=$("legend");
  legend.textContent="Click to visit the nearest available stop. ";
  function item(colour,word) {
    const swatch=document.createElement("span");
    swatch.className="swatch";swatch.style.backgroundColor=colour;
    legend.append(swatch,word);
  }
  if (data.w) {
    // Use a marked run and a separate strip of reference hits for context.
    data.w.forEach((v,j)=>mark(j,23,56,v>0?"#328c85":v<0?"#d0a050":"#aab8b7",Math.ceil(step)));
    data.segments.forEach(([a,b])=>mark(a,62,78,"#173d42",(b-a)*step));
    data.flags.forEach(j=>mark(j,14,60,"#cc4926",4));
    item("#328c85","One match");item("#d0a050","Multiple");item("#aab8b7","No match");
    item("#cc4926","Review");item("#173d42","Exported run");
  } else {
    mark(0,40,53,"#328c85",2048);
    item("#328c85","Route index");
  }
  stops.forEach(([a])=>mark(a,4,18,"#3c6062",4));
  mark(i,0,96,"#0e272b",6);
  const status=$("status");
  status.classList.toggle("warn",flags || key==="257cu");
  const desc=data.w && data.w[i];
  status.textContent= flags ? "Review points " + i + " → " + (i+1) + "  ·  " + wind(desc) + " → " + wind(data.w[i+1])
      + (desc===data.w[i+1] ? "  ·  Jump within the reference grid" : "  ·  Change of reference surface")
      : data.w ? (desc>0 ? "Single reference match at " + wind(desc) : desc<0 ? "Multiple nearby reference surfaces" : "No reference within the tolerance")
      : key==="257cu" ? "Selected close-up · local stretch warnings · excluded from the 50 pieces"
      : "Measured on the native grid · no public reference test here";
  $("note").textContent=flags ? "A transition can reflect a seam, a registration error or a sheet switch. These edges are excluded from the point collections."
      : key==="139" ? "Teal follows the automatic path. Orange rings show transitions to inspect. The strip below the images runs in path order. The 92 dark sections have continuous reference support."
      : "The path uses occupied tiles with short native edges. The raw XY view is a separate slice through the marked point. Displayed ink is a model score.";
}
function advance(delta) {
  $("move").value=(+$("move").value+stops.length+delta)%stops.length;
  display();
}
function detail() {
  const id=$("detail").value;
  $("inkDetail").src="views/139_-" + id + "_ink.jpg";
  $("ctDetail").src="views/139_-" + id + "_ct.jpg";
  $("marked").disabled=id!=="1";
  $("marks").hidden=$("key").hidden=id!=="1" || !$("marked").checked;
}
$("map").onclick=e=>{
  const loc=e.offsetX/$("map").clientWidth*(data.rows.length-1);
  const d=stops.map(([a])=>Math.abs(a-loc));
  $("move").value=d.indexOf(Math.min(...d));
  display();
};
$("scroll").onchange=useSpecimen;
$("filter").onchange=choose;
$("move").oninput=display;
$("overlay").onchange=display;
$("ct").onclick=()=>mode(false);
$("prob").onclick=()=>mode(true);
$("prev").onclick=()=>advance(-1);
$("next").onclick=()=>advance(1);
$("marked").onchange=$("detail").onchange=detail;
useSpecimen();
detail();
