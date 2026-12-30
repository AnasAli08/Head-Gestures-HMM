import {paint} from "./pose.js";
import {FaceLandmarker, FilesetResolver} from "./vendor/vision_bundle.mjs";

const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="session"]').content;
const video = $("video"), marker = $("landmarks"), chart = $("plot");
// A canvas makes browser-rescaled webcams and the tracker use the same pixels.
const input = document.createElement("canvas");
const pixels = input.getContext("2d",{alpha:false});
const labels = ["nod","shake"], counts = {nod:0,shake:0};
let stream = null, detector = null, opening = false, profile = null, generation = 0;
let centered = null, baseline = [], trace = [], lastFrame = 0, lastVideoTime = -1;
let tracking = false, nextCall = 0, busy = false, holdUntil = 0, after = 0;
let training = null, trial = null, checking = false;
const deg = 180 / Math.PI;

async function request(action,data={}) {
  const response = await fetch("/api/"+action,{method:"POST",
    headers:{"Content-Type":"application/json","X-Session":token},body:JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Request failed.");
  return result;
}
function warn(text="") {
  $("alert").textContent = text;
  $("alert").hidden = !text;
}
function errorText(err) {
  return err.message === "Failed to fetch" ? "Server unavailable. Run start.py and open the new address." : err.message;
}
function feed(text,style="") {
  $("feed").className = "chip "+style;
  $("feed").querySelector("span").textContent = text;
}
function guide(text="") {
  $("guide").textContent = text;
  $("guide").hidden = !text;
}
function decision(text,hint,kind="still") {
  if ($("result").textContent === text && $("description").textContent === hint) return;
  $("outcome").className = "result "+kind;
  $("result").textContent = text;
  $("description").textContent = hint;
  $("symbol").setAttribute("href","#"+kind);
}
function scores(result={}) {
  for (const label of labels) $(label+"Score").textContent = result.scores?.[label]?.toFixed(2) ?? "—";
  const names = ["·","P+","P−","Y+","Y−","?"];
  $("sequence").textContent = (result.symbols || []).map(i=>names[i]).join(" ");
}
function setProfile(info) {
  profile = info;
  $("source").textContent = info.personal ? "Personal models" : "Starter models";
  $("modelTitle").textContent = info.personal ? "Trained with your movements" : "Train with your own movements";
  $("modelInfo").textContent = info.personal ? "3 nods and 3 shakes saved. Your models reload at startup." :
    "Optional · Record 3 nods and 3 shakes. Only the angle measurements are saved.";
  $("train").textContent = info.personal ? "Train again" : "Start training";
  $("location").textContent = info.path;
  warn(info.warning);
  buttons();
}
function buttons() {
  $("toggle").disabled = opening || checking;
  $("toggle").querySelector("span").textContent = stream ? "Stop camera" : "Start camera";
  $("train").disabled = !stream || opening || !tracking || !centered;
  $("center").disabled = !stream || !!training;
  $("devices").disabled = !!training || opening;
  $("points").disabled = !stream;
  $("simulate").hidden = !!stream || opening;
  $("intro").hidden = !!training;
  $("saved").hidden = !!training || !profile?.personal;
  $("training").hidden = !training;
  $("record").disabled = checking || !!trial || ((!tracking || !centered) && trialCount() < 6);
  $("cancel").disabled = checking;
}
function counters() {
  $("nodCount").textContent = counts.nod;
  $("shakeCount").textContent = counts.shake;
}
function clearWindow() {
  generation++;
  trace = [];
  holdUntil = nextCall = after = 0;
  scores();
  plot();
}
function resetTracking() {
  tracking = false;
  centered = null;
  baseline = [];
  lastFrame = 0;
  lastVideoTime = -1;
  guide();
  clearWindow();
  marker.getContext("2d").clearRect(0,0,marker.width,marker.height);
  buttons();
}

// Face Landmarker returns a column-major 4x4 pose transform. Its third
// rotation column points along the face's local forward axis. Ignore translation.
function angles(matrix) {
  const [x,y,z] = matrix.slice(8,11);
  return [Math.atan2(-y, Math.hypot(x,z))*deg, Math.atan2(x,z)*deg];
}
function mark(points) {
  const w = marker.width = video.videoWidth, h = marker.height = video.videoHeight;
  if (!points || !$("points").checked) return;
  const ctx = marker.getContext("2d");
  function pos(index) { return [w*(1-points[index].x),h*points[index].y]; }
  ctx.lineWidth = Math.max(1.5,w/480);
  ctx.strokeStyle = "#91ffdabd";
  ctx.beginPath();
  for (const i of [33,1,263,33]) ctx.lineTo(...pos(i));
  ctx.stroke();
  for (const i of [33,263,1,152]) {
    ctx.beginPath();
    ctx.arc(...pos(i),Math.max(3,w/220),0,Math.PI*2);
    ctx.fillStyle = "#b6ffe5";
    ctx.fill();
    ctx.strokeStyle = "#15473a";
    ctx.stroke();
  }
}
function plot() {
  const box = chart.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = box.width, h = box.height, left = 32;
  if (w <= left || !h) return;
  chart.width = Math.round(w*dpr);
  chart.height = Math.round(h*dpr);
  const ctx = chart.getContext("2d");
  ctx.scale(dpr,dpr);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "#60768a";
  const y = a => h/2 - Math.max(-24,Math.min(24,a))*(h-10)/48;
  for (const a of [20,0,-20]) {
    ctx.fillText(a+"°",0,y(a)+4);
    ctx.strokeStyle = a===0 ? "#b8c8d4" : "#e3ebf1";
    ctx.beginPath(); ctx.moveTo(left,y(a)); ctx.lineTo(w,y(a)); ctx.stroke();
  }
  const end = trace.at(-1);
  $("pitch").textContent = end ? (Math.abs(end[1])<0.05?0:end[1]).toFixed(1)+"°" : "—";
  $("yaw").textContent = end ? (Math.abs(end[2])<0.05?0:end[2]).toFixed(1)+"°" : "—";
  if (!end) return;
  for (const axis of [1,2]) {
    ctx.strokeStyle = axis===1 ? "#007f72" : "#6454ce";
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (const row of trace) {
      const x = w-(end[0]-row[0])*(w-left)/4;
      ctx.lineTo(x,y(row[axis]));
    }
    ctx.stroke();
  }
}
function rowsSince(since) {
  const data = trace.filter(row => row[0] >= since);
  return data.map(([t,p,y])=>[+(t-data[0][0]).toFixed(4),+p.toFixed(3),+y.toFixed(3)]);
}
function logResult(label,demo){
  const history=$("events");
  const item=document.createElement("div");
  item.className="event "+label;
  const name=document.createElement("strong");
  name.textContent=({nod:"Nod",shake:"Shake",still:"Still",pending:"No reversal",uncertain:"Unclear"})[label] || "Waiting";
  const source=document.createElement("small");
  source.textContent=demo?"Sample":"Live";
  item.append(name,source);
  if(!history.querySelector(".event")) history.replaceChildren();
  history.prepend(item);
  while(history.children.length>6) history.lastElementChild.remove();
}
$("erase").onclick=()=>{$("events").textContent="Completed gestures and sample tests appear here."};
function show(result,now,isDemo) {
  if(isDemo || labels.includes(result.label)) logResult(result.label,isDemo);
  scores(result);
  const label = result.label;
  if (labels.includes(label)) {
    decision(label === "nod" ? "Nod · Yes" : "Shake · No",
      isDemo ? "Synthetic example · camera off" : label==="nod" ? "Up-and-down movement detected." : "Left-and-right movement detected.",label);
    if (!isDemo) {
      counts[label]++;
      counters();
      holdUntil = now + 1.15;
      after = holdUntil - 0.25;
    }
  } else if (label === "still") decision("Still",isDemo?"No clear angular movement.":"Nod for yes or shake for no.");
  else if (label === "pending") decision(isDemo?"No reversal":"Moving",isDemo?"A single turn is not a shake.":"Return toward the centre.");
  else decision("Unclear","Pause, then try one clear gesture.");
}
async function predict(now) {
  if (busy || now < holdUntil || now < nextCall) return;
  const data = rowsSince(Math.max(after,now-1.85));
  if (data.length < 4) return;
  nextCall = now+0.105;
  const id = generation;
  busy = true;
  try {
    const result = await request("classify",{rows:data});
    if (generation === id) show(result,now,false);
  } catch (err) {
    if (generation === id) decision("Paused",errorText(err));
    nextCall = now+1.0;
  } finally { busy = false; }
}
function lost(message) {
  if (trial) {
    trial = null;
    trainingText("Tracking interrupted. Repeat this trial.");
  }
  if (tracking || centered || baseline.length) resetTracking();
  decision("Waiting",message);
  feed("CAMERA ON");
  if (training) guide(message);
}
function consume(t,pitch,yaw) {
  if (lastFrame && t-lastFrame > 0.4) lost("Face tracking interrupted.");
  lastFrame = t;
  tracking = true;
  if (!centered) {
    baseline.push([t,pitch,yaw]);
    while (baseline.length && baseline[0][0] < t-1.15) baseline.shift();
    const stable = [1,2].every(i => {
      const values = baseline.map(row=>row[i]);
      return Math.max(...values)-Math.min(...values) < 6;
    });
    if (!stable) baseline = [[t,pitch,yaw]];
    feed("CENTERING");
    guide("Face forward and hold still for a moment.");
    decision("Centering","Keep your head steady.");
    if (t-baseline[0][0] < 0.72 || baseline.length < 4) return;
    centered = [1,2].map(i=>baseline.reduce((a,v)=>a+v[i],0)/baseline.length);
    feed("LIVE","live");
    guide();
    decision("Still","Nod for yes or shake for no.");
    buttons();
  }
  trace.push([t,pitch-centered[0],yaw-centered[1]]);
  while (trace[0][0] < t-4) trace.shift();
  plot();
  if (training) updateTraining(t);
  else predict(t);
}
function frame() {
  if (!stream || !detector || document.hidden || video.readyState < 2) return;
  const now = performance.now()/1000;
  if (video.currentTime === lastVideoTime) {
    if (lastFrame && now-lastFrame > 0.5) lost("Camera paused. Check the video feed.");
    return;
  }
  lastVideoTime = video.currentTime;
  try {
    if (input.width!==video.videoWidth || input.height!==video.videoHeight) {
      input.width=video.videoWidth;
      input.height=video.videoHeight;
    }
    pixels.drawImage(video,0,0,input.width,input.height);
    const result = detector.detectForVideo(input,now*1000);
    const faces = result.faceLandmarks;
    if (faces.length !== 1 || !result.facialTransformationMatrixes.length) {
      mark(null);
      return lost(faces.length>1 ? "Please keep one face in the frame." : "Move your face into the frame.");
    }
    const face = faces[0];
    if (Math.abs(face[33].x-face[263].x)<0.057) {
      mark(null);
      return lost("Move a little closer.");
    }
    mark(face);
    const [p,y] = angles(result.facialTransformationMatrixes[0].data);
    if (!Number.isFinite(p+y) || Math.abs(y)>65 || Math.abs(p)>60) return lost("Look toward the camera.");
    consume(now,p,y);
  } catch (err) {
    stop();
    warn("Unable to track the video. Open the app in Edge or Chrome and try again.");
    console.error(err);
  }
}
function stop() {
  generation++;
  if (stream) stream.getTracks().forEach(track=>track.stop());
  stream = null;
  video.srcObject = null;
  paint($("pose"),0,0);
  document.querySelectorAll("#simulate button").forEach(b=>b.removeAttribute("aria-pressed"));
  pixels.clearRect(0,0,input.width,input.height);
  video.hidden = marker.hidden = true;
  $("placeholder").hidden = false;
  $("emptyTitle").textContent = "Camera is off";
  $("emptyHint").textContent = "Start the camera to try a gesture or test a sample signal below.";
  training = trial = null;
  resetTracking();
  feed("OFF");
  decision("Waiting","Start the camera or choose a sample.");
}
async function startCamera(device) {
  if (opening) return;
  opening = true;
  stop();
  warn();
  buttons();
  $("emptyTitle").textContent = "Starting the camera…";
  $("emptyHint").textContent = "Allow camera access to track your head movement.";
  feed("STARTING");
  let phase = "camera";
  try {
    const constraints = {height:{ideal:480},width:{ideal:640}};
    if (device) constraints.deviceId = {exact:device};
    const media = await navigator.mediaDevices.getUserMedia({video:constraints,audio:false});
    stream = media;
    const track = media.getVideoTracks()[0];
    track.onended = () => { if (stream===media) stop(); };
    video.srcObject = media;
    await video.play();
    phase = "detector";
    $("emptyTitle").textContent = "Loading the face tracker…";
    $("emptyHint").textContent = "Reading the model from your laptop.";
    if (!detector) {
      const files = await FilesetResolver.forVisionTasks("/vendor/wasm");
      detector = await FaceLandmarker.createFromOptions(files,{
        baseOptions:{modelAssetPath:"/vendor/face_landmarker.task",delegate:"CPU"},
        runningMode:"VIDEO",numFaces:2,outputFacialTransformationMatrixes:true,
        minFaceDetectionConfidence:0.48, minFacePresenceConfidence:0.55, minTrackingConfidence:0.5
      });
    }
    if (stream!==media) return;
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="videoinput");
    $("devices").replaceChildren();
    cams.forEach((d,i)=>$("devices").add(new Option(d.label || "Camera "+(i+1),d.deviceId)));
    $("devices").value = track.getSettings().deviceId || cams[0]?.deviceId || "";
    $("devices").hidden = cams.length < 2;
    $("placeholder").hidden = true;
    video.hidden = marker.hidden = false;
    feed("CAMERA ON");
  } catch (err) {
    stop();
    $("emptyTitle").textContent = phase === "camera" ? "Camera unavailable" : "Tracker unavailable";
    $("emptyHint").textContent = phase === "detector" ?
      "Use Edge or Chrome. Check that the entire ZIP was extracted, including mediapipe.zip." :
      err.name === "NotAllowedError" ? "Allow camera access in the browser and click Start camera." :
      "Check the webcam and close any other camera apps. You can try sample signals below.";
    console.info(err.message);
  } finally { opening=false; buttons(); }
}

// Training always requires the live camera. Artificial examples never enter the CSV.
function trialCount() { return training ? training.nod.length + training.shake.length : 0; }
function trainingText(note="") {
  if (!training) return;
  const n = trialCount(), kind = n<3 ? "nod" : "shake";
  $("progress").value = n;
  $("counter").textContent = n+" / 6";
  $("trainTitle").textContent = n===6 ? "Six trials ready" : "Trial "+(n+1)+" · "+(n<3?"Nod for yes":"Shake for no");
  const instruction = n===6 ? "Save just the timing and angles of these six trials to train both HMMs." :
    "After the countdown, "+(n<3?"dip your chin and bring it back up twice.":"turn gently left, right, then back to centre.");
  $("instructions").textContent = (note ? note+" " : "")+instruction;
  $("record").textContent = n===6 ? "Train & save" : "Record "+kind;
  guide(n===6 ? "All trials complete. Select Train & save." : "Ready for "+kind+" "+(n%3+1)+" of 3");
  buttons();
}
function updateTraining(t) {
  if (!trial) {
    decision(trialCount()===6?"Ready to train":"Training mode","Live counting is paused.");
    return;
  }
  const elapsed = t-trial.start;
  if (elapsed<0) {
    guide("Get ready · "+Math.ceil(-elapsed));
    decision("Get ready","Hold still until the countdown ends.");
    return;
  }
  const msg = trial.label==="nod"?"Nod twice":"Shake left and right";
  guide(msg+" · "+Math.max(0,2.6-elapsed).toFixed(1)+" s");
  decision(msg,"Measuring head angles…",trial.label);
  if (elapsed>=2.6) {
    const label = trial.label, data = rowsSince(trial.start);
    trial = null;
    validateTrial(label,data);
  }
}
async function validateTrial(label,data) {
  const owner = training;
  checking = true;
  buttons();
  try {
    await request("check",{label,rows:data});
    if (owner===training && training) {
      training[label].push(data);
      trainingText("Trial accepted.");
    }
  } catch (err) {
    if (owner===training) trainingText(errorText(err));
  } finally { checking=false; buttons(); }
}
function cancelTraining() {
  training = trial = null;
  clearWindow();
  guide();
  buttons();
  decision("Still","Nod for yes or shake for no.");
}
async function record() {
  if (!training || checking || trial) return;
  if (trialCount()<6) {
    if (!tracking || !centered) return;
    trial = {label:trialCount()<3?"nod":"shake",start:performance.now()/1000+1.5};
    buttons();
    $("stage").scrollIntoView({block:"nearest",behavior:"smooth"});
    return;
  }
  if ((profile.personal || profile.warning) && !confirm("Replace the saved motion samples with these six trials?")) return;
  checking=true;
  buttons();
  try {
    setProfile(await request("train",{samples:training}));
    cancelTraining();
  } catch (err) { trainingText(errorText(err)); }
  finally { checking=false; buttons(); }
}
async function simulate(label) {
  if (stream || opening) return;
  clearWindow();
  const id = generation;
  feed("SAMPLE SIGNAL","sample");
  warn();
  document.querySelectorAll("#simulate button").forEach(button=>button.setAttribute("aria-pressed",String(button.id.toLowerCase()==="demo"+label)));
  $("emptyTitle").textContent = {nod:"Nod  /  pitch",shake:"Shake  /  yaw",turn:"One-way turn",still:"Holding still"}[label];
  $("emptyHint").textContent = "Synthetic angles · camera off";
  decision("Testing","Scoring a sample sequence…");
  for (let i=0; i<=60; i++) {
    if (id!==generation) return;
    const a = 15*Math.sin(2*Math.PI*2*i/60), b = .8*Math.sin(i/6);
    const [p,y]=({nod:[a,b],shake:[b,a],turn:[0,Math.min(21,i*.72)],still:[0,0]})[label];
    paint($("pose"),p,y);
    trace.push([i/20,p,y]);
    plot();
    await new Promise(resolve=>setTimeout(resolve,47));
  }
  try {
    if (id!==generation) return;
    const result = await request("classify",{rows:rowsSince(0)});
    if (id===generation) show(result,0,true);
  } catch (err) { warn(errorText(err)); }
}
$("toggle").onclick = () => {
  if (!stream) return startCamera();
  if (training && !confirm("Stop the camera and discard unfinished trials?")) return;
  stop();
};
$("devices").onchange = () => startCamera($("devices").value);
$("clear").onclick = () => {counts.nod=counts.shake=0; counters();};
$("center").onclick = resetTracking;
$("demoNod").onclick = () => simulate("nod");
$("demoShake").onclick = () => simulate("shake");
$("train").onclick = () => {
  training = {nod:[],shake:[]};
  clearWindow();
  trainingText();
  $("personal").scrollIntoView({block:"nearest",behavior:"smooth"});
};
$("record").onclick = record;
$("cancel").onclick = cancelTraining;
$("delete").onclick = async () => {
  if (!confirm("Delete the saved CSV from this laptop and restore the starter HMMs?")) return;
  try { setProfile(await request("reset",{confirm:true})); clearWindow(); }
  catch (err) { warn(errorText(err)); }
};
$("download").onclick = async () => {
  try {
    const data = await request("export");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([data.csv],{type:"text/csv"}));
    link.download = "head_movements.csv";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1500);
  } catch (err) { warn(errorText(err)); }
};
window.addEventListener("resize",plot);
window.addEventListener("pagehide",()=>stream?.getTracks().forEach(t=>t.stop()));
document.addEventListener("visibilitychange",()=>{
  if (document.hidden && stream) lost("Look straight ahead to resume.");
});
plot();
request("status").then(info=>{
  setProfile(info);
  setInterval(()=>{ if(!opening) frame(); },50);
  paint($("pose"),0,0);
  feed("CAMERA OFF");
}).catch(err=>warn(errorText(err)));

$("demoTurn").onclick=()=>simulate("turn");
$("demoStill").onclick=()=>simulate("still");
