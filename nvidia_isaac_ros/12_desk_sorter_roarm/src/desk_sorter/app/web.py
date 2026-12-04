"""Small web UI (stdlib http.server, no extra deps).

  GET  /                 page: text box, queue, live status, history, E-STOP, camera snapshot
  GET  /status           JSON status
  GET  /snapshot.png     camera image (mock: top-down map; sim: scene camera; camera world: annotated table-camera frame; fixed: placeholder)
  POST /request          {"text": "put the marker in bin 2"}  -> plan / clarification
  POST /estop            latch the e-stop          POST /reset_estop        POST /home       POST /clear
  POST /voice            raw audio body (wav/webm) -> transcribed + submitted; only with --voice (faster-whisper)
Kitting (Phase B):
  GET  /kits             kit definitions {name: {slots}} + tray/reject bin
  GET  /kit/status       current build (per-slot progress), last QC (per-slot rows)
  GET  /kit/history?kit=repair%20kit%20A        QC history lines of a kit
  GET  /kit/report?id=<report id>&fmt=json|md|png  download a QC report (id from /kit/status last_qc.id)
  POST /kit/build {"kit": "repair kit A"}   POST /kit/check {"kit": ...}   POST /kit/continue   POST /kit/cancel
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Desk sorter</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;max-width:1000px;color:#222}
#estop{background:#c00;color:#fff;font-size:28px;font-weight:700;padding:18px 36px;border:0;border-radius:10px;cursor:pointer}
#estop.latched{background:#600}
.row{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:8px 0;flex:1;min-width:280px}
input[type=text]{width:70%;font-size:18px;padding:6px}
button{font-size:16px;padding:6px 12px}
td{padding:2px 8px}.ok,.placed,.already,.cleared,.pass,.empty{color:#080}.missing,.wrong,.extra,.unexpected,.fail,.short{color:#b00}
.uncheckable,.check_by_hand,.queued{color:#a60}.success{color:#080}.failed,.error,.wrong_object{color:#b00}.not_found,.unverified{color:#a60}
.estopped{color:#b00;font-weight:700}#msg{min-height:1.4em;font-weight:600}
</style></head><body>
<div class="row"><h2 style="flex:1">Desk sorter <small id="backend"></small></h2>
<button id="estop" onclick="post('/estop')">E-STOP</button></div>
<div class="card"><input id="text" type="text" placeholder="put the marker in bin 2 / clear the desk"
 onkeydown="if(event.key=='Enter')send()"> <button onclick="send()">Send</button>
 <button onclick="post('/reset_estop')">Reset e-stop</button> <button onclick="post('/home')">Home</button>
 <button onclick="post('/clear')">Clear queue</button> <span id="voice"></span>
 <div id="msg"></div></div>
<div class="row">
<div class="card"><b>Now</b><div id="current">idle</div><b>Queue</b><ol id="queue"></ol>
<b>On the table</b><div id="visible"></div><b>Joints</b> <code id="joints"></code></div>
<div class="card"><b>Camera</b><br><img id="cam" src="/snapshot.png" width="320"></div></div>
<div class="card" id="kitcard" style="display:none"><b>Kitting &amp; QC</b>
 <select id="kitsel"></select> <button onclick="kit('build')">Build kit</button>
 <button onclick="kit('check')">Check kit (QC only)</button> <span id="kitq"></span>
 <div class="row"><div style="flex:1;min-width:280px"><b>Build progress</b> <span id="kitstate"></span>
 <table id="kitslots"></table><small id="kitplan"></small></div>
 <div style="flex:1;min-width:280px"><b>Last QC</b> <span id="qcverdict"></span> <span id="qclinks"></span>
 <table id="qcslots"></table><img id="qcimg" width="360" style="display:none"></div></div>
 <b>QC history</b> <small id="qchist"></small></div>
<div class="card"><b>Results</b><table id="hist"></table></div>
<div class="card"><b>Messages</b><div id="msgs"></div><small id="log"></small></div>
<script>
async function post(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify(b||{})});const j=await r.json();if(j.clarification)msg(j.clarification);else if(j.error)msg(j.error);
 return j}
function msg(t){document.getElementById('msg').textContent=t}
async function send(){const e=document.getElementById('text');const j=await post('/request',{text:e.value});
 if(!j.clarification){msg('queued: '+j.tasks.map(t=>t.object+' -> bin '+t.bin).join(', '));e.value=''}}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function tick(){try{const s=await (await fetch('/status')).json();
 document.getElementById('backend').textContent='('+s.backend+', '+s.policy+')';
 const b=document.getElementById('estop');b.className=s.estopped?'latched':'';
 b.textContent=s.estopped?'E-STOP LATCHED':'E-STOP';
 document.getElementById('current').textContent=s.current?(s.current.phase+': '+s.current.object+' -> bin '+
  s.current.bin+(s.current.attempt?' (attempt '+s.current.attempt+')':'')):'idle';
 document.getElementById('queue').innerHTML=s.queue.map(t=>'<li>'+esc(t.object)+' &rarr; bin '+t.bin+'</li>').join('');
 document.getElementById('visible').textContent=s.visible.join(', ')||'-';
 document.getElementById('joints').textContent=s.joints.join(', ');
 document.getElementById('hist').innerHTML=s.history.map(h=>'<tr><td>'+esc(h.object)+'</td><td>bin '+h.bin+
  '</td><td class="'+h.outcome+'">'+h.outcome+'</td><td>'+h.attempts+' try</td><td>'+h.seconds+' s</td><td>'+
  esc(h.detail||'')+'</td></tr>').join('');
 document.getElementById('msgs').innerHTML=s.messages.slice().reverse().map(m=>'<div>'+esc(m.text)+'</div>').join('');
 document.getElementById('log').textContent='log: '+s.log;
 document.getElementById('cam').src='/snapshot.png?'+Date.now();}catch(e){msg('lost connection')}}
let kitsLoaded=false,lastQc=null;
async function kit(c){const k=document.getElementById('kitsel').value;const j=await post('/kit/'+c,{kit:k});
 if(!j.clarification&&!j.error)msg(c=='build'?('kit queued: '+j.tasks.length+' task(s)'):'QC queued')}
function kitTick(s){const k=s.kit;if(!k)return;document.getElementById('kitcard').style.display='';
 if(!kitsLoaded){document.getElementById('kitsel').innerHTML=k.kits.map(n=>'<option'+(n==k.default?' selected':'')+
  '>'+esc(n)+'</option>').join('');kitsLoaded=true}
 document.getElementById('kitq').innerHTML=k.pending_question?'<b>Shortage:</b> <button onclick="post(\\'/kit/continue\\')">'+
  'Build partial kit</button> <button onclick="post(\\'/kit/cancel\\')">Cancel</button>':(k.qc_available?'':'(no camera: no QC)');
 const jb=k.job;document.getElementById('kitstate').textContent=jb?(jb.kit+': '+jb.state+' ('+jb.seconds+' s)'):'-';
 document.getElementById('kitslots').innerHTML=jb?('<tr><th>slot</th><th>expected</th><th>state</th><th></th></tr>'+
  jb.slots.map(r=>'<tr><td>'+r.slot+'</td><td>'+esc(r.expected||'-')+'</td><td class="'+r.state.split(' ')[0]+'">'+
  esc(r.state)+'</td><td>'+esc(r.detail)+'</td></tr>').join('')):'';
 document.getElementById('kitplan').textContent=jb?jb.plan.notes.join('; '):'';
 const q=k.last_qc;if(!q)return;document.getElementById('qcverdict').innerHTML='<span class="'+q.verdict+'">'+
  q.verdict.toUpperCase()+'</span> '+esc(q.kit)+' '+q.time+' ('+q.method+')';
 const id=encodeURIComponent(q.id);document.getElementById('qclinks').innerHTML=['json','md','png'].map(f=>
  '<a href="/kit/report?id='+id+'&fmt='+f+'" download>'+f+'</a>').join(' ');
 document.getElementById('qcslots').innerHTML='<tr><th>slot</th><th>expected</th><th>QC</th><th>found</th></tr>'+
  q.slots.map(r=>'<tr><td>'+r.slot+'</td><td>'+esc(r.expected||'-')+'</td><td class="'+r.status+'">'+r.status+
  '</td><td>'+esc(r.found.map(f=>f.name+' '+f.score).join(', ')||'-')+'</td></tr>').join('');
 if(q.id!==lastQc){lastQc=q.id;const im=document.getElementById('qcimg');
  if(q.method!='ground_truth'){im.src='/kit/report?id='+id+'&fmt=png';im.style.display=''}else im.style.display='none';
  fetch('/kit/history?kit='+encodeURIComponent(q.kit)).then(r=>r.json()).then(h=>{document.getElementById('qchist')
   .textContent=h.history.slice(-8).map(x=>x.time.slice(5,16)+' '+x.verdict+(x.failed_slots.length?' (slots '+
   x.failed_slots.join(',')+')':'')).join(' | ')})}}
const _tick=tick;tick=async function(){await _tick();try{kitTick(await (await fetch('/kit/status')).json())}catch(e){}};
setInterval(tick,700);tick();
fetch('/voice_enabled').then(r=>r.json()).then(j=>{if(j.enabled)document.getElementById('voice').innerHTML=
 '<button id="rec" onclick="rec()">Hold to talk</button>'});
let mr=null;async function rec(){if(mr){mr.stop();return}const s=await navigator.mediaDevices.getUserMedia({audio:true});
 mr=new MediaRecorder(s);const ch=[];mr.ondataavailable=e=>ch.push(e.data);mr.onstop=async()=>{const r=await fetch(
 '/voice',{method:'POST',body:new Blob(ch)});const j=await r.json();msg((j.text||'')+' '+(j.clarification||''));mr=null;
 document.getElementById('rec').textContent='Hold to talk'};mr.start();document.getElementById('rec').textContent='Stop'}
</script></body></html>"""


def make_handler(app, voice=None):
    class H(BaseHTTPRequestHandler):
        def _json(self, obj, code=200):
            data = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                data = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/status":
                self._json(app.status())
            elif path == "/kits":
                k = app.kits
                self._json({} if k is None else {"tray": k.tray_id, "reject_bin": k.reject_bin, "default": k.default,
                                                 "n_slots": k.tray.n_slots,
                                                 "kits": {n: v.as_dict() for n, v in k.kits.items()}})
            elif path == "/kit/status":
                self._json({"kit": app.kit_status()})
            elif path == "/kit/history":
                from urllib.parse import parse_qs

                from desk_sorter.app import qc

                kit = (parse_qs(self.path.partition("?")[2]).get("kit") or [""])[0]
                self._json({"kit": kit, "history": qc.history(kit) if kit else []})
            elif path == "/kit/report":
                from urllib.parse import parse_qs

                from desk_sorter.app import qc

                qs = parse_qs(self.path.partition("?")[2])
                fmt = (qs.get("fmt") or ["json"])[0]
                p = qc.report_path((qs.get("id") or [""])[0], fmt)
                if p is None:
                    return self.send_error(404)
                with open(p, "rb") as f:
                    data = f.read()
                ctype = {"json": "application/json", "md": "text/markdown; charset=utf-8", "png": "image/png"}[fmt]
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", f'inline; filename="{p.rsplit("/", 1)[-1]}"')
                self.end_headers()
                self.wfile.write(data)
            elif path == "/voice_enabled":
                self._json({"enabled": voice is not None})
            elif path == "/snapshot.png":
                try:
                    data = app.world.snapshot_png()
                except Exception:
                    from desk_sorter.app.world import World

                    data = World().snapshot_png()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(n) if n else b""
            path = self.path.split("?")[0]
            try:
                if path == "/estop":       # first: never behind anything else
                    app.estop("web UI")
                    return self._json({"ok": True, "estopped": True})
                if path == "/voice":
                    if voice is None:
                        return self._json({"error": "voice disabled (start with --voice)"}, 400)
                    text = voice.transcribe(raw)
                    return self._json({"text": text, **app.submit(text)})
                body = json.loads(raw or b"{}")
                if path == "/request":
                    return self._json(app.submit(body.get("text", "")))
                if path.startswith("/kit/"):
                    if app.kits is None:
                        return self._json({"error": "no config/kits.yaml loaded"}, 400)
                    c = path[len("/kit/"):]
                    if c not in ("build", "check", "continue", "cancel"):
                        return self.send_error(404)
                    cmd = {"cmd": c}
                    if c in ("build", "check"):
                        kit = app.kits.find(body.get("kit", "")) if body.get("kit") else None
                        if body.get("kit") and kit is None:
                            return self._json({"error": f"unknown kit {body.get('kit')!r}"}, 400)
                        cmd["kit"] = kit
                        if c == "build" and kit is None:
                            cmd["kit"] = app.kits.default
                    elif app.kit_pending is None:
                        return self._json({"error": "no kit question pending"}, 400)
                    return self._json(app.kit_command(cmd))
                if path == "/reset_estop":
                    app.reset_estop()
                    return self._json({"ok": True})
                if path == "/home":
                    return self._json({"ok": app.home()})
                if path == "/clear":
                    app.clear_queue("cleared from UI")
                    return self._json({"ok": True})
                self.send_error(404)
            except Exception as e:   # report, keep serving
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def log_message(self, *a):
            pass

    return H


def serve(app, host="127.0.0.1", port=8790, voice=None, block=True):
    srv = ThreadingHTTPServer((host, port), make_handler(app, voice))
    if block:
        print(f"[desk_sorter] UI on http://{host}:{port}", flush=True)
        srv.serve_forever()
    else:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
