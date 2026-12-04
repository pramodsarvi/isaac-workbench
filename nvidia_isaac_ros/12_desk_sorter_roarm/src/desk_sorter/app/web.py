"""Small web UI (stdlib http.server, no extra deps).

  GET  /                 page: text box, queue, live status, history, E-STOP, camera snapshot
  GET  /status           JSON status
  GET  /snapshot.png     camera image (mock: top-down map; sim: scene camera; camera world: annotated table-camera frame; fixed: placeholder)
  POST /request          {"text": "put the marker in bin 2"}  -> plan / clarification
  POST /estop            latch the e-stop          POST /reset_estop        POST /home       POST /clear
  POST /voice            raw audio body (wav/webm) -> transcribed + submitted; only with --voice (faster-whisper)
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
td{padding:2px 8px}.success{color:#080}.failed,.error,.wrong_object{color:#b00}.not_found,.unverified{color:#a60}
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
