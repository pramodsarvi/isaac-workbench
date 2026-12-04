"""Small web UI (stdlib http.server, no extra deps). Pattern from 12_desk_sorter_roarm/src/desk_sorter/app/web.py.

  GET  /              page: request box, room map (walls, furniture, places, planned path, robot pose), queue,
                      results, last inventory report, camera, big E-STOP
  GET  /status        JSON status            GET /map        JSON room map          GET /snapshot.png  front camera
  GET  /report.md     last inventory report as markdown
  POST /request       {"text": "bring me the lemon from the kitchen table"} -> plan / clarification
  POST /estop  /reset_estop  /clear  /take_it (hand-over done)  /home_here (re-anchor odometry at home)
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lekiwi_mobile_pick.app.service import jsonable

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>LeKiwi fetch & inventory</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;max-width:1150px;color:#222}
#estop{background:#c00;color:#fff;font-size:28px;font-weight:700;padding:18px 36px;border:0;border-radius:10px;cursor:pointer}
#estop.latched{background:#600}
.row{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:8px 0;flex:1;min-width:300px}
input[type=text]{width:62%;font-size:18px;padding:6px} button{font-size:15px;padding:6px 10px}
td,th{padding:2px 8px;text-align:left}.success,.ok{color:#080}.failed,.error,.missing,.nav_failed,.estopped{color:#b00}
.not_found,.low,.unexpected,.over,.cancelled{color:#a60}#msg{min-height:1.4em;font-weight:600}
canvas{border:1px solid #ccc;background:#fafafa}
</style></head><body>
<div class="row"><h2 style="flex:1">LeKiwi fetch &amp; inventory <small id="backend"></small></h2>
<button id="estop" onclick="post('/estop')">E-STOP</button></div>
<div class="card"><input id="text" type="text" placeholder="bring me the lemon from the kitchen table / check shelf A / go to shelf B"
 onkeydown="if(event.key=='Enter')send()"> <button onclick="send()">Send</button>
 <button onclick="post('/take_it')">Take it (hand-over)</button> <button onclick="post('/reset_estop')">Reset e-stop</button>
 <button onclick="post('/clear')">Clear queue</button> <button onclick="post('/home_here')">Robot is at home</button>
 <div id="msg"></div></div>
<div class="row">
<div class="card"><b>Map</b> <small>(blue = odometry pose, grey = ground truth in mock, green = planned path)</small><br>
<canvas id="map" width="600" height="400"></canvas><div><code id="pose"></code></div></div>
<div class="card"><b>Now</b><div id="current">idle</div><b>Queue</b><ol id="queue"></ol>
<b>Camera</b><br><img id="cam" src="/snapshot.png" width="320"></div></div>
<div class="row"><div class="card"><b>Results</b><table id="hist"></table></div>
<div class="card"><b>Last inventory report</b> <a href="/report.md">markdown</a><div id="report">-</div></div></div>
<div class="card"><b>Messages</b><div id="msgs"></div><small id="log"></small></div>
<script>
let MAP=null;
async function post(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify(b||{})});const j=await r.json();if(j.clarification)msg(j.clarification);else if(j.error)msg(j.error);return j}
function msg(t){document.getElementById('msg').textContent=t}
function esc(s){return String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function send(){const e=document.getElementById('text');const j=await post('/request',{text:e.value});
 if(!j.clarification){msg('queued: '+j.tasks.map(t=>t.kind+' '+(t.object||'')+' @ '+t.place).join(', '));e.value=''}}
function draw(s){if(!MAP)return;const c=document.getElementById('map'),g=c.getContext('2d');
 const b=MAP.bounds,xs=b.map(p=>p[0]),ys=b.map(p=>p[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
 const k=Math.min((c.width-20)/(x1-x0),(c.height-20)/(y1-y0));const P=(x,y)=>[10+(x-x0)*k,c.height-10-(y-y0)*k];
 g.clearRect(0,0,c.width,c.height);g.strokeStyle='#333';g.lineWidth=3;g.beginPath();
 b.forEach((p,i)=>{const q=P(p[0],p[1]);i?g.lineTo(...q):g.moveTo(...q)});g.closePath();g.stroke();
 MAP.boxes.forEach(o=>{const a=P(o.center[0]-o.size[0]/2,o.center[1]+o.size[1]/2);g.fillStyle=o.name=='partition'||o.name=='wall'?'#555':'#c9a27a';
  g.fillRect(a[0],a[1],o.size[0]*k,o.size[1]*k);g.fillStyle='#333';g.font='11px sans-serif';if(o.name!='partition')g.fillText(o.name,a[0],a[1]-2)});
 Object.entries(MAP.places).forEach(([n,p])=>{const q=P(p.pose[0],p.pose[1]);g.fillStyle='#a0a';g.beginPath();g.arc(q[0],q[1],3,0,7);g.fill();g.fillText(n,q[0]+4,q[1]+12)});
 if(s.path&&s.path.length){g.strokeStyle='#2a2';g.lineWidth=2;g.beginPath();s.path.forEach((p,i)=>{const q=P(p[0],p[1]);i?g.lineTo(...q):g.moveTo(...q)});g.stroke()}
 const bot=(pose,col)=>{const q=P(pose[0],pose[1]);g.strokeStyle=col;g.fillStyle=col;g.lineWidth=2;g.beginPath();g.arc(q[0],q[1],MAP.robot_radius*k,0,7);g.stroke();
  g.beginPath();g.moveTo(...q);g.lineTo(q[0]+Math.cos(pose[2])*MAP.robot_radius*k*1.5,q[1]-Math.sin(pose[2])*MAP.robot_radius*k*1.5);g.stroke()};
 if(s.true_pose)bot(s.true_pose,'#999');bot(s.pose,'#06c')}
function report(r){if(!r)return '-';return '<b>'+esc(r.place)+'</b> '+esc(r.time)+'<table><tr><th>SKU</th><th>exp</th><th>seen</th><th>status</th></tr>'+
 r.rows.map(x=>'<tr><td>'+esc(x.sku)+'</td><td>'+x.expected+'</td><td>'+x.seen+'</td><td class="'+x.status+'">'+x.status+'</td></tr>').join('')+'</table>'}
async function tick(){try{const s=await (await fetch('/status')).json();
 document.getElementById('backend').textContent='('+s.backend+', '+s.policy+')';
 const b=document.getElementById('estop');b.className=s.estopped?'latched':'';b.textContent=s.estopped?'E-STOP LATCHED':'E-STOP';
 const c=s.current;document.getElementById('current').textContent=c?(c.phase+': '+c.kind+' '+(c.object||'')+' @ '+c.place):'idle';
 document.getElementById('queue').innerHTML=s.queue.map(t=>'<li>'+esc(t.kind+' '+(t.object||'')+' @ '+t.place)+'</li>').join('');
 document.getElementById('pose').textContent='odom '+s.pose.join(', ')+(s.holding?'  (holding)':'');
 document.getElementById('hist').innerHTML=s.history.map(h=>'<tr><td>'+esc(h.kind)+'</td><td>'+esc(h.object||'')+'</td><td>'+esc(h.place)+
  '</td><td class="'+h.outcome+'">'+h.outcome+'</td><td>'+h.seconds+' s</td><td>'+esc(h.detail)+'</td></tr>').join('');
 document.getElementById('report').innerHTML=report(s.last_report);
 document.getElementById('msgs').innerHTML=s.messages.slice().reverse().map(m=>'<div>'+esc(m.text)+'</div>').join('');
 document.getElementById('log').textContent='log: '+s.log;draw(s);
 document.getElementById('cam').src='/snapshot.png?'+Date.now()}catch(e){}}
fetch('/map').then(r=>r.json()).then(m=>{MAP=m;tick()});setInterval(tick,700);
</script></body></html>"""


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, default=jsonable).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/status":
                return self._send(200, app.status())
            if path == "/map":
                return self._send(200, app.map_json())
            if path == "/report.md":
                from lekiwi_mobile_pick.app.inventory import to_markdown

                r = app.executor.last_report
                return self._send(200, (to_markdown(r) if r else "no report yet\n").encode(), "text/markdown")
            if path == "/snapshot.png":
                import cv2
                import numpy as np

                f = app.executor.last_frame
                if f is None:
                    try:
                        f = app.robot.get_frame("front")
                    except Exception:
                        f = None
                if f is None:
                    f = np.full((240, 320, 3), 200, np.uint8)
                return self._send(200, cv2.imencode(".png", f)[1].tobytes(), "image/png")
            self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except json.JSONDecodeError:
                return self._send(400, {"error": "bad json"})
            routes = {"/request": lambda: app.submit(body.get("text", "")),
                      "/estop": lambda: (app.estop("UI button"), {"ok": True})[1],
                      "/reset_estop": lambda: (app.reset_estop(), {"ok": True})[1],
                      "/clear": lambda: (app.clear_queue("cleared by user"), {"ok": True})[1],
                      "/take_it": lambda: {"ok": app.take_it()},
                      "/home_here": lambda: {"ok": app.i_am_home()}}
            if self.path not in routes:
                return self._send(404, {"error": "not found"})
            try:
                return self._send(200, routes[self.path]())
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *a):
            pass

    return H


def serve(app, host="127.0.0.1", port=8090, background=False):
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    if background:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    srv.serve_forever()
