"""Small web UI (stdlib http.server, no extra deps; pattern from 08_lekiwi_mobile_pick/app/web.py).

  GET  /            page: start mission (n drones), LAND ALL, E-STOP, top-down map (shelves, no-fly, pad, scan lines,
                    live drones + trails), drone table, plan, last report, messages
  GET  /status      JSON status        GET /map   JSON map        GET /report.md   last report (markdown)
  GET  /snapshot.png  latest photo
  POST /start {"n": 2}   /plan {"n": 2}   /land_all   /estop   /reset_estop
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .service import _jsonable

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Crazyflie inventory scan</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;max-width:1200px;color:#222}
.big{font-size:22px;font-weight:700;padding:14px 26px;border:0;border-radius:10px;cursor:pointer;color:#fff}
#estop{background:#c00}#estop.latched{background:#600}#land{background:#d70}
.row{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:8px 0;flex:1;min-width:320px}
td,th{padding:2px 8px;text-align:left}.ok{color:#080}.missing{color:#b00}.low,.unexpected,.over,.not_scanned{color:#a60}
canvas{border:1px solid #ccc;background:#fafafa}#msg{min-height:1.3em;font-weight:600}
</style></head><body>
<div class="row"><h2 style="flex:1">Crazyflie inventory scan <small id="backend"></small></h2>
<button id="land" class="big" onclick="post('/land_all')">LAND ALL</button>
<button id="estop" class="big" onclick="post('/estop')">E-STOP</button></div>
<div class="card">Drones <input id="n" type="number" min="1" max="4" value="2" style="width:50px">
<button onclick="plan()">Plan</button> <button onclick="start()">Start mission</button>
<button onclick="post('/reset_estop')">Reset e-stop</button> <span id="msg"></span></div>
<div class="row"><div class="card"><b>Map</b> <small>(brown = shelves, red = no-fly, green = scan lines, dots = drones)</small><br>
<canvas id="map" width="640" height="460"></canvas></div>
<div class="card"><b>Drones</b> <span id="t"></span><table id="drones"></table><b>Plan</b><pre id="plan" style="font-size:11px;white-space:pre-wrap"></pre>
<b>Latest photo</b><br><img id="cam" src="/snapshot.png" width="320"></div></div>
<div class="row"><div class="card"><b>Last report</b> <a href="/report.md">markdown</a><div id="report">-</div></div>
<div class="card"><b>Messages</b><div id="msgs" style="font-size:12px"></div></div></div>
<script>
let MAP=null;const COL=['#06c','#c0c','#0a8','#e60'];
async function post(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
 const j=await r.json();msg(j.error?j.error+(j.violations?': '+j.violations.join('; '):''):'ok');return j}
function msg(t){document.getElementById('msg').textContent=t}
function esc(s){return String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
const N=()=>parseInt(document.getElementById('n').value||'1');
async function plan(){const j=await post('/plan',{n:N()});if(j.plan)document.getElementById('plan').textContent=JSON.stringify(j.plan,null,1)}
async function start(){await post('/start',{n:N()})}
function draw(s){if(!MAP)return;const c=document.getElementById('map'),g=c.getContext('2d');
 const b=MAP.bounds,xs=b.map(p=>p[0]),ys=b.map(p=>p[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
 const k=Math.min((c.width-20)/(x1-x0),(c.height-20)/(y1-y0));const P=(x,y)=>[10+(x-x0)*k,c.height-10-(y-y0)*k];
 const poly=(pts,fill,stroke)=>{g.beginPath();pts.forEach((p,i)=>{const q=P(p[0],p[1]);i?g.lineTo(...q):g.moveTo(...q)});g.closePath();
  if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.strokeStyle=stroke;g.stroke()}};
 g.clearRect(0,0,c.width,c.height);g.lineWidth=3;poly(b,null,'#333');g.lineWidth=1;
 MAP.shelves.forEach(o=>{poly(o.corners,'#c9a27a','#865');const q=P(...o.corners[0]);g.fillStyle='#333';g.font='12px sans-serif';g.fillText('shelf '+o.name,q[0],q[1]+14)});
 MAP.no_fly.forEach(o=>{poly(o.corners,'rgba(220,0,0,.25)','#c00');const q=P(...o.corners[3]);g.fillStyle='#900';g.fillText(o.name,q[0]+2,q[1]+12)});
 g.strokeStyle='#2a2';g.setLineDash([4,3]);MAP.faces.forEach(f=>{g.beginPath();g.moveTo(...P(...f.a));g.lineTo(...P(...f.b));g.stroke()});g.setLineDash([]);
 MAP.pad.forEach(p=>{const q=P(p[0],p[1]);g.strokeStyle='#555';g.strokeRect(q[0]-6,q[1]-6,12,12)});
 (s.trace||[]).forEach((tr,i)=>{g.strokeStyle=COL[i%4];g.globalAlpha=.4;g.beginPath();tr.forEach((p,j)=>{const q=P(p[0],p[1]);j?g.lineTo(...q):g.moveTo(...q)});g.stroke();g.globalAlpha=1});
 (s.drones||[]).forEach((d,i)=>{const q=P(d.pos[0],d.pos[1]);g.fillStyle=COL[i%4];g.beginPath();g.arc(q[0],q[1],6,0,7);g.fill();
  g.strokeStyle=COL[i%4];g.lineWidth=2;g.beginPath();g.moveTo(...q);g.lineTo(q[0]+Math.cos(d.yaw)*16,q[1]-Math.sin(d.yaw)*16);g.stroke();g.lineWidth=1;
  g.fillText('cf'+i+' z='+d.pos[2].toFixed(2),q[0]+8,q[1]-8)})}
function report(r){if(!r)return '-';const c=r.coverage||{};return '<b>'+esc(r.place)+'</b> '+esc(r.time)+' - '+c.bays_scanned+'/'+c.bays_total+' bays'+(r.partial?' <b class="missing">PARTIAL</b>':'')+
 '<table><tr><th>SKU</th><th>exp</th><th>seen</th><th>status</th></tr>'+r.rows.map(x=>'<tr><td>'+esc(x.sku)+'</td><td>'+x.expected+'</td><td>'+x.seen+'</td><td class="'+x.status+'">'+x.status+'</td></tr>').join('')+'</table>'+
 '<b>Bays</b><table>'+(r.bays||[]).filter(b=>b.status!='ok').map(b=>b.rows.filter(x=>x.status!='ok').map(x=>'<tr><td>'+esc(b.bay)+'</td><td>'+esc(x.sku)+'</td><td>'+x.expected+'</td><td>'+(x.seen==null?'-':x.seen)+'</td><td class="'+x.status+'">'+x.status+'</td></tr>').join('')).join('')+'</table>'}
async function tick(){try{const s=await (await fetch('/status')).json();
 document.getElementById('backend').textContent='('+s.backend+(s.running?', RUNNING':'')+(s.aborted?', '+s.aborted:'')+')';
 const e=document.getElementById('estop');e.className='big'+(s.estopped?' latched':'');e.textContent=s.estopped?'E-STOP LATCHED':'E-STOP';
 document.getElementById('t').textContent='t='+s.t+' s, photos '+(s.photos||0)+'/'+(s.photos_planned||0)+', codes '+(s.codes||0)+', min sep '+(s.min_separation==null?'-':s.min_separation+' m');
 document.getElementById('drones').innerHTML='<tr><th>id</th><th>phase</th><th>action</th><th>pos</th><th>batt</th><th>sorties left</th></tr>'+(s.drones||[]).map(d=>'<tr><td>cf'+d.id+'</td><td>'+d.phase+'</td><td>'+esc(d.action)+'</td><td>'+d.pos.join(', ')+'</td><td>'+Math.round(d.battery*100)+'%</td><td>'+d.sorties_left+'</td></tr>').join('');
 if(s.plan&&!document.getElementById('plan').textContent)document.getElementById('plan').textContent=JSON.stringify(s.plan,null,1);
 document.getElementById('report').innerHTML=report(s.last_report);
 document.getElementById('msgs').innerHTML=s.messages.slice().reverse().map(m=>'<div>'+esc(m.text)+'</div>').join('');
 draw(s);document.getElementById('cam').src='/snapshot.png?'+Date.now()}catch(e){}}
fetch('/map').then(r=>r.json()).then(m=>{MAP=m;tick()});setInterval(tick,700);
</script></body></html>"""


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, default=_jsonable).encode()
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
                from .inventory import to_markdown
                r = app.last_report
                return self._send(200, (to_markdown(r) if r else "no report yet\n").encode(), "text/markdown")
            if path == "/snapshot.png":
                import cv2
                import numpy as np
                f = app.runner.last_frame if app.runner else None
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

            def plan():
                m, bad = app.plan(int(body.get("n", 1)))
                return {"plan": m.summary(), "violations": bad}
            routes = {"/start": lambda: app.start(int(body.get("n", 1))), "/plan": plan,
                      "/land_all": lambda: app.land_all("UI button"), "/estop": lambda: app.estop("UI button"),
                      "/reset_estop": app.reset_estop}
            if self.path not in routes:
                return self._send(404, {"error": "not found"})
            try:
                return self._send(200, routes[self.path]())
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *a):
            pass

    return H


def serve(app, host="127.0.0.1", port=8095, background=False):
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    if background:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    srv.serve_forever()
