"""Browser version of the streaming demo (same model, segmentation and prediction code as demo.py).

  python streaming/web_demo.py --run runs/kaggle_weights/runs/mbert_multi --device cpu
  # then open http://localhost:8765

The model is loaded once at start-up. Pressing "Stream" reveals the sentence one word at a
time; for every word the browser asks the server for a prediction on the prefix w1..wt only
(the server never sees later words for that request), exactly like demo.py.
Test sentences are read at run time from the local shared labels (data_root), so this file
contains no dataset text; their true answers are shown next to the model's forecast.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from demo import DUR_BINS, load, load_test_record, predict_prefix, word_pieces
from train import get_device

# paper Table 6, cases 1, 4, 7 (ids only; the text comes from the local test labels)
CASES = [
    {"id": "zh:7899:s2", "label": "Correct switch", "kind": "hit",
     "note": "sentence-final full stop, then English"},
    {"id": "zh:1845:s3", "label": "False alarm", "kind": "fa",
     "note": "fires after the comma; English starts one word later"},
    {"id": "zh:34:s2", "label": "Missed switch", "kind": "miss",
     "note": "no punctuation cue before the switch"},
]

STATE = {}
LOCK = threading.Lock()


def prepared(key, text, gold):
    """Segment once per text; cache words and sub-word pieces."""
    cache = STATE.setdefault("cache", {})
    if key not in cache:
        words, pieces = word_pieces(text, STATE["tok"])
        if gold is not None and words != gold["words"]:
            raise ValueError("segmentation does not match the labelled words")
        cache[key] = (words, pieces, gold)
    return cache[key]


def resolve(body):
    if body.get("id"):
        rid = body["id"]
        if rid not in {c["id"] for c in CASES}:
            raise ValueError("unknown test id")
        gold = load_test_record(STATE["data_root"], rid)
        return prepared("id:" + rid, gold["text"], gold)
    text = (body.get("text") or "").strip()
    if not text:
        raise ValueError("empty text")
    return prepared("text:" + text, text, None)


def api_prepare(body):
    words, _, gold = resolve(body)
    out = {"words": words, "gold": None}
    if gold is not None:
        out["gold"] = [{"sw": gold["sw"][t], "dur": DUR_BINS[gold["dur"][t]] if gold["sw"][t] == 1 else None}
                       for t in range(len(words))]
        out["pair"], out["cs_type"] = gold["pair"], gold["cs_type"]
    return out


def api_step(body):
    words, pieces, gold = resolve(body)
    t = int(body["t"])  # 0-based index of the last visible word
    if not 0 <= t < len(words):
        raise ValueError("t out of range")
    with LOCK:
        t0 = time.perf_counter()
        p, pd = predict_prefix(STATE["model"], STATE["tok"], pieces[:t + 1], STATE["device"])
        ms = (time.perf_counter() - t0) * 1000
    k = max(range(3), key=lambda i: pd[i])
    return {"t": t, "word": words[t], "p": round(p, 4), "pd": [round(v, 4) for v in pd],
            "dur": DUR_BINS[k], "k": k, "ms": round(ms, 1), "last": t == len(words) - 1}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            m = STATE["meta"]
            self.send(200, {"model": m["model_name"], "step": m.get("best_step"), "device": str(STATE["device"]),
                            "threshold": m.get("threshold", 0.5), "cases": CASES})
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            fn = {"/api/prepare": api_prepare, "/api/step": api_step}.get(self.path)
            if fn is None:
                return self.send(404, {"error": "not found"})
            self.send(200, fn(body))
        except (ValueError, KeyError, SystemExit) as e:
            self.send(400, {"error": str(e) or "bad request"})


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Streaming code-switch forecast</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--navy:#1f2d4a;--blue:#2f6fde;--orange:#e8743b;--green:#2e9d5b;--red:#d64545;
      --zh:#eef3fb;--zhb:#9db3d6;--en:#fdf0e8;--enb:#e8a27a;--muted:#6b7a90;--line:#dde3ec}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,"PingFang SC","Helvetica Neue",Arial,sans-serif;color:var(--navy);
     background:linear-gradient(160deg,#f7f9fc 0%,#e9f0fa 100%);min-height:100vh}
.wrap{max-width:1180px;margin:0 auto;padding:28px 36px 40px}
.kicker{color:var(--blue);font-style:italic;font-family:Georgia,"Times New Roman",serif;font-size:17px}
h1{font-family:Georgia,"Times New Roman",serif;font-size:34px;margin:4px 0 6px}
.sub{color:var(--muted);font-size:14px;margin-bottom:22px}
.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
button{font:inherit;border-radius:10px;border:1.5px solid var(--line);background:#fff;color:var(--navy);
       padding:9px 16px;cursor:pointer;font-size:15px}
button:hover{border-color:var(--blue)}
button.case b{display:block;font-size:15px}
button.case span{display:block;font-size:12px;color:var(--muted)}
button.case.hit{border-color:#9fd3b2}button.case.fa{border-color:#f0b48f}button.case.miss{border-color:#eba3a3}
button.active{box-shadow:0 0 0 3px rgba(47,111,222,.25)}
button.go{background:var(--blue);color:#fff;border-color:var(--blue);font-weight:600}
.free{display:flex;gap:10px;margin-bottom:22px}
.free input{flex:1;font:inherit;font-size:17px;padding:10px 14px;border-radius:10px;border:1.5px solid var(--line);background:#fff}
.speed{font-size:13px;color:var(--muted);display:flex;align-items:center;gap:6px}
.card{background:#fff;border-radius:14px;box-shadow:0 2px 14px rgba(31,45,74,.08);padding:22px 22px 18px}
.meta{font-size:13px;color:var(--muted);margin-bottom:14px;min-height:18px}
.words{display:flex;flex-wrap:wrap;gap:4px 8px;min-height:200px;align-items:flex-start}
.w{display:flex;flex-direction:column;align-items:center;width:max-content;min-width:52px;position:relative;padding-bottom:26px;cursor:pointer}
.tags{position:absolute;top:calc(100% - 24px);left:50%;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center}
.w.sel .chip{outline:2.5px solid var(--navy);outline-offset:2px}
.chip{padding:8px 12px;border-radius:8px;border:1.5px solid var(--zhb);background:var(--zh);font-size:19px;white-space:nowrap}
.chip.en{border-color:var(--enb);background:var(--en)}
.chip.hidden{border-style:dashed;border-color:#c9d1dc;background:transparent;color:transparent}
.chip.now{box-shadow:0 0 0 3px rgba(47,111,222,.35)}
.barbox{height:64px;width:22px;background:#f1f4f8;border-radius:5px;margin-top:8px;position:relative;overflow:hidden}
.bar{position:absolute;bottom:0;left:0;right:0;background:#b9c0ca;transition:height .25s}
.bar.on{background:var(--red)}
.thr{position:absolute;left:0;right:0;bottom:50%;border-top:1.5px dashed #8795aa}
.pv{font-size:13px;margin-top:3px;font-variant-numeric:tabular-nums;color:var(--muted)}
.pv.on{color:var(--red);font-weight:700}
.tag{font-size:11px;font-weight:700;margin-top:4px;padding:2px 6px;border-radius:5px;white-space:nowrap}
.tag.correct{background:#e3f4ea;color:var(--green)}.tag.fa{background:#f1e8fb;color:#7b3fb5}
.tag.miss{background:#fbe6e6;color:var(--red)}.tag.truth,.tag.end{background:#eef1f5;color:var(--muted);font-weight:600}
.forecast{margin-top:18px;display:grid;grid-template-columns:1.3fr 1fr 1fr;gap:14px}
.box{border:1.5px solid var(--line);border-radius:12px;padding:14px 16px;background:#fbfcfe}
.box h3{margin:0 0 6px;font-size:13px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.big{font-size:30px;font-weight:700;font-family:Georgia,"Times New Roman",serif}
.big.on{color:var(--red)}.big.off{color:var(--navy)}
.small{font-size:14px;color:var(--muted);margin-top:2px}
.legend{font-size:12px;color:var(--muted);margin-top:14px}
.err{color:var(--red);font-size:14px;margin-top:8px}
</style></head><body><div class="wrap">
<div class="kicker">Live demo · streaming/web_demo.py</div>
<h1>Will the next word switch language?</h1>
<div class="sub" id="sub">loading…</div>
<div class="controls" id="cases"></div>
<div class="free">
  <input id="txt" placeholder="…or type your own code-switched sentence and press Enter">
  <button class="go" id="go">Stream ▶</button>
  <label class="speed">delay <input type="range" id="delay" min="0" max="1.2" step="0.1" value="0.3"><span id="dv">0.3 s</span></label>
</div>
<div class="card">
  <div class="meta" id="meta">Pick a test sentence or type one. Each word is revealed in turn; the model sees only the words up to it.</div>
  <div class="words" id="words"></div>
  <div class="forecast">
    <div class="box"><h3 id="fh">After the latest word</h3><div class="big" id="fp">–</div><div class="small" id="fw">P(next word is in the other language)</div></div>
    <div class="box"><h3>Model says</h3><div class="big" id="fs">–</div><div class="small" id="fd">run length if it switches</div></div>
    <div class="box"><h3>True answer</h3><div class="big" id="ft" style="color:var(--navy)">–</div><div class="small" id="fr">test sentences only</div></div>
  </div>
  <div class="legend" id="legend">Bars: P(switch next); dashed line = threshold 0.5. Grey bar = below threshold, red = above (switch predicted). Blue chips = CJK script, orange = Latin script.</div>
  <div class="err" id="err"></div>
</div></div>
<script>
const $=id=>document.getElementById(id);
let info=null, run=0, current=null, results=[], els=[];
const isLatin=s=>/\p{Script=Latin}/u.test(s)&&!/\p{Script=Han}/u.test(s);
async function post(path,body){const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const j=await r.json(); if(!r.ok) throw new Error(j.error||r.status); return j;}
$("delay").oninput=()=>$("dv").textContent=$("delay").value+" s";
fetch("/api/info").then(r=>r.json()).then(j=>{info=j;
  $("sub").textContent=`${j.model} · causal dual-head (step ${j.step}) · ${j.device.toUpperCase()} · threshold ${j.threshold} · prefix-only predictions`;
  for(const c of j.cases){const b=document.createElement("button");b.className="case "+c.kind;b.id="c_"+c.kind;
    b.innerHTML=`<b>${c.label}</b><span>${c.note}</span>`;b.onclick=()=>start({id:c.id},b);$("cases").appendChild(b);}
});
$("go").onclick=()=>{const t=$("txt").value.trim(); if(t) start({text:t},null);};
$("txt").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();$("go").click();}});
document.addEventListener("keydown",e=>{ if(e.target.tagName==="INPUT")return;
  const m={"1":"c_hit","2":"c_fa","3":"c_miss"}[e.key]; if(m&&$(m)) $(m).click(); });
function resetForecast(){$("fh").textContent="After the latest word";for(const [i,v] of [["fp","–"],["fs","–"],["ft","–"]]) $(i).textContent=v;
  $("fp").className="big";$("fs").className="big";$("fw").textContent="P(next word is in the other language)";
  $("fd").textContent="run length if it switches";$("fr").textContent=current&&current.gold?"":"no labels for typed text";}
function show(t,select=true){
  const r=results[t]; if(!r) return null;
  els.forEach((e,i)=>e.classList.toggle("sel",select&&i===t));
  $("fh").textContent=select?"After the selected word":"After the latest word";
  const gold=current&&current.gold;
  if(r.last){  // no next word: nothing to predict, and the test set has no label here
    $("fp").textContent="—";$("fp").className="big";$("fw").textContent="end of text: no next word to predict";
    $("fs").textContent="end of text";$("fs").className="big";$("fd").textContent="not scored";
    $("ft").textContent="—";$("fr").textContent=gold?"no label at the last word":"no labels for typed text";return null;}
  const on=r.p>=info.threshold;
  $("fw").textContent=`after “${r.word}”: P(next word switches)`;
  $("fp").textContent=r.p.toFixed(3); $("fp").className="big "+(on?"on":"off");
  $("fs").textContent=on?"SWITCH":"no switch";$("fs").className="big "+(on?"on":"off");
  $("fd").textContent=on?`run of ${r.dur}`:"stays in the same language";
  if(!gold){$("ft").textContent="–";$("fr").textContent="no labels for typed text";return null;}
  const g=gold[t]; $("ft").textContent=g.sw?"SWITCH":"no switch";
  let res="",cls="";
  if(g.sw&&on){res=r.dur===g.dur?"correct":"correct · dur ✗";cls="correct";}
  else if(g.sw&&!on){res="MISSED";cls="miss";} else if(!g.sw&&on){res="FALSE ALARM";cls="fa";}
  let note=g.sw?`run of ${g.dur}`+(res?` → ${res}`:""):(res?`→ ${res}`:"model agrees");
  if(res==="FALSE ALARM"){  // say where the real switch is if it comes soon after
    const NUM=["","one","two"];
    for(let j=t+1;j<=Math.min(t+2,gold.length-1);j++) if(gold[j].sw){
      note=`no switch here — real switch ${NUM[j-t]} word${j>t+1?"s":""} later (after ${current.words[j]})`;break;}}
  $("fr").textContent=note;
  return res?{res,cls,g}:null;
}
async function start(src,btn){
  const my=++run; $("err").textContent="";
  document.querySelectorAll("button.case").forEach(b=>b.classList.toggle("active",b===btn));
  let prep; try{prep=await post("/api/prepare",src);}catch(e){$("err").textContent=e.message;return;}
  current={src,gold:prep.gold,words:prep.words}; resetForecast();
  $("meta").textContent=prep.gold?`Test sentence ${src.id} · ${prep.pair} · ${prep.cs_type} · true answers from the labelled test set`
                                  :"Typed sentence · no labels (constructed, not from the test set)";
  const W=$("words"); W.innerHTML="";
  els=prep.words.map((w,i)=>{const d=document.createElement("div");d.className="w";d.onclick=()=>show(i);
    d.innerHTML=`<div class="chip hidden ${isLatin(w)?"en":""}">${w.replace(/</g,"&lt;")}</div>
      <div class="barbox"><div class="thr"></div><div class="bar" style="height:0"></div></div><div class="pv">&nbsp;</div><div class="tags"></div>`;
    W.appendChild(d);return d;});
  const times=[]; results=[];
  for(let t=0;t<prep.words.length;t++){
    if(my!==run) return;
    els.forEach(e=>e.querySelector(".chip").classList.remove("now"));
    const chip=els[t].querySelector(".chip"); chip.classList.remove("hidden"); chip.classList.add("now");
    let r; try{r=await post("/api/step",{...src,t});}catch(e){$("err").textContent=e.message;return;}
    if(my!==run) return;
    times.push(r.ms); results[t]=r;
    const on=r.p>=info.threshold && !r.last;
    const bar=els[t].querySelector(".bar"), pv=els[t].querySelector(".pv");
    if(r.last){ els[t].querySelector(".barbox").style.visibility="hidden"; pv.innerHTML="&nbsp;"; }
    else{ bar.style.height=(r.p*100)+"%"; bar.classList.toggle("on",on); pv.textContent=r.p.toFixed(3); pv.classList.toggle("on",on); }
    const res=show(t,false);
    const tags=els[t].querySelector(".tags");
    if(r.last) tags.innerHTML=`<div class="tag end">end of text</div>`;
    else if(res) tags.innerHTML=`<div class="tag ${res.cls}">${res.res}</div>`;
    const mean=times.reduce((a,b)=>a+b,0)/times.length;
    $("legend").textContent=`Bars: P(switch next); dashed line = threshold ${info.threshold}. Grey bar = below, red = above. Blue chips = CJK script, orange = Latin script. Model time: ${r.ms.toFixed(0)} ms for this word, mean ${mean.toFixed(0)} ms/word. Click a word to see its forecast.`;
    await new Promise(res=>setTimeout(res,parseFloat($("delay").value)*1000));
  }
  els.forEach(e=>e.querySelector(".chip").classList.remove("now"));
}
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder with best.pt and meta.json")
    ap.add_argument("--device", help="cpu / cuda / mps (default: best available)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data_root", default=str(Path(__file__).resolve().parents[1] / "data" / "Shared_Phase1_Common12_v4"),
                    help="shared Phase 1 folder (test labels for the three demo sentences)")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    t0 = time.perf_counter()
    model, tok, meta = load(args.run, device)
    STATE.update(model=model, tok=tok, meta=meta, device=device, data_root=args.data_root)
    _, pieces = word_pieces("warm up the model", tok)
    predict_prefix(model, tok, pieces, device)  # first forward pass is slow; do it before the talk
    print(f"model loaded in {time.perf_counter() - t0:.1f}s on {device}; open http://localhost:{args.port}", file=sys.stderr)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
