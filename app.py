"""Customer-churn predictor (Flask + NumPy). Deploys on Vercel: no TensorFlow needed.
Weights of DLANN.pkl (10 -> 8 -> 10 -> 1, ReLU/ReLU/Sigmoid) are embedded below."""
from flask import Flask, Response, jsonify, request
import numpy as np

app = Flask(__name__)

# ---- Trained weights extracted from DLANN.pkl ----
W1 = np.array([
    [0.09329733, 0.05577707, 0.2645643, -0.803511, -0.3068228, 0.0323084, -0.04459178, -0.0743739],
    [-0.3811516, -0.8939193, -0.6405686, -0.7893043, 0.2586616, -0.9565096, -0.4577807, -0.041589],
    [-0.7966372, 1.611834, 0.1046014, -0.03081836, -0.04139221, 1.01688, 0.3484476, -0.8808474],
    [0.7790598, -0.6977709, -0.5483721, -0.7277278, 0.03222287, -0.7946298, 0.08339107, 1.046815],
    [0.04647877, 0.2846419, 0.6940001, -0.1340732, -0.5151348, 0.2395618, 0.1219306, 0.2473547],
    [0.07352319, 0.006521306, 0.1756645, -0.3698822, -0.3455709, 0.02111289, -0.5021566, 0.01477954],
    [0.6782418, -0.4842603, 0.1153783, -0.4917128, 0.4873281, -0.1195943, -0.09239301, -0.2285382],
    [-0.03014954, -0.2361866, 0.042981, 0.08238378, 0.429841, -0.6768167, -0.2633065, -0.1111593],
    [-1.379525, 2.652997, 1.579448, 0.7736217, -0.4679931, 1.373686, 0.5437083, -1.908001],
    [-0.3129597, 0.3176972, -0.5542685, 0.02558636, -0.001895189, 0.4282048, -0.07995075, 0.6048358]])
B1 = np.array([0.02247536, -0.04520726, -0.1793192, -0.55604, 0, -0.06950138, 0, 0.03958996])
W2 = np.array([
    [-0.2775747, 0.4344258, 0.03064263, -0.5064383, 0.1238771, -0.3787904, 0.3671392, 0.2777016, -0.445331, -0.5337172],
    [-0.233061, -0.261472, -0.2288714, 0.08189321, 0.1484933, -0.5071232, -0.2594605, 0.0150255, 0.5022536, 0.2897249],
    [-0.4537938, 0.09056728, -0.1995822, 0.1961002, 0.0161007, -0.07727528, -0.04378606, 0.1892595, 0.4200608, -0.4107483],
    [-0.1143483, 0.2264249, -0.3315241, -0.4698916, -0.1177712, 0.07838713, -0.3260486, -0.261156, -0.1989294, 0.3900065],
    [-0.1235297, -0.4424152, -0.1570465, 0.1175401, -0.4261544, -0.355437, 0.5378711, -0.004383385, 0.156056, -0.232361],
    [0.4901374, -0.009553418, -0.4755574, 0.1714564, -0.4647568, 0.1244135, -0.5996757, 0.1235183, 0.08180559, 0.2140367],
    [-0.480054, 0.2065056, -0.5739047, -0.1696015, 0.4080001, -0.513824, -0.05749822, -0.3557765, 0.3054274, -0.449716],
    [-0.1194118, -0.3732667, -0.4587946, -0.3733642, -0.666816, 0.5764298, -0.2909966, 0.2328324, 0.3466437, -0.638206]])
B2 = np.array([-0.02354755, 0.0601555, 0, -0.0466621, -0.1499573, 0.0248849, -0.03168094, 0.0198023, -0.02582147, -0.08487329])
W3 = np.array([
    [-0.2961296],
    [-0.3554426],
    [0.0101338],
    [-0.4888026],
    [-0.132838],
    [0.4303273],
    [-0.673694],
    [0.7164961],
    [-0.5629001],
    [-0.4681998]])
B3 = np.array([0.02327161])

# Feature order the model was trained on (edit here if your training order differs)
FEATURES = ["credit_score", "geography", "gender", "age", "tenure",
            "balance", "num_products", "has_card", "is_active", "salary"]
LIMITS = {"credit_score": (300, 900), "geography": (0, 2), "gender": (0, 1), "age": (18, 100),
          "tenure": (0, 10), "balance": (0, 300000), "num_products": (1, 4),
          "has_card": (0, 1), "is_active": (0, 1), "salary": (0, 300000)}
GRID = {"credit_score": [450, 550, 650, 750, 850], "geography": [0, 1, 2], "gender": [0, 1],
        "age": [25, 32, 38, 45, 55], "tenure": [1, 3, 5, 7, 9], "balance": [0, 50000, 100000, 130000, 160000],
        "num_products": [1, 2, 3], "has_card": [0, 1], "is_active": [0, 1], "salary": [25000, 75000, 125000, 175000]}
GEO, SEX = ["France", "Germany", "Spain"], ["Female", "Male"]
NAMES = {"credit_score": "Credit score", "geography": "Country", "gender": "Gender", "age": "Age",
         "tenure": "Time with the bank", "balance": "Account balance", "num_products": "Number of products",
         "has_card": "Credit card", "is_active": "Activity", "salary": "Estimated salary"}
ADVICE = {"is_active": "Re-engage them with a personal call, reminders or a small loyalty reward.",
          "num_products": "Review their product mix; a bundle or a better-fitting plan can improve loyalty.",
          "age": "Offer a service review and options designed for this life stage.",
          "balance": "Their balance is large, so a relationship manager or better savings rates may help.",
          "geography": "Check local service quality and competitor offers in this country.",
          "credit_score": "Look at their credit journey and offer helpful financial guidance.",
          "tenure": "Make newer customers feel welcome with onboarding help and early check-ins.",
          "salary": "Offer products matched to their income level.",
          "has_card": "Introduce a card with benefits that suit their spending.",
          "gender": "Make sure communication and offers feel personal to them."}


# The model was trained on STANDARDIZED inputs but the scaler was not saved in the pickle.
# These are the StandardScaler mean_/scale_ values of the public Churn_Modelling dataset.
# Replace them with YOUR scaler's values:  print(list(scaler.mean_)), print(list(scaler.scale_))
USE_SCALER = True
MEAN = np.array([650.5288, 0.7463, 0.5457, 38.9218, 5.0128, 76485.889, 1.5302, 0.7055, 0.5151, 100090.24])
STD = np.array([96.6533, 0.8275, 0.4979, 10.4878, 2.8920, 62394.0, 0.5817, 0.4558, 0.4998, 57507.6])


def predict(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if USE_SCALER:
        x = (x - MEAN) / STD
    h = np.maximum(0, x @ W1 + B1)
    h = np.maximum(0, h @ W2 + B2)
    return (1 / (1 + np.exp(-(h @ W3 + B3)))).ravel()


def phrase(k, v):
    if k == "credit_score":
        return "a " + ("poor" if v < 580 else "fair" if v < 670 else "good" if v < 740 else "very good" if v < 800 else "excellent") + f" credit score ({v:.0f})"
    return {"geography": lambda: f"being a customer in {GEO[int(v)]}", "gender": lambda: f"being {SEX[int(v)].lower()}",
            "age": lambda: f"being {v:.0f} years old", "tenure": lambda: f"{v:.0f} year(s) with the bank",
            "balance": lambda: f"a balance of {v:,.0f}", "num_products": lambda: f"using {v:.0f} product(s)",
            "has_card": lambda: "having a credit card" if v else "not having a credit card",
            "is_active": lambda: "being an active member" if v else "being an inactive member",
            "salary": lambda: f"an estimated salary of {v:,.0f}"}[k]()


def explain(vals, p):
    out = []
    for i, k in enumerate(FEATURES):
        rows = np.tile(vals, (len(GRID[k]), 1)); rows[:, i] = GRID[k]
        d = float(p - predict(rows).mean())
        if abs(d) >= 0.005:
            mag = "slightly" if abs(d) < 0.03 else "noticeably" if abs(d) < 0.1 else "strongly"
            out.append({"key": k, "name": NAMES[k], "impact": round(d * 100, 1), "text":
                        f"{phrase(k, vals[i]).capitalize()} {mag} {'raises' if d > 0 else 'lowers'} the chance of leaving."})
    return sorted(out, key=lambda f: -abs(f["impact"]))[:6]


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    vals = []
    for k in FEATURES:
        try:
            v = float(data[k])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Please enter a valid value for '{NAMES[k]}'."), 400
        lo, hi = LIMITS[k]
        if not lo <= v <= hi:
            return jsonify(error=f"{NAMES[k]} must be between {lo:,} and {hi:,}."), 400
        vals.append(v)
    p = float(predict(vals)[0])
    pct = round(p * 100, 1)
    lvl, head = ((("low", "Very likely to stay") if p < .2 else ("low", "Likely to stay")) if p < .4 else
                 ("mid", "Hard to call - could go either way") if p < .6 else
                 ("high", "Likely to leave") if p < .8 else ("high", "Very likely to leave"))
    factors = explain(vals, p)
    risky = [f for f in factors if f["impact"] > 2]
    tips = [ADVICE[f["key"]] for f in risky[:3]] or (
        ["Keep doing what works: regular check-ins and good service keep this customer happy."] if p < .5
        else ["Reach out personally; even a short conversation can improve loyalty."])
    summary = (f"Out of 100 customers with this exact profile, about {round(pct)} are expected to leave the bank "
               f"and {round(100 - pct)} to stay. ")
    summary += ("This customer looks loyal right now." if p < .4 else "This is a borderline case, so it is worth keeping an eye on." if p < .6
                else "This customer shows warning signs and may need attention soon.")
    return jsonify(probability=pct, stay=round(100 - pct, 1), level=lvl, headline=head,
                   summary=summary, factors=factors, tips=tips)


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Churn Insight</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 100 100%27><text y=%2778%27 font-size=%2780%27>🌤️</text></svg>">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#fbf6ef;--s:#fff;--s2:#f6eee4;--tx:#2b2622;--mu:#85796f;--bd:#eadfd1;--ac:#ff8a5b;--ac2:#ffb86b;--ok:#2fc9a2;--wa:#f4b63f;--bad:#f2527a;--sh:0 10px 30px rgba(120,80,40,.09)}
:root[data-t=dark]{--bg:#121516;--s:#1b1f20;--s2:#242829;--tx:#f3eee8;--mu:#9d978f;--bd:#2f3435;--ac:#ff9566;--ac2:#ffc27d;--ok:#46dcb5;--wa:#ffc857;--bad:#ff6b8f;--sh:0 10px 30px rgba(0,0,0,.35)}
*{box-sizing:border-box}body{margin:0;font-family:'Plus Jakarta Sans',system-ui,sans-serif;background:var(--bg);color:var(--tx);transition:background .3s,color .3s;min-height:100vh}
body:before,body:after{content:"";position:fixed;z-index:-1;border-radius:50%;filter:blur(90px);opacity:.35}
body:before{width:380px;height:380px;background:var(--ac2);top:-120px;right:-80px}body:after{width:340px;height:340px;background:var(--ok);bottom:-120px;left:-80px;opacity:.22}
.w{max-width:1120px;margin:auto;padding:22px}header{display:flex;align-items:center;justify-content:space-between;margin-bottom:22px}
.lg{display:flex;gap:12px;align-items:center;font-weight:800;font-size:20px}.lg i{width:40px;height:40px;border-radius:13px;background:linear-gradient(135deg,var(--ac),var(--ac2));display:grid;place-items:center;font-style:normal}
.lg small{display:block;font-weight:500;font-size:12px;color:var(--mu)}
button{font:inherit;cursor:pointer;color:inherit}.ic{border:1px solid var(--bd);background:var(--s);border-radius:12px;padding:10px 14px;box-shadow:var(--sh)}
.g{display:grid;gap:20px;grid-template-columns:1.15fr .85fr}@media(max-width:900px){.g{grid-template-columns:1fr}}
.c{background:var(--s);border:1px solid var(--bd);border-radius:22px;padding:22px;box-shadow:var(--sh)}h2{margin:0 0 4px;font-size:18px}.sub{color:var(--mu);font-size:13px;margin:0 0 16px}
.pr{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}.chip{border:1px dashed var(--bd);background:var(--s2);border-radius:99px;padding:7px 13px;font-size:13px;font-weight:600;transition:.2s}.chip:hover{border-color:var(--ac);transform:translateY(-2px)}
.f{display:grid;grid-template-columns:1fr 1fr;gap:16px 20px}@media(max-width:560px){.f{grid-template-columns:1fr}}.fl{display:flex;flex-direction:column;gap:8px}
label,.lb{font-size:13px;font-weight:600;color:var(--mu);display:flex;justify-content:space-between;align-items:center}
.nr{display:flex;gap:10px;align-items:center}.nr input[type=number]{width:96px;background:var(--s2);border:1px solid var(--bd);color:var(--tx);border-radius:10px;padding:7px 9px;font:inherit;font-weight:600}
input[type=range]{flex:1;appearance:none;height:7px;border-radius:9px;outline:0;background:linear-gradient(90deg,var(--ac) var(--p,50%),var(--s2) var(--p,50%))}
input[type=range]::-webkit-slider-thumb{appearance:none;width:20px;height:20px;border-radius:50%;background:var(--s);border:4px solid var(--ac);cursor:pointer}input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:var(--s);border:4px solid var(--ac)}
.sg{display:flex;background:var(--s2);border-radius:12px;padding:4px;gap:4px}.sg button{flex:1;border:0;background:0;border-radius:9px;padding:8px;font-weight:600;font-size:13px;color:var(--mu)}.sg button.on{background:var(--s);color:var(--tx);box-shadow:0 2px 8px rgba(0,0,0,.1)}
.tg{display:flex;justify-content:space-between;align-items:center;background:var(--s2);border-radius:12px;padding:10px 12px;font-size:13px;font-weight:600}
.sw{width:42px;height:24px;border-radius:99px;background:var(--bd);border:0;position:relative;transition:.2s}.sw:after{content:"";position:absolute;top:3px;left:3px;width:18px;height:18px;border-radius:50%;background:#fff;transition:.2s}.sw.on{background:var(--ok)}.sw.on:after{left:21px}
.ac{display:flex;gap:10px;margin-top:20px;align-items:center;flex-wrap:wrap}.go{flex:1;border:0;border-radius:14px;padding:14px 22px;font-weight:800;font-size:15px;color:#2b1a10;background:linear-gradient(135deg,var(--ac),var(--ac2));box-shadow:0 8px 20px rgba(255,138,91,.35);transition:.2s}.go:hover{transform:translateY(-2px)}
.lv{font-size:13px;font-weight:600;display:flex;gap:8px;align-items:center;color:var(--mu)}
.rs{position:sticky;top:16px;display:flex;flex-direction:column;gap:16px}.ga{position:relative;width:210px;height:210px;margin:6px auto}.ga svg{transform:rotate(-90deg)}.ga circle{fill:none;stroke-width:16;stroke-linecap:round}
.gv{position:absolute;inset:0;display:grid;place-content:center;text-align:center}.gv b{font-size:42px;font-weight:800}.gv span{font-size:12px;color:var(--mu)}
.hd{text-align:center;font-size:20px;font-weight:800;margin:4px 0}.bd{display:inline-block;padding:4px 12px;border-radius:99px;font-size:12px;font-weight:700;color:#2b1a10}
.sm{text-align:center;color:var(--mu);font-size:14px;line-height:1.6;margin:8px 0 0}
.fc{display:flex;flex-direction:column;gap:12px}.fi{font-size:13px;line-height:1.5}.fb{height:7px;border-radius:9px;background:var(--s2);margin-top:6px;position:relative;overflow:hidden}.fb i{position:absolute;top:0;bottom:0;border-radius:9px;transition:width .6s}
.tp{margin:0;padding-left:18px;font-size:13px;line-height:1.7;color:var(--mu)}.hi{display:flex;justify-content:space-between;font-size:13px;padding:8px 0;border-bottom:1px dashed var(--bd)}
.em{text-align:center;color:var(--mu);padding:30px 10px;font-size:14px}.ld{opacity:.5;pointer-events:none}
#tt{position:fixed;bottom:22px;left:50%;transform:translate(-50%,90px);background:var(--tx);color:var(--bg);padding:11px 18px;border-radius:12px;font-size:13px;font-weight:600;transition:.3s;z-index:9}#tt.on{transform:translate(-50%,0)}
footer{text-align:center;color:var(--mu);font-size:12px;margin:26px 0 6px}
</style></head><body><div class="w">
<header><div class="lg"><i>🌤️</i><div>Churn Insight<small>Will this customer stay or leave?</small></div></div><button class="ic" id="th" title="Switch theme">🌙</button></header>
<div class="g"><section class="c"><h2>Customer profile</h2><p class="sub">Enter details or try a preset. Use Live mode to see the answer change as you move a slider.</p>
<div class="pr"><button class="chip" data-p="loyal">😊 Loyal customer</button><button class="chip" data-p="risk">⚠️ At-risk customer</button><button class="chip" data-p="rand">🎲 Random</button><button class="chip" data-p="reset">↺ Reset</button></div>
<div class="f" id="f"></div>
<div class="ac"><button class="go" id="go">✨ Predict</button><div class="lv">Live mode <button class="sw" id="lv" aria-label="Live mode"></button></div></div></section>
<aside class="rs"><div class="c" id="res"><div class="em">🔮<br>Your prediction will appear here.</div></div>
<div class="c"><h2>Recent predictions</h2><div id="hi"><div class="em" style="padding:12px">Nothing yet.</div></div><button class="chip" id="cl" style="margin-top:10px">Clear history</button></div></aside></div>
<footer>Neural network model · a statistical estimate, not a guarantee</footer></div><div id="tt"></div>
<script>
const $=s=>document.querySelector(s),D={credit_score:650,geography:0,gender:1,age:38,tenure:5,balance:60000,num_products:1,has_card:1,is_active:1,salary:100000};
const F=[["credit_score","Credit score","r",300,900,10],["age","Age","r",18,92,1],["tenure","Years with the bank","r",0,10,1],["num_products","Number of products","r",1,4,1],
["balance","Account balance","r",0,250000,1000],["salary","Estimated salary","r",0,200000,1000],["geography","Country","s",["France","Germany","Spain"]],["gender","Gender","s",["Female","Male"]],
["has_card","Has a credit card","t"],["is_active","Active member","t"]];
let S={...D},live=false,timer,H=JSON.parse(localStorage.getItem("h")||"[]");
const P={loyal:{credit_score:780,geography:0,gender:1,age:34,tenure:8,balance:40000,num_products:2,has_card:1,is_active:1,salary:120000},
risk:{credit_score:520,geography:1,gender:0,age:54,tenure:2,balance:140000,num_products:3,has_card:0,is_active:0,salary:60000}};
const T=(t,m)=>{const e=$("#tt");e.textContent=m;e.classList.add("on");clearTimeout(T.i);T.i=setTimeout(()=>e.classList.remove("on"),2600)};
function theme(t){document.documentElement.dataset.t=t;$("#th").textContent=t=="dark"?"☀️":"🌙";localStorage.setItem("t",t)}
theme(localStorage.getItem("t")||(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light"));$("#th").onclick=()=>theme(document.documentElement.dataset.t=="dark"?"light":"dark");
function build(){$("#f").innerHTML=F.map(([k,n,t,a,b,st])=>{let h=`<div class="fl"><div class="lb">${n}${t=="r"?"":""}</div>`;
if(t=="r")h+=`<div class="nr"><input type="range" id="r_${k}" min="${a}" max="${b}" step="${st}"><input type="number" id="n_${k}" min="${a}" max="${b}"></div>`;
if(t=="s")h+=`<div class="sg" id="s_${k}">${a.map((x,i)=>`<button data-v="${i}">${x}</button>`).join("")}</div>`;
if(t=="t")h=`<div class="fl"><div class="tg">${n}<button class="sw" id="w_${k}" aria-label="${n}"></button></div>`;return h+"</div>"}).join("");
F.forEach(([k,,t])=>{if(t=="r"){const r=$("#r_"+k),n=$("#n_"+k);r.oninput=()=>set(k,+r.value);n.onchange=()=>set(k,Math.min(+r.max,Math.max(+r.min,+n.value||0)))}
if(t=="s")$("#s_"+k).onclick=e=>e.target.dataset.v!=null&&set(k,+e.target.dataset.v);if(t=="t")$("#w_"+k).onclick=()=>set(k,S[k]?0:1)});paint()}
function paint(){F.forEach(([k,,t])=>{if(t=="r"){const r=$("#r_"+k);r.value=S[k];$("#n_"+k).value=S[k];r.style.setProperty("--p",(S[k]-r.min)/(r.max-r.min)*100+"%")}
if(t=="s")document.querySelectorAll(`#s_${k} button`).forEach((b,i)=>b.classList.toggle("on",i==S[k]));if(t=="t")$("#w_"+k).classList.toggle("on",!!S[k])})}
function set(k,v){S[k]=v;paint();if(live){clearTimeout(timer);timer=setTimeout(run,250)}}
document.querySelectorAll("[data-p]").forEach(b=>b.onclick=()=>{const p=b.dataset.p;if(p=="reset")S={...D};else if(p=="rand")F.forEach(([k,,t,a,b2,st])=>S[k]=t=="r"?Math.round((a+Math.random()*(b2-a))/st)*st:t=="s"?Math.floor(Math.random()*a.length):Math.round(Math.random()));else S={...P[p]};paint();if(p!="reset")run()});
$("#lv").onclick=e=>{live=!live;e.target.classList.toggle("on",live);if(live)run()};$("#go").onclick=run;
const col=l=>l=="low"?"var(--ok)":l=="mid"?"var(--wa)":"var(--bad)";
async function run(){const g=$("#go");g.textContent="Thinking…";$("#res").classList.add("ld");
try{const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(S)}),d=await r.json();if(!r.ok)throw Error(d.error);show(d);
H.unshift({t:new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"}),p:d.probability,h:d.headline,l:d.level});H=H.slice(0,6);localStorage.setItem("h",JSON.stringify(H));hist()}
catch(e){T(0,"⚠️ "+e.message)}g.textContent="✨ Predict";$("#res").classList.remove("ld")}
function show(d){const C=2*Math.PI*85,c=col(d.level);window.last=d;
$("#res").innerHTML=`<div class="ga"><svg width="210" height="210" viewBox="0 0 210 210"><circle cx="105" cy="105" r="85" stroke="var(--s2)"/><circle id="arc" cx="105" cy="105" r="85" stroke="${c}" stroke-dasharray="${C}" stroke-dashoffset="${C}" style="transition:stroke-dashoffset 1s cubic-bezier(.2,.8,.2,1)"/></svg><div class="gv"><b>${d.probability}%</b><span>chance of leaving</span></div></div>
<div class="hd">${d.headline}</div><div style="text-align:center"><span class="bd" style="background:${c}">${d.level=="low"?"Low":d.level=="mid"?"Medium":"High"} risk</span></div><p class="sm">${d.summary}</p>
<h2 style="margin-top:20px">What is driving this?</h2><div class="fc">${d.factors.map(f=>{const w=Math.min(50,Math.abs(f.impact)*1.2);return `<div class="fi"><b>${f.name}</b> <span style="color:var(--mu)">(${f.impact>0?"+":""}${f.impact} pts)</span><br>${f.text}<div class="fb"><i style="${f.impact>0?"left":"right"}:50%;width:${w}%;background:${f.impact>0?"var(--bad)":"var(--ok)"}"></i></div></div>`}).join("")||"<div class='sub'>No single factor stands out.</div>"}</div>
<h2 style="margin-top:20px">Suggested next steps</h2><ul class="tp">${d.tips.map(t=>`<li>${t}</li>`).join("")}</ul><button class="chip" id="cp" style="margin-top:14px">📋 Copy summary</button>`;
requestAnimationFrame(()=>requestAnimationFrame(()=>$("#arc").style.strokeDashoffset=C*(1-d.probability/100)));
$("#cp").onclick=()=>navigator.clipboard.writeText(`${d.headline} (${d.probability}% chance of leaving). ${d.summary}`).then(()=>T(0,"Copied ✓"))}
function hist(){$("#hi").innerHTML=H.length?H.map(x=>`<div class="hi"><span>${x.t} · ${x.h}</span><b style="color:${col(x.l)}">${x.p}%</b></div>`).join(""):'<div class="em" style="padding:12px">Nothing yet.</div>'}
$("#cl").onclick=()=>{H=[];localStorage.removeItem("h");hist()};
document.addEventListener("keydown",e=>{if(e.key=="Enter"&&e.target.tagName=="INPUT")run()});build();hist();
</script></body></html>"""
