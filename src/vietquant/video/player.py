"""The preview player: one self-contained HTML file that plays a storyboard on its real timeline.

``preview_html`` inlines every SVG frame (as JSON in the page, shown one at a time so element ids
of different frames never collide) and ships vanilla JS and CSS: no network, no framework.  The
player chrome is a product UI, so it follows ``docs/design.md``: the same tokens (light and dark
follow the system), visible labels, sentence case, focus rings, keyboard control.

Keys: Space plays or pauses, the left and right arrows step through scenes, C toggles captions.
``prefers-reduced-motion`` replaces the 180 ms fade between scenes by a cut.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vietquant.video.narration import Cue
from vietquant.video.storyboard import Storyboard

__all__ = ["PreviewFrame", "preview_html", "preview_script"]


@dataclass(frozen=True)
class PreviewFrame:
    """One picture of the timeline: the scene it belongs to, when it shows and its SVG."""

    scene: str
    build: int
    start: float
    duration: float
    svg: str


def _clock(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _safe_json(value: object) -> str:
    """JSON that is safe inside a ``<script>`` element."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def preview_html(
    storyboard: Storyboard,
    frames: Sequence[PreviewFrame],
    cues: Sequence[Cue],
    *,
    alt: Mapping[str, str],
) -> str:
    """The preview page.  ``frames`` must be caption-free; captions are drawn by the player."""
    if not frames:
        raise ValueError("preview_html needs at least one frame")
    width, height = storyboard.size
    starts: dict[str, float] = {}
    cursor = 0.0
    for scene in storyboard.scenes:
        starts[scene.id] = cursor
        cursor += scene.duration
    index = {scene.id: i for i, scene in enumerate(storyboard.scenes)}
    data = {
        "title": storyboard.title,
        "lang": storyboard.lang,
        "duration": storyboard.duration,
        "scenes": [
            {
                "id": s.id,
                "kind": s.kind,
                "start": round(starts[s.id], 3),
                "duration": s.duration,
                "headline": s.headline,
                "narration": s.narration,
                "alt": alt.get(s.id, ""),
            }
            for s in storyboard.scenes
        ],
        "frames": [
            {
                "scene": index[f.scene],
                "build": f.build,
                "start": f.start,
                "duration": f.duration,
                "svg": f.svg,
            }
            for f in frames
        ],
        "cues": [{"start": c.start, "end": c.end, "text": c.text} for c in cues],
    }
    listing = "\n".join(
        f'<li><button type="button" class="scene" data-scene="{i}">'
        f'<span class="tc">{_clock(starts[s.id])}</span>'
        f'<span class="hl">{html.escape(s.headline or s.kind)}</span></button></li>'
        for i, s in enumerate(storyboard.scenes)
    )
    page = _PAGE
    for key, value in (
        ("%%CSS%%", _CSS),
        ("%%JS%%", _JS),
        ("%%LANG%%", html.escape(storyboard.lang)),
        ("%%TITLE%%", html.escape(storyboard.title)),
        ("%%META%%", html.escape(_meta(storyboard))),
        ("%%W%%", str(width)),
        ("%%H%%", str(height)),
        ("%%TOTAL%%", _clock(storyboard.duration)),
        ("%%SCENES%%", listing),
        ("%%DATA%%", _safe_json(data)),
    ):
        page = page.replace(key, value)
    return page


def preview_script() -> str:
    """The player's JavaScript (exposed so tests and ``node --check`` can reach it)."""
    return _JS


def _meta(storyboard: Storyboard) -> str:
    width, height = storyboard.size
    return (
        f"{storyboard.format} {width}×{height}, {_clock(storyboard.duration)}, "
        f"as of {storyboard.as_of.isoformat()}"
    )


_PAGE = """<!doctype html>
<html lang="%%LANG%%">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>%%TITLE%% (preview)</title>
<style>
%%CSS%%
</style>
</head>
<body>
<header class="top">
<h1>%%TITLE%%</h1>
<p class="meta">Preview, %%META%%. Results are statistics, not investment advice.</p>
</header>
<main class="layout">
<section class="player" aria-label="Video preview">
<div class="stage" id="stage" role="img" aria-label="">
<div class="layer on" id="layer-a"></div>
<div class="layer" id="layer-b"></div>
</div>
<p class="captions" id="captions" aria-hidden="true"></p>
<div class="bar">
<button type="button" id="play" class="primary" aria-keyshortcuts="Space">Play</button>
<button type="button" id="prev" aria-keyshortcuts="ArrowLeft">Previous scene</button>
<button type="button" id="next" aria-keyshortcuts="ArrowRight">Next scene</button>
<span class="time" id="time">0:00 / %%TOTAL%%</span>
<button type="button" id="cc" aria-pressed="true" aria-keyshortcuts="C">Captions on</button>
</div>
<div class="scrub">
<label for="seek" class="vh">Position in the video</label>
<input type="range" id="seek" min="0" max="1000" step="1" value="0">
<div class="marks" id="marks" aria-hidden="true"></div>
</div>
<p class="keys">Keys: Space plays or pauses, left and right arrows change scene, C toggles
captions.</p>
<div class="narration">
<h2>Narration</h2>
<p id="narration"></p>
</div>
</section>
<nav class="scenes" aria-label="Scenes">
<h2>Scenes</h2>
<ol>
%%SCENES%%
</ol>
</nav>
</main>
<noscript><p class="meta">The preview needs JavaScript to play the frames.</p></noscript>
<script type="application/json" id="vq-data">%%DATA%%</script>
<script>
%%JS%%
</script>
</body>
</html>
"""

_CSS = """\
:root{color-scheme:light dark;--bg:#f4f8f6;--surface:#fcfdfc;--sunken:#edf1ef;--line:#d9dedb;
--line-strong:#878e8b;--text:#19201d;--text-2:#4a524e;--text-3:#676e6a;--accent:#155aa7;
--accent-hover:#004893;--accent-soft:#e0ecfc;--accent-fg:#ffffff;
--sp-1:4px;--sp-2:8px;--sp-3:12px;--sp-4:16px;--sp-5:24px;--sp-6:32px;--sp-7:48px;
--ease:cubic-bezier(0.23,1,0.32,1);
--sans:-apple-system,BlinkMacSystemFont,"Segoe UI Variable Text","Segoe UI","Noto Sans",Ubuntu,
Cantarell,"Helvetica Neue",Arial,sans-serif;
--mono:ui-monospace,"SF Mono","Cascadia Mono","Segoe UI Mono",Menlo,Consolas,"DejaVu Sans Mono",
monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141715;--surface:#1a1e1c;--sunken:#0f1211;
--line:#2d322f;--line-strong:#676e6a;--text:#e3eae6;--text-2:#b2b9b6;--text-3:#8d9491;
--accent:#73b0ee;--accent-hover:#8cc3fc;--accent-soft:#21374e;--accent-fg:#141715}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:400 14px/1.45 var(--sans);
font-variant-numeric:tabular-nums}
.top{padding:var(--sp-4) var(--sp-5) var(--sp-2)}
h1{margin:0;font-size:20px;line-height:1.25;font-weight:600;text-wrap:balance}
h2{margin:0 0 var(--sp-2);font-size:16px;line-height:1.25;font-weight:600}
.meta{margin:var(--sp-1) 0 0;font-size:12px;color:var(--text-3)}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 280px;gap:var(--sp-5);
padding:var(--sp-3) var(--sp-5) var(--sp-5);align-items:start}
.stage{position:relative;width:min(100%,calc((100vh - 250px) * %%W%% / %%H%%));
min-width:200px;aspect-ratio:%%W%% / %%H%%;margin:0 auto;background:var(--sunken);
border:1px solid var(--line);border-radius:6px;overflow:hidden}
.layer{position:absolute;inset:0;opacity:0;pointer-events:none}
.layer.on{opacity:1}
.layer.fade{transition:opacity 180ms var(--ease)}
.layer svg{display:block;width:100%;height:100%}
.captions{min-height:44px;margin:var(--sp-2) auto 0;max-width:75ch;text-align:center;
font-size:16px;line-height:1.45;color:var(--text);white-space:pre-line}
.bar{display:flex;flex-wrap:wrap;gap:var(--sp-2);align-items:center;margin-top:var(--sp-2)}
button{font:500 14px/1.25 var(--sans);color:var(--text);background:var(--surface);
border:1px solid var(--line-strong);border-radius:4px;padding:var(--sp-2) var(--sp-3);
cursor:pointer;transition:background-color 120ms var(--ease),border-color 120ms var(--ease)}
button:hover{background:var(--sunken)}
button.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-fg);
min-width:72px}
button.primary:hover{background:var(--accent-hover);border-color:var(--accent-hover)}
button[aria-pressed="true"]{background:var(--accent-soft);border-color:var(--accent)}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.time{margin:0 var(--sp-2);color:var(--text-2);min-width:96px;text-align:center}
#cc{margin-left:auto}
.scrub{position:relative;margin-top:var(--sp-3)}
input[type=range]{width:100%;margin:0;accent-color:var(--accent);height:20px}
.marks{position:relative;height:8px;margin:0 8px}
.marks span{position:absolute;top:0;width:1px;height:8px;background:var(--line-strong)}
.keys{margin:var(--sp-2) 0 0;font-size:12px;color:var(--text-3)}
.narration{margin-top:var(--sp-4);padding:var(--sp-3) var(--sp-4);background:var(--surface);
border:1px solid var(--line);border-radius:6px}
.narration p{margin:0;max-width:75ch;color:var(--text-2);text-wrap:pretty}
.scenes{background:var(--surface);border:1px solid var(--line);border-radius:6px;
padding:var(--sp-3);max-height:calc(100vh - 120px);overflow:auto}
.scenes ol{list-style:none;margin:0;padding:0;display:grid;gap:var(--sp-1)}
button.scene{display:grid;grid-template-columns:48px 1fr;gap:var(--sp-2);width:100%;
text-align:left;border-color:transparent;background:transparent;font-weight:400;
padding:var(--sp-2)}
button.scene:hover{background:var(--sunken)}
button.scene[aria-current="true"]{background:var(--accent-soft);border-color:var(--accent)}
.tc{color:var(--text-3);font-size:12px;padding-top:1px}
.hl{color:var(--text)}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);
white-space:nowrap}
@media (max-width:860px){.layout{grid-template-columns:1fr;padding:var(--sp-3)}
.stage{width:min(100%,calc((100vh - 300px) * %%W%% / %%H%%))}
.scenes{max-height:none}.top{padding:var(--sp-3)}}
@media (prefers-reduced-motion:reduce){.layer.fade{transition:none}
button{transition:none}}
"""

_JS = """\
(function(){
"use strict";
var D=JSON.parse(document.getElementById("vq-data").textContent);
var $=function(id){return document.getElementById(id)};
var stage=$("stage"),la=$("layer-a"),lb=$("layer-b"),seek=$("seek"),play=$("play");
var caps=$("captions"),timeEl=$("time"),narr=$("narration"),cc=$("cc");
var reduce=window.matchMedia("(prefers-reduced-motion: reduce)");
var buttons=document.querySelectorAll("button.scene");
var t=0,playing=false,last=0,cur=-1,front=la,back=lb,showCaps=true,curScene=-1,curCue=-2;
var total=D.duration,SCALE=100;
function clock(s){s=Math.floor(s);var m=Math.floor(s/60),x=s%60;
var h=Math.floor(m/60);m=m%60;
return h?h+":"+(m<10?"0":"")+m+":"+(x<10?"0":"")+x:m+":"+(x<10?"0":"")+x}
seek.max=String(Math.round(total*SCALE));
var marks=$("marks");
D.scenes.forEach(function(s,i){if(i===0)return;var m=document.createElement("span");
m.style.left=(100*s.start/total)+"%";marks.appendChild(m)});
function frameAt(x){var lo=0,hi=D.frames.length-1;
while(lo<hi){var mid=(lo+hi+1)>>1;if(D.frames[mid].start<=x)lo=mid;else hi=mid-1}return lo}
function cueAt(x){for(var i=0;i<D.cues.length;i++){var c=D.cues[i];
if(x>=c.start&&x<c.end)return i}return -1}
function setFrame(i,fade){
if(i===cur)return;var f=D.frames[i];cur=i;
if(fade&&!reduce.matches&&D.frames[i].scene!==(D.frames[i-1]||f).scene){
back.innerHTML=f.svg;back.classList.add("fade");front.classList.add("fade");
back.classList.add("on");front.classList.remove("on");
var tmp=front;front=back;back=tmp;
}else{back.classList.remove("fade","on");front.classList.remove("fade");
front.innerHTML=f.svg;front.classList.add("on");}
}
function draw(fade){
if(t<0)t=0;if(t>total)t=total;
var i=frameAt(Math.min(t,total-0.0005));setFrame(i,fade);
var sc=D.frames[i].scene;
if(sc!==curScene){curScene=sc;var s=D.scenes[sc];
stage.setAttribute("aria-label",s.alt||s.headline||s.kind);
narr.textContent=s.narration||"No narration in this scene.";
buttons.forEach(function(b,k){if(k===sc)b.setAttribute("aria-current","true");
else b.removeAttribute("aria-current")});
var cb=buttons[sc];if(cb&&cb.scrollIntoView&&!playing)cb.scrollIntoView({block:"nearest"});}
var c=cueAt(t);
if(c!==curCue){curCue=c;caps.textContent=(c>=0&&showCaps)?D.cues[c].text:"";}
seek.value=String(Math.round(t*SCALE));
timeEl.textContent=clock(t)+" / "+clock(total);
}
function tick(now){
if(!playing)return;var dt=(now-last)/1000;last=now;t+=dt;
if(t>=total){t=total;pause();draw(false);return}
draw(true);requestAnimationFrame(tick)}
function doPlay(){if(t>=total)t=0;playing=true;play.textContent="Pause";
last=performance.now();requestAnimationFrame(tick)}
function pause(){playing=false;play.textContent="Play"}
function toggle(){playing?pause():doPlay()}
function sceneIndex(){return D.frames[frameAt(Math.min(t,total-0.0005))].scene}
function goScene(k){k=Math.max(0,Math.min(D.scenes.length-1,k));t=D.scenes[k].start;
curCue=-2;draw(false)}
function setCaps(on){showCaps=on;cc.setAttribute("aria-pressed",String(on));
cc.textContent=on?"Captions on":"Captions off";curCue=-2;draw(false)}
play.addEventListener("click",toggle);
$("prev").addEventListener("click",function(){
var k=sceneIndex();goScene(t-D.scenes[k].start>1?k:k-1)});
$("next").addEventListener("click",function(){goScene(sceneIndex()+1)});
cc.addEventListener("click",function(){setCaps(!showCaps)});
seek.addEventListener("input",function(){t=Number(seek.value)/SCALE;draw(false)});
buttons.forEach(function(b,k){b.addEventListener("click",function(){goScene(k)})});
document.addEventListener("keydown",function(e){
if(e.metaKey||e.ctrlKey||e.altKey)return;
var tag=e.target&&e.target.tagName;
if(e.key===" "||e.code==="Space"){if(tag==="BUTTON")return;e.preventDefault();toggle();}
else if(e.key==="ArrowRight"&&tag!=="INPUT"){e.preventDefault();goScene(sceneIndex()+1)}
else if(e.key==="ArrowLeft"&&tag!=="INPUT"){e.preventDefault();
var k=sceneIndex();goScene(t-D.scenes[k].start>1?k:k-1)}
else if(e.key==="c"||e.key==="C"){setCaps(!showCaps)}});
draw(false);
})();
"""
