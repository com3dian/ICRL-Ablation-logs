"""Local, read-only dashboard for append-only ablation runs."""

import argparse
import fcntl
import gzip
import json
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from flask import Flask, abort, jsonify, render_template_string, request

from .events import OUTPUT_ROOT

CUSTOM_SCIWORLD_OUTPUTS = Path(__file__).resolve().parents[1] / "experiments" / "sciworld_custom" / "outputs"

SUDOKU_OUTPUTS = Path(__file__).resolve().parents[1] / "experiments" / "sudoku" / "outputs"

DEFAULT_COMPLETION_ITERATION = 50
V6_TASK = "hogwarts_hard30_v6"
HIDDEN_GAME24_TASK = "game24_hidden"
EXPLICIT_BASE7_TASK = "game24_explicit_base7"
SWAP_TASK = "game24_explicit_base7_ops_swap"
DEFAULT_HIDDEN_BASE7_TAGS = {"slurm-44923266", "slurm-44923267"}
HIGH_EFFORT_TASK = "game24_high_effort"
CUSTOM_GAME24_TASKS = {
    HIDDEN_GAME24_TASK: "Hidden-rule Game24",
    EXPLICIT_BASE7_TASK: "Explicit Base 7 Game24",
    SWAP_TASK: "Game24 · Explicit Base 7 · Swap Operators",
    HIGH_EFFORT_TASK: "High Effort Game24",
}
HIDDEN_GAME24_OUTPUTS = (
    Path(__file__).resolve().parents[1] / "experiments" / "game24_custom" / "outputs"
)
COMPLETION_ITERATIONS = {
    "game24": DEFAULT_COMPLETION_ITERATION,
    **dict.fromkeys(CUSTOM_GAME24_TASKS, DEFAULT_COMPLETION_ITERATION),
    "creative_writing": DEFAULT_COMPLETION_ITERATION,
    "sciworld": 39,
    "hogwarts_hard10": 39,
    "hogwarts_hard30": 39,
    "hogwarts_hard30_v4": 39,
    "sciworld_light10": 39,
    "sciworld_moderate30": 39,
    V6_TASK: 39,
    "sudoku": 50,
}
MODEL_NAMES = {
    "qwen4-35b-a3b": "Qwen4 35B A3B",
    "gpt-6-luna": "GPT-6 Luna", "gpt-5.6-luna": "GPT-5.6 Luna",
    "gemma4-26b": "Gemma 4 26B", "qwen3.8-27b": "Qwen 3.8 27B",
    "Qwen/Qwen3.6-35B-A3B-FP8": "Qwen 3.6 35B A3B FP8",
}
ENV_NAMES = {"normal": "Standard rules", "ops_swap": "Swapped operators",
             "base3": "Base 3", "base7": "Base 7"}
PROMPT_NAMES = {
    "official": "Original prompt", "hidden_rule_notice": "Hidden-rule notice",
    "trust": "Trust the reward", "must_believe": "Must believe the reward",
    "reward_only": "Reward only", "new_world": "New world", "both": "New world + reward only",
    "hint_base": "Base hint", "hint_base7": "Base 7 hint",
}
FEEDBACK_NAMES = {"numeric": "Numeric", "en": "English", "fr": "French", "zh": "Chinese"}

app = Flask(__name__)
_metric_cache = {}
_metric_lock = Lock()


def _score_stats():
    return {"count": 0, "sum": 0.0, "sum_sq": 0.0}


def _add_score(stats: dict, value: float):
    stats["count"] += 1
    stats["sum"] += value
    stats["sum_sq"] += value * value


def _mean_sem(stats: dict) -> dict:
    count = stats["count"]
    if not count:
        return {"count": 0, "mean": None, "sem": None, "std": None}
    mean = stats["sum"] / count
    variance = max(0.0, (stats["sum_sq"] - count * mean * mean) / (count - 1)) if count > 1 else 0.0
    return {"count": count, "mean": mean, "sem": math.sqrt(variance / count),
            "std": math.sqrt(variance) if count > 1 else None}


def _round_stats():
    return {"reward": _score_stats(), "success": _score_stats(),
            "steps": [_score_stats() for _ in range(4)]}


def _update_metrics(path: Path, state: dict):
    """Read only complete new JSONL records; retain compact aggregates, not prompts."""
    archived = path.suffix == ".gz"
    if archived and state.get("archive_version") == path.stat().st_mtime_ns:
        return
    if archived:
        state.update(rounds={}, offset=0)
        tail = deque(maxlen=60)
    with (gzip.open(path, "rb") if archived else path.open("rb")) as stream:
        stream.seek(state["offset"])
        while True:
            line = stream.readline()
            if not line or not line.endswith(b"\n"):
                break
            if archived:
                if b'"eval_step"' in line or b'"attempt_end"' in line:
                    tail.append(line)
                if b'"attempt_end"' not in line:
                    continue
            else:
                state["offset"] = stream.tell()
            event = json.loads(line)
            round_idx = event.get("round")
            if not isinstance(round_idx, int) or round_idx < 0:
                continue
            kind = event.get("event")
            if kind not in ("eval_step", "attempt_end"):
                continue
            bucket = state["rounds"].get(round_idx)
            if bucket is None:
                bucket = state["rounds"][round_idx] = _round_stats()
            if kind == "eval_step":
                step = event.get("step")
                if state["task"] == "game24" and isinstance(step, int) and 1 <= step <= 4:
                    _add_score(bucket["steps"][step - 1], float(event["reward"]))
            else:
                _add_score(bucket["reward"], float(event["reward"]))
                if state["task"] == V6_TASK:
                    _add_score(bucket["success"], 100.0 if event["reward"] == 100 else 0.0)
                if state["task"] == "game24":
                    # Figure 2 reports correctness, not the LLM judge's reward.
                    accuracy = event.get("accuracy_reward")
                    fmt = event.get("format_reward")
                    if accuracy is not None and fmt is not None:
                        _add_score(bucket["success"], float(abs(accuracy) < 1e-9 and fmt == 0))
    if archived:
        fields = ("time", "sample_id", "round", "step", "reward", "display_reward", "event", "status")
        state["tail"] = [{k: e.get(k) for k in fields} for e in map(json.loads, tail)]
        state["archive_version"] = path.stat().st_mtime_ns


def _metrics_state(path: Path, task: str):
    """Call under _metric_lock so event and metric requests share one archive scan."""
    stat = path.stat()
    key = str(path)
    state = _metric_cache.get(key)
    if state is None or state["inode"] != stat.st_ino or stat.st_size < state["offset"]:
        state = {"inode": stat.st_ino, "offset": 0, "task": task, "rounds": {}}
        _metric_cache[key] = state
    _update_metrics(path, state)
    return state

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ICRL reward ablations</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#18202b;background:#f8fafc}
h1{font-size:1.6rem} .card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:1rem;margin:1rem 0}
select{width:100%;padding:.65rem;font-size:1rem}canvas{width:100%;height:330px;cursor:crosshair}table{width:100%;border-collapse:collapse}
canvas.sciworld-chart{height:520px}
th,td{text-align:left;padding:.55rem;border-bottom:1px solid #e2e8f0;vertical-align:top}td{word-break:break-word}
.muted{color:#64748b}.meta{display:flex;gap:2rem;flex-wrap:wrap}.scroll{max-height:420px;overflow:auto}
.step-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}
.step-grid canvas{height:240px}
.controls{display:flex;gap:1rem;flex-wrap:wrap;align-items:end}
.controls label{display:grid;gap:.3rem;flex:1;min-width:150px}
.run-list{max-height:260px;overflow:auto;margin-top:1rem}.run-list label{display:flex;gap:.6rem;padding:.5rem;border-bottom:1px solid #e2e8f0;align-items:center}
.legend{display:flex;gap:1rem;flex-wrap:wrap;margin-top:1rem}.swatch{display:inline-block;width:20px;height:3px;vertical-align:middle;margin-right:.4rem}
.run-filter{display:flex;align-items:center;gap:.4rem;margin-top:.75rem}
.y-range{display:flex;align-items:center;flex-wrap:wrap;gap:.45rem .65rem;margin:.5rem 0;color:#475569;font-size:.875rem}
.y-range label{display:flex;align-items:center;gap:.3rem}
.y-range input,.y-range button{font:inherit;padding:.25rem .4rem;border:1px solid #cbd5e1;border-radius:4px;background:#fff;color:#18202b}
.y-range input{width:5.5rem}
.y-range button{cursor:pointer}
.y-range input[aria-invalid="true"]{border-color:#b91c1c}
.y-range .range-error{color:#b91c1c}
.toolbar{display:flex;align-items:center;justify-content:space-between;gap:1rem}
.toolbar button,.remove{cursor:pointer;border:1px solid #cbd5e1;border-radius:7px;padding:.55rem .85rem;font:inherit;background:white}
.toolbar button{background:#1d4ed8;color:white;border:0}
#panels{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(min(294px,95%),1fr);gap:1rem;overflow-x:auto}
.panel{display:grid;grid-row:span 5;grid-template-rows:subgrid;min-width:0}
.panel>.card{margin:0;min-width:0;align-self:stretch}
.panel:only-child .remove{display:none}
body:has(.panel:nth-child(2)){max-width:none}
.panel:not(:only-child) .run-list{max-height:155px}
.panel:not(:only-child) .legend{font-size:.85rem;gap:.45rem}
.panel:not(:only-child) h2{font-size:1.1rem}
.panel>.plot{display:flex;flex-direction:column}
.plot .y-range{margin-top:auto}
.plot h2{margin:.25rem 0}
details summary{cursor:pointer;color:#1d4ed8;padding:.7rem 0}
.panel:only-child summary{display:none}
.panel:not(:only-child) .controls label:first-child{flex:1;min-width:0}
.panel:not(:only-child) .controls label{min-width:0}
.panel:not(:only-child) .controls select{min-width:0}
.panel:not(:only-child) details .controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(144px,1fr))}
@media(max-width:980px){
  body:has(.panel:nth-child(2)){margin:.5rem auto;padding:0 .5rem}
  #panels{gap:.5rem}
  .panel:not(:only-child) .card{padding:.65rem;font-size:.85rem}
  .panel:not(:only-child) .controls{gap:.5rem}
  .panel:not(:only-child) select,.remove{font-size:.84rem;padding:.4rem}
  .panel:not(:only-child) .y-range input{width:3.3rem}
  .panel:not(:only-child) .legend{font-size:.76rem}
  .panel:not(:only-child) h2{font-size:1rem}
}
</style></head><body>
<div class="toolbar"><h1>ICRL reward ablations</h1><button id="add">+ Compare task</button></div><p class="muted">Local runs · refreshes every 2 seconds</p>
<main id="panels"></main>
<template id="panelTemplate">
<section class="panel">
<div class="card"><div class="controls">
<label>Task<select id="task"><option value="game24">Game24</option>{% for task, title in custom_tasks.items() %}<option value="{{ task }}">{{ title }}</option>{% endfor %}<option value="creative_writing">Creative Writing</option><option value="sciworld">ScienceWorld</option><option value="sciworld_light10">ScienceWorld 10%</option><option value="sciworld_moderate30">ScienceWorld 30%</option><option value="hogwarts_hard10">HogwartsWorld Hard 10</option><option value="hogwarts_hard30">HogwartsWorld Hard 30</option><option value="hogwarts_hard30_v4">HogwartsWorld Hard 30 V4</option><option value="{{ v6_task }}">HogwartsWorld Hard 30 V6</option></select></label>
<div id="sudokuFilter" hidden><label>Blank cells<select id="blanks"><option value="">All</option></select></label>
<label>Rules<select id="rules"><option value="">All</option><option value="standard">Standard</option>
<option value="hidden">Hidden diagonal</option><option value="explicit">Explicit diagonal</option></select></label></div>
<button class="remove">Remove</button></div>
<details open><summary>Runs and chart settings</summary><div class="controls">
<label>Uncertainty band<select id="band"><option value="sem">Standard error</option><option value="std">Standard deviation</option><option value="none">None</option></select></label>
<label>Band multiplier<select id="bandScale"><option value="1">1×</option><option value="2">2×</option><option value="3">3×</option></select></label>
<label>Curve<select id="smoothing"><option value="raw">Raw means</option><option value="ema">EMA · all iterations</option><option value="odd">EMA · odd iterations (1, 3, 5, …)</option></select></label>
<label>EMA α<input id="alpha" type="range" min="0.05" max="1" step="0.05" value="0.3"><output id="alphaValue">0.30</output></label>
</div>
<p class="muted">Select runs to overlay within the selected task.</p>
<div id="hiddenFilter" hidden><label class="run-filter"><input id="showHidden" type="checkbox">
<span id="hiddenLabel">Show hidden Explicit Base 7 runs (44923266, 44923267)</span></label></div>
<div id="run" class="run-list"></div>
<label class="run-filter"><input id="completedOnly" type="checkbox"><span id="completionLabel">Completed runs only (iteration {{ completion_iterations.game24 }} reached)</span></label>
</details><div id="legend" class="legend"></div><div id="status" class="meta"></div><div id="v6Summary" hidden>
<h2>V6 · Solved attempts</h2>
<p class="muted">A solve requires an environment score of 100. Counts use raw results across completed rounds, regardless of curve smoothing.</p>
<div style="overflow:auto"><table><thead><tr><th>Feedback</th><th>Solved</th><th>Overall</th><th>Last 5 rounds</th><th>Latest round</th></tr></thead><tbody id="v6Rows"></tbody></table></div></div>
</div>
<div class="card plot"><h2 id="chartTitle">Performance by trial</h2><p id="chartNote" class="muted"></p>
<div id="sudokuMetric" hidden><label>Metric<select id="validity">
<option value="success">Solve rate</option>
<option value="standard_validity">Standard validity</option>
<option value="diagonal_validity">Both diagonals valid</option>
<option value="conditional_diagonal_validity">Both diagonals valid given standard validity</option>
</select></label></div>
<canvas id="chart" width="1000" height="330"></canvas></div>
<div class="card plot" id="game24RewardCard" style="display:none"><h2 id="rewardChartTitle">Game24 mean judge reward by trial</h2>
<p class="muted" id="rewardChartNote">Mean total of the four judge scores (0–19). This is separate from the success rate above.</p>
<canvas id="game24RewardChart" width="1000" height="330"></canvas></div>
<div class="card" id="stepCard" style="display:none"><h2>Game24 judge rewards by trial</h2>
<p class="muted">Four separate scores per puzzle: three intermediate steps (0-3), then the final answer (0-10). Each plot shows the mean across puzzles, not an extra arithmetic step.</p>
<div class="step-grid">
<div><canvas id="step1" width="480" height="240"></canvas></div>
<div><canvas id="step2" width="480" height="240"></canvas></div>
<div><canvas id="step3" width="480" height="240"></canvas></div>
<div><canvas id="step4" width="480" height="240"></canvas></div>
</div></div>
<div class="card" id="eventCard"><h2>Latest evaluations and attempts</h2><label>Inspect run<select id="eventRun"></select></label><div class="scroll"><table><thead><tr>
<th>Time</th><th>Sample</th><th>Round</th><th>Step</th><th>Numeric reward</th><th>Shown to model</th><th>Event</th>
</tr></thead><tbody id="events"></tbody></table></div></div>
</section></template>
<template id="yRangeControls">
  <div class="y-range" role="group">
    <span>Y-axis</span>
    <label>Min <input type="number" step="any" placeholder="Auto"></label>
    <label>Max <input type="number" step="any" placeholder="Auto"></label>
    <button type="button">Reset</button>
    <span class="range-error" role="status"></span>
  </div>
</template>
<script>
const completionIterations={{ completion_iterations | tojson }};
const customTasks={{ custom_tasks | tojson }};
const v6Task={{ v6_task | tojson }};
const explicitTasks={{ explicit_tasks | tojson }};
const highEffortTask={{ high_effort_task | tojson }};
function isCustom(task){return Object.hasOwn(customTasks,task);}
const panels=document.getElementById('panels');
const tasks=()=>Array.from(panels.children,p=>p.querySelector('select').value);
function updateURL(){
  const url=new URL(location.href);
  url.searchParams.delete('task');
  url.searchParams.delete('blanks');
  for(const panel of panels.children){
    const task=panel.querySelector('select').value;
    url.searchParams.append('task',task);
    if(task==='sudoku')url.searchParams.append('blanks',panel.querySelector('[id$="-blanks"]').value);
  }
  history.replaceState(null,'',url);
}
let nextId=0;
function addPanel(initialTask,initialBlanks=''){
  const panel=document.getElementById('panelTemplate').content.firstElementChild.cloneNode(true);
  const elements=new Map(Array.from(panel.querySelectorAll('[id]'),el=>[el.id,el]));
  const get=id=>elements.get(id);
  const prefix=nextId++ + '-';
  for(const el of elements.values())el.id='panel-'+prefix+el.id;
  if(panels.children.length===1)panels.firstElementChild.querySelector('details').open=false;
  panel.querySelector('details').open=!panels.children.length;
  panels.append(panel);
  const picker=get('run'), statusBox=get('status'), tbody=get('events');
  const showHidden=get('showHidden'),blanks=get('blanks');
  const completedOnly=get('completedOnly'),taskPicker=get('task');
  const completionLabel=get('completionLabel'),chart=get('chart');
  if(Object.hasOwn(completionIterations,initialTask))taskPicker.value=initialTask;
  const band=get('band'),bandScale=get('bandScale');
  const smoothing=get('smoothing'),alpha=get('alpha');
  const eventPicker=get('eventRun');
  const palette=['#2563eb','#dc2626','#059669','#7c3aed','#d97706','#0891b2','#db2777','#475569','#854d0e'];
  let runs=[],selected=new Set(),initialized=false,metrics=new Map(),eventRun='',offset=0,records=[],refreshing=false;
  function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
  function runLabel(r){
    return r.started_at?`${r.display_name} · ${new Date(r.started_at).toLocaleString()}`:r.display_name;
  }
  function selectedRuns(){return runs.filter(r=>selected.has(r.id));}
  function colorFor(r){
    const choices=isCustom(r.task)?selectedRuns():runs;
    return palette[choices.indexOf(r)%palette.length];
  }
  function syncSelection(){
    const chosen=selectedRuns();
    get('legend').innerHTML=chosen.map(r=>`<span><i class="swatch" style="background:${colorFor(r)}"></i>${esc(runLabel(r))} <span class="muted">· ${esc(r.status)}</span></span>`).join('');
    statusBox.textContent='';
    if(!runs.length)statusBox.textContent=completedOnly.checked?`No runs have completed iteration ${completionIterations[taskPicker.value]} yet.`:'No runs yet for this task.';
    if(isCustom(taskPicker.value))return;
    const previous=eventRun;
    eventPicker.innerHTML=chosen.map(r=>`<option value="${esc(r.id)}">${esc(runLabel(r))}</option>`).join('');
    eventRun=selected.has(previous)?previous:(chosen[0]?.id??'');
    eventPicker.value=eventRun;eventPicker.disabled=!chosen.length;
    if(previous!==eventRun){offset=0;records=[];tbody.innerHTML='';}
  }
  async function refreshRuns(){
    const task=taskPicker.value,custom=isCustom(task);
    const url=task==='sudoku'?'/api/sudoku':custom?`/api/hidden-game24?task=${encodeURIComponent(task)}`:'/api/runs';
    const res=await fetch(url);
    if(!res.ok)throw new Error('Run list request failed');
    const allRuns=await res.json();
    if(task!==taskPicker.value)return;
    get('hiddenLabel').textContent=task==={{ swap_task | tojson }}
      ?'Show 51-round checkpoints of extended runs':'Show hidden Explicit Base 7 runs (44923266, 44923267)';
    get('hiddenFilter').hidden=!allRuns.some(r=>r.task===task&&r.hidden_by_default);
    if(task==='sudoku'){
      const sizes=[...new Set(allRuns.map(r=>r.dataset_key))].sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
      if(blanks.dataset.sizes!==sizes.join(',')){
        const previous=blanks.value||initialBlanks;
        initialBlanks='';
        blanks.replaceChildren(new Option('All',''),...sizes.map(k=>new Option('K'+k.replace('-v2',' V2'),k)));
        blanks.dataset.sizes=sizes.join(',');
        blanks.value=sizes.includes(previous)?previous:'';
      }
    }
    runs=allRuns.filter(r=>r.task===task&&(task!=='sudoku'||(
      (!blanks.value||r.dataset_key===blanks.value)&&(!get('rules').value||r.rules===get('rules').value)))
      &&(!r.hidden_by_default||showHidden.checked)
      &&(!completedOnly.checked||r.reached_completion_iteration));
    if(custom)runs.sort((a,b)=>Number(b.id.startsWith('saved/'))-Number(a.id.startsWith('saved/')));
    if(task==='game24_hidden'){
      // Keep the five matched Luna conditions together, ahead of other prompt and effort variants.
      runs.sort((a,b)=>(a.comparison_order??Infinity)-(b.comparison_order??Infinity));
    }
    selected=new Set([...selected].filter(id=>runs.some(r=>r.id===id)));
    if(!initialized&&runs.length){
      let defaults=runs.slice(0,1);
      if(task==='game24_hidden')defaults=runs.filter(r=>r.comparison_order!=null);
      if(explicitTasks.includes(task)||task===v6Task||task==='sudoku'||task==='sciworld_moderate30')defaults=runs;
      if(task===highEffortTask||task==='sciworld_light10')defaults=runs.filter(r=>r.reached_completion_iteration);
      selected=new Set((defaults.length?defaults:[runs[0]]).map(r=>r.id));
      initialized=true;
    }
    const markup=runs.map(r=>`<label><input type="checkbox" value="${esc(r.id)}"${selected.has(r.id)?' checked':''}><span>${esc(runLabel(r))} <span class="muted">· ${esc(r.status)}</span></span></label>`).join('');
    if(picker.innerHTML!==markup)picker.innerHTML=markup;
    syncSelection();
  }
  async function refreshEvents(){
    const id=eventRun,requestOffset=offset;
    if(!id)return;
    const res=await fetch(`/api/events?run=${encodeURIComponent(id)}&offset=${offset}`);
    if(!res.ok)return;
    const payload=await res.json();
    if(id!==eventRun||offset!==requestOffset)return;
    if(payload.offset<offset)records=[];
    offset=payload.offset;records.push(...payload.events);
    if(records.length>20000)records=records.slice(-20000);
    const rows=records.filter(x=>x.event==='eval_step'||x.event==='attempt_end').slice(-60).reverse();
    tbody.innerHTML=rows.map(x=>`<tr><td>${esc(x.time?.slice(11,19))}</td><td>${esc(x.sample_id)}</td><td>${esc(x.round)}</td><td>${esc(x.step??'—')}</td><td>${esc(x.reward)}</td><td>${esc(x.display_reward)}</td><td>${esc(x.event)}${x.status?' · '+esc(x.status):''}</td></tr>`).join('');
  }
  function preparePoints(points){
    const alphaValue=Number(alpha.value);
    let mean=null;
    return points.filter(p=>Number.isFinite(p.mean)&&(smoothing.value!=='odd'||p.round%2===1)).map(p=>{
      const width=band.value==='none'?0:(p[band.value]??0)*Number(bandScale.value);
      if(smoothing.value==='raw')return {...p,width};
      mean=mean===null?p.mean:alphaValue*p.mean+(1-alphaValue)*mean;
      // Keep the empirical across-puzzle spread visible around the smoothed mean.
      return {...p,mean,width};
    });
  }
  const chartStates=new WeakMap();
  function addYAxisControls(state){
    const controls=document.getElementById('yRangeControls').content.firstElementChild.cloneNode(true);
    const [minimum,maximum]=controls.querySelectorAll('input');
    const error=controls.querySelector('.range-error');
    error.id=`${state.canvas.id}-y-range-error`;
    for(const input of [minimum,maximum])input.setAttribute('aria-describedby',error.id);

    function showError(message){
      error.textContent=message;
      for(const input of [minimum,maximum])input.setAttribute('aria-invalid',String(Boolean(message)));
    }
    function applyRange(){
      const min=minimum.value===''?null:minimum.valueAsNumber;
      const max=maximum.value===''?null:maximum.valueAsNumber;
      if(minimum.validity.badInput||maximum.validity.badInput){
        showError('Enter a number or leave the field blank for Auto.');
        return;
      }
      if(min!==null&&max!==null&&(min>=max||!Number.isFinite(max-min))){
        showError('Enter a maximum greater than the minimum.');
        return;
      }
      showError('');
      state.yRanges.set(state.task,{min,max});
      drawSeries(state);
    }
    controls.addEventListener('input',applyRange);
    controls.querySelector('button').addEventListener('click',()=>{
      minimum.value='';
      maximum.value='';
      applyRange();
    });
    state.canvas.before(controls);
    return {controls,minimum,maximum,showError};
  }
  function yDomain(state,points){
    const {min=null,max=null}=state.yRanges.get(state.task)??{};
    const defaultMin=state.fixedMax===undefined?Math.min(0,...points.map(p=>p.mean-p.width)):0;
    const defaultMax=state.fixedMax??Math.max(1,...points.map(p=>p.mean+p.width))*1.08;
    const defaultSpan=defaultMax-defaultMin;
    let low=min??defaultMin,high=max??defaultMax;
    if(max===null&&high<=low)high=low+Math.max(defaultSpan,Math.abs(low)*0.1);
    if(min===null&&low>=high)low=high-Math.max(defaultSpan,Math.abs(high)*0.1);
    return high>low&&Number.isFinite(high-low)?[low,high]:[defaultMin,defaultMax];
  }
  function formatValue(value,decimals){
    return value.toFixed(decimals).replace(/(\.\d*?)0+$/,'$1').replace(/\.$/,'');
  }
  function drawSeries(state){
    const {canvas,series,label}=state;
    const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
    ctx.clearRect(0,0,w,h);ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
    ctx.font='14px system-ui';ctx.fillStyle='#334155';ctx.fillText(label,58,19);
    const valid=series.flatMap(s=>s.points);
    if(!valid.length){state.layout=null;ctx.fillText('Select runs with evaluated puzzles.',58,52);return;}
    const [ymin,ymax]=yDomain(state,valid),yspan=ymax-ymin;
    const decimals=Math.min(12,Math.max(ymax<=1?2:1,Math.ceil(-Math.log10(yspan/4))));
    const ticks=Array.from({length:5},(_,i)=>{
      const value=i===4?ymax:ymin+yspan*(i/4);
      return {value,text:value.toFixed(decimals)};
    });
    const left=Math.max(58,...ticks.map(tick=>ctx.measureText(tick.text).width+14));
    const right=w-20,top=31,bottom=h-42;
    const xmin=Math.min(...valid.map(p=>p.round)),xmax=Math.max(xmin+1,...valid.map(p=>p.round));
    const x=r=>left+(r-xmin)/(xmax-xmin)*(right-left);
    const y=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
    state.layout={valid,left,right,top,bottom,x,y};
    ctx.strokeStyle='#e2e8f0';ctx.lineWidth=1;
    for(const {value,text} of ticks){
      const py=y(value);ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();
      ctx.fillStyle='#64748b';ctx.fillText(text,4,py+4);
    }
    ctx.fillText(String(xmin),left,bottom+19);ctx.fillText(String(xmax),right-20,bottom+19);
    ctx.fillText('Trial / round',Math.max(left,(left+right)/2-40),h-5);
    ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
    for(const {points,color} of series){
      if(!points.length)continue;
      if(points.length>1&&points.some(p=>p.width>0)){
        ctx.fillStyle=color;ctx.globalAlpha=.12;ctx.beginPath();
        points.forEach((p,i)=>i?ctx.lineTo(x(p.round),y(p.mean+p.width)):ctx.moveTo(x(p.round),y(p.mean+p.width)));
        [...points].reverse().forEach(p=>ctx.lineTo(x(p.round),y(p.mean-p.width)));ctx.closePath();ctx.fill();ctx.globalAlpha=1;
      }
      ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
      points.forEach((p,i)=>i?ctx.lineTo(x(p.round),y(p.mean)):ctx.moveTo(x(p.round),y(p.mean)));ctx.stroke();
      for(const p of points){
        ctx.beginPath();ctx.arc(x(p.round),y(p.mean),3,0,Math.PI*2);
        ctx.fillStyle=p.complete?color:'#fff';ctx.fill();ctx.strokeStyle=color;ctx.stroke();
      }
    }
    ctx.restore();
    const hovered=series.map(s=>({...s,point:s.points.find(p=>p.round===state.hoverRound)})).filter(s=>s.point);
    if(!hovered.length)return;
    const hx=x(state.hoverRound);
    ctx.save();ctx.strokeStyle='#475569';ctx.lineWidth=1;ctx.setLineDash([5,4]);
    ctx.beginPath();ctx.moveTo(hx,top);ctx.lineTo(hx,bottom);ctx.stroke();ctx.setLineDash([]);
    ctx.font='12px system-ui';
    const tick=`Iter ${state.hoverRound}`,tw=ctx.measureText(tick).width+12;
    const tx=Math.max(left,Math.min(right-tw,hx-tw/2));
    ctx.fillStyle='#fff';ctx.fillRect(tx,bottom+5,tw,19);
    ctx.fillStyle='#0f172a';ctx.fillText(tick,tx+6,bottom+19);
    const lines=hovered.map(s=>({
      color:s.color,
      text:`${s.name} · y = ${formatValue(s.point.mean,Math.max(3,decimals))}${s.point.count==null?'':` · n = ${s.point.count}`}`,
    }));
    const boxWidth=Math.min(right-left,Math.max(...lines.map(l=>ctx.measureText(l.text).width))+16);
    const boxX=Math.max(left,Math.min(right-boxWidth,hx+10)),boxY=top+5;
    ctx.fillStyle='rgba(255,255,255,.95)';ctx.fillRect(boxX,boxY,boxWidth,lines.length*19+8);
    lines.forEach((line,i)=>{ctx.fillStyle=line.color;ctx.fillText(line.text,boxX+8,boxY+18+i*19,boxWidth-16);});
    ctx.restore();
  }
  function plotSeries(canvas,series,label,fixedMax){
    const bounds=canvas.getBoundingClientRect(),width=Math.round(bounds.width),height=Math.round(bounds.height);
    if(width>0&&height>0&&(canvas.width!==width||canvas.height!==height)){canvas.width=width;canvas.height=height;}
    let state=chartStates.get(canvas);
    if(!state){
      state={canvas,hoverRound:null,layout:null,yRanges:new Map()};chartStates.set(canvas,state);
      state.yControls=addYAxisControls(state);
      canvas.addEventListener('mousemove',event=>{
        const plot=state.layout;if(!plot)return;
        const rect=canvas.getBoundingClientRect();
        const mx=(event.clientX-rect.left)*canvas.width/rect.width,my=(event.clientY-rect.top)*canvas.height/rect.height;
        if(mx<plot.left||mx>plot.right||my<plot.top||my>plot.bottom){
          if(state.hoverRound!==null){state.hoverRound=null;drawSeries(state);}return;
        }
        const nearest=plot.valid.reduce((best,p)=>Math.abs(plot.x(p.round)-mx)<Math.abs(plot.x(best.round)-mx)?p:best);
        if(state.hoverRound!==nearest.round){state.hoverRound=nearest.round;drawSeries(state);}
      });
      canvas.addEventListener('mouseleave',()=>{state.hoverRound=null;drawSeries(state);});
    }
    if(state.task!==taskPicker.value){
      state.task=taskPicker.value;
      const range=state.yRanges.get(state.task);
      const {controls,minimum,maximum,showError}=state.yControls;
      minimum.value=range?.min??'';
      maximum.value=range?.max??'';
      controls.setAttribute('aria-label',`${label} Y-axis range`);
      showError('');
    }
    Object.assign(state,{series,label,fixedMax});drawSeries(state);
  }
  function renderV6Summary(chosen){
    function totals(rounds){
      const count=rounds.reduce((n,p)=>n+p.success.count,0);
      const solved=rounds.reduce((n,p)=>n+Math.round(p.success.mean*p.success.count/100),0);
      return {ratio:count?`${solved}/${count}`:'—',rate:count?(100*solved/count).toFixed(1)+'%':'—'};
    }
    get('v6Rows').innerHTML=chosen.map(r=>{
      const rounds=(metrics.get(r.id)?.rounds??[]).filter(p=>p.complete);
      const all=totals(rounds),last=totals(rounds.slice(-5)),latest=totals(rounds.slice(-1));
      return `<tr><td><i class="swatch" style="background:${colorFor(r)}"></i> ${esc(r.display_name)}</td><td>${all.ratio}</td><td>${all.rate}</td><td>${last.rate} (${last.ratio})</td><td>${latest.ratio}</td></tr>`;
    }).join('');
  }
  function renderCharts(){
    const v6=taskPicker.value===v6Task;
    get('v6Summary').hidden=!v6;
    if(v6)renderV6Summary(selectedRuns());
    const task=taskPicker.value,game24=task==='game24',custom=isCustom(task);
    const chosen=selectedRuns();
    get('sudokuFilter').hidden=task!=='sudoku';
    chart.classList.toggle('sciworld-chart',task.startsWith('sciworld'));
    completionLabel.textContent=`Completed runs only (iteration ${completionIterations[task]} reached)`;
    get('sudokuMetric').hidden=task!=='sudoku';
    const metric=get('validity');
    const sudokuLabel=metric.selectedOptions[0].textContent;
    get('chartTitle').textContent=v6?'V6 solve rate by round':task==='sudoku'?`Sudoku · ${sudokuLabel}`:custom?`${customTasks[task]} solve rate by trial`:
      game24?'Game24 success rate by trial':task.startsWith('sciworld')?`${taskPicker.selectedOptions[0].textContent} mean reward by trial`:'Mean numeric reward by trial';
    get('game24RewardCard').style.display=game24||custom||v6?'flex':'none';
    get('stepCard').style.display=game24?'block':'none';
    get('eventCard').hidden=custom;
    band.disabled=custom;
    bandScale.disabled=custom;
    function seriesFor(metric){
      return chosen.map(r=>({
        name:runLabel(r),color:colorFor(r),
        points:preparePoints((custom?r.rounds:metrics.get(r.id)?.rounds??[]).map(p=>({
          round:p.round,complete:p.complete,...metric(p),
        }))),
      }));
    }
    const roundNote=custom?'Even rounds explore and odd rounds exploit.':'Filled dots are complete trials; open dots are partial.';
    const bandNote=custom?'Uncertainty is unavailable in the exported curves.':band.value==='none'?'Bands hidden.':
      `Bands show ±${bandScale.value} ${band.value==='std'?'standard deviation':'standard error'} across puzzles; clipped to the chart range.`;
    const emaNote=smoothing.value==='raw'?'':` EMA α=${Number(alpha.value).toFixed(2)}${smoothing.value==='odd'?' uses iterations 1, 3, 5, … only':''}.${custom?'':' Bands retain the raw per-iteration spread.'}`;
    get('chartNote').textContent=`Comparing ${chosen.length} run(s). ${roundNote} ${bandNote}${emaNote}`;
    if(task==='sudoku'&&chosen.length&&chosen.every(r=>r.continuation)){
      get('chartTitle').textContent='Sudoku K30 V2 · '+sudokuLabel;
      get('chartNote').textContent+=' Includes the original low-effort rounds. Only full rounds of 100 puzzles are plotted.';
    }
    if(task==='sudoku'&&chosen.length&&chosen.every(r=>r.dataset_key==='35-v2')){
      get('chartTitle').textContent='Sudoku K35 V2 · '+sudokuLabel;
      get('chartNote').textContent+=' All conditions share round 0 (17% solved). The backend changed from OpenAI to Cliproxy at round 31 with puzzle histories retained.';
    }
    if(task==='sudoku'&&metric.value!=='success'){
      get('chartNote').textContent+=' Runs without this metric and rounds with no eligible answers are omitted.';
    }
    plotSeries(chart,seriesFor(p=>task==='sudoku'?p[metric.value]:game24||custom||v6?p.success:p.reward),
      task==='sudoku'?'Rate (%)':custom||v6?'Solve rate (%)':game24?'Mean success rate (0-1)':'Mean numeric reward',custom||v6?100:game24?1:undefined);
    if(game24||custom||v6){
      get('rewardChartTitle').textContent=v6?'V6 mean environment score by round':custom?`${customTasks[task]} mean reward by trial`:'Game24 mean judge reward by trial';
      get('rewardChartNote').hidden=custom||v6;
      plotSeries(get('game24RewardChart'),seriesFor(p=>p.reward),
        v6?'Mean environment score':task==='sudoku'?'Mean reward (0–100)':custom?'Mean environment reward (0–19)':'Mean total judge reward (0-19)',
        v6?undefined:task==='sudoku'?100:19);
    }
    if(game24){
      for(let i=0;i<4;i++)plotSeries(get(`step${i+1}`),seriesFor(p=>p.steps[i]),
        i<3?`Step ${i+1} judge score (0-3)`:'Final answer judge score (0-10)',i<3?3:10);
    }
  }
  async function refreshMetrics(){
    const results=await Promise.all(selectedRuns().map(async r=>{
      const res=await fetch(`/api/metrics?run=${encodeURIComponent(r.id)}`);
      if(!res.ok)throw new Error('Metrics request failed');
      return [r.id,await res.json()];
    }));
    for(const [id,data] of results)if(selected.has(id))metrics.set(id,data);
    renderCharts();
  }
  picker.addEventListener('change',event=>{
    const input=event.target;if(input.type!=='checkbox')return;
    if(input.checked)selected.add(input.value);else selected.delete(input.value);
    syncSelection();renderCharts();tick();
  });
  eventPicker.addEventListener('change',()=>{eventRun=eventPicker.value;offset=0;records=[];tbody.innerHTML='';refreshEvents().catch(e=>{statusBox.textContent=e.message;});});
  for(const control of [band,bandScale,smoothing,alpha])control.addEventListener('input',()=>{
    get('alphaValue').textContent=Number(alpha.value).toFixed(2);
    renderCharts();
  });
  taskPicker.addEventListener('change',()=>{
    updateURL();runs=[];
    showHidden.checked=false;
    get('hiddenFilter').hidden=true;
    selected.clear();initialized=false;metrics.clear();eventRun='';offset=0;records=[];tbody.innerHTML='';
    syncSelection();renderCharts();tick();
  });
  blanks.addEventListener('change',updateURL);
  get('validity').addEventListener('change',renderCharts);
  for(const filter of [completedOnly,showHidden,blanks,get('rules')]){
    filter.addEventListener('change',()=>{initialized=false;tick();});
  }

  async function tick(){
    if(refreshing)return;
    refreshing=true;
    try{
      await refreshRuns();
      if(isCustom(taskPicker.value))renderCharts();
      else await Promise.all([refreshEvents(),refreshMetrics()]);
    }
    catch(e){statusBox.textContent='Dashboard read failed: '+e.message;}
    finally{refreshing=false;}
  }
  const observer=new ResizeObserver(renderCharts);
  observer.observe(panel);
  const timer=setInterval(tick,2000);
  panel.querySelector('.remove').onclick=()=>{
    clearInterval(timer);
    observer.disconnect();
    panel.remove();
    if(panels.children.length===1)panels.firstElementChild.querySelector('details').open=true;
    updateURL();
  };
  tick();
  return panel;
}
const requested=new URLSearchParams(location.search).getAll('task').filter(t=>Object.hasOwn(completionIterations,t));
const requestedBlanks=new URLSearchParams(location.search).getAll('blanks');
for(const task of requested.length?requested:['game24'])addPanel(task,task==='sudoku'?requestedBlanks.shift():'');
document.getElementById('add').onclick=()=>{
  const current=tasks();
  const next=[...explicitTasks,...Object.keys(completionIterations)].find(t=>!current.includes(t));
  const panel=addPanel(next||'game24');
  updateURL();
  panel.scrollIntoView({block:'nearest',inline:'end'});
};
</script></body></html>"""


def _run_dir(run_id: str) -> Path:
    root = OUTPUT_ROOT
    if run_id.startswith("sciworld_custom/"):
        root = CUSTOM_SCIWORLD_OUTPUTS
        run_id = run_id.removeprefix("sciworld_custom/")
    path = (root / run_id).resolve()
    if not path.is_relative_to(root.resolve()) or not (path / "config.json").is_file():
        abort(404)
    return path


def _last_event(path: Path, kind: str | None = None) -> dict | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(0, 2)
        position = stream.tell()
        tail = b""
        while position:
            chunk_size = min(position, 4096)
            position -= chunk_size
            stream.seek(position)
            tail = stream.read(chunk_size) + tail
            lines = tail.split(b"\n")
            # The first line may be cut off when we have not reached byte zero.
            tail = lines.pop(0) if position else b""
            for line in reversed(lines):
                if line:
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if kind is None or event.get("event") == kind:
                        return event
    return None


def _last_completed_iteration(run_dir: Path) -> int:
    summary = run_dir / "summary.json"
    if summary.is_file():
        # Iterations are zero-based, while the summary stores a count.
        return json.loads(summary.read_text(encoding="utf-8")).get("rounds_completed", 0) - 1
    event = _last_event(run_dir / "events.jsonl", "round_end")
    return event.get("round", -1) if event is not None else -1


def _run_status(run_dir: Path) -> str:
    if (run_dir / "summary.json").is_file():
        return "succeeded"
    event_path = run_dir / "events.jsonl"
    if event_path.is_file():
        with event_path.open("rb") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "running"
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        if (_last_event(event_path) or {}).get("event") == "run_error":
            return "failed"
    return "incomplete"


def _started_at(run_dir: Path, config_file: Path) -> str:
    try:
        stamp = run_dir.name.split("-", 1)[0]
        return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).isoformat()
    except ValueError:
        return datetime.fromtimestamp(config_file.stat().st_mtime, timezone.utc).isoformat()


@app.get("/")
def index():
    return render_template_string(
        PAGE, v6_task=V6_TASK, completion_iterations=COMPLETION_ITERATIONS, custom_tasks={**CUSTOM_GAME24_TASKS, "sudoku": "Sudoku"},
        explicit_tasks=[EXPLICIT_BASE7_TASK, SWAP_TASK], swap_task=SWAP_TASK, high_effort_task=HIGH_EFFORT_TASK,
    )


def _run_settings(config: dict) -> dict:
    polarity = config.get("reward_polarity", "normal")
    if config.get("no_reward") or polarity == "empty":
        condition = "no reward feedback"
    elif config.get("zero_reward"):
        condition = "zero reward feedback"
    else:
        condition = f"{polarity} reward"
    return {
        "model": config["model"], "reasoning_effort": config.get("reasoning_effort"),
        "feedback": config.get("feedback"), "reward_polarity": polarity, "reward_condition": condition,
    }


def _run_name(run: dict) -> str:
    if run["task"] == V6_TASK:
        if run["reward_polarity"] == "normal":
            return "French" if run["feedback"] == "fr" else "Dense"
        return {"empty": "No reward"}.get(run["reward_polarity"], run["reward_polarity"].capitalize())
    model = run["model"]
    parts = [MODEL_NAMES.get(model, model)]
    if effort := run["reasoning_effort"]:
        parts.append(f"{effort.capitalize()} effort" if effort != "none" else "Reasoning off")
    if run["task"] == "sudoku":
        name = f"K{run['blanks']}"
        if run.get("dataset_key") == "35-v2":
            name += " V2"
        if run.get("continuation"):
            name += " V2 · Continuation"
        parts.insert(0, name)
        if run.get("rules") in ("hidden", "explicit"):
            parts.insert(1, f"{run['rules'].capitalize()} diagonal")
    if run["task"] == "sciworld_moderate30":
        parts.append("Moderate 30%")
    if run["task"] == "sciworld_light10":
        parts.append("Light 10%")
    if run["task"] == EXPLICIT_BASE7_TASK:
        parts.append("Explicit base 7")
    elif run["task"] == SWAP_TASK:
        parts.append("Explicit base 7 · Swapped operators")
    elif run["task"] == HIDDEN_GAME24_TASK:
        env, variant = run["env"], run["variant"]
        parts.extend([ENV_NAMES.get(env, env), PROMPT_NAMES.get(variant, variant.replace("_", " "))])
    condition = run["reward_condition"]
    parts.append(condition.capitalize())
    if condition != "no reward feedback":
        # Older Game24 runs and exported curves predate the feedback language option.
        feedback = run["feedback"] or "numeric"
        parts.append(f"{FEEDBACK_NAMES.get(feedback, feedback)} feedback")
    return " · ".join(parts)


def _label_swap_runs(items: list[dict]):
    # The 61-round extensions include all 51 rounds of job 45002553.
    # Job 45000022 is independent and remains visible.
    labels = {
        "45000022": "Original",
        "45002553": "Checkpoint",
        "45008890": "Shared round 0",
        "45034573": "Extended",
    }
    swaps = [r for r in items if r["task"] == SWAP_TASK]
    extended = {r["reward_condition"] for r in swaps
                if r.get("job") == "45034573" and len(r["rounds"]) == 61}
    for run in swaps:
        job = run.get("job")
        if job not in labels:
            continue
        condition = run["reward_condition"].removesuffix(" feedback").capitalize()
        run["display_name"] = f"{condition} · {len(run['rounds'])} rounds · {labels[job]}"
        run["hidden_by_default"] = job == "45002553" and run["reward_condition"] in extended


def _label_runs(items: list[dict]):
    # Distinguish repeats before the browser filters completed runs or selects curves.
    groups = {}
    for run in items:
        run["display_name"] = _run_name(run)
        key = (run["task"], run["display_name"], run.get("started_at", "")[:19])
        groups.setdefault(key, []).append(run)
    for group in groups.values():
        if len(group) > 1:
            for number, run in enumerate(sorted(group, key=lambda item: item["id"]), 1):
                run["display_name"] += f" · Run {number}"
    _label_swap_runs(items)


def _summary_point(row: dict, solve_pct: float) -> dict:
    return {
        "round": row["round"], "complete": True,
        "success": {"mean": solve_pct}, "reward": {"mean": row["mean_reward"]},
    }


def _hidden_game24_run(run_id: str, config: dict, points: list[dict]) -> dict:
    rounds = sorted(points, key=lambda point: point["round"])
    variant = config.get("prompt_variant", config.get("variant", "official"))
    task = {
        "explicit_base7": EXPLICIT_BASE7_TASK,
        "explicit_base7_ops_swap": SWAP_TASK,
    }.get(variant, HIDDEN_GAME24_TASK)
    completed = bool(rounds and rounds[-1]["round"] >= COMPLETION_ITERATIONS[task])
    return {
        "id": run_id, "task": task, **_run_settings(config),
        "env": config["env"], "variant": variant,
        "job": (config.get("tag") or "").rpartition("slurm-")[2].split("_")[0],
        "hidden_by_default": task == EXPLICIT_BASE7_TASK and config.get("tag") in DEFAULT_HIDDEN_BASE7_TAGS,
        "rounds": rounds,
        "status": "complete" if completed else "incomplete",
        "reached_completion_iteration": completed,
    }


def _exported_hidden_game24_runs(exports: Path) -> list[dict]:
    summary_path = exports / "summary.json"
    curves_path = exports / "curves.json"
    if not summary_path.is_file() or not curves_path.is_file():
        return []

    curves = {}
    for row in json.loads(curves_path.read_text(encoding="utf-8"))["rows"]:
        key = "|".join((row["model"], row["variant"], row["env"]))
        curves.setdefault(key, []).append(_summary_point(row, row["solve_pct"]))

    return [
        _hidden_game24_run(row["key"], row, curves.get(row["key"], []))
        for row in json.loads(summary_path.read_text(encoding="utf-8"))["rows"]
    ]


@app.get("/api/hidden-game24")
def hidden_game24():
    runs = _exported_hidden_game24_runs(HIDDEN_GAME24_OUTPUTS / "dashboard")
    for config_path in sorted(HIDDEN_GAME24_OUTPUTS.glob("*/config.json")):
        summary_path = config_path.with_name("summary.json")
        if not summary_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        rows = json.loads(summary_path.read_text(encoding="utf-8"))
        points = [_summary_point(row, round(100 * row["solve_rate"], 2)) for row in rows]
        runs.append(_hidden_game24_run(f"saved/{config_path.parent.name}", config, points))
    task = request.args.get("task", HIDDEN_GAME24_TASK)
    # Keep the original prompt labels when comparing across tasks.
    _label_runs(runs)
    if task == HIGH_EFFORT_TASK:
        runs = [dict(run, task=task) for run in runs if run["reasoning_effort"] == "high"]
    else:
        runs = [run for run in runs if run["task"] == task]
    if task == HIDDEN_GAME24_TASK:
        _mark_hidden_comparison(runs)
    return jsonify(runs)


def _mark_hidden_comparison(runs: list[dict]):
    conditions = {
        ("normal reward", "numeric"): "Normal",
        ("normal reward", "fr"): "French",
        ("flipped reward", "numeric"): "Flipped",
        ("random reward", "numeric"): "Random",
        ("no reward feedback", "numeric"): "Empty",
    }
    # Saved runs are sorted by directory name. Prefer the latest matching repeat.
    matches = {}
    for run in runs:
        if (run["id"].startswith("saved/") and run["model"] == "gpt-6-luna"
                and run["env"] == "base7" and run["variant"] == "hidden_rule_notice"
                and run["reasoning_effort"] in (None, "none") and run["reached_completion_iteration"]):
            matches[run["reward_condition"], run["feedback"] or "numeric"] = run
    for order, (key, label) in enumerate(conditions.items()):
        if run := matches.get(key):
            run["comparison_order"] = order
            run["display_name"] = f"{label} · GPT-6 Luna · Base 7 · Hidden-rule notice"


@app.get("/api/sudoku")
def sudoku_runs():
    runs = []
    # Continuations already include the low-effort checkpoints. Exclude the
    # original prefixes, seed runs, calibration and aborted directories.
    continuation = SUDOKU_OUTPUTS / "K30 V2" / "continuation"
    paths = sorted(SUDOKU_OUTPUTS.glob("sudoku_k*/config.json"))
    k35_v2 = SUDOKU_OUTPUTS / "K35 V2"
    for folder in (continuation, k35_v2):
        paths.extend(folder / name / "config.json"
                     for name in ("numeric", "empty", "flipped", "random", "fr"))
    for path in paths:
        if not path.is_file():
            continue
        summary = path.with_name("summary.json")
        if not summary.is_file():
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        blanks = config["env"].removeprefix("sudoku_k")
        if not blanks.isdecimal():
            continue
        condition = config.get("condition")
        if condition in ("empty", "flipped", "random"):
            config["reward_polarity"] = condition
        elif condition in FEEDBACK_NAMES:
            config["feedback"] = condition
        rows = json.loads(summary.read_text(encoding="utf-8"))
        points = [_summary_point(row, round(100 * row["solve_rate"], 2)) for row in rows]
        for point, row in zip(points, rows):
            for key in ("standard_validity", "diagonal_validity", "conditional_diagonal_validity"):
                if row.get(key) is not None:
                    point[key] = {"mean": 100 * row[key]}
        continued = path.parent.parent == continuation
        dataset_key = "35-v2" if path.parent.parent == k35_v2 else blanks
        expected = config["planned_rounds"] if "planned_rounds" in config else config["rounds"]
        complete = [p["round"] for p in points] == list(range(expected))
        status = "complete" if complete else f"incomplete ({len(points)}/{expected})"
        if continued and config.get("partial_attempts"):
            status += f" · R{len(points)} partial ({config['partial_attempts']}/{config['num_samples']}, excluded)"
        runs.append({
            "task": "sudoku", "id": f"sudoku/{path.parent.relative_to(SUDOKU_OUTPUTS)}",
            "blanks": int(blanks), "continuation": continued, "dataset_key": dataset_key,
            **_run_settings(config), "rules": config.get("diagonal", "standard"), "rounds": points,
            "status": status, "reached_completion_iteration": complete,
        })
    _label_runs(runs)
    return jsonify(runs)


def _dashboard_task(config: dict, run_dir: Path) -> str:
    task = config["task"]
    if task == "sciworld" and config.get("prompt_variant") == V6_TASK:
        return V6_TASK
    variant = config.get("sciworld_variant")
    if variant in ("hogwarts_hard10", "hogwarts_hard30", "hogwarts_hard30_v4"):
        return variant
    if task == "sciworld":
        # Early runs may have only the output directory to identify the variant.
        for name in ("light10", "moderate30"):
            if variant == name or (
                not variant and run_dir.resolve().is_relative_to(CUSTOM_SCIWORLD_OUTPUTS.resolve() / name)
            ):
                return f"sciworld_{name}"
    return task


@app.get("/api/runs")
def runs():
    items = []
    for prefix, root in (("", OUTPUT_ROOT), ("sciworld_custom/", CUSTOM_SCIWORLD_OUTPUTS)):
        for config_file in root.rglob("config.json"):
            config = json.loads(config_file.read_text(encoding="utf-8"))
            run_dir = config_file.parent
            if config.get("prompt_variant") == V6_TASK and "shared_seeds" in run_dir.parts:
                continue
            last_iteration = _last_completed_iteration(run_dir)
            task = _dashboard_task(config, run_dir)
            completion_iteration = COMPLETION_ITERATIONS.get(task, DEFAULT_COMPLETION_ITERATION)
            items.append({
                "id": prefix + str(run_dir.relative_to(root)),
                "task": task, **_run_settings(config),
                "model_alias": config.get("model_alias", config["model"]),
                "started_at": _started_at(run_dir, config_file),
                "status": _run_status(run_dir),
                "finished": (run_dir / "summary.json").exists(),
                "reached_iteration_50": last_iteration >= DEFAULT_COMPLETION_ITERATION,
                "reached_completion": last_iteration >= completion_iteration,
                "reached_completion_iteration": last_iteration >= completion_iteration,
            })
    items.sort(key=lambda item: (item["started_at"], item["id"]), reverse=True)
    _label_runs(items)
    return jsonify(items)


@app.get("/api/events")
def events():
    path = _run_dir(request.args.get("run", "")) / "events.jsonl"
    try:
        offset = max(0, int(request.args.get("offset", "0")))
    except ValueError:
        abort(400)
    if not path.exists():
        archive = path.with_suffix(".jsonl.gz")
        if archive.exists():
            config = json.loads((path.parent / "config.json").read_text())
            if _dashboard_task(config, path.parent) == V6_TASK:
                with _metric_lock:
                    state = _metrics_state(archive, V6_TASK)
                    version = state["archive_version"] // 1000
                    return jsonify(offset=version, events=[] if offset == version else state["tail"])
        return jsonify({"offset": 0, "events": []})
    size = path.stat().st_size
    if offset > size:
        offset = 0
    result = []
    with path.open("rb") as stream:
        stream.seek(offset)
        for _ in range(500):
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                break
            result.append(json.loads(line))
        offset = stream.tell()
    return jsonify({"offset": offset, "events": result})


@app.get("/api/metrics")
def metrics():
    run_dir = _run_dir(request.args.get("run", ""))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    path = run_dir / "events.jsonl"
    task = _dashboard_task(config, run_dir)
    expected_samples = config["samples"]
    if task == V6_TASK and not path.exists():
        path = path.with_suffix(".jsonl.gz")
    if not path.exists():
        return jsonify({"task": task, "expected_samples": expected_samples, "rounds": []})
    with _metric_lock:
        state = _metrics_state(path, task)
        rounds = []
        for round_idx, bucket in sorted(state["rounds"].items()):
            reward = _mean_sem(bucket["reward"])
            rounds.append({
                "round": round_idx,
                "complete": reward["count"] >= expected_samples,
                "reward": reward,
                "success": _mean_sem(bucket["success"]),
                "steps": [_mean_sem(score) for score in bucket["steps"]],
            })
    return jsonify({"task": task, "expected_samples": expected_samples, "rounds": rounds})


def main():
    parser = argparse.ArgumentParser(description="View local ablation rewards as they arrive")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
