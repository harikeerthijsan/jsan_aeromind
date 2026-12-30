import {useEffect,useMemo,useRef,useState} from 'react';
import {AlertTriangle,BrainCircuit,Plus,Tags,CheckCircle2,ChevronDown,ChevronRight,Cpu,Download,Play,RefreshCw,RotateCcw,Square,Trash2,Upload} from 'lucide-react';
import {CartesianGrid,Legend,Line,LineChart,ResponsiveContainer,Tooltip,XAxis,YAxis} from 'recharts';
import {API,download,getAuthToken,json,request} from './api';import {toast} from './toast';
import './training.css';

type Param={key:string;label:string;group:string;type:'int'|'float'|'bool'|'select'|'text';default:number|string|boolean;min?:number;max?:number;step?:number;options?:string[];help:string};
type Source={id:string;label:string;kind:'detection'|'trained'|'pretrained';available:boolean};
type Machine={status:string;gpu?:string|null;train_dir?:string;models_dir?:string;sources?:Source[];busy?:boolean;error?:string};
type InspectionSet={id:number;label:string;site_id:number;site_code:string|null;tower_type:string;images:number};
type Options={class_names:string[];class_mismatch:string[];params:Param[];defaults:Record<string,Value>;machine:Machine;tower_types:string[];inspections:InspectionSet[];remote:boolean};
type SplitRow={id:number;name:string;train_images:number;val_images:number;train_boxes:number;val_boxes:number;train_images_balanced:number};
type Split={totals:{train:number;val:number;train_balanced:number;negatives_train:number;negatives_val:number};classes:SplitRow[];warnings:string[];classes_without_images:string[]};
type Dataset={images:number;negatives:number;boxes:number;classes:{id:number;name:string;boxes:number}[];split?:Split};
const DATASET_KEYS=['val_fraction','include_negatives','split_seed','split_method','balance','balance_threshold','max_repeat'];
type Row={epoch:number;precision:number|null;recall:number|null;mAP50:number|null;mAP50_95:number|null;train_box_loss:number|null;train_cls_loss:number|null;val_box_loss:number|null;val_cls_loss:number|null};
type Run={id:number;name:string;tower_type:string|null;source_model:string;inspection_ids:number[];params:Record<string,Value>;class_names:string[];status:string;stage:string;progress:number;epoch:number;epochs:number;detail:string;
 dataset:{train:number;val:number;boxes:number;negatives:number;skipped:string[]}|null;history:Row[];metrics:Row|null;best_epoch:number|null;best_path:string|null;last_path:string|null;files:string[];
 activated_as:{tower_type:string;at:string;path:string;backup:string|null}[];created_by:string|null;created_at:string;started_at:string|null;finished_at:string|null};
type Value=number|string|boolean;
type ClassRow={id:number;name:string;approved_boxes:number;detections:number;in_model:boolean};

function ClassesPanel({canEdit,onChanged}:{canEdit:boolean;onChanged:()=>void}){
 // the detection class list: id = YOLO class id; a new class gets the next id
 const [rows,setRows]=useState<ClassRow[]>([]),[name,setName]=useState(''),[error,setError]=useState(''),[added,setAdded]=useState(''),[busy,setBusy]=useState(false);
 const load=()=>request<ClassRow[]>('/api/v1/classes?counts=true').then(setRows).catch(e=>setError(errText(e)));
 useEffect(()=>{load()},[]);
 async function add(){const n=name.trim();if(!n)return;setBusy(true);setError('');setAdded('');
  try{const r=await request<{id:number;name:string}>('/api/v1/classes',json('POST',{name:n}));setName('');setAdded(`Added ${r.name} as class ${r.id}.`);toast.success('Class added',`${r.name} · id ${r.id}`);await load();onChanged()}
  catch(e){setError(errText(e));toast.error('Could not add the class',e)}finally{setBusy(false)}}
 const next=rows.length?Math.max(...rows.map(r=>r.id))+1:0;
 return <section className="panel tr-classes">
  <div className="panel-head"><h2><Tags size={16}/> Classes</h2><span className="muted">{rows.length} classes · id = YOLO class index</span></div>
  <div className="tr-class-list">{rows.map(r=><div key={r.id} className={r.approved_boxes?'':'unused'}><code>{r.id}</code><span>{r.name}{!r.in_model&&<em title="The current detection model does not have this class: fine-tune a model to detect it">not in model</em>}</span><small title="approved boxes / model detections">{r.approved_boxes} approved · {r.detections} detected</small></div>)}</div>
  {canEdit&&<div className="tr-class-add"><input value={name} maxLength={100} onChange={e=>setName(e.target.value)} onKeyDown={e=>{if(e.key==='Enter')add()}} placeholder={`New class name (gets id ${next})`}/><button className="btn primary" disabled={busy||!name.trim()} onClick={add}><Plus size={14}/>Add class</button></div>}
  {added&&<small className="tr-ok">{added} Draw and approve boxes of it in QC Review, then fine-tune: the new class is added to the model.</small>}
  {error&&<small className="tr-err">{error}</small>}
 </section>}
const ACTIVE=['queued','running','cancelling'];
const GROUPS=['Dataset','Training','Optimizer','Loss','Augmentation'];
const fmt=(v:number|null|undefined,d=3)=>v==null?'—':v.toFixed(d);
const errText=(e:unknown)=>String((e as Error)?.message||e);

function AuthImage({path,alt}:{path:string;alt:string}){
 // plots are API files: fetch with the session token (an <img src> cannot send the Authorization header)
 const [url,setUrl]=useState<string|null>(null);
 useEffect(()=>{let gone=false,made='';const h=new Headers();const t=getAuthToken();if(t)h.set('Authorization',`Bearer ${t}`);
  fetch(API+path,{headers:h,credentials:'include'}).then(r=>r.ok?r.blob():null).then(b=>{if(b&&!gone){made=URL.createObjectURL(b);setUrl(made)}}).catch(()=>{});
  return()=>{gone=true;if(made)URL.revokeObjectURL(made)}},[path]);
 return url?<img src={url} alt={alt}/>:<div className="tr-img-wait">Loading {alt}…</div>}

function ParamInput({p,value,onChange}:{p:Param;value:Value;onChange:(v:Value)=>void}){
 const changed=value!==p.default;
 return <label className={'tr-param'+(changed?' changed':'')} title={p.help}>
  <span>{p.label}<small>{p.key}</small></span>
  {p.type==='bool'?<input type="checkbox" checked={Boolean(value)} onChange={e=>onChange(e.target.checked)}/>
  :p.type==='select'?<select value={String(value)} onChange={e=>onChange(e.target.value)}>{p.options!.map(o=><option key={o} value={o}>{o}</option>)}</select>
  :p.type==='text'?<input value={String(value)} onChange={e=>onChange(e.target.value)} placeholder="auto"/>
  :<input type="number" value={String(value)} min={p.min} max={p.max} step={p.step??(p.type==='int'?1:'any')} onChange={e=>onChange(e.target.value===''?'':Number(e.target.value))}/>}
  <em>{p.help}</em>
 </label>}

export default function TrainingPage({canManage}:{canManage:boolean}){
 const [opts,setOpts]=useState<Options|null>(null),[runs,setRuns]=useState<Run[]>([]),[error,setError]=useState(''),[note,setNote]=useState('');
 const [source,setSource]=useState(''),[custom,setCustom]=useState(''),[tower,setTower]=useState(''),[chosen,setChosen]=useState<number[]|null>(null);
 const [values,setValues]=useState<Record<string,Value>>({}),[open,setOpen]=useState<Record<string,boolean>>({Dataset:true,Training:true});
 const [name,setName]=useState(''),[dataset,setDataset]=useState<Dataset|null>(null),[busy,setBusy]=useState(false),[selected,setSelected]=useState<number|null>(null);

 const loadOptions=()=>request<Options>('/api/v1/training/options').then(o=>{setOpts(o);setValues(v=>Object.keys(v).length?v:{...o.defaults});
  setSource(s=>s||o.machine.sources?.find(x=>x.kind==='detection'&&x.available)?.id||o.machine.sources?.[0]?.id||'')}).catch(e=>setError(errText(e)));
 const loadRuns=()=>request<Run[]>('/api/v1/training/runs').then(r=>{setRuns(r);setSelected(s=>s??r[0]?.id??null)}).catch(e=>setError(errText(e)));
 useEffect(()=>{loadOptions();loadRuns()},[]);
 const active=runs.some(r=>ACTIVE.includes(r.status));
 useEffect(()=>{if(!active)return;const t=setInterval(loadRuns,3000);return()=>clearInterval(t)},[active]);
 useEffect(()=>{if(!active&&runs.length)loadOptions()},[active]);
 const runState=useRef<Map<number,string>|null>(null);  // a run that ends while the page is open
 useEffect(()=>{const prev=runState.current;runState.current=new Map(runs.map(r=>[r.id,r.status]));if(!prev)return;
  for(const r of runs){const was=prev.get(r.id);if(!was||!ACTIVE.includes(was)||ACTIVE.includes(r.status))continue;
   if(r.status==='completed')toast.success(`Training ${r.name} finished`,r.detail);else if(r.status==='cancelled')toast.info(`Training ${r.name} stopped`,r.detail);else if(r.status==='failed')toast.error(`Training ${r.name} failed`,r.detail)}},[runs]);  // a finished run becomes a source model

 const sets=useMemo(()=>(opts?.inspections||[]).filter(i=>!tower||i.tower_type===tower),[opts,tower]);
 const ids=chosen??sets.map(i=>i.id);
 const selectedIds=ids.filter(id=>sets.some(s=>s.id===id));
 useEffect(()=>{if(!opts)return;const q=new URLSearchParams();if(selectedIds.length)q.set('inspection_ids',selectedIds.join(','));if(tower)q.set('tower_type',tower);
  for(const k of DATASET_KEYS)if(values[k]!==undefined&&values[k]!=='')q.set(k,String(values[k]));
  if(!selectedIds.length){setDataset({images:0,negatives:0,boxes:0,classes:[]});return}
  const t=setTimeout(()=>request<Dataset>('/api/v1/training/dataset?'+q).then(setDataset).catch(e=>setError(errText(e))),300);return()=>clearTimeout(t)},[opts,tower,selectedIds.join(','),...DATASET_KEYS.map(k=>values[k])]);

 const sourceId=source==='__custom'?custom.trim():source;
 const machine=opts?.machine;const ready=machine?.status==='ready';
 const usable=dataset?.images||0;
 const run=runs.find(r=>r.id===selected)||null;

 async function start(){setError('');setNote('');
  if(!sourceId){setError('Choose the source model to fine-tune');return}
  if(!selectedIds.length){setError('Choose at least one inspection with approved images');return}
  const params:Record<string,Value>={};for(const p of opts!.params){const v=values[p.key];if(v===''){setError(`${p.label}: enter a value`);return}if(v!==p.default)params[p.key]=v}
  setBusy(true);
  try{const r=await request<Run>('/api/v1/training/runs',json('POST',{name:name.trim()||null,source_model:sourceId,tower_type:tower||null,inspection_ids:selectedIds,params}));
   setNote(`Training ${r.name} started.`);toast.success('Training started',r.name);setName('');setSelected(r.id);await loadRuns()}catch(e){setError(errText(e));toast.error('Training could not start',e)}finally{setBusy(false)}}
 async function act(path:string,init:RequestInit,done:string){setError('');setNote('');try{await request(path,init);setNote(done);toast.success(done);await loadRuns();loadOptions()}catch(e){setError(errText(e));toast.error('Action failed',e)}}
 function reuse(r:Run){setValues({...opts!.defaults,...r.params});setTower(r.tower_type||'');setChosen(r.inspection_ids);
  const s=machine?.sources?.find(x=>x.id===r.source_model);if(s)setSource(s.id);else{setSource('__custom');setCustom(r.source_model)}setNote(`Settings of ${r.name} loaded into the form.`)}
 function continueFrom(r:Run){const best=machine?.sources?.find(s=>s.kind==='trained'&&s.id.replaceAll('\\','/').endsWith(`/runs/${r.name}/weights/best.pt`));
  if(best)setSource(best.id);else{setSource('__custom');setCustom(`${machine?.train_dir||''}/${r.best_path}`)}setNote(`${r.name}/best.pt selected as the source model.`)}

 if(!opts)return <section className="panel">{error?<div className="error"><AlertTriangle size={18}/>{error}</div>:'Loading training options…'}</section>;
 const sources=machine?.sources||[];
 const kinds:[string,string][]=[['detection','Detection models'],['trained','Fine-tuned runs'],['pretrained','Ultralytics pretrained']];
 const chart=(run?.history||[]).map(r=>({...r}));

 return <div className="tr-page">
  {error&&<div className="error"><AlertTriangle size={18}/>{error}<button onClick={()=>setError('')}>Dismiss</button></div>}
  {note&&<div className="tr-note"><CheckCircle2 size={16}/>{note}</div>}
  <section className="tr-machine">
   <span className={'tr-dot '+(ready?'ok':'bad')}/><div><b>Training machine</b><small>{machine?.status==='worker_offline'?'GPU worker offline: start backend/run-worker.ps1 on the GPU PC':machine?.status==='worker_outdated'?'GPU worker connected, but its version is too old for training: run git pull on the GPU PC, then restart backend/run-worker.ps1':machine?.status==='ready'?(machine.gpu?`GPU: ${machine.gpu}`:'No CUDA GPU found: training runs on the CPU (very slow)'):`Not ready: ${machine?.status}${machine?.error?' · '+machine.error:''} (pip install -r requirements-ml.txt)`}</small></div>
   <div><small>Runs are saved in</small><code>{machine?.train_dir||'—'}/runs/&lt;name&gt;</code></div>
   <div><small>Detection models folder</small><code>{machine?.models_dir||'—'}</code></div>
   <button className="btn outline" onClick={()=>{loadOptions();loadRuns()}}><RefreshCw size={14}/>Refresh</button>
  </section>

  <div className="tr-layout">
   <section className="panel tr-form">
    <div className="panel-head"><h2><BrainCircuit size={17}/> New fine-tuning run</h2><button className="text-btn" onClick={()=>setValues({...opts.defaults})}><RotateCcw size={13}/>Reset to defaults</button></div>

    <h3 className="tr-step"><i>1</i>Source model <small>the weights training starts from</small></h3>
    <select className="tr-wide" value={source} onChange={e=>setSource(e.target.value)}>
     {kinds.map(([k,l])=>sources.some(s=>s.kind===k)&&<optgroup key={k} label={l}>{sources.filter(s=>s.kind===k).map(s=><option key={s.id} value={s.id} disabled={!s.available}>{s.label}{s.available?'':' (file missing)'}</option>)}</optgroup>)}
     <option value="__custom">Other .pt file on the training machine…</option>
    </select>
    {source==='__custom'&&<input className="tr-wide tr-path" value={custom} onChange={e=>setCustom(e.target.value)} placeholder="D:/TowerYOLO/runs/tower26s_1920/weights/best.pt"/>}
    {sourceId&&source!=='__custom'&&<code className="tr-src">{sourceId}</code>}

    <h3 className="tr-step"><i>2</i>Training data <small>QC-approved images and their YOLO .txt labels</small></h3>
    <div className="tr-seg">{['',...opts.tower_types].map(t=><button key={t||'all'} className={tower===t?'on':''} onClick={()=>{setTower(t);setChosen(null)}}>{t?t[0].toUpperCase()+t.slice(1):'All towers'}</button>)}</div>
    <div className="tr-sets">
     {sets.length?<><label className="tr-set all"><input type="checkbox" checked={selectedIds.length===sets.length} onChange={e=>setChosen(e.target.checked?sets.map(s=>s.id):[])}/><span>All inspections</span><small>{sets.reduce((a,s)=>a+s.images,0)} images</small></label>
      {sets.map(s=><label key={s.id} className="tr-set"><input type="checkbox" checked={selectedIds.includes(s.id)} onChange={e=>setChosen(e.target.checked?[...selectedIds,s.id]:selectedIds.filter(x=>x!==s.id))}/>
       <span>INS-{String(s.id).padStart(4,'0')} · {s.label}<small>{s.site_code} · {s.tower_type}</small></span><small>{s.images} images</small></label>)}</>
     :<p className="muted">No QC-approved images{tower?` for ${tower} towers`:''} yet. Approve images in QC Review first: each approval writes the YOLO label file used here.</p>}
    </div>
    {dataset&&<div className="tr-data">
     <div><b>{usable}</b><small>images</small></div><div><b>{dataset.boxes}</b><small>boxes</small></div>
     <div><b>{dataset.split?.totals.train??0}{dataset.split&&dataset.split.totals.train_balanced!==dataset.split.totals.train&&<em> → {dataset.split.totals.train_balanced}</em>}</b><small>train{dataset.split&&dataset.split.totals.train_balanced!==dataset.split.totals.train?' (after balancing)':''}</small></div>
     <div><b>{dataset.split?.totals.val??0}</b><small>validation</small></div>
    </div>}
    {dataset?.split&&dataset.split.classes.some(c=>c.train_images+c.val_images)&&<div className="tr-split">
     <div className="tr-split-head"><b>Per-class split</b><small>{String(values.split_method)==='stratified'?'Stratified: each class gets its share of validation images':'Random split'}{values.balance==='repeat_factor'?' · rare classes repeated in training':''}</small></div>
     <table><thead><tr><th>Class</th><th>Train img</th><th>Val img</th><th>Val %</th><th>Train boxes</th><th>Val boxes</th><th title="Training images per epoch after rare-class balancing">Train img balanced</th></tr></thead>
      <tbody>{dataset.split.classes.filter(c=>c.train_images+c.val_images).map(c=>{const n=c.train_images+c.val_images,pct=Math.round(100*c.val_images/n),few=n<10;return <tr key={c.id} className={few?'few':''}>
       <td><code>{c.id}</code>{c.name}</td><td>{c.train_images}</td><td className={c.val_images?'':'bad'}>{c.val_images}</td><td>{pct}%</td><td>{c.train_boxes}</td><td>{c.val_boxes}</td>
       <td>{c.train_images_balanced}{c.train_images_balanced>c.train_images&&<small> ×{(c.train_images_balanced/Math.max(c.train_images,1)).toFixed(1)}</small>}</td></tr>})}</tbody></table>
     {dataset.split.classes_without_images.length>0&&<small className="muted">No approved images yet: {dataset.split.classes_without_images.join(', ')} (the model cannot learn these).</small>}
     {dataset.split.warnings.map(w=><div key={w} className="tr-warn"><AlertTriangle size={13}/>{w}</div>)}
    </div>}

    {opts.class_mismatch.length>0&&<div className="notice"><AlertTriangle size={15}/><span>The detection model's classes differ from the class list ({opts.class_names.length} classes): {opts.class_mismatch.slice(0,4).join('; ')}{opts.class_mismatch.length>4?' …':''}. Labels use the class list ids.</span></div>}
    <h3 className="tr-step"><i>3</i>Training parameters <small>changed values are highlighted; hover for help</small></h3>
    {GROUPS.map(g=>{const ps=opts.params.filter(p=>p.group===g);const n=ps.filter(p=>values[p.key]!==p.default).length;return <div key={g} className="tr-group">
     <button className="tr-group-head" onClick={()=>setOpen(o=>({...o,[g]:!o[g]}))}>{open[g]?<ChevronDown size={14}/>:<ChevronRight size={14}/>}{g}<small>{ps.length} settings{n?` · ${n} changed`:''}</small></button>
     {open[g]&&<div className="tr-params">{ps.map(p=><ParamInput key={p.key} p={p} value={values[p.key]??p.default} onChange={v=>setValues(x=>({...x,[p.key]:v}))}/>)}</div>}
    </div>})}

    <h3 className="tr-step"><i>4</i>Save as</h3>
    <input className="tr-wide" value={name} onChange={e=>setName(e.target.value)} placeholder={`${tower||'tower'}-finetune-<date>  (run folder name)`} maxLength={60}/>
    <button className="btn primary tr-start" disabled={!canManage||busy||active||!ready||usable<2||!sourceId} onClick={start}><Play size={15}/>{busy?'Starting…':active?'A run is in progress':'Start training'}</button>
    {!canManage&&<small className="muted">Starting a training run needs the manager role.</small>}
    {usable<2&&<small className="muted">Training needs at least 2 approved images.</small>}
   </section>

   <div className="tr-side">
    <ClassesPanel canEdit={canManage} onChanged={loadOptions}/>
    <section className="panel tr-runs">
     <div className="panel-head"><h2>Training runs</h2><span className="muted">{runs.length}</span></div>
     {runs.length?runs.map(r=><button key={r.id} className={'tr-run '+r.status+(selected===r.id?' on':'')} onClick={()=>setSelected(r.id)}>
      <div><b>{r.name}</b><span className={'tr-status '+r.status}>{r.status}</span></div>
      <small>{r.detail}</small>
      {ACTIVE.includes(r.status)&&<div className="tr-bar"><i style={{width:`${Math.max(2,r.progress)}%`}}/></div>}
     </button>):<p className="muted">No training runs yet.</p>}
    </section>

    {run&&<section className="panel tr-detail">
     <div className="panel-head"><h2>{run.name}</h2><span className={'tr-status '+run.status}>{run.status}</span></div>
     <dl>
      <dt>Source</dt><dd><code>{run.source_model}</code></dd>
      <dt>Data</dt><dd>{run.inspection_ids.length} inspection(s){run.tower_type?` · ${run.tower_type}`:''}{run.dataset?` · ${run.dataset.train} train / ${run.dataset.val} val images · ${run.dataset.boxes} boxes`:''}</dd>
      <dt>Classes</dt><dd>{run.class_names.join(', ')||'—'}</dd>
      <dt>Progress</dt><dd>{ACTIVE.includes(run.status)?`${run.stage} · epoch ${run.epoch}/${run.epochs} · ${run.progress}%`:run.detail}</dd>
      <dt>Started by</dt><dd>{run.created_by||'—'} · {new Date(run.created_at).toLocaleString()}</dd>
      {run.activated_as.flatMap((a,i)=>[<dt key={'t'+i}>In use</dt>,<dd key={'d'+i}>{a.tower_type} detection model since {new Date(a.at).toLocaleString()}{a.backup&&<small>previous model kept as {a.backup}</small>}</dd>])}
     </dl>
     {run.dataset?.skipped?.length?<div className="notice"><AlertTriangle size={15}/>{run.dataset.skipped.length} image(s) skipped: {run.dataset.skipped.slice(0,3).join('; ')}</div>:null}
     {run.metrics&&<div className="tr-metrics">{([['mAP50','mAP50'],['mAP50_95','mAP50-95'],['precision','Precision'],['recall','Recall']] as [keyof Row,string][]).map(([k,l])=><div key={k}><b>{fmt(run.metrics![k] as number|null)}</b><small>{l} · best epoch {run.best_epoch}</small></div>)}</div>}
     {chart.length>0&&<div className="tr-charts">
      <div><h4>Validation accuracy</h4><ResponsiveContainer width="100%" height={180}><LineChart data={chart}><CartesianGrid stroke="#eef2f5"/><XAxis dataKey="epoch" fontSize={10}/><YAxis domain={[0,1]} fontSize={10}/><Tooltip/><Legend wrapperStyle={{fontSize:10}}/>
       <Line dataKey="mAP50" stroke="#1769aa" dot={false} isAnimationActive={false}/><Line dataKey="mAP50_95" name="mAP50-95" stroke="#16835a" dot={false} isAnimationActive={false}/><Line dataKey="precision" stroke="#c98a12" dot={false} strokeDasharray="4 3" isAnimationActive={false}/><Line dataKey="recall" stroke="#8a5cc2" dot={false} strokeDasharray="4 3" isAnimationActive={false}/></LineChart></ResponsiveContainer></div>
      <div><h4>Loss</h4><ResponsiveContainer width="100%" height={180}><LineChart data={chart}><CartesianGrid stroke="#eef2f5"/><XAxis dataKey="epoch" fontSize={10}/><YAxis fontSize={10}/><Tooltip/><Legend wrapperStyle={{fontSize:10}}/>
       <Line dataKey="train_box_loss" name="train box" stroke="#1769aa" dot={false} isAnimationActive={false}/><Line dataKey="val_box_loss" name="val box" stroke="#1769aa" strokeDasharray="4 3" dot={false} isAnimationActive={false}/><Line dataKey="train_cls_loss" name="train cls" stroke="#c6463b" dot={false} isAnimationActive={false}/><Line dataKey="val_cls_loss" name="val cls" stroke="#c6463b" strokeDasharray="4 3" dot={false} isAnimationActive={false}/></LineChart></ResponsiveContainer></div>
     </div>}
     <div className="tr-actions">
      {ACTIVE.includes(run.status)&&<button className="btn danger" disabled={!canManage} onClick={()=>act(`/api/v1/training/runs/${run.id}/cancel`,{method:'POST'},run.status==='running'?'Stopping after the current epoch; the weights so far are kept.':'Run cancelled.')}><Square size={14}/>{run.status==='cancelling'?'Force stop':'Stop'}</button>}
      {run.best_path&&<>
       <button className="btn primary" onClick={()=>download(`/api/v1/training/runs/${run.id}/files/weights/best.pt`,`${run.name}_best.pt`).then(()=>toast.success('best.pt downloaded')).catch(e=>toast.error('Download failed',e))}><Download size={14}/>best.pt</button>
       {run.last_path&&<button className="btn outline" onClick={()=>download(`/api/v1/training/runs/${run.id}/files/weights/last.pt`,`${run.name}_last.pt`).then(()=>toast.success('last.pt downloaded')).catch(e=>toast.error('Download failed',e))}><Download size={14}/>last.pt</button>}
       {run.files.some(f=>f.endsWith('/results.csv'))&&<button className="btn outline" onClick={()=>download(`/api/v1/training/runs/${run.id}/files/results.csv`,`${run.name}_results.csv`).then(()=>toast.success('results.csv downloaded')).catch(e=>toast.error('Download failed',e))}><Download size={14}/>results.csv</button>}
      </>}
     </div>
     {run.best_path&&canManage&&<div className="tr-actions">
      {opts.tower_types.map(t=><button key={t} className="btn outline" onClick={()=>{if(confirm(`Use ${run.name}/best.pt as the ${t} detection model? The current ${t}.pt is kept as a backup.`))act(`/api/v1/training/runs/${run.id}/activate`,json('POST',{tower_type:t}),`${run.name} is now the ${t} detection model.`)}}><Upload size={14}/>Use for {t} detection</button>)}
     </div>}
     <div className="tr-actions">
      <button className="btn outline" onClick={()=>reuse(run)}><RotateCcw size={14}/>Reuse settings</button>
      {run.best_path&&<button className="btn outline" onClick={()=>continueFrom(run)}><Cpu size={14}/>Fine-tune further from this</button>}
      {!ACTIVE.includes(run.status)&&canManage&&<button className="btn outline danger" onClick={()=>{if(confirm(`Delete ${run.name} and its folder (weights, dataset copy, plots)?`))act(`/api/v1/training/runs/${run.id}?files=true`,{method:'DELETE'},`${run.name} deleted.`).then(()=>setSelected(null))}}><Trash2 size={14}/>Delete</button>}
     </div>
     {run.files.filter(f=>/\.(png|jpg)$/i.test(f)).length>0&&<div className="tr-plots">{run.files.filter(f=>/\.(png|jpg)$/i.test(f)).map(f=>{const rel=f.split('/').slice(2).join('/');return <figure key={f}><AuthImage path={`/api/v1/training/runs/${run.id}/files/${rel}`} alt={rel}/><figcaption>{rel}</figcaption></figure>})}</div>}
    </section>}
   </div>
  </div>
 </div>
}
