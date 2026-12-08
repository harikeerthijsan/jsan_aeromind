import {useEffect,useState} from 'react';
import {AlertTriangle,ChevronDown,Download,RadioTower,Wand2,X} from 'lucide-react';
import {cadSources,downloadStructureChanges,modelStructures,refitStructures,updateStructure,Site,StructureChange,StructureView,ModelStructures,PhotoType,CadSource} from './api';
import type {Model3D} from './Reconstruction';
import {CAD_COLOURS} from './StructureLayer';

// Structures fitted in a point-cloud model, LiDAR or photo-built (backend app/structure_fit.py): Generate CAD and the 3D Twin's
// list on the left, the inspector on the right, and what changed since the previous survey (app/structure_compare.py).

const WORKING=['preparing','queued','running'];
/** The model's fitted structures, polled while a fit is being prepared, queued or running; generate(source) starts one. */
export function useStructures(model:Model3D|undefined){
 const lidar=!!model;  // any model: a photo model's CAD is generated from its dense cloud
 const [data,setData]=useState<ModelStructures|null>(null),[error,setError]=useState(''),[kick,setKick]=useState(0);
 useEffect(()=>{let live=true,timer=0;setData(null);setError('');if(!model||!lidar)return;
  const load=()=>modelStructures(model.id).then(d=>{if(!live)return;setData(d);if(WORKING.includes(d.state?.state||''))timer=window.setTimeout(load,10000)})
   .catch(e=>live&&setError(String((e as Error).message||e)));
  load();return()=>{live=false;clearTimeout(timer)}},[model?.id,kick]);
 async function generate(modelId:number){setError('');
  try{await refitStructures(modelId);if(modelId===model?.id)setData(d=>d&&{...d,state:{state:'queued',at:new Date().toISOString()}});setKick(k=>k+1)}catch(e){setError(String((e as Error).message||e))}}
 return {lidar,data,error,generate,reload:()=>setKick(k=>k+1)};
}
export type StructuresState=ReturnType<typeof useStructures>;

const COMPASS=['N','NE','E','SE','S','SW','W','NW'];
export const compass=(deg:number)=>COMPASS[Math.round(((deg%360)+360)%360/45)%8];
const m2=(v?:number|null)=>v==null?'—':`${v.toFixed(2)} m`,mm=(v?:number|null)=>v==null?'—':`${Math.round(v*1000)} mm`;
const statusBadge=(s:string)=>s==='ok'?'good':s==='partial'?'fair':'poor';
const statusLabel=(s:string)=>s==='ok'?'Measured':s==='partial'?'Partly seen':'Not fitted';
const ITEM:Record<string,string>={height:'Height','shaft.d_base':'Shaft Ø at base','shaft.d_top':'Shaft Ø at top','lean':'Lean','lean.mm_per_m':'Lean','lean.direction_deg':'Lean direction',
 shroud:'Shroud','shroud.z0':'Shroud bottom','shroud.z1':'Shroud top','shroud.d':'Shroud Ø',collar:'Collar',attachment:'Equipment / bracket',run:'Pegs or cable',structure:'Structure',
 antenna:'Antenna','antenna.bearing':'Antenna position','antenna.z0':'Antenna bottom','antenna.z1':'Antenna top',
 ladder:'Ladder','ladder.z0':'Ladder bottom','ladder.z1':'Ladder top',rru:'RRU','rru.bearing':'RRU position','rru.z0':'RRU bottom','rru.z1':'RRU top',
 cabinet:'Cabinet','cabinet.center':'Cabinet position','cabinet.width':'Cabinet width','cabinet.length':'Cabinet length','cabinet.height':'Cabinet height'};
export const changeCount=(v:StructureView)=>v.changes.filter(c=>c.kind!=='not_comparable').length;

function part(c:StructureChange,v:unknown){  // an added or removed part, described by where it is
 if(Array.isArray(v))return `${v[0].toFixed(1)} m E, ${v[1].toFixed(1)} m N of the pole`;  // a cabinet's position
 const p=v as {z0?:number;z1?:number;bearing?:number;kind?:string;projection?:number;d?:number;size?:number[];center?:number[]}|null;if(!p)return '—';
 if(c.item==='cabinet'&&p.size&&p.center)return `${p.size[0].toFixed(1)} × ${p.size[1].toFixed(1)} × ${p.size[2].toFixed(1)} m, ${p.center[0].toFixed(1)} E ${p.center[1].toFixed(1)} N`;
 if(c.item==='collar')return `at ${p.z0!.toFixed(2)} m, +${Math.round((p.projection||0)*100)} cm`;
 if(c.item==='run')return `${p.kind} at ${Math.round(p.bearing||0)}° ${compass(p.bearing||0)}, ${p.z0!.toFixed(1)}–${p.z1!.toFixed(1)} m`;
 if(c.item==='shroud')return `${p.z0!.toFixed(2)}–${(p.z1??0).toFixed(2)} m, Ø${(p.d||0).toFixed(2)} m`;
 if(c.item==='ladder'||c.item==='rru')return `${Math.round(p.bearing||0)}° ${compass(p.bearing||0)}, ${p.z0!.toFixed(1)}–${(p.z1??0).toFixed(1)} m`;
 if(c.item==='antenna')return `${Math.round(p.bearing||0)}° ${compass(p.bearing||0)}, ${p.z0!.toFixed(1)}–${(p.z1??0).toFixed(1)} m`;
 return p.z0!=null?`${p.z0.toFixed(1)}–${(p.z1??p.z0).toFixed(1)} m`:'—';
}
function value(c:StructureChange,v:unknown){
 if(typeof v!=='number')return part(c,v);
 return c.unit==='deg'?`${Math.round(v)}° ${compass(v)}`:c.unit==='mm/m'?`${v.toFixed(1)} mm/m`:c.item.startsWith('shaft.d')?mm(v):m2(v);
}
function delta(c:StructureChange){
 if(c.delta==null)return '';const s=c.delta>0?'+':'';
 return c.unit==='deg'?`${s}${Math.round(c.delta)}°`:c.unit==='mm/m'?`${s}${c.delta.toFixed(1)} mm/m`:c.item.startsWith('shaft.d')?`${s}${Math.round(c.delta*1000)} mm`:`${s}${(c.delta*100).toFixed(0)} cm`;
}
function threshold(c:StructureChange){
 if(c.threshold==null)return '';return c.unit==='deg'?`> ${c.threshold}°`:c.unit==='mm/m'?`> ${c.threshold} mm/m`:c.item.startsWith('shaft.d')?`> ${Math.round(c.threshold*1000)} mm`:`> ${Math.round(c.threshold*100)} cm`;
}
/** Confirmed by the photos (their detections placed in 3D on this model), or known only from the shape in the scan. */
const Seen=({t}:{t?:PhotoType})=>!t?null:t.source==='photos'?<span className="badge good structure-seen" title="The inspection's photo detections of this class sit on it">✓ photos ({t.detections})</span>
 :<span className="badge structure-seen" title="Recognised from its shape in the scan; no photo detection confirms it yet">shape only</span>;
const kindColour=(k:string)=>k==='changed'?CAD_COLOURS.changed:k==='added'?CAD_COLOURS.added:k==='removed'?CAD_COLOURS.removed:'#7b8d9b';

export function StructureList({st,site,model,selected,onSelect,onModel,readOnly}:{st:StructuresState;site:Site|null;model:Model3D|undefined;selected:number|null;onSelect:(id:number)=>void;onModel:(id:number)=>void;readOnly:boolean}){
 const d=st.data,state=d?.state?.state,views=d?.structures||[];
 const [choices,setChoices]=useState<CadSource[]|null>(null),[note,setNote]=useState(''),[asking,setAsking]=useState(false);
 useEffect(()=>{setChoices(null);setNote('')},[model?.inspection_id]);
 async function generate(){if(!model)return;setAsking(true);setNote('');setChoices(null);
  try{const rows=await cadSources(model.inspection_id),ready=rows.filter(r=>r.ready);
   if(!ready.length)setNote(rows[0]?.note?`The photo model is not ready: ${rows[0].note}.`:'No point cloud yet: upload a LAS file, or build the photo model with Dense.');
   else if(ready.length===1)start(ready[0]);else setChoices(ready)}
  catch(e){setNote(String((e as Error).message||e))}finally{setAsking(false)}}
 function start(c:CadSource){setChoices(null);if(c.model_id!==model?.id)onModel(c.model_id);st.generate(c.model_id)}
 return <details className="twin-explorer-section twin-structures-section" open>
  <summary><span>Structures</span><b>{views.length}</b><ChevronDown size={14}/></summary>
  <div className="twin-section-body">
   {state==='preparing'&&<div className="twin-placing"><span className="twin-spinner"/>Detecting scale and map position from the photos…<small>From the photos' GPS / RTK positions, on the GPU worker; the CAD is generated next</small></div>}
   {state==='needs_scale'&&<div className="twin-placing idle">Set the model's scale to generate its CAD<small>{d?.state?.error} · Use Measure → calibrate with a known length (e.g. an antenna's height); the CAD is then generated in metres for this model only.</small></div>}
   {state==='queued'&&<div className="twin-placing"><span className="twin-spinner"/>Fitting queued<small>Runs on the GPU worker; it waits while the worker is offline</small></div>}
   {state==='running'&&<div className="twin-placing"><span className="twin-spinner"/>Fitting the structures…<small>A few minutes for a large survey</small></div>}
   {state==='failed'&&<div className="det-error">Fitting failed: {d?.state?.error}</div>}
   {!state&&d&&<div className="twin-placing idle">No CAD for this model yet.</div>}
   {choices&&<div className="cad-sources"><b>Generate CAD from which point cloud?</b>{choices.map(c=><button key={c.model_id} className="cad-source" onClick={()=>start(c)}>
     <span>{c.label}</span><small>{c.points?`${(c.points/1e6).toFixed(1)} M points · `:''}{c.metric?'in metres':'scale will be detected'} · {c.on_map?'on the map':c.source==='photos'&&c.note?.startsWith('scale and map')?'map position will be detected':'this model only'}</small></button>)}
    <button className="btn outline" onClick={()=>setChoices(null)}>Cancel</button></div>}
   {note&&<div className="twin-placing idle">{note}</div>}
   {state==='done'&&!views.length&&<div className="twin-placing idle">No monopole found in this model<small>{/lattice/i.test(site?.tower_type||'')?`The site is recorded as a lattice tower: only monopoles are modelled so far.`:'Only monopoles are modelled so far (not lattice towers), and a pole needs points along at least 6 m of its height.'}</small></div>}
   {st.error&&<p className="det-error">{st.error}</p>}
   {views.length>0&&<div className="twin-scroll-list">{views.map(v=>{const n=changeCount(v);
    return <button key={v.structure.id} className={'tree-asset '+(selected===v.structure.id?'chosen':'')} onClick={()=>onSelect(v.structure.id)}>
     <i className={'dot '+(v.fit.status==='ok'?'good':v.fit.status==='partial'?'fair':'poor')}/>
     <div><b>{v.structure.label}</b><small>{v.fit.status==='failed'?'not fitted as a monopole':`${v.fit.params.height.toFixed(2)} m · ${statusLabel(v.fit.status).toLowerCase()}`}{v.previous?` · ${n?`${n} change${n===1?'':'s'}`:'no changes'}`:''}</small></div>
     {n>0&&<span className="structure-change-count">{n}</span>}</button>})}
    {d?.not_found.map(x=><div key={x.structure.id} className="tree-asset structure-missing"><i className="dot poor"/><div><b>{x.structure.label}</b><small>not found in this survey</small></div></div>)}
   </div>}
   <div className="structure-actions">
    {!readOnly&&<button className="btn outline" onClick={generate} disabled={asking||WORKING.includes(state||'')} title="Fit the CAD model to this inspection's point cloud (LAS or photo-built)"><Wand2 size={13}/>Generate CAD</button>}
    {site&&views.length>0&&<button className="btn outline" onClick={()=>downloadStructureChanges(site.id,site.code).catch(()=>{})}><Download size={13}/>Change table</button>}
   </div>
  </div>
 </details>;
}

export function StructureInspector({view,readOnly,onClose,onRenamed}:{view:StructureView;readOnly:boolean;onClose:()=>void;onRenamed:()=>void}){
 const {structure:s,fit,previous}=view,p=fit.params;
 const [label,setLabel]=useState(s.label),[saving,setSaving]=useState(false),[error,setError]=useState('');
 useEffect(()=>{setLabel(s.label);setError('')},[s.id,s.label]);
 async function rename(){if(!label.trim()||label.trim()===s.label)return;setSaving(true);setError('');try{await updateStructure(s.id,{label:label.trim()});onRenamed()}catch(e){setError(String((e as Error).message||e))}finally{setSaving(false)}}
 const lean=p.lean,changes=view.changes;
 return <>
  <div className="panel-head"><h2>Structure</h2><span className={'badge '+statusBadge(fit.status)}>{statusLabel(fit.status)}</span><button className="structure-close" onClick={onClose} title="Back to the model"><X size={15}/></button></div>
  <div className="twin-candidate-icon"><RadioTower size={38}/></div><div className="tiny-label">{fit.status==='failed'?'NOT FITTED':'MONOPOLE'} · FITTED FROM LIDAR</div>
  {readOnly?<h2>{s.label}</h2>:<form className="structure-rename" onSubmit={e=>{e.preventDefault();rename()}}><input value={label} maxLength={80} onChange={e=>setLabel(e.target.value)} aria-label="Structure name"/>{label.trim()!==s.label&&<button className="btn primary" disabled={saving||!label.trim()}>Save</button>}</form>}
  {error&&<p className="det-error">{error}</p>}
  {fit.note&&<div className="notice"><AlertTriangle size={15}/>{fit.note}</div>}
  {fit.status!=='failed'&&<>
   <div className="info"><small>Height</small><b>{m2(p.height)}</b></div>
   {p.shaft&&<div className="info"><small>Shaft Ø base → top</small><b>{mm(p.shaft.d_base)} → {mm(p.shaft.d_top)}</b></div>}
   {lean&&<div className="info"><small>Lean</small><b>{lean.mm_per_m.toFixed(1)} mm/m toward {compass(lean.direction_deg)} ({Math.round(lean.direction_deg)}°){lean.uncertain?' · uncertain':''}</b></div>}
   {p.head?.kind==='antennas'&&<div className="info"><small>Head</small><b>open, {p.antennas?.length||0} antenna{p.antennas?.length===1?'':'s'} · {p.head.z0.toFixed(2)}–{(p.head.z1??0).toFixed(2)} m</b></div>}
   {p.antennas?.map((a,i)=><div key={i} className="info"><small>Antenna {i+1}</small><b>at {Math.round(a.bearing)}° {compass(a.bearing)} · {a.z0.toFixed(2)}–{a.z1.toFixed(2)} m · {a.distance.toFixed(2)} m out</b></div>)}
   {p.antennas?.some(a=>a.facing==='assumed_radial')&&<p className="muted structure-facing-note">Antennas are placed where they sit round the pole; which way each one faces is not measured yet, so they are drawn facing straight out at a standard 0.45 × 0.20 m.</p>}
   {p.shroud&&<div className="info"><small>Shroud</small><b>{p.shroud.z0.toFixed(2)}–{(p.shroud.z1??0).toFixed(2)} m, Ø{p.shroud.d.toFixed(2)} m</b></div>}
   <div className="info"><small>Ladders</small><b>{p.ladders?.length?'':'none'}</b></div>
   {p.ladders?.map((x,i)=><div key={i} className="info"><small>Ladder {i+1}</small><b>at {Math.round(x.bearing)}° {compass(x.bearing)} · {x.z0.toFixed(1)}–{x.z1.toFixed(1)} m · {Math.round(x.width*100)} cm wide, rungs every {Math.round(x.rung_pitch*100)} cm <Seen t={x.type}/></b></div>)}
   <div className="info"><small>RRUs</small><b>{p.rrus?.length?`${p.rrus.length}`:'none'}</b></div>
   {p.rrus?.map((x,i)=><div key={i} className="info"><small>RRU {i+1}</small><b>at {Math.round(x.bearing)}° {compass(x.bearing)} · {x.z0.toFixed(2)}–{x.z1.toFixed(2)} m · {Math.round(x.width*100)} × {Math.round(x.depth*100)} cm <Seen t={x.type}/></b></div>)}
   <div className="info"><small>Cabinets</small><b>{p.cabinets?.length?`${p.cabinets.length}`:'none'}</b></div>
   {p.cabinets?.map((x,i)=><div key={i} className="info"><small>Cabinet {i+1}</small><b>{x.size[0].toFixed(1)} × {x.size[1].toFixed(1)} m, {x.size[2].toFixed(1)} m tall · {Math.hypot(x.center[0],x.center[1]).toFixed(1)} m {compass(Math.atan2(x.center[0],x.center[1])*180/Math.PI)} of the pole <Seen t={x.type}/></b></div>)}
   <div className="info"><small>Collars</small><b>{p.collars?.length?p.collars.map(c=>`${c.z0.toFixed(2)} m`).join(', '):'none'}</b></div>
   <div className="info"><small>Equipment / brackets</small><b>{p.attachments?.length?p.attachments.map(a=>`${a.z0.toFixed(1)}–${a.z1.toFixed(1)} m`).join(', '):'none'}</b></div>
   <div className="info"><small>Pegs / cables</small><b>{p.runs?.length?p.runs.map(r=>`${compass(r.bearing)} ${r.z0.toFixed(1)}–${r.z1.toFixed(1)} m`).join(', '):'none'}</b></div>
   {p.shaft&&p.coverage&&<div className="info"><small>Fit quality</small><b>{p.shaft.rms_mm} mm RMS · {p.coverage.seen_around_pct}% seen all round</b></div>}
   <div className="info"><small>Position (E, N)</small><b>{s.easting.toFixed(2)}, {s.northing.toFixed(2)}</b></div>
  </>}
  <h4 className="det-sub">{previous?`Changes since ${previous.inspection_label} (${new Date(previous.date).toLocaleDateString()})`:'Changes'}</h4>
  {!previous&&<p className="muted">{view.previous_reason||'Nothing to compare with.'}</p>}
  {previous&&view.previous_reason&&<p className="muted">{view.previous_reason}</p>}
  {previous&&!changes.length&&<p className="muted">No change beyond what the measurement can tell apart.</p>}
  {changes.length>0&&<table className="structure-changes"><thead><tr><th>Item</th><th>Before</th><th>Now</th><th>Change</th></tr></thead><tbody>
   {changes.map((c,i)=><tr key={i}><td><i style={{background:kindColour(c.kind)}}/>{ITEM[c.item]||c.item}<small>{c.kind==='not_comparable'?'not comparable: uncertain in a survey':c.kind==='changed'?`counts ${threshold(c)}`:c.kind}</small></td>
    <td>{c.kind==='added'||c.kind==='not_comparable'?'—':value(c,c.previous)}</td><td>{c.kind==='removed'||c.kind==='not_comparable'?'—':value(c,c.current)}</td><td>{delta(c)}</td></tr>)}
  </tbody></table>}
 </>;
}
