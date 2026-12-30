import {useEffect,useState} from 'react';
import {AlertTriangle,CheckCircle2,CircleDashed,ClipboardCheck,Trash2,UserRound,X} from 'lucide-react';
import {Inspection,QcSummary,ReviewEvent,Site,json,request} from './api';
import {toast} from './toast';

/** Work saved before names were recorded has none. */
export const NOT_RECORDED='Not recorded';
const time=(v:string)=>new Date(/(Z|[+-]\d\d:?\d\d)$/.test(v)?v:v+'Z');// the local database sends UTC without saying so
export const onDate=(v?:string|null)=>v?time(v).toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'}):'';
export const onDateTime=(v?:string|null)=>v?time(v).toLocaleString(undefined,{day:'numeric',month:'short',year:'numeric',hour:'numeric',minute:'2-digit'}):'';
export const names=(list:{name:string|null}[])=>list.map(x=>x.name||NOT_RECORDED).join(', ');

export const qcLabel=(q:QcSummary)=>q.status==='done'?'QC done':q.status==='not_started'?'Not started':`In progress (${q.approved}/${q.images})`;
export function QcBadge({qc}:{qc:QcSummary}){
 const Icon=qc.status==='done'?CheckCircle2:qc.status==='in_progress'?ClipboardCheck:CircleDashed;
 return <span className={'qc-badge '+qc.status} title={`${qc.approved} of ${qc.images} images approved${qc.videos_waiting?` · ${qc.videos_waiting} video(s) not processed yet`:''}`}><Icon size={12}/>{qcLabel(qc)}</span>;
}
/** "Asha (30), Ravi (15) · 12 Dec 2026" */
export function QcBy({qc}:{qc:QcSummary}){
 if(!qc.reviewers.length)return null;
 return <small className="qc-by">by {qc.reviewers.map(r=>`${r.name||NOT_RECORDED}${qc.reviewers.length>1?` (${r.images})`:''}`).join(', ')} · {qc.status==='done'?'finished':'last'} {onDate(qc.last_at)}</small>;
}

/** What changed, a line each; a long list opens on demand. */
export function Changes({event}:{event:ReviewEvent}){
 const list=event.changes||[],[all,setAll]=useState(false),most=4;
 return <>{event.after_user&&<div className="ev-after">Changed work by {event.after_user}</div>}
  {list.length>0&&<ul className="ev-changes">{(all?list:list.slice(0,most)).map((c,i)=><li key={i}>{c}</li>)}{!all&&list.length>most&&<li className="more"><button className="text-btn" onClick={()=>setAll(true)}>Show {list.length-most} more</button></li>}</ul>}</>;
}
const TOWER:Record<string,string>={created:'Added',changed:'Changed',archived:'Archived',restored:'Restored'};
/** Who added and last changed the tower, with the full list of changes on demand. */
export function TowerHistory({site}:{site:Site}){
 const [events,setEvents]=useState<ReviewEvent[]|null>(null),[open,setOpen]=useState(false),[error,setError]=useState('');
 useEffect(()=>{setEvents(null);setOpen(false)},[site.id]);
 useEffect(()=>{if(!open)return;let live=true;setError('');request<ReviewEvent[]>(`/api/v1/sites/${site.id}/history`).then(e=>live&&setEvents(e)).catch(e=>live&&setError(String((e as Error).message||e)));return()=>{live=false}},[open,site.id,site.updated_at]);
 return <div className="tower-history"><span>Added by <b>{site.created_by||NOT_RECORDED}</b>{site.created_at?` · ${onDate(site.created_at)}`:''}</span>
  {site.updated_at&&<span>Last changed by <b>{site.updated_by||NOT_RECORDED}</b> · {onDateTime(site.updated_at)}</span>}
  <button className="text-btn" aria-expanded={open} onClick={()=>setOpen(!open)}>{open?'Hide changes':'Show changes'}</button>
  {open&&(error?<small className="ev-error">{error}</small>:!events?<small>Loading…</small>:!events.length?<small>No changes recorded yet. Changes are recorded from now on.</small>
   :<ul className="ev-list">{events.map(e=><li key={e.id}><b>{TOWER[e.action]||e.action}</b> by {e.user_name||NOT_RECORDED} · {onDateTime(e.at)}<Changes event={e}/></li>)}</ul>)}</div>;
}

type Contents={code:string;empty:boolean;busy:string|null;contents:Record<'photos'|'videos'|'frames'|'point_clouds'|'detections'|'approved_photos'|'approved_boxes'|'models'|'boxes_3d',number>};
const CONTENTS:[keyof Contents['contents'],string,string][]=[['photos','photo','photos'],['videos','video','videos'],['point_clouds','point cloud','point clouds'],['detections','AI detection','AI detections'],
 ['approved_photos','QC photo approval','QC photo approvals'],['approved_boxes','approved box','approved boxes'],['models','3D model','3D models'],['boxes_3d','3D box','3D boxes']];

/** Delete an inspection with everything in it. Shows what is lost first; one that is not empty needs its code typed. */
export function DeleteInspectionDialog({inspection,onClose,onDeleted}:{inspection:{id:number;label:string};onClose:()=>void;onDeleted:()=>unknown}){
 const [info,setInfo]=useState<Contents|null>(null),[typed,setTyped]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState('');
 useEffect(()=>{request<Contents>(`/api/v1/inspections/${inspection.id}/contents`).then(setInfo).catch(e=>setError(String((e as Error).message||e)))},[inspection.id]);
 useEffect(()=>{const k=(e:KeyboardEvent)=>{if(e.key==='Escape'&&!busy)onClose()};window.addEventListener('keydown',k);return()=>window.removeEventListener('keydown',k)},[onClose,busy]);
 const ready=!!info&&!info.busy&&!busy&&(info.empty||typed.trim().toUpperCase()===info.code);
 async function remove(){if(!ready||!info)return;setBusy(true);setError('');
  try{await request(`/api/v1/inspections/${inspection.id}?confirm=${encodeURIComponent(typed.trim())}`,{method:'DELETE'});toast.success('Inspection deleted',`${info.code} · ${inspection.label}`);onClose();await onDeleted()}
  catch(e){setError(String((e as Error).message||e));setBusy(false)}}
 return <div className="st-overlay" onMouseDown={e=>{if(e.target===e.currentTarget&&!busy)onClose()}}><form className="st-modal st-confirm" role="dialog" aria-label="Delete inspection" onSubmit={e=>{e.preventDefault();remove()}}>
  <div className="st-modal-head"><div className="st-modal-icon danger"><Trash2 size={18}/></div><div><h2>Delete inspection</h2><small>{info?`${info.code} · `:''}{inspection.label}</small></div><button type="button" className="st-icon-btn" onClick={onClose} disabled={busy} aria-label="Close"><X size={18}/></button></div>
  <div className="st-modal-body insp-form">
   {!info?!error&&<p>Checking what is in it…</p>:info.busy?<div className="error st-form-error"><AlertTriangle size={16}/>{info.busy}.</div>:info.empty?<p>This inspection is empty. Deleting it cannot be undone.</p>:<>
    <p>These are deleted for good, from storage and the database:</p>
    <ul className="insp-lost">{CONTENTS.filter(([k])=>info.contents[k]).map(([k,one,many])=><li key={k}><b>{info.contents[k].toLocaleString()}</b> {info.contents[k]===1?one:many}</li>)}</ul>
    {info.contents.approved_photos>0&&<p>Approved photos are also what new AI models are trained on.</p>}
    <label className="st-field"><span>Type {info.code} to confirm. This cannot be undone.</span><input autoFocus value={typed} onChange={e=>setTyped(e.target.value)} placeholder={info.code} autoComplete="off"/></label></>}
   {error&&<div className="error st-form-error"><AlertTriangle size={16}/>{error}</div>}</div>
  <div className="st-modal-foot"><button type="button" className="btn outline" onClick={onClose} disabled={busy}>Cancel</button><button type="submit" className="btn primary st-danger" disabled={!ready}>{busy?'Deleting…':'Delete inspection'}</button></div>
 </form></div>;
}

/** Create an inspection, or (with `inspection`) set who inspected the tower on site. */
export function InspectionDialog({site,inspection,onClose,onSaved}:{site?:Site;inspection?:Inspection;onClose:()=>void;onSaved:(x:Inspection)=>void|Promise<unknown>}){
 const [label,setLabel]=useState(inspection?.label||'Drone survey '+new Date().toLocaleDateString()),[by,setBy]=useState(inspection?.inspected_by||''),[busy,setBusy]=useState(false),[error,setError]=useState('');
 useEffect(()=>{const k=(e:KeyboardEvent)=>{if(e.key==='Escape')onClose()};window.addEventListener('keydown',k);return()=>window.removeEventListener('keydown',k)},[onClose]);
 async function save(){if(label.trim().length<2||busy)return;setBusy(true);setError('');
  try{const x=inspection?await request<Inspection>(`/api/v1/inspections/${inspection.id}`,json('PATCH',{inspected_by:by.trim()||null}))
    :await request<Inspection>('/api/v1/inspections',json('POST',{site_id:site!.id,label:label.trim(),inspected_by:by.trim()||null}));
   toast.success(inspection?'Inspected by saved':'Inspection created',x.label);onClose();await onSaved(x)}
  catch(e){setError(String((e as Error).message||e));setBusy(false)}}
 return <div className="st-overlay" onMouseDown={e=>{if(e.target===e.currentTarget)onClose()}}><form className="st-modal st-confirm" onSubmit={e=>{e.preventDefault();save()}}>
  <div className="st-modal-head"><div className="st-modal-icon"><UserRound size={18}/></div><div><h2>{inspection?'Inspected by':'New inspection'}</h2><small>{inspection?inspection.label:site?`${site.code} · ${site.name}`:''}</small></div><button type="button" className="st-icon-btn" onClick={onClose} aria-label="Close"><X size={18}/></button></div>
  <div className="st-modal-body insp-form">
   {!inspection&&<label className="st-field"><span>Inspection name *</span><input autoFocus maxLength={200} value={label} onChange={e=>setLabel(e.target.value)}/></label>}
   <label className="st-field"><span>Inspected by</span><input autoFocus={!!inspection} maxLength={160} value={by} onChange={e=>setBy(e.target.value)} placeholder="Drone pilot or field inspector (optional)"/></label>
   {!inspection&&<p>Your own name is saved automatically as the person who created it.</p>}
   {error&&<div className="error st-form-error"><AlertTriangle size={16}/>{error}</div>}</div>
  <div className="st-modal-foot"><button type="button" className="btn outline" onClick={onClose}>Cancel</button><button type="submit" className="btn primary" disabled={busy||label.trim().length<2}>{busy?'Saving…':inspection?'Save':'Create inspection'}</button></div>
 </form></div>;
}
