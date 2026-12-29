import {useEffect,useState} from 'react';
import {AlertTriangle,CheckCircle2,CircleDashed,ClipboardCheck,UserRound,X} from 'lucide-react';
import {Inspection,QcSummary,Site,json,request} from './api';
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
