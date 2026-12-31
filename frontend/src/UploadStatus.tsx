import {AlertTriangle,ArrowRight,CheckCircle2,Clock,RotateCcw,UploadCloud,X} from 'lucide-react';
import {Upload,isActive,percent,uploads,useUploads} from './uploads';

const mb=(n:number)=>n>=1e9?`${(n/1e9).toFixed(2)} GB`:n>=1e6?`${(n/1e6).toFixed(1)} MB`:`${Math.max(n?1:0,Math.round(n/1e3))} kB`;

/** One upload: its progress, or how it ended. `named`: say which inspection it is for (with a button to open it). */
export default function UploadStatus({u,named,go,onOpen}:{u:Upload;named?:boolean;go?:(page:string)=>void;onOpen?:(u:Upload)=>void}){
 const open=onOpen&&<button type="button" className="text-btn" onClick={()=>onOpen(u)}>Open <ArrowRight size={13}/></button>;
 if(!isActive(u))return <div className={'up-msg '+(u.state==='failed'?'error':u.warn?'warn':'ok')} role="status">{u.warn?<AlertTriangle size={16}/>:<CheckCircle2 size={16}/>}
  <span>{named&&<b>{u.title}: </b>}{u.note}</span>
  {u.state==='failed'&&<button type="button" className="text-btn" onClick={()=>uploads.resume(u.id)}><RotateCcw size={13}/> Upload the other {u.files.length-u.done}</button>}
  {u.detecting&&go&&<button type="button" className="text-btn" onClick={()=>go('processing')}>Follow processing <ArrowRight size={13}/></button>}
  {open}<button type="button" className="up-msg-x" onClick={()=>uploads.dismiss(u.id)} aria-label="Dismiss"><X size={14}/></button></div>;
 const pct=percent([u]),n=u.files.length;
 return <div className="up-progress">
  <div className="up-progress-head"><b>{u.state==='cancelling'?'Cancelling…':u.state==='waiting'?<><Clock size={13}/> Waiting for the upload before it</>:`Uploading ${n} file${n===1?'':'s'}`}{named&&<small>{u.title}</small>}</b><strong>{pct}%</strong></div>
  <div className="up-bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label={`Upload ${u.title}`}><i style={{width:pct+'%'}}/></div>
  <div className="up-progress-file"><span>{!named&&<>{u.active.slice(0,2).join(', ')}{u.active.length>2?` +${u.active.length-2}`:''}</>}</span><small>{mb(u.sent)} / {mb(u.bytes)}</small></div>
  <div className="up-progress-foot"><small>{u.done} uploaded · {n-u.done} to go</small><div className="up-row">{open}
   <button type="button" className="btn outline up-cancel" disabled={u.state==='cancelling'} onClick={()=>uploads.cancel(u.id)}><X size={14}/>Cancel upload</button></div></div>
  {!named&&<small className="muted">You can open other pages: the upload continues. Keep this browser tab open until it is finished. Cancelling removes the files of this batch that were already uploaded.</small>}</div>;
}

/** In the top bar of every page while something uploads (or stopped with an error): the progress; a click opens the upload. */
export function UploadPill({onOpen}:{onOpen:(u:Upload)=>void}){
 const all=useUploads(),busy=all.filter(isActive),failed=all.find(u=>u.state==='failed'),u=busy.find(x=>x.state!=='waiting')||busy[0]||failed;
 if(!u)return null;
 const pct=percent(busy),left=busy.reduce((a,x)=>a+x.files.length-x.done,0);
 return <button type="button" className={'up-pill'+(busy.length?'':' failed')} onClick={()=>onOpen(u)} title={busy.length?`${busy.map(x=>x.title).join('\n')}\nOpen the upload`:u.note}>
  {busy.length?<><UploadCloud size={15}/><span>Uploading · {left} left</span><b>{pct}%</b><i style={{width:pct+'%'}}/></>:<><AlertTriangle size={15}/><span>Upload stopped</span></>}</button>;
}
