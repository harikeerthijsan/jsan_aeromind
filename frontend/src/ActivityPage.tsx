import {useEffect,useRef,useState} from 'react';
import {Box,Camera,ClipboardList,Cpu,GraduationCap,RadioTower,RotateCcw,ShieldAlert,Trash2,Users} from 'lucide-react';
import {ReviewEvent,Site,request} from './api';
import {Changes,NOT_RECORDED,onDateTime} from './People';

type Page={events:ReviewEvent[];more:boolean;people:{id:number;name:string}[]};
const KINDS=[['','All activity'],['tower','Towers'],['inspection','Inspections'],['photo','Photo approvals'],['box3d,structure,model','3D boxes and models'],['defect,asset','Defects and assets'],['files','Deleted files'],['run,training','AI, 3D and training runs'],['user','Users']];
const ICON:Record<string,typeof Box>={tower:RadioTower,inspection:ClipboardList,photo:Camera,box3d:Box,structure:Box,model:Box,defect:ShieldAlert,asset:ShieldAlert,files:Trash2,run:Cpu,training:GraduationCap,user:Users};
const THING:Record<string,string>={tower:'tower',inspection:'inspection',photo:'photo',box3d:'3D box',structure:'structure',asset:'asset',defect:'defect',training:'training run',user:'user'};
const VERB:Record<string,string>={created:'Added',changed:'Changed',archived:'Archived',restored:'Restored',deleted:'Deleted',approved:'Approved',rejected:'Rejected',needs_evidence:'Asked for evidence on',needs_adjustment:'Marked for adjustment:',needs_review:'Reopened',moved:'Moved',started:'Started',cancelled:'Cancelled',activated:'Put into use:',inspected_by:'Changed'};
const plural=(w:string)=>w==='3D box'?'3D boxes':w+'s';
function title(e:ReviewEvent,n:number){
 const verb=VERB[e.action]||e.action.replaceAll('_',' '),label=(e.kind==='box3d'?e.label?.replaceAll('_',' '):e.label)||'';
 if(e.kind==='files')return `Deleted ${e.detail}`;
 if(e.kind==='model')return `${e.action==='scaled'?'Set the scale of':'Removed the scale of'} ${label}`;
 if(e.kind==='run')return `${verb} ${label}`;
 if(n>1)return `${verb} ${n} ${plural(THING[e.kind]||e.kind)}`;
 return `${verb} ${THING[e.kind]||e.kind} ${label||(e.target_id>0?'#'+e.target_id:'')}`.trim()}
/** Approving 200 boxes at once is 200 records but one line here. */
function group(events:ReviewEvent[]){const out:{e:ReviewEvent;n:number;labels:Map<string,number>}[]=[];
 for(const e of events){const g=out[out.length-1],l=(e.label||'').replaceAll('_',' ');
  if(g&&e.kind==='box3d'&&g.e.kind==='box3d'&&g.e.action===e.action&&g.e.user_id===e.user_id&&g.e.inspection_id===e.inspection_id&&g.e.after_user===e.after_user&&Math.abs(+new Date(g.e.at)-+new Date(e.at))<5000){g.n++;g.labels.set(l,(g.labels.get(l)||0)+1)}
  else out.push({e,n:1,labels:new Map([[l,1]])})}
 return out}

/** Everything people did, newest first. Managers and admins only. */
export default function ActivityPage({sites}:{sites:Site[]}){
 const [user,setUser]=useState(''),[site,setSite]=useState(''),[kind,setKind]=useState(''),[from,setFrom]=useState(''),[to,setTo]=useState('');
 const [data,setData]=useState<Page|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),run=useRef(0);
 async function load(more=false){const id=++run.current;setBusy(true);setError('');
  const p=new URLSearchParams();if(user)p.set('user_id',user);if(site)p.set('site_id',site);if(kind)p.set('kinds',kind);
  if(from)p.set('since',new Date(from+'T00:00').toISOString());if(to){const d=new Date(to+'T00:00');d.setDate(d.getDate()+1);p.set('until',d.toISOString())}
  if(more&&data?.events.length)p.set('before_id',String(data.events[data.events.length-1].id));
  try{const r=await request<Page>('/api/v1/activity?'+p);if(id===run.current)setData(d=>more&&d?{...r,events:[...d.events,...r.events]}:r)}
  catch(e){if(id===run.current)setError(String((e as Error).message||e))}finally{if(id===run.current)setBusy(false)}}
 useEffect(()=>{load()},[user,site,kind,from,to]);
 const filtered=!!(user||site||kind||from||to),rows=group(data?.events||[]);
 return <section className="panel act-page">
  <div className="act-filters">
   <label><span>Person</span><select value={user} onChange={e=>setUser(e.target.value)}><option value="">Everyone</option>{data?.people.map(p=><option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
   <label><span>Tower</span><select value={site} onChange={e=>setSite(e.target.value)}><option value="">All towers</option>{sites.map(s=><option key={s.id} value={s.id}>{s.code} · {s.name}</option>)}</select></label>
   <label><span>Type</span><select value={kind} onChange={e=>setKind(e.target.value)}>{KINDS.map(([v,l])=><option key={l} value={v}>{l}</option>)}</select></label>
   <label><span>From</span><input type="date" value={from} max={to||undefined} onChange={e=>setFrom(e.target.value)}/></label>
   <label><span>To</span><input type="date" value={to} min={from||undefined} onChange={e=>setTo(e.target.value)}/></label>
   {filtered&&<button className="text-btn" onClick={()=>{setUser('');setSite('');setKind('');setFrom('');setTo('')}}>Clear filters</button>}
   <button className="btn outline act-refresh" disabled={busy} onClick={()=>load()} aria-label="Refresh"><RotateCcw size={14}/></button></div>
  {error&&<div className="error">{error}</div>}
  {!data?!error&&<p className="muted act-empty">Loading…</p>:!rows.length?<p className="muted act-empty">{filtered?'Nothing matches these filters.':'Nothing recorded yet. Actions appear here from now on.'}</p>
  :<ul className="act-list">{rows.map(({e,n,labels})=>{const Icon=ICON[e.kind]||ClipboardList,where=[e.kind!=='tower'&&e.site_code,e.kind!=='inspection'&&e.inspection_label].filter(Boolean).join(' · ');
   return <li key={e.id}><span className={'act-icon'+(e.action==='deleted'||e.action==='rejected'?' danger':'')}><Icon size={16}/></span>
    <div><b>{title(e,n)}</b>{where&&<small>{where}</small>}{e.detail&&e.kind!=='files'&&<small>{e.detail.replaceAll('_',' ')}</small>}
     {n>1?<><small>{[...labels].map(([k,v])=>`${k} ×${v}`).join(', ')}</small>{e.after_user&&<div className="ev-after">Changed work by {e.after_user}</div>}</>:<Changes event={e}/>}</div>
    <span className="act-who"><b>{e.user_name||NOT_RECORDED}</b><small>{onDateTime(e.at)}</small></span></li>})}</ul>}
  {data?.more&&<button className="btn outline act-more" disabled={busy} onClick={()=>load(true)}>{busy?'Loading…':'Show older activity'}</button>}
 </section>;
}
