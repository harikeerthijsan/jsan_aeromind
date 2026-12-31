import {useEffect,useMemo,useRef,useState} from 'react';
import {AlertTriangle,ArrowRight,Box,CheckCircle2,Cpu,FileBox,Film,Image as ImageIcon,Plus,UploadCloud,X} from 'lucide-react';
import {Inspection,Media,Site,json,request} from './api';import {Upload,isActive,uploads,useUploads} from './uploads';import UploadStatus from './UploadStatus';import {toast} from './toast';
import PointCloudPanel,{PointCloudFile,buildFromPointCloud} from './PointCloudPanel';
import UploadedFiles from './UploadedFiles';import {InspectionDialog} from './People';
import './upload.css';

/** Media Upload: 1 photos & videos -> 2 point cloud (optional) -> 3 processing, for one chosen inspection.
 * The uploads themselves run in uploads.ts, so leaving this page does not stop them. */
const TYPES:Record<string,string>={'image/jpeg':'JPEG','image/png':'PNG','image/tiff':'TIFF','video/mp4':'MP4','video/quicktime':'MOV'};
const MAX=500*1024*1024;
type Msg={kind:'ok'|'warn'|'error';text:string;action?:{label:string;page:string}}|null;

function Step({n,title,hint,done,children}:{n:number;title:string;hint:string;done?:boolean;children:React.ReactNode}){
 return <section className={'up-step'+(done?' done':'')}><div className="up-step-head"><span className="up-step-no">{done?<CheckCircle2 size={16}/>:n}</span><div><h3>{title}</h3><small>{hint}</small></div></div><div className="up-step-body">{children}</div></section>}

export default function UploadPage({site,inspections,go,onChanged,focusId,onFocused,onOpen}:{site?:Site;inspections:Inspection[];go:(page:string)=>void;onChanged:()=>unknown;focusId:number|null;onFocused:()=>void;onOpen:(u:Upload)=>void}){
 const mine=useMemo(()=>inspections.filter(i=>i.site_id===site?.id).sort((a,b)=>b.id-a.id),[inspections,site?.id]);
 const [inspectionId,setInspectionId]=useState<number|null>(null),[creating,setCreating]=useState(false);
 const [loaded,setLoaded]=useState<{id:number;files:Media[]}|null>(null),[clouds,setClouds]=useState<PointCloudFile[]>([]);
 const [msg,setMsg]=useState<Msg>(null),[busy,setBusy]=useState(''),[drag,setDrag]=useState(false);
 const [auto,setAuto]=useState(()=>{try{return localStorage.getItem('aeromind.upload.auto')!=='false'}catch{return true}});
 const all=useUploads();
 const inspection=mine.find(i=>i.id===inspectionId)||mine[0];
 useEffect(()=>{setInspectionId((mine.find(i=>all.some(u=>u.inspectionId===i.id&&isActive(u)))||mine[0])?.id??null);setMsg(null)},[site?.id,mine.length]);
 useEffect(()=>{if(focusId!=null&&mine.some(i=>i.id===focusId)){setInspectionId(focusId);onFocused()}},[focusId,mine]);  // opened from the upload shown in the top bar
 // files are kept with the inspection they belong to: another tower's are never shown, not even while the new list loads or
 // when an answer for the inspection before arrives late
 const shownId=useRef(inspection?.id);shownId.current=inspection?.id;
 const loadMedia=()=>{const id=inspection?.id;if(id)request<Media[]>(`/api/v1/inspections/${id}/media`).then(files=>{if(shownId.current===id)setLoaded({id,files})}).catch(e=>{if(shownId.current===id){setLoaded({id,files:[]});toast.error('Could not load the uploaded files',e)}})};
 const ready=!!inspection&&loaded?.id===inspection.id,media=ready?loaded!.files:[];
 const current=all.find(u=>u.kind==='media'&&u.inspectionId===inspection?.id),uploading=!!current&&isActive(current),others=all.filter(u=>u.inspectionId!==inspection?.id);
 useEffect(()=>{loadMedia()},[inspection?.id,uploading]);
 const top=media.filter(m=>m.parent_media_id==null),photos=top.filter(m=>m.content_type.startsWith('image/')).length,videos=top.filter(m=>m.content_type.startsWith('video/')).length;
 const cloudFiles=clouds.filter(c=>c.role==='cloud');

 // the detection model: this inspection's choice, else the tower's structure type (Sites page)
 const [types,setTypes]=useState<Record<number,string>>({});
 const towerType:'lattice'|'monopole'=((inspection&&(types[inspection.id]||inspection.tower_type))||(site?.tower_type?.toLowerCase().startsWith('monopole')?'monopole':'lattice'))==='monopole'?'monopole':'lattice';
 async function setTower(t:'lattice'|'monopole'){if(!inspection||t===towerType)return;setBusy('tower');
  try{await request(`/api/v1/inspections/${inspection.id}/tower-type`,json('PATCH',{tower_type:t}));setTypes(m=>({...m,[inspection.id]:t}));toast.success(`Tower type set to ${t}`,`Detection uses the ${t} model`);onChanged()}
  catch(e){setMsg({kind:'error',text:String((e as Error).message||e)});toast.error('Could not change the tower type',e)}finally{setBusy('')}}


 function upload(list:FileList|File[]){
  if(!inspection||!site){setMsg({kind:'warn',text:'Create an inspection for this tower first.'});return}
  const all=Array.from(list),bad=all.filter(f=>!TYPES[f.type]||f.size>MAX),files=all.filter(f=>TYPES[f.type]&&f.size<=MAX);
  if(!files.length){if(all.length)setMsg({kind:'warn',text:`Nothing to upload: ${bad.map(f=>f.name).slice(0,3).join(', ')} ${bad.length>1?'are':'is'} not a supported photo/video or over 500 MB.`});return}
  setMsg(null);uploads.start({kind:'media',siteId:site.id,inspectionId:inspection.id,title:`${site.code} · ${inspection.label}`,files,skipped:bad.length,detect:auto})}

 async function runDetection(){if(!inspection)return;setBusy('detect');
  try{await request(`/api/v1/inspections/${inspection.id}/process?only_new=true`,{method:'POST'});setMsg({kind:'ok',text:'Detection started for the files that have not been processed yet.',action:{label:'Follow processing',page:'processing'}});toast.success('Detection started');onChanged()}
  catch(e){setMsg({kind:'warn',text:String((e as Error).message||e)});toast.error('Detection could not start',e)}finally{setBusy('')}}
 async function buildCloud(){if(!inspection)return;setBusy('cloud');
  try{await buildFromPointCloud(inspection.id);setMsg({kind:'ok',text:'3D model build from the point cloud started.',action:{label:'Open 3D Reconstruction',page:'reconstruction'}});toast.success('3D model build started');onChanged()}
  catch(e){setMsg({kind:'warn',text:String((e as Error).message||e)});toast.error('3D model build could not start',e)}finally{setBusy('')}}

 return <div className="up-grid">
  <div className="up-main">
   {others.length>0&&<section className="panel up-others"><h3>Uploads for other inspections</h3>{others.map(u=><UploadStatus key={u.id} u={u} named onOpen={onOpen}/>)}</section>}
   <section className="panel up-target">
    <div><small>Tower</small><b>{site?`${site.code} · ${site.name}`:'Select a tower above'}</b></div>
    <div className="up-target-ins"><small>Inspection</small>
     <div className="up-row"><select value={inspection?.id??''} onChange={e=>setInspectionId(+e.target.value)} disabled={!mine.length}>
       {mine.length?mine.map(i=><option key={i.id} value={i.id}>INS-{String(i.id).padStart(4,'0')} · {i.label}</option>):<option value="">No inspections yet</option>}</select>
      <button className="btn outline" disabled={!site} onClick={()=>setCreating(true)}><Plus size={14}/>New inspection</button></div>
     {creating&&site&&<InspectionDialog site={site} onClose={()=>setCreating(false)} onSaved={async x=>{await onChanged();setInspectionId(x.id)}}/>}</div>
    {inspection&&<div className="up-target-type"><small>Tower type</small>
     <div className="up-seg" role="radiogroup" aria-label="Tower type">{(['lattice','monopole'] as const).map(t=><button key={t} type="button" role="radio" aria-checked={towerType===t}
      className={towerType===t?'on':''} disabled={uploading||busy==='tower'} onClick={()=>setTower(t)}>{t==='lattice'?'Lattice':'Monopole'}</button>)}</div>
     <span className="up-type-note">Detection uses the {towerType} model</span></div>}
    <div className="up-counts"><span><ImageIcon size={14}/>{photos} photos</span><span><Film size={14}/>{videos} videos</span><span><FileBox size={14}/>{cloudFiles.length} point cloud{cloudFiles.length===1?'':'s'}</span></div>
   </section>

   <Step n={1} title="Photos & videos" hint="Drone photos and videos of the tower · JPEG, PNG, TIFF, MP4, MOV · up to 500 MB each" done={photos+videos>0&&!uploading}>
    {!uploading?<label className={'up-drop'+(drag?' drag':'')+(!inspection?' disabled':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);upload(e.dataTransfer.files)}}>
      <UploadCloud size={34}/><b>Drop photos and videos here, or click to choose</b><span>Several files at once · videos are split into still frames (every 30th) for review</span>
      <input type="file" multiple accept={Object.keys(TYPES).join(',')} disabled={!inspection} onChange={e=>{if(e.target.files)upload(e.target.files);e.target.value=''}}/></label>
    :<UploadStatus u={current!}/>}
    {current&&!uploading&&<UploadStatus u={current} go={go}/>}
    <label className="up-check"><input type="checkbox" checked={auto} disabled={uploading} onChange={e=>{setAuto(e.target.checked);try{localStorage.setItem('aeromind.upload.auto',String(e.target.checked))}catch{/* private mode */}}}/>
     <span><b>Run detection automatically after the upload</b><small>Only the newly uploaded files are processed{uploading?`. This upload: ${current.detect?'yes':'no'}`:''}.</small></span></label>
    {inspection&&site&&<UploadedFiles key={inspection.id} inspectionId={inspection.id} place={`${site.code} · INS-${String(inspection.id).padStart(4,'0')} ${inspection.label}`} loading={!ready} media={media} disabled={uploading} onChanged={()=>{loadMedia();onChanged()}}/>}
   </Step>

   <Step n={2} title="Point cloud (optional)" hint="A LiDAR scan or a point cloud from other software replaces the slow photo reconstruction" done={cloudFiles.length>0}>
    <PointCloudPanel siteId={site?.id??0} embedded hideBuild inspectionId={inspection?.id??null} inspectionLabel={inspection?.label} onFilesChange={setClouds}/>
   </Step>

   <Step n={3} title="Process" hint="Detect equipment in the photos, then build the 3D model">
    <div className="up-actions">
     <div className="up-action"><Cpu size={20}/><div><b>AI detection</b><small>Runs the YOLO model on photos and video frames not processed yet.</small></div>
      <button className="btn primary" disabled={!inspection||!top.length||uploading||busy==='detect'} onClick={runDetection}>{busy==='detect'?'Starting…':'Run detection'}</button></div>
     <div className="up-action"><Box size={20}/><div><b>3D model</b><small>{cloudFiles.length?`From the uploaded point cloud${photos>=3?`; the ${photos} photos are aligned to it for the 3D boxes`:''}.`:`${photos&&videos?'From the photos or the videos: chosen automatically, or by you, on the next page':videos?'From the video':'From the photos'} (COLMAP). Sparse in minutes, dense + mesh in up to an hour.`}</small></div>
      {cloudFiles.length?<button className="btn primary" disabled={uploading||busy==='cloud'} onClick={buildCloud}>{busy==='cloud'?'Starting…':'Build from point cloud'}</button>
       :<button className="btn outline" disabled={!inspection||photos+videos<1} onClick={()=>go('reconstruction')}>{photos&&videos?'Choose and build':videos?'Build from video':'Build from photos'} <ArrowRight size={14}/></button>}</div>
    </div>
   </Step>
   {msg&&<div className={'up-msg '+msg.kind}>{msg.kind==='ok'?<CheckCircle2 size={16}/>:<AlertTriangle size={16}/>}<span>{msg.text}</span>{msg.action&&<button className="text-btn" onClick={()=>go(msg.action!.page)}>{msg.action.label} <ArrowRight size={13}/></button>}<button className="up-msg-x" onClick={()=>setMsg(null)} aria-label="Dismiss"><X size={14}/></button></div>}
  </div>
  <aside className="panel up-side"><div className="panel-head"><h2>Capture checklist</h2></div>
   {['Full-tower establishing shots','Upper / middle / lower orbital passes','Close-up antenna and mount photos','Camera metadata and timestamps','GPS and calibrated poses, if available','Coverage for occluded/hidden sides'].map(x=><div className="checklist" key={x}><CheckCircle2 size={17}/>{x}</div>)}
   <div className="notice">Files are stored in the inspection's folder in cloud storage. Detection and 3D builds run on the GPU worker.</div></aside>
 </div>;
}
