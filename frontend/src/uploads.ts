import {useSyncExternalStore} from 'react';
import {Media,request,uploadChunked,uploadFile} from './api';
import {toast} from './toast';

/** Uploads of photos, videos and point clouds. They run here, outside any page, so opening another page never stops them;
 * pages only show them (UploadStatus.tsx). Reloading or closing the browser tab does end them: the browser asks first.
 * One batch per kind runs at a time, the next ones wait. */
export type UploadKind='media'|'pointcloud';
export type UploadState='waiting'|'running'|'cancelling'|'done'|'cancelled'|'failed';
export type Upload={id:number;kind:UploadKind;siteId:number;inspectionId:number;title:string;files:File[];skipped:number;detect:boolean;
 state:UploadState;active:string[];sent:number;bytes:number;done:number;note:string;warn:boolean;detecting:boolean};
type Job={u:Upload;sent:Map<File,number>;ids:Map<File,number>;active:Set<File>;ctl:AbortController};

const PARALLEL={media:4,pointcloud:1};  // one connection gets ~4.5 MB/s to the server (distance); four together ~13 MB/s. A point cloud already goes in 3 parts at a time
const TRIES=5;
let jobs:Job[]=[],shown:Upload[]=[],seq=0,owner:number|null=null,timer=0;
const listeners=new Set<()=>void>(),finished=new Set<()=>void>();
const running=(s:UploadState)=>s==='running'||s==='cancelling';
export const isActive=(u:Upload)=>u.state==='waiting'||running(u.state);
export const percent=(l:Upload[])=>{const b=l.reduce((a,u)=>a+u.bytes,0);return b?Math.min(100,Math.floor(l.reduce((a,u)=>a+u.sent,0)/b*100)):0};

function publish(){clearTimeout(timer);timer=0;
 for(const j of jobs)j.u={...j.u,active:[...j.active].map(f=>f.name),sent:[...j.sent.values()].reduce((a,b)=>a+b,0),done:j.ids.size};
 shown=jobs.map(j=>j.u);listeners.forEach(f=>f())}
const progress=()=>{if(!timer)timer=window.setTimeout(publish,200)};  // progress arrives many times a second
const set=(j:Job,v:Partial<Upload>)=>{j.u={...j.u,...v};publish()};

const plural=(n:number,what='file')=>`${n} ${what}${n===1?'':'s'}`;
const text=(e:unknown)=>e instanceof Error?e.message:String(e);

async function send(j:Job,f:File):Promise<number>{
 const {kind,inspectionId}=j.u,on=(n:number)=>{j.sent.set(f,Math.min(n,f.size));progress()};
 if(kind==='pointcloud')return (await uploadChunked<{id:number}>(inspectionId,kind,f,on,j.ctl.signal)).id;
 for(let attempt=1;;attempt++){
  try{return (f.size>32*1024*1024?await uploadChunked<Media>(inspectionId,kind,f,on,j.ctl.signal)  // videos in parts: one request must finish within the proxy's 5 minutes
   :await uploadFile<Media>(`/api/v1/inspections/${inspectionId}/media`,f,on,j.ctl.signal)).id}
  catch(e){const st=(e as {status?:number}).status??0;on(0);
   if(j.ctl.signal.aborted||attempt>=TRIES||(st>=400&&st<500))throw e;
   await new Promise(r=>setTimeout(r,1500*attempt*attempt))}}}  // nobody may be watching: ride out a short network drop

async function run(j:Job){
 set(j,{state:'running',note:'',warn:false});
 const todo=j.u.files.filter(f=>!j.ids.has(f));let next=0,failed:unknown=null;
 const worker=async()=>{while(next<todo.length&&!failed&&!j.ctl.signal.aborted){const f=todo[next++];j.active.add(f);progress();
  try{j.ids.set(f,await send(j,f));j.sent.set(f,f.size)}catch(e){j.sent.delete(f);failed=failed||e}finally{j.active.delete(f);progress()}}};
 await Promise.all(Array.from({length:Math.min(PARALLEL[j.u.kind],todo.length)},worker));
 if(!jobs.includes(j))return;  // signed out meanwhile
 const n=j.ids.size,where=j.u.title,skipped=j.u.skipped?` ${plural(j.u.skipped)} skipped (unsupported or over 500 MB).`:'';
 if(j.ctl.signal.aborted){  // cancelled: remove the files of this batch that were already stored
  const path=j.u.kind==='media'?'media':'pointclouds';
  const left=await Promise.all([...j.ids.values()].map(id=>request(`/api/v1/${path}/${id}`,{method:'DELETE'}).then(()=>0,()=>1)));
  const kept=left.reduce<number>((a,b)=>a+b,0);
  set(j,{state:'cancelled',warn:true,note:`Upload cancelled.${n?` ${plural(n-kept,'uploaded file')} removed.`:''}${kept?` ${kept} could not be removed.`:''}`});toast.info('Upload cancelled',where)}
 else if(failed){
  set(j,{state:'failed',warn:true,note:`Upload stopped: ${text(failed)}. ${n} of ${plural(j.u.files.length)} uploaded and kept.`});toast.error(`Upload stopped · ${where}`,failed)}
 else{let note=`${plural(n)} uploaded.${skipped}`,warn=false,detecting=false;
  if(j.u.detect)try{await request(`/api/v1/inspections/${j.u.inspectionId}/process?${[...j.ids.values()].map(i=>'media_ids='+i).join('&')}`,{method:'POST'});note=`${plural(n)} uploaded. Detection started for them.${skipped}`;detecting=true}
   catch(e){note=`${plural(n)} uploaded, but detection could not start: ${text(e)}.${skipped}`;warn=true}
  if(!jobs.includes(j))return;
  set(j,{state:'done',note,warn,detecting});toast[warn?'warn':'success'](`Upload finished · ${where}`,note)}
 finished.forEach(f=>f());pump()}

function pump(){for(const kind of ['media','pointcloud'] as const)
 if(!jobs.some(j=>j.u.kind===kind&&running(j.u.state))){const j=jobs.find(x=>x.u.kind===kind&&x.u.state==='waiting');if(j)run(j)}}

const find=(id:number)=>jobs.find(j=>j.u.id===id);
export const uploads={
 start(v:Pick<Upload,'kind'|'siteId'|'inspectionId'|'title'|'files'>&{skipped?:number;detect?:boolean}){
  // the new batch replaces the finished message of the one before it, for the same inspection
  jobs=jobs.filter(j=>isActive(j.u)||j.u.kind!==v.kind||j.u.inspectionId!==v.inspectionId);
  jobs.push({sent:new Map(),ids:new Map(),active:new Set(),ctl:new AbortController(),
   u:{skipped:0,detect:false,...v,id:++seq,state:'waiting',active:[],sent:0,bytes:v.files.reduce((a,f)=>a+f.size,0),done:0,note:'',warn:false,detecting:false}});
  publish();pump()},
 cancel(id:number){const j=find(id);if(!j)return;
  if(j.u.state==='waiting'&&!j.ids.size)set(j,{state:'cancelled',warn:true,note:'Upload cancelled.'});
  else if(j.u.state==='waiting'){j.ctl.abort();run(j)}
  else if(j.u.state==='running'){set(j,{state:'cancelling'});j.ctl.abort()}},
 /** Go on with the files a stopped upload did not get to. */
 resume(id:number){const j=find(id);if(j?.u.state==='failed'){j.ctl=new AbortController();set(j,{state:'waiting',note:'',warn:false});pump()}},
 dismiss(id:number){jobs=jobs.filter(j=>j.u.id!==id||isActive(j.u));publish()},
 active:()=>shown.some(isActive),
 /** Stop everything and forget it; files already stored are kept (signing out). */
 reset(){const old=jobs;jobs=[];old.forEach(j=>j.ctl.abort());publish()},
 /** Another person signed in on this page: they must not see or continue the uploads of the one before. */
 setUser(id:number){if(owner!==null&&owner!==id)uploads.reset();owner=id},
 onFinished(f:()=>void){finished.add(f);return()=>{finished.delete(f)}},
};
const subscribe=(f:()=>void)=>{listeners.add(f);return()=>{listeners.delete(f)}};
export const useUploads=()=>useSyncExternalStore(subscribe,()=>shown);

window.addEventListener('beforeunload',e=>{if(uploads.active())e.preventDefault()});
