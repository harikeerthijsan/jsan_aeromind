export const API = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8000' : '');  // production build: same origin as the page
export type AuthRole='viewer'|'inspector'|'manager'|'admin';
export type AuthUser={id:number;email:string;name:string;role:AuthRole;active:boolean;created_at:string;last_login:string|null;permissions:Permission[];custom_permissions:boolean};
export type Permission='inspect'|'manage'|'delete'|'train'|'activity';
/** null: anyone signed in; 'admin': administrators only. The server checks the same (backend app/auth.py). */
export const can=(u:AuthUser,need:Permission|'admin'|null)=>need===null||u.role==='admin'||(need!=='admin'&&u.permissions.includes(need));
const TOKEN_KEY='aeromind_session';
export const getAuthToken=()=>localStorage.getItem(TOKEN_KEY);
export function setAuthToken(token:string|null){if(token)localStorage.setItem(TOKEN_KEY,token);else localStorage.removeItem(TOKEN_KEY)}
export type Site={id:number;code:string;name:string;region:string;tower_type:string;height_m:number|null;status:string;latitude?:number|null;longitude?:number|null;operator?:string|null;address?:string|null;notes?:string|null;photo_key?:string|null;photo_latitude?:number|null;photo_longitude?:number|null;created_at?:string|null;created_by?:string|null;updated_by?:string|null;updated_at?:string|null};
/** The small copy of the drone photo that placed the tower. */
export const sitePhoto=(s:{photo_key?:string|null})=>s.photo_key?`${API}/uploads/${s.photo_key.replace(/\.jpg$/,'.preview.jpg')}`:'';
export type Inspection={id:number;site_id:number;label:string;status:string;created_at:string;tower_type?:string|null;created_by?:string|null;inspected_by?:string|null;uploads?:{name:string|null;files:number}[];qc?:QcSummary};  // tower_type: the detection model (lattice / monopole)
export type Asset={id:number;site_id:number;code:string;category:string;condition:string;identity_status:string;localization_status:string;x:number|null;y:number|null;z:number|null;description:string};
export type QcSummary={status:'not_started'|'in_progress'|'done';approved:number;images:number;videos_waiting:number;reviewers:{name:string|null;images:number;last_at:string}[];last_at:string|null};
export type Defect={id:number;asset_id:number;defect_type:string;proposed_grade:string;review_status:string;notes:string;reviewed_by?:string|null;reviewed_at?:string|null};
export type Job={id:number;inspection_id:number;status:string;stage:string;progress:number;detail:string;kind?:string;media_ids?:number[]|null;started_by?:string|null};
export type Media={id:number;inspection_id:number;filename:string;content_type:string;size_bytes:number;url:string;parent_media_id:number|null;frame_index:number|null;frame_time:number|null;processed?:boolean;uploaded_by?:string|null;uploaded_at?:string|null};
export type Detection={id:number;job_id:number;media_id:number;asset_id:number|null;frame_index:number;class_id:number;class_name:string;confidence:number;x1:number;y1:number;x2:number;y2:number;image_width:number;image_height:number;model_name:string;review_status:string};
export type Review={id:number;inspection_id:number;media_id:number;frame_index:number;status:string;workflow:string;job_id:number|null;box_count:number;notes:string;reviewed_at:string;reviewed_by?:string|null};
export type Annotation={id:number;review_id:number;media_id:number;detection_id:number|null;source:string;class_id:number;class_name:string;confidence:number|null;x1:number;y1:number;x2:number;y2:number;image_width:number;image_height:number;manufacturer:string|null;product_model:string|null;vendor_source:string|null;vendor_confidence:number|null;vendor_evidence:string|null;vendor_basis:string|null;condition_grade:string|null;condition_score:number|null;condition_defects:ConditionDefect[]|null;condition_source:string|null;condition_confidence:number|null;condition_verified:string|null;condition_summary:string|null};
/** One thing somebody did (backend app/history.py). `changes`: what changed, a line each; `after_user`: whose work it changed. */
export type ReviewEvent={id:number;kind:string;target_id:number;action:string;detail:string;user_id:number|null;user_name:string|null;at:string;label:string|null;changes:string[]|null;after_user:string|null;site_id:number|null;inspection_id:number|null;site_code?:string|null;inspection_label?:string|null};
export type MediaAnnotations={review:Review|null;annotations:Annotation[];history?:ReviewEvent[]};
export type ClassInfo={id:number;name:string};
export type VendorInfo={classes:string[];manufacturers:Record<string,string[]>;ai:{status:string;model:string|null;url:string};reference_dir:string;folder_references:Record<string,number>;reviewer_references:Record<string,number>;library_manufacturers:Record<string,string[]>};
export type VendorRef={manufacturer:string;model:string;view:string;status:string;page:string;notes:string;match:boolean;url:string};
export type ConditionDefect={type:string;severity:string;extent_percent:number;location:string;evidence:string;source?:string;confirmed?:boolean};
export type ConditionResult={grade:string;health_score:number|null;defects:ConditionDefect[];rust_percent:number;image_quality:string;confidence:number;summary:string;recommended_action:string;verified?:string;skipped?:boolean;model:string|null;seconds:number};
export type VendorCandidate={manufacturer:string;similarity:number;brands:string[];matching_features:string[]};
export type VendorSuggestion={candidates:VendorCandidate[];ambiguous:boolean;manufacturer:string;product_model:string|null;confidence:number;basis:string;evidence:string;features:Record<string,string>;reference_vendors:string[];visible_text:string;model:string;seconds:number};
export type DetectorInfo={status:string;model:string|null;imgsz:number;conf:number;device:string;vid_stride:number;loaded:boolean;classes?:Record<string,string>};
export type RegistrationCandidate={id:number;model_id:number;inspection_id:number;site_id:number;class_name:string;x:number;y:number;z:number;confidence:number;status:string;evidence_count:number;media_count:number;point_count:number;spread:number;detection_ids:number[];created_at:string;size_w?:number|null;size_h?:number|null;size_d?:number|null;yaw?:number|null;box_method?:string|null;box_points?:number|null;fit_iou?:number|null;reviewed_by?:string|null;reviewed_at?:string|null};
export async function request<T>(path:string, options:RequestInit={}):Promise<T>{
 const headers=new Headers(options.headers);const token=getAuthToken();if(token)headers.set('Authorization',`Bearer ${token}`);options={credentials:'include',...options};  // include: the session cookie for images/files in local dev
 const r=await fetch(API+path,{...options,headers});
 if(!r.ok){
  if(r.status===401&&!path.endsWith('/auth/login')){setAuthToken(null);window.dispatchEvent(new Event('aeromind-auth-expired'))}
  const raw=(await r.text()).slice(0,500);let detail=raw;try{detail=JSON.parse(raw).detail||raw}catch{/* plain-text API error */}
  throw Error(detail||`Request failed (${r.status})`)
 }
 return r.status===204?undefined as T:r.json();
}
export const json=(method:string,body:unknown):RequestInit=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
export async function download(path:string,filename:string){const headers=new Headers();const token=getAuthToken();if(token)headers.set('Authorization',`Bearer ${token}`);const r=await fetch(API+path,{headers,credentials:'include'});if(!r.ok)throw Error((await r.text()).slice(0,250));const url=URL.createObjectURL(await r.blob());const anchor=document.createElement('a');anchor.href=url;anchor.download=filename;document.body.appendChild(anchor);anchor.click();anchor.remove();URL.revokeObjectURL(url)}
/** Upload one file with byte progress and a way to cancel it (fetch has neither). Rejects with name 'AbortError' when cancelled. */
export function uploadFile<T>(path:string,file:File,onProgress:(loaded:number,total:number)=>void,signal?:AbortSignal):Promise<T>{
 const body=new FormData();body.append('file',file);return send<T>('POST',path,body,file.name,l=>onProgress(l,file.size),signal)}
function send<T>(method:string,path:string,body:XMLHttpRequestBodyInit,label:string,onProgress:(loaded:number)=>void,signal?:AbortSignal):Promise<T>{
 return new Promise((resolve,reject)=>{const x=new XMLHttpRequest();x.open(method,API+path);x.withCredentials=true;
  const t=getAuthToken();if(t)x.setRequestHeader('Authorization',`Bearer ${t}`);
  if(signal?.aborted){reject(Object.assign(Error('Upload cancelled'),{name:'AbortError'}));return}
  const abort=()=>x.abort();signal?.addEventListener('abort',abort,{once:true});
  x.upload.onprogress=e=>onProgress(e.loaded);
  x.onabort=()=>reject(Object.assign(Error('Upload cancelled'),{name:'AbortError'}));
  x.onerror=()=>{signal?.removeEventListener('abort',abort);reject(Object.assign(Error(`Network error while uploading ${label}`),{status:0}))};
  x.onload=()=>{signal?.removeEventListener('abort',abort);if(x.status>=200&&x.status<300)resolve(JSON.parse(x.responseText));
   else{let d=x.responseText;try{d=JSON.parse(d).detail}catch{/* plain text */}if(x.status===401)window.dispatchEvent(new Event('aeromind-auth-expired'));reject(Object.assign(Error(`${label}: ${d||x.status}`),{status:x.status}))}};
  x.send(body)})}
/** Large file in 32 MB parts (3 at a time, each retried): no single request comes near the hosting proxy's 5-minute
 * limit. kind 'media' (photo/video) or 'pointcloud'; resolves with the stored Media / PointCloudFile row. */
export async function uploadChunked<T>(inspectionId:number,kind:'media'|'pointcloud',file:File,onProgress:(loaded:number,total:number)=>void,signal?:AbortSignal):Promise<T>{
 const s=await request<{upload_id:string;part_size:number;parts:number}>(`/api/v1/inspections/${inspectionId}/chunked-uploads`,{...json('POST',{kind,filename:file.name,size:file.size,content_type:file.type}),signal});
 const sent=new Map<number,number>(),report=()=>onProgress([...sent.values()].reduce((a,b)=>a+b,0),file.size);
 let next=1,failed=false;
 const worker=async()=>{while(next<=s.parts&&!failed){const n=next++,blob=file.slice((n-1)*s.part_size,Math.min(file.size,n*s.part_size));
  for(let attempt=1;;attempt++){
   try{await send('PUT',`/api/v1/chunked-uploads/${s.upload_id}/parts/${n}`,blob,file.name,l=>{sent.set(n,l);report()},signal);sent.set(n,blob.size);report();break}
   catch(e){const st=(e as {status?:number}).status??0;sent.set(n,0);report();
    if((e as Error).name==='AbortError'||attempt>=5||(st>=400&&st<500&&st!==408&&st!==429)){failed=true;throw e}
    await new Promise(r=>setTimeout(r,1500*attempt*attempt))}}}};
 try{await Promise.all(Array.from({length:Math.min(3,s.parts)},worker));
  return await request<T>(`/api/v1/chunked-uploads/${s.upload_id}/complete`,{method:'POST'})}
 catch(e){request(`/api/v1/chunked-uploads/${s.upload_id}`,{method:'DELETE'}).catch(()=>{});throw e}}
// Structures: CAD models of the monopoles fitted in LiDAR models, compared between surveys (backend app/structure_fit.py)
export type StructureMember={ref:string;assumed?:boolean}&({type:'frustum';p0:number[];p1:number[];r0:number;r1:number}|{type:'ring';c:number[];axis:number[];r:number;h:number}|{type:'box';center:number[];size:number[];bearing:number}|{type:'polyline';points:number[][]}|{type:'plate';center:number[];size:number[];normal:number[];up:number[]});
export type StructureParams={height:number;shaft?:{z0:number;z1:number;d_base:number;d_top:number;rms_mm:number;slices:number};lean?:{mm_per_m:number;direction_deg:number;uncertain:boolean};
 shroud?:{z0:number;z1:number|null;d:number}|null;head?:{kind?:'antennas'|'shroud';z0:number;z1:number|null;rails?:number[];mast_d?:number|null;width?:number}|null;
 kind?:'monopole'|'lattice';legs?:number;twist_deg?:number;leg_lines?:{bearing:number;base:number[];top:number[];assumed_m:number}[];
 sections?:{z0:number;z1:number;face_w0:number;face_w1:number}[];panels?:{z0:number;z1:number;pattern:string;faces_seen:number;assumed:boolean}[];
 platforms?:{z:number;shape:string;width:number}[];equipment?:{class:string;bearing:number;z0:number;z1:number;size:number[];distance:number;type?:PhotoType}[];
 antennas?:{bearing:number;distance:number;z0:number;z1:number;width:number;depth:number;facing:'assumed_radial'|'measured';azimuth?:number}[];collars?:{z0:number;z1:number;projection:number}[];attachments?:{kind:string;z0:number;z1:number;bearing0:number;bearing1:number;depth:number}[];
 runs?:{kind:string;bearing:number;z0:number;z1:number;offset:number;spacing?:number}[];coverage?:{usable_slices_pct:number;seen_around_pct:number};
 ladders?:{bearing:number;z0:number;z1:number;width:number;offset:number;rung_pitch:number;type?:PhotoType}[];rrus?:{bearing:number;distance:number;z0:number;z1:number;width:number;depth:number;type?:PhotoType}[];
 cabinets?:{center:number[];size:number[];yaw:number;type?:PhotoType}[]};
/** Whether the inspection's photo detections, placed in 3D on this model, confirm a fitted item (worked out by the API on reading). */
export type PhotoType={source:'photos'|'shape';detections:number};
export type Structure={id:number;site_id:number;label:string;kind:string;easting:number;northing:number;crs:string|null;ground_z:number|null;created_at:string;retired_at:string|null};
export type StructureChange={item:string;kind:'changed'|'added'|'removed'|'not_comparable'|'check';at_m?:number;ref:string|null;previous_ref?:string;previous:unknown;current:unknown;delta:number|null;unit:string|null;threshold:number|null};
export type StructureView={structure:Structure;fit:{id:number;model_id:number;inspection_id:number;fitter_version:string;status:'ok'|'partial'|'failed';note:string|null;params:StructureParams;geometry:StructureMember[];
  source?:'lidar'|'photos';frame?:{to_viewer:number[][]}|null};
 previous:{fit_id:number;inspection_id:number;inspection_label:string;date:string;model_id:number;status:string;params:StructureParams;geometry:StructureMember[]|null}|null;previous_reason:string|null;changes:StructureChange[]};
export type TowerType='monopole'|'lattice'|'other';
export type FitState={state:'preparing'|'needs_scale'|'queued'|'running'|'done'|'failed';at:string;found?:number;error?:string;fitter_version?:string;step?:string;tower_type?:TowerType};
/** A point cloud Generate CAD can use: the inspection's newest LiDAR model and newest photo model (photo models are scaled and placed on the map first). */
export type CadSource={model_id:number;source:'lidar'|'photos';label:string;points:number|null;metric:boolean;on_map:boolean;ready:boolean;note:string|null;fit:FitState|null;tower_type:TowerType};
export const cadSources=(inspectionId:number)=>request<CadSource[]>(`/api/v1/inspections/${inspectionId}/cad-sources`);
/** The generic CAD layer: shapes round the structures no recogniser names (app/cad_generic.py), with the photo class on them when detected. */
export type CadScene={version:string;source:string|null;frame:{to_viewer:number[][]}|null;members:(StructureMember&{id:string;kind:'tube'|'bar'|'plate'|'box';class?:string;detections?:number})[];stats:{kinds?:Record<string,number>;points?:number}};
export type ModelStructures={model_id:number;state:FitState|null;structures:StructureView[];scene:CadScene|null;not_found:{structure:Structure;previous:{inspection_id:number;model_id:number;params:StructureParams}}[]};
export const modelStructures=(modelId:number)=>request<ModelStructures>(`/api/v1/models/${modelId}/structures`);
export const refitStructures=(modelId:number,towerType?:TowerType)=>request<{model_id:number;state:string}>(`/api/v1/models/${modelId}/fit-structures`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(towerType?{tower_type:towerType}:{})});
export const updateStructure=(id:number,body:{label?:string;retired?:boolean})=>request<Structure>(`/api/v1/structures/${id}`,json('PATCH',body));
export const downloadStructureChanges=(siteId:number,code:string)=>download(`/api/v1/sites/${siteId}/structure-changes.csv`,`${code}_structure_changes.csv`);
