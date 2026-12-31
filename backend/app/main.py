import os, uuid, hashlib, hmac, shutil, csv, io, json, tempfile, zipfile, threading, math, time
from urllib.parse import quote
from collections import Counter
from pathlib import Path, PurePosixPath
from contextlib import asynccontextmanager
import datetime as dt
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Header, BackgroundTasks, Query, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response, FileResponse, JSONResponse
from fastapi.encoders import jsonable_encoder
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session, aliased
from sqlalchemy.exc import IntegrityError
from sqlalchemy import select, func, update, delete, inspect, text, and_, or_, BigInteger
from .database import Base, engine, SessionLocal
from .models import PointCloudFile, Site, Inspection, Media, Asset, Defect, Job, Model3D, RegistrationCandidate, Detection, ImageReview, ReviewEvent, Annotation, Structure, StructureFit, CadScene, TrainingRun, DetectionClass, ServerSetting, ChunkedUpload, ChunkedPart, WorkerTask, now
from . import detector, vendor, condition, frames, reconstruct, registration, storage, gpu, media_paths, yolo_labels, training, procs, site_photo
from . import classes as fixed_classes  # the fixed class list (class ids)
from .tasks import ROOT  # uploads folder; it and the 3D/reference folders are backed by the bucket when one is configured
from . import auth
from . import pointcloud as pointcloud_mod
from . import photoview
from .history import who, log_event, sign_review, previous, forget_target, forget_inspection, row_changes, box_changes, file_list, SITE_FIELDS
MAX_SIZE = int(os.getenv('MAX_UPLOAD_BYTES', str(500 * 1024 * 1024)))
ALLOWED = {'image/jpeg':'.jpg','image/png':'.png','image/tiff':'.tif','video/mp4':'.mp4','video/quicktime':'.mov'}  # stored extension comes from the checked type, never the client's filename
WORKFLOWS = {'ai_detection','manual_qc'}
STAGES = ['validation','frame_extraction','detection','segmentation','identity_reconciliation','reconstruction','registration','vlm_condition','qa_pending']

def seed(db):
    if db.scalar(select(func.count()).select_from(Site)): return
    for code,name,region,height in [('TWR-001','North Ridge','Hyderabad',45),('TWR-002','West Link','Bengaluru',38),('TWR-003','Coastal Point','Chennai',52)]:
        db.add(Site(code=code,name=name,region=region,height_m=height,tower_type='Lattice'))
    db.flush()
    site=db.scalar(select(Site).where(Site.code=='TWR-001'))
    db.add(Inspection(site_id=site.id,label='Reference survey · Demo',status='demo'))
    rows=[('ANT-009','Panel Antenna','Fair',2.2,0.2,33,'Suspected radome wear'),('ANT-010','Panel Antenna','Good',-1.8,0.4,34,'No visible defect in reference imagery'),('RRU-003','Remote Radio Unit','Good',1.2,-0.7,29,'Reference equipment'),('BRK-004','Mounting Bracket','Poor',-1.5,-0.2,31,'Visible corrosion'),('MW-002','Microwave Dish','Unknown',1.8,0.1,24,'Insufficient inspection evidence'),('CBL-008','Cable Run','Fair',0.3,0.6,21,'Potential missing support')]
    for code,cat,grade,x,y,z,desc in rows:
        db.add(Asset(site_id=site.id,code=code,category=cat,condition=grade,identity_status='demo',localization_status='demo_approximate',x=x,y=y,z=z,description=desc))
    db.flush()
    for code,kind,grade in [('ANT-009','Surface wear','Fair'),('BRK-004','Corrosion','Poor'),('CBL-008','Unsupported cable','Fair')]:
        a=db.scalar(select(Asset).where(Asset.code==code))
        db.add(Defect(asset_id=a.id,defect_type=kind,proposed_grade=grade,review_status='demo_unverified',notes='Illustrative finding — not AI verified',evidence={}))
    db.commit()

def add_missing_columns():
    # create_all doesn't alter existing tables; add new nullable columns so older databases keep working
    insp=inspect(engine)
    with engine.begin() as conn:
        for t in Base.metadata.sorted_tables:
            if not insp.has_table(t.name):continue
            have={c['name'] for c in insp.get_columns(t.name)}
            for c in t.columns:
                if c.name not in have and c.nullable:conn.execute(text(f'ALTER TABLE {t.name} ADD COLUMN {c.name} {c.type.compile(engine.dialect)}'))
            if engine.dialect.name=='postgresql':  # widen INTEGER columns the models now declare BIGINT (SQLite integers are 64-bit already)
                types={c['name']:str(c['type']).upper() for c in insp.get_columns(t.name)}
                for c in t.columns:
                    if isinstance(c.type,BigInteger) and types.get(c.name)=='INTEGER':conn.execute(text(f'ALTER TABLE {t.name} ALTER COLUMN {c.name} TYPE BIGINT'))
def import_snapshot():
    """One-time move of a local installation: IMPORT_DB_FROM_BUCKET=<key of an SQLite file in the bucket> fills an empty
    database from it at startup (python -m app.migrate db, run where the database is reachable). Ignored once there is data."""
    key=os.getenv('IMPORT_DB_FROM_BUCKET')
    if not key or not storage.enabled():return
    with SessionLocal() as db:
        if db.scalar(select(func.count()).select_from(Site)) or db.scalar(select(func.count()).select_from(Media)):return
    from . import migrate
    tmp=Path(tempfile.gettempdir())/'aeromind-import.db'
    storage.client().download_file(storage.BUCKET,key,str(tmp))
    try:migrate.copy_db(f'sqlite:///{tmp.as_posix()}',engine.url.render_as_string(hide_password=False),replace=True)
    finally:tmp.unlink(missing_ok=True)
@asynccontextmanager
async def lifespan(app):
    if not gpu.REMOTE and int(os.getenv('WEB_CONCURRENCY') or 1)>1:raise RuntimeError('WEB_CONCURRENCY above 1 needs GPU_WORKER=remote: jobs run inside the server process otherwise')
    with procs.one_at_a_time(engine):prepare_database()
    start_housekeeping()
    yield
def prepare_database():
    Base.metadata.create_all(engine);add_missing_columns();import_snapshot()
    with SessionLocal() as db:
        if not gpu.REMOTE:  # jobs run in-process, so anything still active at startup was cut off by a restart/reload
            db.execute(update(Job).where(Job.status.in_(['queued','running'])).values(status='failed',detail='Interrupted by server restart; re-run processing.'))
            db.execute(update(Model3D).where(Model3D.status.in_(['queued','running'])).values(status='failed'))
            db.execute(update(TrainingRun).where(TrainingRun.status.in_(['queued','running','cancelling'])).values(status='failed',detail='Interrupted by server restart; start the training again.'));db.commit()
        if os.getenv('ENABLE_DEMO_SEED','true').lower()=='true': seed(db)
        auth.seed_users(db);fixed_classes.seed(db)
    _signing_key()
def start_housekeeping():
    if storage.enabled() and procs.leader():  # one process per machine: they share the disk. The reference library is small and listed (not just opened), so keep a full copy
        threading.Thread(target=lambda:storage.fetch_tree(vendor.VENDOR_REFERENCE_DIR),daemon=True).start()
    if os.getenv('MEDIA_LAYOUT_MIGRATION','').lower()=='apply' and procs.leader():  # one-time: legacy flat media keys -> sites/<tower>/inspections/...
        def relayout():
            from . import migrate
            try:print('media layout migration:',migrate.media_layout(apply=True,delete_old=True),flush=True)
            except BaseException as e:print('media layout migration failed:',repr(e),flush=True)
        threading.Thread(target=relayout,daemon=True).start()
    if storage.bucket_only():  # bucket mode: local files are a cache, trimmed to STORAGE_CACHE_GB every 10 minutes
        def trimmer():
            while True:
                try:
                    if procs.leader():storage.trim_cache()
                except Exception as e:print('cache trim failed:',e,flush=True)
                time.sleep(600)
        threading.Thread(target=trimmer,daemon=True).start()

app=FastAPI(title='AeroMind API',version='0.1.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173').split(','),allow_methods=['*'],allow_headers=['*'],allow_credentials=True,
                   expose_headers=['Content-Range'])  # credentials: the session cookie in local dev (separate ports); Content-Range: chunked downloads (chunked.ts)
@app.middleware('http')
async def no_sniff(request,call_next):
    r=await call_next(request);r.headers['X-Content-Type-Options']='nosniff';return r  # browsers must not reinterpret uploads as HTML
def _signed_in_user(token):
    with SessionLocal() as db:return auth.authenticate(db,token)
# Database work in async functions always goes through run_in_threadpool: waiting for a pooled connection on the event
# loop stops the requests that hold the connections from finishing, and the whole server hangs (40 users were enough).
@app.middleware('http')
async def authentication_gate(request,call_next):
    path=request.url.path
    # the web app's own files are public (the login page must load); the API and every data file (drone photos,
    # 3D models, reference photos) need a signed-in user. The worker uses its own token.
    data=path.startswith(('/api/v1/','/uploads/','/recon/','/vendor-refs/'))
    public=path in ('/health','/api/v1/auth/login','/api/v1/auth/config') or path.startswith(('/api/v1/worker/','/api/v1/copc/')) or not data  # copc: signed links
    if public or request.method=='OPTIONS' or os.getenv('AUTH_DISABLED','false').lower()=='true':return await call_next(request)
    user=await run_in_threadpool(_signed_in_user,auth.token_from(request))
    if not user:return JSONResponse({'detail':'Authentication required'},401,{'WWW-Authenticate':'Bearer'})
    need=auth.required_permission(path,request.method)
    if not auth.allowed(user,need):return JSONResponse({'detail':auth.refusal(need)},403)
    request.state.auth_user=user
    return await call_next(request)
class SyncedFiles(StaticFiles):
    """Static files backed by the bucket: a file missing on this machine is streamed from the bucket (bucket mode, no
    local copy) or downloaded once and served (cache mode)."""
    async def get_response(self,path,scope):
        full,_=self.lookup_path(path)
        if not full and storage.enabled() and '..' not in path:
            target=Path(self.directory)/path
            if storage.bucket_only():
                rng=next((v.decode() for k,v in scope.get('headers',[]) if k==b'range'),None)
                got=await run_in_threadpool(storage.stream,target,rng)
                if got:
                    body,status,headers=got;import mimetypes
                    return StreamingResponse(body,status_code=status,headers=headers,media_type=mimetypes.guess_type(path)[0] or 'application/octet-stream')
            else:await run_in_threadpool(storage.fetch,target)
        return await super().get_response(path,scope)
app.include_router(auth.router)
app.include_router(gpu.router)
app.mount('/uploads',SyncedFiles(directory=ROOT),name='uploads')
reconstruct.RECON_DIR.mkdir(parents=True,exist_ok=True)
app.mount('/recon',SyncedFiles(directory=reconstruct.RECON_DIR),name='recon')  # 3D outputs
vendor.VENDOR_REFERENCE_DIR.mkdir(parents=True,exist_ok=True)
app.mount('/vendor-refs',SyncedFiles(directory=vendor.VENDOR_REFERENCE_DIR),name='vendor-refs')  # reference library

def get_db():
    with SessionLocal() as db: yield db

def _upload_place(db,inspection_id):
    """(site code or None) for an upload. Gives the connection back: it must not be held while the file arrives."""
    try:
        inspection=db.get(Inspection,inspection_id)
        if not inspection:raise HTTPException(404,'Inspection not found')
        site=db.get(Site,inspection.site_id);return site.code if site else None
    finally:db.close()

def fast_json(x):
    """The JSON FastAPI would send, for large answers: its converter visits every value in Python and took most of the time."""
    return Response(json.dumps(x,default=jsonable_encoder,ensure_ascii=False,allow_nan=False,separators=(',',':')),media_type='application/json')
def to_dict(x): return {c.name:getattr(x,c.name) for c in x.__table__.columns}
SITE_STATUSES={'active','maintenance','decommissioned','archived'}
class SiteIn(BaseModel):
    code:str=Field(min_length=2,max_length=80)
    name:str=Field(min_length=2,max_length=200)
    region:str=Field('Unknown',max_length=120)
    tower_type:str=Field('Lattice',max_length=60)
    height_m:float|None=Field(None,gt=0,le=1000)
    latitude:float|None=Field(None,ge=-90,le=90)
    longitude:float|None=Field(None,ge=-180,le=180)
    operator:str|None=Field(None,max_length=120)
    address:str|None=Field(None,max_length=2000)
    notes:str|None=Field(None,max_length=5000)
class SiteUpdate(BaseModel):
    code:str|None=Field(None,min_length=2,max_length=80)
    name:str|None=Field(None,min_length=2,max_length=200)
    region:str|None=Field(None,max_length=120)
    tower_type:str|None=Field(None,max_length=60)
    height_m:float|None=Field(None,gt=0,le=1000)
    latitude:float|None=Field(None,ge=-90,le=90)
    longitude:float|None=Field(None,ge=-180,le=180)
    operator:str|None=Field(None,max_length=120)
    address:str|None=Field(None,max_length=2000)
    notes:str|None=Field(None,max_length=5000)
    status:str|None=None
class InspectionIn(BaseModel):
    site_id:int
    label:str=Field(min_length=2,max_length=200)
    inspected_by:str|None=Field(None,max_length=160)
class InspectionUpdate(BaseModel):
    inspected_by:str|None=Field(max_length=160)
class DefectDecision(BaseModel):
    status:str
    notes:str=''
class BoxIn(BaseModel):
    detection_id:int|None=None  # model detection this box was kept/edited from; None for hand-drawn boxes
    class_name:str=Field(min_length=1,max_length=100)
    x1:float
    y1:float
    x2:float
    y2:float
    manufacturer:str|None=Field(None,max_length=100)
    product_model:str|None=Field(None,max_length=100)
    vendor_source:str|None=None
    vendor_confidence:float|None=Field(None,ge=0,le=1)
    vendor_evidence:str|None=Field(None,max_length=500)
    vendor_basis:str|None=Field(None,max_length=24)
    condition_grade:str|None=None
    condition_score:int|None=Field(None,ge=0,le=100)
    condition_defects:list[dict]|None=None
    condition_source:str|None=None
    condition_confidence:float|None=Field(None,ge=0,le=1)
    condition_verified:str|None=None
    condition_summary:str|None=Field(None,max_length=600)
class VendorBoxIn(BaseModel):
    class_name:str
    x1:float
    y1:float
    x2:float
    y2:float
    image_width:int=Field(gt=0)
    image_height:int=Field(gt=0)
class ReviewIn(BaseModel):
    workflow:str='manual_qc'
    job_id:int|None=None  # detections of this run that aren't kept are marked rejected
    frame_index:int=0
    image_width:int=Field(gt=0)
    image_height:int=Field(gt=0)
    notes:str=''
    boxes:list[BoxIn]=[]
class AssetUpdate(BaseModel):
    condition:str|None=None
    identity_status:str|None=None
    localization_status:str|None=None
    x:float|None=None
    y:float|None=None
    z:float|None=None
class RegistrationReviewIn(BaseModel):
    status:str
class RegistrationBulkReviewIn(BaseModel):
    candidate_ids:list[int]=Field(min_length=1,max_length=10000)
    status:str
class RegistrationGeometryIn(BaseModel):
    x:float
    y:float
    z:float
    yaw:float|None=None

def detector_state(tower:str|None=None):
    """YOLO status/model of whoever runs detection (this process, or the remote GPU worker); tower = lattice / monopole."""
    if gpu.REMOTE:
        d=gpu.info('detector',{'status':'worker_offline','model':None});per=(d.get('models') or {}).get(tower or detector.DEFAULT_TYPE)
        return {**d,**per} if per else d
    return {'status':detector.status(tower),'model':detector.model_name(tower) if detector.model_path(tower) else None}
def inspection_tower(db,inspection):
    """The model family for an inspection: its own choice at upload, else the site's structure type."""
    site=db.get(Site,inspection.site_id) if inspection else None
    return detector.tower_model_type((inspection.tower_type if inspection else None) or (site.tower_type if site else None))
class TowerTypeIn(BaseModel):
    tower_type:str=Field(pattern='^(lattice|monopole)$')
@app.patch('/api/v1/inspections/{inspection_id}/tower-type')
def set_inspection_tower_type(inspection_id:int,data:TowerTypeIn,request:Request,db:Session=Depends(get_db)):
    """Lattice or monopole: picks the detection model for this inspection's photos."""
    x=db.get(Inspection,inspection_id)
    if not x:raise HTTPException(404,'Inspection not found')
    if ch:=row_changes(x,{'tower_type':data.tower_type},{}):log_event(db,request,'inspection',x.id,'changed',inspection_id=x.id,label=x.label,changes=ch)
    x.tower_type=data.tower_type;db.commit();db.refresh(x);return to_dict(x)|{'model':detector_state(data.tower_type).get('model')}
@app.get('/health')
def health():
    d=detector_state();w=gpu.worker() if gpu.REMOTE else None
    return {'status':'ok','mode':'starter','ai_inference':d['status'],'model':d.get('model'),'gpu_worker':gpu.MODE,
            **({'worker':{'name':w['name'],'online':w['online'],'seen_at':w['seen_at'],'gpu':w['info'].get('gpu')} if w else None} if gpu.REMOTE else {}),
            'storage':'bucket' if storage.enabled() else 'local'}
@app.get('/api/v1/detector')
def detector_info():
    if gpu.REMOTE:  # worker offline: no capabilities reported, so fill in this server's defaults (the UI reads conf)
        d=dict(detector_state());d.setdefault('loaded',False);d.setdefault('conf',detector.CONF);d.setdefault('imgsz',detector.IMGSZ);return d
    return detector.info(load=True)
@app.get('/api/v1/dashboard')
def dashboard(db:Session=Depends(get_db)):
    n=lambda m,*where:select(func.count()).select_from(m).where(*where).scalar_subquery()
    counts={'approved_images':n(ImageReview),'observed_items':n(Annotation),'items_with_defects':n(Annotation,Annotation.condition_grade.in_(['Fair','Poor','Critical'])),
            'sites':n(Site),'inspections':n(Inspection),'assets':n(Asset),'defects':n(Defect),'qa_pending':n(Defect,Defect.review_status=='pending')}
    return dict(db.execute(select(*(q.label(k) for k,q in counts.items()))).mappings().one())  # one query, not eight
@app.get('/api/v1/workspace')
def workspace(db:Session=Depends(get_db)):
    """The lists every page of the web app starts from, in one request (they were six at once per person opening the app)."""
    return fast_json({'sites':sites(db),'inspections':inspections(None,db),'assets':assets(None,db),'defects':defects(db),'jobs':jobs(db),'stats':dashboard(db)})
@app.get('/api/v1/sites')
def sites(db:Session=Depends(get_db)): return [to_dict(x) for x in db.scalars(select(Site).order_by(Site.id)).all()]
@app.post('/api/v1/sites/photo-location')
def photo_location(photo:UploadFile=File(...),db:Session=Depends(get_db)):
    """Where a drone photo was taken, before the tower is saved (the first megabyte of the file is enough), and the towers close by."""
    p=site_photo.read(photo.file.read(2*1024*1024));at=(p['latitude'],p['longitude'])
    near=sorted((round(d),c) for c,la,lo in db.execute(select(Site.code,Site.latitude,Site.longitude).where(Site.latitude.is_not(None),Site.longitude.is_not(None),Site.status!='archived'))
                if (d:=site_photo.distance_m(at,(la,lo)))<=site_photo.NEARBY_M)
    return p|{'pin_max_m':site_photo.PIN_MAX_M,'nearby':[{'code':c,'distance_m':d} for d,c in near[:3]]}
def _store_site_photo(x,photo):
    """Check and store the photo that places tower x. Returns its position; the caller commits (and removes the files if that fails)."""
    data,at=site_photo.receive(photo);small=site_photo.preview(data);key=site_photo.key_for(x.code,photo.filename)
    try:
        for k,b in ((key,data),(site_photo.preview_key(key),small)):p=ROOT/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);storage.push(p)
    except Exception:_drop_site_photo(key);raise
    x.photo_key,x.photo_latitude,x.photo_longitude=key,at['latitude'],at['longitude'];return at
def _drop_site_photo(key):
    for k in (key,site_photo.preview_key(key)) if key else ():(ROOT/k).unlink(missing_ok=True);storage.delete(ROOT/k)
@app.post('/api/v1/sites',status_code=201)
def create_site(request:Request,data:str=Form(''),photo:UploadFile|None=File(None),db:Session=Depends(get_db)):
    """Add a tower: data = its fields (SiteIn as JSON), photo = a drone photo of it. The photo is required: its GPS position
    places the tower. Coordinates in data may move the pin from the drone to the tower itself (site_photo.PIN_MAX_M)."""
    if photo is None:raise HTTPException(422,'Upload a drone photo of the tower: its GPS position places the tower on the map')
    try:d=_clean_site(SiteIn.model_validate_json(data).model_dump())
    except ValidationError as e:raise HTTPException(422,'; '.join(f"{'.'.join(map(str,x['loc'])) or 'data'}: {x['msg']}" for x in e.errors()[:3])) from None
    if (d['latitude'] is None)!=(d['longitude'] is None):raise HTTPException(422,'Enter both coordinates, or neither')
    if db.scalar(select(Site).where(func.lower(Site.code)==d['code'].lower())): raise HTTPException(409,f"Tower ID {d['code']} already exists")
    x=Site(**d);at=_store_site_photo(x,photo)
    try:
        if x.latitude is None:x.latitude,x.longitude=at['latitude'],at['longitude']
        site_photo.check_pin(x.latitude,x.longitude,at['latitude'],at['longitude'])
        x.created_by_id,x.created_by=who(request);db.add(x);db.flush();log_event(db,request,'tower',x.id,'created','located from a drone photo',site_id=x.id,label=f'{x.code} · {x.name}');db.commit()
    except IntegrityError:db.rollback();_drop_site_photo(x.photo_key);raise HTTPException(409,f"Tower ID {d['code']} already exists")
    except Exception:db.rollback();_drop_site_photo(x.photo_key);raise
    db.refresh(x);return to_dict(x)
@app.put('/api/v1/sites/{site_id}/location-photo')
def replace_site_photo(site_id:int,request:Request,photo:UploadFile=File(...),db:Session=Depends(get_db)):
    """Place an existing tower where this drone photo was taken (towers added before a photo was required, or a wrong location)."""
    x=db.get(Site,site_id)
    if not x:raise HTTPException(404,'Site not found')
    old=x.photo_key;at=_store_site_photo(x,photo);new=x.photo_key
    try:
        changes=row_changes(x,{'latitude':at['latitude'],'longitude':at['longitude']},SITE_FIELDS)+['Location photo: '+('replaced' if old else 'added')]
        x.latitude,x.longitude=at['latitude'],at['longitude'];x.updated_by_id,x.updated_by=who(request);x.updated_at=now()
        log_event(db,request,'tower',x.id,'changed',site_id=x.id,label=f'{x.code} · {x.name}',changes=changes);db.commit()
    except Exception:db.rollback();_drop_site_photo(new);raise
    _drop_site_photo(old);db.refresh(x);return to_dict(x)
@app.post('/api/v1/sites/{site_id}/locate-from-photos')
def locate_from_photos(site_id:int,request:Request,db:Session=Depends(get_db)):
    """Place a tower that has no location at the middle of where its inspections' drone photos were taken (they circle it)."""
    x=db.get(Site,site_id)
    if not x:raise HTTPException(404,'Site not found')
    if x.latitude is not None:raise HTTPException(409,f'{x.code} already has a location')
    keys=db.scalars(select(Media.storage_key).join(Inspection,Inspection.id==Media.inspection_id).where(Inspection.site_id==x.id,Media.parent_media_id.is_(None),Media.content_type=='image/jpeg').order_by(Media.id)).all()
    if not keys:raise HTTPException(422,'This tower has no JPEG photos yet')
    n=min(24,len(keys));keys=[keys[i*len(keys)//n] for i in range(n)]
    def at(key):
        try:p=site_photo.read(storage.read_head(ROOT/key));return p['latitude'],p['longitude']
        except HTTPException:return None  # no usable GPS in this one
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:found=[p for p in pool.map(at,keys) if p]
    if not found:raise HTTPException(422,'The photos of this tower have no GPS position. Add its location under Projects & Sites')
    here=site_photo.middle(found)
    if here is None:raise HTTPException(422,'The photos of this tower were taken at different places. Add its location under Projects & Sites')
    (lat,lon),used=here;changes=row_changes(x,{'latitude':lat,'longitude':lon},SITE_FIELDS)+[f'Placed from {used} of its photos']
    x.latitude,x.longitude=lat,lon;x.updated_by_id,x.updated_by=who(request);x.updated_at=now()
    log_event(db,request,'tower',x.id,'changed',site_id=x.id,label=f'{x.code} · {x.name}',changes=changes);db.commit();db.refresh(x);return to_dict(x)|{'photos_used':used}
def _clean_site(d):
    """Trimmed text; empty optional text becomes NULL; tower IDs are stored upper-case (TWR-004)."""
    for k in ('code','name','region','tower_type','operator','address','notes'):
        if isinstance(d.get(k),str):d[k]=d[k].strip() or (None if k in ('operator','address','notes') else d[k].strip())
    if d.get('code'):d['code']=d['code'].upper()
    for k in ('code','name'):
        if k in d and d[k] is not None and len(d[k])<2:raise HTTPException(422,f'{k} needs at least 2 characters')
    return d
@app.patch('/api/v1/sites/{site_id}')
def update_site(site_id:int,data:SiteUpdate,request:Request,db:Session=Depends(get_db)):
    x=db.get(Site,site_id)
    if not x:raise HTTPException(404,'Site not found')
    d=_clean_site(data.model_dump(exclude_unset=True))
    if 'status' in d and d['status'] not in SITE_STATUSES:raise HTTPException(422,f"status must be one of {', '.join(sorted(SITE_STATUSES))}")
    for k in ('code','name','region','tower_type','status'):
        if k in d and d[k] is None:raise HTTPException(422,f'{k} cannot be empty')
    if d.get('code') and db.scalar(select(Site).where(func.lower(Site.code)==d['code'].lower(),Site.id!=site_id)):raise HTTPException(409,f"Tower ID {d['code']} already exists")
    if 'latitude' in d or 'longitude' in d:
        lat,lon=d.get('latitude',x.latitude),d.get('longitude',x.longitude)
        if (lat is None)!=(lon is None):raise HTTPException(422,'Enter both coordinates, or neither')
        if lat is None and x.latitude is not None:raise HTTPException(422,'A tower keeps its location: move it instead of removing it')
        if lat is not None and x.photo_key and (lat,lon)!=(x.latitude,x.longitude):site_photo.check_pin(lat,lon,x.photo_latitude,x.photo_longitude)
    if changes:=row_changes(x,d,SITE_FIELDS):
        action='archived' if d.get('status')=='archived'!=x.status else 'restored' if x.status=='archived'!=d.get('status','archived') else 'changed'
        for k,v in d.items():setattr(x,k,v)
        x.updated_by_id,x.updated_by=who(request);x.updated_at=now();log_event(db,request,'tower',x.id,action,site_id=x.id,label=f'{x.code} · {x.name}',changes=changes)
    db.commit();db.refresh(x);return to_dict(x)
@app.get('/api/v1/sites/{site_id}/history')
def site_history(site_id:int,db:Session=Depends(get_db)):
    """Changes to the tower's own record, newest first (all work on the tower is on the Activity page)."""
    return [to_dict(e) for e in db.scalars(select(ReviewEvent).where(ReviewEvent.kind=='tower',ReviewEvent.target_id==site_id).order_by(ReviewEvent.id.desc()).limit(100)).all()]
ACTIVITY_PAGE=100
@app.get('/api/v1/activity')
def activity(user_id:int|None=None,site_id:int|None=None,kinds:str='',since:dt.datetime|None=None,until:dt.datetime|None=None,before_id:int|None=None,db:Session=Depends(get_db)):
    """Everything people did, newest first, a page at a time (before_id = the last id already shown). Needs the 'activity' permission (auth.required_permission)."""
    utc=lambda t:t.astimezone(dt.timezone.utc) if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    q=select(ReviewEvent)
    if user_id:q=q.where(ReviewEvent.user_id==user_id)
    if site_id:q=q.where(ReviewEvent.site_id==site_id)
    if kinds:q=q.where(ReviewEvent.kind.in_(kinds.split(',')))
    if since:q=q.where(ReviewEvent.at>=utc(since))
    if until:q=q.where(ReviewEvent.at<utc(until))
    if before_id:q=q.where(ReviewEvent.id<before_id)
    rows=db.scalars(q.order_by(ReviewEvent.id.desc()).limit(ACTIVITY_PAGE+1)).all();more=len(rows)>ACTIVITY_PAGE;rows=rows[:ACTIVITY_PAGE]
    sites=dict(db.execute(select(Site.id,Site.code).where(Site.id.in_({e.site_id for e in rows if e.site_id}))).all())
    labels=dict(db.execute(select(Inspection.id,Inspection.label).where(Inspection.id.in_({e.inspection_id for e in rows if e.inspection_id}))).all())
    if gone:={e.inspection_id for e in rows if (e.inspection_id or 0)<0}:  # deleted inspections: the name is in the event of the deletion
        labels|=dict(db.execute(select(ReviewEvent.inspection_id,ReviewEvent.label).where(ReviewEvent.kind=='inspection',ReviewEvent.action=='deleted',ReviewEvent.inspection_id.in_(gone)).order_by(ReviewEvent.id)).all())
    people={i:n for i,n in db.execute(select(ReviewEvent.user_id,ReviewEvent.user_name).where(ReviewEvent.id.in_(select(func.max(ReviewEvent.id)).where(ReviewEvent.user_id.is_not(None)).group_by(ReviewEvent.user_id))))}
    return fast_json({'events':[to_dict(e)|{'site_code':sites.get(e.site_id),'inspection_label':labels.get(e.inspection_id)} for e in rows],'more':more,
                      'people':sorted(({'id':i,'name':n} for i,n in people.items()),key=lambda p:p['name'].lower())})
@app.delete('/api/v1/sites/{site_id}',status_code=204)
def delete_site(site_id:int,request:Request,db:Session=Depends(get_db)):
    """Only an empty tower can be deleted; one with inspections or assets is archived instead (its data stays)."""
    x=db.get(Site,site_id)
    if not x:raise HTTPException(404,'Site not found')
    n=db.scalar(select(func.count()).select_from(Inspection).where(Inspection.site_id==site_id))
    a=db.scalar(select(func.count()).select_from(Asset).where(Asset.site_id==site_id))
    if n or a:raise HTTPException(409,f'{x.code} has {n} inspection(s) and {a} asset(s); archive it instead of deleting')
    forget_target(db,'tower',[x.id]);log_event(db,request,'tower',-x.id,'deleted',label=f'{x.code} · {x.name}')
    photo=x.photo_key;db.delete(x);db.commit();_drop_site_photo(photo);return Response(status_code=204)
@app.get('/api/v1/sites-overview')
def sites_overview(db:Session=Depends(get_db)):
    """Every tower with the numbers the Projects & Sites page shows: inspections, files, QC progress, 3D models, defects."""
    by=lambda q:{k:v for k,v in db.execute(q)}
    ins=Inspection.site_id
    inspections=by(select(ins,func.count()).group_by(ins))
    last=by(select(ins,func.max(Inspection.created_at)).group_by(ins))
    top=Media.parent_media_id.is_(None)
    photos=by(select(ins,func.count()).select_from(Media).join(Inspection,Inspection.id==Media.inspection_id).where(top,Media.content_type.like('image/%')).group_by(ins))
    videos=by(select(ins,func.count()).select_from(Media).join(Inspection,Inspection.id==Media.inspection_id).where(top,Media.content_type.like('video/%')).group_by(ins))
    images=by(select(ins,func.count()).select_from(Media).join(Inspection,Inspection.id==Media.inspection_id).where(Media.content_type.like('image/%')).group_by(ins))  # incl. video frames
    approved=by(select(ins,func.count()).select_from(ImageReview).join(Inspection,Inspection.id==ImageReview.inspection_id).where(ImageReview.status=='approved').group_by(ins))
    items=by(select(ins,func.count()).select_from(Annotation).join(Inspection,Inspection.id==Annotation.inspection_id).group_by(ins))
    defective=by(select(ins,func.count()).select_from(Annotation).join(Inspection,Inspection.id==Annotation.inspection_id).where(Annotation.condition_grade.in_(['Fair','Poor','Critical'])).group_by(ins))
    critical=by(select(ins,func.count()).select_from(Annotation).join(Inspection,Inspection.id==Annotation.inspection_id).where(Annotation.condition_grade.in_(['Poor','Critical'])).group_by(ins))
    models=by(select(ins,func.count()).select_from(Model3D).join(Inspection,Inspection.id==Model3D.inspection_id).where(Model3D.status=='completed').group_by(ins))
    dense=by(select(ins,func.count()).select_from(Model3D).join(Inspection,Inspection.id==Model3D.inspection_id).where(Model3D.status=='completed',Model3D.dense.is_(True)).group_by(ins))
    boxes=by(select(RegistrationCandidate.site_id,func.count()).where(RegistrationCandidate.status!='rejected').group_by(RegistrationCandidate.site_id))
    running=by(select(ins,func.count()).select_from(Job).join(Inspection,Inspection.id==Job.inspection_id).where(Job.status.in_(['queued','running'])).group_by(ins))
    out=[]
    for s in db.scalars(select(Site).order_by(Site.code)).all():
        i=s.id
        out.append(to_dict(s)|{'stats':{'inspections':inspections.get(i,0),'last_inspection_at':last.get(i),'photos':photos.get(i,0),'videos':videos.get(i,0),
            'images':images.get(i,0),'approved_images':approved.get(i,0),'items':items.get(i,0),'items_with_defects':defective.get(i,0),'poor_or_critical':critical.get(i,0),
            'models':models.get(i,0),'dense_models':dense.get(i,0),'boxes_3d':boxes.get(i,0),'jobs_running':running.get(i,0)}})
    return out
THUMB_DIR=ROOT/'.thumbs'  # small JPEGs for strips, cards and viewers (drone originals are ~15 MB); also kept in the bucket, so a deploy does not lose them
THUMB_SIZES=(200,480,1280)  # what the pages ask for (film strips, cards, photo viewers): made together from one download
_thumb_gate:'asyncio.Semaphore|None'=None  # a few builds at a time; waiting requests hold no thread and no database connection
_thumb_building:dict[int,'asyncio.Future']={}  # photo -> the build in progress: it makes every size, other requests wait for it
def _make_thumbs(media_id:int,src:Path,w:int):
    """The requested size and the standard ones still missing, from one decode. JPEG draft mode decodes straight at
    1/2, 1/4 or 1/8 scale, several times faster than decoding a 20-megapixel photo in full."""
    from PIL import Image,ImageOps
    want=sorted({w,*(s for s in THUMB_SIZES if not (THUMB_DIR/f'{media_id}_{s}.jpg').is_file())},reverse=True)
    THUMB_DIR.mkdir(parents=True,exist_ok=True)
    with Image.open(src) as im:
        big=max(im.size);im.draft('RGB',(math.ceil(im.size[0]*want[0]/big),math.ceil(im.size[1]*want[0]/big)))
        im=ImageOps.exif_transpose(im).convert('RGB')
        for s in want:  # largest first, each from the one before
            im.thumbnail((s,s));out=THUMB_DIR/f'{media_id}_{s}.jpg';tmp=out.with_suffix(f'.{uuid.uuid4().hex}.part')
            im.save(tmp,'JPEG',quality=82,optimize=True);os.replace(tmp,out)
            try:storage.push(out)  # kept in the bucket: the server's disk is wiped by every deploy
            except Exception:pass
def _thumbs_from_bucket(media_id:int,w:int)->bool:
    """A preview made earlier (before a deploy, or trimmed from the cache) comes back from the bucket: ~100 KB instead
    of downloading and decoding the original."""
    out=THUMB_DIR/f'{media_id}_{w}.jpg'
    try:storage.fetch(out)
    except Exception:return False
    return out.is_file()
def _build_thumbs(media_id:int,key:str,w:int=THUMB_SIZES[-1]):
    """Every standard preview of a photo, from the bucket copies or else from the original (a downloaded original is
    not kept in bucket mode: a backfill of a whole flight must not fill the server's disk)."""
    if all((THUMB_DIR/f'{media_id}_{s}.jpg').is_file() or _thumbs_from_bucket(media_id,s) for s in {w,*THUMB_SIZES}):return
    src=ROOT/key;was_here=src.is_file();storage.fetch(src)
    if not src.is_file():raise HTTPException(404,'Image file not found')
    try:
        try:_make_thumbs(media_id,src,w)
        except FileNotFoundError:storage.fetch(src);_make_thumbs(media_id,src,w)  # another process finished with the same original and removed it
    finally:
        if not was_here and storage.bucket_only():src.unlink(missing_ok=True)
from concurrent.futures import ThreadPoolExecutor
_thumb_pool=ThreadPoolExecutor(int(os.getenv('THUMB_PREPARE_WORKERS','2')),thread_name_prefix='thumbs')  # previews made after upload, in the background
def _prepare_thumbs(media_id:int,key:str,release:bool=False):
    """After an upload: the previews from the file just received (no download), then (bucket mode) the local original goes."""
    src=ROOT/key
    try:
        if src.is_file():_make_thumbs(media_id,src,THUMB_SIZES[-1])
        else:_build_thumbs(media_id,key)
    except Exception as e:print(f'previews of photo {media_id} failed: {e}',flush=True)
    finally:
        if release:
            try:storage.release(src)
            except Exception:pass
def queue_thumbs(media_id:int,key:str,content_type:str,release:bool=False):
    if content_type.startswith('image/'):_thumb_pool.submit(_prepare_thumbs,media_id,key,release)
    elif release:_thumb_pool.submit(storage.release,ROOT/key)
@app.get('/api/v1/media/{media_id}/thumb')
async def media_thumb(media_id:int,w:int=Query(480,ge=120,le=1280)):
    """A small JPEG of a photo. A thumbnail already made is served without the database; a new one reads the file's
    key, gives the connection back, then downloads and resizes (holding a connection through that used up the pool
    when a page asked for many photos at once, and every other request then failed)."""
    import asyncio
    global _thumb_gate
    out=THUMB_DIR/f'{media_id}_{w}.jpg'
    if out.is_file():return FileResponse(out,media_type='image/jpeg',headers={'Cache-Control':'private, max-age=86400'})
    def key_of():
        with SessionLocal() as db:
            m=db.get(Media,media_id);return m.storage_key if m and m.content_type.startswith('image/') else None
    key=await run_in_threadpool(key_of)
    if not key:raise HTTPException(404,'Image not found')
    while not out.is_file():
        running=_thumb_building.get(media_id)
        if running:
            await asyncio.shield(running);continue  # the build in progress makes this size too (or failed: try again below)
        fut=_thumb_building[media_id]=asyncio.get_running_loop().create_future()
        try:
            _thumb_gate=_thumb_gate or asyncio.Semaphore(int(os.getenv('THUMB_WORKERS','4')))
            async with _thumb_gate:
                await run_in_threadpool(_build_thumbs,media_id,key,w)
        finally:
            _thumb_building.pop(media_id,None);fut.set_result(None)
    return FileResponse(out,media_type='image/jpeg',headers={'Cache-Control':'private, max-age=86400'})
def _drop_thumbs(media_id:int):
    for t in THUMB_DIR.glob(f'{media_id}_*.jpg') if THUMB_DIR.is_dir() else []:t.unlink(missing_ok=True)
    for s in THUMB_SIZES:storage.delete(THUMB_DIR/f'{media_id}_{s}.jpg')
@app.post('/api/v1/inspections/{inspection_id}/thumbnails')
def prepare_thumbnails(inspection_id:int,_:object=Depends(auth.require_admin)):
    """Admin: make the previews of an inspection's photos uploaded before previews were made at upload (in the background)."""
    with SessionLocal() as db:
        if not db.get(Inspection,inspection_id):raise HTTPException(404,'Inspection not found')
        rows=db.execute(select(Media.id,Media.storage_key).where(Media.inspection_id==inspection_id,Media.content_type.like('image/%'))).all()
    todo=[(i,k) for i,k in rows if not all((THUMB_DIR/f'{i}_{s}.jpg').is_file() for s in THUMB_SIZES)]
    for i,k in todo:_thumb_pool.submit(_prepare_thumbs,i,k)
    return {'photos':len(rows),'queued':len(todo)}
def _covers(db):
    """inspection -> its first photo in capture order, the picture shown on its cards; one query for all."""
    rank=func.row_number().over(partition_by=Media.inspection_id,order_by=(func.lower(Media.filename),Media.id)).label('rank')
    q=select(Media.id,Media.inspection_id,rank).where(Media.parent_media_id.is_(None),Media.content_type.like('image/%')).subquery()
    return {i:m for m,i in db.execute(select(q.c.id,q.c.inspection_id).where(q.c.rank==1))}
def _workflow(db,x):
    """Where one inspection stands: upload -> detection -> QC -> condition -> 3D model -> 3D boxes, each with a 0..1 completion."""
    cnt=lambda q:db.scalar(q) or 0
    photos=cnt(select(func.count()).select_from(Media).where(Media.inspection_id==x.id,Media.parent_media_id.is_(None)))
    images=cnt(select(func.count()).select_from(Media).where(Media.inspection_id==x.id,Media.content_type.like('image/%')))
    detections=cnt(select(func.count()).select_from(Detection).where(Detection.inspection_id==x.id))
    ran=cnt(select(func.count()).select_from(Job).where(Job.inspection_id==x.id,Job.kind=='detection',Job.status=='completed'))
    approved=cnt(select(func.count()).select_from(ImageReview).where(ImageReview.inspection_id==x.id,ImageReview.status=='approved'))
    items=cnt(select(func.count()).select_from(Annotation).where(Annotation.inspection_id==x.id))
    assessed=cnt(select(func.count()).select_from(Annotation).where(Annotation.inspection_id==x.id,Annotation.condition_grade.is_not(None)))
    models=db.scalars(select(Model3D).where(Model3D.inspection_id==x.id,Model3D.status=='completed')).all()
    boxes=cnt(select(func.count()).select_from(RegistrationCandidate).where(RegistrationCandidate.inspection_id==x.id,RegistrationCandidate.status!='rejected'))
    boxes_ok=cnt(select(func.count()).select_from(RegistrationCandidate).where(RegistrationCandidate.inspection_id==x.id,RegistrationCandidate.status=='approved'))
    steps=[{'key':'upload','label':'Upload drone photos or video','page':'upload','done':1.0 if photos else 0.0,'detail':f'{photos} file(s)' if photos else 'No files yet'},
           {'key':'detect','label':'Run AI detection','page':'detection','done':1.0 if ran else 0.0,'detail':f'{detections:,} detections' if ran else 'Not run yet'},
           {'key':'qc','label':'QC review and approve images','page':'review','done':approved/images if images else 0.0,'detail':f'{approved}/{images} images approved'},
           {'key':'condition','label':'Assess equipment condition','page':'defects','done':assessed/items if items else 0.0,'detail':f'{assessed:,} of {items:,} items assessed'},
           {'key':'model','label':'Build the 3D model','page':'reconstruction','done':1.0 if models else 0.0,'detail':(' + '.join('dense' if m.dense else 'sparse' for m in models)+' model') if models else 'Not built yet'},
           {'key':'boxes','label':'Place and review 3D equipment boxes','page':'twin','done':boxes_ok/boxes if boxes else 0.0,'detail':f'{boxes} boxes · {boxes_ok} approved' if boxes else 'Not generated yet'}]
    return {'steps':steps,'progress':round(sum(st['done'] for st in steps)/len(steps)*100)}
@app.get('/api/v1/overview')
def overview(days:int=Query(90,ge=7,le=366),site_id:int|None=None,db:Session=Depends(get_db)):
    """Everything the Overview page shows: totals, daily activity, the latest inspection's workflow (of one tower with site_id,
    else of all current towers), towers and recent jobs. One answer for the inspection card and the map, so they agree."""
    from datetime import timedelta
    today=now().date();start=today-timedelta(days=days-1);day=lambda d:(d if d.tzinfo else d.replace(tzinfo=now().tzinfo)).date()
    activity={(start+timedelta(days=i)).isoformat():{'approved':0,'inspections':0,'models':0} for i in range(days)}
    for d in db.scalars(select(ImageReview.reviewed_at).where(ImageReview.status=='approved')):
        if d and (k:=day(d).isoformat()) in activity:activity[k]['approved']+=1
    for d in db.scalars(select(Inspection.created_at)):
        if d and (k:=day(d).isoformat()) in activity:activity[k]['inspections']+=1
    for d in db.scalars(select(Model3D.created_at).where(Model3D.status=='completed')):
        if d and (k:=day(d).isoformat()) in activity:activity[k]['models']+=1
    sites=sites_overview(db);covers=_covers(db)
    newest=db.scalars(select(Inspection).order_by(Inspection.created_at.desc(),Inspection.id.desc())).all()
    for st in sites:
        own=[i for i in newest if i.site_id==st['id']]
        st['cover_media_id']=next((covers[i.id] for i in own if i.id in covers),None)
        st['last_inspection']={'id':own[0].id,'label':own[0].label} if own else None
    archived={st['id'] for st in sites if st['status']=='archived'}
    latest=next((i for i in newest if (i.site_id==site_id if site_id else i.site_id not in archived)),None)
    latest_out=None
    if latest:
        site=next((st for st in sites if st['id']==latest.site_id),None)
        latest_out=to_dict(latest)|{'site':{k:site[k] for k in ('id','code','name','latitude','longitude','photo_key')} if site else None,'cover_media_id':covers.get(latest.id)}|_workflow(db,latest)
    jobs=[]
    for j,i,st in db.execute(select(Job,Inspection,Site).join(Inspection,Inspection.id==Job.inspection_id).join(Site,Site.id==Inspection.site_id).order_by(Job.id.desc()).limit(25)):
        jobs.append({'id':j.id,'kind':j.kind,'status':j.status,'stage':j.stage,'progress':j.progress,'detail':j.detail,'inspection':{'id':i.id,'label':i.label},'site':{'id':st.id,'code':st.code}})
    live=[x for x in sites if x['status']!='archived'];tot=lambda k:sum(x['stats'][k] for x in live)
    return {'totals':{'sites':len(live),'inspections':tot('inspections'),'images':tot('images'),'approved_images':tot('approved_images'),'items':tot('items'),
                      'items_with_defects':tot('items_with_defects'),'poor_or_critical':tot('poor_or_critical'),'models':tot('models'),'boxes_3d':tot('boxes_3d'),'jobs_running':tot('jobs_running')},
            'activity':[{'date':k,**v} for k,v in activity.items()],'latest':latest_out,'latest_for':site_id,'sites':sites,'jobs':jobs}
@app.get('/api/v1/sites/{site_id}/inspections-summary')
def site_inspections_summary(site_id:int,db:Session=Depends(get_db)):
    """The tower's inspections, newest first, each with its files, QC progress, detection runs and 3D models."""
    if not db.get(Site,site_id):raise HTTPException(404,'Site not found')
    out=[];rows=db.scalars(select(Inspection).where(Inspection.site_id==site_id).order_by(Inspection.created_at.desc(),Inspection.id.desc())).all()
    for x,base in zip(rows,inspection_dicts(db,rows)):
        cnt=lambda q:db.scalar(q) or 0
        m=select(func.count()).select_from(Media).where(Media.inspection_id==x.id)
        latest_job=db.scalar(select(Job).where(Job.inspection_id==x.id).order_by(Job.id.desc()))
        out.append(base|{'photos':cnt(m.where(Media.parent_media_id.is_(None),Media.content_type.like('image/%'))),
            'videos':cnt(m.where(Media.parent_media_id.is_(None),Media.content_type.like('video/%'))),
            'images':cnt(m.where(Media.content_type.like('image/%'))),
            'approved_images':cnt(select(func.count()).select_from(ImageReview).where(ImageReview.inspection_id==x.id,ImageReview.status=='approved')),
            'detections':cnt(select(func.count()).select_from(Detection).where(Detection.inspection_id==x.id)),
            'items_with_defects':cnt(select(func.count()).select_from(Annotation).where(Annotation.inspection_id==x.id,Annotation.condition_grade.in_(['Fair','Poor','Critical']))),
            'models':[{'id':md.id,'dense':md.dense,'status':md.status} for md in db.scalars(select(Model3D).where(Model3D.inspection_id==x.id).order_by(Model3D.id.desc()))],
            'latest_job':{'id':latest_job.id,'kind':latest_job.kind,'status':latest_job.status,'progress':latest_job.progress,'detail':latest_job.detail} if latest_job else None})
    return out
@app.get('/api/v1/sites/{site_id}')
def site_detail(site_id:int,db:Session=Depends(get_db)):
    x=db.get(Site,site_id)
    if not x:raise HTTPException(404,'Site not found')
    return to_dict(x)
def inspection_dicts(db,rows):
    """Inspections with who uploaded their files and where their QC stands; the same few queries for one or all of them."""
    ids=[x.id for x in rows];image=Media.content_type.like('image/%');Frame=aliased(Media)
    if not ids:return []
    images=dict(db.execute(select(Media.inspection_id,func.count()).where(Media.inspection_id.in_(ids),image).group_by(Media.inspection_id)).all())
    # a video without frames has nothing to approve yet, so its inspection is not finished
    waiting=dict(db.execute(select(Media.inspection_id,func.count()).where(Media.inspection_id.in_(ids),Media.content_type.like('video/%'),Media.parent_media_id.is_(None),
                            ~select(Frame.id).where(Frame.parent_media_id==Media.id).exists()).group_by(Media.inspection_id)).all())
    qc={};uploads={}
    for i,name,n,at in db.execute(select(ImageReview.inspection_id,ImageReview.reviewed_by,func.count(),func.max(ImageReview.reviewed_at)).join(Media,Media.id==ImageReview.media_id)
            .where(ImageReview.inspection_id.in_(ids),ImageReview.status=='approved',ImageReview.frame_index==0,image).group_by(ImageReview.inspection_id,ImageReview.reviewed_by)):
        qc.setdefault(i,[]).append({'name':name,'images':n,'last_at':at})
    for model,top in ((Media,Media.parent_media_id.is_(None)),(PointCloudFile,True)):
        for i,name,n in db.execute(select(model.inspection_id,model.uploaded_by,func.count()).where(model.inspection_id.in_(ids),top).group_by(model.inspection_id,model.uploaded_by)):
            u=uploads.setdefault(i,{});u[name]=u.get(name,0)+n
    out=[]
    for x in rows:
        by=sorted(qc.get(x.id,[]),key=lambda r:-r['images']);total=images.get(x.id,0);approved=sum(r['images'] for r in by);left=waiting.get(x.id,0)
        out.append(to_dict(x)|{'uploads':[{'name':k,'files':n} for k,n in sorted(uploads.get(x.id,{}).items(),key=lambda kv:-kv[1])],
            'qc':{'status':'not_started' if not approved else 'done' if approved>=total and not left else 'in_progress','approved':approved,'images':total,'videos_waiting':left,
                  'reviewers':by,'last_at':max((r['last_at'] for r in by),default=None)}})
    return out
@app.get('/api/v1/inspections')
def inspections(site_id:int|None=None,db:Session=Depends(get_db)):
    q=select(Inspection)
    if site_id:q=q.where(Inspection.site_id==site_id)
    return inspection_dicts(db,db.scalars(q.order_by(Inspection.id.desc())).all())
@app.post('/api/v1/inspections',status_code=201)
def create_inspection(data:InspectionIn,request:Request,db:Session=Depends(get_db)):
    if not db.get(Site,data.site_id):raise HTTPException(404,'Site not found')
    uid,name=who(request)
    x=Inspection(site_id=data.site_id,label=data.label,inspected_by=(data.inspected_by or '').strip() or None,created_by_id=uid,created_by=name)
    db.add(x);db.flush();log_event(db,request,'inspection',x.id,'created',inspection_id=x.id,label=x.label);db.commit();db.refresh(x);return inspection_dicts(db,[x])[0]
@app.patch('/api/v1/inspections/{inspection_id}')
def update_inspection(inspection_id:int,data:InspectionUpdate,request:Request,db:Session=Depends(get_db)):
    """Who inspected the tower on site (typed in, so older inspections can be completed too)."""
    x=db.get(Inspection,inspection_id)
    if not x:raise HTTPException(404,'Inspection not found')
    new=(data.inspected_by or '').strip() or None
    if new!=x.inspected_by:log_event(db,request,'inspection',x.id,'changed',inspection_id=x.id,label=x.label,changes=row_changes(x,{'inspected_by':new},{}));x.inspected_by=new
    db.commit();db.refresh(x);return inspection_dicts(db,[x])[0]
@app.post('/api/v1/inspections/{inspection_id}/media',status_code=201)
async def upload(inspection_id:int,request:Request,file:UploadFile=File(...),db:Session=Depends(get_db)):
    code=await run_in_threadpool(_upload_place,db,inspection_id)
    if not code:raise HTTPException(404,'Site not found')
    if file.content_type not in ALLOWED:raise HTTPException(415,'Unsupported image/video type')
    name=Path(file.filename or 'upload').name[:255]
    key=media_paths.upload_key(code,inspection_id,name,file.content_type,ALLOWED[file.content_type])
    target=ROOT/key;target.parent.mkdir(parents=True,exist_ok=True);size=0;sha=hashlib.sha256()
    try:
        with target.open('wb') as out:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>MAX_SIZE:raise HTTPException(413,'File too large')
                sha.update(chunk);out.write(chunk)
        await run_in_threadpool(storage.push,target)
        uid,by=who(request);x=Media(inspection_id=inspection_id,filename=name,storage_key=key,content_type=file.content_type,sha256=sha.hexdigest(),size_bytes=size,uploaded_by_id=uid,uploaded_by=by,uploaded_at=now())
        def save():
            db.add(x);db.commit();db.refresh(x)
            queue_thumbs(x.id,key,x.content_type,release=True)  # previews from the file still on disk, then (bucket mode) it goes
            return to_dict(x)
        return await run_in_threadpool(save)
    except Exception:
        target.unlink(missing_ok=True)
        raise
# ---------- uploaded point clouds (optional; replace COLMAP's dense reconstruction) ----------
POINTCLOUD_MAX=int(os.getenv('POINTCLOUD_MAX_BYTES',str(10*1024**3)))
def _pc_dict(x):return to_dict(x)|{'role':'sidecar' if '.'+x.file_format in pointcloud_mod.SIDECAR_EXT else 'cloud','copc_url':copc_url(x)}
@app.post('/api/v1/inspections/{inspection_id}/pointclouds',status_code=201)
async def upload_pointcloud(inspection_id:int,request:Request,background:BackgroundTasks,file:UploadFile=File(...),db:Session=Depends(get_db)):
    """A point cloud for this inspection (.las .laz .ply .xyz .pts .txt .csv) or its sidecar (.lax index, .prj coordinate system)."""
    code=await run_in_threadpool(_upload_place,db,inspection_id);name=Path(file.filename or 'cloud').name[:255];ext=Path(name).suffix.lower()
    if ext not in pointcloud_mod.CLOUD_EXT|pointcloud_mod.SIDECAR_EXT:raise HTTPException(415,'Point clouds: .las .laz .e57 .ply .xyz .pts .txt .csv (sidecars .lax .prj)')
    key=(media_paths.inspection_root(code or 'SITE',inspection_id)/'pointclouds'/f'{uuid.uuid4().hex[:12]}_{media_paths._segment(Path(name).stem,"cloud",70)}{ext}').as_posix()
    target=ROOT/key;target.parent.mkdir(parents=True,exist_ok=True);size=0;sha=hashlib.sha256()
    try:
        with target.open('wb') as out:
            while chunk:=await file.read(4*1024*1024):
                size+=len(chunk)
                if size>POINTCLOUD_MAX:raise HTTPException(413,f'Point cloud larger than {POINTCLOUD_MAX//1024**3} GB')
                sha.update(chunk);out.write(chunk)
        await run_in_threadpool(storage.push,target);await run_in_threadpool(storage.release,target)
        uid,by=who(request);x=PointCloudFile(inspection_id=inspection_id,filename=name,storage_key=key,file_format=ext[1:],size_bytes=size,sha256=sha.hexdigest(),uploaded_by_id=uid,uploaded_by=by)
        def save():
            db.add(x);db.commit();db.refresh(x);queue_copc(background,db,x);return _pc_dict(x)
        return await run_in_threadpool(save)
    except Exception:
        target.unlink(missing_ok=True);raise
# ---------- chunked uploads: large files arrive in parts so every request stays far below the proxy's 300 s limit ----------
UPLOAD_PART=int(os.getenv('UPLOAD_PART_BYTES',str(32*1024*1024)))
# Uploads in progress are rows (ChunkedUpload, ChunkedPart), not variables: the parts reach different server processes.
def _chunked_get(uid):
    with SessionLocal() as db:s=db.get(ChunkedUpload,uid)
    if not s:raise HTTPException(404,'Upload session not found; start the upload again')
    return s
def _chunked_claim(db,uid):
    """Delete the rows (not committed). False when another request already finished or cancelled this upload."""
    db.execute(select(ChunkedUpload.id).where(ChunkedUpload.id==uid).with_for_update())  # a part arriving now waits, then finds the upload gone
    db.execute(delete(ChunkedPart).where(ChunkedPart.upload_id==uid))
    return db.execute(delete(ChunkedUpload).where(ChunkedUpload.id==uid)).rowcount>0
def _chunked_save_part(uid,number,etag,digest):
    with SessionLocal() as db:
        for _ in range(2):  # a retried part can arrive twice at once: the second look finds the first one's row
            if not db.get(ChunkedUpload,uid):break
            p=db.get(ChunkedPart,(uid,number)) or ChunkedPart(upload_id=uid,number=number)
            p.etag,p.digest=etag,digest;db.add(p)
            try:db.commit();return
            except IntegrityError:db.rollback()
    raise HTTPException(404,'Upload session not found; start the upload again')
class ChunkedStartIn(BaseModel):
    kind:str=Field(pattern='^(media|pointcloud)$');filename:str=Field(min_length=1,max_length=255);size:int=Field(gt=0);content_type:str=''
@app.post('/api/v1/inspections/{inspection_id}/chunked-uploads',status_code=201)
def start_chunked(inspection_id:int,body:ChunkedStartIn,db:Session=Depends(get_db)):
    inspection=db.get(Inspection,inspection_id)
    if not inspection:raise HTTPException(404,'Inspection not found')
    site=db.get(Site,inspection.site_id);code=site.code if site else 'SITE';name=Path(body.filename).name[:255];ext=Path(name).suffix.lower()
    if body.kind=='pointcloud':
        if ext not in pointcloud_mod.CLOUD_EXT|pointcloud_mod.SIDECAR_EXT:raise HTTPException(415,'Point clouds: .las .laz .e57 .ply .xyz .pts .txt .csv (sidecars .lax .prj)')
        if body.size>POINTCLOUD_MAX:raise HTTPException(413,f'Point cloud larger than {POINTCLOUD_MAX//1024**3} GB')
        key=(media_paths.inspection_root(code,inspection.id)/'pointclouds'/f'{uuid.uuid4().hex[:12]}_{media_paths._segment(Path(name).stem,"cloud",70)}{ext}').as_posix()
    else:
        if body.content_type not in ALLOWED:raise HTTPException(415,'Unsupported image/video type')
        if body.size>MAX_SIZE:raise HTTPException(413,'File too large')
        key=media_paths.upload_key(code,inspection.id,name,body.content_type,ALLOWED[body.content_type])
    for s in db.scalars(select(ChunkedUpload).where(ChunkedUpload.started_at<now()-dt.timedelta(days=1))).all():  # abandoned for a day
        db.expunge(s);claimed=_chunked_claim(db,s.id);db.commit()
        if claimed:_abort_chunked(s)
    target=ROOT/key;target.parent.mkdir(parents=True,exist_ok=True)
    s3=storage.multipart_start(target) if storage.enabled() else (None,None)
    if not s3[0]:target.write_bytes(b'')
    uid=uuid.uuid4().hex;parts=math.ceil(body.size/UPLOAD_PART)
    db.add(ChunkedUpload(id=uid,inspection_id=inspection_id,kind=body.kind,name=name,ext=ext,key=key,size=body.size,content_type=body.content_type,
                         s3_key=s3[0],s3_id=s3[1],parts=parts,part_size=UPLOAD_PART));db.commit()
    return {'upload_id':uid,'part_size':UPLOAD_PART,'parts':parts}
def _abort_chunked(s):
    if s.s3_id:storage.multipart_abort(s.s3_key,s.s3_id)
    if s.completed:storage.delete(ROOT/s.key)  # already assembled in the bucket: never leave an unlisted object behind
    (ROOT/s.key).unlink(missing_ok=True)
@app.put('/api/v1/chunked-uploads/{upload_id}/parts/{number}')
async def chunked_part(upload_id:str,number:int,request:Request):
    s=await run_in_threadpool(_chunked_get,upload_id)
    if not 1<=number<=s.parts:raise HTTPException(400,'Bad part number')
    data=await request.body();expect=min(s.part_size,s.size-(number-1)*s.part_size)
    if len(data)!=expect:raise HTTPException(400,f'Part {number} should be {expect} bytes, got {len(data)}')
    def store():
        etag=None
        try:
            if s.s3_id:etag=storage.multipart_part(s.s3_key,s.s3_id,number,data)
            else:
                with (ROOT/s.key).open('r+b') as out:out.seek((number-1)*s.part_size);out.write(data)
        except Exception:_chunked_get(upload_id);raise  # cancelled while this part was arriving: 404, not a server error
        _chunked_save_part(upload_id,number,etag,hashlib.sha256(data).hexdigest())
    await run_in_threadpool(store);return {'part':number,'bytes':len(data)}
@app.post('/api/v1/chunked-uploads/{upload_id}/complete',status_code=201)
def chunked_complete(upload_id:str,request:Request,background:BackgroundTasks,db:Session=Depends(get_db)):
    s=_chunked_get(upload_id);got={p.number:p for p in db.scalars(select(ChunkedPart).where(ChunkedPart.upload_id==upload_id)).all()};db.close()
    missing=[n for n in range(1,s.parts+1) if n not in got]
    if missing:
        _chunked_get(upload_id)  # finished by another request just now: 404
        raise HTTPException(409,f'{len(missing)} part(s) missing, first {missing[0]}')
    if s.s3_id and not s.completed:
        storage.multipart_complete(s.s3_key,s.s3_id,{n:p.etag for n,p in got.items()})
        db.execute(update(ChunkedUpload).where(ChunkedUpload.id==upload_id).values(completed=True));db.commit()  # a failed database write can be retried; cancelling now deletes the assembled file
    sha=hashlib.sha256(b''.join(bytes.fromhex(got[n].digest) for n in range(1,s.parts+1))).hexdigest()  # digest of the 32 MB part digests
    uid,by=who(request)
    if s.kind=='pointcloud':
        x=PointCloudFile(uploaded_by_id=uid,uploaded_by=by,inspection_id=s.inspection_id,filename=s.name,storage_key=s.key,file_format=s.ext[1:],size_bytes=s.size,sha256=sha)
    else:x=Media(uploaded_by_id=uid,uploaded_by=by,uploaded_at=now(),inspection_id=s.inspection_id,filename=s.name,storage_key=s.key,content_type=s.content_type,sha256=sha,size_bytes=s.size)
    if not _chunked_claim(db,upload_id):db.rollback();raise HTTPException(404,'Upload session not found; it was already completed or cancelled')
    db.add(x);db.commit();db.refresh(x)  # one transaction: the session goes exactly when the file appears
    if s.kind=='pointcloud':queue_copc(background,db,x)  # the browser copy (COPC) is built on the GPU worker
    else:queue_thumbs(x.id,x.storage_key,x.content_type)  # previews ready before anyone opens the photo
    return _pc_dict(x) if s.kind=='pointcloud' else to_dict(x)
@app.delete('/api/v1/chunked-uploads/{upload_id}',status_code=204)
def chunked_cancel(upload_id:str,db:Session=Depends(get_db)):
    s=db.get(ChunkedUpload,upload_id)
    if s:
        db.expunge(s);claimed=_chunked_claim(db,upload_id);db.commit();db.close()
        if claimed:_abort_chunked(s)
    return Response(status_code=204)
# ---------- COPC for the browser (Potree streams every point by level of detail) ----------
COPC_LINK_HOURS=12
_signing_cache:bytes|None=None
def _signing_key()->bytes:
    """URL_SIGNING_KEY, or a random key kept in the database: a link signed by one server process must open on the others."""
    global _signing_cache
    if _signing_cache is None:
        value=os.getenv('URL_SIGNING_KEY')
        if not value:
            with SessionLocal() as db:
                if not db.get(ServerSetting,'url_signing_key'):
                    db.add(ServerSetting(key='url_signing_key',value=uuid.uuid4().hex+uuid.uuid4().hex))
                    try:db.commit()
                    except IntegrityError:db.rollback()  # another process was first: use its key
                value=db.get(ServerSetting,'url_signing_key').value
        _signing_cache=value.encode()
    return _signing_cache
def _copc_key(x):
    p=PurePosixPath(x.storage_key);stem=p.name[:-len('.copc.laz')] if p.name.lower().endswith('.copc.laz') else p.stem
    return str(p.with_name(f'{stem}.copc.laz'))
def _copc_sig(file_id,exp):return hmac.new(_signing_key(),f'copc:{file_id}:{exp}'.encode(),hashlib.sha256).hexdigest()[:32]
def copc_url(x):
    """A link Potree can fetch without the sign-in header (copc.js sends plain range requests): signed, valid for hours."""
    if x.copc_status!='ready' or not x.copc_key:return None
    exp=int(time.time())+COPC_LINK_HOURS*3600;name=quote(PurePosixPath(x.copc_key).name)
    return f'/api/v1/copc/{x.id}/{exp}/{_copc_sig(x.id,exp)}/{name}'
def queue_copc(background,db,x):
    """Convert an uploaded LAS/LAZ to COPC on the GPU worker (a COPC upload is used as it is)."""
    if '.'+x.file_format not in ('.las','.laz'):return
    if x.filename.lower().endswith('.copc.laz'):x.copc_key,x.copc_status,x.copc_points=x.storage_key,'ready',None;db.commit();return
    x.copc_status,x.copc_error='queued',None;db.commit();gpu.start(background,'convert_pointcloud',file_id=x.id)
def _copc_prepare(db,file_id):
    x=db.get(PointCloudFile,file_id)
    if not x:raise HTTPException(404,'Point cloud not found')
    x.copc_status='converting';db.commit();return {'key':x.storage_key,'out':_copc_key(x)}
def _copc_apply(db,r,file_id):
    x=db.get(PointCloudFile,file_id)
    if x:x.copc_key,x.copc_status,x.copc_points,x.copc_error=_copc_key(x),'ready',int(r['points']),None;db.commit()
    return {'file_id':file_id,'points':r['points']}
def _copc_fail(db,error,file_id):
    x=db.get(PointCloudFile,file_id)
    if x:x.copc_status,x.copc_error='failed',str((error or {}).get('detail') or error)[:2000];db.commit()
gpu.register('convert_pointcloud',prepare=_copc_prepare,apply=_copc_apply,fail=_copc_fail)
@app.post('/api/v1/pointclouds/{file_id}/convert',status_code=202)
def convert_pointcloud(file_id:int,background:BackgroundTasks,db:Session=Depends(get_db)):
    """(Re)build the browser copy of an uploaded LAS/LAZ."""
    x=db.get(PointCloudFile,file_id)
    if not x:raise HTTPException(404,'Point cloud not found')
    if '.'+x.file_format not in ('.las','.laz'):raise HTTPException(409,'Only LAS/LAZ files are converted for the browser')
    if x.copc_status in ('queued','converting'):raise HTTPException(409,'This file is already being converted')
    if colmap_state()=='worker_offline' and gpu.REMOTE:raise HTTPException(503,'The GPU worker is offline: start backend/run-worker.ps1 on the GPU machine')
    queue_copc(background,db,x);return _pc_dict(x)
@app.get('/api/v1/copc/{file_id}/{exp}/{sig}/{name}')
def copc_file(file_id:int,exp:int,sig:str,name:str,request:Request):
    """The COPC by byte range (public route: the signature in the link is the permission). Potree sends dozens of range
    requests at once: the database is only asked for the file's key, and the connection is back in the pool before the
    bytes stream (holding one per stream used up the pool and stalled the whole app)."""
    if exp<time.time() or not hmac.compare_digest(sig,_copc_sig(file_id,exp)):raise HTTPException(403,'This point cloud link has expired: reload the page')
    with SessionLocal() as db:
        x=db.get(PointCloudFile,file_id);key=x.copc_key if x else None
    if not key:raise HTTPException(404,'Point cloud not found')
    path=ROOT/key;cache={'Cache-Control':'private, max-age=3600'}
    if path.is_file():return FileResponse(path,media_type='application/octet-stream',headers=cache)
    found=storage.stream(path,request.headers.get('range'))
    if not found:raise HTTPException(404,'Point cloud file not found in storage')
    body,status,headers=found
    return StreamingResponse(body,status_code=status,headers={**headers,**cache},media_type='application/octet-stream')
@app.get('/api/v1/inspections/{inspection_id}/pointclouds')
def pointclouds(inspection_id:int,db:Session=Depends(get_db)):
    return [_pc_dict(x) for x in db.scalars(select(PointCloudFile).where(PointCloudFile.inspection_id==inspection_id).order_by(PointCloudFile.id)).all()]
@app.delete('/api/v1/pointclouds/{file_id}',status_code=204)
def delete_pointcloud(file_id:int,request:Request,db:Session=Depends(get_db)):
    x=db.get(PointCloudFile,file_id)
    if not x:raise HTTPException(404,'Point cloud not found')
    for key in {x.storage_key,x.copc_key}-{None}:(ROOT/key).unlink(missing_ok=True);storage.delete(ROOT/key)
    log_event(db,request,'files',x.inspection_id,'deleted','1 point cloud file',inspection_id=x.inspection_id,changes=[x.filename])
    db.delete(x);db.commit();return Response(status_code=204)
@app.post('/api/v1/inspections/{inspection_id}/pointcloud-model',status_code=202)
def build_pointcloud_model(inspection_id:int,request:Request,background:BackgroundTasks,db:Session=Depends(get_db)):
    """3D model from the uploaded point cloud(s): no photogrammetry (COLMAP is not used). The photos' camera positions and
    directions are read from their drone metadata, so the 3D equipment boxes work as usual. Videos take part through
    their extracted frames (made by AI detection): position and gimbal angles from the video's telemetry, the lens
    measured on the cloud."""
    if not db.get(Inspection,inspection_id):raise HTTPException(404,'Inspection not found')
    files=db.scalars(select(PointCloudFile).where(PointCloudFile.inspection_id==inspection_id)).all()
    if not any('.'+f.file_format in pointcloud_mod.CLOUD_EXT for f in files):raise HTTPException(409,'Upload a point cloud (.las, .laz, .ply, .xyz ...) first')
    if colmap_state()=='worker_offline':raise HTTPException(503,'The GPU worker is offline: start backend/run-worker.ps1 on the GPU machine')
    items=db.scalars(select(Media).where(Media.inspection_id==inspection_id,Media.parent_media_id.is_(None))).all()
    photos=[m for m in items if m.content_type.startswith('image/')];videos=[m for m in items if m.content_type.startswith('video/')]
    nframes=db.scalar(select(func.count()).select_from(Media).where(Media.parent_media_id.in_([v.id for v in videos])))if videos else 0
    # every photo and video frame: their poses are read from metadata (no COLMAP image limit) and each one adds votes for the 3D boxes
    job=Job(inspection_id=inspection_id,kind='reconstruction',status='queued',stage='reconstruction',media_ids=[m.id for m in photos+videos],
            detail=f'Queued 3D model from point cloud · {sum(1 for f in files if "."+f.file_format in pointcloud_mod.CLOUD_EXT)} cloud file(s), {len(photos)} photo(s)'
                   +(f', {nframes} frame(s) of {len(videos)} video(s)' if nframes else f' ({len(videos)} video(s) without frames yet: run AI detection on them first)' if videos else ''))
    start_run(db,request,job,'3D model from point cloud');m3=Model3D(inspection_id=inspection_id,job_id=job.id,dense=True,status='queued',quality={'source':'pointcloud'});db.add(m3);db.commit()
    gpu.start(background,'run_pointcloud_model',job_id=job.id,model_id=m3.id);return to_dict(job)|{'model_id':m3.id}
def _pc_prepare(db,job_id,model_id):
    job,m3=db.get(Job,job_id),db.get(Model3D,model_id);job.status=m3.status='running';db.commit()
    files=db.scalars(select(PointCloudFile).where(PointCloudFile.inspection_id==job.inspection_id).order_by(PointCloudFile.id)).all()
    items=db.scalars(select(Media).where(Media.id.in_(job.media_ids or []))).all()
    photos=sorted([m for m in items if m.content_type.startswith('image/') and m.parent_media_id is None],key=lambda m:(m.filename.lower(),m.id))
    videos={m.id:m for m in items if m.content_type.startswith('video/')}
    frames=db.scalars(select(Media).where(Media.parent_media_id.in_(list(videos))).order_by(Media.parent_media_id,Media.frame_index)).all() if videos else []
    return {'work':f'{job.inspection_id}_{job.id}','clouds':[f.storage_key for f in files],'photos':[m.storage_key for m in photos],'photo_ids':[m.id for m in photos],
            'frames':[{'id':f.id,'key':f.storage_key,'t':f.frame_time,'video':f.parent_media_id,'video_key':videos[f.parent_media_id].storage_key,
                       'video_name':videos[f.parent_media_id].filename} for f in frames]}
def _pc_apply(db,r,job_id,model_id):
    job,m3=db.get(Job,job_id),db.get(Model3D,model_id)
    m3.quality=r;m3.status='completed';m3.url=f'/recon/{job.inspection_id}_{job.id}/'+r['files']['web_points']
    job.status='completed';job.progress=100;job.stage='done';info=r.get('pointcloud') or {};al=info.get('alignment')
    job.detail=(f"3D model from point cloud: {info.get('points_total',0):,} points ({info.get('points_used',0):,} used)"
                +(f" · {r['registered_images']}/{r['images_total']} photos aligned (ICP {al['icp_rms_m']} m, {al['inliers_pct']}% on the cloud)" if al else f" · {r.get('boxes_note','')}")
                +(f" · {r['warning']}" if r.get('warning') else '')+f" · {r['seconds']}s")[:2000]
    db.commit();auto_boxes(db,m3);auto_fit(db,m3);return {'model_id':m3.id,'status':m3.status}
def _pc_fail(db,error,job_id,model_id):_recon_fail(db,error,job_id,model_id,True)
gpu.register('run_pointcloud_model',prepare=_pc_prepare,apply=_pc_apply,fail=_pc_fail,progress=lambda *a,**k:_job_progress(*a,**k))  # defined further down
@app.delete('/api/v1/media/{media_id}',status_code=204)
def delete_media(media_id:int,request:Request,db:Session=Depends(get_db)):
    """Remove an upload (and the frames extracted from it): used to cancel an upload. Refused once the file has been
    processed or reviewed (detections, approved boxes), so review work is never lost this way."""
    m=db.get(Media,media_id)
    if not m:raise HTTPException(404,'Media not found')
    items=[m,*db.scalars(select(Media).where(Media.parent_media_id==m.id)).all()];ids=[x.id for x in items]
    for model,label in ((Detection,'detections'),(Annotation,'approved boxes'),(ImageReview,'reviews')):
        if db.scalar(select(func.count()).select_from(model).where(model.media_id.in_(ids))):
            raise HTTPException(409,f'{m.filename} already has {label}; it can no longer be removed as an upload')
    for x in items:
        path=ROOT/x.storage_key;path.unlink(missing_ok=True);storage.delete(path);yolo_labels.delete_label(path)
        _drop_thumbs(x.id)
    log_event(db,request,'files',m.inspection_id,'deleted','1 file, not processed yet',inspection_id=m.inspection_id,changes=[m.filename])
    for x in sorted(items,key=lambda x:x.parent_media_id is None):db.delete(x)  # frames before their video
    db.commit();return Response(status_code=204)
@app.get('/api/v1/inspections/{inspection_id}/media')
def media(inspection_id:int,db:Session=Depends(get_db)):
    items=db.scalars(select(Media).where(Media.inspection_id==inspection_id)).all();top={m.id:(m.parent_media_id or m.id) for m in items};work=Counter()
    for model in (Detection,ImageReview,Annotation):  # review work on a file (or its video frames): deleting it needs a manager
        for mid,n in db.execute(select(model.media_id,func.count()).where(model.media_id.in_(list(top))).group_by(model.media_id)).all():work[top.get(mid,mid)]+=n
    return [to_dict(m)|{'url':f'/uploads/{m.storage_key}','processed':work[m.id]>0} for m in items]
class MediaDeleteIn(BaseModel):
    media_ids:list[int]=Field(min_length=1,max_length=20000)
def purge_media(db,items,event):
    """Remove uploads for good: the stored files (originals, video frames, thumbnails), their detections, reviews and
    approved boxes, and the detection ids in the 3D boxes' evidence. 3D models built with a removed photo are marked:
    the build named its photos by position, so their boxes need the model rebuilt first."""
    ids=[x.id for x in items];removed={'files':0,'detections':0,'reviews':0,'approved_boxes':0,'models_affected':0}
    det_ids=set(db.scalars(select(Detection.id).where(Detection.media_id.in_(ids))).all())
    for model,key in ((Annotation,'approved_boxes'),(ImageReview,'reviews'),(Detection,'detections')):  # what refers to a row goes before it (Postgres checks)
        removed[key]=db.execute(delete(model).where(model.media_id.in_(ids))).rowcount or 0
    forget_target(db,'photo',ids)
    inspections={x.inspection_id for x in items}
    if det_ids:
        for c in db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.inspection_id.in_(inspections))).all():
            if set(c.detection_ids or [])&det_ids:c.detection_ids=[d for d in c.detection_ids if d not in det_ids]
    gone=set(ids)
    for m3 in db.scalars(select(Model3D).where(Model3D.inspection_id.in_(inspections))).all():
        job=db.get(Job,m3.job_id) if m3.job_id else None
        if job and job.kind=='reconstruction' and gone&set(job.media_ids or []):
            m3.quality={**(m3.quality or {}),'photos_removed':int((m3.quality or {}).get('photos_removed',0))+len(gone&set(job.media_ids))};removed['models_affected']+=1
    for x in items:
        path=ROOT/x.storage_key;path.unlink(missing_ok=True);storage.delete(path);yolo_labels.delete_label(path);removed['files']+=1
        _drop_thumbs(x.id)
    for x in sorted(items,key=lambda x:x.parent_media_id is None):db.delete(x)  # frames before their video
    lost=[f'{removed[k]:,} {t}' for k,t in (('detections','detections'),('reviews','photo approvals'),('approved_boxes','approved boxes')) if removed[k]]
    event.detail+=f' with {", ".join(lost)}' if lost else ''
    db.commit();return removed
@app.post('/api/v1/inspections/{inspection_id}/media/delete')
def delete_media_files(inspection_id:int,data:MediaDeleteIn,request:Request,db:Session=Depends(get_db)):
    """Delete wrongly uploaded photos/videos of an inspection from storage and the database. Files that already have
    detections, reviews or approved boxes are deleted with that work, which needs the manager role."""
    top=db.scalars(select(Media).where(Media.inspection_id==inspection_id,Media.id.in_(data.media_ids),Media.parent_media_id.is_(None))).all()
    if not top:raise HTTPException(404,'None of these files belong to this inspection')
    items=top+db.scalars(select(Media).where(Media.parent_media_id.in_([m.id for m in top]))).all();ids=[x.id for x in items]
    worked=any(db.scalar(select(func.count()).select_from(model).where(model.media_id.in_(ids))) for model in (Detection,ImageReview,Annotation))
    user=getattr(request.state,'auth_user',None)
    if worked and user is not None and not auth.allowed(user,'delete'):
        raise HTTPException(403,'Some of these files already have detections or reviews: deleting them needs the permission to delete')
    event=log_event(db,request,'files',inspection_id,'deleted',f'{len(top)} file{"s" if len(top)!=1 else ""}',inspection_id=inspection_id,changes=file_list([m.filename for m in top]))
    return {'deleted':len(top),'frames':len(items)-len(top),**purge_media(db,items,event)}
# ---------- deleting a whole inspection ----------
def inspection_code(i):return f'INS-{i:04d}'
def _inspection_contents(db,i):
    n=lambda model,*w:db.scalar(select(func.count()).select_from(model).where(model.inspection_id==i,*w)) or 0
    top=Media.parent_media_id.is_(None)
    return {'photos':n(Media,top,Media.content_type.like('image/%')),'videos':n(Media,top,Media.content_type.like('video/%')),'frames':n(Media,Media.parent_media_id.is_not(None)),
            'point_clouds':n(PointCloudFile),'detections':n(Detection),'approved_photos':n(ImageReview,ImageReview.status=='approved'),'approved_boxes':n(Annotation),
            'models':n(Model3D,Model3D.status=='completed'),'boxes_3d':n(RegistrationCandidate)}
def _inspection_busy(db,i):
    """Why the inspection cannot be deleted right now, or None. Jobs that only wait for a worker never start by themselves."""
    if job:=db.scalar(select(Job).where(Job.inspection_id==i,Job.status.in_(['queued','running'])).limit(1)):
        return f"{'A 3D build' if job.kind=='reconstruction' else 'AI detection'} is {job.status} for this inspection: wait until it has finished"
    of={'job_id':select(Job.id).where(Job.inspection_id==i),'model_id':select(Model3D.id).where(Model3D.inspection_id==i),'file_id':select(PointCloudFile.id).where(PointCloudFile.inspection_id==i),
        'media_id':select(Media.id).where(Media.inspection_id==i)}
    tasks=db.scalars(select(WorkerTask.payload).where(WorkerTask.status.in_(['queued','running']))).all()
    if any(isinstance(p,dict) and p.get(k) is not None and db.scalar(q.where(q.selected_columns[0]==p[k])) for p in tasks for k,q in of.items()):
        return 'The GPU worker is still working on this inspection: wait until it has finished'
    if any(i in (ids or []) for ids in db.scalars(select(TrainingRun.inspection_ids).where(TrainingRun.status.in_(TRAIN_ACTIVE)))):
        return 'A training run is using the photos of this inspection: wait until it has finished'
    if db.scalar(select(ChunkedUpload.id).where(ChunkedUpload.inspection_id==i,ChunkedUpload.started_at>now()-dt.timedelta(hours=1)).limit(1)):
        return 'A file is being uploaded to this inspection: wait until the upload has finished, or cancel it'
@app.get('/api/v1/inspections/{inspection_id}/contents')
def inspection_contents(inspection_id:int,db:Session=Depends(get_db)):
    """What deleting this inspection would remove, and why it cannot be deleted right now (busy)."""
    if not db.get(Inspection,inspection_id):raise HTTPException(404,'Inspection not found')
    c=_inspection_contents(db,inspection_id);return {'code':inspection_code(inspection_id),'contents':c,'empty':not any(c.values()),'busy':_inspection_busy(db,inspection_id)}
def _remove_inspection_files(i,keys,media_ids,job_ids):
    """The stored files of a deleted inspection (after the database commit: a failed delete there must not cost files)."""
    left=0;roots=set()
    for k in keys:
        p=PurePosixPath(k).parts
        if len(p)>4 and p[0]=='sites' and p[2]=='inspections' and p[3]==f'INS-{i:06d}':roots.add('/'.join(p[:4]))
    for folder in [*(ROOT/r for r in sorted(roots)),*(reconstruct.RECON_DIR/f'{i}_{j}' for j in job_ids)]:
        try:left+=storage.delete_tree(folder)
        except Exception as e:left+=1;print(f'[delete] inspection {i}: {folder.name}: {e}',flush=True)
    for k in keys:  # files stored before every inspection had its own folder
        if not any(k.startswith(r+'/') for r in roots):path=ROOT/k;path.unlink(missing_ok=True);storage.delete(path);yolo_labels.delete_label(path)
    with ThreadPoolExecutor(8) as pool:list(pool.map(_drop_thumbs,media_ids))
    if left:print(f'[delete] inspection {i}: {left} stored file(s) could not be deleted',flush=True)
@app.delete('/api/v1/inspections/{inspection_id}')
def delete_inspection(inspection_id:int,request:Request,background:BackgroundTasks,confirm:str='',db:Session=Depends(get_db)):
    """Delete an inspection with its files, detections, approvals and 3D models, for good (managers and admins). One that
    is not empty needs confirm=INS-0012, its code. What people did in it stays on the Activity page."""
    i=inspection_id;x=db.scalar(select(Inspection).where(Inspection.id==i).with_for_update())
    if not x:raise HTTPException(404,'Inspection not found')
    if why:=_inspection_busy(db,i):raise HTTPException(409,why)
    c=_inspection_contents(db,i)
    if any(c.values()) and confirm.strip().upper()!=inspection_code(i):raise HTTPException(409,f'This inspection is not empty: confirm with its code {inspection_code(i)}')
    media=db.execute(select(Media.id,Media.storage_key).where(Media.inspection_id==i)).all();clouds=db.execute(select(PointCloudFile.storage_key,PointCloudFile.copc_key).where(PointCloudFile.inspection_id==i)).all()
    keys=list({*(k for _,k in media),*(k for r in clouds for k in r if k)});job_ids=list(db.scalars(select(Job.id).where(Job.inspection_id==i)))
    stale=db.scalars(select(ChunkedUpload).where(ChunkedUpload.inspection_id==i)).all();aborted=[]
    for s in stale:
        db.expunge(s)
        if _chunked_claim(db,s.id):aborted.append(s)
    structures=set(db.scalars(select(StructureFit.structure_id).where(StructureFit.inspection_id==i)))
    models=select(Model3D.id).where(Model3D.inspection_id==i);gone=lambda model,*w:db.execute(delete(model).where(*(w or (model.inspection_id==i,))).execution_options(synchronize_session=False))
    gone(CadScene,CadScene.model_id.in_(models))
    for model in (Annotation,ImageReview,RegistrationCandidate,StructureFit,Detection,Model3D,PointCloudFile):gone(model)  # what refers to a row goes before it
    if lone:=structures-set(db.scalars(select(StructureFit.structure_id).where(StructureFit.structure_id.in_(structures)))):  # measured in this inspection only
        forget_target(db,'structure',lone);gone(Structure,Structure.id.in_(lone))
    gone(Media,Media.inspection_id==i,Media.parent_media_id.is_not(None));gone(Media);gone(Job)
    forget_inspection(db,i)
    words=(('photos','photo','photos'),('videos','video','videos'),('point_clouds','point cloud','point clouds'),('detections','detection','detections'),('approved_photos','photo approval','photo approvals'),
           ('approved_boxes','approved box','approved boxes'),('models','3D model','3D models'),('boxes_3d','3D box','3D boxes'))
    log_event(db,request,'inspection',-i,'deleted',', '.join(f'{c[k]:,} {one if c[k]==1 else many}' for k,one,many in words if c[k]) or 'It was empty',
              inspection_id=-i,site_id=x.site_id,label=x.label)
    db.delete(x)
    try:db.commit()
    except IntegrityError:db.rollback();raise HTTPException(409,'Something was added to this inspection just now: try again')
    for s in aborted:_abort_chunked(s)
    background.add_task(_remove_inspection_files,i,keys,[m for m,_ in media],job_ids)
    return {'deleted':inspection_code(i),**c}
def start_run(db,request,job,name,detail=''):
    """Add a job with the name of the person who started it."""
    job.started_by_id,job.started_by=who(request);db.add(job);db.flush();log_event(db,request,'run',job.id,'started',detail,inspection_id=job.inspection_id,label=name)
@app.post('/api/v1/inspections/{inspection_id}/process',status_code=202)
def process(inspection_id:int,request:Request,background:BackgroundTasks,media_ids:list[int]|None=Query(None),only_new:bool=False,db:Session=Depends(get_db)):
    """Run YOLO over the inspection's uploaded files (videos are split into frames first).
    media_ids limits the run to those uploads; only_new skips uploads already covered by a completed run."""
    if not db.get(Inspection,inspection_id):raise HTTPException(404,'Inspection not found')
    if (state:=detector_state()['status'])!='ready':
        why='the GPU worker is offline: start backend/run-worker.ps1 on the GPU machine' if state=='worker_offline' else f'YOLO detector {state}'
        x=Job(inspection_id=inspection_id,status='awaiting_worker',stage='not_configured',detail=f'{why[0].upper()+why[1:]}. This starter does not fabricate detections or model reconstructions.')
        start_run(db,request,x,'AI detection','waiting: '+why);db.commit();db.refresh(x);return to_dict(x)
    top=db.scalars(select(Media.id).where(Media.inspection_id==inspection_id,Media.parent_media_id.is_(None))).all()
    if not top:raise HTTPException(409,'Upload media before processing')
    scope=None
    if media_ids:
        scope=[i for i in media_ids if i in top]
        if not scope:raise HTTPException(422,'None of these media are uploads of this inspection')
    if only_new:
        done=completed_runs(db,inspection_id);scope=[i for i in (scope or top) if not any(covers(j,i) for j in done)]
        if not scope:raise HTTPException(409,'Nothing new to process: every upload already has detections')
    if scope is None:scope=list(top)  # a full run still records its files (None only on runs made before this change)
    tower=inspection_tower(db,db.get(Inspection,inspection_id))
    x=Job(inspection_id=inspection_id,kind='detection',status='queued',stage='detection',media_ids=scope,
          detail=f'Queued for YOLO detection ({tower} tower · {detector_state(tower).get("model")}) · '+(f'{len(scope)} file(s)' if scope is not None else 'all files'))
    start_run(db,request,x,'AI detection',f'{len(scope)} file(s)');db.commit();db.refresh(x);gpu.start(background,'run_detection',job_id=x.id);return to_dict(x)
def completed_runs(db,inspection_id):
    return db.scalars(select(Job).where(Job.inspection_id==inspection_id,Job.kind=='detection',Job.status=='completed').order_by(Job.id.desc())).all()
def covers(job,upload_id):return job.media_ids is None or upload_id in job.media_ids
# Detection job: prepare (files and existing video frames) -> tasks.detect on the GPU -> apply (frames + boxes)
def _job_progress(db,stage,pct,detail,job_id,**_):
    job=db.get(Job,job_id);job.stage=stage;job.progress=max(0,min(100,int(pct)));job.detail=detail;db.commit()
def _detection_prepare(db,job_id):
    job=db.get(Job,job_id);q=select(Media).where(Media.inspection_id==job.inspection_id,Media.parent_media_id.is_(None))
    items=db.scalars((q if job.media_ids is None else q.where(Media.id.in_(job.media_ids))).order_by(Media.id)).all()
    job.status='running';db.commit()
    def frames_of(m):  # frames extracted by an earlier run are reused
        kids=db.scalars(select(Media).where(Media.parent_media_id==m.id).order_by(Media.frame_index)).all()
        return [{'id':k.id,'storage_key':k.storage_key} for k in kids] or None
    tower=inspection_tower(db,db.get(Inspection,job.inspection_id))
    return {'model':detector_state(tower).get('model'),'tower_type':tower,'items':[{'id':m.id,'filename':m.filename,'content_type':m.content_type,'storage_key':m.storage_key,
            'frames':frames_of(m) if m.content_type.startswith('video/') else None} for m in items]}
def _detection_apply(db,result,job_id):
    job=db.get(Job,job_id);name=result.get('model') or detector_state(inspection_tower(db,db.get(Inspection,job.inspection_id))).get('model') or 'yolo';counts=Counter();nframes=0;failed,ok_ids=[],[]
    for f in result['files']:
        if not f['ok']:failed.append(f['error']);continue
        video=db.get(Media,f['id']);by_index={}
        if f['new_frames']:
            have={k.frame_index:k for k in db.scalars(select(Media).where(Media.parent_media_id==video.id))}  # another run may have made them meanwhile
            for fr in f['new_frames']:
                if fr['frame_index'] not in have:
                    have[fr['frame_index']]=Media(inspection_id=video.inspection_id,parent_media_id=video.id,content_type='image/jpeg',**fr);db.add(have[fr['frame_index']])
            db.flush();by_index={i:k.id for i,k in have.items()}
        for t in f['targets']:
            media_id=t['media_id'] if 'media_id' in t else by_index[t['frame_index']]
            nframes+=media_id!=f['id']
            db.add_all(Detection(job_id=job.id,inspection_id=job.inspection_id,media_id=media_id,frame_index=0,image_width=t['w'],image_height=t['h'],model_name=name,**b) for b in t['boxes'])
            counts.update(b['class_name'] for b in t['boxes'])
        ok_ids.append(f['id'])
    if failed and not ok_ids:raise RuntimeError('; '.join(failed))
    top=', '.join(f'{k} {v}' for k,v in counts.most_common(5))
    job.media_ids=ok_ids;job.status='completed';job.progress=100;job.stage='detection'  # failed files stay "not processed", so only_new retries them
    job.detail=f'{counts.total()} detections in {len(ok_ids)} file(s)'+(f' incl. {nframes} video frames' if nframes else '')+f' · {name}'+(f' · {top}' if top else '')+(f' · FAILED {len(failed)}: '+'; '.join(failed) if failed else '')
    db.commit()
    if counts:
        m=db.scalar(select(Model3D).where(Model3D.inspection_id==job.inspection_id,Model3D.status=='completed').order_by(Model3D.id.desc()).limit(1))
        if m:auto_boxes(db,m)
    return {'job_id':job.id,'status':job.status}
def _detection_fail(db,error,job_id):
    db.rollback();job=db.get(Job,job_id);job.status='failed';job.detail=f"Detection failed: {error['detail']}"[:2000];db.commit()
gpu.register('run_detection',prepare=_detection_prepare,apply=_detection_apply,fail=_detection_fail,progress=_job_progress)
def run_detection(job_id:int):gpu.run_local('run_detection',{'job_id':job_id})
@app.get('/api/v1/jobs')
def jobs(db:Session=Depends(get_db)):return [to_dict(x) for x in db.scalars(select(Job).order_by(Job.id.desc())).all()]
@app.post('/api/v1/jobs/{job_id}/cancel')
def cancel_job(job_id:int,request:Request,db:Session=Depends(get_db)):
    """Cancel a job still waiting for the GPU worker (e.g. a second click). A job already running there cannot be stopped part-way."""
    from .models import WorkerTask
    job=db.get(Job,job_id)
    if not job:raise HTTPException(404,'Job not found')
    if not gpu.REMOTE:raise HTTPException(409,'Jobs run in this server process here and cannot be cancelled')
    tasks=[t for t in db.scalars(select(WorkerTask).where(WorkerTask.status.in_(('queued','running')))).all() if (t.payload or {}).get('job_id')==job_id]
    if any(t.status=='running' for t in tasks) or job.status=='running':raise HTTPException(409,'This job is already running on the GPU worker and cannot be stopped part-way')
    if not tasks:raise HTTPException(409,f'Job is {job.status.replace("_"," ")}, not waiting in the queue')
    done=db.execute(update(WorkerTask).where(WorkerTask.id.in_([t.id for t in tasks]),WorkerTask.status=='queued')
                    .values(status='failed',error={'status':499,'detail':'Cancelled'},finished_at=now())).rowcount
    if done!=len(tasks):db.rollback();raise HTTPException(409,'The GPU worker picked this job up just now')
    job.status='cancelled';job.stage='cancelled';job.detail='Cancelled before it started'
    for m in db.scalars(select(Model3D).where(Model3D.job_id==job_id)).all():m.status='cancelled'
    uid,_=who(request);log_event(db,request,'run',job.id,'cancelled',inspection_id=job.inspection_id,label='AI detection' if job.kind=='detection' else '3D model',after=(job.started_by or 'Not recorded') if job.started_by_id!=uid else None)
    db.commit();return to_dict(job)
@app.get('/api/v1/jobs/{job_id}')
def job_detail(job_id:int,db:Session=Depends(get_db)):
    x=db.get(Job,job_id)
    if not x:raise HTTPException(404,'Job not found')
    return to_dict(x)
@app.get('/api/v1/inspections/{inspection_id}/detections')
def detections(inspection_id:int,job_id:int|None=None,media_id:int|None=None,class_name:str|None=None,min_conf:float=0,db:Session=Depends(get_db)):
    q=select(Detection).where(Detection.inspection_id==inspection_id,Detection.confidence>=min_conf)
    if job_id is not None:q=q.where(Detection.job_id==job_id)
    else:  # per file, the latest completed run that covered it (runs can be limited to new uploads)
        runs=completed_runs(db,inspection_id);by_job={}
        for m in db.scalars(select(Media).where(Media.inspection_id==inspection_id)).all():
            j=next((j for j in runs if covers(j,m.parent_media_id or m.id)),None)
            if j:by_job.setdefault(j.id,[]).append(m.id)
        if not by_job:return []
        q=q.where(or_(*(and_(Detection.job_id==j,Detection.media_id.in_(ms)) for j,ms in by_job.items())))
    if media_id:q=q.where(Detection.media_id==media_id)
    if class_name:q=q.where(Detection.class_name==class_name)
    return [to_dict(x) for x in db.scalars(q.order_by(Detection.media_id,Detection.frame_index,Detection.confidence.desc())).all()]
def model_classes():
    return {int(k):v for k,v in gpu.info('detector',{}).get('classes',{}).items()} if gpu.REMOTE else detector.class_names()
def class_catalog(db):
    # the class table (app/classes.py): the fixed list in order, then every class added since. A class of the detection
    # model that is not in the table yet is added (keeping the model's id when it is free).
    names=fixed_classes.catalog(db)
    for k,v in sorted(model_classes().items()):
        if v not in names:
            try:cid,_=fixed_classes.add(db,v,'detection model',k);names[v]=cid
            except Exception:db.rollback()
    return names
@app.get('/api/v1/classes')
def classes(counts:bool=False,db:Session=Depends(get_db)):
    """Every detection class in id order; counts=true adds approved boxes and model detections per class."""
    rows=[{'id':i,'name':n} for n,i in sorted(class_catalog(db).items(),key=lambda x:(x[1],x[0]))]
    if counts:
        ann=dict(db.execute(select(Annotation.class_name,func.count()).group_by(Annotation.class_name)).all())
        det=dict(db.execute(select(Detection.class_name,func.count()).group_by(Detection.class_name)).all())
        model=model_classes();model_names=set(model.values())
        rows=[r|{'approved_boxes':ann.get(r['name'],0),'detections':det.get(r['name'],0),'in_model':r['name'] in model_names} for r in rows]
    return rows
class ClassIn(BaseModel):
    name:str=Field(min_length=1,max_length=100)
@app.post('/api/v1/classes',status_code=201)
def add_class(data:ClassIn,request:Request,db:Session=Depends(get_db)):
    """Add a detection class: it gets the next class id. A name that exists already is refused."""
    name=fixed_classes.clean(data.name)
    if not name:raise HTTPException(422,'Class name is empty')
    if any(n.lower()==name.lower() for n in class_catalog(db)):raise HTTPException(409,f'Class {name!r} already exists')
    user=getattr(request.state,'auth_user',None)
    cid,_=fixed_classes.add(db,name,user.email if user else None)
    return {'id':cid,'name':name}
@app.get('/api/v1/inspections/{inspection_id}/reviews')
def reviews(inspection_id:int,db:Session=Depends(get_db)):
    return [to_dict(x) for x in db.scalars(select(ImageReview).where(ImageReview.inspection_id==inspection_id).order_by(ImageReview.media_id,ImageReview.frame_index)).all()]
@app.get('/api/v1/media/{media_id}/annotations')
def media_annotations(media_id:int,frame_index:int=0,db:Session=Depends(get_db)):
    if not db.get(Media,media_id):raise HTTPException(404,'Media not found')
    r=db.scalar(select(ImageReview).where(ImageReview.media_id==media_id,ImageReview.frame_index==frame_index))
    return {'review':to_dict(r) if r else None,'annotations':[to_dict(a) for a in db.scalars(select(Annotation).where(Annotation.review_id==r.id).order_by(Annotation.id)).all()] if r else [],
            'history':[to_dict(e) for e in db.scalars(select(ReviewEvent).where(ReviewEvent.kind=='photo',ReviewEvent.target_id==media_id).order_by(ReviewEvent.id.desc()).limit(50)).all()]}
def vendor_fields(b,class_name):
    # manufacturer only applies to vendor classes; a box relabelled to e.g. bolts drops it
    m=(b.manufacturer or '').strip()
    if class_name not in vendor.VENDOR_CLASSES or not m:return {}
    ai=b.vendor_source=='ai'
    return {'manufacturer':m,'product_model':(b.product_model or '').strip() or None,'vendor_source':'ai' if ai else 'reviewer','vendor_confidence':b.vendor_confidence if ai else None,'vendor_evidence':b.vendor_evidence if ai or b.vendor_basis=='reviewer_choice' else None,
            'vendor_basis':b.vendor_basis if ai or b.vendor_basis=='reviewer_choice' else None}  # keep the record of which AI candidates a reviewer picked from
def condition_fields(b):
    if b.condition_grade not in condition.GRADES:return {}
    ai=b.condition_source=='ai';keys=('type','severity','extent_percent','location','evidence','source','confirmed')
    defects=[{k:d.get(k) for k in keys if k in d} for d in (b.condition_defects or []) if d.get('type') in condition.DEFECT_TYPES][:20]
    return {'condition_grade':b.condition_grade,'condition_score':b.condition_score,'condition_defects':defects,'condition_source':'ai' if ai else 'reviewer',
            'condition_confidence':b.condition_confidence if ai else None,'condition_verified':b.condition_verified if ai else None,'condition_summary':(b.condition_summary or '')[:600] or None}
@app.put('/api/v1/media/{media_id}/annotations')
def approve_annotations(media_id:int,data:ReviewIn,request:Request,db:Session=Depends(get_db)):
    """Approve the reviewed box set for one image: replaces its annotations and marks the model detections accepted/corrected/rejected."""
    m=db.get(Media,media_id)
    if not m:raise HTTPException(404,'Media not found')
    if data.workflow not in WORKFLOWS:raise HTTPException(422,'Invalid workflow')
    if data.job_id is not None and getattr(db.get(Job,data.job_id),'inspection_id',None)!=m.inspection_id:raise HTTPException(422,'Job does not belong to this inspection')
    ids=[b.detection_id for b in data.boxes if b.detection_id is not None]
    if len(set(ids))!=len(ids):raise HTTPException(422,'A detection can only be kept once')
    dets={d.id:d for d in db.scalars(select(Detection).where(Detection.id.in_(ids),Detection.media_id==media_id,Detection.frame_index==data.frame_index)).all()}
    if len(dets)!=len(ids):raise HTTPException(422,'Unknown detection for this image')
    W,H=data.image_width,data.image_height;names=class_catalog(db);new_classes=[]
    r=db.scalar(select(ImageReview).where(ImageReview.media_id==media_id,ImageReview.frame_index==data.frame_index))
    if not r:r=ImageReview(inspection_id=m.inspection_id,media_id=media_id,frame_index=data.frame_index);db.add(r)
    elif not r.reviewed_by and not db.scalar(select(ReviewEvent.id).where(ReviewEvent.kind=='photo',ReviewEvent.target_id==media_id).limit(1)):
        db.add(ReviewEvent(kind='photo',target_id=media_id,action='approved',detail=f'{r.box_count} boxes',at=r.reviewed_at,label=m.filename,inspection_id=m.inspection_id));db.flush()  # approved before names were recorded
    old=db.execute(select(Annotation.__table__).where(Annotation.review_id==r.id).order_by(Annotation.id)).all() if r.id else None  # None: first approval
    after=previous(request,r,r.id is not None);old_notes=r.notes or '';r.reviewed_by_id,r.reviewed_by=who(request);new=[]
    r.status='approved';r.workflow=data.workflow;r.job_id=data.job_id;r.box_count=len(data.boxes);r.notes=data.notes;r.reviewed_at=now();db.flush()
    db.execute(delete(Annotation).where(Annotation.review_id==r.id))
    for b in data.boxes:
        x1,x2=sorted(min(max(v,0),W) for v in (b.x1,b.x2));y1,y2=sorted(min(max(v,0),H) for v in (b.y1,b.y2))
        if x2-x1<1 or y2-y1<1:db.rollback();raise HTTPException(422,f'Box for {b.class_name} is smaller than 1 px')
        name=fixed_classes.clean(b.class_name)
        if not name:db.rollback();raise HTTPException(422,'A box has no class name')
        if name not in names:new_classes.append(name);names[name]=max(names.values(),default=-1)+1  # registered below, after the review is saved
        d=dets.get(b.detection_id)
        same=d is not None and d.class_name==name and all(abs(getattr(d,k)-v)<0.5 for k,v in zip(('x1','y1','x2','y2'),(x1,y1,x2,y2)))
        if d:d.review_status='accepted' if same else 'corrected'
        v=vendor_fields(b,name)|condition_fields(b)
        new.append(Annotation(review_id=r.id,inspection_id=m.inspection_id,media_id=media_id,frame_index=data.frame_index,detection_id=b.detection_id,source='manual' if d is None else 'model' if same else 'model_edited',class_id=names[name],class_name=name,confidence=d.confidence if d else None,x1=x1,y1=y1,x2=x2,y2=y2,image_width=W,image_height=H,**v))
    db.add_all(new);changes=None if old is None else box_changes(old,new)+([] if old_notes==data.notes else ['Review note changed'])
    log_event(db,request,'photo',media_id,'approved',f'{len(new)} boxes',inspection_id=m.inspection_id,label=m.filename,after=after,changes=changes)
    if data.job_id is not None:
        db.execute(update(Detection).where(Detection.job_id==data.job_id,Detection.media_id==media_id,Detection.frame_index==data.frame_index,Detection.id.not_in(ids)).values(review_status='rejected'))
    db.commit()
    for name in new_classes:  # new class names get a permanent id (the boxes above already use the next ids in order)
        cid,_=fixed_classes.add(db,name,'QC review',names[name])
        if cid!=names[name]:db.execute(update(Annotation).where(Annotation.review_id==r.id,Annotation.class_name==name).values(class_id=cid));db.commit();names[name]=cid
    if m.content_type.startswith('image/') and data.frame_index==0:  # YOLO training label beside the image (video frames are their own image rows)
        anns=db.scalars(select(Annotation).where(Annotation.review_id==r.id).order_by(Annotation.id)).all()
        try:yolo_labels.write_label(ROOT/m.storage_key,anns,W,H,names)
        except OSError as e:print(f'YOLO label for media {media_id} not written: {e}')  # the approval itself is saved
    return media_annotations(media_id,data.frame_index,db)
def _annotate():
    try:
        from . import annotate
    except ImportError:raise HTTPException(503,'Annotated output needs Pillow: pip install -r requirements.txt')
    return annotate
def output_boxes(db,m,source,job_id=None,min_conf=0.0):
    """(boxes, size the boxes are measured in, source used) to draw on one image."""
    if source in ('auto','approved'):
        r=db.scalar(select(ImageReview).where(ImageReview.media_id==m.id,ImageReview.frame_index==0))
        if r:
            anns=db.scalars(select(Annotation).where(Annotation.review_id==r.id)).all()
            return [to_dict(a) for a in anns],(anns[0].image_width,anns[0].image_height) if anns else None,'approved'
        if source=='approved':return None,None,'approved'
    if job_id is None:  # the latest completed run that covered this file (runs can be limited to new uploads)
        job_id=next((j.id for j in completed_runs(db,m.inspection_id) if covers(j,m.parent_media_id or m.id)),None)
    dets=db.scalars(select(Detection).where(Detection.job_id==job_id,Detection.media_id==m.id,Detection.frame_index==0,Detection.confidence>=min_conf)).all()
    return [to_dict(d) for d in dets],(dets[0].image_width,dets[0].image_height) if dets else None,'model'
def output_name(m):
    p=Path(m.filename);return f'{p.stem}_detections{p.suffix.lower() or ".jpg"}'
@app.get('/api/v1/media/{media_id}/annotated')
def annotated_image(media_id:int,source:str='auto',job_id:int|None=None,min_conf:float=0,labels:bool=True,db:Session=Depends(get_db)):
    """The image with its boxes drawn on and its original metadata (EXIF/GPS/XMP/ICC/IPTC) kept.
    source: approved = QC'd annotations, model = detector output, auto = approved if the image was reviewed, else model."""
    if source not in {'auto','model','approved'}:raise HTTPException(422,'source must be auto, model or approved')
    m=db.get(Media,media_id)
    if not m:raise HTTPException(404,'Media not found')
    if not m.content_type.startswith('image/'):raise HTTPException(422,'Annotated output is available for images only')
    annotate=_annotate();boxes,seen,used=output_boxes(db,m,source,job_id,min_conf)
    if boxes is None:raise HTTPException(404,'Image has no approved annotations')
    data,mime=annotate.render(storage.fetch(ROOT/m.storage_key),boxes,seen,labels)
    return Response(data,media_type=mime,headers={'Content-Disposition':f"attachment; filename*=UTF-8''{quote(output_name(m))}",'X-Annotation-Source':used,'X-Box-Count':str(len(boxes))})
@app.get('/api/v1/inspections/{inspection_id}/annotated.zip')
def annotated_zip(inspection_id:int,source:str='auto',min_conf:float=0,labels:bool=True,db:Session=Depends(get_db)):
    """Every image of an inspection with boxes drawn and metadata kept. With source=approved, unreviewed images are skipped."""
    if source not in {'auto','model','approved'}:raise HTTPException(422,'source must be auto, model or approved')
    items=[m for m in db.scalars(select(Media).where(Media.inspection_id==inspection_id).order_by(Media.id)).all() if m.content_type.startswith('image/')]
    if not items:raise HTTPException(404,'No images in this inspection')
    annotate=_annotate();tmp=tempfile.NamedTemporaryFile(suffix='.zip',delete=False);names=set();written=0
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:  # images are already compressed
            for m in items:
                boxes,seen,_=output_boxes(db,m,source,None,min_conf)
                if boxes is None:continue
                name=output_name(m)
                if name in names:name=f'{Path(name).stem}_{m.id}{Path(name).suffix}'
                names.add(name);z.writestr(name,annotate.render(storage.fetch(ROOT/m.storage_key),boxes,seen,labels)[0]);written+=1
        tmp.close()
    except Exception:
        tmp.close();os.unlink(tmp.name);raise
    if not written:os.unlink(tmp.name);raise HTTPException(404,'No approved images in this inspection')
    return FileResponse(tmp.name,media_type='application/zip',filename=f'INS-{inspection_id:04d}_annotated.zip',background=BackgroundTask(os.unlink,tmp.name))
def reviewer_tags(db,class_name):
    return db.scalars(select(Annotation).where(Annotation.class_name==class_name,Annotation.vendor_source=='reviewer',Annotation.manufacturer.is_not(None),Annotation.manufacturer!='Unknown').order_by(Annotation.id.desc())).all()
@app.get('/api/v1/vendors')
def vendors(db:Session=Depends(get_db)):
    d=dict(gpu.info('vendor',{})) if gpu.REMOTE else vendor.info()
    if not d.get('classes'):  # remote worker offline: the tagging lists still work, only the AI is unavailable
        d={'classes':vendor.VENDOR_CLASSES,'manufacturers':{c:vendor.manufacturers(c)+['Unknown'] for c in vendor.VENDOR_CLASSES},
           'ai':{'status':'worker_offline','model':vendor.VLM_MODEL or None,'compare_model':None,'url':None},'folder_references':{},'library_manufacturers':{}}
    d['reviewer_references']={c:len(reviewer_tags(db,c)) for c in vendor.VENDOR_CLASSES};return d
def vendor_references(db,class_name,media_id,box):
    """Reviewer-confirmed crops of known equipment [{manufacturer, storage_key, box, size}], newest first. The box being
    identified is left out so it can't match itself; catalog photos are added by the GPU side (tasks.vendor_suggestion)."""
    refs,taken=[],{}
    for a in reviewer_tags(db,class_name):
        if taken.get(a.manufacturer,0)>=vendor.REFS_PER_VENDOR:continue
        ix=max(0,min(a.x2,box.x2)-max(a.x1,box.x1))*max(0,min(a.y2,box.y2)-max(a.y1,box.y1))
        if a.media_id==media_id and ix>0.5*min((a.x2-a.x1)*(a.y2-a.y1),(box.x2-box.x1)*(box.y2-box.y1)):continue
        m=db.get(Media,a.media_id)
        if not m:continue
        refs.append({'manufacturer':a.manufacturer,'storage_key':m.storage_key,'box':{k:getattr(a,k) for k in ('x1','y1','x2','y2')},'size':[a.image_width,a.image_height]})
        taken[a.manufacturer]=taken.get(a.manufacturer,0)+1
    return refs
@app.get('/api/v1/vendor-references')
def vendor_reference_library(class_name:str,manufacturer:str|None=None):
    """Reference photos for the reviewer to compare against; match=false views are shown but not used by the AI."""
    return [{k:r.get(k,'') for k in ('manufacturer','model','view','status','page','notes')}|{'match':r['match'],'url':'/vendor-refs/'+quote(r['file'])}
            for r in sorted(vendor.library(class_name),key=vendor.view_rank) if manufacturer is None or r['manufacturer'].lower()==manufacturer.lower()]
@app.post('/api/v1/media/{media_id}/vendor-suggestion')
def vendor_suggestion(media_id:int,box:VendorBoxIn):
    """Ask the local VLM which manufacturer made the equipment in one box. A suggestion only; nothing is saved."""
    return gpu.call('vendor_suggestion',media_id=media_id,box=box.model_dump())
def _vendor_prepare(db,media_id,box):
    m=db.get(Media,media_id);box=VendorBoxIn(**box)
    if not m:raise HTTPException(404,'Media not found')
    if box.class_name not in vendor.VENDOR_CLASSES:raise HTTPException(422,f'Manufacturer suggestions cover {", ".join(vendor.VENDOR_CLASSES)}')
    return {'storage_key':m.storage_key,'box':box.model_dump(),'class_name':box.class_name,'refs':vendor_references(db,box.class_name,media_id,box)}
gpu.register('vendor_suggestion',prepare=_vendor_prepare,apply=lambda db,result,**_:result,lane='quick')
@app.post('/api/v1/media/{media_id}/condition-assessment')
def condition_assessment(media_id:int,box:VendorBoxIn):
    """Condition of the equipment in one box from the local VLM, re-checked by a second model when defects are found. Nothing is saved."""
    return gpu.call('condition_assessment',media_id=media_id,box=box.model_dump())
def _condition_prepare(db,media_id,box):
    m=db.get(Media,media_id)
    if not m:raise HTTPException(404,'Media not found')
    return {'storage_key':m.storage_key,'box':VendorBoxIn(**box).model_dump()}
gpu.register('condition_assessment',prepare=_condition_prepare,apply=lambda db,result,**_:result,lane='quick')
def defects_text(ds):return '; '.join(f"{d.get('type')} {d.get('severity','')} ~{d.get('extent_percent','?')}% @ {d.get('location','')}" for d in ds or [])
def rust_percent(ds):return max([d.get('extent_percent') or 0 for d in ds if d.get('type') in ('rust','corrosion')],default=0) if ds is not None else None
@app.get('/api/v1/inspections/{inspection_id}/annotations.csv')
def annotations_csv(inspection_id:int,db:Session=Depends(get_db)):
    """Approved annotations of an inspection, one row per box, including manufacturer tags."""
    output=io.StringIO();w=csv.writer(output)
    w.writerow(['image','media_id','class','x1','y1','x2','y2','box_source','model_confidence','manufacturer','product_model','vendor_source','vendor_confidence','vendor_basis','vendor_evidence','condition_grade','health_score','rust_percent','defects','condition_source','condition_verified','condition_summary','reviewed_at','workflow','reviewed_by'])
    for a,m,r in db.execute(select(Annotation,Media,ImageReview).join(Media,Media.id==Annotation.media_id).join(ImageReview,ImageReview.id==Annotation.review_id).where(Annotation.inspection_id==inspection_id).order_by(Media.id,Annotation.id)):
        w.writerow([m.filename,m.id,a.class_name,round(a.x1,1),round(a.y1,1),round(a.x2,1),round(a.y2,1),a.source,a.confidence,a.manufacturer,a.product_model,a.vendor_source,a.vendor_confidence,a.vendor_basis,a.vendor_evidence,a.condition_grade,a.condition_score,rust_percent(a.condition_defects),defects_text(a.condition_defects),a.condition_source,a.condition_verified,a.condition_summary,r.reviewed_at.isoformat(),r.workflow,r.reviewed_by or ''])
    return StreamingResponse(iter([output.getvalue()]),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="INS-{inspection_id:04d}_annotations.csv"'})
@app.get('/api/v1/sites/{site_id}/inventory')
def site_inventory(site_id:int,inspection_id:int|None=None,db:Session=Depends(get_db)):
    """Observed equipment of a tower from approved images: per image, its approved boxes with manufacturer and condition,
    plus summaries. One physical asset seen in two images appears twice - matching them is identity reconciliation, not done here."""
    site=db.get(Site,site_id)
    if not site:raise HTTPException(404,'Site not found')
    insp=db.scalars(select(Inspection).where(Inspection.site_id==site_id).order_by(Inspection.id.desc())).all()
    ids=[i.id for i in insp if inspection_id in (None,i.id)]
    # plain rows, not ORM objects: a tower has thousands of photos
    allm=db.execute(select(Media.id,Media.inspection_id,Media.filename,Media.storage_key,Media.content_type,Media.parent_media_id,Media.frame_index,Media.frame_time)
                    .where(Media.inspection_id.in_(ids)).order_by(Media.inspection_id.desc(),Media.id)).all();names={m.id:m.filename for m in allm}
    media=[m for m in allm if m.content_type.startswith('image/')]
    reviews={r.media_id:r for r in db.scalars(select(ImageReview).where(ImageReview.inspection_id.in_(ids),ImageReview.frame_index==0)).all()}
    items={}
    for a in db.execute(select(Annotation.__table__).where(Annotation.review_id.in_([r.id for r in reviews.values()])).order_by(Annotation.id)).mappings():items.setdefault(a['media_id'],[]).append(dict(a))
    by_class,grades,makers,defect_types,verified={},Counter(),Counter(),Counter(),Counter()
    images=[]
    for m in media:
        r=reviews.get(m.id);its=items.get(m.id,[])
        for a in its:
            c=by_class.setdefault(a['class_name'],{'class_name':a['class_name'],'class_id':a['class_id'],'count':0,'manufacturers':Counter(),'grades':Counter(),'defects':0})
            g=a['condition_grade'] or 'Not assessed';c['count']+=1;c['grades'][g]+=1;grades[g]+=1
            if a['manufacturer']:c['manufacturers'][a['manufacturer']]+=1;makers[a['manufacturer']]+=1
            for d in a['condition_defects'] or []:defect_types[d.get('type')]+=1;c['defects']+=1
            if a['condition_verified']:verified[a['condition_verified']]+=1
        images.append({'media_id':m.id,'inspection_id':m.inspection_id,'filename':m.filename,'url':f'/uploads/{m.storage_key}','status':r.status if r else 'pending',
                       'video':names.get(m.parent_media_id),'frame_index':m.frame_index,'frame_time':m.frame_time,
                       'reviewed_at':r.reviewed_at if r else None,'reviewed_by':r.reviewed_by if r else None,'workflow':r.workflow if r else None,'notes':r.notes if r else '',
                       'image_width':its[0]['image_width'] if its else None,'image_height':its[0]['image_height'] if its else None,'items':its})
    issues=sum(grades[g] for g in ('Fair','Poor','Critical'))
    return fast_json({'site':to_dict(site),'inspections':[to_dict(i) for i in insp],'images':images,'summary':{
        'images_total':len(images),'images_approved':sum(i['status']=='approved' for i in images),'items':sum(len(i['items']) for i in images),
        'items_with_defects':issues,'grades':dict(grades),'manufacturers':dict(makers.most_common()),'defect_types':dict(defect_types.most_common()),'verified':dict(verified),
        'by_class':sorted(({**c,'manufacturers':dict(c['manufacturers'].most_common()),'grades':dict(c['grades'])} for c in by_class.values()),key=lambda c:-c['count'])}})
def _flight_photos(photos,limit=None):
    """At most RECON_MAX_IMAGES photos, spread evenly over the whole flight (file-name order = capture order), so a long
    flight is not cut to its first part. Stored as the build job's media_ids, which every later step (build, scale,
    registration) reads back through _photo_keys."""
    ordered=sorted(photos,key=lambda m:(m.filename.lower(),m.id));n=limit or reconstruct.MAX_IMAGES
    return ordered if len(ordered)<=n else [ordered[round(i*(len(ordered)-1)/(n-1))] for i in range(n)]
def _photo_keys(items):
    """Photos of a build in the order the build used them (reconstruct.prepare_images names them photos/00000 ... by this order)."""
    return [m.storage_key for m in sorted(items,key=lambda m:(m.filename.lower(),m.id)) if m.content_type.startswith('image/') and m.parent_media_id is None]
class ScaleIn(BaseModel):
    m_per_unit:float=Field(gt=0,le=1e6)
    reference_m:float|None=Field(None,gt=0)       # the known real length that was measured ...
    reference_units:float|None=Field(None,gt=0)   # ... and its length in model units
    note:str|None=Field(None,max_length=200)
def _set_scale(db,model,value):
    q=dict(model.quality or {})
    if value is None:q.pop('scale',None)
    else:q['scale']=value|{'set_at':now().isoformat()}
    model.quality=q;db.commit();db.refresh(model);return (model.quality or {}).get('scale')
def _completed_model(db,model_id):
    m=db.get(Model3D,model_id)
    if not m or m.status!='completed' or m.job_id is None:raise HTTPException(404,'Completed 3D model not found')
    return m
@app.get('/api/v1/models/{model_id}/scale')
def model_scale(model_id:int,db:Session=Depends(get_db)):
    """Metres per model unit, or null when the model has not been scaled (measurements are then in model units only)."""
    return (_completed_model(db,model_id).quality or {}).get('scale')
@app.post('/api/v1/models/{model_id}/scale/detect')
def detect_model_scale(model_id:int):
    """Scale from the photos' GPS / RTK positions (runs where the photos are: here or on the GPU worker)."""
    return gpu.call('model_scale',model_id=model_id)
def _scale_prepare(db,model_id):
    m=_completed_model(db,model_id);job=db.get(Job,m.job_id)
    return {'work':f'{m.inspection_id}_{m.job_id}','photos':_photo_keys(db.scalars(select(Media).where(Media.id.in_(job.media_ids or []))).all() if job else [])}
gpu.register('model_scale',prepare=_scale_prepare,apply=lambda db,result,model_id:_set_scale(db,db.get(Model3D,model_id),result),lane='quick')
@app.put('/api/v1/models/{model_id}/scale')
def set_model_scale(model_id:int,data:ScaleIn,request:Request,background:BackgroundTasks,db:Session=Depends(get_db)):
    """Manual calibration: a reviewer measured something of known length (e.g. a 2.6 m antenna) in the model. A Generate CAD
    waiting for a scale then goes on."""
    m=_completed_model(db,model_id);log_event(db,request,'model',model_id,'scaled',inspection_id=m.inspection_id,label=f'3D model #{model_id}');out=_set_scale(db,m,{'method':'manual',**data.model_dump(exclude_none=True)})
    if ((m.quality or {}).get('structures_fit') or {}).get('state')=='needs_scale':_fit_state(db,m,'queued');gpu.start(background,'fit_structures',model_id=model_id)
    return out
@app.delete('/api/v1/models/{model_id}/scale',status_code=204)
def clear_model_scale(model_id:int,request:Request,db:Session=Depends(get_db)):
    m=_completed_model(db,model_id);log_event(db,request,'model',model_id,'scale_removed',inspection_id=m.inspection_id,label=f'3D model #{model_id}');_set_scale(db,m,None);return Response(status_code=204)
def model_dict(x):
    d=to_dict(x);files=(x.quality or {}).get('files',{});base=f'/recon/{x.inspection_id}_{x.job_id}/'
    return d|{'urls':{k:base+v for k,v in files.items()}}
@app.get('/api/v1/reconstruction')
def reconstruction_info():return gpu.info('reconstruction',{'status':'worker_offline','colmap':None}) if gpu.REMOTE else reconstruct.info()
def colmap_state():return reconstruction_info().get('status','worker_offline')
@app.get('/api/v1/inspections/{inspection_id}/models')
def models_3d(inspection_id:int,db:Session=Depends(get_db)):
    return [model_dict(x) for x in db.scalars(select(Model3D).where(Model3D.inspection_id==inspection_id,Model3D.job_id.is_not(None)).order_by(Model3D.id.desc())).all()]
@app.get('/api/v1/inspections/{inspection_id}/model')
def model(inspection_id:int,db:Session=Depends(get_db)):
    x=db.scalar(select(Model3D).where(Model3D.inspection_id==inspection_id,Model3D.status=='completed').order_by(Model3D.id.desc()).limit(1))
    return model_dict(x) if x else {'status':'not_available','message':'No 3D model yet: build one on the 3D Reconstruction page.'}
@app.get('/api/v1/models/{model_id}/registrations')
def registrations(model_id:int,db:Session=Depends(get_db)):
    return [to_dict(x) for x in db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==model_id).order_by(RegistrationCandidate.class_name,RegistrationCandidate.id)).all()]
REGISTRATION_REVIEW_STATUSES={'approved','rejected','needs_adjustment','needs_review'}
def _registration_status(status:str):
    if status not in REGISTRATION_REVIEW_STATUSES:raise HTTPException(422,'3D box status must be approved, rejected, needs_adjustment or needs_review')
    return status
def _registration_payload(candidate):
    data=dict(candidate);position=data.pop('position')
    data.update(x=float(position[0]),y=float(position[2]),z=float(position[1]))
    for key in ('confidence','spread','size_w','size_h','size_d','yaw','fit_iou'):
        if data.get(key) is not None:data[key]=float(data[key])
    for key in ('evidence_count','media_count','point_count','box_points'):
        if data.get(key) is not None:data[key]=int(data[key])
    data['detection_ids']=[int(value) for value in data.get('detection_ids',[])]
    return data
def _registration_match_score(row,data):
    if row.class_name!=data['class_name']:return None
    old_ids=set(row.detection_ids or []);new_ids=set(data.get('detection_ids') or []);shared=len(old_ids&new_ids)
    distance=math.sqrt((row.x-data['x'])**2+(row.y-data['y'])**2+(row.z-data['z'])**2)
    if shared:return (2,shared,shared/max(1,len(old_ids|new_ids)),-distance)
    old_diag=math.sqrt(sum(float(getattr(row,key) or 0)**2 for key in ('size_w','size_h','size_d')))
    new_diag=math.sqrt(sum(float(data.get(key) or 0)**2 for key in ('size_w','size_h','size_d')))
    close=distance<=max(.015,.30*min(old_diag,new_diag)) if old_diag and new_diag else distance<=.015
    return (1,0,0,-distance) if close else None
def reconcile_registrations(db,model,inspection,candidates):
    """Stable upsert: preserve reviewed decisions and IDs; insert only genuinely new physical candidates."""
    existing=list(db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==model.id)))
    locked=[row for row in existing if row.status in {'approved','rejected','needs_adjustment'}];mutable=[row for row in existing if row.status not in {'approved','rejected','needs_adjustment'}]
    used=set();created=updated=preserved=0
    for candidate in candidates:
        data=_registration_payload(candidate)
        # An approved/rejected physical box is authoritative. A rebuild must never create its regenerated twin.
        if any(_registration_match_score(row,data) is not None for row in locked):preserved+=1;continue
        matches=[(score,row) for row in mutable if row.id not in used and (score:=_registration_match_score(row,data)) is not None]
        if matches:
            _,row=max(matches,key=lambda item:item[0]);used.add(row.id)
            for key,value in data.items():setattr(row,key,value)
            updated+=1
        else:
            row=RegistrationCandidate(model_id=model.id,inspection_id=inspection.id,site_id=inspection.site_id,status='needs_review',**data)
            db.add(row);created+=1
    removed=0
    for row in mutable:
        if row.id not in used:
            if row.status=='needs_review':forget_target(db,'box3d',[row.id]);db.delete(row);removed+=1
            else:preserved+=1  # keep an explicit needs-adjustment decision even if a rebuild cannot reproduce it
    return {'created':created,'updated':updated,'preserved':preserved,'removed':removed}
@app.patch('/api/v1/registrations/{candidate_id}')
def review_registration(candidate_id:int,data:RegistrationReviewIn,request:Request,db:Session=Depends(get_db)):
    row=db.get(RegistrationCandidate,candidate_id)
    if not row:raise HTTPException(404,'3D registration candidate not found')
    was,row.status=row.status,_registration_status(data.status);sign_review(db,request,'box3d',row,row.status,was,inspection_id=row.inspection_id,site_id=row.site_id,label=row.class_name);db.commit();db.refresh(row);return to_dict(row)
@app.patch('/api/v1/registrations/{candidate_id}/geometry')
def move_registration(candidate_id:int,data:RegistrationGeometryIn,request:Request,db:Session=Depends(get_db)):
    row=db.get(RegistrationCandidate,candidate_id)
    if not row:raise HTTPException(404,'3D registration candidate not found')
    if row.status!='needs_adjustment':raise HTTPException(409,'Mark the 3D box as needs adjustment before moving it')
    row.x,row.y,row.z=data.x,data.y,data.z
    if data.yaw is not None:row.yaw=(data.yaw+math.pi)%(2*math.pi)-math.pi
    log_event(db,request,'box3d',row.id,'moved',inspection_id=row.inspection_id,site_id=row.site_id,label=row.class_name,after=previous(request,row,row.reviewed_at is not None))
    db.commit();db.refresh(row);return to_dict(row)
@app.post('/api/v1/models/{model_id}/registrations/review')
def review_registrations(model_id:int,data:RegistrationBulkReviewIn,request:Request,db:Session=Depends(get_db)):
    if not db.get(Model3D,model_id):raise HTTPException(404,'3D model not found')
    ids=set(data.candidate_ids);rows=list(db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==model_id,RegistrationCandidate.id.in_(ids))))
    if len(rows)!=len(ids):raise HTTPException(404,'One or more 3D registration candidates were not found in this model')
    status=_registration_status(data.status)
    for row in rows:was,row.status=row.status,status;sign_review(db,request,'box3d',row,status,was,inspection_id=row.inspection_id,site_id=row.site_id,label=row.class_name)
    db.commit();all_rows=db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==model_id).order_by(RegistrationCandidate.class_name,RegistrationCandidate.id)).all()
    return {'model_id':model_id,'updated_count':len(rows),'status':status,'candidates':[to_dict(row) for row in all_rows]}
# ---------- Photo 3D view: measure on the drone photos, the 3D model's point cloud behind every pixel ----------
def _photo_model(db,model_id):
    m=db.get(Model3D,model_id)
    if not m or m.status!='completed' or m.job_id is None:raise HTTPException(404,'Completed 3D model not found')
    q=m.quality or {};job=db.get(Job,m.job_id);built=set(job.media_ids or []) if job else set()
    items=db.scalars(select(Media).where(Media.inspection_id==m.inspection_id)).all()  # photos, and frames of the build's videos
    photos=sorted([x for x in items if x.content_type.startswith('image/') and (not built or (x.parent_media_id or x.id) in built)],
                  key=lambda x:(x.parent_media_id is not None,x.filename.lower(),x.id))
    work=reconstruct.RECON_DIR/(q.get('source_model_dir') or f'{m.inspection_id}_{m.job_id}')
    dense=reconstruct.RECON_DIR/f'{m.inspection_id}_{m.job_id}'/((q.get('files') or {}).get('dense_ply') or 'dense/fused.ply')
    photos+=[x for x in items if x.content_type.startswith('video/') and x.id in built]  # a frame's name in the model comes from its video's
    from types import SimpleNamespace
    photos=[SimpleNamespace(id=x.id,frame_index=x.frame_index,filename=x.filename,storage_key=x.storage_key,parent_media_id=x.parent_media_id,content_type=x.content_type) for x in photos];q=dict(q)
    m=SimpleNamespace(id=m.id,inspection_id=m.inspection_id);db.close()  # the connection goes back to the pool before the slow part
    try:
        if model_id not in photoview._models:
            storage.fetch_tree(work/'sparse');storage.fetch(dense)  # built on the GPU worker: the camera model and the cloud
        return m,photoview.load(model_id,work,dense,q,photos)  # q, photos: plain copies (the session is closed)
    except photoview.Unavailable as e:raise HTTPException(409,str(e))
@app.get('/api/v1/models/{model_id}/photos')
def model_photos(model_id:int,db:Session=Depends(get_db)):
    """The model's photos that have a camera position, in order around the structure."""
    m,pm=_photo_model(db,model_id)
    return {'model_id':m.id,'inspection_id':m.inspection_id,'scaled':pm['mpu'] is not None,'photos':photoview.cameras(pm)}
class LocateIn(BaseModel):
    points:list[list[float]]=Field(min_length=1,max_length=50)
@app.post('/api/v1/models/{model_id}/photos/{media_id}/locate')
def locate_on_photo(model_id:int,media_id:int,data:LocateIn,db:Session=Depends(get_db)):
    """Photo pixels (full resolution) -> 3D points from the point cloud: x east, y north, z up, height above ground;
    metres when the model has a real-world scale."""
    m,pm=_photo_model(db,model_id)
    try:return {'scaled':pm['mpu'] is not None,'points':photoview.locate(model_id,pm,media_id,[p[:2] for p in data.points])}
    except photoview.Unavailable as e:raise HTTPException(409,str(e))
AUTO_3D_BOXES=os.getenv('AUTO_3D_BOXES','true').lower()=='true'
def _boxes_task(db,model_id:int):
    """The latest 3D box placement queued or run for a model (worker tasks; none when the server computes locally)."""
    from .models import WorkerTask
    return next((t for t in db.scalars(select(WorkerTask).where(WorkerTask.kind=='register_assets').order_by(WorkerTask.id.desc()).limit(200)) if (t.payload or {}).get('model_id')==model_id),None)
def auto_boxes(db,model)->bool:
    """Place the inspection's detections in 3D once both exist (after detection, or after a 3D model is built), so the
    Digital Twin shows every detected class without anyone having to find a button. Queued on the GPU worker."""
    try:
        q=model.quality or {}
        if not AUTO_3D_BOXES or not gpu.REMOTE or model.status!='completed' or q.get('boxes_available') is False or not q.get('transform') or q.get('photos_removed'):return False
        if not db.scalar(select(func.count()).select_from(Detection).where(Detection.inspection_id==model.inspection_id,Detection.review_status!='rejected')):return False
        t=_boxes_task(db,model.id)
        if t and t.status in ('queued','running'):return False
        gpu.submit('register_assets',{'model_id':model.id});return True
    except Exception as e:
        print(f'3D boxes for model {getattr(model,"id",None)} not queued: {e}',flush=True);return False
@app.post('/api/v1/models/{model_id}/register-assets')
def register_assets(model_id:int,request:Request,background:bool=False):
    """Create conservative, review-only 3D candidates from high-confidence 2D boxes and COLMAP feature tracks.
    background=true queues it on the GPU worker and returns at once (large inspections take minutes): poll .../registrations/status."""
    if background and gpu.REMOTE:
        with SessionLocal() as db:
            m=db.get(Model3D,model_id)
            if not m or m.status!='completed':raise HTTPException(404,'Completed 3D model not found')
            t=_boxes_task(db,model_id)
            if not (t and t.status in ('queued','running')):
                gpu.submit('register_assets',{'model_id':model_id});log_event(db,request,'run',model_id,'started',inspection_id=m.inspection_id,label='3D equipment boxes');db.commit()
        return JSONResponse({'model_id':model_id,'status':'queued'},202)
    out=gpu.call('register_assets',model_id=model_id)
    with SessionLocal() as db:
        if m:=db.get(Model3D,model_id):log_event(db,request,'run',model_id,'started',inspection_id=m.inspection_id,label='3D equipment boxes');db.commit()
    return out
@app.get('/api/v1/models/{model_id}/registrations/status')
def registrations_status(model_id:int,db:Session=Depends(get_db)):
    """Is a 3D box placement queued or running for this model, and how did the last one end."""
    t=_boxes_task(db,model_id)
    return {'model_id':model_id,'state':t.status if t else 'none','error':((t.error or {}).get('detail') if t and t.status=='failed' else None),
            'finished_at':t.finished_at if t else None,'boxes':db.scalar(select(func.count()).select_from(RegistrationCandidate).where(RegistrationCandidate.model_id==model_id)) or 0}
# ---------- structures: CAD models of the monopoles in LiDAR models, kept across surveys (app/structure_fit.py) ----------
STRUCTURE_MATCH_M=1.5  # a fit within this distance of a known structure at the site is that structure
def _fit_state(db,model,state,**info):
    """Fitting progress on the model (quality.structures_fit), like the 3D-box state: queued | running | done | failed; with the
    tower type being fitted."""
    q=model.quality or {};info.setdefault('tower_type',q.get('cad_tower_type'))
    model.quality={**q,'structures_fit':{'state':state,'at':now().isoformat(),**info}};db.commit()
def _model_dir(model):return (model.quality or {}).get('source_model_dir') or f'{model.inspection_id}_{model.job_id}'
TOWER_TYPES={'lattice':'lattice','monopole':'monopole','guyed mast':'lattice'}  # a site's type -> the recogniser (others: generic only)
def _tower_type(db,m):
    """The tower type Generate CAD fits: the one chosen for this model, else the inspection's (chosen at upload), else the site's."""
    if (t:=(m.quality or {}).get('cad_tower_type')):return t
    ins=db.get(Inspection,m.inspection_id);site=db.get(Site,ins.site_id) if ins else None
    return (ins.tower_type if ins and ins.tower_type else None) or TOWER_TYPES.get(((site.tower_type if site else '') or '').strip().lower(),'other')
def _cad_source(m):
    """What a model's cloud is: 'lidar' (an uploaded LAS / point cloud), 'photos' (built by COLMAP from the photos) or None."""
    src=(m.quality or {}).get('source');return 'lidar' if src=='pointcloud' else 'photos' if src in (None,'photos') else None
Z_UP=[[1,0,0],[0,0,-1],[0,1,0]]  # viewer (x, y up, z) -> (x, -z, y): z up
def _photo_frame(m):
    """A photo model's fit frame: (viewer -> metres 4x4, origin in the CRS or None, CRS). On the map (usable georef): CRS
    metres less a rounded origin, like a LiDAR model's; otherwise metres round the model's centre, z up (this model only)."""
    import numpy as np
    q=m.quality or {};g=q.get('georef') or {}
    if g.get('usable'):
        A=np.asarray(g['matrix'],float);o=np.round(A@[0,0,0,1])[:3];A[:3,3]-=o;return A,o.tolist(),g.get('crs')
    A=np.eye(4);A[:3,:3]=float(q['scale']['m_per_unit'])*np.asarray(Z_UP,float);return A,None,None
def _fit_prepare(db,model_id):
    m=db.get(Model3D,model_id);q=(m.quality or {}) if m else {};src=_cad_source(m) if m else None;files=q.get('files') or {}
    if not m or m.status!='completed' or not src:raise HTTPException(404,'Completed point-cloud model not found')
    cloud=f"{_model_dir(m)}/{files.get('dense_ply','dense/fused.ply')}"
    if src=='photos':  # COLMAP coordinates -> viewer (its transform) -> metres, z up (and on the map when placed there)
        import numpy as np
        if not files.get('dense_ply') or not q.get('scale'):raise HTTPException(409,'This photo model needs a dense cloud and a scale')
        A,_,_=_photo_frame(m);T=np.asarray(q.get('transform') or np.eye(4),float)
        _fit_state(db,m,'running');return {'cloud':cloud,'seeds':None,'to_metric':(A@T).round(9).tolist(),'tower_type':_tower_type(db,m)}
    pc=q.get('pointcloud') or {};origin=pc.get('origin')
    if not origin:raise HTTPException(409,'This model has no point-cloud origin')
    seeds=[[s['x']-origin[0],s['y']-origin[1]] for s in ((pc.get('cameras') or {}).get('structures') or [])]  # where the photos look
    _fit_state(db,m,'running')
    return {'cloud':cloud,'seeds':seeds or None,'tower_type':_tower_type(db,m)}
def _structure_label(n,kind='monopole'):return ('Tower ' if kind=='lattice' else 'Pole ')+(chr(65+n) if n<26 else str(n+1))
def _fit_apply(db,result,model_id):
    """Each fitted structure becomes a fit of a known structure at the site (nearest within STRUCTURE_MATCH_M, one each, same
    coordinate system) or a new one, labelled west to east. Structures not seen in this survey are left alone (not retired).
    A photo model that could not be placed on the map gets structures of its own (scope 'model'), reused when refitted."""
    import numpy as np
    m=db.get(Model3D,model_id);ins=db.get(Inspection,m.inspection_id);src=_cad_source(m);frame=None
    if src=='photos':A,o,crs=_photo_frame(m);frame={'to_viewer':np.linalg.inv(A).round(9).tolist()}
    else:pc=(m.quality or {}).get('pointcloud') or {};o=pc.get('origin') or [0,0,0];crs=pc.get('crs')
    on_map=o is not None;o=o or [0,0,0];found=result.get('structures') or [];E=[(o[0]+r['xy'][0],o[1]+r['xy'][1]) for r in found]
    site_scope=or_(Structure.scope.is_(None),Structure.scope=='site')
    if on_map:known=db.scalars(select(Structure).where(Structure.site_id==ins.site_id,Structure.retired_at.is_(None),site_scope,Structure.crs==crs if crs else Structure.crs.is_(None))).all()
    else:known=db.scalars(select(Structure).where(Structure.scope=='model',Structure.id.in_(select(StructureFit.structure_id).where(StructureFit.model_id==model_id)))).all()
    pairs=sorted((math.hypot(e[0]-s.easting,e[1]-s.northing),i,s.id) for i,e in enumerate(E) for s in known)
    match,taken={},set()
    for d,i,sid in pairs:
        if d<=STRUCTURE_MATCH_M and i not in match and sid not in taken:match[i]=sid;taken.add(sid)
    n=(db.scalar(select(func.count()).select_from(Structure).where(Structure.site_id==ins.site_id,site_scope)) or 0) if on_map else len(known)
    for i in sorted((i for i in range(len(found)) if i not in match),key=lambda i:E[i][0]):  # new ones, west to east
        r=found[i];s=Structure(site_id=ins.site_id,label=_structure_label(n,r.get('kind'))+('' if on_map else ' (this model)'),kind=r.get('kind') or 'monopole',
                               easting=E[i][0],northing=E[i][1],crs=crs,ground_z=o[2]+r['ground_z'],scope=None if on_map else 'model')
        db.add(s);db.flush();match[i]=s.id;n+=1
    db.execute(delete(StructureFit).where(StructureFit.model_id==model_id))  # a refit replaces this model's fits
    for i,r in enumerate(found):
        db.add(StructureFit(structure_id=match[i],model_id=model_id,inspection_id=m.inspection_id,fitter_version=result.get('fitter_version') or '?',
                            status=r['status'],note=r.get('note'),params=r.get('params') or {},geometry=r.get('geometry') or [],source=src,frame=frame))
    db.execute(delete(CadScene).where(CadScene.model_id==model_id));sc=result.get('scene')
    if sc:db.add(CadScene(model_id=model_id,version=sc.get('version') or '?',source=src,frame=frame,members=sc.get('members') or [],stats=sc.get('stats') or {}))
    db.commit();_fit_state(db,m,'done',found=len(found),fitter_version=result.get('fitter_version'));return {'model_id':model_id,'structures':len(found)}
def _fit_fail(db,error,model_id):
    m=db.get(Model3D,model_id)
    if m:_fit_state(db,m,'failed',error=str((error or {}).get('detail') or error)[:500])
gpu.register('fit_structures',prepare=_fit_prepare,apply=_fit_apply,fail=_fit_fail)
def _site_crs(db,site_id):
    """The CRS of the site's LiDAR surveys (photo models are placed in it), or None."""
    for m in db.scalars(select(Model3D).join(Inspection,Inspection.id==Model3D.inspection_id).where(Inspection.site_id==site_id,Model3D.status=='completed').order_by(Model3D.id.desc())):
        if (crs:=((m.quality or {}).get('pointcloud') or {}).get('crs')):return crs
    return None
def _continue_fit(db,m):
    """Fit now that the photo model has a scale (queued on the worker; run here when there is none)."""
    _fit_state(db,m,'queued')
    if gpu.REMOTE:gpu.submit('fit_structures',{'model_id':m.id})
    else:gpu.run_local('fit_structures',{'model_id':m.id})
def _georef_prepare(db,model_id,then_fit=False):
    m=_completed_model(db,model_id);job=db.get(Job,m.job_id)
    return {'work':_model_dir(m),'photos':_photo_keys(db.scalars(select(Media).where(Media.id.in_(job.media_ids or []))).all() if job else []),
            'crs':_site_crs(db,db.get(Inspection,m.inspection_id).site_id)}
def _georef_apply(db,result,model_id,then_fit=False):
    m=db.get(Model3D,model_id);q=dict(m.quality or {});q['georef']={**result['georef'],'at':now().isoformat()}
    if not q.get('scale'):q['scale']={**result['scale'],'set_at':now().isoformat()}
    m.quality=q;db.commit()
    if then_fit:_continue_fit(db,m)
    return q['georef']
def _georef_fail(db,error,model_id,then_fit=False):
    """No usable GPS: remembered (not tried again on every Generate); the fit continues in metres if a scale exists, else waits for one."""
    m=db.get(Model3D,model_id)
    if not m:return
    why=str((error or {}).get('detail') or error)[:500];q=dict(m.quality or {});q['georef']={'usable':False,'note':why,'at':now().isoformat()};m.quality=q;db.commit()
    if not then_fit:return
    if q.get('scale'):_continue_fit(db,m)
    else:_fit_state(db,m,'needs_scale',error=why)
gpu.register('model_georef',prepare=_georef_prepare,apply=_georef_apply,fail=_georef_fail)
def auto_fit(db,model)->bool:
    """Fit the structures as soon as a LiDAR model is built, so the 3D Twin can show them without anyone pressing Refit."""
    try:
        if model.status!='completed' or (model.quality or {}).get('source')!='pointcloud':return False
        _fit_state(db,model,'queued')
        if gpu.REMOTE:gpu.submit('fit_structures',{'model_id':model.id})
        else:threading.Thread(target=gpu.run_local,args=('fit_structures',{'model_id':model.id}),daemon=True).start()
        return True
    except Exception as e:
        print(f'Structure fit for model {getattr(model,"id",None)} not queued: {e}',flush=True);return False
class FitIn(BaseModel):
    tower_type:str|None=Field(None,pattern='^(monopole|lattice|other)$')
@app.post('/api/v1/models/{model_id}/fit-structures',status_code=202)
def fit_structures(model_id:int,request:Request,background:BackgroundTasks,data:FitIn|None=None,db:Session=Depends(get_db)):
    """Generate CAD: fit (again) the monopoles in a point-cloud model, LiDAR or photo-built (dense); a photo model is first
    scaled and placed on the map from its photos' GPS. CAD members for the 3D Twin and values compared between surveys."""
    m=db.get(Model3D,model_id)
    if not m or m.status!='completed':raise HTTPException(404,'Completed 3D model not found')
    src=_cad_source(m)
    if not src:raise HTTPException(400,'Fitting structures needs a point-cloud model')
    if src=='photos' and not ((m.quality or {}).get('files') or {}).get('dense_ply'):raise HTTPException(400,'Build the dense photo model first: structures are fitted to its dense point cloud')
    if data and data.tower_type:m.quality={**(m.quality or {}),'cad_tower_type':data.tower_type}  # this model: as chosen in the dialog
    else:m.quality={k:v for k,v in (m.quality or {}).items() if k!='cad_tower_type'}
    kind=_tower_type(db,m);m.quality={**m.quality,'cad_tower_type':kind};ins=db.get(Inspection,m.inspection_id)
    if ins and not ins.tower_type and kind in ('monopole','lattice'):ins.tower_type=kind  # remembered: detection uses the same choice
    log_event(db,request,'run',model_id,'started',f'{kind} tower',inspection_id=m.inspection_id,label='CAD model')
    db.commit();q=m.quality or {}
    if src=='photos':  # scaled and placed on the map first (from the photos' GPS / RTK), once
        if 'georef' not in q:
            _fit_state(db,m,'preparing',step='scale');gpu.start(background,'model_georef',model_id=model_id,then_fit=True);return {'model_id':model_id,'state':'preparing'}
        if not q.get('scale'):
            _fit_state(db,m,'needs_scale',error=(q.get('georef') or {}).get('note') or 'the model has no scale');return {'model_id':model_id,'state':'needs_scale'}
    _fit_state(db,m,'queued');gpu.start(background,'fit_structures',model_id=model_id);return {'model_id':model_id,'state':'queued'}
def _model_frame(db,model_id):
    """(origin, crs) of a LiDAR model: its members are in metres from this origin."""
    m=db.get(Model3D,model_id);pc=((m.quality or {}).get('pointcloud') or {}) if m else {};return pc.get('origin'),pc.get('crs')
def _survey_key(db,fit):
    ins=db.get(Inspection,fit.inspection_id);return (ins.created_at,ins.id,fit.model_id)
def _previous_fit(db,fit):
    """The fit to compare with: from the most recent earlier inspection with a usable fit of the same fitter version (its newest
    model). Rebuilds of the same inspection never count. Returns (fit | None, reason when None)."""
    ins=db.get(Inspection,fit.inspection_id)
    earlier=db.scalars(select(StructureFit).join(Inspection,Inspection.id==StructureFit.inspection_id).where(
        StructureFit.structure_id==fit.structure_id,StructureFit.inspection_id!=fit.inspection_id,StructureFit.status.in_(('ok','partial')),
        or_(Inspection.created_at<ins.created_at,and_(Inspection.created_at==ins.created_at,Inspection.id<ins.id)))).all()
    if not earlier:return None,'no earlier survey of this structure'
    src=fit.source or 'lidar';earlier=[f for f in earlier if (f.source or 'lidar')==src]  # photogrammetry noise is not a change
    if not earlier:return None,f"the earlier survey was measured with {'LiDAR' if src=='photos' else 'photos'}: not compared"
    kind=lambda f:(f.params or {}).get('kind') or 'monopole';earlier=[f for f in earlier if kind(f)==kind(fit)]  # a monopole is no lattice tower
    if not earlier:return None,'the earlier survey was fitted as another tower type: not compared'
    same=[f for f in earlier if f.fitter_version==fit.fitter_version]
    if not same:return None,'the earlier survey was fitted with another version of the fitter: refit it to compare'
    return max(same,key=lambda f:_survey_key(db,f)),None
def _shift(geometry,d):
    """Members moved by d (one survey's origin to another's)."""
    mv=lambda p:[round(p[0]+d[0],4),round(p[1]+d[1],4),round(p[2]+d[2],4)];out=[]
    for g in geometry or []:
        g=dict(g)
        for k in ('p0','p1','c','center'):
            if k in g:g[k]=mv(g[k])
        if 'points' in g:g['points']=[mv(p) for p in g['points']]
        out.append(g)
    return out
def _new_change():return {'item':'structure','kind':'added','ref':'shaft','previous':None,'current':None,'delta':None,'unit':None,'threshold':None}
def _fit_view(db,fit):
    """A structure as fitted in one model, with the previous survey's fit (moved into this model's frame) and the changes."""
    from .structure_compare import compare
    s=db.get(Structure,fit.structure_id);prev,reason=_previous_fit(db,fit);changes=[];previous=None
    if fit.status=='failed':reason=fit.note or 'not fitted as a monopole';prev=None
    elif prev:
        (po,pcrs),(co,ccrs)=_model_frame(db,prev.model_id),_model_frame(db,fit.model_id)
        geo=_shift(prev.geometry,[po[i]-co[i] for i in range(3)]) if po and co and pcrs==ccrs else None
        if geo is None:reason='the earlier survey uses another coordinate system, so its model is not drawn'
        pins=db.get(Inspection,prev.inspection_id)
        previous={'fit_id':prev.id,'inspection_id':prev.inspection_id,'inspection_label':pins.label,'date':pins.created_at,'model_id':prev.model_id,
                  'status':prev.status,'params':prev.params,'geometry':geo}
        changes=compare(prev.params or {},fit.params or {})
    elif reason.startswith('no earlier') and _earlier_fitted(db,s.site_id,fit.inspection_id):changes=[_new_change()]  # the site was surveyed before, without it
    return {'structure':to_dict(s),'fit':{'id':fit.id,'model_id':fit.model_id,'inspection_id':fit.inspection_id,'fitter_version':fit.fitter_version,
            'status':fit.status,'note':fit.note,'params':fit.params,'geometry':fit.geometry,'source':fit.source or 'lidar','frame':fit.frame},
            'previous':previous,'previous_reason':reason,'changes':changes}
def _earlier_fitted(db,site_id,inspection_id):
    ins=db.get(Inspection,inspection_id)
    return bool(db.scalar(select(func.count()).select_from(StructureFit).join(Inspection,Inspection.id==StructureFit.inspection_id).where(
        Inspection.site_id==site_id,Inspection.id!=inspection_id,Inspection.created_at<=ins.created_at)))
def _not_found(db,site_id,inspection_id,present):
    """Structures at the site fitted in an earlier survey but not in this one: [(structure, its latest earlier fit)]."""
    ins=db.get(Inspection,inspection_id);out=[]
    for s in db.scalars(select(Structure).where(Structure.site_id==site_id,Structure.retired_at.is_(None),or_(Structure.scope.is_(None),Structure.scope=='site'),Structure.id.not_in(present or [-1]))).all():
        fits=[f for f in db.scalars(select(StructureFit).where(StructureFit.structure_id==s.id)).all() if _survey_key(db,f)[:2]<(ins.created_at,ins.id)]
        if fits:out.append((s,max(fits,key=lambda f:_survey_key(db,f))))
    return out
PHOTO_CONFIRMS={'rrus':('rru',.5),'cabinets':('cabinets',1.0),'ladders':('ladder',.5)}  # fitted item -> detection class, within metres
EQUIPMENT_CLASSES=('sector_antenna','rru','microwave_dish')  # what a lattice tower's equipment boxes may be
SCENE_CLASSES=('cabinets','sector_antenna','rru','microwave_dish','ladder','Security Fence')  # what a generic part may be
SCENE_NEAR_M=.75
def _candidates_in(db,m,classes,to_viewer):
    """This model's 3D-placed photo detections of these classes (not rejected), in the frame to_viewer maps to the viewer:
    [(class, xyz, detections)]."""
    import numpy as np
    if not to_viewer:return []
    inv=np.linalg.inv(np.asarray(to_viewer,float))
    return [(r.class_name,(inv@[r.x,r.z,r.y,1.0])[:3],r.evidence_count or 0) for r in db.scalars(select(RegistrationCandidate).where(
        RegistrationCandidate.model_id==m.id,RegistrationCandidate.status!='rejected',RegistrationCandidate.class_name.in_(list(classes))))]
def _nearest_class(members,cands):
    """The class of the nearest detection within SCENE_NEAR_M of these members, and how many detections back it."""
    best=None
    for cls,p,n in cands:
        d=min(_member_dist(g,p) for g in members)
        if d<=SCENE_NEAR_M and (best is None or d<best[0]):best=(d,cls,n)
    return (best[1],best[2]) if best else (None,0)
def _classify_scene(db,m,scene):
    """Generic parts named by the photo detections on them (class, detections); computed on reading, like the fits' types."""
    cands=_candidates_in(db,m,SCENE_CLASSES,(scene.get('frame') or {}).get('to_viewer') or (m.quality or {}).get('transform'))
    members=[]
    for g in scene['members'] or []:
        cls,n=_nearest_class([g],cands);members.append({**g,**({'class':cls,'detections':n} if cls else {})})
    return {**scene,'members':members}
def _member_dist(g,p):
    """Distance (m) from point p to a CAD member: a box's centre, a polyline's nearest segment."""
    import numpy as np
    if g['type']=='box':return float(np.linalg.norm(np.subtract(g['center'],p)))
    pts=np.asarray(g.get('points') or [],float);best=math.inf
    for a,b in zip(pts[:-1],pts[1:]):
        ab=b-a;t=float(np.clip((p-a)@ab/max(ab@ab,1e-12),0,1));best=min(best,float(np.linalg.norm(a+t*ab-p)))
    return best
def _confirm_by_photos(db,m,views):
    """Each ladder, RRU and cabinet the fitter found gets type = {source: photos | shape, detections}: photos when this
    model's 3D-placed photo detections of that class (not rejected) sit on it. Computed on reading, never stored, so items
    are confirmed as soon as the 3D box placement finishes. Candidates are in viewer space ([x, z, y] in the viewer);
    the model's transform maps its metres there."""
    import numpy as np
    M=(m.quality or {}).get('transform');viewer={c:[] for c,_ in PHOTO_CONFIRMS.values()}
    for r in db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==m.id,RegistrationCandidate.status!='rejected',
                                                            RegistrationCandidate.class_name.in_(list(viewer)))):
        viewer[r.class_name].append(([r.x,r.z,r.y,1.0],r.evidence_count or 0))
    for v in views:
        to_viewer=(v['fit'].get('frame') or {}).get('to_viewer') or M  # the fit's metres -> viewer (photo fits), else the model's transform
        inv=np.linalg.inv(np.asarray(to_viewer,float)) if to_viewer else None
        near={c:[((inv@p)[:3],k) for p,k in rows] if inv is not None else [] for c,rows in viewer.items()}
        params=json.loads(json.dumps(v['fit']['params'] or {}))
        if params.get('kind')=='lattice':  # its equipment: antenna, RRU or dish, from the detections on its box
            cands=_candidates_in(db,m,EQUIPMENT_CLASSES,to_viewer)
            for i,e in enumerate(params.get('equipment') or []):
                cls,n=_nearest_class([g for g in v['fit']['geometry'] or [] if g.get('ref')==f'equipment[{i}]'] or [{'type':'box','center':[0,0,-1e9]}],cands)
                e['class']=cls or e.get('class') or 'unknown';e['type']={'source':'photos' if cls else 'shape','detections':n}
        for key,(cls,tol) in PHOTO_CONFIRMS.items():
            for i,item in enumerate(params.get(key) or []):
                members=[g for g in v['fit']['geometry'] or [] if g.get('ref')==f'{key}[{i}]']
                n=sum(k for p,k in near[cls] if any(_member_dist(g,p)<=tol for g in members))
                item['type']={'source':'photos' if n else 'shape','detections':n}
        v['fit']['params']=params
    return views
@app.get('/api/v1/inspections/{inspection_id}/cad-sources')
def cad_sources(inspection_id:int,db:Session=Depends(get_db)):
    """The clouds Generate CAD can use for this inspection: its newest completed LiDAR model and newest photo model, each with the
    tower type it would be fitted as (the dialog's default)."""
    out,seen=[],set()
    for m in db.scalars(select(Model3D).where(Model3D.inspection_id==inspection_id,Model3D.status=='completed').order_by(Model3D.id.desc())):
        src=_cad_source(m);q=m.quality or {};files=q.get('files') or {}
        if not src or src in seen:continue
        seen.add(src);fit=q.get('structures_fit');kind=_tower_type(db,m)
        if src=='lidar':
            names=', '.join(PurePosixPath(f).stem for f in (q.get('pointcloud') or {}).get('files') or [])[:60]
            out.append({'model_id':m.id,'source':'lidar','label':f'LiDAR point cloud ({names})' if names else 'LiDAR point cloud','points':q.get('dense_points') or (q.get('pointcloud') or {}).get('points_used'),
                        'metric':True,'on_map':True,'ready':bool(files.get('dense_ply')),'note':None,'fit':fit,'tower_type':kind});continue
        dense,g=bool(files.get('dense_ply')),q.get('georef')
        note=('build the dense model first' if not dense else 'scale and map position will be detected first' if g is None
              else None if g.get('usable') else (g.get('note') or 'not placed on the map')+('' if q.get('scale') else ': set the scale by measuring a known length'))
        out.append({'model_id':m.id,'source':'photos','label':f"Photo model ({q.get('registered_images') or '?'} photos, {'dense' if dense else 'sparse only'})",
                    'points':q.get('dense_points') or q.get('sparse_points'),'metric':bool(q.get('scale')),'on_map':bool(g and g.get('usable')),'ready':dense,'note':note,'fit':fit,'tower_type':kind})
    return out
@app.get('/api/v1/models/{model_id}/structures')
def model_structures(model_id:int,db:Session=Depends(get_db)):
    """The structures fitted in this model (CAD members, measured values), each with the previous survey and what changed."""
    m=db.get(Model3D,model_id)
    if not m:raise HTTPException(404,'3D model not found')
    ins=db.get(Inspection,m.inspection_id);fits=db.scalars(select(StructureFit).where(StructureFit.model_id==model_id).order_by(StructureFit.structure_id)).all()
    views=_confirm_by_photos(db,m,sorted((_fit_view(db,f) for f in fits),key=lambda v:v['structure']['label']))
    missing=[{'structure':to_dict(s),'previous':{'inspection_id':f.inspection_id,'model_id':f.model_id,'params':f.params}} for s,f in _not_found(db,ins.site_id,ins.id,[f.structure_id for f in fits])]
    sc=db.scalar(select(CadScene).where(CadScene.model_id==model_id))
    scene=_classify_scene(db,m,{'version':sc.version,'source':sc.source,'frame':sc.frame,'members':sc.members,'stats':sc.stats}) if sc else None
    return {'model_id':model_id,'state':(m.quality or {}).get('structures_fit'),'structures':views,'not_found':missing,'scene':scene}
def _latest_fit(db,structure_id):
    fits=db.scalars(select(StructureFit).where(StructureFit.structure_id==structure_id)).all()
    return max(fits,key=lambda f:_survey_key(db,f)) if fits else None
@app.get('/api/v1/sites/{site_id}/structures')
def site_structures(site_id:int,db:Session=Depends(get_db)):
    """Every structure at the site (retired ones too) with its latest fit and how many changes that survey showed."""
    out=[]
    for s in db.scalars(select(Structure).where(Structure.site_id==site_id).order_by(Structure.label)).all():
        f=_latest_fit(db,s.id);v=_fit_view(db,f) if f else None
        out.append(to_dict(s)|{'latest':{'inspection_id':f.inspection_id,'model_id':f.model_id,'status':f.status,'height':(f.params or {}).get('height'),
                                          'changes':len([c for c in v['changes'] if c['kind']!='not_comparable'])} if f else None})
    return out
@app.get('/api/v1/sites/{site_id}/structure-changes.csv')
def structure_changes_csv(site_id:int,db:Session=Depends(get_db)):
    """One row per change on each structure's latest survey, plus structures the site's latest survey did not find."""
    site=db.get(Site,site_id)
    if not site:raise HTTPException(404,'Site not found')
    buf=io.StringIO();w=csv.writer(buf)
    w.writerow(['site','structure','easting','northing','inspection_id','previous_inspection_id','item','kind','previous','current','delta','unit','threshold'])
    val=lambda v:'' if v is None else (v if isinstance(v,(int,float,str)) else json.dumps(v))
    latest=[];structures=db.scalars(select(Structure).where(Structure.site_id==site_id,Structure.retired_at.is_(None)).order_by(Structure.label)).all()
    for s in structures:
        f=_latest_fit(db,s.id)
        if not f:continue
        latest.append(f);v=_fit_view(db,f)
        for c in v['changes']:
            w.writerow([site.code,s.label,s.easting,s.northing,f.inspection_id,(v['previous'] or {}).get('inspection_id',''),c['item'],c['kind'],
                        val(c['previous']),val(c['current']),val(c['delta']),val(c['unit']),val(c['threshold'])])
    if latest:
        last=max(latest,key=lambda f:_survey_key(db,f))
        present=[f.structure_id for f in db.scalars(select(StructureFit).where(StructureFit.inspection_id==last.inspection_id)).all()]
        for s,f in _not_found(db,site_id,last.inspection_id,present):
            w.writerow([site.code,s.label,s.easting,s.northing,last.inspection_id,f.inspection_id,'structure','not_found','','','','',''])
    return Response(buf.getvalue(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="{site.code}_structure_changes.csv"'})
class StructureUpdate(BaseModel):
    label:str|None=Field(None,min_length=1,max_length=80)
    retired:bool|None=None
@app.patch('/api/v1/structures/{structure_id}')
def update_structure(structure_id:int,data:StructureUpdate,request:Request,db:Session=Depends(get_db)):
    """Rename a structure, or retire it (a reviewer's call: one missing from a survey is never retired automatically)."""
    s=db.get(Structure,structure_id)
    if not s:raise HTTPException(404,'Structure not found')
    ch=row_changes(s,{'label':data.label.strip()},{'label':'Name'}) if data.label and data.label.strip() else []
    if data.retired is not None and data.retired!=(s.retired_at is not None):ch.append('Retired' if data.retired else 'Back in use')
    if ch:log_event(db,request,'structure',s.id,'changed',site_id=s.site_id,label=s.label,changes=ch)
    if data.label is not None:s.label=data.label.strip() or s.label
    if data.retired is not None:s.retired_at=(s.retired_at or now()) if data.retired else None
    db.commit();db.refresh(s);return to_dict(s)
@app.get('/api/v1/inspections/{inspection_id}/detection-classes')
def detection_classes(inspection_id:int,db:Session=Depends(get_db)):
    """Every unique class detected in the inspection's photos: detections and photos per class (rejected ones left out)."""
    rows=db.execute(select(Detection.class_name,func.count(),func.count(func.distinct(Detection.media_id))).where(Detection.inspection_id==inspection_id,Detection.review_status!='rejected')
                    .group_by(Detection.class_name).order_by(func.count().desc())).all()
    return [{'class_name':c,'detections':n,'photos':p} for c,n,p in rows]
def _register_prepare(db,model_id):
    model=db.get(Model3D,model_id)
    if not model or model.status!='completed' or model.job_id is None:raise HTTPException(404,'Completed 3D model not found')
    inspection=db.get(Inspection,model.inspection_id)
    if not inspection:raise HTTPException(404,'Inspection not found')
    quality=model.quality or {};transform=quality.get('transform')
    if not transform:raise HTTPException(409,'This model has no viewer coordinate transform')
    if quality.get('photos_removed'):raise HTTPException(409,f"{quality['photos_removed']} photo(s) this 3D model was built with have been deleted: rebuild the 3D model, then place the boxes")
    media=db.scalars(select(Media).where(Media.inspection_id==inspection.id)).all()
    job=db.get(Job,model.job_id);built=set(job.media_ids) if job and job.media_ids else None
    if built is not None:media=[m for m in media if m.id in built or m.parent_media_id in built]  # the build named exactly these photos photos/00000 ...
    detections=db.scalars(select(Detection).where(Detection.inspection_id==inspection.id,Detection.review_status!='rejected')).all()
    reviewed=db.scalars(select(ImageReview.media_id).where(ImageReview.inspection_id==inspection.id,ImageReview.status=='approved',ImageReview.frame_index==0)).all()
    # a dense model made from a sparse one has no camera model of its own: use the source build's
    return {'work':quality.get('source_model_dir') or f'{inspection.id}_{model.job_id}','transform':transform,'reviewed':sorted(set(reviewed)),
            'metadata_cameras':quality.get('camera_source')=='metadata',
            'dense':f'{inspection.id}_{model.job_id}/'+(quality.get('files') or {}).get('dense_ply','dense/fused.ply'),
            'media':[{k:getattr(m,k) for k in ('id','parent_media_id','content_type','filename','storage_key','frame_index')} for m in media],
            'detections':[{k:getattr(d,k) for k in ('id','media_id','class_name','confidence','x1','y1','x2','y2','image_width','image_height')} for d in detections]}
def _register_apply(db,candidates,model_id):
    model=db.get(Model3D,model_id);inspection=db.get(Inspection,model.inspection_id)
    reconciliation=reconcile_registrations(db,model,inspection,candidates);db.commit()
    rows=db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==model.id).order_by(RegistrationCandidate.class_name,RegistrationCandidate.id)).all()
    return {'model_id':model.id,'status':'needs_review','candidate_count':len(rows),'candidates':jsonable_encoder([to_dict(x) for x in rows]),
            'reconciliation':reconciliation,'warning':'Geometry-derived review candidates; approve verified boxes before promoting them to canonical assets.'}
gpu.register('register_assets',prepare=_register_prepare,apply=_register_apply,lane='quick')
# What a 3D model is built from: the photos, the videos (their frames) or both. app/reconstruct.py takes at most
# MAX_IMAGES pictures, photos first, so with "both" some of them are kept for the videos.
AUTO_MIN_PHOTOS=20  # fewer photos than this rarely go all the way round a tower: a video, when there is one, covers it better
def _framed(db,videos):return db.scalar(select(func.count(func.distinct(Media.parent_media_id))).where(Media.parent_media_id.in_([v.id for v in videos]))) if videos else 0
def _build_media(db,inspection_id,media_ids=None):
    q=select(Media).where(Media.inspection_id==inspection_id,Media.parent_media_id.is_(None))
    items=db.scalars(q if not media_ids else q.where(Media.id.in_(media_ids))).all()
    return [m for m in items if m.content_type.startswith('image/')],[m for m in items if m.content_type.startswith('video/')]
def _media_text(source,used,total,videos):
    p=f"{used} of {total} photos spread over the flight" if used<total else f"{used} photo{'' if used==1 else 's'}"
    v=f"{videos} video{'' if videos==1 else 's'}"
    return {'images':p,'videos':v,'both':f'{p} and {v}'}[source]
def _media_plan(photos,videos,framed=0):
    """The choices for a 3D build of these uploads, what each would use, and the one the app recommends with its reason.
    framed: how many of the videos AI detection has looked at (their frames exist)."""
    boxes=None if framed>=len(videos) else 'Run AI detection on the video too, and its detected equipment is placed in 3D'
    if not reconstruction_info().get('video_boxes'):boxes='Equipment boxes from video need the latest version on the GPU PC: update it and restart the worker'
    n,v,top=len(photos),len(videos),reconstruct.MAX_IMAGES
    few='Needs at least 3 overlapping photos' if n else 'No photos uploaded'
    use=min(n,top);mixed=min(n,max(3,top*2//3))
    options={'images':{'available':n>=3,'photos':use,'videos':0,'summary':_media_text('images',use,n,0) if n>=3 else None,'note':None if n>=3 else few},
             'videos':{'available':v>0,'photos':0,'videos':v,'summary':_media_text('videos',0,0,v)+f', as up to {top} still frames' if v else None,'note':boxes if v else 'No videos uploaded'},
             'both':{'available':n>0 and v>0,'photos':mixed,'videos':v,'summary':_media_text('both',mixed,n,v)+f', up to {top} pictures in all' if n and v else None,
                     'note':'Works only where photos and video show the same parts; otherwise the larger group is used' if n and v else 'Needs photos and a video'}}
    if n>=AUTO_MIN_PHOTOS or (n>=3 and not v):pick,why='images',f'{n} photos are enough, and they are sharper than video frames' if v else 'only photos are uploaded'
    elif v:pick,why='videos',f"only {n} photo{'' if n==1 else 's'}: the video covers more of the tower" if n else 'only video is uploaded'
    else:pick,why=None,'Needs at least 3 overlapping photos or a video'
    return {'photos':n,'videos':v,'recommended':pick,'reason':why,'options':options}
@app.get('/api/v1/inspections/{inspection_id}/reconstruction-plan')
def reconstruction_plan(inspection_id:int,db:Session=Depends(get_db)):
    """What a 3D build would use, before it is started: photos, videos or both, and the automatic choice."""
    if not db.get(Inspection,inspection_id):raise HTTPException(404,'Inspection not found')
    photos,videos=_build_media(db,inspection_id);return _media_plan(photos,videos,_framed(db,videos))
@app.post('/api/v1/inspections/{inspection_id}/reconstruct',status_code=202)
def start_reconstruction(inspection_id:int,request:Request,background:BackgroundTasks,dense:bool=False,source:Literal['images','videos','both']|None=None,auto:bool=False,media_ids:list[int]|None=Query(None),db:Session=Depends(get_db)):
    """Build a 3D model from the inspection's photos, videos or both (COLMAP). Without a source the recommended one is used
    (_media_plan); auto only records that a person left the choice to the app. dense=true adds a detailed point cloud and mesh (much slower)."""
    if not db.get(Inspection,inspection_id):raise HTTPException(404,'Inspection not found')
    if (s:=colmap_state())!='ready':
        if s=='worker_offline':raise HTTPException(503,'The GPU worker is offline: start backend/run-worker.ps1 on the GPU machine')
        exe=reconstruction_info().get('colmap')
        raise HTTPException(503,f'COLMAP_PATH points to {exe}, which does not exist' if s=='missing' else 'COLMAP not found: unzip the COLMAP Windows CUDA build to D:/tools/colmap or set COLMAP_PATH in backend/.env, then restart the backend')
    photos,videos=_build_media(db,inspection_id,media_ids);plan=_media_plan(photos,videos,_framed(db,videos))
    if source is None:source,auto=plan['recommended'],True
    if source is None:raise HTTPException(409,'Need at least 3 overlapping photos or a video')
    if not plan['options'][source]['available']:raise HTTPException(409,plan['options'][source]['note'])
    use=_flight_photos(photos,plan['options'][source]['photos']) if source!='videos' else [];clips=videos if source!='images' else []
    what=_media_text(source,len(use),len(photos),len(clips));picked=' (chosen automatically)' if auto else ''
    job=Job(inspection_id=inspection_id,kind='reconstruction',status='queued',stage='reconstruction',media_ids=[m.id for m in use+clips],
            detail=f'Queued 3D reconstruction ({"dense" if dense else "sparse"}) from {what}{picked}')
    start_run(db,request,job,f'3D model ({"dense" if dense else "sparse"})',f'from {what}{picked}')
    m3=Model3D(inspection_id=inspection_id,job_id=job.id,dense=dense,status='queued',quality={'media':{'source':source,'auto':auto,'photos':len(use),'photos_total':len(photos),'videos':len(clips)}});db.add(m3);db.commit()
    gpu.start(background,'run_reconstruction',job_id=job.id,model_id=m3.id,dense=dense);return to_dict(job)|{'model_id':m3.id}
@app.post('/api/v1/models/{model_id}/densify',status_code=202)
def densify_model(model_id:int,request:Request,background:BackgroundTasks,db:Session=Depends(get_db)):
    """Dense point cloud + mesh from a finished sparse model, reusing its camera solution (no new feature matching)."""
    src=db.get(Model3D,model_id)
    if not src or src.job_id is None:raise HTTPException(404,'Model not found')
    if src.status!='completed' or src.dense:raise HTTPException(409,'Only a finished sparse model can be made dense')
    if (s:=colmap_state())!='ready':raise HTTPException(503,'The GPU worker is offline: start backend/run-worker.ps1 on the GPU machine' if s=='worker_offline' else f'COLMAP {s.replace("_"," ")}')
    old=db.get(Job,src.job_id)
    job=Job(inspection_id=src.inspection_id,kind='reconstruction',status='queued',stage='reconstruction',media_ids=old.media_ids if old else [],
            detail=f'Queued dense model from sparse model #{src.id}')
    start_run(db,request,job,'3D model (dense)',f'from sparse model #{src.id}');m3=Model3D(inspection_id=src.inspection_id,job_id=job.id,dense=True,status='queued',quality={'source_model':src.id,**_built_from(src)});db.add(m3);db.commit()
    gpu.start(background,'run_reconstruction',job_id=job.id,model_id=m3.id,dense=True,source_model_id=src.id);return to_dict(job)|{'model_id':m3.id}
def _built_from(m):return {'media':m.quality['media']} if (m.quality or {}).get('media') else {}
# 3D job: prepare (file list or source build) -> tasks.reconstruct_model on the GPU -> apply (model row)
def _recon_prepare(db,job_id,model_id,dense,source_model_id=None):
    job,m3=db.get(Job,job_id),db.get(Model3D,model_id);job.status=m3.status='running';db.commit()
    items=db.scalars(select(Media).where(Media.id.in_(job.media_ids or []))).all()
    order=lambda m:(m.filename.lower(),m.id)  # capture order (DJI_0001 ...) helps sequential matching
    src=db.get(Model3D,source_model_id) if source_model_id else None
    frames={}  # the frames AI detection took from each video: the build uses them too, so detected boxes can be placed in 3D
    if not src:
        for m in items:
            kids=db.scalars(select(Media).where(Media.parent_media_id==m.id,Media.frame_index.is_not(None)).order_by(Media.frame_index)).all() if m.content_type.startswith('video/') else []
            if kids:frames[m.storage_key]=[{'key':k.storage_key,'index':k.frame_index,'time':k.frame_time} for k in kids]
    return {'work':f'{job.inspection_id}_{job.id}','dense':dense,'frames':frames,'scale_photos':_photo_keys(items),
            'photos':[m.storage_key for m in sorted(items,key=order) if m.content_type.startswith('image/')] if not src else [],
            'videos':[m.storage_key for m in sorted(items,key=order) if m.content_type.startswith('video/')] if not src else [],
            'source':{'dir':f'{src.inspection_id}_{src.job_id}','quality':src.quality or {}} if src else None}
def _recon_apply(db,r,job_id,model_id,dense,source_model_id=None):
    job,m3=db.get(Job,job_id),db.get(Model3D,model_id)
    if source_model_id:r={**r,'source_model':source_model_id}
    r={**r,**_built_from(m3)}
    m3.quality=r;m3.status='completed';m3.url=f'/recon/{job.inspection_id}_{job.id}/'+r['files']['web_points']
    job.status='completed';job.progress=100;job.stage='done'
    job.detail=(f"3D model{' (dense from model #'+str(source_model_id)+')' if source_model_id else ''}: {r['registered_images']}/{r['images_total']} images placed · {r['sparse_points']:,} sparse points"
                +(f" · {r.get('dense_points',0):,} dense points · {r.get('mesh_faces',0):,} mesh faces" if r.get('dense') else '')+f" · {r['seconds']}s")
    db.commit();auto_boxes(db,m3);return {'model_id':m3.id,'status':m3.status}
def _recon_fail(db,error,job_id,model_id,dense,source_model_id=None):
    db.rollback();job,m3=db.get(Job,job_id),db.get(Model3D,model_id);job.status=m3.status='failed'
    m3.quality={'error':str(error['detail'])[:500],'files':{'log':'colmap.log'},**({'source_model':source_model_id} if source_model_id else {}),**_built_from(m3)}
    job.detail=f"3D reconstruction failed: {error['detail']}"[:2000];db.commit()
gpu.register('run_reconstruction',prepare=_recon_prepare,apply=_recon_apply,fail=_recon_fail,progress=_job_progress)
def run_reconstruction(job_id:int,model_id:int,dense:bool,source_model_id:int|None=None):
    gpu.run_local('run_reconstruction',{'job_id':job_id,'model_id':model_id,'dense':dense,'source_model_id':source_model_id})
@app.get('/api/v1/assets')
def assets(site_id:int|None=None,db:Session=Depends(get_db)):
    q=select(Asset)
    if site_id:q=q.where(Asset.site_id==site_id)
    return [to_dict(x) for x in db.scalars(q.order_by(Asset.id)).all()]
@app.patch('/api/v1/assets/{asset_id}')
def update_asset(asset_id:int,data:AssetUpdate,request:Request,db:Session=Depends(get_db)):
    x=db.get(Asset,asset_id)
    if not x:raise HTTPException(404,'Asset not found')
    d=data.model_dump(exclude_unset=True)
    if ch:=row_changes(x,d,{}):log_event(db,request,'asset',x.id,'changed',site_id=x.site_id,label=x.code,changes=ch)
    for k,v in d.items():setattr(x,k,v)
    db.commit();db.refresh(x);return to_dict(x)
@app.get('/api/v1/defects')
def defects(db:Session=Depends(get_db)):return [to_dict(x) for x in db.scalars(select(Defect).order_by(Defect.id)).all()]
@app.post('/api/v1/defects/{defect_id}/review')
def review(defect_id:int,data:DefectDecision,request:Request,db:Session=Depends(get_db)):
    if data.status not in {'approved','rejected','needs_evidence'}:raise HTTPException(422,'Invalid review status')
    x=db.get(Defect,defect_id)
    if not x:raise HTTPException(404,'Defect not found')
    was,x.review_status=x.review_status,data.status;x.notes=data.notes;a=db.get(Asset,x.asset_id);sign_review(db,request,'defect',x,data.status,was,data.notes,site_id=a.site_id if a else None,label=f'{x.defect_type}{f" on {a.code}" if a else ""}');db.commit();db.refresh(x);return to_dict(x)
@app.get('/api/v1/exports/assets.csv')
def assets_csv(db:Session=Depends(get_db)):
    output=io.StringIO();writer=csv.writer(output)
    writer.writerow(['asset_id','site_id','category','condition','identity_status','localization_status','x','y','z','description'])
    for a in db.scalars(select(Asset)).all():writer.writerow([a.code,a.site_id,a.category,a.condition,a.identity_status,a.localization_status,a.x,a.y,a.z,a.description])
    return StreamingResponse(iter([output.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="aeromind-assets.csv"'})

# ---------- YOLO fine-tuning on QC-approved images (app/training.py) ----------
TRAIN_ACTIVE=('queued','running','cancelling')
def training_info():
    """Training capabilities of whoever trains: this process, or the remote GPU worker."""
    if gpu.REMOTE:
        w=gpu.worker();none={'sources':[],'gpu':None}
        if not w or not w['online']:return {'status':'worker_offline',**none}
        return w['info'].get('training') or {'status':'worker_outdated',**none}  # connected, but its code is from before model training
    return training.info()
def approved_images(db,inspection_ids=None,tower_type=None):
    """[(review, media, inspection)] of every QC-approved image (video frames included), optionally limited."""
    q=select(ImageReview,Media,Inspection).join(Media,Media.id==ImageReview.media_id).join(Inspection,Inspection.id==Media.inspection_id).where(
        ImageReview.status=='approved',ImageReview.frame_index==0,Media.content_type.like('image/%'))
    if inspection_ids:q=q.where(Media.inspection_id.in_(inspection_ids))
    rows=db.execute(q.order_by(Media.id)).all()
    return [r for r in rows if not tower_type or inspection_tower(db,r[2])==tower_type]
def class_list(db):
    by_id={i:n for n,i in class_catalog(db).items()}
    return [by_id.get(i,f'class_{i}') for i in range(max(by_id)+1)] if by_id else []
@app.get('/api/v1/training/options')
def training_options(db:Session=Depends(get_db)):
    """Everything the training page needs: the settings (with defaults and limits), source models, the machine."""
    insp={}
    for r,m,i in approved_images(db):
        x=insp.setdefault(i.id,{'id':i.id,'label':i.label,'site_id':i.site_id,'tower_type':inspection_tower(db,i),'images':0});x['images']+=1
    sites={s.id:s for s in db.scalars(select(Site)).all()}
    for x in insp.values():s=sites.get(x['site_id']);x['site_code']=s.code if s else None
    return {'params':training.PARAMS,'defaults':training.defaults(),'machine':training_info(),'tower_types':list(detector.TOWER_TYPES),
            'class_names':fixed_classes.names(db),'class_mismatch':fixed_classes.mismatches(fixed_classes.names(db),model_classes()),
            'inspections':sorted(insp.values(),key=lambda x:-x['id']),'remote':gpu.REMOTE}
def _ids(value:str|None):
    try:return [int(v) for v in (value or '').split(',') if v.strip()]
    except ValueError:raise HTTPException(422,'inspection_ids must be numbers')
@app.get('/api/v1/training/dataset')
def training_dataset(request:Request,inspection_ids:str|None=None,tower_type:str|None=None,db:Session=Depends(get_db)):
    """What a run with this selection would train on: images, boxes per class, and the train / validation split with
    rare-class balancing as the run will make it (dataset settings as query parameters: val_fraction, split_seed,
    split_method, balance, balance_threshold, max_repeat, include_negatives)."""
    keys=training.DATASET_KEYS
    try:params=training.clean_params({k:v for k,v in request.query_params.items() if k in keys})
    except ValueError as e:raise HTTPException(422,str(e))
    rows=approved_images(db,_ids(inspection_ids),tower_type or None);names=class_list(db)
    review_ids=[r.id for r,_,_ in rows];per={}
    if review_ids:
        for rid,cid,n in db.execute(select(Annotation.review_id,Annotation.class_id,func.count()).where(Annotation.review_id.in_(review_ids)).group_by(Annotation.review_id,Annotation.class_id)).all():
            per.setdefault(rid,{})[cid]=n
    items=[{'id':m.id,'classes':per.get(r.id,{})} for r,m,_ in rows]
    negatives=sum(1 for x in items if not x['classes'])
    if not params['include_negatives']:items=[x for x in items if x['classes']]
    _,_,report=training.plan(items,params,names)
    return {'images':len(items),'negatives':negatives,'boxes':sum(sum(x['classes'].values()) for x in items),
            'classes':[{'id':c['id'],'name':c['name'],'boxes':c['train_boxes']+c['val_boxes']} for c in report['classes']],'split':report}
class TrainingIn(BaseModel):
    name:str|None=Field(None,max_length=60)
    source_model:str=Field(min_length=1,max_length=500)
    tower_type:str|None=Field(None,pattern='^(lattice|monopole)$')
    inspection_ids:list[int]=Field(default_factory=list,max_length=5000)
    params:dict=Field(default_factory=dict)
@app.post('/api/v1/training/runs',status_code=202)
def start_training(data:TrainingIn,request:Request,background:BackgroundTasks,db:Session=Depends(get_db)):
    """Fine-tune data.source_model on the approved images of the chosen inspections (all when none are chosen)."""
    try:params=training.clean_params(data.params)
    except ValueError as e:raise HTTPException(422,str(e))
    machine=training_info()
    if machine.get('status')=='worker_offline':raise HTTPException(503,'The GPU worker is offline: start backend/run-worker.ps1 on the GPU machine')
    if machine.get('status')=='worker_outdated':raise HTTPException(503,'The GPU worker is connected but runs an older version without model training: update the code on the GPU machine (git pull) and restart backend/run-worker.ps1')
    if machine.get('status')!='ready':raise HTTPException(503,f"Training is not available on the training machine: {machine.get('status')} (pip install -r requirements-ml.txt)")
    if db.scalar(select(func.count()).select_from(TrainingRun).where(TrainingRun.status.in_(TRAIN_ACTIVE))):raise HTTPException(409,'A training run is already in progress: wait for it or stop it first')
    rows=approved_images(db,data.inspection_ids or None,data.tower_type)
    if not params['include_negatives']:
        with_boxes=set(db.scalars(select(Annotation.review_id).where(Annotation.review_id.in_([r.id for r,_,_ in rows])).distinct()).all()) if rows else set()
        rows=[x for x in rows if x[0].id in with_boxes]
    if len(rows)<2:raise HTTPException(409,f'Training needs at least 2 QC-approved images; this selection has {len(rows)}. Approve images in QC Review first.')
    name=training.safe_name(data.name or '') or f"{data.tower_type or 'tower'}-finetune-{now():%Y%m%d-%H%M%S}"
    if db.scalar(select(TrainingRun.id).where(TrainingRun.name==name)):raise HTTPException(409,f'A training run named {name} already exists')
    user=getattr(request.state,'auth_user',None)
    run=TrainingRun(name=name,tower_type=data.tower_type,source_model=data.source_model,inspection_ids=sorted({i.id for _,_,i in rows}),params=params,
                    class_names=class_list(db),epochs=params['epochs'],detail=f'Queued: {len(rows)} approved images from {data.source_model}',created_by=user.email if user else None)
    db.add(run);db.flush();log_event(db,request,'training',run.id,'started',f'{len(rows)} approved images',label=run.name);db.commit();db.refresh(run);gpu.start(background,'train_model',run_id=run.id);return to_dict(run)
def _train_prepare(db,run_id):
    run=db.get(TrainingRun,run_id)
    if run.status not in ('queued','running'):raise HTTPException(409,'Training run was cancelled')
    rows=approved_images(db,run.inspection_ids or None,run.tower_type)
    if not run.params.get('include_negatives',True):
        with_boxes=set(db.scalars(select(Annotation.review_id).where(Annotation.review_id.in_([r.id for r,_,_ in rows])).distinct()).all()) if rows else set()
        rows=[x for x in rows if x[0].id in with_boxes]
    names=class_list(db);run.class_names=names;items=[]
    for r,m,_ in rows:
        img=ROOT/m.storage_key;label=yolo_labels.label_path(img)
        if not label.is_file() and not storage.head(label):  # approved before labels were written: write it now from the database
            anns=db.scalars(select(Annotation).where(Annotation.review_id==r.id)).all()
            W,H=(anns[0].image_width,anns[0].image_height) if anns else (1,1)
            yolo_labels.write_label(img,anns,W,H,class_catalog(db))
        items.append({'media_id':m.id,'image_key':m.storage_key,'label_key':label.relative_to(ROOT).as_posix()})
    run.status='running';run.stage='dataset';run.started_at=now();run.detail=f'Building the dataset from {len(items)} images';db.commit()
    return {'run_id':run.id,'name':run.name,'source':run.source_model,'params':run.params,'names':names,'items':items}
def _train_progress(db,stage,pct,detail,run_id,**_):
    run=db.get(TrainingRun,run_id)
    if run is None:return False
    try:d=json.loads(detail) if detail else {}
    except ValueError:d={'message':detail}
    if run.status=='running':run.stage=stage;run.progress=max(0,min(99,int(pct)))
    if d.get('epochs'):run.epoch,run.epochs=d.get('epoch',run.epoch),d['epochs']
    if d.get('row'):
        row=d['row'];run.history=[h for h in (run.history or []) if h.get('epoch')!=row.get('epoch')]+[row]
        run.detail=f"Epoch {row['epoch']}/{run.epochs} · mAP50 {row.get('mAP50') or 0:.3f} · mAP50-95 {row.get('mAP50_95') or 0:.3f}"
    elif d.get('message'):run.detail=d['message'][:500]
    db.commit();return run.status not in ('cancelling','cancelled')
def _train_apply(db,result,run_id):
    run=db.get(TrainingRun,run_id);cancelled=run.status in ('cancelling','cancelled') or result.get('stopped')
    run.status='cancelled' if cancelled else 'completed';run.stage='done';run.progress=100;run.finished_at=now()
    run.dataset=result.get('dataset');run.history=result.get('history') or run.history;run.metrics=result.get('metrics');run.best_epoch=result.get('best_epoch')
    run.best_path=result.get('best');run.last_path=result.get('last');run.files=result.get('files') or []
    m=run.metrics or {};ds=run.dataset or {}
    run.detail=(f"{'Stopped' if cancelled else 'Finished'} after {len(run.history or [])} epoch(s) in {round((result.get('seconds') or 0)/60,1)} min · "
                f"best epoch {run.best_epoch} · mAP50 {m.get('mAP50') or 0:.3f} · mAP50-95 {m.get('mAP50_95') or 0:.3f} · {ds.get('train',0)} train / {ds.get('val',0)} val images"
                +(f" · {len(ds.get('skipped') or [])} skipped" if ds.get('skipped') else ''))
    db.commit();return to_dict(run)
def _train_fail(db,error,run_id):
    db.rollback();run=db.get(TrainingRun,run_id)
    if run is None:return
    if run.status=='cancelled':return
    run.status='failed';run.finished_at=now();run.detail=f"Training failed: {error['detail']}"[:2000];db.commit()
gpu.register('train_model',prepare=_train_prepare,apply=_train_apply,fail=_train_fail,progress=_train_progress)
gpu.register('activate_trained_model',prepare=lambda db,run_id,tower_type:{'weights':db.get(TrainingRun,run_id).best_path,'tower_type':tower_type},
             apply=lambda db,result,**_:result,lane='quick')
@app.get('/api/v1/training/runs')
def training_runs(db:Session=Depends(get_db)):
    return [to_dict(r) for r in db.scalars(select(TrainingRun).order_by(TrainingRun.id.desc())).all()]
def _run(db,run_id):
    run=db.get(TrainingRun,run_id)
    if not run:raise HTTPException(404,'Training run not found')
    return run
@app.get('/api/v1/training/runs/{run_id}')
def training_run(run_id:int,db:Session=Depends(get_db)):return to_dict(_run(db,run_id))
@app.post('/api/v1/training/runs/{run_id}/cancel')
def cancel_training(run_id:int,request:Request,db:Session=Depends(get_db)):
    """Stop a run: a queued one never starts; a running one stops after the current epoch and keeps its weights so far.
    Asking again while it is stopping marks it stopped (e.g. the server restarted and the run is gone)."""
    run=_run(db,run_id)
    if run.status=='queued' or run.status=='cancelling':run.status='cancelled';run.finished_at=now();run.detail='Cancelled'+(' (forced)' if run.stage!='queued' else ' before it started')
    elif run.status=='running':run.status='cancelling';run.detail='Stopping after the current epoch…'
    else:raise HTTPException(409,f'Training run is {run.status}')
    log_event(db,request,'training',run.id,'cancelled',label=run.name);db.commit();return to_dict(run)
class ActivateIn(BaseModel):
    tower_type:str=Field(pattern='^(lattice|monopole)$')
@app.post('/api/v1/training/runs/{run_id}/activate')
def activate_training(run_id:int,data:ActivateIn,request:Request,db:Session=Depends(get_db)):
    """Use the run's best.pt as the detection model for lattice or monopole towers (the old model is backed up)."""
    run=_run(db,run_id)
    if run.status not in ('completed','cancelled') or not run.best_path:raise HTTPException(409,'This run has no saved best.pt to use')
    res=gpu.call('activate_trained_model',run_id=run.id,tower_type=data.tower_type)
    run=db.get(TrainingRun,run_id);db.refresh(run)
    run.activated_as=[*[a for a in (run.activated_as or [])],{'tower_type':data.tower_type,'at':now().isoformat(),'path':res.get('path'),'backup':res.get('backup')}]
    log_event(db,request,'training',run.id,'activated',f'now detects {data.tower_type} towers',label=run.name);db.commit();return {'run':to_dict(run),**res}
TRAIN_FILES={'.pt':'application/octet-stream','.csv':'text/csv','.png':'image/png','.jpg':'image/jpeg','.yaml':'text/yaml'}
@app.get('/api/v1/training/runs/{run_id}/files/{name:path}')
def training_file(run_id:int,name:str,db:Session=Depends(get_db)):
    """A file of a run: weights/best.pt, weights/last.pt, results.csv, results.png, confusion_matrix.png ..."""
    run=_run(db,run_id);rel=f'runs/{run.name}/{name}'
    if rel not in (run.files or []):raise HTTPException(404,'No such file in this run')
    try:path=storage.fetch(training.TRAIN_DIR/rel)
    except Exception:path=training.TRAIN_DIR/rel
    if not path.is_file():raise HTTPException(404,'The file is on the training machine only (configure the shared bucket to download it here)')
    ext=path.suffix.lower();fname=f'{run.name}_{path.name}' if ext=='.pt' else path.name
    return FileResponse(path,media_type=TRAIN_FILES.get(ext,'application/octet-stream'),filename=fname if ext in ('.pt','.csv','.yaml') else None)
@app.delete('/api/v1/training/runs/{run_id}',status_code=204)
def delete_training(run_id:int,request:Request,files:bool=False,db:Session=Depends(get_db)):
    """Remove a finished run from the list; files=true also deletes its folder (weights, dataset copy, plots)."""
    run=_run(db,run_id)
    if run.status in TRAIN_ACTIVE:raise HTTPException(409,'Stop the run first')
    if files and not gpu.REMOTE:
        shutil.rmtree(training.TRAIN_DIR/'runs'/run.name,ignore_errors=True)
        for rel in run.files or []:storage.delete(training.TRAIN_DIR/rel)
    forget_target(db,'training',[run.id]);log_event(db,request,'training',-run.id,'deleted','with its files' if files else '',label=run.name)
    db.delete(run);db.commit();return Response(status_code=204)

# ---------- the built web app (production: one service serves the API and the frontend) ----------
DIST=Path(os.getenv('FRONTEND_DIST',str(Path(__file__).resolve().parent.parent.parent/'frontend'/'dist'))).resolve()
if (DIST/'index.html').is_file():
    @app.get('/{path:path}',include_in_schema=False)
    def web_app(path:str):
        if path.startswith(('api/','uploads/','recon/','vendor-refs/')):raise HTTPException(404,'Not found')
        f=(DIST/path).resolve()
        hashed=path.startswith('assets/')  # Vite puts a content hash in these names: a changed file has a new name
        if path and f.is_file() and DIST in f.parents:return FileResponse(f,headers={'Cache-Control':'public, max-age=31536000, immutable'} if hashed else None)
        if hashed:raise HTTPException(404,'Not found',headers={'Cache-Control':'no-store'})  # a page of an earlier deployment: never answer with index.html
        return FileResponse(DIST/'index.html',headers={'Cache-Control':'no-cache'})  # client-side routes (/twin, /reconstruction ...)
