from datetime import datetime, timezone
from sqlalchemy import String, Integer, BigInteger, Float, DateTime, ForeignKey, Text, JSON, UniqueConstraint, Boolean, Index
from sqlalchemy.orm import Mapped, mapped_column
from .database import Base

def now(): return datetime.now(timezone.utc)
class User(Base):
    __tablename__ = 'users'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(160))
    role: Mapped[str] = mapped_column(String(24), default='viewer')  # admin | manager | inspector | viewer
    password_hash: Mapped[str] = mapped_column(String(512))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    permissions: Mapped[list | None] = mapped_column(JSON, nullable=True)  # chosen for this person (auth.PERMISSIONS); None = the role's usual ones

class AuthSession(Base):
    __tablename__ = 'auth_sessions'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id'), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class Site(Base):
    __tablename__ = 'sites'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(80), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    region: Mapped[str] = mapped_column(String(120), default='Unknown')
    tower_type: Mapped[str] = mapped_column(String(60), default='Lattice')
    height_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default='active')  # active | maintenance | decommissioned | archived
    operator: Mapped[str | None] = mapped_column(String(120), nullable=True)  # tower company / mobile operator
    address: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    # the drone photo that placed the tower on the map and the position in it (site_photo.py); None: added before photos were required
    photo_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    photo_latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    photo_longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, default=now)
    created_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    created_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    updated_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
class Inspection(Base):
    __tablename__ = 'inspections'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_id: Mapped[int] = mapped_column(ForeignKey('sites.id'))
    label: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(48), default='draft')
    tower_type: Mapped[str | None] = mapped_column(String(60), nullable=True)  # chosen at upload (lattice / monopole); None = the site's type
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    # who did it: the signed-in user's name at that moment and their id (names can change). None = before this was recorded
    created_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    created_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inspected_by: Mapped[str | None] = mapped_column(String(160), nullable=True)  # typed in: the pilot / field inspector, who may have no account
class Media(Base):
    __tablename__ = 'media'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'))
    filename: Mapped[str] = mapped_column(String(255))
    storage_key: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(128))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)  # videos and point clouds can exceed 2 GB
    # a still frame extracted from an uploaded video (see frames.py); None for files uploaded directly
    parent_media_id: Mapped[int | None] = mapped_column(ForeignKey('media.id'), nullable=True, index=True)
    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_time: Mapped[float | None] = mapped_column(Float, nullable=True)  # seconds into the video
    uploaded_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    uploaded_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    uploaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
class Asset(Base):
    __tablename__ = 'assets'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_id: Mapped[int] = mapped_column(ForeignKey('sites.id'))
    code: Mapped[str] = mapped_column(String(100), unique=True)
    category: Mapped[str] = mapped_column(String(100))
    condition: Mapped[str] = mapped_column(String(24), default='Unknown')
    identity_status: Mapped[str] = mapped_column(String(32), default='provisional')
    localization_status: Mapped[str] = mapped_column(String(32), default='unlocalized')
    x: Mapped[float | None] = mapped_column(Float, nullable=True)
    y: Mapped[float | None] = mapped_column(Float, nullable=True)
    z: Mapped[float | None] = mapped_column(Float, nullable=True)
    description: Mapped[str] = mapped_column(Text, default='')
class Defect(Base):
    __tablename__ = 'defects'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey('assets.id'))
    defect_type: Mapped[str] = mapped_column(String(100))
    proposed_grade: Mapped[str] = mapped_column(String(24), default='Unknown')
    review_status: Mapped[str] = mapped_column(String(32), default='pending')
    notes: Mapped[str] = mapped_column(Text, default='')
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    reviewed_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    reviewed_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
class Job(Base):
    __tablename__ = 'jobs'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'))
    kind: Mapped[str] = mapped_column(String(50), default='full_inspection')
    status: Mapped[str] = mapped_column(String(40), default='queued')
    stage: Mapped[str] = mapped_column(String(80), default='awaiting_worker')
    progress: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[str] = mapped_column(Text, default='')
    media_ids: Mapped[list | None] = mapped_column(JSON, nullable=True)  # uploaded files this run covers; None = the whole inspection
    started_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    started_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
class Detection(Base):
    # A detection is an observation, not an asset; asset_id is set later by reconciliation/review.
    __tablename__ = 'detections'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey('jobs.id'), index=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'), index=True)
    media_id: Mapped[int] = mapped_column(ForeignKey('media.id'))
    asset_id: Mapped[int | None] = mapped_column(ForeignKey('assets.id'), nullable=True)
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    class_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(255))
    review_status: Mapped[str] = mapped_column(String(32), default='unreviewed')
class ImageReview(Base):
    # Human sign-off for one image (or video frame); the approved boxes are its annotations.
    __tablename__ = 'image_reviews'
    __table_args__ = (UniqueConstraint('media_id', 'frame_index'),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'), index=True)
    media_id: Mapped[int] = mapped_column(ForeignKey('media.id'))
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default='approved')
    workflow: Mapped[str] = mapped_column(String(32))  # ai_detection | manual_qc
    job_id: Mapped[int | None] = mapped_column(ForeignKey('jobs.id'), nullable=True)  # detection run the review started from
    box_count: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str] = mapped_column(Text, default='')
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    reviewed_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    reviewed_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
class ReviewEvent(Base):
    # Every human action, only ever added to (see app/history.py): approving again must not hide who approved first.
    __tablename__ = 'review_events'
    __table_args__ = (Index('ix_review_events_target', 'kind', 'target_id'),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))  # tower | inspection | photo (target = media) | files | run | training | defect | box3d | structure | asset | model
    target_id: Mapped[int] = mapped_column(Integer)  # negative: that row has been deleted
    site_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inspection_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label: Mapped[str | None] = mapped_column(String(255), nullable=True)  # its name then, readable after it is deleted
    changes: Mapped[list | None] = mapped_column(JSON, nullable=True)  # what changed, one line of text each
    after_user: Mapped[str | None] = mapped_column(String(160), nullable=True)  # whose earlier work this changed
    action: Mapped[str] = mapped_column(String(32))  # approved | rejected | needs_evidence | moved | inspected_by ...
    detail: Mapped[str] = mapped_column(Text, default='')
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    user_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
class Annotation(Base):
    # Human-approved box. Raw model detections stay untouched in `detections` for model evaluation.
    __tablename__ = 'annotations'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    review_id: Mapped[int] = mapped_column(ForeignKey('image_reviews.id'), index=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'), index=True)
    media_id: Mapped[int] = mapped_column(ForeignKey('media.id'))
    frame_index: Mapped[int] = mapped_column(Integer, default=0)
    detection_id: Mapped[int | None] = mapped_column(ForeignKey('detections.id'), nullable=True)
    source: Mapped[str] = mapped_column(String(24))  # model | model_edited | manual
    class_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)  # model score, kept for reference
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)
    # equipment manufacturer, for vendor classes (sector antennas, microwave dishes)
    manufacturer: Mapped[str | None] = mapped_column(String(100), nullable=True)
    product_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    vendor_source: Mapped[str | None] = mapped_column(String(24), nullable=True)  # reviewer | ai (suggestion left as-is)
    vendor_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)  # AI confidence when vendor_source == 'ai'
    vendor_evidence: Mapped[str | None] = mapped_column(Text, nullable=True)
    vendor_basis: Mapped[str | None] = mapped_column(String(24), nullable=True)  # AI evidence: logo_text | reference_match | structure | none
    # condition assessment (any class): Good | Fair | Poor | Critical | Unknown, 0-100 score, [{type, severity, extent_percent, location, evidence, source}]
    condition_grade: Mapped[str | None] = mapped_column(String(16), nullable=True)
    condition_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    condition_defects: Mapped[list | None] = mapped_column(JSON, nullable=True)
    condition_source: Mapped[str | None] = mapped_column(String(24), nullable=True)  # ai | reviewer
    condition_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    condition_verified: Mapped[str | None] = mapped_column(String(16), nullable=True)  # confirmed | disputed | not_run (second-model check)
    condition_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
class Model3D(Base):
    __tablename__ = 'models_3d'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'))
    url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(40), default='not_available')
    quality: Mapped[dict] = mapped_column(JSON, default=dict)
    job_id: Mapped[int | None] = mapped_column(ForeignKey('jobs.id'), nullable=True)  # reconstruction job that built it
    dense: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, default=now)
class RegistrationCandidate(Base):
    __tablename__ = 'registration_candidates'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey('models_3d.id'), index=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'), index=True)
    site_id: Mapped[int] = mapped_column(ForeignKey('sites.id'), index=True)
    class_name: Mapped[str] = mapped_column(String(100))
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)  # horizontal model axis (Three.js Z)
    z: Mapped[float] = mapped_column(Float)  # model height (Three.js Y)
    confidence: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32), default='needs_review')
    evidence_count: Mapped[int] = mapped_column(Integer)
    media_count: Mapped[int] = mapped_column(Integer)
    point_count: Mapped[int] = mapped_column(Integer)
    spread: Mapped[float] = mapped_column(Float)
    detection_ids: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    # oriented 3D box (viewer units): width along the tower tangent, height vertical, depth facing outward; yaw about +Y
    size_w: Mapped[float | None] = mapped_column(Float, nullable=True)
    size_h: Mapped[float | None] = mapped_column(Float, nullable=True)
    size_d: Mapped[float | None] = mapped_column(Float, nullable=True)
    yaw: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_method: Mapped[str | None] = mapped_column(String(16), nullable=True)  # dense (fitted to dense points) | estimate (photo-based)
    box_points: Mapped[int | None] = mapped_column(Integer, nullable=True)  # dense points the box was fitted to
    fit_iou: Mapped[float | None] = mapped_column(Float, nullable=True)  # median agreement between projected 3D box and source 2D boxes
    reviewed_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    reviewed_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class WorkerTask(Base):
    # Work for the GPU worker when the server has no GPU (GPU_WORKER=remote, e.g. on Railway): detection runs,
    # 3D reconstruction and the vision-model calls. The worker claims queued rows from this table (see app/gpu.py).
    __tablename__ = 'worker_tasks'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(40))
    lane: Mapped[str] = mapped_column(String(8), default='long')  # long (jobs) | quick (interactive calls someone waits on)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default='queued', index=True)  # queued | running | done | failed
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # {'status': http status, 'detail': message}
    worker: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class WorkerState(Base):
    # Heartbeat of the GPU worker: what it can do (YOLO model, COLMAP, vision models) and when it was last seen.
    __tablename__ = 'worker_state'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    info: Mapped[dict] = mapped_column(JSON, default=dict)
    seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class PointCloudFile(Base):
    # An uploaded point cloud (LAS/LAZ/PLY/XYZ...) or its sidecar (.lax index, .prj coordinate system) for an inspection.
    # Building from it replaces COLMAP's dense reconstruction (see app/pointcloud.py).
    __tablename__ = 'point_cloud_files'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    storage_key: Mapped[str] = mapped_column(String(500))
    file_format: Mapped[str] = mapped_column(String(16))  # extension without the dot: las, laz, ply, xyz, pts, txt, csv, lax, prj
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    uploaded_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    uploaded_by_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # COPC copy for the browser (every point, streamed level of detail by Potree): converted with Untwine on the GPU worker
    copc_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    copc_status: Mapped[str | None] = mapped_column(String(20), nullable=True)  # queued / converting / ready / failed
    copc_points: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    copc_error: Mapped[str | None] = mapped_column(Text, nullable=True)

class Structure(Base):
    # One physical structure at a site (a monopole, later a lattice tower), kept across surveys: each LiDAR model's fit is
    # matched to it by position (see structure_fits and app/structure_fit.py). Labels are editable; retiring is a reviewer's call.
    __tablename__ = 'structures'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_id: Mapped[int] = mapped_column(ForeignKey('sites.id'), index=True)
    label: Mapped[str] = mapped_column(String(80))
    kind: Mapped[str] = mapped_column(String(32), default='monopole')  # monopole | unknown (not fitted as a monopole)
    easting: Mapped[float] = mapped_column(Float)   # base centre in the survey's coordinate system
    northing: Mapped[float] = mapped_column(Float)
    crs: Mapped[str | None] = mapped_column(String(200), nullable=True)
    ground_z: Mapped[float | None] = mapped_column(Float, nullable=True)  # ground at the base, survey heights
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    scope: Mapped[str | None] = mapped_column(String(16), nullable=True)  # null / 'site' | 'model': fitted on a photo model that could not be
    # placed on the map, so it is that model's only and never matched to other surveys

class CadScene(Base):
    # The generic CAD layer of one model (app/cad_generic.py): shapes round its structures that no recogniser names (tubes,
    # bars, plates, boxes). One per model, replaced by each Generate CAD; not compared between surveys.
    __tablename__ = 'cad_scenes'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey('models_3d.id'), index=True, unique=True)
    version: Mapped[str] = mapped_column(String(16))
    source: Mapped[str | None] = mapped_column(String(16), nullable=True)  # lidar | photos
    frame: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # photo models: {'to_viewer'}, as structure_fits.frame
    members: Mapped[list] = mapped_column(JSON, default=list)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class StructureFit(Base):
    # A structure as measured in one LiDAR model: tracked values (params) and the CAD members the 3D Twin draws (geometry,
    # model-local metres). Comparisons pair fits of one fitter_version from different inspections.
    __tablename__ = 'structure_fits'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    structure_id: Mapped[int] = mapped_column(ForeignKey('structures.id'), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey('models_3d.id'), index=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey('inspections.id'), index=True)
    fitter_version: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))  # ok | partial | failed
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    geometry: Mapped[list] = mapped_column(JSON, default=list)
    source: Mapped[str | None] = mapped_column(String(16), nullable=True)  # null / 'lidar' | 'photos': the cloud it was fitted to
    frame: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # photo models: {'to_viewer': 4x4} from the fit's metres to the viewer
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class TrainingRun(Base):
    # Fine-tuning of a YOLO detector on QC-approved images (app/training.py). Weights and plots live in
    # <YOLO_TRAIN_DIR>/runs/<name>/ on the training machine (and the bucket); paths here are relative to YOLO_TRAIN_DIR.
    __tablename__ = 'training_runs'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    tower_type: Mapped[str | None] = mapped_column(String(24), nullable=True)  # lattice | monopole | None (all)
    source_model: Mapped[str] = mapped_column(String(500))
    inspection_ids: Mapped[list] = mapped_column(JSON, default=list)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    class_names: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(24), default='queued')  # queued | running | cancelling | completed | cancelled | failed
    stage: Mapped[str] = mapped_column(String(40), default='queued')
    progress: Mapped[int] = mapped_column(Integer, default=0)
    epoch: Mapped[int] = mapped_column(Integer, default=0)
    epochs: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[str] = mapped_column(Text, default='')
    dataset: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    history: Mapped[list] = mapped_column(JSON, default=list)
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    best_epoch: Mapped[int | None] = mapped_column(Integer, nullable=True)
    best_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    last_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    files: Mapped[list] = mapped_column(JSON, default=list)
    activated_as: Mapped[list] = mapped_column(JSON, default=list)  # [{'tower_type', 'at', 'path', 'backup'}]
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class DetectionClass(Base):
    # The detection class list: id = YOLO class id (app/classes.py). Append-only: ids are never renumbered.
    __tablename__ = 'detection_classes'
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    created_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class ServerSetting(Base):
    # Values every server process must agree on (e.g. the key that signs point cloud links)
    __tablename__ = 'server_settings'
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(Text)

class ChunkedUpload(Base):
    # A large upload in progress: its parts may arrive at different server processes
    __tablename__ = 'chunked_uploads'
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    inspection_id: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16))  # media | pointcloud
    name: Mapped[str] = mapped_column(String(255))
    ext: Mapped[str] = mapped_column(String(255))
    key: Mapped[str] = mapped_column(Text)
    size: Mapped[int] = mapped_column(BigInteger)
    content_type: Mapped[str] = mapped_column(String(255), default='')
    s3_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    s3_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    parts: Mapped[int] = mapped_column(Integer)
    part_size: Mapped[int] = mapped_column(Integer)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)  # assembled in the bucket
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class ChunkedPart(Base):
    __tablename__ = 'chunked_parts'
    upload_id: Mapped[str] = mapped_column(ForeignKey('chunked_uploads.id'), primary_key=True)
    number: Mapped[int] = mapped_column(Integer, primary_key=True)
    etag: Mapped[str | None] = mapped_column(Text, nullable=True)
    digest: Mapped[str] = mapped_column(String(64))
