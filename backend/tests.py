import math, pytest, time
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app

def test_health():
    with TestClient(app) as client:
        r=client.get('/health')
        assert r.status_code==200 and r.json()['ai_inference']=='not_configured'

def test_registration_clusters_need_multiple_images():
    import numpy as np
    from app.registration import _clusters
    rows=[{'position':np.array([0.,0.,0.]),'weight':.9,'confidence':.8,'media_id':1,'detection_id':10,'point_count':5},
          {'position':np.array([.03,0.,0.]),'weight':.8,'confidence':.82,'media_id':2,'detection_id':11,'point_count':7},
          {'position':np.array([2.,0.,0.]),'weight':.95,'confidence':.9,'media_id':3,'detection_id':12,'point_count':8}]
    result=_clusters(rows,.1)
    assert len(result)==1 and result[0]['media_count']==2 and set(result[0]['detection_ids'])=={10,11}

def test_registration_suppresses_duplicate_2d_boxes_only_within_class():
    from types import SimpleNamespace as NS
    from app.registration import _nms
    box=lambda i,name,confidence,x1,x2:NS(id=i,class_name=name,confidence=confidence,x1=x1,y1=10,x2=x2,y2=90)
    boxes=[box(1,'rru',.92,10,90),box(2,'rru',.80,12,88),box(3,'rru',.85,110,170),box(4,'sector_antenna',.75,12,88)]
    kept=_nms(boxes)
    assert {b.id for b in kept}=={1,3,4}  # duplicate RRU removed; neighbour and other class retained

def test_registration_merges_multiview_fragments_not_neighbours(monkeypatch):
    import numpy as np
    from types import SimpleNamespace as NS
    from app import registration as reg
    det=lambda i,x1,x2:NS(id=i,confidence=.9,x1=x1,y1=10,x2=x2,y2=110)
    def candidate(position,views):
        return {'class_name':'sector_antenna','position':np.array(position,float),'confidence':.9,'media_count':2,
                'evidence_count':2,'point_count':100,'spread':.02,'detection_ids':[d.id for _,d in views],
                'size_w':.3,'size_h':1.2,'size_d':.15,'yaw':0.,'box_method':'dense','box_points':80,
                'fit_iou':.8,'_views':views}
    first=candidate([1,3,0],[('a',det(1,10,50)),('b',det(2,12,52))])
    fragment=candidate([1.02,3,.01],[('a',det(3,11,51)),('b',det(4,13,53))])
    neighbour=candidate([1,3,.4],[('a',det(5,70,110)),('b',det(6,72,112))])
    monkeypatch.setattr(reg,'fit_to_detections',lambda c,*args,**kwargs:c)
    out=reg.merge_duplicate_candidates([first,fragment,neighbour],{}, {},np.eye(4))
    assert len(out)==2
    assert sorted(c['media_count'] for c in out)==[2,2]
    assert sorted(len(c['detection_ids']) for c in out)==[2,2]

def test_registration_uses_shape_aware_ladder_validation():
    from app.registration import candidate_is_valid
    base={'class_name':'ladder','box_method':'dense','media_count':4,'confidence':.423,'fit_iou':.303,
          'size_w':.077,'size_h':.667,'size_d':.029}
    assert candidate_is_valid(base)
    assert not candidate_is_valid(base|{'size_h':.12})  # compact false positive, not a ladder

def _registration_fixture():
    import uuid
    from app.database import SessionLocal
    from app.models import Inspection, Model3D, RegistrationCandidate, Site
    with SessionLocal() as db:
        site=Site(code='REG-'+uuid.uuid4().hex[:10],name='Registration review test');db.add(site);db.flush()
        inspection=Inspection(site_id=site.id,label='3D review');db.add(inspection);db.flush()
        model=Model3D(inspection_id=inspection.id,status='completed',quality={});db.add(model);db.flush()
        rows=[RegistrationCandidate(model_id=model.id,inspection_id=inspection.id,site_id=site.id,class_name='rru',x=i*.2,y=0,z=1,
               confidence=.9,status='needs_review',evidence_count=5,media_count=5,point_count=100,spread=.01,detection_ids=[10+i],
               size_w=.05,size_h=.1,size_d=.03,yaw=0,box_method='dense',box_points=80,fit_iou=.8) for i in range(2)]
        db.add_all(rows);db.commit();return model.id,inspection.id,[row.id for row in rows]

def test_registration_review_api_supports_single_and_bulk_decisions():
    model_id,_,ids=_registration_fixture()
    with TestClient(app) as client:
        r=client.patch(f'/api/v1/registrations/{ids[0]}',json={'status':'approved'})
        assert r.status_code==200 and r.json()['status']=='approved'
        r=client.post(f'/api/v1/models/{model_id}/registrations/review',json={'candidate_ids':ids,'status':'needs_adjustment'})
        assert r.status_code==200 and r.json()['updated_count']==2
        assert {row['status'] for row in r.json()['candidates']}=={'needs_adjustment'}
        r=client.patch(f'/api/v1/registrations/{ids[0]}/geometry',json={'x':.3,'y':-.2,'z':1.4,'yaw':7.0})
        assert r.status_code==200 and (r.json()['x'],r.json()['y'],r.json()['z'])==(.3,-.2,1.4)
        assert -3.1416<=r.json()['yaw']<=3.1416
        assert client.patch(f'/api/v1/registrations/{ids[0]}',json={'status':'approved'}).status_code==200
        assert client.patch(f'/api/v1/registrations/{ids[0]}/geometry',json={'x':0,'y':0,'z':0}).status_code==409
        assert client.patch(f'/api/v1/registrations/{ids[0]}',json={'status':'invalid'}).status_code==422

def test_registration_rebuild_preserves_approved_id_and_updates_unreviewed_in_place():
    import numpy as np
    from sqlalchemy import select
    from app.database import SessionLocal
    from app.main import reconcile_registrations
    from app.models import Inspection, Model3D, RegistrationCandidate
    model_id,inspection_id,ids=_registration_fixture()
    with SessionLocal() as db:
        model,inspection=db.get(Model3D,model_id),db.get(Inspection,inspection_id)
        approved,mutable=db.get(RegistrationCandidate,ids[0]),db.get(RegistrationCandidate,ids[1]);approved.status='approved';db.commit()
        def generated(position,detection_id):return {'class_name':'rru','position':np.array(position,float),'confidence':.92,'spread':.01,
            'media_count':6,'evidence_count':6,'point_count':120,'detection_ids':[detection_id],'size_w':.05,'size_h':.1,'size_d':.03,
            'yaw':0.,'box_method':'dense','box_points':90,'fit_iou':.82}
        stats=reconcile_registrations(db,model,inspection,[generated([.01,1.01,0],10),generated([.22,1.02,0],11),generated([.5,1,0],12)]);db.commit()
        rows=list(db.scalars(select(RegistrationCandidate).where(RegistrationCandidate.model_id==model_id)))
        assert stats=={'created':1,'updated':1,'preserved':1,'removed':0}
        assert len(rows)==3 and db.get(RegistrationCandidate,approved.id).status=='approved'
        assert db.get(RegistrationCandidate,mutable.id).x==pytest.approx(.22) and db.get(RegistrationCandidate,mutable.id).status=='needs_review'

def test_registration_rebuild_preserves_needs_adjustment_geometry():
    import numpy as np
    from app.database import SessionLocal
    from app.main import reconcile_registrations
    from app.models import Inspection, Model3D, RegistrationCandidate
    model_id,inspection_id,ids=_registration_fixture()
    with SessionLocal() as db:
        model,inspection=db.get(Model3D,model_id),db.get(Inspection,inspection_id);row=db.get(RegistrationCandidate,ids[0])
        row.status='needs_adjustment';row.x=.35;db.commit()
        generated={'class_name':'rru','position':np.array([.02,1,0],float),'confidence':.92,'spread':.01,'media_count':6,
                   'evidence_count':6,'point_count':120,'detection_ids':[10],'size_w':.05,'size_h':.1,'size_d':.03,
                   'yaw':0,'box_method':'dense','box_points':80,'fit_iou':.8}
        result=reconcile_registrations(db,model,inspection,[generated]);db.commit()
        kept=db.get(RegistrationCandidate,ids[0])
        assert result['preserved']==1 and kept.status=='needs_adjustment' and kept.x==pytest.approx(.35)

def test_sites_and_dashboard():
    with TestClient(app) as client:
        assert client.get('/api/v1/sites').status_code==200
        assert 'assets' in client.get('/api/v1/dashboard').json()

def test_process_without_detector():
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Test run'}).json()
        r=client.post(f"/api/v1/inspections/{i['id']}/process")
        assert r.status_code==202 and r.json()['status']=='awaiting_worker'
        assert client.get(f"/api/v1/inspections/{i['id']}/detections").json()==[]

def test_approve_image_annotations():
    from app.database import SessionLocal
    from app.models import Detection, Job
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'QC run'}).json()
        m=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('t.png',b'\x89PNG\r\n\x1a\n','image/png')}).json()
        with SessionLocal() as db:  # stand-in for a detector run
            job=Job(inspection_id=i['id'],kind='detection',status='completed',stage='detection');db.add(job);db.flush()
            dets=[Detection(job_id=job.id,inspection_id=i['id'],media_id=m['id'],class_id=k,class_name=n,confidence=.9,x1=10,y1=10,x2=50,y2=50,image_width=100,image_height=80,model_name='test') for k,n in [(0,'qc_antenna'),(1,'qc_rru'),(1,'qc_rru')]]
            db.add_all(dets);db.commit();keep,edit,drop,job_id=dets[0].id,dets[1].id,dets[2].id,job.id
        assert client.get(f"/api/v1/media/{m['id']}/annotations").json()=={'review':None,'annotations':[],'history':[]}
        boxes=[{'detection_id':keep,'class_name':'qc_antenna','x1':10,'y1':10,'x2':50,'y2':50},
               {'detection_id':edit,'class_name':'qc_antenna','x1':12,'y1':10,'x2':50,'y2':50},
               {'class_name':'qc_new_part','x1':95,'y1':70,'x2':60,'y2':200}]  # reversed + out of bounds: normalised and clamped
        r=client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'ai_detection','job_id':job_id,'image_width':100,'image_height':80,'boxes':boxes})
        assert r.status_code==200,r.text
        body=r.json();a=body['annotations']
        assert body['review']['status']=='approved' and body['review']['box_count']==3
        assert [x['source'] for x in a]==['model','model_edited','manual']
        assert (a[2]['x1'],a[2]['y1'],a[2]['x2'],a[2]['y2'])==(60,70,95,80)
        assert a[2]['class_id'] not in (a[0]['class_id'],) and a[2]['confidence'] is None
        status={d['id']:d['review_status'] for d in client.get(f"/api/v1/inspections/{i['id']}/detections").json()}
        assert status=={keep:'accepted',edit:'corrected',drop:'rejected'}
        assert 'qc_new_part' in [c['name'] for c in client.get('/api/v1/classes').json()]
        # the approved boxes are saved beside the image as a YOLO training label (class cx cy w h, normalised)
        from app.main import ROOT
        img=ROOT/client.get(f"/api/v1/inspections/{i['id']}/media").json()[0]['url'].removeprefix('/uploads/')
        label=img.with_suffix('.txt');assert label.is_file()
        rows=[l.split() for l in label.read_text().splitlines()]
        assert rows[0]==[str(a[0]['class_id']),'0.300000','0.375000','0.400000','0.500000']
        assert len(rows)==3 and rows[2]==[str(a[2]['class_id']),'0.775000','0.937500','0.350000','0.125000']
        names=(img.parent/'classes.txt').read_text().splitlines()
        assert names[a[0]['class_id']]=='qc_antenna' and names[a[2]['class_id']]=='qc_new_part'
        # re-approving replaces the set; QC can approve an image as having no objects
        r=client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':100,'image_height':80,'boxes':[]})
        assert r.json()['annotations']==[] and r.json()['review']['workflow']=='manual_qc'
        assert label.read_text()==''  # a reviewed negative: empty label file
        assert len(client.get(f"/api/v1/inspections/{i['id']}/reviews").json())==1
        bad=client.put(f"/api/v1/media/{m['id']}/annotations",json={'image_width':100,'image_height':80,'boxes':[{'class_name':'x','x1':5,'y1':5,'x2':5.5,'y2':40}]})
        assert bad.status_code==422 and len(client.get(f"/api/v1/media/{m['id']}/annotations").json()['annotations'])==0

def _add_site(client, data, headers=None, photo=None):
    """Add a tower the way the form does: its fields and a drone photo (taken at 17.38375, 78.467292 unless given)."""
    import json
    return client.post('/api/v1/sites', headers=headers, data={'data': json.dumps(data)}, files={'photo': ('DJI_0001.jpg', photo or _drone_jpeg(), 'image/jpeg')})
def _drone_jpeg(orientation=6):
    """64x48 JPEG carrying the metadata a DJI camera writes: EXIF+GPS+MakerNote, XMP, ICC, IPTC, MPF index, comment."""
    import io
    from PIL import Image, ImageCms
    ex=Image.Exif();ex[0x010F]='DJI';ex[0x0110]='FC6310';ex[0x0112]=orientation
    ex[0x8769]={0x927C:b'DJI makernote \x01\x02'};ex[0x8825]={1:'N',2:(17.0,23.0,1.5),3:'E',4:(78.0,28.0,2.25)}
    icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    b=io.BytesIO();Image.new('RGB',(64,48),(128,128,128)).save(b,'JPEG',exif=ex,icc_profile=icc,quality=90);j=b.getvalue()
    seg=lambda m,body:bytes([0xFF,m])+(len(body)+2).to_bytes(2,'big')+body
    xmp=b'http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:Description drone-dji:GimbalYawDegree="-87.5"/></x:xmpmeta>'
    return j[:2]+seg(0xE1,xmp)+seg(0xED,b'Photoshop 3.0\0IPTC')+seg(0xE2,b'MPF\0stale offsets')+seg(0xFE,b'survey 42')+j[2:]

def test_render_keeps_jpeg_metadata(tmp_path):
    pytest.importorskip('PIL')
    import io
    from PIL import Image, ImageOps
    from app.annotate import render, jpeg_segments
    src=_drone_jpeg();p=tmp_path/'drone.jpg';p.write_bytes(src)
    # ultralytics reads JPEGs upright, so boxes come in the 48x64 display frame of this orientation-6 image
    out,mime=render(p,[{'class_id':1,'class_name':'rru','confidence':.91,'x1':5,'y1':5,'x2':30,'y2':40}],seen_size=(48,64))
    assert mime=='image/jpeg'
    meta=[s for m,s in jpeg_segments(src)[0] if m in (0xE0,0xE1,0xED,0xFE) or (m==0xE2 and s[4:].startswith(b'ICC_PROFILE'))]
    assert all(s in out for s in meta) and b'MPF\0stale' not in out  # copied byte-for-byte; stale MPF index dropped
    im=Image.open(io.BytesIO(out));ex=im.getexif()
    assert im.size==(64,48) and ex[0x0112]==6 and ex[0x010F]=='DJI' and ex.get_ifd(0x8825)[1]=='N' and ex.get_ifd(0x8769)[0x927C]==b'DJI makernote \x01\x02'
    up=ImageOps.exif_transpose(im).convert('RGB')
    r,g,b=up.getpixel((5,20));assert g>r+20  # green rru outline where the box is in the upright frame
    assert up.getpixel((40,60))==up.getpixel((44,62))  # background untouched

def test_render_keeps_png_and_tiff_metadata(tmp_path):
    pytest.importorskip('PIL')
    import io
    from PIL import Image, PngImagePlugin
    from app.annotate import render
    box=[{'class_id':0,'class_name':'antenna','x1':2,'y1':2,'x2':20,'y2':20}]
    info=PngImagePlugin.PngInfo();info.add_text('Author','pilot');info.add_itxt('XML:com.adobe.xmp','<x:xmpmeta>drone-dji:FlightYawDegree="12" °</x:xmpmeta>')
    pe=Image.Exif();pe[0x010F]='DJI';Image.new('RGBA',(40,30),(10,20,30,255)).save(tmp_path/'a.png',pnginfo=info,exif=pe,dpi=(300,300))
    q=Image.open(io.BytesIO(render(tmp_path/'a.png',box)[0]))
    assert q.mode=='RGBA' and q.text==Image.open(tmp_path/'a.png').text and q.getexif()[0x010F]=='DJI' and round(q.info['dpi'][0])==300
    te=Image.Exif();te[271]='DJI';te[700]=b'<x:xmpmeta/>';te.get_ifd(0x8825).update({1:'N',2:(17.0,23.0,1.5)});te[0x8825]=0
    Image.new('RGB',(40,30),(10,20,30)).save(tmp_path/'a.tif',exif=te)
    r=Image.open(io.BytesIO(render(tmp_path/'a.tif',box)[0]))
    assert r.tag_v2[271]=='DJI' and r.tag_v2[700]==b'<x:xmpmeta/>' and r.getexif().get_ifd(0x8825)[1]=='N'

def test_annotated_download_endpoints():
    pytest.importorskip('PIL')
    import io, zipfile
    from PIL import Image
    from app.database import SessionLocal
    from app.models import Detection, Job
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Annotated output'}).json()
        m=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('DJI_0001.JPG',_drone_jpeg(),'image/jpeg')}).json()
        with SessionLocal() as db:
            job=Job(inspection_id=i['id'],kind='detection',status='completed',stage='detection');db.add(job);db.flush()
            db.add(Detection(job_id=job.id,inspection_id=i['id'],media_id=m['id'],class_id=0,class_name='sector_antenna',confidence=.8,x1=4,y1=4,x2=40,y2=50,image_width=48,image_height=64,model_name='test'));db.commit()
        r=client.get(f"/api/v1/media/{m['id']}/annotated")
        assert r.status_code==200 and r.headers['x-annotation-source']=='model' and r.headers['x-box-count']=='1'
        assert 'DJI_0001_detections.jpg' in r.headers['content-disposition']
        assert Image.open(io.BytesIO(r.content)).getexif().get_ifd(0x8825)[1]=='N' and b'GimbalYawDegree' in r.content
        assert client.get(f"/api/v1/media/{m['id']}/annotated?source=approved").status_code==404
        client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':48,'image_height':64,'boxes':[]})
        r=client.get(f"/api/v1/media/{m['id']}/annotated")
        assert r.headers['x-annotation-source']=='approved' and r.headers['x-box-count']=='0'
        z=client.get(f"/api/v1/inspections/{i['id']}/annotated.zip?source=model")
        assert z.status_code==200
        with zipfile.ZipFile(io.BytesIO(z.content)) as f:
            assert f.namelist()==['DJI_0001_detections.jpg'] and b'drone-dji' in f.read('DJI_0001_detections.jpg')

def test_vendor_tags_suggestions_and_csv(monkeypatch):
    pytest.importorskip('PIL')
    from app import vendor
    with TestClient(app) as client:
        info=client.get('/api/v1/vendors').json()
        assert info['classes']==['sector_antenna','microwave_dish'] and 'Ericsson' in info['manufacturers']['sector_antenna']
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Vendor tags'}).json()
        m=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('DJI_0002.JPG',_drone_jpeg(1),'image/jpeg')}).json()
        boxes=[{'class_name':'sector_antenna','x1':2,'y1':2,'x2':30,'y2':40,'manufacturer':'Ericsson','product_model':'AIR 6449','vendor_source':'ai','vendor_confidence':.9,'vendor_evidence':'logo'},
               {'class_name':'microwave_dish','x1':32,'y1':2,'x2':60,'y2':30,'manufacturer':'Huawei','vendor_source':'reviewer','vendor_confidence':.5},
               {'class_name':'bolts','x1':40,'y1':35,'x2':50,'y2':45,'manufacturer':'Ericsson'}]
        a=client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':64,'image_height':48,'boxes':boxes}).json()['annotations']
        assert [(x['manufacturer'],x['product_model'],x['vendor_source'],x['vendor_confidence']) for x in a]==[('Ericsson','AIR 6449','ai',.9),('Huawei',None,'reviewer',None),(None,None,None,None)]
        csv_text=client.get(f"/api/v1/inspections/{i['id']}/annotations.csv").text
        assert 'DJI_0002.JPG,' in csv_text and 'Ericsson,AIR 6449,ai,0.9' in csv_text
        seen={}
        monkeypatch.setattr(vendor,'status',lambda:'ready')
        monkeypatch.setattr(vendor,'suggest',lambda im,cls,refs=():seen.update(size=im.size,cls=cls,refs=[r[0] for r in refs]) or {'manufacturer':'Unknown','confidence':.1})
        r=client.post(f"/api/v1/media/{m['id']}/vendor-suggestion",json={'class_name':'microwave_dish','x1':32,'y1':2,'x2':60,'y2':30,'image_width':64,'image_height':48})
        assert r.status_code==200 and r.json()['manufacturer']=='Unknown' and seen['cls']=='microwave_dish' and seen['size']==(36,34)  # 28px box + 15% padding, clipped at the image edge
        assert 'Huawei' not in seen['refs']  # the reviewer-tagged box itself is not offered as its own reference
        client.post(f"/api/v1/media/{m['id']}/vendor-suggestion",json={'class_name':'microwave_dish','x1':2,'y1':30,'x2':30,'y2':47,'image_width':64,'image_height':48})
        assert 'Huawei' in seen['refs']  # ...but it is a reference for other dishes
        assert client.get('/api/v1/vendors').json()['reviewer_references']['microwave_dish']>=1
        assert client.post(f"/api/v1/media/{m['id']}/vendor-suggestion",json={'class_name':'bolts','x1':1,'y1':1,'x2':9,'y2':9,'image_width':64,'image_height':48}).status_code==422
        monkeypatch.setattr(vendor,'status',lambda:'unreachable')
        assert client.post(f"/api/v1/media/{m['id']}/vendor-suggestion",json={'class_name':'sector_antenna','x1':1,'y1':1,'x2':9,'y2':9,'image_width':64,'image_height':48}).status_code==503

def test_structure_decision_logic(monkeypatch):
    pytest.importorskip('PIL')
    from PIL import Image
    from app import vendor
    im=Image.new('RGB',(40,80),'white');refs=[('NEC',im),('NEC',im),('Ceragon',im)]
    monkeypatch.setattr(vendor,'compare_model',lambda:'thinking-model')  # don't depend on a local Ollama
    def run(answers):
        it=iter(answers);monkeypatch.setattr(vendor,'_chat',lambda *a,**k:(next(it),1.0));return vendor.suggest(im,'microwave_dish',refs)
    logo_unknown={'manufacturer':'Unknown','confidence':.1,'evidence':'plain'}
    describe=lambda guess='Unknown',gc=0:{'features':{'dish_type':'shrouded'},'own_knowledge_guess':guess,'own_knowledge_confidence':gc,'reasoning':'r'}
    compare=lambda ok,sim:{'same_equipment_type':True,'matching_features':['outline'],'differing_features':[] if ok else ['ODU position'],'same_product':'yes' if ok else 'no','similarity':sim,'reasoning':'v'}
    r=run([{'manufacturer':'Huawei','confidence':.95,'evidence':'logo'}])
    assert (r['manufacturer'],r['basis'])==('Huawei','logo_text')  # a legible logo wins; no structure pass
    r=run([logo_unknown,describe(),compare(True,.9),compare(False,.2)])  # one call per manufacturer: NEC, then Ceragon
    assert (r['manufacturer'],r['basis'],r['confidence'])==('NEC','reference_match',.6) and r['reference_vendors']==['NEC','Ceragon']  # capped below logo evidence
    r=run([logo_unknown,describe(),compare(False,.3),compare(True,.8)])
    assert r['manufacturer']=='Ceragon'
    r=run([logo_unknown,describe(),compare(False,.3),compare(False,.2)])
    assert (r['manufacturer'],r['basis'])==('Unknown','none') and 'No reference matched' in r['evidence']
    r=run([logo_unknown,describe(),compare(True,.9),compare(True,.85)])
    assert r['manufacturer']=='Unknown' and 'Ambiguous' in r['evidence'] and r['ambiguous']  # two close matches: don't pick one...
    assert [(c['manufacturer'],c['similarity']) for c in r['candidates']]==[('NEC',.9),('Ceragon',.85)]  # ...offer both to the reviewer
    def flaky(answers):  # a comparison that never answers is skipped, not fatal
        it=iter(answers)
        def chat(*a,**k):
            x=next(it)
            if x is None: raise RuntimeError('VLM returned no usable JSON')
            return x,1.0
        monkeypatch.setattr(vendor,'_chat',chat);return vendor.suggest(im,'microwave_dish',refs)
    r=flaky([logo_unknown,describe(),None,compare(True,.8)])
    assert r['manufacturer']=='Ceragon' and 'NEC gave no answer' in r['evidence']
    monkeypatch.setattr(vendor,'compare_model',lambda:None)  # thinking model missing: skip, don't trust the instruct model
    r=run([logo_unknown,describe()])
    assert r['manufacturer']=='Unknown' and 'Structure comparison skipped' in r['evidence'] and not r['candidates']
    monkeypatch.setattr(vendor,'compare_model',lambda:'thinking-model')
    refs[:]=[('ANDREW',im),('CommScope',im),('Kathrein',im)]  # brands of one company are compared together: two calls, not three
    r=run([logo_unknown,describe(),compare(True,.9),compare(False,.3)])
    assert (r['manufacturer'],r['basis'])==('CommScope','reference_match') and r['reference_vendors']==['CommScope','Ericsson'] and 'ANDREW brand' in r['evidence']
    refs[:]=[('NEC',im),('NEC',im),('Ceragon',im)]
    r=run([logo_unknown,describe('Ericsson',.8),compare(False,.3),compare(False,.2)])
    assert r['manufacturer']=='Unknown' and r['structure_hint']=='Ericsson' and 'Unverified hint' in r['evidence']  # model knowledge never becomes the tag

def test_reference_library_import(tmp_path, monkeypatch):
    pytest.importorskip('PIL')
    import io, csv
    from PIL import Image
    from app import vendor, refs_import
    monkeypatch.setattr(vendor,'VENDOR_REFERENCE_DIR',tmp_path)
    def jpg(w,h):
        b=io.BytesIO();Image.new('RGB',(w,h),'white').save(b,'JPEG');return b.getvalue()
    got=[]
    def fake_fetch(url,timeout=30):
        got.append(url)
        if 'missing' in url: raise OSError('404')
        return jpg(600,900)
    monkeypatch.setattr(refs_import,'fetch',fake_fetch)
    man=tmp_path/'manifest.csv'
    man.write_text('category,manufacturer,model,view,url,page,status,downloaded,notes\n'
                   'Sector_Antennas,ANDREW,NNHH-65B-R4-V1,front,https://x/a.jpg/thumbnail,https://p,ok,NO,\n'
                   'Sector_Antennas,ANDREW,NNHH-65B-R4-V1,bottom_straight,https://x/b.jpg,https://p,ok,NO,\n'
                   'Sector_Antennas,ANDREW,NNHH-65B-R4-V1,side_installed,https://x/c.jpg,https://p,ok,NO,\n'
                   'Microwave_Dishes,Aviat_Networks,AND-VHLP6,rear_three_quarter,https://x/missing.jpg,https://p,ok,NO,check model\n',encoding='utf-8')
    rows=refs_import.import_manifest(man,log=lambda *a:None)
    assert got[0]=='https://x/a.jpg/medium'  # thumbnail links are upgraded
    assert [r['status'][:6] for r in rows]==['ok','ok','ok','failed'] and rows[3]['manufacturer']=='Aviat'
    lib=vendor.library('sector_antenna')
    assert {r['view']:r['match'] for r in lib}=={'front':True,'bottom_straight':False,'side_installed':True}  # connector ends: reviewer only
    assert [p.name for _,p in vendor.folder_references('sector_antenna')]==['NNHH-65B-R4-V1__side_installed.jpg','NNHH-65B-R4-V1__front.jpg']  # drone-like views first
    assert 'ANDREW' in vendor.manufacturers('sector_antenna')
    (tmp_path/'sector_antenna'/'Huawei').mkdir();Image.new('RGB',(100,200)).save(tmp_path/'sector_antenna'/'Huawei'/'aau.jpg')  # added by hand
    assert ('Huawei','aau.jpg') in [(m,p.name) for m,p in vendor.folder_references('sector_antenna')]
    with TestClient(app) as client:
        r=client.get('/api/v1/vendor-references',params={'class_name':'sector_antenna','manufacturer':'andrew'}).json()
        assert len(r)==3 and all(x['url'].startswith('/vendor-refs/sector_antenna/ANDREW/') for x in r) and sum(x['match'] for x in r)==2
    assert list(csv.DictReader(open(tmp_path/'references.csv',encoding='utf-8')))[3]['status'].startswith('failed')

def test_condition_rules_and_second_opinion(monkeypatch):
    pytest.importorskip('PIL')
    from PIL import Image
    from app import condition, vendor
    n=condition.normalise
    d=lambda t,s,e:{'type':t,'severity':s,'extent_percent':e,'location':'bracket','evidence':'brown flakes'}
    r=n({'image_quality':'good','grade':'Good','health_score':95,'confidence':.8,'defects':[d('rust','severe',60)],'summary':'s'})
    assert r['grade']=='Critical' and r['health_score']<=30 and r['rust_percent']==60  # a severe defect can't be Good
    r=n({'image_quality':'good','grade':'Good','health_score':95,'confidence':.8,'defects':[d('rust','moderate',20)],'summary':'s'})
    assert (r['grade'],r['rust_percent'])==('Poor',20)
    assert n({'image_quality':'good','grade':'Poor','health_score':40,'confidence':.8,'defects':[],'summary':'s'})['grade']=='Fair'  # no defect, no Poor
    r=n({'image_quality':'insufficient','grade':'Good','health_score':90,'confidence':.9,'defects':[],'summary':'s'})
    assert (r['grade'],r['health_score'])==('Unknown',None)
    calls=[];im=Image.new('RGB',(200,300),'white')
    monkeypatch.setattr(vendor,'_chat',lambda *a,**k:calls.append(1))
    r=condition.assess_verified(im,'bolts',(11,15))
    assert r['grade']=='Unknown' and r['skipped'] and not calls  # too small: the model isn't asked
    monkeypatch.setattr(vendor,'compare_model',lambda:'thinking-model')
    def chat_seq(answers):
        it=iter(answers);monkeypatch.setattr(vendor,'_chat',lambda *a,**k:(next(it),1.0))
    rusty={'image_quality':'good','grade':'Fair','health_score':80,'confidence':.7,'defects':[d('rust','minor',10)],'summary':'Light rust.'}
    clean={'image_quality':'good','grade':'Good','health_score':98,'confidence':.8,'defects':[],'summary':'Clean.'}
    chat_seq([rusty,clean]);r=condition.assess_verified(im,'rru',(124,162))
    assert r['verified']=='disputed' and r['confidence']<=.3 and 'check visually' in r['summary'] and r['defects'][0]['confirmed'] is False
    chat_seq([rusty,{**rusty,'defects':[d('corrosion','minor',15)]}]);r=condition.assess_verified(im,'rru',(124,162))
    assert r['verified']=='confirmed' and r['defects'][0]['confirmed']  # rust vs corrosion count as the same finding
    chat_seq([clean]);r=condition.assess_verified(im,'rru',(124,162))
    assert r['grade']=='Good' and r['verified']=='not_run'  # nothing to re-check

def test_condition_saved_and_exported(monkeypatch):
    pytest.importorskip('PIL')
    from app import condition
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Condition'}).json()
        m=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('DJI_0003.JPG',_drone_jpeg(1),'image/jpeg')}).json()
        defects=[{'type':'rust','severity':'moderate','extent_percent':20,'location':'bracket base','evidence':'orange-brown flaking','source':'ai','confirmed':True}]
        boxes=[{'class_name':'mounting_brackets','x1':2,'y1':2,'x2':40,'y2':40,'condition_grade':'Poor','condition_score':55,'condition_defects':defects,'condition_source':'ai','condition_confidence':.7,'condition_verified':'confirmed','condition_summary':'Rust on bracket.'},
               {'class_name':'sector_antenna','x1':42,'y1':2,'x2':62,'y2':46,'condition_grade':'Good','condition_score':95,'condition_defects':[],'condition_source':'reviewer','condition_confidence':.9,'condition_verified':'confirmed'},
               {'class_name':'bolts','x1':5,'y1':42,'x2':9,'y2':46,'condition_grade':'Shiny'}]  # invalid grade: ignored
        a=client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':64,'image_height':48,'boxes':boxes}).json()['annotations']
        assert (a[0]['condition_grade'],a[0]['condition_verified'],a[0]['condition_defects'][0]['extent_percent'])==('Poor','confirmed',20)
        assert (a[1]['condition_source'],a[1]['condition_confidence'],a[1]['condition_verified'])==('reviewer',None,None)  # reviewer grades carry no AI confidence
        assert a[2]['condition_grade'] is None
        csv_text=client.get(f"/api/v1/inspections/{i['id']}/annotations.csv").text
        assert 'Poor,55,20,rust moderate ~20% @ bracket base,ai,confirmed,Rust on bracket.' in csv_text
        monkeypatch.setattr(condition.vendor,'status',lambda:'ready')
        monkeypatch.setattr(condition,'assess_verified',lambda im,cls,size:{'grade':'Good','size':list(size),'cls':cls})
        r=client.post(f"/api/v1/media/{m['id']}/condition-assessment",json={'class_name':'rru','x1':2,'y1':2,'x2':40,'y2':30,'image_width':64,'image_height':48}).json()
        assert r=={'grade':'Good','size':[38.0,28.0],'cls':'rru'}

def test_site_inventory_from_approved_images():
    with TestClient(app) as client:
        site=_add_site(client,{'code':'TWR-INV-'+str(__import__('uuid').uuid4())[:6],'name':'Inventory test'}).json()
        i=client.post('/api/v1/inspections',json={'site_id':site['id'],'label':'Survey'}).json()
        up=lambda n:client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':(n,b'\x89PNG\r\n\x1a\n','image/png')}).json()
        m1,m2=up('a.png'),up('b.png')
        boxes=[{'class_name':'sector_antenna','x1':1,'y1':1,'x2':20,'y2':40,'manufacturer':'Ericsson','vendor_source':'reviewer','condition_grade':'Good','condition_score':95,'condition_defects':[],'condition_source':'reviewer'},
               {'class_name':'mounting_brackets','x1':22,'y1':1,'x2':40,'y2':20,'condition_grade':'Poor','condition_score':50,'condition_source':'ai','condition_verified':'confirmed',
                'condition_defects':[{'type':'rust','severity':'moderate','extent_percent':20,'location':'base','evidence':'brown'}]},
               {'class_name':'sector_antenna','x1':42,'y1':1,'x2':60,'y2':40}]
        client.put(f"/api/v1/media/{m1['id']}/annotations",json={'workflow':'manual_qc','image_width':64,'image_height':48,'boxes':boxes})
        inv=client.get(f"/api/v1/sites/{site['id']}/inventory").json()
        s=inv['summary']
        assert (s['images_total'],s['images_approved'],s['items'],s['items_with_defects'])==(2,1,3,1)
        assert s['grades']=={'Good':1,'Poor':1,'Not assessed':1} and s['manufacturers']=={'Ericsson':1} and s['defect_types']=={'rust':1} and s['verified']=={'confirmed':1}
        ant=[c for c in s['by_class'] if c['class_name']=='sector_antenna'][0]
        assert ant['count']==2 and ant['manufacturers']=={'Ericsson':1}
        imgs={x['filename']:x for x in inv['images']}
        assert imgs['a.png']['status']=='approved' and len(imgs['a.png']['items'])==3 and imgs['a.png']['image_width']==64
        assert imgs['b.png']['status']=='pending' and imgs['b.png']['items']==[]
        assert client.get(f"/api/v1/sites/{site['id']}/inventory",params={'inspection_id':999999}).json()['images']==[]
        d=client.get('/api/v1/dashboard').json();assert d['observed_items']>=3 and d['items_with_defects']>=1

def test_frame_plan_and_real_extraction(tmp_path):
    from app import frames
    assert frames.plan(1000,30,300)==list(range(0,1000,30))  # ~1 frame/s at 30 fps
    assert len(frames.plan(30000,30,300))==300 and frames.plan(30000,30,300)[1]==100  # long flight: stride widens to stay under the cap
    cv2=pytest.importorskip('cv2');np=pytest.importorskip('numpy')
    v=tmp_path/'clip.mp4';w=cv2.VideoWriter(str(v),cv2.VideoWriter_fourcc(*'mp4v'),30,(64,48))
    for i in range(90):w.write(np.full((48,64,3),i*2,np.uint8))
    w.release()
    out=frames.extract(v,tmp_path/'frames',stride=30)
    assert [(f,round(t,2),wd,ht) for f,t,_,wd,ht in out]==[(0,0.0,64,48),(30,1.0,64,48),(60,2.0,64,48)] and all(p.is_file() for _,_,p,_,_ in out)
    assert frames.label('DJI_0042.MP4',30,61.5)==('DJI_0042_f000030.jpg','01:01.5')

def test_video_frames_and_scoped_processing(monkeypatch):
    pytest.importorskip('PIL')
    from PIL import Image
    from app import detector, frames
    from app.main import ROOT
    box={'class_id':0,'class_name':'sector_antenna','confidence':.9,'x1':1,'y1':1,'x2':20,'y2':30}
    monkeypatch.setattr(detector,'status',lambda *a:'ready')
    monkeypatch.setattr(detector,'detect',lambda path,video=False,tower=None:iter([(0,64,48,[box])]))
    calls=[]
    def fake_extract(video_path,out_dir,*a,**k):
        calls.append(1);out_dir.mkdir(parents=True,exist_ok=True);out=[]
        for idx,sec in ((0,0.0),(30,1.0)):
            p=out_dir/f'{idx:06d}.jpg';Image.new('RGB',(64,48),'gray').save(p);out.append((idx,sec,p,64,48))
        return out
    monkeypatch.setattr(frames,'extract',fake_extract)
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Video'}).json()
        img=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('a.jpg',_drone_jpeg(1),'image/jpeg')}).json()
        vid=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('DJI_0042.MP4',b'not really a video','video/mp4')}).json()
        j=client.post(f"/api/v1/inspections/{i['id']}/process",params={'media_ids':[vid['id']]}).json()  # just the new upload
        assert j['media_ids']==[vid['id']]
        j=client.get(f"/api/v1/jobs/{j['id']}").json()
        assert j['status']=='completed' and 'incl. 2 video frames' in j['detail'],j
        media=client.get(f"/api/v1/inspections/{i['id']}/media").json()
        fr=[m for m in media if m['parent_media_id']==vid['id']]
        assert [(m['filename'],m['frame_index'],m['frame_time'],m['content_type']) for m in fr]==[('DJI_0042_f000000.jpg',0,0.0,'image/jpeg'),('DJI_0042_f000030.jpg',30,1.0,'image/jpeg')]
        assert client.get(fr[1]['url']).status_code==200  # served like any upload
        dets=client.get(f"/api/v1/inspections/{i['id']}/detections").json()
        assert sorted(d['media_id'] for d in dets)==sorted(m['id'] for m in fr)  # frames have boxes; the image wasn't processed yet
        j2=client.post(f"/api/v1/inspections/{i['id']}/process",params={'only_new':True}).json()
        assert j2['media_ids']==[img['id']]  # only the image is new
        dets=client.get(f"/api/v1/inspections/{i['id']}/detections").json()
        assert sorted(d['media_id'] for d in dets)==sorted([img['id']]+[m['id'] for m in fr])  # each file from its latest run
        assert client.post(f"/api/v1/inspections/{i['id']}/process",params={'only_new':True}).status_code==409
        client.post(f"/api/v1/inspections/{i['id']}/process")  # full re-run reuses the frames
        assert len(calls)==1 and len([m for m in client.get(f"/api/v1/inspections/{i['id']}/media").json() if m['parent_media_id']])==2
        assert len(client.get(f"/api/v1/inspections/{i['id']}/detections").json())==3
        site=client.get(f"/api/v1/sites/1/inventory",params={'inspection_id':i['id']}).json()
        assert {x['filename']:x['video'] for x in site['images']}=={'a.jpg':None,'DJI_0042_f000000.jpg':'DJI_0042.MP4','DJI_0042_f000030.jpg':'DJI_0042.MP4'}

def test_annotated_output_uses_each_files_latest_run(monkeypatch):
    pytest.importorskip('PIL')
    from app import detector
    box={'class_id':0,'class_name':'sector_antenna','confidence':.9,'x1':2,'y1':2,'x2':30,'y2':40}
    monkeypatch.setattr(detector,'status',lambda *a:'ready')
    monkeypatch.setattr(detector,'detect',lambda path,video=False,tower=None:iter([(0,64,48,[box])]))
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Scoped runs'}).json()
        old=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('old.jpg',_drone_jpeg(1),'image/jpeg')}).json()
        client.post(f"/api/v1/inspections/{i['id']}/process")
        new=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('new.jpg',_drone_jpeg(1),'image/jpeg')}).json()
        client.post(f"/api/v1/inspections/{i['id']}/process",params={'only_new':True})  # newest run covers only new.jpg
        for m in (old,new):  # the older photo still downloads with its boxes from the earlier run
            r=client.get(f"/api/v1/media/{m['id']}/annotated?source=model")
            assert r.status_code==200 and r.headers['x-box-count']=='1',(m['filename'],r.headers.get('x-box-count'))

def test_review_regressions(monkeypatch):
    pytest.importorskip('PIL')
    import urllib.request
    from PIL import Image
    from app import detector, frames, vendor, condition
    box={'class_id':0,'class_name':'sector_antenna','confidence':.9,'x1':2,'y1':2,'x2':30,'y2':40}
    monkeypatch.setattr(detector,'status',lambda *a:'ready')
    monkeypatch.setattr(detector,'detect',lambda path,video=False,tower=None:iter([(0,64,48,[box])]))
    def bad_video(*a,**k):raise RuntimeError('Cannot open video broken.MOV')
    monkeypatch.setattr(frames,'extract',bad_video)
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Regressions'}).json()
        up=lambda n,b,t:client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':(n,b,t)}).json()
        a=up('a.jpg',_drone_jpeg(1),'image/jpeg');v=up('broken.MOV',b'xx','video/quicktime')
        j=client.post(f"/api/v1/inspections/{i['id']}/process").json();j=client.get(f"/api/v1/jobs/{j['id']}").json()
        assert j['status']=='completed' and 'FAILED 1: broken.MOV' in j['detail'] and j['media_ids']==[a['id']]  # bad video reported, photo kept
        assert len(client.get(f"/api/v1/inspections/{i['id']}/detections").json())==1
        b=up('b.jpg',_drone_jpeg(1),'image/jpeg')
        j=client.post(f"/api/v1/inspections/{i['id']}/process",params={'only_new':True}).json()
        assert sorted(j['media_ids'])==sorted([v['id'],b['id']])  # uploaded after a full run = new; the failed video is retried
        # an HTML file declared as an image is stored as .png and can't be rendered as a page
        h=up('x.html',b'<script>alert(1)</script>','image/png')
        assert h['storage_key'].endswith('.png')
        assert h['storage_key'].startswith(f"sites/TWR-001/inspections/INS-{i['id']:06d}/images/")
        from app import media_paths,storage
        from app.tasks import ROOT
        assert storage.key_for(ROOT/h['storage_key'])=='uploads/'+h['storage_key']  # identical hierarchy in production S3
        assert media_paths.frame_dir(h['storage_key'],123).as_posix()==f"sites/TWR-001/inspections/INS-{i['id']:06d}/frames/MEDIA-000123"
        r=client.get('/uploads/'+h['storage_key']);assert r.headers['x-content-type-options']=='nosniff' and r.headers['content-type'].startswith('image/png')
    def timeout(*a,**k):raise TimeoutError('timed out')
    monkeypatch.setattr(urllib.request,'urlopen',timeout)
    with pytest.raises(RuntimeError,match='timed out'):vendor._chat('p','img',{})
    monkeypatch.setattr(vendor,'compare_model',lambda:'thinking-model')
    first={'grade':'Fair','health_score':80,'defects':[{'type':'rust','severity':'minor','extent_percent':10,'location':'x','evidence':'y','source':'ai'}],'rust_percent':10,'image_quality':'good','confidence':.7,'summary':'s','recommended_action':'','model':'m','seconds':1}
    r=condition.verify(Image.new('RGB',(80,80)),'rru',(80,80),first)
    assert r['verified']=='not_run' and r['grade']=='Fair'  # a timed-out second opinion keeps the first assessment

def test_ply_roundtrip_and_orientation(tmp_path):
    np=pytest.importorskip('numpy')
    from app import reconstruct as rc
    pts=np.random.default_rng(1).normal(size=(50,3)).astype(np.float32);cols=np.random.default_rng(2).integers(0,255,(50,3),dtype=np.uint8);faces=np.array([[0,1,2],[2,3,4]],np.int32)
    rc.write_ply(tmp_path/'m.ply',pts,cols,faces);r=rc.read_ply(tmp_path/'m.ply')
    assert np.allclose(r['points'],pts) and (r['colors']==cols).all() and (r['faces']==faces).all()
    (tmp_path/'a.ply').write_text('ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n4 5 6\n')
    assert rc.read_ply(tmp_path/'a.ply')['points'].tolist()==[[1,2,3],[4,5,6]]
    # synthetic drone orbit: 12 cameras circling 6 units above a vertical "tower", looking at it; then the whole scene is rotated arbitrarily
    th=np.linspace(0,2*np.pi,12,endpoint=False);C=np.stack([10*np.cos(th),10*np.sin(th),np.full(12,6.0)],1)
    tower=np.stack([np.random.default_rng(3).normal(0,.3,400),np.random.default_rng(4).normal(0,.3,400),np.random.default_rng(5).uniform(-8,4,400)],1)
    a,b=.7,-1.1;Rx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]);Rz=np.array([[np.cos(b),-np.sin(b),0],[np.sin(b),np.cos(b),0],[0,0,1]]);R0=Rz@Rx
    lines=['# images']
    for i,c in enumerate(C):
        z=-c/np.linalg.norm(c);x=np.cross(z,[0,0,1.0]);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.stack([x,y,z])@R0.T  # world->camera in the rotated world
        cw=R0@c;t=-R@cw;tr=np.trace(R);qw=np.sqrt(max(0,1+tr))/2
        qx,qy,qz=(R[2,1]-R[1,2])/(4*qw),(R[0,2]-R[2,0])/(4*qw),(R[1,0]-R[0,1])/(4*qw)
        lines+=[f'{i+1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 img{i}.jpg','']
    (tmp_path/'images.txt').write_text('\n'.join(lines))
    cams=rc.read_cameras_txt(tmp_path/'images.txt')
    assert np.allclose(cams[0]['center'],R0@C[0],atol=1e-6)  # centres recovered from the quaternions
    M=rc.normalising_transform((tower@R0.T).astype(np.float32),cams)
    up=(R0@[0,0,1.0])@M[:3,:3].T;up/=np.linalg.norm(up)
    assert up[1]>.98  # the tower stands upright (+Y)
    assert all(rc._apply(M,np.array([c['center']]))[0][1]>0 for c in cams)  # cameras above the scene centre

def test_reconstruction_job_flow(monkeypatch,tmp_path):
    np=pytest.importorskip('numpy')
    from app import reconstruct as rc
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'3D'}).json()
        assert client.post(f"/api/v1/inspections/{i['id']}/reconstruct").status_code==503  # COLMAP not configured in tests
        monkeypatch.setattr(rc,'status',lambda:'ready')
        up=lambda n:client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':(n,_drone_jpeg(1),'image/jpeg')}).json()
        up('DJI_0002.JPG');up('DJI_0001.JPG')
        assert client.post(f"/api/v1/inspections/{i['id']}/reconstruct").status_code==409  # fewer than 3 photos
        up('DJI_0003.JPG');seen={}
        def fake_run(work,photos,videos,dense,progress):
            seen.update(names=[p.name for p in photos],dense=dense);progress('mapping',40,'Solving cameras')
            (work/'web').mkdir(parents=True);rc.write_ply(work/'web'/'points.ply',np.zeros((3,3),np.float32));(work/'web'/'cameras.json').write_text('[]')
            return {'registered_images':3,'images_total':3,'sparse_points':1234,'models_found':1,'dense':dense,'dense_points':99,'mesh_faces':10,'seconds':5,
                    'files':{'web_points':'web/points.ply','web_cameras':'web/cameras.json','log':'colmap.log'}}
        monkeypatch.setattr(rc,'run',fake_run)
        j=client.post(f"/api/v1/inspections/{i['id']}/reconstruct",params={'dense':True}).json()
        assert j['kind']=='reconstruction'
        assert len(seen['names'])==3 and seen['dense'] is True
        job=client.get(f"/api/v1/jobs/{j['id']}").json()
        assert job['status']=='completed' and '3/3 images placed' in job['detail'] and '99 dense points' in job['detail']
        ms=client.get(f"/api/v1/inspections/{i['id']}/models").json()
        assert ms[0]['status']=='completed' and ms[0]['dense'] is True and ms[0]['urls']['web_points'].endswith('/web/points.ply')
        assert client.get(ms[0]['urls']['web_points']).status_code==200 and client.get(f"/api/v1/inspections/{i['id']}/model").json()['id']==ms[0]['id']
        def boom(*a,**k):raise rc.Failed('COLMAP could not connect the images into one model: they need more overlap')
        monkeypatch.setattr(rc,'run',boom)
        j=client.post(f"/api/v1/inspections/{i['id']}/reconstruct").json()
        job=client.get(f"/api/v1/jobs/{j['id']}").json();m=client.get(f"/api/v1/inspections/{i['id']}/models").json()[0]
        assert job['status']=='failed' and 'more overlap' in job['detail'] and m['status']=='failed' and m['urls']['log'].endswith('colmap.log')
        assert client.get(f"/api/v1/inspections/{i['id']}/detections").json()==[]  # reconstruction jobs aren't detection runs

def _fake_colmap(rc,np):
    """Stand-in for colmap.exe that writes the files each command would produce."""
    calls=[]
    def colmap(args,log,cwd=None):
        cmd=args[0];a={str(args[i]):args[i+1] for i in range(1,len(args)-1,2)};calls.append(cmd)
        with open(log,'a') as f:f.write(f'$ colmap {cmd}\n')
        if cmd=='feature_extractor':__import__('pathlib').Path(a['--database_path']).write_bytes(b'x'*1000)
        elif cmd=='mapper':  # a small text model (the app reads models itself, without colmap.exe)
            d=__import__('pathlib').Path(a['--output_path'])/'0';d.mkdir(parents=True,exist_ok=True)
            (d/'cameras.txt').write_text('1 SIMPLE_PINHOLE 64 48 50 32 24\n');(d/'points3D.txt').write_text('1 0 0 0 1 1 1 0.5\n')
            (d/'images.txt').write_text(''.join(f'{i+1} 1 0 0 0 {i} 0 5 1 photos/{i:05d}.jpg\n\n' for i in range(3)))
        elif cmd=='model_analyzer':
            with open(log,'a') as f:f.write('Registered images: 3\nPoints: 500\nMean track length: 4.2\nMean reprojection error: 0.8px\n')
        elif cmd=='model_converter' and a['--output_type']=='PLY':rc.write_ply(a['--output_path'],np.random.default_rng(0).normal(size=(500,3)).astype(np.float32))
        elif cmd=='model_converter':
            p=__import__('pathlib').Path(a['--output_path']);p.mkdir(parents=True,exist_ok=True)
            (p/'images.txt').write_text('\n'.join(f'{i+1} 1 0 0 0 {i} 0 5 1 photos/{i:05d}.jpg\n' for i in range(3)))
        elif cmd=='image_undistorter':(__import__('pathlib').Path(a['--output_path'])/'images').mkdir(parents=True,exist_ok=True)
        elif cmd=='patch_match_stereo':
            s=__import__('pathlib').Path(a['--workspace_path'])/'stereo'/'depth_maps';s.mkdir(parents=True,exist_ok=True);(s/'x.bin').write_bytes(b'd'*5000)
        elif cmd=='stereo_fusion':rc.write_ply(a['--output_path'],np.random.default_rng(1).normal(size=(2000,3)).astype(np.float32),np.full((2000,3),200,np.uint8))
        elif cmd=='poisson_mesher':rc.write_ply(a['--output_path'],np.eye(3,dtype=np.float32),faces=np.array([[0,1,2]],np.int32))
    return colmap,calls

def test_sparse_then_densify_pipeline(monkeypatch,tmp_path):
    np=pytest.importorskip('numpy');pytest.importorskip('PIL')
    import os
    from PIL import Image
    from app import reconstruct as rc
    fake,calls=_fake_colmap(rc,np);monkeypatch.setattr(rc,'colmap',fake)
    photos=[]
    for i in range(3):p=tmp_path/f'DJI_{i}.JPG';Image.new('RGB',(64,48)).save(p);photos.append(p)
    steps=[];prog=lambda s,p,d:steps.append((s,p))
    r=rc.run(tmp_path/'w1',photos,[],False,prog)
    assert (r['registered_images'],r['sparse_points'],r['sparse_model'],r['dense'])==(3,500,'sparse/0',False) and len(r['transform'])==4
    w1=tmp_path/'w1'
    assert not (w1/'database.db').exists() and not (w1/'sparse_txt').exists()  # build-only files cleaned up
    assert (w1/'sparse'/'0'/'images.txt').exists() and (w1/'web'/'points.ply').exists() and (w1/'web'/'cameras.json').exists()
    linked=w1/'images'/'photos'/'00000.jpg'
    assert linked.exists() and (os.stat(linked).st_nlink>=2 or os.path.samefile(linked,photos[0]) or linked.stat().st_size==photos[0].stat().st_size)  # hard link where possible
    calls.clear()
    d=rc.densify(w1,tmp_path/'w2',prog,r)
    assert 'feature_extractor' not in calls and 'mapper' not in calls and calls.count('patch_match_stereo')==1  # reuses the sparse solution
    w2=tmp_path/'w2'
    assert d['dense'] and d['dense_points']==2000 and d['mesh_faces']==1 and d['transform']==r['transform'] and d['registered_images']==3
    assert not (w2/'dense'/'stereo').exists() and (w2/'dense'/'fused.ply').exists() and (w2/'web'/'mesh.ply').exists() and (w2/'sparse.ply').exists()
    (w1/'sparse'/'0'/'images.txt').unlink()
    with pytest.raises(rc.Failed,match='missing'):rc.densify(w1,tmp_path/'w3',prog,{})  # old build without its sparse model

def test_densify_endpoint(monkeypatch):
    np=pytest.importorskip('numpy')
    from app import reconstruct as rc
    monkeypatch.setattr(rc,'status',lambda:'ready')
    def fake_run(work,photos,videos,dense,progress):
        (work/'web').mkdir(parents=True);rc.write_ply(work/'web'/'points.ply',np.zeros((3,3),np.float32))
        return {'registered_images':3,'images_total':3,'sparse_points':10,'models_found':1,'dense':False,'seconds':1,'sparse_model':'sparse/0','transform':np.eye(4).tolist(),'files':{'web_points':'web/points.ply'}}
    got={}
    def fake_densify(src,work,progress,q):
        got.update(src=src.name,q=q);(work/'web').mkdir(parents=True);rc.write_ply(work/'web'/'points.ply',np.zeros((3,3),np.float32))
        return {**{k:q[k] for k in ('registered_images','images_total','sparse_points','models_found')},'dense':True,'dense_points':99,'mesh_faces':5,'seconds':2,'files':{'web_points':'web/points.ply','web_mesh':'web/points.ply'}}
    monkeypatch.setattr(rc,'run',fake_run);monkeypatch.setattr(rc,'densify',fake_densify)
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Densify'}).json()
        for n in ('a.jpg','b.jpg','c.jpg'):client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':(n,_drone_jpeg(1),'image/jpeg')})
        sp=client.post(f"/api/v1/inspections/{i['id']}/reconstruct").json()
        src=client.get(f"/api/v1/inspections/{i['id']}/models").json()[0]
        j=client.post(f"/api/v1/models/{src['id']}/densify").json()
        assert got['src']==f"{i['id']}_{sp['id']}" and got['q']['sparse_model']=='sparse/0'
        job=client.get(f"/api/v1/jobs/{j['id']}").json();m=client.get(f"/api/v1/inspections/{i['id']}/models").json()[0]
        assert job['status']=='completed' and f"dense from model #{src['id']}" in job['detail'] and m['dense'] and m['quality']['source_model']==src['id'] and m['urls']['web_mesh']
        assert client.post(f"/api/v1/models/{m['id']}/densify").status_code==409  # already dense
        assert client.post('/api/v1/models/999999/densify').status_code==404

@pytest.mark.parametrize('video',[False,True])
def test_registration_boxes_from_synthetic_colmap(monkeypatch,tmp_path,video):
    np=pytest.importorskip('numpy')
    from types import SimpleNamespace as NS
    from app import registration as reg
    rng=np.random.default_rng(0);f,W,H=1000.0,2000,1500
    # two 0.6 wide x 1.2 tall x 0.2 deep panel antennas facing outward on opposite sides of a tower at the origin
    ants={'east':np.array([2.0,3.0,0.0]),'west':np.array([-2.0,3.0,0.0])}
    pts=[];pid=1;owner={}
    for name,c in ants.items():
        for _ in range(150):
            p=c+[rng.uniform(-.1,.1),rng.uniform(-.6,.6),rng.uniform(-.3,.3)];pts.append((pid,p));owner[pid]=name;pid+=1
    def look(cam,target):
        z=target-cam;z/=np.linalg.norm(z);x=np.cross(z,[0,1.0,0]);x/=np.linalg.norm(x);y=np.cross(z,x);return np.stack([x,y,z])  # COLMAP: x right, y down, z forward
    def quat(R):
        qw=np.sqrt(max(0,1+np.trace(R)))/2;return qw,(R[2,1]-R[1,2])/(4*qw),(R[0,2]-R[2,0])/(4*qw),(R[1,0]-R[0,1])/(4*qw)
    cams=[np.array([6.0*np.cos(a),5.0,6.0*np.sin(a)]) for a in np.radians([10,80,170,260])]
    img_lines=[];dets=[];media=[]
    for i,C in enumerate(cams):
        R=look(C,np.array([0,3.0,0]));t=-R@C;obs=[];per={}
        for pid_,p in pts:
            q=R@p+t
            if q[2]<=0:continue
            u,v=f*q[0]/q[2]+W/2,f*q[1]/q[2]+H/2
            if 0<=u<W and 0<=v<H:obs.append(f'{u} {v} {pid_}');per.setdefault(owner[pid_],[]).append((u,v))
        qw,qx,qy,qz=quat(R);img_lines+=[f'{i+1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 photos/{i:05d}.jpg',' '.join(obs)]
        media.append(NS(id=100+i,parent_media_id=None,content_type='image/jpeg',filename=f'DJI_{i:04d}.JPG',storage_key=f'k{i}.jpg'))
        for name,uv in per.items():
            uv=np.array(uv);dets.append(NS(id=len(dets)+1,media_id=100+i,class_name='sector_antenna',confidence=.9,x1=uv[:,0].min(),y1=uv[:,1].min(),x2=uv[:,0].max(),y2=uv[:,1].max()))
    txt=tmp_path/'txt';txt.mkdir();(tmp_path/'sparse'/'0').mkdir(parents=True)
    (txt/'images.txt').write_text('\n'.join(img_lines)+'\n');(txt/'cameras.txt').write_text(f'1 PINHOLE {W} {H} {f} {f} {W/2} {H/2}\n')
    (txt/'points3D.txt').write_text('\n'.join(f'{i} {p[0]} {p[1]} {p[2]} 128 128 128 0.5' for i,p in pts)+'\n')
    def fake_convert(model_dir):yield txt
    monkeypatch.setattr(reg,'_convert_model',fake_convert)
    if video:  # the same pictures, taken as frames from a video
        p=txt/'images.txt';p.write_text(__import__('re').sub(r'photos/0*(\d)\.jpg',lambda m:f'clip/{int(m[1])*30:06d}.jpg',p.read_text()))
        for i,m in enumerate(media):m.parent_media_id=7;m.frame_index=i*30
        media.append(NS(id=7,parent_media_id=None,content_type='video/mp4',filename='clip.mp4',storage_key='a/videos/clip.mp4',frame_index=None))
    out=reg.build_candidates(tmp_path,np.eye(4).tolist(),media,dets)
    assert len(out)==2 and {c['class_name'] for c in out}=={'sector_antenna'}
    for c in out:
        side='east' if c['position'][0]>0 else 'west';centre=ants[side]
        assert np.linalg.norm(c['position']-centre)<.25  # where the antenna is
        assert .4<c['size_w']<.9 and .9<c['size_h']<1.6 and c['size_d']<c['size_w']  # about 0.6 wide, 1.2 tall, thin
        assert abs(abs(c['yaw'])-np.pi/2)<.3  # faces outward along +/-X, away from the tower axis
    assert reg.rule_for('bolts')['radius']<reg.rule_for('sector_antenna')['radius'] and reg.rule_for('anything_new')==reg.DEFAULT_RULE  # every class is registered

def test_registration_dense_boxes_separate_neighbours(monkeypatch,tmp_path):
    np=pytest.importorskip('numpy')
    from types import SimpleNamespace as NS
    from app import registration as reg, reconstruct
    rng=np.random.default_rng(1);f,W,H=1200.0,2000,1500
    # two 0.3 wide x 1.2 tall x 0.15 deep panels side by side (0.45 apart) on the east face of a pole at the origin;
    # the sparse model has almost nothing on them, the dense cloud covers their surfaces and the pole behind
    ants=[np.array([1.0,3.0,-.225]),np.array([1.0,3.0,.225])];half=np.array([.075,.6,.15])
    def surface(c,n):
        p=rng.uniform(-1,1,(n,3));k=rng.integers(0,3,n);p[np.arange(n),k]=np.sign(p[np.arange(n),k]);return c+p*half
    pole=np.c_[.3*np.cos(a:=rng.uniform(0,2*np.pi,20000)),rng.uniform(0,6,20000),.3*np.sin(a)]
    dense=np.vstack([surface(c,6000) for c in ants]+[pole])
    reconstruct.write_ply(tmp_path/'fused.ply',dense.astype(np.float32))
    def look(cam,target):
        z=target-cam;z/=np.linalg.norm(z);x=np.cross(z,[0,1.0,0]);x/=np.linalg.norm(x);y=np.cross(z,x);return np.stack([x,y,z])
    def quat(R):
        qw=np.sqrt(max(0,1+np.trace(R)))/2;return qw,(R[2,1]-R[1,2])/(4*qw),(R[0,2]-R[2,0])/(4*qw),(R[1,0]-R[0,1])/(4*qw)
    img_lines=[];dets=[];media=[];sparse=[]
    corners=lambda c:c+np.array([[sx,sy,sz] for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)])*half
    for i,a in enumerate(np.radians([-35,-15,0,15,35])):
        C=np.array([6*np.cos(a),4.0,6*np.sin(a)]);R=look(C,np.array([1.0,3.0,0]));t=-R@C
        qw,qx,qy,qz=quat(R);img_lines+=[f'{i+1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 photos/{i:05d}.jpg','']
        media.append(NS(id=100+i,parent_media_id=None,content_type='image/jpeg',filename=f'DJI_{i:04d}.JPG',storage_key=f'k{i}.jpg'))
        for c in ants:  # YOLO box = the panel's outline in this photo
            q=corners(c)@R.T+t;uv=f*q[:,:2]/q[:,2:]+[W/2,H/2]
            dets.append(NS(id=len(dets)+1,media_id=100+i,class_name='sector_antenna',confidence=.9,image_width=W,image_height=H,
                           x1=uv[:,0].min(),y1=uv[:,1].min(),x2=uv[:,0].max(),y2=uv[:,1].max()))
    txt=tmp_path/'txt';txt.mkdir();(tmp_path/'sparse'/'0').mkdir(parents=True)
    (txt/'images.txt').write_text('\n'.join(img_lines)+'\n');(txt/'cameras.txt').write_text(f'1 PINHOLE {W} {H} {f} {f} {W/2} {H/2}\n')
    (txt/'points3D.txt').write_text('1 0 3 0 128 128 128 0.5\n')
    def fake_convert(model_dir):yield txt
    monkeypatch.setattr(reg,'_convert_model',fake_convert)
    out=reg.build_candidates(tmp_path,np.eye(4).tolist(),media,dets,tmp_path/'fused.ply')
    assert len(out)==2 and all(c['box_method']=='dense' and c['media_count']==5 for c in out)  # one box per panel, not merged
    for c in sorted(out,key=lambda c:c['position'][2]):
        truth=ants[0] if c['position'][2]<0 else ants[1]
        assert np.linalg.norm(c['position']-truth)<.1
        assert .2<c['size_w']<.45 and 1.0<c['size_h']<1.4 and c['size_d']<c['size_w']  # 0.3 wide, 1.2 tall, thin
        assert abs(abs(c['yaw'])-np.pi/2)<.35  # thin side along X (both panels sit on one face, so the tower axis can't say which way is out)
    # a group whose boxes don't line up with each other in 3D is not one object: dropped, not drawn
    assert reg.fit_box(np.zeros((2,3)),np.zeros(2)) is None and reg.fit_box(np.full((10,3),np.nan),np.zeros(2)) is None

def test_mounting_bracket_refinement_can_keep_dense_surface_anchor():
    np=pytest.importorskip('numpy')
    from types import SimpleNamespace as NS
    from app import registration as reg
    cam=('PINHOLE',[1000.,1000.,1000.,750.],2000,1500)
    pose=(None,None,None,1,np.eye(3),np.zeros(3))
    poses={'a':pose,'b':pose};cameras={1:cam}
    # The photo boxes are deliberately offset from the dense box centre. Structural brackets must stay on
    # the reconstructed surface instead of being pulled toward the triangulated centres of irregular 2D boxes.
    det=lambda: NS(x1=1080.,x2=1320.,y1=650.,y2=850.,image_width=2000,image_height=1500)
    candidate={'class_name':'mounting_brackets','position':np.array([0.,0.,5.]),'size_w':1.,'size_h':1.,'size_d':.25,'yaw':0.}
    reg.fit_to_detections(candidate,[('a',det()),('b',det())],poses,cameras,np.eye(4),rounds=0,move_centre=False)
    assert np.allclose(candidate['position'],[0.,0.,5.])
    assert 'mounting_brackets' in reg.SURFACE_ANCHORED_CLASSES

def test_login_sessions_and_role_enforcement(monkeypatch):
    monkeypatch.setenv('AUTH_DISABLED','false')
    with TestClient(app) as client:
        viewer=client.post('/api/v1/auth/login',json={'email':'viewer@aeromind.local','password':'AeroMind@123'});assert viewer.status_code==200
        vh={'Authorization':'Bearer '+viewer.json()['token']}
        assert client.get('/api/v1/auth/me',headers=vh).json()['role']=='viewer'
        assert client.get('/api/v1/sites',headers=vh).status_code==200
        assert _add_site(client,headers=vh,data={'code':'NOPE','name':'Not allowed'}).status_code==403
        admin=client.post('/api/v1/auth/login',json={'email':'admin@aeromind.local','password':'AeroMind@123'});assert admin.status_code==200
        ah={'Authorization':'Bearer '+admin.json()['token']}
        assert client.get('/api/v1/users',headers=ah).status_code==200
        made=client.post('/api/v1/users',headers=ah,json={'email':'new@example.com','name':'New Inspector','role':'inspector','password':'SafePassword1!'});assert made.status_code==201
        assert client.post('/api/v1/auth/logout',headers=vh).status_code==204
        assert client.get('/api/v1/auth/me',headers=vh).status_code==401

def test_remote_gpu_worker_runs_queued_work(monkeypatch):
    """GPU_WORKER=remote (Railway): GPU work is queued; the worker claims it over HTTPS with its token, computes it
    without database access and posts the result, which the server applies. Errors come back to the waiting request."""
    import threading
    from app import gpu, worker, tasks
    from app.database import SessionLocal
    from app.models import WorkerTask, Job, Detection
    monkeypatch.setattr(gpu, 'REMOTE', True); monkeypatch.setattr(gpu, 'TOKEN', 'tok'); monkeypatch.setattr(gpu, 'CALL_TIMEOUT', 20)
    caps = {'detector': {'status': 'ready', 'model': 'w/best.pt', 'classes': {'2': 'rru', '40': 'worker_only_class'}}, 'reconstruction': {'status': 'ready'}, 'gpu': 'Test GPU'}
    monkeypatch.setattr(worker, 'capabilities', lambda: caps)
    monkeypatch.setattr(tasks.detector, 'detect', lambda path, save, tower=None: [(None, 640, 480, [{'class_id': 0, 'class_name': 'rru', 'confidence': .9, 'x1': 1, 'y1': 2, 'x2': 30, 'y2': 40}])])
    stop = threading.Event(); monkeypatch.setattr(worker, '_stop', stop)
    with TestClient(app) as client:
        assert client.post('/api/v1/worker/claim', json={'name': 'x'}).status_code == 401  # token required
        r = client.post('/api/v1/models/999999/register-assets')  # nobody connected yet: fail fast, say why
        assert r.status_code == 503 and 'offline' in r.json()['detail']
        wc = TestClient(app, headers={'X-Worker-Token': 'tok'})
        assert wc.post('/api/v1/worker/claim', json={'name': 'test-gpu', 'info': caps}).status_code == 204  # heartbeat, nothing queued
        assert client.get('/health').json()['worker']['online'] and client.get('/api/v1/detector').json()['status'] == 'ready'
        cl = client.get('/api/v1/classes').json()  # the worker's model classes join the fixed list; listed ones keep their id
        assert {'id': 2, 'name': 'rru'} in cl and {'id': 40, 'name': 'worker_only_class'} in cl
        lanes = [threading.Thread(target=worker.lane_loop, args=(l, wc), daemon=True) for l in ('quick', 'long')]
        for t in lanes: t.start()
        try:
            r = client.post('/api/v1/models/999999/register-assets')  # the server-side error reaches the browser
            assert r.status_code == 404 and r.json()['detail'] == 'Completed 3D model not found'
            r = client.post('/api/v1/media/999999/condition-assessment', json={'class_name': 'rru', 'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10, 'image_width': 100, 'image_height': 100})
            assert r.status_code == 404
            ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'remote'}).json()
            up = client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('a.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).json()
            job = client.post(f"/api/v1/inspections/{ins['id']}/process").json()
            assert job['status'] == 'queued' and 'w/best.pt' in job['detail']
            for _ in range(100):  # the long lane picks it up, detects on the GPU side, the server stores the boxes
                if client.get(f"/api/v1/jobs/{job['id']}").json()['status'] in ('completed', 'failed'): break
                time.sleep(.1)
            done = client.get(f"/api/v1/jobs/{job['id']}").json()
            assert done['status'] == 'completed' and done['progress'] == 100, done
            with SessionLocal() as db:
                d = db.query(Detection).filter_by(job_id=job['id']).one()
                assert (d.media_id, d.class_name, d.image_width, d.model_name) == (up['id'], 'rru', 640, 'w/best.pt')
                assert db.query(WorkerTask).filter_by(kind='run_detection').order_by(WorkerTask.id.desc()).first().status == 'done'
        finally:
            stop.set()
            for t in lanes: t.join(5)

def test_web_app_fallback_and_api_isolation(tmp_path):
    from app import main
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        if (main.DIST / 'index.html').is_file():  # built frontend: client-side routes get the app, unknown API paths stay 404
            r = client.get('/twin')
            assert r.status_code == 200 and '<div id="root"' in r.text
            assert client.get('/api/v1/nope').status_code == 404
            assert client.get('/../backend/.env').status_code in (200, 404) and 'VLM' not in client.get('/..%2fbackend%2f.env').text

def test_small_parts_may_use_photo_boxes_when_consistent():
    from app.registration import candidate_is_valid
    base = {'size_w': .002, 'size_h': .002, 'size_d': .002, 'confidence': .6, 'media_count': 6, 'fit_iou': .6, 'box_method': 'estimate'}
    assert candidate_is_valid({**base, 'class_name': 'bolts'})                      # too small for the dense cloud, but lines up in 6 photos
    assert not candidate_is_valid({**base, 'class_name': 'bolts', 'fit_iou': .2})   # detections of different bolts grouped together
    assert not candidate_is_valid({**base, 'class_name': 'bolts', 'media_count': 3})
    assert not candidate_is_valid({**base, 'class_name': 'rru', 'size_w': .04, 'size_h': .04})  # big parts still need the dense fit

def test_site_management():
    with TestClient(app) as client:
        r = _add_site(client,{'code': ' twr-900 ', 'name': 'Hill Top', 'region': 'Pune', 'tower_type': 'Monopole',
                                               'height_m': 30, 'latitude': 17.384, 'longitude': 78.4673, 'operator': 'Indus', 'address': '', 'notes': ' '})
        assert r.status_code == 201, r.text
        s = r.json(); assert s['code'] == 'TWR-900' and s['address'] is None and s['notes'] is None and s['status'] == 'active'
        assert _add_site(client,{'code': 'TWR-900', 'name': 'Dup'}).status_code == 409   # IDs are unique, any case
        assert _add_site(client,{'code': 'TWR-901', 'name': 'Bad', 'latitude': 123}).status_code == 422
        r = client.patch(f"/api/v1/sites/{s['id']}", json={'name': 'Hill Top North', 'status': 'maintenance', 'height_m': 32.5})
        assert r.status_code == 200 and r.json()['name'] == 'Hill Top North' and r.json()['status'] == 'maintenance'
        assert client.patch(f"/api/v1/sites/{s['id']}", json={'status': 'gone'}).status_code == 422
        assert client.patch(f"/api/v1/sites/{s['id']}", json={'code': 'TWR-001'}).status_code == 409   # demo site's ID
        ov = {x['id']: x for x in client.get('/api/v1/sites-overview').json()}
        assert ov[s['id']]['stats']['inspections'] == 0 and 'boxes_3d' in ov[s['id']]['stats']
        ins = client.post('/api/v1/inspections', json={'site_id': s['id'], 'label': 'Survey A'}).json()
        client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('a.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')})
        ov = {x['id']: x for x in client.get('/api/v1/sites-overview').json()}
        assert ov[s['id']]['stats']['inspections'] == 1 and ov[s['id']]['stats']['photos'] == 1
        summary = client.get(f"/api/v1/sites/{s['id']}/inspections-summary").json()
        assert summary[0]['label'] == 'Survey A' and summary[0]['photos'] == 1 and summary[0]['models'] == []
        assert client.delete(f"/api/v1/sites/{s['id']}").status_code == 409   # has an inspection: archive instead
        empty = _add_site(client,{'code': 'TWR-902', 'name': 'Empty'}).json()
        assert client.delete(f"/api/v1/sites/{empty['id']}").status_code == 204 and client.get(f"/api/v1/sites/{empty['id']}").status_code == 404

def _synthetic_flight(scale_m=7.5, n=12):
    """Camera centres in arbitrary model units and the matching drone positions (lat/lon/alt) for a known scale."""
    import math, numpy as np
    rng = np.random.default_rng(3); a = .7
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])  # any rotation of the model frame
    enu = np.c_[20 * np.cos(np.linspace(0, 5, n)), 20 * np.sin(np.linspace(0, 5, n)), 30 + rng.uniform(-3, 3, n)]  # an orbit, metres
    centres = ((enu - enu.mean(0)) / scale_m) @ R.T + [1.0, -2.0, .5]
    lat0, lon0 = 53.538, -2.3027
    pos = [{'lat': lat0 + math.degrees(e[1] / 6378137.0), 'lon': lon0 + math.degrees(e[0] / (6378137.0 * math.cos(math.radians(lat0)))), 'alt': float(e[2]), 'rtk': True} for e in enu]
    return [{'name': f'photos/{i:05d}.jpg', 'center': c.tolist()} for i, c in enumerate(centres)], pos

def test_scale_from_drone_positions(tmp_path):
    from app import scale
    cams, pos = _synthetic_flight()
    s = scale.estimate(cams, {c['name']: p for c, p in zip(cams, pos)})
    assert abs(s['m_per_unit'] - 7.5) < .01 and s['method'] == 'gps_rtk' and s['residual_median_m'] < .02 and s['cameras'] == 12
    with pytest.raises(ValueError): scale.estimate(cams[:3], {c['name']: p for c, p in zip(cams, pos)})  # too few photos with GPS
    # DJI XMP (as written by the aircraft) and plain EXIF GPS
    (tmp_path / 'dji.jpg').write_bytes(b'\xff\xd8 <x drone-dji:GpsLatitude="+53.538060825" drone-dji:GpsLongitude="-2.302693401" '
                                        b'drone-dji:AbsoluteAltitude="+189.824" drone-dji:RelativeAltitude="+34.020" drone-dji:RtkFlag="50"/> \xff\xd9')
    assert scale.read_position(tmp_path / 'dji.jpg') == {'lat': 53.538060825, 'lon': -2.302693401, 'alt': 189.824, 'rtk': True}
    from PIL import Image
    ex = Image.Exif(); ex[0x8825] = {1: 'S', 2: (33.0, 52.0, 4.2), 3: 'E', 4: (151.0, 12.0, 30.0), 5: 0, 6: 41.5}
    Image.new('RGB', (8, 8)).save(tmp_path / 'exif.jpg', exif=ex)
    p = scale.read_position(tmp_path / 'exif.jpg')
    assert abs(p['lat'] + 33.86783) < 1e-4 and abs(p['lon'] - 151.20833) < 1e-4 and abs(p['alt'] - 41.5) < 1e-6 and not p['rtk']
    assert scale.read_position(tmp_path / 'missing.jpg') is None

def test_video_telemetry_on_frames(tmp_path):
    import json
    from app import scale, video_meta
    # `exiftool -j -n -ee3 -G3` record of a DJI video (djmd track): one Doc group per frame
    doc = {'SourceFile': 'DJI_0318.MP4', 'Doc1:SampleTime': 0, 'Doc1:GPSLatitude': 17.46, 'Doc1:GPSLongitude': 78.64, 'Doc1:AbsoluteAltitude': 594.0,
           'Doc1:RelativeAltitude': 28.0, 'Doc1:GimbalPitch': -27.0, 'Doc1:GimbalYaw': 170.0, 'Doc1:DroneYaw': -70.0,
           'Doc2:SampleTime': 1.0, 'Doc2:GPSLatitude': 17.47, 'Doc2:GPSLongitude': 78.66, 'Doc2:AbsoluteAltitude': 596.0,
           'Doc2:RelativeAltitude': 30.0, 'Doc2:GimbalPitch': -29.0, 'Doc2:GimbalYaw': -170.0, 'Doc2:DroneYaw': -60.0,
           'Doc3:SampleTime': 2.0, 'Doc3:GPSLatitude': 0, 'Doc3:GPSLongitude': 0}  # no GPS fix yet: left out
    s = video_meta.parse(doc)
    assert [x['t'] for x in s] == [0, 1.0] and s[0]['rel_alt'] == 28.0 and s[0]['gimbal_roll'] is None
    m = video_meta.at(s, .5)
    assert abs(m['lat'] - 17.465) < 1e-9 and m['rel_alt'] == 29.0 and abs(abs(m['gimbal_yaw']) - 180) < 1e-9  # yaw interpolates across +-180
    assert video_meta.at(s, 5) is None and video_meta.at([], 0) is None
    assert video_meta.coverage(s)['samples'] == 2 and video_meta.coverage(s)['span_m'] > 1000
    # the frame carries it as DJI photo XMP, read back like a photo's position
    from PIL import Image
    import io
    b = io.BytesIO(); Image.new('RGB', (16, 8)).save(b, 'JPEG')
    (tmp_path / 'f.jpg').write_bytes(video_meta.with_xmp(b.getvalue(), video_meta.xmp(m)))
    assert scale.read_position(tmp_path / 'f.jpg') == {'lat': 17.465, 'lon': 78.65, 'alt': 29.0, 'rtk': False} == video_meta.position(m)
    with Image.open(tmp_path / 'f.jpg') as im: assert im.size == (16, 8)  # still a valid JPEG
    # build without photos: the video frames' positions (positions.json) scale the model
    from app import tasks
    cams, pos = _synthetic_flight()
    cams = [{**c, 'name': f'DJI_0318/{i * 10:06d}.jpg'} for i, c in enumerate(cams)]
    (tmp_path / 'web').mkdir(); (tmp_path / 'web' / 'cameras.json').write_text(json.dumps(cams))
    (tmp_path / 'positions.json').write_text(json.dumps({c['name']: {**p, 'rtk': False} for c, p in zip(cams, pos)}))
    r = tasks.scale_of(tmp_path, [])
    assert abs(r['m_per_unit'] - 7.5) < .01 and r['cameras'] == 12 and r['method'] == 'gps'

def test_sharpest_frame_per_window(tmp_path):
    from app import frames
    cv2 = pytest.importorskip('cv2'); np = pytest.importorskip('numpy')
    v = tmp_path / 'clip.avi'; w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*'MJPG'), 30, (128, 96))
    sharp = np.zeros((96, 128, 3), np.uint8); sharp[::8] = 255; sharp[:, ::8] = 255  # a crisp grid
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6)
    for i in range(40): w.write(sharp if i in (5, 27) else blurred)  # one crisp frame in each window of 20
    w.release()
    out = frames.extract(v, tmp_path / 'f', stride=20, candidates=20, telemetry=[])
    assert [i for i, *_ in out] == [5, 27]
    assert [i for i, *_ in frames.extract(v, tmp_path / 'g', stride=20, candidates=1, telemetry=[])] == [0, 20]  # 1 = old fixed spacing

def test_model_scale_endpoints():
    import json, os
    from pathlib import Path
    from app import reconstruct
    from app.database import SessionLocal
    from app.models import Job, Media, Model3D
    cams, pos = _synthetic_flight(scale_m=4.0, n=8)
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'scale'}).json()
        root = Path(os.environ['UPLOAD_DIR'])
        with SessionLocal() as db:
            ids = []
            for i, p in enumerate(pos):  # photos named so their build order is the camera order
                key = f'scale_{ins["id"]}_{i}.jpg'
                (root / key).write_bytes(f'<x drone-dji:GpsLatitude="{p["lat"]}" drone-dji:GpsLongitude="{p["lon"]}" drone-dji:AbsoluteAltitude="{p["alt"]}" drone-dji:RtkFlag="50"/>'.encode())
                m = Media(inspection_id=ins['id'], filename=f'DJI_{i:04d}.JPG', storage_key=key, content_type='image/jpeg', sha256='0' * 64, size_bytes=1); db.add(m); db.flush(); ids.append(m.id)
            job = Job(inspection_id=ins['id'], kind='reconstruction', status='completed', stage='done', media_ids=ids); db.add(job); db.flush()
            model = Model3D(inspection_id=ins['id'], job_id=job.id, dense=False, status='completed', quality={'files': {}}); db.add(model); db.commit(); mid = model.id
            web = reconstruct.RECON_DIR / f'{ins["id"]}_{job.id}' / 'web'; web.mkdir(parents=True); (web / 'cameras.json').write_text(json.dumps(cams))
        assert client.get(f'/api/v1/models/{mid}/scale').json() is None
        s = client.post(f'/api/v1/models/{mid}/scale/detect').json()
        assert abs(s['m_per_unit'] - 4.0) < .01 and s['method'] == 'gps_rtk'
        assert client.get(f'/api/v1/models/{mid}/scale').json()['m_per_unit'] == s['m_per_unit']   # saved with the model
        r = client.put(f'/api/v1/models/{mid}/scale', json={'m_per_unit': 4.1, 'reference_m': 2.6, 'reference_units': .634, 'note': 'antenna'})
        assert r.status_code == 200 and r.json()['method'] == 'manual' and r.json()['m_per_unit'] == 4.1
        assert client.put(f'/api/v1/models/{mid}/scale', json={'m_per_unit': 0}).status_code == 422
        assert client.delete(f'/api/v1/models/{mid}/scale').status_code == 204 and client.get(f'/api/v1/models/{mid}/scale').json() is None
        assert client.post('/api/v1/models/999999/scale/detect').status_code == 404

def test_session_cookie_for_files_and_reads_only(monkeypatch):
    """Images and 3D files are fetched by the browser without the Authorization header: the login also sets an
    HttpOnly cookie that works for reads only, and data files are no longer public."""
    import os
    from pathlib import Path
    monkeypatch.setenv('AUTH_DISABLED', 'false')
    (Path(os.environ['UPLOAD_DIR']) / 'cookie-check.txt').write_text('private')
    with TestClient(app) as client:
        anon = TestClient(app)
        assert anon.get('/uploads/cookie-check.txt').status_code == 401        # data files need a login now
        r = client.post('/api/v1/auth/login', json={'email': 'admin@aeromind.local', 'password': 'AeroMind@123'})
        assert r.status_code == 200 and 'aeromind_session' in r.cookies and 'httponly' in r.headers['set-cookie'].lower()
        assert client.get('/uploads/cookie-check.txt').text == 'private'      # the cookie alone opens files
        assert client.get('/api/v1/sites').status_code == 200                  # and reads
        assert client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'csrf'}).status_code == 401  # but never changes
        h = {'Authorization': 'Bearer ' + r.json()['token']}
        assert client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'header'}, headers=h).status_code == 201
        assert client.post('/api/v1/auth/logout', headers=h).status_code == 204
        assert client.get('/uploads/cookie-check.txt').status_code == 401

def _write_las(path, xyz, crs=None, rgb=None):
    import laspy, numpy as np
    h = laspy.LasHeader(point_format=7 if rgb is not None else 6, version='1.4'); h.scales = [.001] * 3; h.offsets = np.floor(xyz.min(0))
    if crs is not None: h.add_crs(crs)
    las = laspy.LasData(h); las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None: las.red, las.green, las.blue = (rgb.astype('uint16') * 257).T
    las.write(path)

def test_pointcloud_reading_units_and_crop(tmp_path):
    pytest.importorskip('laspy'); np = pytest.importorskip('numpy')
    from pyproj import CRS
    from app import pointcloud as pc
    pts = np.c_[np.linspace(0, 1000, 5000), np.linspace(0, 500, 5000), np.full(5000, 100.0)] + [6_224_000, 2_001_000, 0]
    _write_las(tmp_path / 'feet.laz', pts, CRS.from_epsg(2229))  # NAD83 / California zone 5 (US survey feet)
    d = pc.read_clouds([tmp_path / 'feet.laz'], max_points=10_000)
    assert d['total'] == 5000 and 'foot' in d['units'].lower()
    ft = 1200 / 3937  # US survey foot in metres
    assert abs(np.ptp(d['points'][:, 0]) - 1000 * ft) < .01 and abs(d['points'][0, 2] - 100 * ft) < .01  # converted to metres
    x0 = 6_224_000 * ft; roi = (x0, x0 + 100, -1e12, 1e12)  # crop: first 100 m only
    assert 1500 < pc.read_clouds([tmp_path / 'feet.laz'], max_points=10_000, roi=roi)['kept'] < 1800  # 100 m of a 305 m line
    assert pc.peek_crs([tmp_path / 'feet.laz']).to_epsg() == 2229
    (tmp_path / 'a.xyz').write_text('# x y z r g b\n' + '\n'.join(f'{i} {2*i} {3} 255 0 0' for i in range(10)))
    t = pc.read_clouds([tmp_path / 'a.xyz']); assert t['kept'] == 10 and tuple(t['colors'][0]) == (255, 0, 0)
    with pytest.raises(pc.CloudError): pc.read_clouds([tmp_path / 'a.lax'])

def test_pointcloud_alignment_recovers_pose_and_height_datum():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    import math
    from app import pointcloud as pc
    rng = np.random.default_rng(5)
    # a "tower": vertical poles and platforms (surfaces the sparse points lie on), in local metres
    poles = np.vstack([np.c_[np.full(3000, x) + rng.normal(0, .02, 3000), np.full(3000, y) + rng.normal(0, .02, 3000), rng.uniform(0, 30, 3000)] for x, y in ((0, 0), (3, 0), (0, 3), (3, 3))])
    deck = np.vstack([np.c_[rng.uniform(-1, 4, 4000), rng.uniform(-1, 4, 4000), np.full(4000, z)] for z in (10, 20, 30)])
    ground = np.c_[rng.uniform(-30, 30, 20000), rng.uniform(-30, 30, 20000), rng.normal(0, .03, 20000)]
    cloud = np.vstack([poles, deck, ground])
    # the camera model's frame: arbitrary scale, rotation and offset; GPS heights 40 m above the cloud's datum
    s, a = 0.25, .8; R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    to_model = lambda X: (X @ R) / s + [5, -2, 1]
    cams = np.c_[20 * np.cos(np.linspace(0, 6, 30)), 20 * np.sin(np.linspace(0, 6, 30)), np.full(30, 25.0)]
    gps = cams + [0, 0, 40] + rng.normal(0, .02, (30, 3))
    sparse = to_model(cloud[rng.choice(len(cloud), 3000, replace=False)] + rng.normal(0, .01, (3000, 3)))
    r = pc.align(to_model(cams), gps, sparse, cloud)
    back = r['s'] * to_model(cams) @ r['R'].T + r['t']
    assert abs(r['vertical_shift_m'] + 40) < .1 and np.abs(back - cams).max() < .1 and r['inliers_pct'] > 80

def test_pointcloud_upload_and_cloud_only_model(monkeypatch):
    pytest.importorskip('laspy'); np = pytest.importorskip('numpy')
    import io, os, tempfile
    from pathlib import Path
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'scan only'}).json()
        assert client.post(f"/api/v1/inspections/{ins['id']}/pointclouds", files={'file': ('x.exe', b'MZ', 'application/octet-stream')}).status_code == 415
        assert client.post(f"/api/v1/inspections/{ins['id']}/pointcloud-model").status_code == 409  # nothing uploaded yet
        tmp = Path(tempfile.mkdtemp()) / 'tower.las'
        z = np.linspace(0, 30, 4000); _write_las(tmp, np.c_[np.cos(z) * 2, np.sin(z) * 2, z] + [500_000, 200_000, 50])
        up = client.post(f"/api/v1/inspections/{ins['id']}/pointclouds", files={'file': ('tower.las', tmp.read_bytes(), 'application/octet-stream')})
        assert up.status_code == 201 and up.json()['file_format'] == 'las' and up.json()['role'] == 'cloud'
        assert client.post(f"/api/v1/inspections/{ins['id']}/pointclouds", files={'file': ('tower.lax', b'LASX', 'application/octet-stream')}).json()['role'] == 'sidecar'
        job = client.post(f"/api/v1/inspections/{ins['id']}/pointcloud-model")
        assert job.status_code == 202, job.text
        m = client.get(f"/api/v1/inspections/{ins['id']}/models").json()[0]
        assert m['status'] == 'completed', m['quality'] and m['quality']['source'] == 'pointcloud'
        q = m['quality']; assert q['boxes_available'] is False and 'no photos' in q['boxes_note'] and q['pointcloud']['points_total'] == 4000
        assert abs(q['scale']['m_per_unit'] * 10 - 30.0) < 3  # ~10 viewer units across a ~30 m tall cloud
        assert client.get(m['urls']['web_points']).status_code == 200
        assert client.delete(f"/api/v1/pointclouds/{up.json()['id']}").status_code == 204

def test_pointcloud_e57_scans_in_global_frame(tmp_path):
    pye57 = pytest.importorskip('pye57'); np = pytest.importorskip('numpy')
    from app import pointcloud as pc
    n = 2000; rng = np.random.default_rng(4)
    with pye57.E57(str(tmp_path / 'scan.e57'), mode='w') as f:
        for shift in (0.0, 100.0):  # two scans; the second placed 100 m east by its pose
            f.write_scan_raw({'cartesianX': rng.uniform(0, 10, n), 'cartesianY': rng.uniform(0, 10, n), 'cartesianZ': rng.uniform(0, 30, n),
                              'intensity': rng.uniform(0, 1, n).astype(np.float32)}, name=f's{shift}', translation=np.array([shift, 0.0, 0.0]), rotation=np.array([1.0, 0, 0, 0]))
    d = pc.read_clouds([tmp_path / 'scan.e57'], max_points=10_000)
    assert d['total'] == 2 * n and d['colors'].shape == (2 * n, 3)
    x = d['points'][:, 0]; assert x.min() >= -.01 and 99 < x.max() <= 110.01  # both scans, poses applied

class _FakeS3:
    """Just enough of boto3's S3 client for app/storage.py."""
    def __init__(self): self.o = {}
    def _miss(self):
        from botocore.exceptions import ClientError
        return ClientError({'Error': {'Code': '404'}}, 'op')
    def head_object(self, Bucket, Key):
        if Key not in self.o: raise self._miss()
        return {'ContentLength': len(self.o[Key])}
    def upload_file(self, f, Bucket, Key): self.o[Key] = open(f, 'rb').read()
    def download_file(self, Bucket, Key, f):
        if Key not in self.o: raise self._miss()
        open(f, 'wb').write(self.o[Key])
    def copy(self, src, Bucket, Key): self.o[Key] = self.o[src['Key']]
    def delete_object(self, Bucket, Key): self.o.pop(Key, None)
    def get_object(self, Bucket, Key, Range=None):
        import io
        if Key not in self.o: raise self._miss()
        data = self.o[Key]; extra = {}
        if Range:
            a, b = Range[6:].split('-'); a, b = int(a), int(b or len(data) - 1); extra = {'ContentRange': f'bytes {a}-{b}/{len(data)}'}; data = data[a:b + 1]
        class Body(io.BytesIO):
            def iter_chunks(self, n): yield self.read()
        return {'Body': Body(data), 'ContentLength': len(data), **extra}
    def create_multipart_upload(self, Bucket, Key): self.mp = getattr(self, 'mp', {}); self.mp['u1'] = {}; return {'UploadId': 'u1'}
    def upload_part(self, Bucket, Key, UploadId, PartNumber, Body): self.mp[UploadId][PartNumber] = Body; return {'ETag': f'"e{PartNumber}"'}
    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        assert [x['ETag'] for x in MultipartUpload['Parts']] == [f'"e{n}"' for n in sorted(self.mp[UploadId])]
        self.o[Key] = b''.join(v for _, v in sorted(self.mp.pop(UploadId).items()))
    def abort_multipart_upload(self, Bucket, Key, UploadId): self.mp.pop(UploadId, None)
    def get_paginator(self, name):
        o = self.o
        class P:
            def paginate(self, Bucket, Prefix): yield {'Contents': [{'Key': k, 'Size': len(v)} for k, v in o.items() if k.startswith(Prefix)]}
        return P()

def test_storage_namespace_bucket_mode_stream_and_trim(monkeypatch, tmp_path):
    import os, time
    from app import storage
    fake = _FakeS3(); root = tmp_path / 'uploads'; root.mkdir()
    monkeypatch.setattr(storage, '_client', fake); monkeypatch.setattr(storage, 'BUCKET', 'b'); monkeypatch.setattr(storage, 'ACCESS_KEY', 'k'); monkeypatch.setattr(storage, 'SECRET_KEY', 's')
    monkeypatch.setattr(storage, '_roots', {'uploads': root.resolve()}); monkeypatch.setattr(storage, 'PREFIX', 'dev/'); monkeypatch.setattr(storage, 'MODE', 'bucket')
    fake.o['uploads/shared.jpg'] = b'production'                          # written by production
    assert storage.fetch(root / 'shared.jpg').read_bytes() == b'production'  # readable from the namespaced copy
    (root / 'new.jpg').write_bytes(b'0123456789'); storage.push(root / 'new.jpg')
    assert 'dev/uploads/new.jpg' in fake.o and 'uploads/new.jpg' not in fake.o  # own writes stay in the namespace
    storage.release(root / 'new.jpg'); assert not (root / 'new.jpg').exists()      # bucket mode: no local copy kept
    body, status, headers = storage.stream(root / 'new.jpg', 'bytes=2-5')
    assert status == 206 and b''.join(body) == b'2345' and headers['Content-Range'] == 'bytes 2-5/10'
    assert storage.stream(root / 'missing.jpg') is None
    storage.delete(root / 'shared.jpg'); assert 'uploads/shared.jpg' in fake.o     # a namespaced copy never deletes production keys
    assert storage.copy(root / 'shared.jpg', root / 'sites' / 'moved.jpg') and fake.o['dev/uploads/sites/moved.jpg'] == b'production'
    # trim: least recently used first, never recent files or folders in use, never the only copy
    old = time.time() - 3 * 3600
    for name in ('a.bin', 'b.bin'):
        p = root / name; p.write_bytes(b'x' * 1000); storage.push(p); os.utime(p, (old, old))
    busy = root / 'build'; busy.mkdir(); (busy / 'big.bin').write_bytes(b'x' * 5000); os.utime(busy / 'big.bin', (old, old))
    (root / 'local-only.bin').write_bytes(b'y' * 1000); os.utime(root / 'local-only.bin', (old, old))
    with storage.in_use(busy):
        freed = storage.trim_cache(max_bytes=1500)  # in-use folders do not count
    assert (busy / 'big.bin').exists() and freed >= 1000
    assert fake.o.get('dev/uploads/local-only.bin') == b'y' * 1000 or (root / 'local-only.bin').exists()  # pushed before removal

def test_cancel_upload_deletes_unprocessed_media_only():
    import os
    from pathlib import Path
    from app.database import SessionLocal
    from app.models import Detection
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'cancel'}).json()
        up = client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('a.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).json()
        path = Path(os.environ['UPLOAD_DIR']) / up['storage_key']; assert path.is_file()
        assert client.delete(f"/api/v1/media/{up['id']}").status_code == 204 and not path.exists()
        assert client.get(f"/api/v1/inspections/{ins['id']}/media").json() == []
        assert client.delete(f"/api/v1/media/{up['id']}").status_code == 404
        done = client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('b.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).json()
        from app.models import Job
        with SessionLocal() as db:
            j = Job(inspection_id=ins['id'], kind='detection', status='completed', stage='detection'); db.add(j); db.flush()
            db.add(Detection(job_id=j.id, inspection_id=ins['id'], media_id=done['id'], frame_index=0, class_id=0, class_name='rru', confidence=.9,
                             x1=0, y1=0, x2=1, y2=1, image_width=2, image_height=2, model_name='t')); db.commit()
        r = client.delete(f"/api/v1/media/{done['id']}"); assert r.status_code == 409 and 'detections' in r.json()['detail']  # processed: kept

def test_no_database_work_on_the_event_loop(monkeypatch):
    """Waiting for a pooled connection on the event loop hangs the whole server once the pool is used up."""
    import asyncio
    from sqlalchemy import event
    from app import auth
    from app.database import SessionLocal, engine
    from app.models import User
    on_loop = []
    def check(conn, cursor, statement, *a):
        try: asyncio.get_running_loop()
        except RuntimeError: return
        on_loop.append(statement[:80])
    with TestClient(app) as client:
        with SessionLocal() as db:
            if not db.query(User).filter_by(email='loop@test.local').first():
                db.add(User(email='loop@test.local', name='Loop', role='admin', password_hash=auth.hash_password('loop-test-1'), active=True)); db.commit()
        monkeypatch.setenv('AUTH_DISABLED', 'false')
        event.listen(engine, 'before_cursor_execute', check)
        try:
            assert client.get('/api/v1/sites').status_code == 401
            tok = client.post('/api/v1/auth/login', json={'email': 'loop@test.local', 'password': 'loop-test-1'}).json()['token']
            client.headers['Authorization'] = f'Bearer {tok}'
            ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'loop'}).json()['id']
            assert client.post(f'/api/v1/inspections/{ins}/media', files={'file': ('a.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).status_code == 201
            assert client.post('/api/v1/inspections/999999/media', files={'file': ('a.jpg', b'x', 'image/jpeg')}).status_code == 404
            assert client.post(f'/api/v1/inspections/{ins}/pointclouds', files={'file': ('a.xyz', b'0 0 0\n', 'text/plain')}).status_code == 201
            up = client.post(f'/api/v1/inspections/{ins}/chunked-uploads', json={'kind': 'media', 'filename': 'b.jpg', 'size': 4, 'content_type': 'image/jpeg'}).json()
            assert client.put(f"/api/v1/chunked-uploads/{up['upload_id']}/parts/1", content=b'\xff\xd8\xff\xd9').status_code == 200
            assert client.post(f"/api/v1/chunked-uploads/{up['upload_id']}/complete").status_code == 201
        finally: event.remove(engine, 'before_cursor_execute', check)
    assert not on_loop, on_loop

def test_chunked_upload_local_and_bucket(monkeypatch):
    """Large files arrive in parts (each request far below the proxy's 300 s limit); parts may come in any order."""
    from app import main, storage
    from app.tasks import ROOT
    monkeypatch.setattr(main, 'UPLOAD_PART', 4)
    data = b'0123456789'  # 3 parts: 4 + 4 + 2 bytes
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'chunked'}).json()
        start = lambda **k: client.post(f"/api/v1/inspections/{ins['id']}/chunked-uploads", json={'kind': 'pointcloud', 'filename': 'scan.laz', 'size': len(data), **k})
        assert start(filename='x.exe').status_code == 415 and start(kind='media', content_type='text/html').status_code == 415
        s = start().json(); assert s['parts'] == 3 and s['part_size'] == 4
        put = lambda uid, n, b: client.put(f'/api/v1/chunked-uploads/{uid}/parts/{n}', content=b)
        assert put(s['upload_id'], 1, b'012').status_code == 400               # wrong part length
        assert put(s['upload_id'], 3, b'89').status_code == 200 and put(s['upload_id'], 1, b'0123').status_code == 200
        assert client.post(f"/api/v1/chunked-uploads/{s['upload_id']}/complete").status_code == 409  # part 2 missing
        assert put(s['upload_id'], 2, b'4567').status_code == 200
        x = client.post(f"/api/v1/chunked-uploads/{s['upload_id']}/complete").json()
        assert x['role'] == 'cloud' and x['size_bytes'] == 10 and (ROOT / x['storage_key']).read_bytes() == data
        assert client.post(f"/api/v1/chunked-uploads/{s['upload_id']}/complete").status_code == 404  # session is gone
        # cancel removes the partial file
        c = start().json(); put(c['upload_id'], 1, b'0123'); key = main._chunked_get(c['upload_id']).key
        assert client.delete(f"/api/v1/chunked-uploads/{c['upload_id']}").status_code == 204 and not (ROOT / key).exists()
        # with a bucket: S3 multipart upload, a video becomes a Media row
        fake = _FakeS3()
        monkeypatch.setattr(storage, '_client', fake); monkeypatch.setattr(storage, 'BUCKET', 'b'); monkeypatch.setattr(storage, 'ACCESS_KEY', 'k'); monkeypatch.setattr(storage, 'SECRET_KEY', 's')
        monkeypatch.setattr(storage, '_roots', {'uploads': ROOT.resolve()}); monkeypatch.setattr(storage, 'PREFIX', '')
        v = start(kind='media', filename='flight.mp4', content_type='video/mp4').json()
        for n, b in ((2, b'4567'), (1, b'0123'), (3, b'89')): assert put(v['upload_id'], n, b).status_code == 200
        m = client.post(f"/api/v1/chunked-uploads/{v['upload_id']}/complete").json()
        assert m['content_type'] == 'video/mp4' and fake.o['uploads/' + m['storage_key']] == data

def test_workspace_is_the_six_lists_in_one_answer():
    from sqlalchemy import event
    from app.database import engine
    with TestClient(app) as client:
        for label in ('first', 'second', 'third'):
            i = client.post('/api/v1/inspections', json={'site_id': 2, 'label': label}).json()['id']
            for name in ('Z.jpg', 'b.jpg', 'A.jpg'): client.post(f'/api/v1/inspections/{i}/media', files={'file': (name, b'\xff\xd8\xff\xd9', 'image/jpeg')})
        w = client.get('/api/v1/workspace').json()
        for k, path in (('sites', 'sites'), ('inspections', 'inspections'), ('assets', 'assets'), ('defects', 'defects'), ('jobs', 'jobs'), ('stats', 'dashboard')):
            assert w[k] == client.get(f'/api/v1/{path}').json(), k
        n = []; count = lambda *a: n.append(1); event.listen(engine, 'before_cursor_execute', count)
        try: o = client.get('/api/v1/overview').json(); first = len(n)
        finally: event.remove(engine, 'before_cursor_execute', count)
        site = next(s for s in o['sites'] if s['id'] == 2); media = client.get(f'/api/v1/inspections/{i}/media').json()
        assert site['last_inspection']['id'] == i and site['cover_media_id'] == next(m['id'] for m in media if m['filename'] == 'A.jpg')
        assert o['latest']['id'] == i and first < 40  # not one query per inspection

def test_who_created_uploaded_and_approved(monkeypatch):
    from app.database import SessionLocal
    from app.models import Defect, ImageReview, Model3D, RegistrationCandidate, ReviewEvent
    monkeypatch.setenv('AUTH_DISABLED', 'false')
    with TestClient(app) as c:
        def login(role):
            token = c.post('/api/v1/auth/login', json={'email': f'{role}@aeromind.local', 'password': 'AeroMind@123'}).json()['token']; c.cookies.clear()
            h = {'Authorization': 'Bearer ' + token}; return h, c.get('/api/v1/auth/me', headers=h).json()['name']
        (boss, boss_name), (insp, insp_name) = login('admin'), login('inspector'); assert boss_name != insp_name
        # a name sent by the browser is ignored: only the signed-in account counts
        i = c.post('/api/v1/inspections', headers=boss, json={'site_id': 3, 'label': 'Named', 'inspected_by': '  Field Pilot ', 'created_by': 'Someone Else'}).json()
        assert (i['created_by'], i['inspected_by'], i['qc']['status']) == (boss_name, 'Field Pilot', 'not_started')
        ms = [c.post(f"/api/v1/inspections/{i['id']}/media", headers=insp, files={'file': (f'{n}.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).json() for n in 'ab']
        assert ms[0]['uploaded_by'] == insp_name and ms[0]['uploaded_at']
        body = {'workflow': 'manual_qc', 'image_width': 100, 'image_height': 100, 'boxes': []}
        row = lambda: next(x for x in c.get('/api/v1/workspace', headers=boss).json()['inspections'] if x['id'] == i['id'])
        approve = lambda m, who: c.put(f"/api/v1/media/{m['id']}/annotations", headers=who, json=body).json()
        assert approve(ms[0], insp)['review']['reviewed_by'] == insp_name
        assert row()['qc']['status'] == 'in_progress' and row()['uploads'] == [{'name': insp_name, 'files': 2}]
        approve(ms[1], insp); assert row()['qc']['status'] == 'done' and row()['qc']['reviewers'][0]['images'] == 2
        again = approve(ms[0], boss)  # the first approval stays in the history
        assert again['review']['reviewed_by'] == boss_name and [e['user_name'] for e in again['history']] == [boss_name, insp_name]
        assert {r['name'] for r in row()['qc']['reviewers']} == {boss_name, insp_name}
        # an approval from before names were recorded shows up as unknown, not as the next person's
        with SessionLocal() as db:
            db.query(ReviewEvent).filter_by(kind='photo', target_id=ms[1]['id']).delete()
            db.query(ImageReview).filter_by(media_id=ms[1]['id']).update({'reviewed_by': None, 'reviewed_by_id': None}); db.commit()
        assert [e['user_name'] for e in approve(ms[1], boss)['history']] == [boss_name, None]
        # an unprocessed video keeps QC open
        c.post(f"/api/v1/inspections/{i['id']}/media", headers=insp, files={'file': ('v.mp4', b'\0' * 32, 'video/mp4')})
        assert row()['qc']['status'] == 'in_progress' and row()['qc']['videos_waiting'] == 1
        assert c.patch(f"/api/v1/inspections/{i['id']}", headers=insp, json={'inspected_by': 'New Pilot'}).json()['inspected_by'] == 'New Pilot'
        assert c.patch(f"/api/v1/inspections/{i['id']}", headers=login('viewer')[0], json={'inspected_by': 'x'}).status_code == 403
        with SessionLocal() as db:
            d = db.query(Defect).first().id; m3 = Model3D(inspection_id=i['id'], status='completed'); db.add(m3); db.flush()
            boxes = [RegistrationCandidate(model_id=m3.id, inspection_id=i['id'], site_id=3, class_name='rru', x=n, y=0, z=0, confidence=.5, evidence_count=1, media_count=1, point_count=1, spread=0) for n in range(2)]
            db.add_all(boxes); db.commit(); mid, ids = m3.id, [b.id for b in boxes]
        assert c.post(f'/api/v1/defects/{d}/review', headers=insp, json={'status': 'approved'}).json()['reviewed_by'] == insp_name
        assert {b['reviewed_by'] for b in c.post(f'/api/v1/models/{mid}/registrations/review', headers=insp, json={'candidate_ids': ids, 'status': 'approved'}).json()['candidates']} == {insp_name}
        assert c.patch(f'/api/v1/registrations/{ids[0]}', headers=boss, json={'status': 'rejected'}).json()['reviewed_by'] == boss_name
        with SessionLocal() as db: assert [e.user_name for e in db.query(ReviewEvent).filter_by(kind='box3d', target_id=ids[0]).order_by(ReviewEvent.id)] == [insp_name, boss_name]
        # deleting a photo takes its history along: its id can be used again
        assert c.post(f"/api/v1/inspections/{i['id']}/media/delete", headers=boss, json={'media_ids': [ms[0]['id']]}).status_code == 200
        with SessionLocal() as db: assert not db.query(ReviewEvent).filter_by(kind='photo', target_id=ms[0]['id']).count()

def test_activity_shows_changes_deletions_and_runs(monkeypatch):
    monkeypatch.setenv('AUTH_DISABLED', 'false')
    with TestClient(app) as c:
        def login(role):
            token = c.post('/api/v1/auth/login', json={'email': f'{role}@aeromind.local', 'password': 'AeroMind@123'}).json()['token']; c.cookies.clear()
            h = {'Authorization': 'Bearer ' + token}; return h, c.get('/api/v1/auth/me', headers=h).json()
        (boss, B), (insp, I) = login('admin'), login('inspector')
        feed = lambda **p: c.get('/api/v1/activity', headers=boss, params=p).json()['events']
        s = _add_site(c,headers=boss,data={'code': 'ACT-1', 'name': 'Activity', 'height_m': 40}).json(); assert s['created_by'] == B['name']
        c.patch(f"/api/v1/sites/{s['id']}", headers=boss, json={'height_m': 40, 'name': 'Activity'})  # saved without a change: nothing to report
        x = c.patch(f"/api/v1/sites/{s['id']}", headers=boss, json={'height_m': 45.5}).json(); assert x['updated_by'] == B['name'] and x['updated_at']
        c.patch(f"/api/v1/sites/{s['id']}", headers=boss, json={'status': 'archived'}); c.patch(f"/api/v1/sites/{s['id']}", headers=boss, json={'status': 'active'})
        h = c.get(f"/api/v1/sites/{s['id']}/history", headers=login('viewer')[0]).json()
        assert [e['action'] for e in h] == ['restored', 'archived', 'changed', 'created'] and h[2]['changes'] == ['Height (m): 40 → 45.5']
        # what a second approval changed, and whose work it was
        i = c.post('/api/v1/inspections', headers=boss, json={'site_id': s['id'], 'label': 'Changes'}).json()['id']
        m = c.post(f'/api/v1/inspections/{i}/media', headers=insp, files={'file': ('p.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).json()['id']
        box = lambda n, x, **k: {'class_name': n, 'x1': x, 'y1': 10, 'x2': x + 50, 'y2': 60, **k}
        approve = lambda who, *boxes: c.put(f'/api/v1/media/{m}/annotations', headers=who, json={'workflow': 'manual_qc', 'image_width': 900, 'image_height': 900, 'boxes': list(boxes)}).json()['history'][0]
        first = approve(insp, box('sector_antenna', 0, condition_grade='Good'), box('remote_radio_unit', 100), box('bolts', 200)); assert first['changes'] is None and first['after_user'] is None
        e = approve(boss, box('sector_antenna', 0, condition_grade='Poor'), box('remote_radio_unit', 110), box('bolts', 400), box('bolts', 500))
        assert e['after_user'] == I['name'] and e['changes'] == ['2 boxes added: bolts ×2', '1 box removed: bolts', '1 box moved or resized: remote radio unit', 'Condition: Good → Poor']
        again = approve(boss, box('sector_antenna', 0, condition_grade='Poor'), box('remote_radio_unit', 110), box('bolts', 400), box('bolts', 500))
        assert again['after_user'] is None and again['changes'] == ['No changes to the boxes']
        c.post(f'/api/v1/inspections/{i}/process', headers=insp)
        assert c.get('/api/v1/jobs', headers=boss).json()[0]['started_by'] == I['name']
        # the deletion and the deleted photo's approvals stay in the feed
        c.post(f'/api/v1/inspections/{i}/media/delete', headers=boss, json={'media_ids': [m]})
        f = feed(site_id=s['id']); assert (f[0]['kind'], f[0]['action'], f[0]['changes']) == ('files', 'deleted', ['p.jpg']) and '1 photo approvals, 4 approved boxes' in f[0]['detail']
        assert sum(e['kind'] == 'photo' and e['label'] == 'p.jpg' and e['target_id'] == -m for e in f) == 3 and f[0]['site_code'] == 'ACT-1' and f[0]['inspection_label'] == 'Changes'
        assert {e['user_id'] for e in feed(user_id=I['id'])} == {I['id']} and {e['kind'] for e in feed(kinds='tower,run')} <= {'tower', 'run'}
        assert feed(before_id=f[0]['id'])[0]['id'] < f[0]['id'] and not feed(since='2100-01-01T00:00:00Z') and feed(until='2100-01-01T00:00:00Z')
        assert c.get('/api/v1/activity', headers=insp).status_code == 403 and c.get('/api/v1/activity', headers=login('manager')[0]).status_code == 200
        gone = _add_site(c,headers=boss,data={'code': 'ACT-2', 'name': 'Short lived'}).json()['id']; c.delete(f'/api/v1/sites/{gone}', headers=boss)
        assert (feed()[0]['action'], feed()[0]['label']) == ('deleted', 'ACT-2 · Short lived')

def test_training_tells_an_outdated_worker_from_an_offline_one(monkeypatch):
    from app import gpu, main
    monkeypatch.setattr(gpu, 'REMOTE', True); state = {}
    monkeypatch.setattr(gpu, 'worker', lambda: state.get('w'))
    status = lambda: main.training_info()['status']
    assert status() == 'worker_offline'
    state['w'] = {'online': True, 'info': {'detector': {'status': 'ready'}}}; assert status() == 'worker_outdated'
    state['w']['online'] = False; assert status() == 'worker_offline'
    state['w'] = {'online': True, 'info': {'training': {'status': 'ready'}}}; assert status() == 'ready'

def test_web_app_files_are_cached_by_name(tmp_path):
    """Hashed files are cached for good; the page itself never; a file of an earlier deployment is a 404, not index.html."""
    import os, subprocess, sys
    (tmp_path / 'assets').mkdir(); (tmp_path / 'index.html').write_text('<html>'); (tmp_path / 'assets' / 'a-1.js').write_text('1'); (tmp_path / 'logo.txt').write_text('x')
    code = ("from fastapi.testclient import TestClient; from app.main import app; c = TestClient(app)\n"
            "for p in ('/', '/twin', '/assets/a-1.js', '/assets/old-0.js', '/logo.txt'):\n r = c.get(p); print(r.status_code, r.headers.get('cache-control', '-').replace(' ', ''))")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=Path(__file__).parent, env={**os.environ, 'FRONTEND_DIST': str(tmp_path)})
    assert out.stdout.split('\n')[:5] == ['200 no-cache', '200 no-cache', '200 public,max-age=31536000,immutable', '404 no-store', '200 -'], out.stdout + out.stderr

def test_server_processes_share_state():
    """Nothing a later request needs may live in one process: a second process sees the upload and signs the same links."""
    import subprocess, sys
    from app import main, procs
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'procs'}).json()['id']
        up = client.post(f'/api/v1/inspections/{ins}/chunked-uploads', json={'kind': 'pointcloud', 'filename': 's.xyz', 'size': 4}).json()['upload_id']
        assert procs.leader()
        code = f"from app import main, procs; print(main._chunked_get({up!r}).name, main._copc_sig(1, 2), procs.leader())"
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=Path(__file__).parent)
        assert out.stdout.split() == ['s.xyz', main._copc_sig(1, 2), 'False'], out.stdout + out.stderr
        assert client.put(f'/api/v1/chunked-uploads/{up}/parts/1', content=b'abcd').status_code == 200
        assert client.put(f'/api/v1/chunked-uploads/{up}/parts/1', content=b'abcd').status_code == 200  # a retried part
        assert client.post(f'/api/v1/chunked-uploads/{up}/complete').status_code == 201
        assert client.put(f'/api/v1/chunked-uploads/{up}/parts/1', content=b'abcd').status_code == 404

def test_file_sizes_over_2_gb_fit():
    from sqlalchemy import BigInteger
    from app.models import Media, PointCloudFile
    assert isinstance(Media.__table__.c.size_bytes.type, BigInteger) and isinstance(PointCloudFile.__table__.c.size_bytes.type, BigInteger)
    from sqlalchemy.dialects import postgresql
    assert PointCloudFile.__table__.c.size_bytes.type.compile(dialect=postgresql.dialect()) == 'BIGINT'

def test_cancel_queued_job_only(monkeypatch):
    """A second click queues a duplicate job: it can be cancelled while it waits; a job the worker already took cannot."""
    from app import gpu
    from app.database import SessionLocal
    from app.models import WorkerTask, Job, Model3D
    monkeypatch.setattr(gpu, 'REMOTE', True)
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'twice'}).json()
        with SessionLocal() as db:
            jobs = [Job(inspection_id=ins['id'], status='queued', stage='reconstruction', progress=0, detail='Queued') for _ in range(2)]
            db.add_all(jobs); db.flush()
            for j in jobs: db.add(Model3D(inspection_id=ins['id'], job_id=j.id, status='queued'))
            tasks = [WorkerTask(kind='run_pointcloud_model', lane='long', payload={'job_id': j.id, 'model_id': 0}) for j in jobs]
            db.add_all(tasks); db.flush(); tasks[0].status = 'running'; jobs[0].status = 'running'; db.commit()
            ids, tids = [j.id for j in jobs], [t.id for t in tasks]
        assert client.post(f'/api/v1/jobs/{ids[0]}/cancel').status_code == 409          # running on the GPU
        r = client.post(f'/api/v1/jobs/{ids[1]}/cancel'); assert r.status_code == 200 and r.json()['status'] == 'cancelled'
        assert client.post(f'/api/v1/jobs/{ids[1]}/cancel').status_code == 409          # nothing left to cancel
        assert client.post('/api/v1/jobs/999999/cancel').status_code == 404
        with SessionLocal() as db:
            assert db.get(WorkerTask, tids[1]).status == 'failed' and db.get(WorkerTask, tids[0]).status == 'running'
            assert db.query(Model3D).filter_by(job_id=ids[1]).one().status == 'cancelled'

def test_build_photos_spread_over_the_whole_flight(monkeypatch):
    """A long flight is not cut to its first RECON_MAX_IMAGES photos: the build takes them evenly from start to end."""
    from types import SimpleNamespace
    from app import main, reconstruct
    monkeypatch.setattr(reconstruct, 'MAX_IMAGES', 5)
    photos = [SimpleNamespace(id=i, filename=f'DJI_{i:04d}.JPG') for i in range(100, 0, -1)]  # any upload order
    assert [m.id for m in main._flight_photos(photos)] == [1, 26, 51, 75, 100]
    assert [m.id for m in main._flight_photos(photos[-3:])] == [1, 2, 3]  # few photos: all, in flight order

def _dji_head(lat, lon, alt, rel, yaw, pitch, roll=0.0, w=4000, h=3000, f=3000.0):
    """First bytes of a DJI photo: XMP (RTK position, gimbal angles, lens calibration) and the JPEG frame header."""
    xmp = (f'<x:xmpmeta><rdf:Description drone-dji:GpsLatitude="{lat}" drone-dji:GpsLongitude="{lon}" drone-dji:AbsoluteAltitude="{alt}" '
           f'drone-dji:RelativeAltitude="{rel}" drone-dji:RtkFlag="50" drone-dji:GimbalYawDegree="{yaw}" drone-dji:GimbalPitchDegree="{pitch}" '
           f'drone-dji:GimbalRollDegree="{roll}" drone-dji:DewarpData="2022-01-01;{f},{f},0,0,0,0,0,0,0"/></x:xmpmeta>').encode()
    app1 = b'http://ns.adobe.com/xap/1.0/\x00' + xmp
    sof = bytes([8]) + h.to_bytes(2, 'big') + w.to_bytes(2, 'big') + bytes([3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1])
    return b'\xff\xd8\xff\xe1' + (len(app1) + 2).to_bytes(2, 'big') + app1 + b'\xff\xc0' + (len(sof) + 2).to_bytes(2, 'big') + sof

def test_photo_pose_from_drone_metadata():
    """A camera's metadata pose: the point it aims at projects to the image centre, a point to its right right of it."""
    np = pytest.importorskip('numpy'); pytest.importorskip('pyproj')
    from pyproj import CRS
    from app import photo_pose as pp
    m = pp.read(_dji_head(53.5, -3.0, 150.0, 30.0, yaw=90.0, pitch=-30.0))  # facing east, 30 degrees down, on UTM 30N's central meridian
    assert (m['w'], m['h'], m['fx'], m['cx'], m['rtk']) == (4000, 3000, 3000.0, 2000.0, True)
    cams, info = pp.poses([m], CRS.from_epsg(32630), np.zeros(3)); c = cams[0]
    d = np.array([np.cos(np.radians(30)), 0, -np.sin(np.radians(30))])  # east and down
    uv, z = pp.project(c, np.array([c['C'] + 20 * d, c['C'] + 20 * d + [0, -1, 0], c['C'] + 20 * d + [0, 0, 1]]))
    assert np.allclose(uv[0], [2000, 1500], atol=1) and z[0] > 0
    assert uv[1][0] > 2000 + 100   # one metre south = to the camera's right
    assert uv[2][1] < 1500 - 100   # one metre up = higher in the image
    assert pp.read(b'\xff\xd8 no metadata') is None
    T = pp.target([{'C': np.array([10.0, 0, 5]), 'R': np.vstack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])},
                   {'C': np.array([0.0, 10, 5]), 'R': np.vstack([[1, 0, 0], [0, 0, -1], [0, -1, 0]])}])
    assert np.allclose(T[:2], [0, 0], atol=1e-6)  # two cameras looking at the origin from the east and the north

def test_las_header_crs_resolves_to_epsg_for_the_national_grids():
    """LAS WKT1 'OSGB36 / BNG + ODN height' with a geoid EXTENSION is not matched by PROJ on its own (it then used a
    ballpark transformation: 49 m off in height); it must resolve to EPSG:27700+5701 = 7405."""
    pytest.importorskip('pyproj')
    from pyproj import CRS
    from app import photo_pose as pp
    wkt = ('COMPD_CS["OSGB36 / British National Grid + ODN height",PROJCS["OSGB36 / British National Grid",GEOGCS["OSGB36",DATUM["Ordnance_Survey_of_Great_Britain_1936",'
           'SPHEROID["Airy 1830",6377563.396,299.3249646,AUTHORITY["EPSG","7001"]],AUTHORITY["EPSG","6277"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
           'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4277"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",49],'
           'PARAMETER["central_meridian",-2],PARAMETER["scale_factor",0.9996012717],PARAMETER["false_easting",400000],PARAMETER["false_northing",-100000],'
           'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","27700"]],VERT_CS["ODN height",'
           'VERT_DATUM["Ordnance Datum Newlyn",2005,EXTENSION["PROJ4_GRIDS","uk_os_OSGM15_GB.tif"],AUTHORITY["EPSG","5101"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
           'AXIS["Gravity-related height",UP],AUTHORITY["EPSG","5701"]]]')
    assert pp.authority_crs(CRS.from_wkt(wkt)).to_epsg() == 7405
    assert pp.has_vertical(CRS.from_wkt(wkt)) and not pp.has_vertical(CRS.from_epsg(32630))

def test_pointcloud_model_uses_photo_metadata_not_colmap(monkeypatch, tmp_path):
    """Photos + LAS: cameras from metadata only (COLMAP is never called, no photo is downloaded); the model gets a
    camera model for the 3D-box step, and heights in a CRS without a vertical datum are fixed from the take-off height."""
    np = pytest.importorskip('numpy'); pytest.importorskip('laspy'); pytest.importorskip('scipy')
    from pyproj import CRS, Transformer
    from app import tasks, reconstruct, photo_pose as pp
    monkeypatch.setattr(reconstruct, 'RECON_DIR', tmp_path / 'recon')
    monkeypatch.setattr(reconstruct, 'colmap', lambda *a, **k: (_ for _ in ()).throw(AssertionError('COLMAP must not run')))
    crs = CRS.from_epsg(32630); lat0, lon0 = 53.5, -3.0
    E0, N0 = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(lon0, lat0)
    rng = np.random.default_rng(1); ground = np.c_[rng.uniform(-40, 40, (20000, 2)), np.zeros(20000)]
    a = rng.uniform(0, 2 * np.pi, 30000); tower = np.c_[1.5 * np.cos(a), 1.5 * np.sin(a), rng.uniform(0, 30, 30000)]
    root = tasks.ROOT / 'test_meta_pose'; (root / 'photos').mkdir(parents=True, exist_ok=True)
    try:
        _write_las(root / 'site.las', np.r_[ground, tower] + [E0, N0, 0], crs=crs)
        to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True); keys = []
        for i, ang in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False)):  # an orbit at 20 m, 20 m up, looking at the tower
            x, y = E0 + 20 * np.cos(ang), N0 + 20 * np.sin(ang); lon, lat = to_ll.transform(x, y)
            yaw = np.degrees(np.arctan2(-np.cos(ang), -np.sin(ang)))  # towards the tower (bearing from north)
            p = root / 'photos' / f'DJI_{i:04d}.JPG'; p.write_bytes(_dji_head(lat, lon, 520.0, 20.0, yaw, -20.0)); keys.append(p.relative_to(tasks.ROOT).as_posix())
        r = tasks.pointcloud_model({'work': 'meta_test', 'clouds': [(root / 'site.las').relative_to(tasks.ROOT).as_posix()], 'photos': keys}, lambda *a: None)
        cams = r['pointcloud']['cameras']
        assert r['boxes_available'] and r['camera_source'] == 'metadata' and r['registered_images'] == 12, r
        assert abs(cams['height_corrected_m'] + 500) < 2  # 520 m ellipsoidal take-off height vs ground at 0: corrected by -500
        assert cams['on_cloud_pct'] >= 90, cams
        model = reconstruct.RECON_DIR / 'meta_test' / 'sparse' / '0'
        assert (model / 'images.txt').is_file() and (model / 'cameras.txt').read_text().split()[1] == 'OPENCV'
        assert len(__import__('json').loads((reconstruct.RECON_DIR / 'meta_test' / 'web' / 'cameras.json').read_text())) == 12
    finally:
        import shutil; shutil.rmtree(root, ignore_errors=True)

def test_pointcloud_model_places_video_frames(monkeypatch, tmp_path):
    """Photos + video frames + LAS: the frames are placed from their telemetry XMP (height from above take-off, as plain
    GPS heights are metres off), get a camera model of their own, and a video filmed elsewhere is left out. (These
    photos are metadata only, so the video lens cannot be matched against them: it stays the assumed one.)"""
    np = pytest.importorskip('numpy'); pytest.importorskip('laspy'); pytest.importorskip('scipy'); cv2 = pytest.importorskip('cv2')
    import json
    from pyproj import CRS, Transformer
    from app import tasks, reconstruct, photo_pose as pp, video_meta
    monkeypatch.setattr(reconstruct, 'RECON_DIR', tmp_path / 'recon')
    crs = CRS.from_epsg(32630); lat0, lon0 = 53.5, -3.0
    E0, N0 = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(lon0, lat0)
    rng = np.random.default_rng(1); ground = np.c_[rng.uniform(-40, 40, (20000, 2)), np.zeros(20000)]
    a = rng.uniform(0, 2 * np.pi, 30000); tower = np.c_[1.5 * np.cos(a), 1.5 * np.sin(a), rng.uniform(0, 30, 30000)]
    root = tasks.ROOT / 'test_video_pose'; (root / 'photos').mkdir(parents=True, exist_ok=True); (root / 'frames').mkdir(exist_ok=True)
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    def orbit(n, dist, start=0.0):
        for ang in np.linspace(start, start + 2 * np.pi, n, endpoint=False):
            lon, lat = to_ll.transform(E0 + dist * np.cos(ang), N0 + dist * np.sin(ang)); yield lat, lon, float(np.degrees(np.arctan2(-np.cos(ang), -np.sin(ang))))
    try:
        _write_las(root / 'site.las', np.r_[ground, tower] + [E0, N0, 0], crs=crs)
        photos = []
        for i, (lat, lon, yaw) in enumerate(orbit(12, 20)):
            p = root / 'photos' / f'DJI_{i:04d}.JPG'; p.write_bytes(_dji_head(lat, lon, 520.0, 20.0, yaw, -20.0)); photos.append(p.relative_to(tasks.ROOT).as_posix())
        frames, W, H, f35 = [], 1920, 1080, 50.0
        for i, (lat, lon, yaw) in enumerate(orbit(8, 25, .2)):  # the video: 50 mm lens, GPS height 90 m off, 12 m above take-off
            s = {'t': i * 2.0, 'lat': lat, 'lon': lon, 'abs_alt': 610.0, 'rel_alt': 12.0, 'gimbal_pitch': -2.0, 'gimbal_yaw': yaw, 'gimbal_roll': None, 'drone_yaw': yaw}
            m = {**pp.read(video_meta.with_xmp(cv2.imencode('.jpg', np.zeros((H, W, 3), np.uint8))[1].tobytes(), video_meta.xmp(s)))}
            fx = pp.video_focal(f35, W); m.update(fx=fx, fy=fx, alt=12.0)
            (cam,), _ = pp.poses([m], crs, np.zeros(3))
            img = rng.integers(60, 90, (H, W), np.uint8)  # textured background, the mast bright
            uv, z = pp.project(cam, np.r_[tower + [E0, N0, 0]][::3]); ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            mask = np.zeros((H, W), np.uint8); mask[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 255
            img[cv2.morphologyEx(cv2.dilate(mask, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0] = 220
            p = root / 'frames' / f'{i:06d}.jpg'
            p.write_bytes(video_meta.with_xmp(cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))[1].tobytes(), video_meta.xmp(s)))
            frames.append({'id': 100 + i, 'key': p.relative_to(tasks.ROOT).as_posix(), 't': s['t'], 'video': 7, 'video_key': 'v.mp4', 'video_name': 'DJI_0007.MP4'})
        away = {**s, 'lat': lat + .2}; p = root / 'frames' / 'away.jpg'  # another video, filmed 20 km away
        p.write_bytes(video_meta.with_xmp(cv2.imencode('.jpg', np.zeros((H, W, 3), np.uint8))[1].tobytes(), video_meta.xmp(away)))
        frames += [{'id': 200 + k, 'key': p.relative_to(tasks.ROOT).as_posix(), 't': 0.0, 'video': 8, 'video_key': 'w.mp4', 'video_name': 'DJI_0008.MP4'} for k in range(3)]
        r = tasks.pointcloud_model({'work': 'video_test', 'clouds': [(root / 'site.las').relative_to(tasks.ROOT).as_posix()], 'photos': photos,
                                    'photo_ids': list(range(1, 13)), 'frames': frames}, lambda *a: None)
        cams, videos = r['pointcloud']['cameras'], {v['video']: v for v in r['pointcloud']['videos']}
        assert r['registered_images'] == 20 and r['images_total'] == 23 and cams['photos'] == 12 and cams['video_frames'] == 8, r
        assert 'km from the structures' in videos['DJI_0008.MP4']['note'] and 'note' not in videos['DJI_0007.MP4']
        assert videos['DJI_0007.MP4']['lens'] == {'focal_35mm': pp.VIDEO_FOCAL_35MM, 'measured': False, 'frames_matched': 0, 'matches': 0}
        names = [c['name'] for c in json.loads((reconstruct.RECON_DIR / 'video_test' / 'web' / 'cameras.json').read_text())]
        assert names[:12] == [f'photos/{i:05d}.jpg' for i in range(12)] and names[12:] == [f'frames/{100 + i}.jpg' for i in range(8)]
        model = reconstruct.RECON_DIR / 'video_test' / 'sparse' / '0'
        assert len((model / 'cameras.txt').read_text().splitlines()) == 2  # the photos' lens and the video's
        imgs = [l.split() for l in (model / 'images.txt').read_text().splitlines() if l.strip()]
        centre = {l[9]: -np.array(pp_q(*map(float, l[1:5]))).T @ np.array(list(map(float, l[5:8]))) for l in imgs}
        ground = np.median([c[2] - 20.0 for n, c in centre.items() if n.startswith('photos/')])  # the photos are 20 m above take-off (local heights)
        assert all(abs(c[2] - ground - 12.0) < .5 for n, c in centre.items() if n.startswith('frames/'))  # 12 m above take-off, not the GPS height
    finally:
        import shutil; shutil.rmtree(root, ignore_errors=True)

def test_video_lens_measured_against_photos(monkeypatch):
    """The video lens is the focal length with which the frames' matched 3D points fit the most, with each frame's
    solved camera near its GPS position; a common GPS offset is taken over for all the video's frames."""
    np = pytest.importorskip('numpy'); cv2 = pytest.importorskip('cv2')
    from app import photo_pose as pp
    rng = np.random.default_rng(4); W, H, k = 1920, 1080, 1600 / 1920; f35 = 42.0; offset = np.array([2.0, -1.5, .5])
    def look(C, T):
        f = T - C; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); return np.vstack([r, np.cross(f, r), f])
    frames, truth, centres = [], {}, []
    for i, a in enumerate(np.linspace(0, 1.5, 8)):
        C = np.array([30 * np.cos(a), 30 * np.sin(a), 15.0]); R = look(C, np.array([0, 0, 12.0])); centres.append(C)
        frames.append({'R': R, 'C': C - offset, 'meta': {'w': W, 'h': H, 'fx': 1.0, 'fy': 1.0, 'cx': W / 2, 'cy': H / 2, 'k': [0, 0, 0, 0]}})  # GPS 2.6 m off
        X = np.c_[rng.uniform(-3, 3, 400), rng.uniform(-3, 3, 400), rng.uniform(0, 30, 400)]  # points on and around a mast
        fx = pp.video_focal(f35, W) * k; Xc = (X - C) @ R.T; uv = Xc[:, :2] / Xc[:, 2:] * fx + [W * k / 2, H * k / 2]
        inside = (uv[:, 0] > 0) & (uv[:, 0] < W * k) & (uv[:, 1] > 0) & (uv[:, 1] < H * k)
        bad = rng.random(len(X)) < .3; uv[bad] = rng.uniform(0, W * k, (bad.sum(), 2))  # wrong matches
        truth[i] = (uv[inside] + rng.normal(0, .7, (inside.sum(), 2)), X[inside])
    shown = []
    monkeypatch.setattr(pp, '_grey', lambda b, width=pp.MATCH_WIDTH: (np.zeros((round(H * k), round(W * k)), np.uint8), k))
    def fake_matches(fimg, photo, pimg, P, sift):
        i = shown[-1]; return truth[i]
    def frame_jpeg(i): shown.append(i); return b'jpg'
    monkeypatch.setattr(pp, '_matches_3d', fake_matches)
    photo = {'R': np.eye(3), 'C': np.zeros(3), 'meta': {}}
    photos = [{**photo, 'R': f['R'], 'C': f['C'] + [0, 0, 1]} for f in frames]  # a photo near each frame, looking the same way
    out = pp.measure_lens(frames, photos, np.zeros((10, 3)), frame_jpeg, lambda j: b'jpg')
    assert out['measured'] and abs(out['focal_35mm'] - f35) / f35 < .02 and out['frames_matched'] == 8, out
    assert np.allclose(out['gps_offset_m'], offset, atol=.3) and all(np.linalg.norm(f['C'] - C) < .3 for f, C in zip(frames, centres))  # moved onto the true positions
    assert frames[0]['meta']['lens'] == 'measured' and abs(frames[0]['meta']['fx'] - pp.video_focal(out['focal_35mm'], W)) < 1e-6
    out = pp.measure_lens([{**f, 'meta': dict(f['meta'])} for f in frames], [], None, frame_jpeg, lambda j: None)  # no photos: the assumed lens
    assert out == {'focal_35mm': pp.VIDEO_FOCAL_35MM, 'measured': False, 'frames_matched': 0, 'matches': 0}

def pp_q(qw, qx, qy, qz):
    """Rotation matrix of a COLMAP quaternion."""
    return [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]

def test_remote_file_reads_ranges_across_blocks(monkeypatch, tmp_path):
    """Large files are read from the bucket by range (no local copy): seeks and reads across block boundaries."""
    from app import storage
    fake = _FakeS3(); root = tmp_path / 'uploads'; root.mkdir()
    monkeypatch.setattr(storage, '_client', fake); monkeypatch.setattr(storage, 'BUCKET', 'b'); monkeypatch.setattr(storage, 'ACCESS_KEY', 'k'); monkeypatch.setattr(storage, 'SECRET_KEY', 's')
    monkeypatch.setattr(storage, '_roots', {'uploads': root.resolve()}); monkeypatch.setattr(storage, 'PREFIX', ''); monkeypatch.setattr(storage.RemoteFile, 'BLOCK', 10)
    data = bytes(range(256)) * 4; fake.o['uploads/big.las'] = data
    f = storage.open_remote(root / 'big.las')
    assert f.read(25) == data[:25] and f.read(30) == data[25:55]
    f.seek(1000); assert f.read(100) == data[1000:]
    f.seek(7); assert f.read(4) == data[7:11]; f.close()
    assert storage.read_head(root / 'big.las', 16) == data[:16] and storage.read_bytes(root / 'big.las') == data
    assert not (root / 'big.las').exists()  # nothing was saved locally
    assert storage.open_remote(root / 'missing.las') is None

def test_vote_boxes_one_per_object_any_confidence():
    """Point voting (point cloud models): an RRU and an antenna seen by 8 photos give exactly one box each, from
    low-confidence detections too, with the class that covers their points."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from types import SimpleNamespace as NS
    from app import registration as R
    rng = np.random.default_rng(0)
    def block(c, size, n): return c + (rng.random((n, 3)) - .5) * size
    rru, ant = block(np.array([0, 0, 0.0]), [.4, .4, .5], 3000), block(np.array([1.5, 0, .3]), [.4, .15, 1.6], 6000)
    P = np.r_[rru, ant]; W, H, f = 2000, 1500, 1500.0; cam = ('PINHOLE', [f, f, W / 2, H / 2], W, H)
    poses, photos, by_media, names = {}, [], {}, {}
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
        C = np.array([.75 + 8 * np.cos(a), 8 * np.sin(a), 1.0]); fwd = np.array([.75, 0, 0]) - C; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); down = np.cross(fwd, right); Rw = np.vstack([right, down, fwd])
        name = f'photos/{i:05d}.jpg'; poses[name] = (None, None, C, 1, Rw, -Rw @ C); m = NS(id=i + 1); photos.append(m); names[m.id] = name
        dets = []
        for k, (pts, cls) in enumerate(((rru, 'rru'), (ant, 'sector_antenna'))):
            uv, _ = R.project(pts, Rw, -Rw @ C, cam); (x1, y1), (x2, y2) = uv.min(0), uv.max(0)
            dets.append(NS(id=i * 10 + k, media_id=m.id, class_name=cls, confidence=.12, x1=x1, y1=y1, x2=x2, y2=y2, image_width=W, image_height=H))
        by_media[m.id] = dets
    Mz = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])  # model Z up -> viewer Y up, as in the app
    out = R.vote_candidates(P, Mz, photos, names, by_media, poses, {1: cam})
    assert sorted(c['class_name'] for c in out) == ['rru', 'sector_antenna'], [(c['class_name'], c['point_count']) for c in out]
    a = next(c for c in out if c['class_name'] == 'sector_antenna')
    assert abs(a['size_h'] - 1.6) < .3 and np.allclose(a['position'], [1.5, .3, 0], atol=.15)
    assert all(c['media_count'] >= 4 and len(c['detection_ids']) >= 4 for c in out)

def test_tower_split_from_trees_and_clear_start_view():
    """Unclassified clouds: grey tower points stay the structure, green trees around it go to the surroundings layer,
    and the viewer starts on the side with no trees between the camera and the tower."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import pointcloud as pc
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 2 * np.pi, 20000); tower = np.c_[1.0 * np.cos(a), 1.0 * np.sin(a), rng.uniform(0, 20, 20000)]
    top = np.c_[rng.uniform(-2.5, 2.5, (8000, 2)), rng.uniform(16, 20, 8000)]  # antennas reaching 2.5 m out
    trees = np.c_[rng.uniform(-12, 12, 30000), rng.uniform(-12, -3, 30000), rng.uniform(0, 9, 30000)]  # forest on the south side
    P = np.r_[tower, top, trees]; C = np.r_[np.full((28000, 3), 150), np.tile([60, 140, 50], (30000, 1))].astype(np.uint8)
    S, info = pc.split_structure(P, C, np.ones(len(P), bool))
    assert S[:28000].mean() > .95 and S[28000:].mean() < .02, (S[:28000].mean(), S[28000:].mean())
    assert 2.5 <= info['reach_m'] <= 4.0
    M, _ = pc.viewer_transform(P)
    view = pc.clear_view(P, S, info, M)
    cam = ((np.asarray(view['position']) - M[:3, 3]) @ (M[:3, :3] / np.linalg.norm(M[:3, 0]))) / np.linalg.norm(M[:3, 0])  # back to metres
    assert cam[1] > -1 and np.hypot(cam[0], cam[1]) > 20  # not on the south side, where all the trees are, and far enough out

def test_las_upload_is_converted_to_copc_and_streamed_by_range():
    """Upload a LAS: the GPU worker converts it to COPC with Untwine (like the PLA QC app); the browser gets a signed
    link that serves byte ranges without the sign-in header (copc.js / Potree) and nothing else."""
    np = pytest.importorskip('numpy'); pytest.importorskip('laspy')
    from app import copc
    if not copc.untwine_exe(): pytest.skip('untwine not installed')
    import tempfile
    from pathlib import Path
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'copc'}).json()
        tmp = Path(tempfile.mkdtemp()) / 'site.las'; rng = np.random.default_rng(0)
        _write_las(tmp, rng.uniform(0, 50, (20000, 3)) + [400000, 300000, 10], crs=__import__('pyproj').CRS.from_epsg(32630), rgb=rng.integers(0, 255, (20000, 3)))
        up = client.post(f"/api/v1/inspections/{ins['id']}/pointclouds", files={'file': ('site.las', tmp.read_bytes(), 'application/octet-stream')}).json()
        f = next(x for x in client.get(f"/api/v1/inspections/{ins['id']}/pointclouds").json() if x['id'] == up['id'])
        assert f['copc_status'] == 'ready' and f['copc_points'] == 20000 and f['copc_key'].endswith('site.copc.laz'), f
        url = f['copc_url']; assert '.copc.laz' in url  # Potree picks its COPC loader from the name
        anon = TestClient(app)
        r = anon.get(url, headers={'Range': 'bytes=0-374'}); assert r.status_code == 206 and r.content[:4] == b'LASF' and len(r.content) == 375
        parts = url.split('/'); parts[6] = '0' * 32
        assert anon.get('/'.join(parts)).status_code == 403  # tampered signature
        parts = url.split('/'); parts[5] = '1000'
        assert anon.get('/'.join(parts)).status_code == 403  # expired
        assert client.post(f"/api/v1/pointclouds/{up['id']}/convert").status_code == 202  # rebuild on request
        assert client.delete(f"/api/v1/pointclouds/{up['id']}").status_code == 204

def test_delete_wrongly_uploaded_files_with_their_review_work():
    """Bulk delete of an inspection's photos: stored files, detections, reviews and approved boxes go; 3D boxes keep
    only their other evidence; a 3D model built with a removed photo must be rebuilt before boxes are placed."""
    import os
    from pathlib import Path
    from app.database import SessionLocal
    from app.models import Detection, Job, Model3D, RegistrationCandidate, ImageReview
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'wrong upload'}).json()
        up = [client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': (f'{n}.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).json() for n in 'abc']
        with SessionLocal() as db:
            j = Job(inspection_id=ins['id'], kind='detection', status='completed', stage='detection'); db.add(j); db.flush()
            dets = [Detection(job_id=j.id, inspection_id=ins['id'], media_id=up[i]['id'], frame_index=0, class_id=0, class_name='rru', confidence=.9,
                              x1=0, y1=0, x2=1, y2=1, image_width=2, image_height=2, model_name='t') for i in (0, 1)]
            db.add_all(dets); db.add(ImageReview(inspection_id=ins['id'], media_id=up[0]['id'], frame_index=0, status='approved', workflow='qc'))
            rj = Job(inspection_id=ins['id'], kind='reconstruction', status='completed', stage='done', media_ids=[u['id'] for u in up]); db.add(rj); db.flush()
            m3 = Model3D(inspection_id=ins['id'], job_id=rj.id, dense=False, status='completed', quality={'transform': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}); db.add(m3); db.flush()
            c = RegistrationCandidate(model_id=m3.id, inspection_id=ins['id'], site_id=1, class_name='rru', x=0, y=0, z=0, confidence=.8, status='needs_review',
                                      evidence_count=2, media_count=2, point_count=10, spread=0, detection_ids=[dets[0].id, dets[1].id])
            db.add(c); db.commit(); keep_det, cand_id, model_id = dets[1].id, c.id, m3.id
        listed = {m['id']: m['processed'] for m in client.get(f"/api/v1/inspections/{ins['id']}/media").json()}
        assert listed == {up[0]['id']: True, up[1]['id']: True, up[2]['id']: False}
        path = Path(os.environ['UPLOAD_DIR']) / up[0]['storage_key']; assert path.is_file()
        r = client.post(f"/api/v1/inspections/{ins['id']}/media/delete", json={'media_ids': [up[0]['id'], up[2]['id']]}).json()
        assert (r['deleted'], r['detections'], r['reviews'], r['models_affected']) == (2, 1, 1, 1), r
        assert not path.exists() and [m['id'] for m in client.get(f"/api/v1/inspections/{ins['id']}/media").json()] == [up[1]['id']]
        with SessionLocal() as db:
            assert db.get(RegistrationCandidate, cand_id).detection_ids == [keep_det]  # the box keeps its other evidence
            assert db.get(Model3D, model_id).quality['photos_removed'] == 2
        r = client.post(f'/api/v1/models/{model_id}/register-assets'); assert r.status_code == 409 and 'rebuild the 3D model' in r.json()['detail']
        assert client.post(f"/api/v1/inspections/{ins['id']}/media/delete", json={'media_ids': [999999]}).status_code == 404

def test_tower_type_picks_the_detection_model(monkeypatch, tmp_path):
    """Upload page: lattice or monopole per inspection; detection runs with that tower type's model (IoU 0.5)."""
    from app import detector, tasks
    assert detector.IOU == 0.5
    (tmp_path / 'lattice.pt').write_bytes(b'x'); (tmp_path / 'monopole.pt').write_bytes(b'x')
    monkeypatch.setattr(detector, 'MODELS_DIR', tmp_path)
    assert detector.tower_model_type('Monopole') == 'monopole' and detector.tower_model_type('Guyed mast') == 'lattice' and detector.tower_model_type(None) == 'lattice'
    assert detector.model_path('monopole').endswith('monopole.pt') and detector.model_name('monopole') == 'monopole model'
    used = []
    monkeypatch.setattr(detector, 'status', lambda *a: 'ready')
    monkeypatch.setattr(tasks.detector, 'detect', lambda path, video=False, tower=None: used.append(tower) or iter([(0, 64, 48, [])]))
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'mono'}).json()
        client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('a.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')})
        assert client.patch(f"/api/v1/inspections/{ins['id']}/tower-type", json={'tower_type': 'pole'}).status_code == 422
        r = client.patch(f"/api/v1/inspections/{ins['id']}/tower-type", json={'tower_type': 'monopole'}).json()
        assert r['tower_type'] == 'monopole' and r['model'] == 'monopole model'
        job = client.post(f"/api/v1/inspections/{ins['id']}/process").json()
        assert 'monopole tower' in job['detail'] and used == ['monopole']
        assert client.get(f"/api/v1/jobs/{job['id']}").json()['status'] == 'completed'
        ins2 = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'lattice default'}).json()  # site 1 is a lattice tower
        client.post(f"/api/v1/inspections/{ins2['id']}/media", files={'file': ('b.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')})
        client.post(f"/api/v1/inspections/{ins2['id']}/process"); assert used[-1] == 'lattice'

def test_photo_view_measures_through_the_photo(tmp_path):
    """Photo 3D view: a click on a photo is the 3D point the camera sees there (nearest surface, snapped to the
    structure), in metres with its height above the ground."""
    np = pytest.importorskip('numpy')
    from types import SimpleNamespace as NS
    from app import photoview, photo_pose, reconstruct
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(-10, 10, (40000, 2)), np.zeros(40000)]
    pole = np.c_[rng.normal(0, .05, (20000, 2)), rng.uniform(0, 12, 20000)]  # a 12 m pole at the origin
    P = np.r_[ground, pole]; work = tmp_path / '1_1'; (work / 'dense').mkdir(parents=True)
    reconstruct.write_ply(work / 'dense' / 'fused.ply', P.astype(np.float32), np.full((len(P), 3), 128, np.uint8))
    C = np.array([0, -20.0, 6]); R = np.vstack([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # looking north at the pole, level
    meta = {'w': 2000, 'h': 1500, 'fx': 1500.0, 'fy': 1500.0, 'cx': 1000.0, 'cy': 750.0, 'k': [0, 0, 0, 0]}
    photo_pose.write_text_model(work / 'sparse' / '0', [{'R': R, 'C': C, 'meta': meta}], ['photos/00000.jpg'])
    M = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])  # z up -> viewer y up, metres
    pm = photoview.load(991, work, work / 'dense' / 'fused.ply', {'transform': M.tolist(), 'scale': {'m_per_unit': 1.0}}, [NS(id=5, filename='a.jpg', storage_key='a.jpg', parent_media_id=None, content_type='image/jpeg')])
    assert [c['media_id'] for c in photoview.cameras(pm)] == [5]
    def pixel(X): Xc = R @ (np.asarray(X, float) - C); return [1000 + 1500 * Xc[0] / Xc[2], 750 + 1500 * Xc[1] / Xc[2]]
    top, base, sky = photoview.locate(991, pm, 5, [pixel([0, 0, 11]), [pixel([0, 0, 1])[0] + 15, pixel([0, 0, 1])[1]], [1000, 5]])
    assert abs(top['height_m'] - 11) < .3 and abs(top['y']) < .3 and abs(top['distance_from_camera'] - 20.6) < .5
    assert abs(base['height_m'] - 1) < .3 and base['snapped_px'] > 0  # 15 px beside the pole: snapped onto it, not the field behind
    assert sky is None
    assert abs(math.dist([top['x'], top['y'], top['z']], [base['x'], base['y'], base['z']]) - 10) < .5

def test_photo_previews_made_at_upload_and_kept_in_the_bucket(monkeypatch):
    """Previews are made right after upload from the file received, pushed to the bucket (the server's disk is wiped
    by a deploy), served from the bucket copy afterwards, backfilled on request and deleted with the photo."""
    import io, shutil, time
    from PIL import Image
    from app import storage
    from app.main import ROOT, THUMB_DIR, THUMB_SIZES
    fake = _FakeS3()
    monkeypatch.setattr(storage, '_client', fake); monkeypatch.setattr(storage, 'BUCKET', 'b'); monkeypatch.setattr(storage, 'ACCESS_KEY', 'k'); monkeypatch.setattr(storage, 'SECRET_KEY', 's')
    monkeypatch.setattr(storage, '_roots', {'uploads': ROOT.resolve()}); monkeypatch.setattr(storage, 'PREFIX', ''); monkeypatch.setattr(storage, 'MODE', 'bucket')
    buf = io.BytesIO(); Image.new('RGB', (3000, 2000), (120, 160, 200)).save(buf, 'JPEG'); jpg = buf.getvalue()
    wait = lambda ok: next((True for _ in range(100) if ok() or time.sleep(.05)), False)
    with TestClient(app) as client:
        ins = client.post('/api/v1/inspections', json={'site_id': 1, 'label': 'previews'}).json()
        m = client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('p.jpg', jpg, 'image/jpeg')}).json()
        keys = [f"uploads/.thumbs/{m['id']}_{s}.jpg" for s in THUMB_SIZES]
        assert wait(lambda: all(k in fake.o for k in keys)), sorted(fake.o)          # made after upload, in the bucket
        assert wait(lambda: not (ROOT / m['storage_key']).exists())                     # bucket mode: the original is not kept
        assert Image.open(io.BytesIO(fake.o[keys[-1]])).size == (1280, 853)
        shutil.rmtree(THUMB_DIR); fake.o.pop('uploads/' + m['storage_key'])             # a deploy wipes the disk; even without the original ...
        r = client.get(f"/api/v1/media/{m['id']}/thumb?w=200")
        assert r.status_code == 200 and Image.open(io.BytesIO(r.content)).size == (200, 133)  # ... the preview comes back from the bucket
        m2 = client.post(f"/api/v1/inspections/{ins['id']}/media", files={'file': ('q.jpg', jpg, 'image/jpeg')}).json()
        assert wait(lambda: all(f"uploads/.thumbs/{m2['id']}_{s}.jpg" in fake.o for s in THUMB_SIZES))
        for s in THUMB_SIZES: fake.o.pop(f"uploads/.thumbs/{m2['id']}_{s}.jpg"); (THUMB_DIR / f"{m2['id']}_{s}.jpg").unlink()  # uploaded before previews existed
        from app import auth
        app.dependency_overrides[auth.require_admin] = lambda: None  # sign-in is off in these tests; the endpoint is admin-only
        try: assert client.post(f"/api/v1/inspections/{ins['id']}/thumbnails").json() == {'photos': 2, 'queued': 1}
        finally: app.dependency_overrides.pop(auth.require_admin, None)
        assert wait(lambda: all(f"uploads/.thumbs/{m2['id']}_{s}.jpg" in fake.o for s in THUMB_SIZES))
        assert client.post(f"/api/v1/inspections/{ins['id']}/media/delete", json={'media_ids': [m2['id']]}).status_code == 200
        assert not any(f"{m2['id']}_" in k for k in fake.o if '.thumbs' in k)           # deleted with the photo

def test_detections_are_placed_in_3d_automatically(monkeypatch):
    """Once an inspection has both detections and a completed 3D model, the 3D box placement is queued on the GPU worker
    (once), its state is reported, and the twin can list every class detected in the photos."""
    from app import gpu, main
    from app.database import SessionLocal
    from sqlalchemy import select
    from app.models import Inspection, Media, Detection, Model3D, Job, WorkerTask
    monkeypatch.setattr(gpu, 'REMOTE', True)
    with TestClient(app) as client:
        with SessionLocal() as db:
            ins = Inspection(site_id=1, label='auto boxes'); db.add(ins); db.flush()
            m1 = Media(inspection_id=ins.id, filename='a.jpg', storage_key='a.jpg', content_type='image/jpeg', sha256='x', size_bytes=1); m2 = Media(inspection_id=ins.id, filename='b.jpg', storage_key='b.jpg', content_type='image/jpeg', sha256='y', size_bytes=1)
            db.add_all([m1, m2]); db.flush()
            dj = Job(inspection_id=ins.id, kind='detection', status='completed', stage='detection', media_ids=[m1.id, m2.id]); db.add(dj); db.flush()
            for m, c in ((m1, 'rru'), (m1, 'rru'), (m2, 'rru'), (m2, 'ladder')):
                db.add(Detection(job_id=dj.id, inspection_id=ins.id, media_id=m.id, frame_index=0, class_id=0, class_name=c, confidence=.9, x1=0, y1=0, x2=10, y2=10, image_width=100, image_height=100, model_name='yolo'))
            rj = Job(inspection_id=ins.id, kind='reconstruction', status='completed', stage='done', media_ids=[m1.id, m2.id]); db.add(rj); db.flush()
            model = Model3D(inspection_id=ins.id, job_id=rj.id, dense=True, status='completed', quality={'transform': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}); db.add(model)
            no_boxes = Model3D(inspection_id=ins.id, job_id=rj.id, dense=True, status='completed', quality={'transform': [[1, 0, 0, 0]] * 4, 'boxes_available': False}); db.add(no_boxes); db.commit()
            assert main.auto_boxes(db, model) is True and main.auto_boxes(db, model) is False   # queued once, not twice
            assert main.auto_boxes(db, no_boxes) is False                                      # a model that cannot hold boxes
            mid, iid = model.id, ins.id
            assert sum(1 for t in db.scalars(select(WorkerTask).where(WorkerTask.kind == 'register_assets')) if t.payload == {'model_id': mid}) == 1
        assert client.get(f'/api/v1/models/{mid}/registrations/status').json()['state'] == 'queued'
        assert client.post(f'/api/v1/models/{mid}/register-assets?background=true').status_code == 202
        with SessionLocal() as db: assert sum(1 for t in db.scalars(select(WorkerTask).where(WorkerTask.kind == 'register_assets')) if t.payload == {'model_id': mid}) == 1  # still one
        assert client.get(f'/api/v1/inspections/{iid}/detection-classes').json() == [{'class_name': 'rru', 'detections': 3, 'photos': 2}, {'class_name': 'ladder', 'detections': 1, 'photos': 1}]

def test_sites_with_several_masts_keep_every_structure():
    """A flight around three masts finds all three (each from its own orbit of photos), and each becomes structure."""
    np = pytest.importorskip('numpy')
    from app import photo_pose as pp, pointcloud as pc
    masts = np.array([[0.0, 0.0], [15.6, 6.0], [-20.0, 25.0]]); cams = []
    for k, m in enumerate(masts):
        for a in np.linspace(0, 2 * np.pi, 120 + 40 * k, endpoint=False):  # an orbit of each mast, looking at it
            C = np.r_[m + 9 * np.r_[np.cos(a), np.sin(a)], 12.0]; d = np.r_[m, 8.0] - C; d /= np.linalg.norm(d)
            cams.append({'C': C, 'R': np.vstack([np.zeros(3), np.zeros(3), d])})
    t = pp.targets(cams)
    assert len(t) == 3 and all(abs(a - b) <= 15 for a, b in zip(sorted(x['photos'] for x in t), [120, 160, 200]))  # a few lines pass two masts
    for m in masts: assert min(np.linalg.norm(x['T'][:2] - m) for x in t) < .2
    one = pp.targets(cams[:120]); assert len(one) == 1 and np.linalg.norm(one[0]['T'][:2]) < .2   # a single tower: as before
    rng = np.random.default_rng(0)  # three poles in a cloud: all three are structure
    P = np.vstack([np.c_[m + rng.normal(0, .15, (3000, 2)), rng.uniform(0, 16, 3000)] for m in masts] + [np.c_[rng.uniform(-40, 40, (6000, 2)), np.zeros(6000)]])
    focus = np.ones(len(P), bool); grey = np.full((len(P), 3), 128, np.uint8)
    S, info = pc.split_structure(P, grey, focus, [m for m in masts], 12.0)
    assert info['structures'] == 3 and all(S[i * 3000:(i + 1) * 3000].mean() > .9 for i in range(3))

def test_equipment_around_a_mast_head_is_split_by_direction():
    """Antennas mounted in three sectors around a pole are closer together than drone-metadata poses can resolve by
    position, but each photo sees the side facing it: the ring of anchors gives the axis, the directions the sectors."""
    np = pytest.importorskip('numpy')
    from app import registration as reg
    rng = np.random.default_rng(2); s = .2  # viewer units per metre
    az = np.concatenate([rng.normal(a, 12, 120) for a in (30, 150, 270)]); r = rng.normal(.45, .08, len(az))
    ax = np.array([3.0, -1.0])
    P = np.c_[ax[0] + s * r * np.cos(np.radians(az)), rng.normal(2.5, .05, len(az)), ax[1] + s * r * np.sin(np.radians(az))]
    c = reg._ring_centre(P[:, [0, 2]], s); assert c is not None and np.linalg.norm(c - ax) < .05 * s
    lab = reg._split_azimuth(P, c, s); assert lab.max() == 2 and (lab >= 0).mean() > .9
    for k in range(3): assert len(set(lab[k * 120:(k + 1) * 120][lab[k * 120:(k + 1) * 120] >= 0])) == 1  # one label per sector
    one = P[:120]; assert reg._split_azimuth(one, c, s).max() < 1   # a single direction: no split

def test_objects_are_placed_where_their_detections_rays_meet():
    """A cabinet seen from above has the pole in front of it: the rays through its detection centres from several
    photos still meet at the cabinet, with the lens distortion removed."""
    np = pytest.importorskip('numpy')
    from types import SimpleNamespace as NS
    from app import registration as reg
    target = np.array([2.0, -1.0, 0.6]); cam = ('OPENCV', [3700.0, 3700.0, 2640.0, 1978.0, -.11, .015, 0.0, 0.0], 5280, 3956)
    poses, mem = {}, []
    for k, a in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
        C = target + np.r_[12 * np.cos(a), 12 * np.sin(a), 15.0]; f = target - C; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(f, r); R = np.vstack([r, d, f]); t = -R @ C
        poses[f'p{k}'] = (None, None, C, 1, R, t)
        uv, _ = reg.project(target[None], R, t, cam); u, v = uv[0]
        mem.append({'name': f'p{k}', 'confidence': .8, 'det': NS(x1=u - 40, x2=u + 40, y1=v - 30, y2=v + 30, image_width=5280, image_height=3956)})
    X, miss, used = reg._triangulate(mem, poses, {1: cam})
    assert np.linalg.norm(X - target) < .01 and miss < .01 and used == 8
    mem[0]['det'] = NS(x1=100, x2=180, y1=100, y2=160, image_width=5280, image_height=3956)  # one wrong detection is left out
    X, miss, used = reg._triangulate(mem, poses, {1: cam}); assert np.linalg.norm(X - target) < .05 and used == 7

def test_viewer_surroundings_are_sampled_evenly():
    """The areas round the masts are kept in full detail and the rest thinned; the viewer's surroundings layer must not
    show that as denser circles."""
    np = pytest.importorskip('numpy')
    from app.tasks import even_sample
    rng = np.random.default_rng(0)
    P = np.r_[rng.uniform(-50, 50, (100_000, 2)), rng.normal(0, 4, (400_000, 2))]; P = np.c_[P, np.zeros(len(P))]
    k = even_sample(np.arange(len(P)), P, 80_000, rng); r = np.hypot(P[k, 0], P[k, 1])
    inner = (r < 5).sum() / (np.pi * 25); outer = ((r > 20) & (np.abs(P[k, :2]).max(1) < 50)).sum() / (1e4 - np.pi * 400)
    assert len(k) <= 80_000 and .8 < inner / outer < 1.25
    assert len(even_sample(np.arange(10), P, 100, rng)) == 10

def test_antennas_on_a_mast_head_are_boxed_on_their_panels():
    """Antenna boxes placed from the photos piled up between the panels; with the cloud's head (a pole and three
    sector lobes) each lobe gets its own box fitted to its points, carrying the detections."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import registration as R
    rng = np.random.default_rng(0); pole = np.c_[rng.normal(0, .08, (4000, 2)), rng.uniform(0, 14, 4000)]
    lobes = []
    for a in (30, 150, 270):  # a panel 0.5 m out, 0.35 x 0.15 m, 1.6 m tall, facing outward
        u = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]); t = np.array([-u[1], u[0]])
        n = 3000; p = .5 * u + np.outer(rng.uniform(-.175, .175, n), t) + np.outer(rng.uniform(-.075, .075, n), u)
        lobes.append(np.c_[p, rng.uniform(12, 13.6, n)])
    V = np.vstack([pole] + lobes); Mz = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]]); s = 1.0
    to_view = lambda X: (np.atleast_2d(X) @ Mz[:3, :3].T)
    piled = [{'class_name': 'sector_antenna', 'position': np.array([dx, 12.8, 0.0]), 'size_w': .6, 'size_h': 1.6, 'size_d': .3, 'yaw': 0.0,
              'media_count': 40, 'evidence_count': 40, 'confidence': .8, 'spread': .1, 'detection_ids': [k], 'box_method': 'photo'} for k, dx in enumerate((-.1, 0, .1, .05))]
    out = R._fit_antenna_heads(piled + [{'class_name': 'rru', 'position': np.zeros(3), 'size_w': .3, 'size_h': .4, 'size_d': .2}], V, to_view, s)
    ants = [c for c in out if c['class_name'] == 'sector_antenna']; assert len(ants) == 3 and any(c['class_name'] == 'rru' for c in out)
    for a in (30, 150, 270):
        want = .5 * np.array([np.cos(np.radians(a)), -np.sin(np.radians(a))])  # viewer x, z
        assert min(np.linalg.norm(np.asarray(c['position'])[[0, 2]] - want) for c in ants) < .08
    assert all(abs(c['size_h'] - 1.6) < .2 and c['box_method'] == 'dense' and c['detection_ids'] == [0, 1, 2, 3] for c in ants)
    V2 = np.vstack(lobes)  # no pole under them: left as placed
    assert len([c for c in R._fit_antenna_heads(piled, V2, to_view, s) if c['class_name'] == 'sector_antenna']) == 4

# ---------- structure fitter (worker side): synthetic LiDAR monopoles ----------
def _pole_cloud(rng, *, height=15.2, d_base=.64, d_top=.41, lean=(.004, 0.), shroud=(12.1, 15.2, 1.18), neck=None, collar=None,
                box=None, pegs_at=None, cable_at=None, finial=None, antennas=None, rails=(), mast_d=.18, scanned_deg=360, bush=False, centre=(0., 0.),
                noise=.007, density=4000, ladder=None, rrus=(), cabinets=(), fence=None, ground_r=6.0):
    """LiDAR-like monopole on flat ground: points on a leaning tapered shaft (+ the parts asked for) -> (points Nx3, colors Nx3).
    shroud=(z0, z1, diameter); neck=(z0, z1, diameter); collar=(z, projection); box=(z0, z1, angle0, angle1, depth) with
    angles in degrees counter-clockwise from east; pegs_at=(angle, z0, z1, spacing); cable_at=(angle, z0, z1);
    finial = top of a thin rod on the head. antennas = [(azimuth, z0, z1, width, depth, distance)] panels on an open head
    (azimuth: compass bearing the face points to; distance: axis to panel centre), on a thin mast (mast_d) from the lowest
    panel to the top, with horizontal rails joining the panel backs at the heights in rails.
    The newer parts take compass bearings (0 = north, clockwise) and positions in metres east / north of the base:
    ladder=(bearing, z0, z1, width, offset, pitch): two rails `offset` off the surface, rungs every pitch;
    rrus=[(bearing, z0, z1, width, depth[, distance])]: boxes against the surface (or centred that far from the axis); cabinets=[(e, n, width, length, height, yaw)] on the
    ground, yaw = bearing of the length side; fence=(corners, height, gaps): posts every 2.5 m and mesh panels round the
    corners, minus gaps [(side, from, to)] (side i runs from corner i to the next); ground_r: radius of the ground disc."""
    import numpy as np
    np_ = np; c0 = np_.asarray(centre, float); s = np_.asarray(lean, float)
    top_shaft = shroud[0] if shroud else min(a[1] for a in antennas) if antennas else height
    rad = lambda z: (d_base + (d_top - d_base) * z / top_shaft) / 2
    arc = lambda n: np_.radians(rng.uniform(0, scanned_deg, n))
    def ring_pts(z, r, th): return np_.c_[c0 + np_.outer(z, s) + np_.c_[r * np_.cos(th), r * np_.sin(th)], z]
    def tube(z0, z1, r_of, n=None):
        n = n or int(density * np_.pi * 2 * np_.mean(r_of(np_.array([z0, z1]))) * (z1 - z0)); z = rng.uniform(z0, z1, n); return ring_pts(z, r_of(z), arc(n))
    def cap(z, r):
        n = int(density * np_.pi * r * r); rr = r * np_.sqrt(rng.uniform(0, 1, n)); return ring_pts(np_.full(n, z), rr, arc(n))
    parts = [tube(0, top_shaft, rad)]
    if shroud: parts += [tube(shroud[0], shroud[1], lambda z: np_.full_like(z, shroud[2] / 2)), cap(shroud[1], shroud[2] / 2)]
    elif not antennas: parts.append(cap(height, rad(height)))
    if neck: parts.append(tube(neck[0], neck[1], lambda z: np_.full_like(z, neck[2] / 2)))
    if antennas:
        parts.append(tube(top_shaft, height, lambda z: np_.full_like(z, mast_d / 2))); parts.append(cap(height, mast_d / 2))
        backs = {}
        for az, z0, z1, w, d, dist in antennas:
            u = np_.array([np_.sin(np_.radians(az)), np_.cos(np_.radians(az))]); t = np_.array([u[1], -u[0]])  # out, across
            faces = [(w * (z1 - z0), lambda n: (rng.uniform(-w / 2, w / 2, n), rng.choice([-d / 2, d / 2], n), rng.uniform(z0, z1, n))),
                     (d * (z1 - z0), lambda n: (rng.choice([-w / 2, w / 2], n), rng.uniform(-d / 2, d / 2, n), rng.uniform(z0, z1, n))),
                     (w * d, lambda n: (rng.uniform(-w / 2, w / 2, n), rng.uniform(-d / 2, d / 2, n), rng.choice([z0, z1], n)))]
            for area, sample in faces:
                a, b, z = sample(int(density * 2 * area)); base = c0 + np_.outer(z, s) + dist * u
                parts.append(np_.c_[base + np_.outer(a, t) + np_.outer(b, u), z])
            backs[az] = dist - d / 2, u
        order = sorted(backs)
        for zr in rails:  # bars from one panel back to the next, round the head
            for a0, a1 in zip(order, order[1:] + order[:1]):
                p0, p1 = backs[a0][0] * backs[a0][1], backs[a1][0] * backs[a1][1]; f = rng.uniform(0, 1, 600)
                parts.append(np_.c_[c0 + zr * s + np_.outer(1 - f, p0) + np_.outer(f, p1) + rng.normal(0, .015, (600, 2)), zr + rng.normal(0, .015, 600)])
    if finial: parts.append(tube(height, finial, lambda z: np_.full_like(z, .03), n=3000))
    if collar:
        z, p = collar; parts += [tube(z, z + .12, lambda zz: rad(zz) + p), cap(z + .12, rad(z) + p)]
    if box:
        z0, z1, a0, a1, depth = box; span = (a1 - a0) % 360; n = int(density * 2.0 * (z1 - z0))
        th = np_.radians(a0 + rng.uniform(0, span, n)); z = rng.uniform(z0, z1, n); parts.append(ring_pts(z, rad(z) + depth, th))
        for a in (a0, a0 + span):  # end faces
            m = int(density * depth * (z1 - z0)); z = rng.uniform(z0, z1, m); parts.append(ring_pts(z, rad(z) + rng.uniform(0, depth, m), np_.full(m, np_.radians(a))))
    if pegs_at:
        a, z0, z1, step = pegs_at
        for z in np_.arange(z0, z1, step):
            zz = np_.full(60, z) + rng.normal(0, .01, 60); parts.append(ring_pts(zz, rad(zz) + rng.uniform(0, .15, 60), np_.full(60, np_.radians(a)) + rng.normal(0, .01, 60)))
    if cable_at:
        a, z0, z1 = cable_at; n = int(4000 * (z1 - z0)); z = rng.uniform(z0, z1, n)
        parts.append(ring_pts(z, rad(z) + .10 + rng.normal(0, .015, n), np_.full(n, np_.radians(a)) + rng.normal(0, .03, n)))
    out_of = lambda b: np_.array([np_.sin(np_.radians(b)), np_.cos(np_.radians(b))])  # compass bearing -> unit vector
    def rod(p0, p1, r, n):  # points on a thin tube from p0 to p1
        f = rng.uniform(0, 1, n); a = np_.asarray(p1, float) - p0; L = np_.linalg.norm(a); a = a / L
        e1 = np_.cross(a, [0, 0, 1.]) if abs(a[2]) < .9 else np_.array([1., 0, 0]); e1 /= np_.linalg.norm(e1); e2 = np_.cross(a, e1)
        th = rng.uniform(0, 2 * np_.pi, n); return np_.asarray(p0, float) + np_.outer(f * L, a) + r * (np_.outer(np_.cos(th), e1) + np_.outer(np_.sin(th), e2))
    def block(centre_xy, u, z0, w, d, h):  # closed box: across w, out d (along u), up h; u horizontal unit vector
        t = np_.array([u[1], -u[0]]); pts = []
        for area, sample in [(w * h, lambda n: (rng.uniform(-w / 2, w / 2, n), rng.choice([-d / 2, d / 2], n), rng.uniform(0, h, n))),
                             (d * h, lambda n: (rng.choice([-w / 2, w / 2], n), rng.uniform(-d / 2, d / 2, n), rng.uniform(0, h, n))),
                             (w * d, lambda n: (rng.uniform(-w / 2, w / 2, n), rng.uniform(-d / 2, d / 2, n), np_.full(n, h)))]:
            a, b, z = sample(max(int(density * 2 * area), 50)); pts.append(np_.c_[np_.asarray(centre_xy) + np_.outer(a, t) + np_.outer(b, u), z0 + z])
        return np_.vstack(pts)
    if ladder:
        b, z0, z1, w, off, pitch = ladder; u = out_of(b); t = np_.array([u[1], -u[0]]); top_r = rad(min(z1, top_shaft))
        foot = lambda z, side: [*(c0 + z * s + (rad(min(z, top_shaft)) + off) * u + side * w / 2 * t), z]
        for side in (-1, 1): parts.append(rod(foot(z0, side), [*(c0 + z1 * s + (top_r + off) * u + side * w / 2 * t), z1], .025, int(density * .16 * (z1 - z0))))
        for z in np_.arange(z0 + pitch / 2, z1, pitch): parts.append(rod(foot(z, -1), foot(z, 1), .015, int(density * .1 * w) + 40))
    for b, z0, z1, w, d, *dist in rrus:  # against the surface, or centred `dist` from the axis (behind a head's antennas)
        u = out_of(b); zm = (z0 + z1) / 2; parts.append(block(c0 + zm * s + (dist[0] if dist else rad(zm) + d / 2 + .01) * u, u, z0, w, d, z1 - z0))
    for e, n_, w, l, h, yaw in cabinets:  # length along the yaw bearing: 'out' is the length here
        parts.append(block(c0 + [e, n_], out_of(yaw), 0.0, w, l, h))
    if fence:
        corners, fh, gaps = fence; corners = [np_.asarray(c, float) + c0 for c in corners]
        for i, p0 in enumerate(corners):
            p1 = corners[(i + 1) % len(corners)]; L = float(np_.linalg.norm(p1 - p0)); a = (p1 - p0) / L
            open_ = [(g0, g1) for side, g0, g1 in gaps if side == i]; shut = lambda x: ~np_.any([(x >= g0) & (x <= g1) for g0, g1 in open_], axis=0) if open_ else np_.ones_like(x, bool)
            for x in np_.arange(0, L, 2.5):
                if shut(np_.array([x]))[0]: parts.append(rod([*(p0 + x * a), 0.], [*(p0 + x * a), fh], .03, int(density * .2 * fh)))
            x = rng.uniform(0, L, int(400 * L * fh)); x = x[shut(x)]; z = rng.uniform(.05, fh, len(x))
            parts.append(np_.c_[p0 + np_.outer(x, a), z])
    P = np_.vstack(parts); P += rng.normal(0, noise, P.shape); C = np_.full((len(P), 3), 150, np_.uint8)
    n = int(25000 * (ground_r / 6) ** 2); r = ground_r * np_.sqrt(rng.uniform(0, 1, n)); th = rng.uniform(0, 2 * np_.pi, n)  # ground disc
    G = np_.c_[c0 + np_.c_[r * np_.cos(th), r * np_.sin(th)], rng.normal(0, noise, n)]; P = np_.vstack([P, G]); C = np_.vstack([C, np_.full((n, 3), 120, np_.uint8)])
    if bush:
        n = 20000; B = np_.c_[c0 + [.8, .2] + rng.normal(0, .35, (n, 2)), rng.uniform(.5, 3, n)]
        P = np_.vstack([P, B]); C = np_.vstack([C, np_.tile(np_.array([60, 140, 50], np_.uint8), (n, 1))])
    return P, C

def test_structure_fit_measures_a_monopole():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(0))
    out = sf.fit(P, C, seeds=[(0, 0)]); assert len(out) == 1
    r = out[0]; p = r['params']
    assert r['status'] == 'ok' and abs(p['height'] - 15.2) < .03
    assert abs(p['shaft']['d_base'] - .64) < .01 and abs(p['shaft']['d_top'] - .41) < .01
    assert abs(p['lean']['mm_per_m'] - 4.0) < 1.0 and abs(p['lean']['direction_deg'] - 90) < 10 and not p['lean']['uncertain']
    assert np.hypot(*np.subtract(r['xy'], (0, 0))) < .02 and abs(r['ground_z']) < .03

def test_structure_fit_is_deterministic():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(1))
    assert sf.fit(P, C, seeds=[(0, 0)])[0]['params'] == sf.fit(P, C, seeds=[(0, 0)])[0]['params']

def test_structure_fit_shroud_and_neck():
    """A short widening under the head (pole A's neck at TWR-001) is not the shroud; the shroud is where it stays wide."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(2), height=15.6, neck=(11.9, 12.4, 1.04), shroud=(13.5, 15.6, 1.25))
    p = sf.fit(P, C, seeds=[(0, 0)])[0]['params']
    assert abs(p['shroud']['z0'] - 13.5) < .15 and abs(p['shroud']['d'] - 1.25) < .05 and abs(p['shroud']['z1'] - 15.6) < .05
    P, C = _pole_cloud(np.random.default_rng(4), shroud=(12.1, 15.2, 1.18), finial=15.8)  # lightning rod on top
    p = sf.fit(P, C, seeds=[(0, 0)])[0]['params']
    assert abs(p['shroud']['z0'] - 12.1) < .15 and abs(p['shroud']['z1'] - 15.2) < .05 and abs(p['height'] - 15.8) < .05
    P, C = _pole_cloud(np.random.default_rng(3), height=12.0, shroud=None)
    p = sf.fit(P, C, seeds=[(0, 0)])[0]['params']
    assert p['shroud'] is None and abs(p['height'] - 12.0) < .03 and abs(p['shaft']['z1'] - p['height']) < .01

def test_structure_fit_attachments():
    """What sticks out of the shaft: a collar all round, a box (here across north, where bearings wrap), climbing pegs and
    a cable. Bearings are compass bearings (0 = north, clockwise); the helper takes maths angles (0 = east, anticlockwise)."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(5), collar=(11.0, .22), box=(6.4, 7.2, 60, 120, .36), pegs_at=(260, .5, 10.5, .30), cable_at=(105, 2.9, 10.5))
    p = sf.fit(P, C, seeds=[(0, 0)])[0]['params']
    assert len(p['collars']) == 1 and abs(p['collars'][0]['z0'] - 11.0) < .1 and abs(p['collars'][0]['projection'] - .22) < .04
    assert len(p['attachments']) == 1; b = p['attachments'][0]
    assert abs(b['z0'] - 6.4) < .1 and abs(b['z1'] - 7.2) < .1 and abs(b['depth'] - .36) < .05
    assert abs((b['bearing0'] - 330 + 180) % 360 - 180) < 8 and abs((b['bearing1'] - 30 + 180) % 360 - 180) < 8  # spans north
    runs = {r['kind']: r for r in p['runs']}; assert set(runs) == {'pegs', 'cable'}
    assert abs((runs['pegs']['bearing'] - 190 + 180) % 360 - 180) < 8 and abs((runs['cable']['bearing'] - 345 + 180) % 360 - 180) < 8
    assert abs(runs['cable']['z0'] - 2.9) < .3 and abs(runs['pegs']['z1'] - 10.5) < .4

def test_structure_fit_ignores_vegetation():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    clean = sf.fit(*_pole_cloud(np.random.default_rng(6)), seeds=[(0, 0)])[0]['params']
    bushy = sf.fit(*_pole_cloud(np.random.default_rng(6), bush=True), seeds=[(0, 0)])[0]['params']
    assert not bushy['attachments'] and not bushy['runs'] and not bushy['collars']
    assert abs(bushy['shaft']['d_base'] - clean['shaft']['d_base']) < .01

def _lattice_cloud(rng, centre=(0., 0.)):
    """Three thin legs closing in from a 3 m triangle at the ground to 1 m at 15 m: not a monopole."""
    import numpy as np
    parts = []
    for k in range(3):
        a = np.radians(90 + 120 * k); u = np.array([np.cos(a), np.sin(a)]); z = rng.uniform(0, 15, 20000)
        r = 1.73 + (0.58 - 1.73) * z / 15; th = rng.uniform(0, 2 * np.pi, len(z))
        parts.append(np.c_[np.asarray(centre) + np.outer(r, u) + .05 * np.c_[np.cos(th), np.sin(th)], z])
    n = 25000; rr = 6 * np.sqrt(rng.uniform(0, 1, n)); th = rng.uniform(0, 2 * np.pi, n)
    parts.append(np.c_[np.asarray(centre) + np.c_[rr * np.cos(th), rr * np.sin(th)], np.zeros(n)])
    P = np.vstack(parts) + rng.normal(0, .007, (sum(len(p) for p in parts), 3)); return P, np.full((len(P), 3), 150, np.uint8)

def test_structure_fit_half_scanned_is_partial():
    """Seen from one side only: still measured, but flagged, and its lean is not trusted."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    r = sf.fit(*_pole_cloud(np.random.default_rng(7), scanned_deg=150), seeds=[(0, 0)])[0]
    assert r['status'] == 'partial' and r['params']['lean']['uncertain'] and r['note']
    assert abs(r['params']['shaft']['d_base'] - .64) < .03

def test_structure_fit_rejects_non_monopole():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    out = sf.fit(*_lattice_cloud(np.random.default_rng(8)), seeds=[(0, 0)])
    assert len(out) == 1 and out[0]['status'] == 'failed' and 'not a monopole' in out[0]['note']

def test_structure_fit_finds_poles_without_seeds():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    rng = np.random.default_rng(9); a = _pole_cloud(rng); b = _pole_cloud(rng, centre=(15., 4.), shroud=None, height=11.)
    out = sorted(sf.fit(np.vstack([a[0], b[0]]), np.vstack([a[1], b[1]])), key=lambda r: r['xy'][0])
    assert len(out) == 2 and np.hypot(*out[0]['xy']) < .1 and np.hypot(out[1]['xy'][0] - 15, out[1]['xy'][1] - 4) < .1
    assert abs(out[1]['params']['height'] - 11.) < .05
    n = 20000; G = np.c_[rng.uniform(-10, 10, (n, 2)), rng.normal(0, .007, n)]  # ground only
    assert sf.fit(G, np.full((n, 3), 120, np.uint8)) == []

def test_structure_fit_geometry_members():
    """CAD members in the cloud's own coordinates, each naming the measured item it draws (the viewer colours changes by it)."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(10), centre=(3., -2.), collar=(11.0, .22), box=(6.4, 7.2, 60, 120, .36), cable_at=(105, 2.9, 10.5))
    P[:, 2] += 5.0  # ground 5 m up: members keep the cloud's heights
    r = sf.fit(P, C, seeds=[(3, -2)])[0]; p, G = r['params'], r['geometry']
    refs = {g['ref'] for g in G}
    assert {'shaft', 'shroud', 'collars[0]', 'attachments[0]', 'runs[0]'} <= refs
    shaft = next(g for g in G if g['ref'] == 'shaft')
    assert shaft['type'] == 'frustum' and np.allclose(shaft['p0'], [3, -2, 5], atol=.03) and abs(shaft['p1'][2] - (5 + p['shaft']['z1'])) < .01
    assert abs(shaft['r0'] - p['shaft']['d_base'] / 2) < 1e-3 and abs(shaft['r1'] - p['shaft']['d_top'] / 2) < 1e-3
    box = next(g for g in G if g['ref'] == 'attachments[0]')
    assert box['type'] == 'box' and abs(box['center'][2] - (5 + 6.8)) < .1 and abs((box['bearing'] + 180) % 360 - 180) < 8  # faces north
    assert box['center'][1] > -2 + .3  # north of the pole
    cable = next(g for g in G if g['ref'] == 'runs[0]'); assert cable['type'] == 'polyline' and len(cable['points']) >= 2

def test_structure_fit_merges_close_collars_and_duplicates():
    """Bands a few cm apart are one band (an equipment ring, not five collars); two finds of one pole are one structure."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    assert sf._merge_bands([{'z0': 9.27, 'z1': 9.33, 'projection': .2}, {'z0': 9.5, 'z1': 9.56, 'projection': .35}, {'z0': 11.0, 'z1': 11.1, 'projection': .22}]) == \
        [{'z0': 9.27, 'z1': 9.56, 'projection': .35}, {'z0': 11.0, 'z1': 11.1, 'projection': .22}]
    a = {'xy': [0, 0], 'status': 'ok', 'params': {'coverage': {'usable_slices_pct': 90}}}; b = {'xy': [.08, .05], 'status': 'partial', 'params': {'coverage': {'usable_slices_pct': 60}}}
    c = {'xy': [5, 0], 'status': 'ok', 'params': {'coverage': {'usable_slices_pct': 80}}}
    assert sf._dedupe([b, a, c]) == [a, c]

def test_structure_tables_exist():
    from sqlalchemy import inspect
    from app.database import engine
    with TestClient(app):
        names = inspect(engine).get_table_names()
    assert {'structures', 'structure_fits'} <= set(names)

# ---------- structures: fitting task, identity across surveys ----------
CRS_BNG = 'OSGB36 / British National Grid + ODN height'

def _lidar_model(db, inspection_id, origin=(381253.17, 391329.388, 32.294), crs=CRS_BNG, seeds=()):
    from app.models import Job, Model3D
    job = Job(inspection_id=inspection_id, status='completed', progress=100, stage='done'); db.add(job); db.flush()
    m = Model3D(inspection_id=inspection_id, job_id=job.id, status='completed', dense=True,
                quality={'source': 'pointcloud', 'files': {'dense_ply': 'dense/fused.ply'},
                         'pointcloud': {'origin': list(origin), 'crs': crs, 'cameras': {'structures': [{'x': origin[0] + x, 'y': origin[1] + y, 'photos': 10} for x, y in seeds]}}})
    db.add(m); db.commit(); return m.id

def _fake_fit(xy, status='ok', height=15.0, lean=4.0):
    return {'xy': list(xy), 'ground_z': -1.4, 'kind': 'monopole' if status != 'failed' else 'unknown', 'status': status, 'note': None,
            'params': {'height': height, 'lean': {'mm_per_m': lean, 'direction_deg': 90.0, 'uncertain': False}},
            'geometry': [{'type': 'frustum', 'ref': 'shaft', 'p0': [xy[0], xy[1], -1.4], 'p1': [xy[0], xy[1], 11.0], 'r0': .3, 'r1': .2}]}

def _structures_site(db, code):
    import uuid
    from app.models import Inspection, Site
    site = Site(code=f'{code}-{uuid.uuid4().hex[:8]}', name='Structures test'); db.add(site); db.flush()
    ins = [Inspection(site_id=site.id, label=f'Survey {i}') for i in (1, 2)]; db.add_all(ins); db.commit()
    return site.id, [i.id for i in ins]

def test_fit_structures_creates_and_matches_structures(monkeypatch):
    from sqlalchemy import select
    from app import tasks
    from app.database import SessionLocal
    from app.models import Model3D, Structure, StructureFit
    results = {}
    monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', lambda payload, progress=None: {'fitter_version': 'monopole-1', 'structures': results['now']})
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, i2) = _structures_site(db, 'FIT')
        m1 = _lidar_model(db, i1, seeds=[(-16, 9), (23, -12), (-2.5, .7)])
        results['now'] = [_fake_fit((23, -12)), _fake_fit((-16, 9)), _fake_fit((-2.5, .7))]
        r = client.post(f'/api/v1/models/{m1}/fit-structures'); assert r.status_code == 202
        S = {s.label: s for s in db.scalars(select(Structure).where(Structure.site_id == site_id))}
        assert sorted(S) == ['Pole A', 'Pole B', 'Pole C'] and S['Pole A'].easting < S['Pole B'].easting < S['Pole C'].easting  # west to east
        assert abs(S['Pole A'].easting - (381253.17 - 16)) < 1e-6 and S['Pole A'].crs == CRS_BNG
        client.post(f'/api/v1/models/{m1}/fit-structures')  # refit replaces this model's fits
        assert db.scalar(select(StructureFit.id).where(StructureFit.model_id == m1).order_by(StructureFit.id)) and \
            len(db.scalars(select(StructureFit).where(StructureFit.model_id == m1)).all()) == 3
        m2 = _lidar_model(db, i2, origin=(381253.17 + 10, 391329.388, 32.294))  # next survey, another origin
        results['now'] = [_fake_fit((-16 - 10 + .8, 9)), _fake_fit((40, 0))]
        client.post(f'/api/v1/models/{m2}/fit-structures')
        db.expire_all(); S = {s.label: s for s in db.scalars(select(Structure).where(Structure.site_id == site_id))}
        assert sorted(S) == ['Pole A', 'Pole B', 'Pole C', 'Pole D'] and not any(s.retired_at for s in S.values())
        fits2 = {db.get(Structure, f.structure_id).label for f in db.scalars(select(StructureFit).where(StructureFit.model_id == m2))}
        assert fits2 == {'Pole A', 'Pole D'}
        q = db.get(Model3D, m2).quality['structures_fit']; assert q['state'] == 'done' and q['found'] == 2

def test_fit_structures_refuses_photo_models_and_records_failures(monkeypatch):
    from app import tasks
    from app.database import SessionLocal
    from app.models import Model3D
    def broken(payload, progress=None): raise RuntimeError('cloud file missing')
    monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', broken)
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, _) = _structures_site(db, 'FITX')
        photo = Model3D(inspection_id=i1, status='completed', quality={}); db.add(photo); db.commit()
        r = client.post(f'/api/v1/models/{photo.id}/fit-structures'); assert r.status_code == 400 and 'dense' in r.json()['detail']  # photo models: dense ones only
        m = _lidar_model(db, i1); client.post(f'/api/v1/models/{m}/fit-structures')
        db.expire_all(); mm = db.get(Model3D, m); st = mm.quality['structures_fit']
        assert st['state'] == 'failed' and 'cloud file missing' in st['error'] and mm.status == 'completed'

def test_fit_structures_worker_reads_the_model_cloud():
    """The worker side: the model's fused.ply (float32, colours) in, plain JSON-ready structures out."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    import json
    from app import reconstruct, tasks
    P, C = _pole_cloud(np.random.default_rng(11), centre=(2., 1.))
    path = reconstruct.RECON_DIR / 'fit_test_1' / 'dense' / 'fused.ply'; path.parent.mkdir(parents=True, exist_ok=True)
    reconstruct.write_ply(path, P.astype(np.float32), C)
    out = tasks.fit_structures({'cloud': 'fit_test_1/dense/fused.ply', 'seeds': [[2, 1]]})
    json.dumps(out)  # no numpy left in it
    from app.structure_fit import FITTER_VERSION
    assert out['fitter_version'] == FITTER_VERSION and len(out['structures']) == 1 and abs(out['structures'][0]['params']['height'] - 15.2) < .05

# ---------- structures: what counts as a change between two surveys ----------
def _params(**over):
    import copy
    p = {'height': 15.6, 'shaft': {'z0': 0, 'z1': 13.2, 'd_base': .638, 'd_top': .394},
         'lean': {'mm_per_m': 4.0, 'direction_deg': 100.0, 'uncertain': False}, 'shroud': {'z0': 13.2, 'z1': 15.2, 'd': 1.17},
         'collars': [{'z0': 9.27, 'z1': 10.1, 'projection': .34}, {'z0': 11.52, 'z1': 13.1, 'projection': .25}],
         'attachments': [{'kind': 'box', 'z0': 8.8, 'z1': 10.4, 'bearing0': 270, 'bearing1': 342, 'depth': .39}],
         'runs': [{'kind': 'cable', 'bearing': 345, 'z0': 2.9, 'z1': 11.3, 'offset': .1}]}
    p = copy.deepcopy(p)
    for k, v in over.items():
        tgt = p; *path, last = k.split('__')
        for part in path: tgt = tgt[part]
        tgt[last] = v
    return p

def _kinds(changes): return {(c['item'], c['kind']) for c in changes}

def test_structure_compare_same_survey_has_no_changes():
    from app.structure_compare import compare
    assert compare(_params(), _params()) == []

def test_structure_compare_thresholds():
    from app.structure_compare import compare
    assert compare(_params(), _params(height=15.6 + .049)) == []
    c = compare(_params(), _params(height=15.6 + .051)); assert _kinds(c) == {('height', 'changed')}
    assert c[0]['delta'] == pytest.approx(.051) and c[0]['unit'] == 'm' and c[0]['threshold'] == .05 and c[0]['ref'] == 'shroud'
    assert compare(_params(), _params(shaft__d_base=.638 + .019)) == []
    assert _kinds(compare(_params(), _params(shaft__d_top=.394 - .021))) == {('shaft.d_top', 'changed')}
    assert compare(_params(), _params(lean__mm_per_m=5.4)) == []
    assert _kinds(compare(_params(), _params(lean__mm_per_m=5.6))) == {('lean.mm_per_m', 'changed')}
    assert compare(_params(), _params(lean__direction_deg=119)) == []
    assert _kinds(compare(_params(), _params(lean__direction_deg=121))) == {('lean.direction_deg', 'changed')}
    small = _params(lean__mm_per_m=1.5); assert compare(small, _params(lean__mm_per_m=1.5, lean__direction_deg=200)) == []  # too small to have a direction
    assert compare(_params(), _params(shroud__z0=13.29)) == []
    assert _kinds(compare(_params(), _params(shroud__z1=15.31))) == {('shroud.z1', 'changed')}
    assert _kinds(compare(_params(), _params(shroud__d=1.21))) == {('shroud.d', 'changed')}
    assert _kinds(compare(_params(), _params(shroud=None))) == {('shroud', 'removed')}

def test_structure_compare_uncertain_lean_is_not_comparable():
    from app.structure_compare import compare
    c = compare(_params(lean__uncertain=True), _params(lean__mm_per_m=9.0))
    assert _kinds(c) == {('lean', 'not_comparable')} and c[0]['previous'] is None and c[0]['current'] is None

def test_structure_compare_collars_attachments_and_runs():
    from app.structure_compare import compare
    moved = _params(collars=[{'z0': 9.27 + .14, 'z1': 10.2, 'projection': .3}, {'z0': 11.52, 'z1': 13.1, 'projection': .25}])
    assert compare(_params(), moved) == []  # within 0.15 m: the same collar
    c = compare(_params(), _params(collars=[{'z0': 9.27 + .16, 'z1': 10.2, 'projection': .3}, {'z0': 11.52, 'z1': 13.1, 'projection': .25}]))
    assert _kinds(c) == {('collar', 'added'), ('collar', 'removed')}
    assert {x['ref'] for x in c if x['kind'] == 'added'} == {'collars[0]'} and {x['previous_ref'] for x in c if x['kind'] == 'removed'} == {'collars[0]'}
    turned = _params(attachments=[{'kind': 'box', 'z0': 8.8, 'z1': 10.4, 'bearing0': 285, 'bearing1': 357, 'depth': .39}])  # middle 15 deg round
    assert compare(_params(), turned) == []
    c = compare(_params(), _params(attachments=[]) | {'attachments': [{'kind': 'box', 'z0': 6.0, 'z1': 7.0, 'bearing0': 270, 'bearing1': 342, 'depth': .3}]})
    assert _kinds(c) == {('attachment', 'added'), ('attachment', 'removed')}
    c = compare(_params(), _params(runs=[{'kind': 'cable', 'bearing': 345 + 25, 'z0': 2.9, 'z1': 11.3, 'offset': .1}]))
    assert _kinds(c) == {('run', 'added'), ('run', 'removed')}
    assert compare(_params(), _params(runs=[{'kind': 'pegs', 'bearing': 355, 'z0': 2.9, 'z1': 11.3, 'offset': .1}])) == []  # pegs vs cable is not a change

# ---------- structures: read API (previous survey, changes, CSV, rename) ----------
def _history(db, origins=((381253.17, 391329.388, 32.294),) * 3, crs=(CRS_BNG,) * 3, versions=('monopole-1',) * 3):
    """Site with survey I1 (older: model a), I2 (models b1 then b2, a rebuild); structure S in all three, T only in I1."""
    from datetime import timedelta
    from app.models import Inspection, Structure, StructureFit
    site_id, (i1, i2) = _structures_site(db, 'HIST')
    db.get(Inspection, i1).created_at = now_utc() - timedelta(days=60); db.commit()
    a = _lidar_model(db, i1, origin=origins[0], crs=crs[0]); b1 = _lidar_model(db, i2, origin=origins[1], crs=crs[1]); b2 = _lidar_model(db, i2, origin=origins[2], crs=crs[2])
    S = Structure(site_id=site_id, label='Pole A', easting=381237.0, northing=391338.6, crs=CRS_BNG); T = Structure(site_id=site_id, label='Pole B', easting=381276.0, northing=391317.0, crs=CRS_BNG)
    db.add_all([S, T]); db.flush()
    geo = [{'type': 'frustum', 'ref': 'shaft', 'p0': [0.0, 0.0, 0.0], 'p1': [0.0, 0.0, 13.2], 'r0': .32, 'r1': .2}]
    for model, ins, p, v in ((a, i1, _params(), versions[0]), (b1, i2, _params(height=99.0), versions[1]), (b2, i2, _params(height=15.7, collars=[]), versions[2])):
        db.add(StructureFit(structure_id=S.id, model_id=model, inspection_id=ins, fitter_version=v, status='ok', params=p, geometry=geo))
    db.add(StructureFit(structure_id=T.id, model_id=a, inspection_id=i1, fitter_version=versions[0], status='ok', params=_params(), geometry=geo))
    db.commit(); return site_id, (i1, i2), (a, b1, b2), (S.id, T.id)

def now_utc():
    from app.models import now
    return now()

def test_model_structures_previous_survey():
    from app.database import SessionLocal
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, i2), (a, b1, b2), (s, t) = _history(db)
        v = client.get(f'/api/v1/models/{b2}/structures').json()
        assert [x['structure']['label'] for x in v['structures']] == ['Pole A']
        x = v['structures'][0]; assert x['previous']['model_id'] == a and x['previous']['inspection_id'] == i1  # never the rebuild b1
        assert {(c['item'], c['kind']) for c in x['changes']} == {('height', 'changed'), ('collar', 'removed')}
        assert [n['structure']['label'] for n in v['not_found']] == ['Pole B']  # in the earlier survey, not in this one
        v1 = client.get(f'/api/v1/models/{a}/structures').json()
        assert all(x['previous'] is None and 'no earlier survey' in x['previous_reason'] for x in v1['structures'])

def test_model_structures_other_fitter_version_is_not_compared():
    from app.database import SessionLocal
    with TestClient(app) as client, SessionLocal() as db:
        *_, (a, b1, b2), _ = _history(db, versions=('monopole-0', 'monopole-1', 'monopole-1'))
        x = client.get(f'/api/v1/models/{b2}/structures').json()['structures'][0]
        assert x['previous'] is None and 'refit' in x['previous_reason'].lower() and x['changes'] == []

def test_model_structures_previous_geometry_shift():
    from app.database import SessionLocal
    o = (381253.17, 391329.388, 32.294); o2 = (o[0] - 10, o[1] + 5, o[2] - 1)
    with TestClient(app) as client, SessionLocal() as db:
        *_, (a, b1, b2), _ = _history(db, origins=(o, o2, o2))
        prev = client.get(f'/api/v1/models/{b2}/structures').json()['structures'][0]['previous']
        assert prev['geometry'][0]['p0'] == pytest.approx([10, -5, 1]) and prev['geometry'][0]['p1'] == pytest.approx([10, -5, 14.2])
    with TestClient(app) as client, SessionLocal() as db:
        *_, (a, b1, b2), _ = _history(db, crs=('WGS 84 / UTM zone 30N', CRS_BNG, CRS_BNG))
        x = client.get(f'/api/v1/models/{b2}/structures').json()['structures'][0]
        assert x['previous']['geometry'] is None and 'coordinate system' in x['previous_reason'] and x['changes']

def test_structure_changes_csv_and_site_list():
    import csv, io
    from app.database import SessionLocal
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, i2), _, _ = _history(db)
        rows = list(csv.DictReader(io.StringIO(client.get(f'/api/v1/sites/{site_id}/structure-changes.csv').text)))
        assert {(r['structure'], r['item'], r['kind']) for r in rows} == {('Pole A', 'height', 'changed'), ('Pole A', 'collar', 'removed'), ('Pole B', 'structure', 'not_found')}
        assert all(r['inspection_id'] == str(i2) and r['previous_inspection_id'] == str(i1) for r in rows)
        L = {x['label']: x for x in client.get(f'/api/v1/sites/{site_id}/structures').json()}
        assert L['Pole A']['latest']['inspection_id'] == i2 and L['Pole A']['latest']['changes'] == 3 and L['Pole B']['latest']['inspection_id'] == i1

def test_structure_rename_and_retire():
    from app.database import SessionLocal
    with TestClient(app) as client, SessionLocal() as db:
        site_id, _, _, (s, t) = _history(db)
        assert client.patch(f'/api/v1/structures/{s}', json={'label': 'North mast'}).json()['label'] == 'North mast'
        assert client.patch(f'/api/v1/structures/{t}', json={'retired': True}).json()['retired_at']
        L = {x['label']: x for x in client.get(f'/api/v1/sites/{site_id}/structures').json()}
        assert set(L) == {'North mast', 'Pole B'} and L['Pole B']['retired_at']
        assert client.patch(f'/api/v1/structures/{t}', json={'label': ''}).status_code == 422

def test_structure_endpoints_roles():
    from app.auth import required_permission as need
    assert need('/api/v1/models/27/fit-structures', 'POST') == 'inspect' and need('/api/v1/structures/3', 'PATCH') == 'inspect'
    assert need('/api/v1/models/27/structures', 'GET') is None and need('/api/v1/sites/1/structure-changes.csv', 'GET') is None

def test_structure_fit_does_not_depend_on_the_seed():
    """Another survey's photos sit elsewhere, so its seed does too: the measurement must not move with it (false changes)."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(12), collar=(11.0, .22), box=(6.4, 7.2, 60, 120, .36))
    fits = [sf.fit(P, C, seeds=[s])[0]['params'] for s in ((0, 0), (.35, -.2), (-.3, .3))]
    for f in fits[1:]:
        assert abs(f['shaft']['d_base'] - fits[0]['shaft']['d_base']) < .003 and abs(f['lean']['mm_per_m'] - fits[0]['lean']['mm_per_m']) < .3
        assert abs(f['height'] - fits[0]['height']) < .01 and len(f['collars']) == len(fits[0]['collars']) and len(f['attachments']) == len(fits[0]['attachments'])


def test_structure_fit_sector_antennas():
    """An open head (TWR-001's poles): three panels on a thin mast with rails between them, not a closed shroud. Found by
    where they sit round the mast; drawn facing straight out at a standard size (their real facing is not measured)."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    ants = [(30, 13.2, 15.5, .45, .2, .5), (150, 13.2, 15.5, .45, .2, .5), (270, 13.3, 15.6, .45, .2, .5)]
    r = sf.fit(*_pole_cloud(np.random.default_rng(13), height=15.6, shroud=None, antennas=ants, rails=(13.5, 14.1, 14.7)), seeds=[(0, 0)])[0]
    p = r['params']; A = sorted(p['antennas'], key=lambda a: a['bearing'])
    assert p['shroud'] is None and p['head']['kind'] == 'antennas' and abs(p['head']['z0'] - 13.2) < .15 and len(A) == 3
    for a, (az, z0, z1, w, d, dist) in zip(A, ants):
        assert abs((a['bearing'] - az + 180) % 360 - 180) < 3 and abs(a['z0'] - z0) < .1 and abs(a['z1'] - z1) < .1
        assert abs(a['distance'] - dist) < .08 and a['facing'] == 'assumed_radial'
    assert len(p['head']['rails']) == 3 and all(abs(x - y) < .1 for x, y in zip(p['head']['rails'], (13.5, 14.1, 14.7)))
    assert abs(p['shaft']['z1'] - 13.2) < .2 and not p['collars'] and not p['attachments'] and abs(p['head']['mast_d'] - .18) < .03
    boxes = [g for g in r['geometry'] if g['ref'].startswith('antennas[')]; assert len(boxes) == 3 and all(g['type'] == 'box' for g in boxes)
    assert any(g['ref'] == 'head' and g['type'] == 'frustum' for g in r['geometry'])  # the mast through the head

def test_structure_fit_two_panels_per_sector_count_as_one():
    """Two panels side by side in a sector are one sector antenna (one lobe) until panels are told apart."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    ants = [(az + off, 13.0, 15.2, .3, .15, .55) for az in (0, 120, 240) for off in (-19, 19)]
    p = sf.fit(*_pole_cloud(np.random.default_rng(14), height=15.4, shroud=None, antennas=ants), seeds=[(0, 0)])[0]['params']
    assert len(p['antennas']) == 3 and all(min(abs((a['bearing'] - s + 180) % 360 - 180) for s in (0, 120, 240)) < 5 for a in p['antennas'])

def test_structure_fit_closed_shroud_has_no_antennas():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    p = sf.fit(*_pole_cloud(np.random.default_rng(15)), seeds=[(0, 0)])[0]['params']
    assert p['head']['kind'] == 'shroud' and p['antennas'] == [] and p['shroud'] and abs(p['shroud']['d'] - 1.18) < .05

def test_structure_compare_antennas():
    import copy
    from app.structure_compare import compare
    ants = [{'bearing': 30.0, 'distance': .5, 'z0': 13.2, 'z1': 15.5, 'width': .45, 'depth': .2, 'facing': 'assumed_radial'},
            {'bearing': 150.0, 'distance': .5, 'z0': 13.2, 'z1': 15.5, 'width': .45, 'depth': .2, 'facing': 'assumed_radial'}]
    head = {'z0': 13.2, 'z1': 15.5, 'kind': 'antennas', 'rails': [], 'mast_d': .18}
    def with_ants(*mods):
        a = copy.deepcopy(ants)
        for i, k, v in mods: a[i][k] = v
        return _params(shroud=None, head=head, antennas=a)
    base = with_ants()
    assert compare(base, with_ants((0, 'bearing', 34.9))) == []
    c = compare(base, with_ants((0, 'bearing', 35.1))); assert _kinds(c) == {('antenna.bearing', 'changed')} and c[0]['ref'] == 'antennas[0]' and c[0]['unit'] == 'deg'
    assert compare(base, with_ants((1, 'z0', 13.34))) == []
    assert _kinds(compare(base, with_ants((1, 'z0', 13.36)))) == {('antenna.z0', 'changed')}
    c = compare(base, with_ants((1, 'bearing', 200.0))); assert _kinds(c) == {('antenna', 'added'), ('antenna', 'removed')}  # 50 deg on: another antenna
    c = compare(base, _params(shroud=None, head=head, antennas=ants[:1])); assert _kinds(c) == {('antenna', 'removed')} and c[0]['previous_ref'] == 'antennas[1]'

def _brg_diff(a, b): return abs((a - b + 180) % 360 - 180)

def test_structure_fit_ladder():
    """A climbing ladder (two rails, rungs every 30 cm) is one ladder, not a cable run along it (TWR-001's were cables)."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    p = sf.fit(*_pole_cloud(np.random.default_rng(20), ladder=(190, .3, 11.5, .42, .17, .30)), seeds=[(0, 0)])[0]['params']
    assert len(p['ladders']) == 1; L = p['ladders'][0]
    assert _brg_diff(L['bearing'], 190) < 5 and abs(L['z0'] - .3) < .15 and abs(L['z1'] - 11.5) < .15
    assert abs(L['width'] - .42) < .08 and abs(L['offset'] - .17) < .05 and abs(L['rung_pitch'] - .30) < .03
    assert not [r for r in p['runs'] if _brg_diff(r['bearing'], 190) < 20] and not p['attachments']

def test_structure_fit_cable_is_not_a_ladder():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    p = sf.fit(*_pole_cloud(np.random.default_rng(21), cable_at=(105, 2.9, 10.5), pegs_at=(260, .5, 10.5, .30)), seeds=[(0, 0)])[0]['params']
    assert p['ladders'] == [] and {r['kind'] for r in p['runs']} == {'pegs', 'cable'}

def test_structure_fit_ladder_into_open_head():
    """TWR-001's pole C: the ladder carries on up between the antennas to the top."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    ants = [(30, 13.0, 15.2, .45, .2, .55), (150, 13.0, 15.2, .45, .2, .55), (270, 13.0, 15.2, .45, .2, .55)]
    p = sf.fit(*_pole_cloud(np.random.default_rng(22), height=15.4, shroud=None, antennas=ants, ladder=(210, .3, 15.0, .42, .17, .30)), seeds=[(0, 0)])[0]['params']
    assert len(p['ladders']) == 1 and abs(p['ladders'][0]['z1'] - 15.0) < .2 and _brg_diff(p['ladders'][0]['bearing'], 210) < 5
    assert len(p['antennas']) == 3

def test_structure_fit_rru_ring():
    """TWR-001's pole A: a ring of RRUs just under the antennas is RRUs, one per unit, not a collar."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    ants = [(30, 13.2, 15.4, .45, .2, .55), (150, 13.2, 15.4, .45, .2, .55), (270, 13.2, 15.4, .45, .2, .55)]
    rrus = [(b, 12.0, 12.5, .25, .2) for b in range(10, 360, 60)]
    p = sf.fit(*_pole_cloud(np.random.default_rng(23), height=15.6, shroud=None, antennas=ants, rrus=rrus), seeds=[(0, 0)])[0]['params']
    assert len(p['rrus']) == 6 and all(min(_brg_diff(r['bearing'], b) for b in range(10, 360, 60)) < 5 for r in p['rrus'])
    assert all(abs(r['z0'] - 12.0) < .1 and abs(r['z1'] - 12.5) < .1 and abs(r['width'] - .25) < .08 and abs(r['depth'] - .2) < .06 for r in p['rrus'])
    assert not [c for c in p['collars'] if c['z1'] > 11.9 and c['z0'] < 12.6] and not p['attachments']

def test_structure_fit_single_rrus_and_boxes():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    p = sf.fit(*_pole_cloud(np.random.default_rng(24), rrus=[(40, 10.8, 11.3, .3, .2), (200, 10.8, 11.3, .3, .2)], box=(6.4, 7.2, 40, 120, .36)), seeds=[(0, 0)])[0]['params']
    assert sorted(round(r['bearing'] / 10) * 10 for r in p['rrus']) == [40, 200]
    assert len(p['attachments']) == 1 and abs(p['attachments'][0]['z0'] - 6.4) < .1  # 0.8 m wide: a box, not an RRU

def test_structure_fit_collar_is_not_rrus():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    p = sf.fit(*_pole_cloud(np.random.default_rng(25), collar=(11.0, .22)), seeds=[(0, 0)])[0]['params']
    assert p['rrus'] == [] and len(p['collars']) == 1

def test_structure_fit_rrus_behind_antennas():
    """TWR-001's pole C: an RRU behind each antenna, inside the open head."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    ants = [(30, 13.2, 15.4, .45, .2, .65), (150, 13.2, 15.4, .45, .2, .65), (270, 13.2, 15.4, .45, .2, .65)]
    rrus = [(b, 13.7, 14.2, .25, .15, .33) for b in (30, 150, 270)]
    p = sf.fit(*_pole_cloud(np.random.default_rng(26), height=15.6, shroud=None, antennas=ants, rrus=rrus), seeds=[(0, 0)])[0]['params']
    assert len(p['antennas']) == 3 and len(p['rrus']) == 3
    for r in sorted(p['rrus'], key=lambda r: r['bearing']):
        assert min(_brg_diff(r['bearing'], b) for b in (30, 150, 270)) < 6 and abs(r['distance'] - .33) < .06 and abs(r['z0'] - 13.7) < .1 and abs(r['z1'] - 14.2) < .1

def test_structure_fit_cabinet():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    p = sf.fit(*_pole_cloud(np.random.default_rng(30), cabinets=[(-3, 2, 1.5, 2.0, 2.5, 33)], ground_r=10), seeds=[(0, 0)])[0]['params']
    assert len(p['cabinets']) == 1; c = p['cabinets'][0]
    assert np.hypot(c['center'][0] + 3, c['center'][1] - 2) < .1 and abs(c['size'][0] - 1.5) < .12 and abs(c['size'][1] - 2.0) < .12 and abs(c['size'][2] - 2.5) < .1
    assert _brg_diff(c['yaw'] % 180, 33) < 5 or _brg_diff(c['yaw'] % 180 + 180, 33) < 5

def test_structure_fit_bush_is_not_a_cabinet():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P, C = _pole_cloud(np.random.default_rng(31), ground_r=10)
    g = np.random.default_rng(32); n = 30000; xy = g.normal(0, .5, (n, 2)); top = 2.2 * (1 - (np.hypot(*xy.T) / 1.4) ** 2)  # a dome-shaped bush, brown in shadow
    keep = top > .4; B = np.c_[[4, -3] + xy[keep], g.uniform(.3, 1, keep.sum()) * top[keep]]; n = keep.sum()
    p = sf.fit(np.vstack([P, B]), np.vstack([C, np.tile(np.array([90, 80, 70], np.uint8), (n, 1))]), seeds=[(0, 0)])[0]['params']
    assert p['cabinets'] == []

def test_structure_fit_cabinet_goes_to_the_nearer_pole():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    P1, C1 = _pole_cloud(np.random.default_rng(34), ground_r=8)
    P2, C2 = _pole_cloud(np.random.default_rng(35), ground_r=8, centre=(12., 0.), cabinets=[(-3, 1, 0.8, 1.2, 1.6, 0)])
    out = sf.fit(np.vstack([P1, P2]), np.vstack([C1, C2]), seeds=[(0, 0), (12, 0)])
    assert out[0]['params']['cabinets'] == [] and len(out[1]['params']['cabinets']) == 1
    assert np.hypot(out[1]['params']['cabinets'][0]['center'][0] + 3, out[1]['params']['cabinets'][0]['center'][1] - 1) < .1

def test_structure_fit_new_members_and_version():
    """Ladders (two rails and the rungs), RRUs and cabinets are drawn; each member names its item."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    assert sf.FITTER_VERSION.startswith('monopole-')  # monopole-3 added these; see test_structure_fit_photogrammetry_noise
    cloud = _pole_cloud(np.random.default_rng(36), ladder=(190, .3, 11.5, .42, .17, .30), rrus=[(40, 10.8, 11.3, .3, .2)],
                        cabinets=[(-3, 2, 1.0, 1.5, 1.8, 20)], ground_r=10)
    r = sf.fit(*cloud, seeds=[(0, 0)])[0]; p, G = r['params'], r['geometry']
    lad = [g for g in G if g['ref'] == 'ladders[0]']; L = p['ladders'][0]
    assert all(g['type'] == 'polyline' for g in lad) and len(lad) >= 2 + int((L['z1'] - L['z0']) / L['rung_pitch']) - 1
    rails = sorted((g for g in lad if abs(g['points'][0][2] - g['points'][-1][2]) > 5), key=lambda g: g['points'][0][0]); assert len(rails) == 2
    assert abs(np.hypot(*np.subtract(rails[0]['points'][0][:2], rails[1]['points'][0][:2])) - L['width']) < .02
    rru = [g for g in G if g['ref'] == 'rrus[0]']; assert len(rru) == 1 and rru[0]['type'] == 'box'
    cab = [g for g in G if g['ref'] == 'cabinets[0]']; c = p['cabinets'][0]
    assert len(cab) == 1 and cab[0]['type'] == 'box' and abs(cab[0]['center'][2] - (r['ground_z'] + c['size'][2] / 2)) < .02
    assert np.hypot(cab[0]['center'][0] - r['xy'][0] - c['center'][0], cab[0]['center'][1] - r['xy'][1] - c['center'][1]) < .01
    again = sf.fit(*cloud, seeds=[(0, 0)])[0]; assert again['params'] == p and again['geometry'] == G

def test_structure_compare_ladders_rrus_cabinets():
    import copy
    from app.structure_compare import compare
    items = {'ladders': [{'bearing': 190.0, 'z0': .3, 'z1': 11.5, 'width': .42, 'offset': .17, 'rung_pitch': .3}],
             'rrus': [{'bearing': 40.0, 'distance': .35, 'z0': 12.5, 'z1': 13.0, 'width': .15, 'depth': .35},
                      {'bearing': 160.0, 'distance': .35, 'z0': 12.5, 'z1': 13.0, 'width': .15, 'depth': .35}],
             'cabinets': [{'center': [-3.0, 2.0], 'size': [1.0, 1.5, 1.8], 'yaw': 20.0}]}
    def p(*mods):
        it = copy.deepcopy(items)
        for key, i, k, v in mods: it[key][i][k] = v
        return _params(**it)
    base = p(); assert compare(base, p()) == []
    assert compare(base, p(('ladders', 0, 'z1', 11.79))) == []
    c = compare(base, p(('ladders', 0, 'z1', 11.81))); assert _kinds(c) == {('ladder.z1', 'changed')} and c[0]['ref'] == 'ladders[0]'
    c = compare(base, _params(**{**items, 'ladders': []})); assert _kinds(c) == {('ladder', 'removed')} and c[0]['previous_ref'] == 'ladders[0]'
    assert compare(base, p(('rrus', 0, 'bearing', 44.9))) == []
    assert _kinds(compare(base, p(('rrus', 0, 'bearing', 45.1)))) == {('rru.bearing', 'changed')}
    assert compare(base, p(('rrus', 1, 'z0', 12.64))) == []
    assert _kinds(compare(base, p(('rrus', 1, 'z0', 12.66)))) == {('rru.z0', 'changed')}
    c = compare(base, _params(**{**items, 'rrus': items['rrus'][:1]})); assert _kinds(c) == {('rru', 'removed')} and c[0]['previous_ref'] == 'rrus[1]'
    assert _kinds(compare(_params(**{**items, 'rrus': items['rrus'][:1]}), base)) == {('rru', 'added')}
    assert compare(base, p(('cabinets', 0, 'center', [-3.29, 2.0]))) == []
    c = compare(base, p(('cabinets', 0, 'center', [-3.0, 2.31]))); assert _kinds(c) == {('cabinet.center', 'changed')} and abs(c[0]['delta'] - .31) < .005
    assert compare(base, p(('cabinets', 0, 'size', [1.14, 1.5, 1.8]))) == []
    assert _kinds(compare(base, p(('cabinets', 0, 'size', [1.0, 1.5, 1.96])))) == {('cabinet.height', 'changed')}
    c = compare(base, p(('cabinets', 0, 'center', [-1.0, 2.0]))); assert _kinds(c) == {('cabinet', 'added'), ('cabinet', 'removed')}  # 2 m away: another cabinet
    assert compare(_params(), base) and all(x['kind'] == 'added' for x in compare(_params(), base))  # a monopole-2 fit had none of these lists

def test_model_structures_photo_confirmation():
    """Photo detections placed in 3D on the same model confirm what the fitter found (rejected ones do not)."""
    import numpy as np
    from app.database import SessionLocal
    from app.models import Model3D, RegistrationCandidate, Structure, StructureFit
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, _) = _structures_site(db, 'PHOTO'); mid = _lidar_model(db, i1)
        M = np.eye(4); M[:3, :3] = .5 * np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]); M[:3, 3] = [1.0, -5.0, 2.0]  # metres, Z up -> viewer, Y up
        m = db.get(Model3D, mid); m.quality = {**m.quality, 'transform': M.tolist()}
        S = Structure(site_id=site_id, label='Pole A', easting=381253.17, northing=391329.388, crs=CRS_BNG); db.add(S); db.flush()
        params = _params(rrus=[{'bearing': 40.0, 'distance': .35, 'z0': 12.5, 'z1': 13.0, 'width': .15, 'depth': .35}],
                         cabinets=[{'center': [-3.0, 2.0], 'size': [1.0, 1.5, 1.8], 'yaw': 20.0}],
                         ladders=[{'bearing': 190.0, 'z0': .3, 'z1': 11.5, 'width': .42, 'offset': .17, 'rung_pitch': .3}])
        geo = [{'type': 'box', 'ref': 'rrus[0]', 'center': [.22, .27, 11.35], 'bearing': 40.0, 'size': [.15, .35, .5]},
               {'type': 'box', 'ref': 'cabinets[0]', 'center': [-3.0, 2.0, -.5], 'bearing': 20.0, 'size': [1.0, 1.5, 1.8]},
               {'type': 'polyline', 'ref': 'ladders[0]', 'points': [[-.05, -.5, -1.1], [-.05, -.5, 10.1]]}]
        db.add(StructureFit(structure_id=S.id, model_id=mid, inspection_id=i1, fitter_version='monopole-3', status='ok', params=params, geometry=geo))
        def at(p, cls, status='needs_review', n=7):  # a candidate at local metres p, stored as the viewer stores it
            v = M @ [*p, 1.0]; db.add(RegistrationCandidate(model_id=mid, inspection_id=i1, site_id=site_id, class_name=cls, x=v[0], y=v[2], z=v[1], confidence=.8,
                                                             status=status, evidence_count=n, media_count=3, point_count=50, spread=.1))
        at([.3, .2, 11.5], 'rru'); at([-3.2, 2.3, -.3], 'cabinets', status='rejected'); at([0.0, -.45, 5.0], 'ladder', n=4); at([5.0, 5.0, 3.0], 'rru', n=2)
        db.commit()
        p = client.get(f'/api/v1/models/{mid}/structures').json()['structures'][0]['fit']['params']
        assert p['rrus'][0]['type'] == {'source': 'photos', 'detections': 7}
        assert p['cabinets'][0]['type'] == {'source': 'shape', 'detections': 0}  # only a rejected detection there
        assert p['ladders'][0]['type'] == {'source': 'photos', 'detections': 4}
        assert 'type' not in db.get(StructureFit, db.query(StructureFit).filter_by(model_id=mid).one().id).params['rrus'][0]  # not stored
        m = db.get(Model3D, mid); m.quality = {k: v for k, v in m.quality.items() if k != 'transform'}; db.commit()
        p = client.get(f'/api/v1/models/{mid}/structures').json()['structures'][0]['fit']['params']
        assert p['rrus'][0]['type']['source'] == 'shape'

# ---------- Generate CAD from any point cloud: scale and map placement of photo models ----------
def test_scale_estimate_keeps_rotation_and_translation():
    import math, numpy as np
    from app import scale
    cams, pos = _synthetic_flight()
    s = scale.estimate(cams, {c['name']: p for c, p in zip(cams, pos)})
    lat0, lon0 = s['ref']['lat'], s['ref']['lon']; k = math.cos(math.radians(lat0))
    enu = np.array([[math.radians(p['lon'] - lon0) * 6378137.0 * k, math.radians(p['lat'] - lat0) * 6378137.0, p['alt']] for p in pos])
    got = s['m_per_unit'] * np.asarray([c['center'] for c in cams]) @ np.asarray(s['rotation']).T + s['translation']
    assert np.abs(got - enu).max() < .05 and s['residual_rms_m'] < .02

def test_scale_georef_places_cameras_in_the_site_crs(monkeypatch):
    np = pytest.importorskip('numpy'); pytest.importorskip('pyproj')
    from pyproj import CRS, Transformer
    from app import scale, photo_pose
    monkeypatch.setattr(photo_pose, 'grid_transformer', lambda crs: Transformer.from_crs('EPSG:4979', crs, always_xy=True))  # no grid download in tests
    cams, pos = _synthetic_flight(); bng = 'OSGB36 / British National Grid + ODN height'
    g = scale.georef(cams, {c['name']: p for c, p in zip(cams, pos)}, bng)
    t = Transformer.from_crs('EPSG:4979', CRS.from_user_input(bng), always_xy=True)
    want = np.array([t.transform(p['lon'], p['lat'], p['alt']) for p in pos]); M = np.asarray(g['matrix'])
    got = (M @ np.c_[[c['center'] for c in cams], np.ones(len(cams))].T).T[:, :3]
    assert np.abs(got - want).max() < .05 and g['usable'] and g['crs'] == bng and g['rtk'] and g['cameras'] == 12
    rng = np.random.default_rng(4); noisy = [{**p, 'lat': p['lat'] + rng.normal(0, 3e-5), 'lon': p['lon'] + rng.normal(0, 3e-5)} for p in pos]  # ~3 m GPS
    g = scale.georef(cams, {c['name']: p for c, p in zip(cams, noisy)}, bng)
    assert not g['usable'] and 'too uncertain' in g['note']
    assert scale.georef(cams, {c['name']: p for c, p in zip(cams, pos)})['crs'].startswith('WGS 84 / UTM zone 30N')  # no site CRS: UTM

def test_model_georef_task(monkeypatch):
    pytest.importorskip('pyproj')
    from fastapi import HTTPException
    from pyproj import Transformer
    from app import tasks, photo_pose
    monkeypatch.setattr(photo_pose, 'grid_transformer', lambda crs: Transformer.from_crs('EPSG:4979', crs, always_xy=True))
    cams, pos = _synthetic_flight()
    monkeypatch.setattr(tasks, '_cams_positions', lambda work, keys: (cams, {c['name']: p for c, p in zip(cams, pos)}))
    out = tasks.COMPUTE['model_georef']({'work': '4_7', 'photos': [], 'crs': 'OSGB36 / British National Grid + ODN height'})
    assert abs(out['scale']['m_per_unit'] - 7.5) < .01 and out['georef']['usable']
    monkeypatch.setattr(tasks, '_cams_positions', lambda work, keys: (cams[:2], {}))
    with pytest.raises(HTTPException) as e: tasks.model_georef({'work': '4_7', 'photos': [], 'crs': None})
    assert e.value.status_code == 422 and 'GPS position' in e.value.detail

def _photo_model(db, inspection_id, dense=True, scale=None, georef=None):
    """A completed COLMAP model (photos) with an identity viewer transform."""
    from app.models import Job, Model3D
    job = Job(inspection_id=inspection_id, status='completed', progress=100, stage='done'); db.add(job); db.flush()
    files = {'sparse_ply': 'sparse.ply', 'web_points': 'web/points.ply', 'web_cameras': 'web/cameras.json', **({'dense_ply': 'dense/fused.ply'} if dense else {})}
    q = {'files': files, 'dense': dense, 'registered_images': 120, 'dense_points': 5_000_000 if dense else None, 'transform': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
         **({'scale': scale} if scale else {}), **({'georef': georef} if georef else {})}
    m = Model3D(inspection_id=inspection_id, job_id=job.id, status='completed', dense=dense, quality=q); db.add(m); db.commit(); return m.id

E0, N0, H0 = 381253.0, 391329.0, 32.0
GEO = [[2, 0, 0, E0], [0, 0, -2, N0], [0, 2, 0, H0], [0, 0, 0, 1]]  # viewer (Y up, 2 m per unit) -> BNG metres

def test_cad_sources_lists_the_newest_model_of_each_source():
    from app.database import SessionLocal
    with TestClient(app) as client, SessionLocal() as db:
        _, (i1, i2) = _structures_site(db, 'SRC')
        lidar = _lidar_model(db, i1); _photo_model(db, i1); newest = _photo_model(db, i1, dense=False)
        rows = client.get(f'/api/v1/inspections/{i1}/cad-sources').json()
        assert [(r['source'], r['model_id']) for r in rows] == [('photos', newest), ('lidar', lidar)]
        assert rows[1]['ready'] and rows[1]['metric'] and rows[1]['on_map'] and not rows[0]['ready'] and 'dense' in rows[0]['note']
        p = _photo_model(db, i2); r = client.get(f'/api/v1/inspections/{i2}/cad-sources').json()
        assert len(r) == 1 and r[0]['model_id'] == p and r[0]['ready'] and not r[0]['metric'] and not r[0]['on_map'] and 'detected first' in r[0]['note']

def test_generate_cad_on_a_photo_model_places_it_then_fits(monkeypatch):
    import numpy as np
    from sqlalchemy import select
    from app import tasks
    from app.database import SessionLocal
    from app.models import Model3D, Structure, StructureFit
    seen = {}
    def georef(payload, progress=None):
        seen['georef'] = payload
        return {'scale': {'m_per_unit': 2.0, 'method': 'gps_rtk'}, 'georef': {'crs': CRS_BNG, 'matrix': GEO, 'residual_m': .03, 'rtk': True, 'cameras': 40, 'usable': True, 'note': None}}
    def fit(payload, progress=None): seen['fit'] = payload; return {'fitter_version': 'monopole-4', 'structures': [_fake_fit((-16.0, 9.0))]}
    monkeypatch.setitem(tasks.COMPUTE, 'model_georef', georef); monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', fit)
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, i2) = _structures_site(db, 'PHO')
        _lidar_model(db, i1)  # the site's CRS comes from its LiDAR survey
        S = Structure(site_id=site_id, label='Pole A', easting=E0 - 16.2, northing=N0 + 9.1, crs=CRS_BNG); db.add(S); db.commit()
        pm = _photo_model(db, i2)
        assert client.post(f'/api/v1/models/{pm}/fit-structures').status_code == 202
        assert seen['georef']['crs'] == CRS_BNG
        db.expire_all(); q = db.get(Model3D, pm).quality
        assert q['georef']['usable'] and q['scale']['m_per_unit'] == 2.0 and q['structures_fit']['state'] == 'done'
        A = np.asarray(seen['fit']['to_metric'])  # COLMAP -> viewer (identity here) -> BNG -> minus the origin
        assert np.allclose(A @ [0, 0, 0, 1], [0, 0, 0, 1]) and np.allclose(A @ [1, 0, 0, 1], [2, 0, 0, 1]) and np.allclose(A @ [0, 1, 0, 1], [0, 0, 2, 1])
        f = db.scalars(select(StructureFit).where(StructureFit.model_id == pm)).one()
        assert f.structure_id == S.id and f.source == 'photos'
        assert np.allclose(np.asarray(f.frame['to_viewer']) @ [2, 0, 0, 1], [1, 0, 0, 1])
        view = client.get(f'/api/v1/models/{pm}/structures').json()['structures'][0]
        assert view['fit']['source'] == 'photos' and view['fit']['frame']

def test_generate_cad_without_gps_needs_a_scale_then_fits_this_model_only(monkeypatch):
    from fastapi import HTTPException
    from sqlalchemy import select
    from app import tasks
    from app.database import SessionLocal
    from app.models import Model3D, Structure, StructureFit
    def no_gps(payload, progress=None): raise HTTPException(422, 'Cannot detect the scale and map position: only 0 photo(s) have a GPS position')
    monkeypatch.setitem(tasks.COMPUTE, 'model_georef', no_gps)
    monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', lambda payload, progress=None: {'fitter_version': 'monopole-4', 'structures': [_fake_fit((1.0, 2.0)), _fake_fit((9.0, 2.0))]})
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, _) = _structures_site(db, 'NOGPS'); pm = _photo_model(db, i1)
        client.post(f'/api/v1/models/{pm}/fit-structures')
        db.expire_all(); st = db.get(Model3D, pm).quality['structures_fit']
        assert st['state'] == 'needs_scale' and 'GPS position' in st['error']
        assert client.put(f'/api/v1/models/{pm}/scale', json={'m_per_unit': 3.0}).status_code == 200
        db.expire_all(); assert db.get(Model3D, pm).quality['structures_fit']['state'] == 'done'
        rows = db.scalars(select(Structure).where(Structure.site_id == site_id)).all()
        assert sorted(s.label for s in rows) == ['Pole A (this model)', 'Pole B (this model)'] and all(s.scope == 'model' for s in rows)
        ids = sorted(f.structure_id for f in db.scalars(select(StructureFit).where(StructureFit.model_id == pm)))
        client.post(f'/api/v1/models/{pm}/fit-structures')  # refit: the same model-only structures again
        db.expire_all(); assert sorted(f.structure_id for f in db.scalars(select(StructureFit).where(StructureFit.model_id == pm))) == ids
        assert len(db.scalars(select(Structure).where(Structure.site_id == site_id)).all()) == 2
        sparse = _photo_model(db, i1, dense=False); r = client.post(f'/api/v1/models/{sparse}/fit-structures')
        assert r.status_code == 400 and 'dense' in r.json()['detail']

def test_changes_are_compared_only_within_one_source():
    from datetime import timedelta
    from app.database import SessionLocal
    from app.models import Inspection, Structure, StructureFit
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, i2) = _structures_site(db, 'SAME'); db.get(Inspection, i1).created_at = now_utc() - timedelta(days=30); db.commit()
        a = _lidar_model(db, i1); b = _photo_model(db, i2, scale={'m_per_unit': 2.0}, georef={'crs': CRS_BNG, 'matrix': GEO, 'usable': True})
        S = Structure(site_id=site_id, label='Pole A', easting=E0, northing=N0, crs=CRS_BNG); db.add(S); db.flush()
        geo = [{'type': 'frustum', 'ref': 'shaft', 'p0': [0, 0, 0], 'p1': [0, 0, 13], 'r0': .3, 'r1': .2}]
        db.add(StructureFit(structure_id=S.id, model_id=a, inspection_id=i1, fitter_version='monopole-4', status='ok', params=_params(), geometry=geo))
        db.add(StructureFit(structure_id=S.id, model_id=b, inspection_id=i2, fitter_version='monopole-4', status='ok', params=_params(height=15.9), geometry=geo, source='photos')); db.commit()
        v = client.get(f'/api/v1/models/{b}/structures').json()['structures'][0]
        assert v['previous'] is None and 'LiDAR' in v['previous_reason'] and v['changes'] == []

def test_fit_structures_worker_puts_a_photo_cloud_in_metres(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import tasks, reconstruct
    monkeypatch.setattr(reconstruct, 'RECON_DIR', tmp_path)
    P, C = _pole_cloud(np.random.default_rng(40))  # metres, z up
    S = 2.0 * np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # viewer (Y up, 2 m per unit) -> metres
    (tmp_path / 'm' / 'dense').mkdir(parents=True); reconstruct.write_ply(tmp_path / 'm' / 'dense' / 'fused.ply', (P @ np.linalg.inv(S).T).astype(np.float32), C)
    to_metric = np.eye(4); to_metric[:3, :3] = S
    out = tasks.fit_structures({'cloud': 'm/dense/fused.ply', 'seeds': None, 'to_metric': to_metric.tolist()})
    assert len(out['structures']) == 1 and abs(out['structures'][0]['params']['height'] - 15.2) < .05

def test_structure_fit_photogrammetry_noise():
    """A photo-built cloud (3-4 cm noise): the same shaft values within the change thresholds, and a note; LiDAR-level noise
    leaves the tolerances alone."""
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import structure_fit as sf
    assert sf.FITTER_VERSION == 'monopole-4'
    for noise in (.03, .04):
        r = sf.fit(*_pole_cloud(np.random.default_rng(41), noise=noise), seeds=[(0, 0)], noisy=True)[0]; p = r['params']
        assert r['status'] == 'ok' and abs(p['height'] - 15.2) < .05 and abs(p['shaft']['d_base'] - .64) < .02 and abs(p['shaft']['d_top'] - .41) < .02
        assert abs(p['lean']['mm_per_m'] - 4.0) < 1.5 and 'photogrammetry' in r['note']
    r = sf.fit(*_pole_cloud(np.random.default_rng(41)), seeds=[(0, 0)], noisy=True)[0]; assert not r['note']  # 7 mm: nothing widened

# ---------- lattice towers (app/lattice_fit.py) ----------
def _lattice_tower(rng, *, legs=3, height=24.0, base_w=3.4, break_w=2.0, break_z=12.0, top_w=1.6, leg_d=.12, member_d=.06,
                   panel_h=2.4, pattern='X', lean=(0., 0.), twist=0.0, bearing0=90.0, platform=None, head=None, antennas=(),
                   noise=.007, density=2500, hide=(), centre=(0., 0.)):
    """LiDAR-like lattice tower on flat ground -> (points Nx3, colors Nx3), metres, z up. Legs (regular polygon, side = face
    width between leg centres) taper base_w -> break_w at break_z -> top_w at height; leg k sits at compass bearing
    bearing0 + k * 360 / legs (+ twist * z / height); the axis leans by lean (m per m, east / north). Panels every panel_h
    from 0.5 m: a horizontal on each face and diagonals by pattern ('X', 'K', 'diagonal'). platform=(z, out): a grating ring
    `out` metres outside the legs; head=(z0, z1, width): a frame above the legs; antennas=[(bearing, z0, z1)] boxes
    0.45 x 0.2 on the head. hide=[('leg', k, z0, z1) | ('face', k, z0, z1)]: no points there (face k: legs k to k+1)."""
    import numpy as np
    c0 = np.asarray(centre, float); s = np.asarray(lean, float)
    def width(z): return np.where(z <= break_z, base_w + (break_w - base_w) * z / break_z, break_w + (top_w - break_w) * (z - break_z) / (height - break_z))
    R = lambda z: width(z) / (2 * np.sin(np.pi / legs))
    def leg_xy(k, z):
        b = np.radians(bearing0 + k * 360 / legs + twist * np.asarray(z) / height)
        return c0 + np.outer(z, s) + np.c_[R(z) * np.sin(b), R(z) * np.cos(b)]
    def rod(p0, p1, r, n=None):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); a = p1 - p0; L = np.linalg.norm(a)
        if L < 1e-6: return np.zeros((0, 3))
        n = n or max(int(density * np.pi * 2 * r * L), 20); a = a / L
        e1 = np.cross(a, [0, 0, 1.]) if abs(a[2]) < .9 else np.array([1., 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
        f = rng.uniform(0, L, n); th = rng.uniform(0, 2 * np.pi, n)
        return p0 + np.outer(f, a) + r * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))
    P3 = lambda k, z: np.r_[leg_xy(k, np.array([z]))[0], z]
    parts = []
    for k in range(legs):  # legs: piecewise along their (tapering, twisting) line
        zs = np.linspace(0, height, 25)
        for z0, z1 in zip(zs[:-1], zs[1:]): parts.append(rod(P3(k, z0), P3(k, z1), leg_d / 2))
    hz = np.arange(.5, height, panel_h)
    for z0, z1 in zip(hz, list(hz[1:]) + [height]):
        for k in range(legs):
            a, b = k, (k + 1) % legs
            parts.append(rod(P3(a, z0), P3(b, z0), member_d / 2))
            if pattern == 'X': parts += [rod(P3(a, z0), P3(b, z1), member_d / 2), rod(P3(b, z0), P3(a, z1), member_d / 2)]
            elif pattern == 'diagonal': parts.append(rod(P3(a, z0), P3(b, z1), member_d / 2))
            elif pattern == 'K':
                zm = (z0 + z1) / 2; parts += [rod(P3(a, zm), P3(b, z0), member_d / 2), rod(P3(a, zm), P3(b, z1), member_d / 2)]
    if platform:
        z, out = platform; n = int(density * 2 * np.pi * (R(z) + out / 2) * out); th = rng.uniform(0, 2 * np.pi, n); rr = R(z) + rng.uniform(0, out, n)
        parts.append(np.c_[c0 + z * s + np.c_[rr * np.sin(th), rr * np.cos(th)], np.full(n, z)])
    if head:
        z0, z1, w = head; Rh = w / (2 * np.sin(np.pi / legs)); hp = lambda k, z: np.r_[c0 + z * s + Rh * np.array([np.sin(np.radians(bearing0 + k * 360 / legs)), np.cos(np.radians(bearing0 + k * 360 / legs))]), z]
        for k in range(legs):
            parts += [rod(hp(k, z0), hp(k, z1), member_d / 2), rod(hp(k, z0), hp((k + 1) % legs, z0), member_d / 2), rod(hp(k, z1), hp((k + 1) % legs, z1), member_d / 2),
                      rod(P3(k, height), hp(k, z0), member_d / 2)]
        for b, a0, a1 in antennas:
            u = np.array([np.sin(np.radians(b)), np.cos(np.radians(b))]); t = np.array([u[1], -u[0]]); cen = c0 + (a0 + a1) / 2 * s + (Rh + .25) * u
            for area, f in [(.45 * (a1 - a0), lambda n: (rng.uniform(-.225, .225, n), rng.choice([-.1, .1], n), rng.uniform(a0, a1, n))),
                            (.2 * (a1 - a0), lambda n: (rng.choice([-.225, .225], n), rng.uniform(-.1, .1, n), rng.uniform(a0, a1, n)))]:
                x, y, z = f(int(density * 2 * area)); parts.append(np.c_[cen + np.outer(x, t) + np.outer(y, u), z])
    P = np.vstack(parts); P += rng.normal(0, noise, P.shape)
    for kind, k, z0, z1 in hide:
        z = P[:, 2]; inz = (z >= z0) & (z <= z1)
        if kind == 'leg': P = P[~(inz & (np.linalg.norm(P[:, :2] - leg_xy(k, z), axis=1) < .3))]
        else:
            a, b = leg_xy(k, z), leg_xy((k + 1) % legs, z); ab = b - a; f = np.clip(((P[:, :2] - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
            on = np.linalg.norm(P[:, :2] - (a + f[:, None] * ab), axis=1) < .15; P = P[~(inz & on & (f > .08) & (f < .92))]
    C = np.full((len(P), 3), 150, np.uint8)
    n = 30000; r = 8 * np.sqrt(rng.uniform(0, 1, n)); th = rng.uniform(0, 2 * np.pi, n)
    G = np.c_[c0 + np.c_[r * np.cos(th), r * np.sin(th)], rng.normal(0, noise, n)]
    return np.vstack([P, G]), np.vstack([C, np.full((n, 3), 120, np.uint8)])

def _face_widths(p):
    return [(s['z0'], s['z1'], s['face_w0'], s['face_w1']) for s in p['sections']]

def test_lattice_fit_legs_height_sections():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import lattice_fit as lf
    for legs in (3, 4):
        r = lf.fit(*_lattice_tower(np.random.default_rng(50 + legs), legs=legs), seeds=[(0, 0)])[0]; p = r['params']
        assert r['kind'] == 'lattice' and r['status'] == 'ok' and p['legs'] == legs and abs(p['height'] - 24.0) < .05
        S = p['sections']; assert len(S) == 2 and abs(S[0]['z1'] - 12.0) < .3
        assert abs(S[0]['face_w0'] - 3.4) < .03 and abs(S[0]['face_w1'] - 2.0) < .03 and abs(S[1]['face_w1'] - 1.6) < .03
        assert all(min(abs((L['bearing'] - (90 + k * 360 / legs) + 180) % 360 - 180) for k in range(legs)) < 3 for L in p['leg_lines'])
    assert lf.FITTER_VERSION == 'lattice-1'

def test_lattice_fit_lean_twist_and_noise():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import lattice_fit as lf
    p = lf.fit(*_lattice_tower(np.random.default_rng(60), lean=(.003, 0.), twist=6.0), seeds=[(0, 0)])[0]['params']
    assert abs(p['lean']['mm_per_m'] - 3.0) < .5 and abs((p['lean']['direction_deg'] - 90 + 180) % 360 - 180) < 10 and abs(p['twist_deg'] - 6.0) < 1.0
    r = lf.fit(*_lattice_tower(np.random.default_rng(61), noise=.03), seeds=[(0, 0)], noisy=True)[0]; p = r['params']
    assert r['status'] == 'ok' and abs(p['height'] - 24.0) < .1 and abs(p['sections'][0]['face_w0'] - 3.4) < .06 and abs(p['sections'][-1]['face_w1'] - 1.6) < .06
    cloud = _lattice_tower(np.random.default_rng(62))
    assert lf.fit(*cloud, seeds=[(0, 0)])[0]['params'] == lf.fit(*cloud, seeds=[(0, 0)])[0]['params']

def test_lattice_fit_panels_and_patterns():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import lattice_fit as lf
    want = list(np.arange(.5, 24, 2.4))  # the horizontals (panel bottoms)
    for pattern in ('X', 'K', 'diagonal'):
        p = lf.fit(*_lattice_tower(np.random.default_rng(70), pattern=pattern), seeds=[(0, 0)])[0]['params']
        P = p['panels']; assert len(P) >= len(want) - 1
        assert all(min(abs(x['z0'] - w) for w in want) < .15 for x in P)
        named = [x['pattern'] for x in P]; assert named.count(pattern) >= .8 * len(named), (pattern, named)
        assert all(x['faces_seen'] == 3 and not x['assumed'] for x in P)

def test_lattice_fit_platforms_head_and_equipment():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import lattice_fit as lf
    ants = [(30, 24.5, 26.5), (150, 24.5, 26.5), (270, 24.5, 26.5)]
    r = lf.fit(*_lattice_tower(np.random.default_rng(80), platform=(16.0, .6), head=(24.0, 27.0, 2.0), antennas=ants), seeds=[(0, 0)])[0]; p = r['params']
    assert r['status'] == 'ok' and abs(p['height'] - 27.0) < .05
    assert len(p['platforms']) == 1 and abs(p['platforms'][0]['z'] - 16.0) < .1 and p['platforms'][0]['shape'] == 'ring'
    assert p['head'] and abs(p['head']['z0'] - 24.0) < .4 and abs(p['head']['z1'] - 27.0) < .1
    E = sorted(p['equipment'], key=lambda e: e['bearing']); assert len(E) == 3
    for e, (b, z0, z1) in zip(E, ants):
        assert abs((e['bearing'] - b + 180) % 360 - 180) < 5 and abs(e['z0'] - z0) < .15 and abs(e['z1'] - z1) < .15 and e['class'] == 'unknown'
    assert abs(p['sections'][-1]['z1'] - 24.0) < .4  # the legs end where the head starts

def test_lattice_fit_assumed_parts_and_non_lattice():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import lattice_fit as lf
    r = lf.fit(*_lattice_tower(np.random.default_rng(90), hide=[('leg', 0, 6.0, 9.0), ('face', 1, 5.4, 7.6)]), seeds=[(0, 0)])[0]; p = r['params']
    L = p['leg_lines']; assert abs(L[0]['assumed_m'] - 3.0) < .6 and L[1]['assumed_m'] < .6
    assert abs(p['sections'][0]['face_w0'] - 3.4) < .03  # a hidden stretch does not bend the leg
    hid = [g for g in r['geometry'] if g['ref'] == 'leg_lines[0]' and g.get('assumed')]
    assert hid and all(5.5 < min(g['p0'][2], g['p1'][2]) and max(g['p0'][2], g['p1'][2]) < 9.5 for g in hid)
    pan = min(p['panels'], key=lambda x: abs(x['z0'] - 5.3)); assert pan['faces_seen'] == 2 and pan['assumed'] and pan['pattern'] == 'X'
    r = lf.fit(*_pole_cloud(np.random.default_rng(91)), seeds=[(0, 0)])[0]
    assert r['status'] == 'failed' and 'not a lattice tower' in r['note']

def test_lattice_fit_members():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import lattice_fit as lf
    cloud = _lattice_tower(np.random.default_rng(95), platform=(16.0, .6), head=(24.0, 27.0, 2.0), antennas=[(30, 24.5, 26.5)], hide=[('face', 1, 5.4, 7.6)])
    r = lf.fit(*cloud, seeds=[(0, 0)])[0]; p, G = r['params'], r['geometry']; refs = {g['ref'] for g in G}
    assert {f'leg_lines[{k}]' for k in range(3)} | {f'panels[{i}]' for i in range(len(p['panels']))} | {'platforms[0]', 'head', 'equipment[0]'} <= refs
    pan = min(range(len(p['panels'])), key=lambda i: abs(p['panels'][i]['z0'] - 5.3))
    mem = [g for g in G if g['ref'] == f'panels[{pan}]']; assert any(g.get('assumed') for g in mem) and any(not g.get('assumed') for g in mem)
    assert next(g for g in G if g['ref'] == 'platforms[0]')['type'] == 'ring' and next(g for g in G if g['ref'] == 'equipment[0]')['type'] == 'box'
    again = lf.fit(*cloud, seeds=[(0, 0)])[0]; assert again['params'] == p and again['geometry'] == G

# ---------- generic CAD layer (app/cad_generic.py) ----------
def _scene(rng, noise=.007):
    """A monopole with two cabinets (4 m and 12.5 m out), a straight fence and a lamp post round it, two trees (green and
    brown) and ground, 15 m round."""
    import numpy as np
    P, C = _pole_cloud(rng, cabinets=[(-4, 3, 1.0, 1.6, 1.8, 20), (11, 6, 1.2, 2.0, 2.2, 0)], fence=([(5, -3), (5, 3)], 2.0, []), ground_r=15, noise=noise)
    post = np.c_[np.array([-6., -5.]) + .05 * np.c_[np.cos(t := rng.uniform(0, 2 * np.pi, 6000)), np.sin(t)], rng.uniform(0, 3, 6000)]
    trees = []
    for (x, y), col in (((5., -7.), (60, 140, 50)), ((-7., 6.), (95, 85, 70))):
        n = 40000; xy = rng.normal(0, .9, (n, 2)); top = 4 * (1 - (np.hypot(*xy.T) / 2.2) ** 2); keep = top > .5
        trees.append((np.c_[np.array([x, y]) + xy[keep], rng.uniform(.6, 1, keep.sum()) * top[keep]], col))
    P = np.vstack([P, post + rng.normal(0, noise, post.shape)] + [t for t, _ in trees])
    C = np.vstack([C, np.full((len(post), 3), 160, np.uint8)] + [np.tile(np.array(col, np.uint8), (len(t), 1)) for t, col in trees])
    return P, C

def test_cad_generic_shapes_round_a_structure():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import cad_generic as cg, structure_fit as sf
    P, C = _scene(np.random.default_rng(100))
    fit = sf.fit(P, C, seeds=[(0, 0)])[0]
    out = cg.generate(P, C, [fit['xy']], fit['geometry']); M = out['members']
    assert out['version'] == 'generic-1' and M
    at = lambda m: np.asarray(m.get('center') or np.mean([m['p0'], m['p1']], 0))[:2]
    assert not [m for m in M if np.hypot(*(at(m) - [-4, 3])) < 1.0]  # a cabinet the monopole fitter recognised: its member draws it
    box = [m for m in M if m['kind'] == 'box' and np.hypot(*(at(m) - [11, 6])) < .3]; assert len(box) == 1  # beyond its 10 m: generic
    assert sorted(box[0]['size'][:2]) == pytest.approx([1.2, 2.0], abs=.12) and abs(box[0]['size'][2] - 2.2) < .1
    assert any(m['kind'] == 'plate' and abs(at(m)[0] - 5) < .2 for m in M)  # the fence
    assert any(m['kind'] in ('tube', 'bar') and np.hypot(*(at(m) - [-6, -5])) < .3 for m in M)  # the post
    assert not [m for m in M if min(np.hypot(*(at(m) - [5, -7])), np.hypot(*(at(m) - [-7, 6]))) < 2.0]  # no trees
    assert not [m for m in M if np.hypot(*(at(m) - fit['xy'])) < .6]  # the pole is the recognised layer's
    assert all(len(m['id']) for m in M) and cg.generate(P, C, [fit['xy']], fit['geometry']) == out

def test_cad_generic_leaves_a_recognised_lattice_alone():
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import cad_generic as cg, lattice_fit as lf
    P, C = _lattice_tower(np.random.default_rng(101), head=(24.0, 27.0, 2.0), antennas=[(30, 24.5, 26.5)])
    r = lf.fit(P, C, seeds=[(0, 0)])[0]
    assert cg.generate(P, C, [r['xy']], r['geometry'])['members'] == []  # its legs, braces and head are all the recognised layer's

# ---------- Generate CAD: tower type, lattice fits, the generic scene ----------
def _fake_lattice(xy):
    return {'xy': list(xy), 'ground_z': -1.4, 'kind': 'lattice', 'status': 'ok', 'note': None,
            'params': {'kind': 'lattice', 'height': 30.0, 'legs': 3, 'lean': {'mm_per_m': 2.0, 'direction_deg': 90.0, 'uncertain': False},
                       'equipment': [{'class': 'unknown', 'bearing': 30.0, 'z0': 24.0, 'z1': 26.0, 'size': [.45, .2, 2.0], 'distance': 1.5}]},
            'geometry': [{'type': 'frustum', 'ref': 'leg_lines[0]', 'p0': [xy[0] + 1, xy[1], -1.4], 'p1': [xy[0] + .5, xy[1], 20.0], 'r0': .06, 'r1': .06},
                         {'type': 'box', 'ref': 'equipment[0]', 'center': [xy[0] + .75, xy[1] + 1.3, 23.6], 'bearing': 30.0, 'size': [.45, .2, 2.0]}]}

SCENE = {'version': 'generic-1', 'stats': {'kinds': {'box': 1}}, 'members': [
    {'type': 'box', 'kind': 'box', 'id': 'g0', 'center': [-4.0, 3.0, -.5], 'bearing': 20.0, 'size': [1.0, 1.6, 1.8]}]}

def test_generate_cad_tower_type_from_request_inspection_or_site(monkeypatch):
    from app import tasks
    from app.database import SessionLocal
    from app.models import Inspection, Model3D, Site
    seen = []
    monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', lambda payload, progress=None: seen.append(payload['tower_type']) or {'fitter_version': 'x', 'structures': [], 'scene': SCENE})
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, _) = _structures_site(db, 'TYPE'); db.get(Site, site_id).tower_type = 'Guyed mast'; db.commit(); m = _lidar_model(db, i1)
        client.post(f'/api/v1/models/{m}/fit-structures'); db.expire_all()
        assert seen[-1] == 'lattice' and db.get(Inspection, i1).tower_type == 'lattice'  # a guyed mast is lattice; remembered on the inspection
        client.post(f'/api/v1/models/{m}/fit-structures', json={'tower_type': 'monopole'}); db.expire_all()
        assert seen[-1] == 'monopole' and db.get(Inspection, i1).tower_type == 'lattice' and db.get(Model3D, m).quality['structures_fit']['tower_type'] == 'monopole'
        client.post(f'/api/v1/models/{m}/fit-structures'); assert seen[-1] == 'lattice'  # the inspection's type
        assert client.post(f'/api/v1/models/{m}/fit-structures', json={'tower_type': 'rooftop'}).status_code == 422

def test_generate_cad_stores_lattice_fits_and_the_scene(monkeypatch):
    import numpy as np
    from sqlalchemy import select
    from app import tasks
    from app.database import SessionLocal
    from app.models import Model3D, RegistrationCandidate, Structure
    monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', lambda payload, progress=None: {'fitter_version': 'lattice-1', 'structures': [_fake_lattice((0.0, 0.0))], 'scene': SCENE})
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, _) = _structures_site(db, 'LAT'); m = _lidar_model(db, i1)
        M = np.eye(4); M[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]; q = db.get(Model3D, m).quality; db.get(Model3D, m).quality = {**q, 'transform': M.tolist()}; db.commit()
        def at(p, cls, n):
            v = M @ [*p, 1.0]; db.add(RegistrationCandidate(model_id=m, inspection_id=i1, site_id=site_id, class_name=cls, x=v[0], y=v[2], z=v[1], confidence=.8,
                                                         status='needs_review', evidence_count=n, media_count=2, point_count=40, spread=.1))
        at([-4.1, 3.1, -.4], 'cabinets', 5); at([.8, 1.3, 23.8], 'sector_antenna', 9); db.commit()
        assert client.post(f'/api/v1/models/{m}/fit-structures', json={'tower_type': 'lattice'}).status_code == 202
        S = db.scalars(select(Structure).where(Structure.site_id == site_id)).one(); assert S.kind == 'lattice' and S.label == 'Tower A'
        v = client.get(f'/api/v1/models/{m}/structures').json()
        assert v['scene']['version'] == 'generic-1' and v['scene']['members'][0]['class'] == 'cabinets' and v['scene']['members'][0]['detections'] == 5
        e = v['structures'][0]['fit']['params']['equipment'][0]; assert e['class'] == 'sector_antenna' and e['type'] == {'source': 'photos', 'detections': 9}
        client.post(f'/api/v1/models/{m}/fit-structures', json={'tower_type': 'lattice'})  # a refit replaces the scene
        assert client.get(f'/api/v1/models/{m}/structures').json()['scene']['members'][0]['id'] == 'g0'

def test_generate_cad_other_type_is_the_scene_only(monkeypatch):
    from app import tasks
    from app.database import SessionLocal
    monkeypatch.setitem(tasks.COMPUTE, 'fit_structures', lambda payload, progress=None: {'fitter_version': 'generic-1', 'structures': [], 'scene': SCENE})
    with TestClient(app) as client, SessionLocal() as db:
        _, (i1, _) = _structures_site(db, 'OTH'); m = _lidar_model(db, i1)
        client.post(f'/api/v1/models/{m}/fit-structures', json={'tower_type': 'other'})
        v = client.get(f'/api/v1/models/{m}/structures').json()
        assert v['structures'] == [] and len(v['scene']['members']) == 1 and v['state']['tower_type'] == 'other'

def test_fit_structures_worker_lattice_and_scene(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy'); pytest.importorskip('scipy')
    from app import tasks, reconstruct
    monkeypatch.setattr(reconstruct, 'RECON_DIR', tmp_path)
    P, C = _lattice_tower(np.random.default_rng(110))
    (tmp_path / 'm' / 'dense').mkdir(parents=True); reconstruct.write_ply(tmp_path / 'm' / 'dense' / 'fused.ply', P.astype(np.float32), C)
    out = tasks.fit_structures({'cloud': 'm/dense/fused.ply', 'seeds': [[0, 0]], 'tower_type': 'lattice'})
    assert out['fitter_version'] == 'lattice-1' and out['structures'][0]['kind'] == 'lattice' and out['scene']['version'] == 'generic-1'
    out = tasks.fit_structures({'cloud': 'm/dense/fused.ply', 'seeds': None, 'tower_type': 'other'})
    assert out['structures'] == [] and out['scene']['version'] == 'generic-1'

def _lattice_params(**over):
    import copy
    p = {'kind': 'lattice', 'height': 30.0, 'legs': 3, 'lean': {'mm_per_m': 3.0, 'direction_deg': 100.0, 'uncertain': False}, 'twist_deg': 1.0,
         'sections': [{'z0': 0, 'z1': 12.0, 'face_w0': 3.4, 'face_w1': 2.0}, {'z0': 12.0, 'z1': 24.0, 'face_w0': 2.0, 'face_w1': 1.6}],
         'panels': [{'z0': .5, 'z1': 2.9, 'pattern': 'X', 'faces_seen': 3, 'assumed': False}, {'z0': 2.9, 'z1': 5.3, 'pattern': 'X', 'faces_seen': 1, 'assumed': True}],
         'platforms': [{'z': 16.0, 'shape': 'ring', 'width': .6}],
         'equipment': [{'class': 'sector_antenna', 'bearing': 30.0, 'z0': 24.5, 'z1': 26.5, 'size': [.45, .2, 2.0], 'distance': 1.5}]}
    for k, v in over.items(): p[k] = v
    return copy.deepcopy(p)

def test_structure_compare_lattice():
    import copy
    from app.structure_compare import compare
    base = _lattice_params(); assert compare(base, _lattice_params()) == []
    assert compare(base, _lattice_params(height=30.049)) == [] and _kinds(compare(base, _lattice_params(height=30.051))) == {('height', 'changed')}
    assert _kinds(compare(base, _lattice_params(lean={'mm_per_m': 4.6, 'direction_deg': 100.0, 'uncertain': False}))) == {('lean.mm_per_m', 'changed')}
    assert _kinds(compare(base, _lattice_params(lean={'mm_per_m': 3.0, 'direction_deg': 100.0, 'uncertain': True}))) == {('lean', 'not_comparable')}
    s = copy.deepcopy(base['sections']); s[0]['face_w0'] = 3.429; assert compare(base, _lattice_params(sections=s)) == []
    s[0]['face_w0'] = 3.431; c = compare(base, _lattice_params(sections=s)); assert _kinds(c) == {('face_width', 'changed')} and abs(c[0]['delta'] - .031) < 1e-6
    assert _kinds(compare(base, _lattice_params(platforms=[]))) == {('platform', 'removed')}
    assert _kinds(compare(base, _lattice_params(platforms=[{'z': 16.0, 'shape': 'ring', 'width': .6}, {'z': 20.0, 'shape': 'partial', 'width': .5}]))) == {('platform', 'added')}
    e = copy.deepcopy(base['equipment']); e[0]['bearing'] = 35.1; assert _kinds(compare(base, _lattice_params(equipment=e))) == {('equipment.bearing', 'changed')}
    assert _kinds(compare(base, _lattice_params(equipment=[]))) == {('equipment', 'removed')}
    pan = copy.deepcopy(base['panels']); pan[0]['pattern'] = 'K'; c = compare(base, _lattice_params(panels=pan))
    assert _kinds(c) == {('panel.pattern', 'check')}  # listed, not counted as a change
    pan = copy.deepcopy(base['panels']); pan[1]['pattern'] = 'K'; assert compare(base, _lattice_params(panels=pan)) == []  # an assumed panel is never compared

def test_monopole_and_lattice_fits_are_not_compared():
    from datetime import timedelta
    from app.database import SessionLocal
    from app.models import Inspection, Structure, StructureFit
    with TestClient(app) as client, SessionLocal() as db:
        site_id, (i1, i2) = _structures_site(db, 'KIND'); db.get(Inspection, i1).created_at = now_utc() - timedelta(days=30); db.commit()
        a, b = _lidar_model(db, i1), _lidar_model(db, i2)
        S = Structure(site_id=site_id, label='Tower A', easting=381253.0, northing=391329.0, crs=CRS_BNG, kind='lattice'); db.add(S); db.flush()
        geo = [{'type': 'frustum', 'ref': 'shaft', 'p0': [0, 0, 0], 'p1': [0, 0, 13], 'r0': .3, 'r1': .2}]
        db.add(StructureFit(structure_id=S.id, model_id=a, inspection_id=i1, fitter_version='v', status='ok', params=_params(), geometry=geo))
        db.add(StructureFit(structure_id=S.id, model_id=b, inspection_id=i2, fitter_version='v', status='ok', params=_lattice_params(), geometry=geo)); db.commit()
        v = client.get(f'/api/v1/models/{b}/structures').json()['structures'][0]
        assert v['previous'] is None and 'another tower type' in v['previous_reason']

def test_training_fine_tunes_on_approved_images(monkeypatch):
    """A training run builds a YOLO dataset from QC-approved images + their label files, trains (Ultralytics stubbed),
    records per-epoch metrics, saves the weights and can make best.pt a detection model."""
    from types import SimpleNamespace as NS
    from app import training, detector, main
    from app.main import ROOT
    seen={}
    def fake_train(source,data_yaml,project,name,args,on_epoch,on_batch):
        seen.update(source=source,data=data_yaml.read_text(),args=args)
        ds=data_yaml.parent;seen['train_labels']=sorted(p.read_text() for p in (ds/'labels'/'train').glob('*.txt'))
        seen['val_images']=len(list((ds/'images'/'val').iterdir()))
        work=project/name;(work/'weights').mkdir(parents=True,exist_ok=True)
        for e in range(2):
            t=NS(epoch=e,epochs=args['epochs'],metrics={'metrics/mAP50(B)':.5+e*.1,'metrics/mAP50-95(B)':.3+e*.1,'metrics/precision(B)':.6,'metrics/recall(B)':.4},
                 tloss=None,stop=False,train_loader=[0,0],label_loss_items=lambda *a,**k:{})
            on_batch(t);on_epoch(t)
        (work/'weights'/'best.pt').write_bytes(b'best');(work/'weights'/'last.pt').write_bytes(b'last')
        (work/'results.csv').write_text('epoch,train/box_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n1,1.2,0.5,0.3\n2,1.0,0.6,0.4\n')
        (work/'results.png').write_bytes(b'png')
    monkeypatch.setattr(training,'_ultralytics_train',fake_train)
    monkeypatch.setattr(main,'training_info',lambda:{'status':'ready','sources':[],'gpu':None})
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Training set'}).json()
        media=[client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':(f't{k}.png',b'\x89PNG\r\n\x1a\n'+bytes([k]),'image/png')}).json() for k in range(3)]
        boxes=[[{'class_name':'train_antenna','x1':10,'y1':10,'x2':50,'y2':50}],[{'class_name':'train_rru','x1':0,'y1':0,'x2':20,'y2':40}],[]]
        for m,b in zip(media,boxes):
            assert client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':100,'image_height':80,'boxes':b}).status_code==200
        opts=client.get('/api/v1/training/options').json()
        assert {'epochs','imgsz','batch','lr0','optimizer','mosaic','val_fraction'}<=set(opts['defaults'])
        assert any(x['id']==i['id'] and x['images']==3 for x in opts['inspections'])
        ds=client.get(f"/api/v1/training/dataset?inspection_ids={i['id']}").json()
        assert ds['images']==3 and ds['negatives']==1 and ds['boxes']==2
        # bad settings are refused before anything starts
        assert client.post('/api/v1/training/runs',json={'source_model':'yolo11n.pt','inspection_ids':[i['id']],'params':{'epochs':0}}).status_code==422
        assert client.post('/api/v1/training/runs',json={'source_model':'yolo11n.pt','inspection_ids':[i['id']],'params':{'nope':1}}).status_code==422
        src=training.TRAIN_DIR.parent/'source.pt';src.parent.mkdir(parents=True,exist_ok=True);src.write_bytes(b'src')
        r=client.post('/api/v1/training/runs',json={'name':'test run','source_model':str(src),'inspection_ids':[i['id']],'params':{'epochs':2,'lr0':0.002,'optimizer':'AdamW','val_fraction':0.3}})
        assert r.status_code==202,r.text
        run=client.get(f"/api/v1/training/runs/{r.json()['id']}").json()
        assert run['status']=='completed',run['detail']
        assert run['name']=='test-run' and run['best_path']=='runs/test-run/weights/best.pt' and run['metrics']['mAP50']==0.6 and run['best_epoch']==2
        assert seen['source']==str(src) and seen['args']['lr0']==0.002 and seen['args']['optimizer']=='AdamW' and seen['args']['epochs']==2 and 'val_fraction' not in seen['args']
        assert 'train_antenna' in seen['data'] and 'nc:' in seen['data'] and seen['val_images']==1
        assert sum(1 for t in seen['train_labels'] if t.strip())>=1 and len(seen['train_labels'])==2
        assert run['dataset']['train']==2 and run['dataset']['val']==1 and run['dataset']['negatives']==1
        assert client.get(f"/api/v1/training/runs/{run['id']}/files/weights/best.pt").content==b'best'
        assert client.get(f"/api/v1/training/runs/{run['id']}/files/weights/other.pt").status_code==404
        assert any(s['kind']=='trained' and s['id'].endswith('best.pt') for s in training.source_models())
        # use it for detection: the old lattice model is backed up
        detector.MODELS_DIR.mkdir(parents=True,exist_ok=True);(detector.MODELS_DIR/'lattice.pt').write_bytes(b'old')
        a=client.post(f"/api/v1/training/runs/{run['id']}/activate",json={'tower_type':'lattice'})
        assert a.status_code==200,a.text
        assert (detector.MODELS_DIR/'lattice.pt').read_bytes()==b'best' and Path(a.json()['backup']).read_bytes()==b'old'
        assert a.json()['run']['activated_as'][0]['tower_type']=='lattice'
        (detector.MODELS_DIR/'lattice.pt').unlink();Path(a.json()['backup']).unlink()
        assert client.post(f"/api/v1/training/runs/{run['id']}/cancel").status_code==409
        assert client.delete(f"/api/v1/training/runs/{run['id']}?files=true").status_code==204
        assert not (training.TRAIN_DIR/'runs'/'test-run').exists()

def test_training_cancel_stops_after_the_epoch(monkeypatch):
    from types import SimpleNamespace as NS
    from app import training, main
    from app.database import SessionLocal
    from app.models import TrainingRun
    epochs_run=[]
    def fake_train(source,data_yaml,project,name,args,on_epoch,on_batch):
        work=project/name;(work/'weights').mkdir(parents=True,exist_ok=True)
        for e in range(args['epochs']):
            if e==1:  # someone presses Stop during epoch 2
                with SessionLocal() as db:r=db.scalar(select_run(name));r.status='cancelling';db.commit()
            t=NS(epoch=e,epochs=args['epochs'],metrics={},tloss=None,stop=False,train_loader=[0],label_loss_items=lambda *a,**k:{})
            on_epoch(t);epochs_run.append(e)
            if t.stop:break
        (work/'weights'/'last.pt').write_bytes(b'last');(work/'weights'/'best.pt').write_bytes(b'best')
    from sqlalchemy import select
    select_run=lambda name:select(TrainingRun).where(TrainingRun.name==name)
    monkeypatch.setattr(training,'_ultralytics_train',fake_train)
    monkeypatch.setattr(main,'training_info',lambda:{'status':'ready'})
    with TestClient(app) as client:
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'Cancel set'}).json()
        for k in range(2):
            m=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':(f'c{k}.png',b'\x89PNG\r\n\x1a\n'+bytes([k+7]),'image/png')}).json()
            client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':10,'image_height':10,'boxes':[{'class_name':'c','x1':1,'y1':1,'x2':5,'y2':5}]})
        src=training.TRAIN_DIR.parent/'source.pt';src.parent.mkdir(parents=True,exist_ok=True);src.write_bytes(b'src')
        r=client.post('/api/v1/training/runs',json={'source_model':str(src),'tower_type':None,'inspection_ids':[i['id']],'params':{'epochs':10}}).json()
        run=client.get(f"/api/v1/training/runs/{r['id']}").json()
        assert epochs_run==[0,1] and run['status']=='cancelled' and run['best_path']
        client.delete(f"/api/v1/training/runs/{r['id']}?files=true")

def test_class_list_is_fixed_and_new_classes_get_the_next_id():
    from app import classes as fixed
    with TestClient(app) as client:
        rows=client.get('/api/v1/classes?counts=true').json()
        assert [r['name'] for r in rows[:16]]==fixed.DEFAULT and [r['id'] for r in rows[:16]]==list(range(16))
        assert {'approved_boxes','detections','in_model'}<=set(rows[0])
        nxt=max(r['id'] for r in rows)+1
        r=client.post('/api/v1/classes',json={'name':'  Grounding   Cable '})
        assert r.status_code==201 and r.json()=={'id':nxt,'name':'Grounding Cable'}
        assert client.post('/api/v1/classes',json={'name':'grounding cable'}).status_code==409
        assert client.post('/api/v1/classes',json={'name':'   '}).status_code==422
        assert client.get('/api/v1/classes').json()[-1]=={'id':nxt,'name':'Grounding Cable'}
        # a reviewer approving a box with a brand-new class name registers it with the following id
        i=client.post('/api/v1/inspections',json={'site_id':1,'label':'New class'}).json()
        m=client.post(f"/api/v1/inspections/{i['id']}/media",files={'file':('n.png',b'\x89PNG\r\n\x1a\n\x05','image/png')}).json()
        a=client.put(f"/api/v1/media/{m['id']}/annotations",json={'workflow':'manual_qc','image_width':10,'image_height':10,'boxes':[
            {'class_name':'Earthing Bar','x1':1,'y1':1,'x2':5,'y2':5},{'class_name':'bolts','x1':2,'y1':2,'x2':6,'y2':6}]}).json()['annotations']
        assert a[0]['class_id']==nxt+1 and a[1]['class_id']==8
        assert {'id':nxt+1,'name':'Earthing Bar'} in client.get('/api/v1/classes').json()
        from app.main import ROOT
        img=ROOT/client.get(f"/api/v1/inspections/{i['id']}/media").json()[0]['url'].removeprefix('/uploads/')
        assert img.with_suffix('.txt').read_text().split('\n')[0].split()[0]==str(nxt+1)
        names=(img.parent/'classes.txt').read_text().splitlines()
        assert names[:16]==fixed.DEFAULT and names[nxt+1]=='Earthing Bar'

def test_stratified_split_and_rare_class_balancing():
    from app import training
    # 100 images: class 0 everywhere (like bolts), class 1 in 10 images, class 2 in 3, class 3 in 1, 5 negatives
    items=[{'id':i,'classes':{0:20,**({1:2} if i<10 else {}),**({2:1} if 10<=i<13 else {}),**({3:1} if i==13 else {})}} for i in range(95)]+[{'id':100+i,'classes':{}} for i in range(5)]
    split=training.split_items(items,0.2,0,'stratified')
    assert sum(1 for s in split.values() if s=='val')==20
    val=lambda c:sum(1 for x in items if c in x['classes'] and split[x['id']]=='val')
    assert val(1)==2 and val(2)==1 and val(0)==19  # every class with 2+ images has its share in validation
    assert sum(1 for x in items if 3 in x['classes'] and split[x['id']]=='train')==1  # a single-image class trains
    assert training.split_items(items,0.2,0,'stratified')==split and training.split_items(items,0.2,1,'stratified')!=split  # seeded
    train=[x for x in items if split[x['id']]=='train']
    rep=training.repeat_factors(train,0.3,5,0)
    assert all(rep[x['id']]==1 for x in train if set(x['classes'])<={0})  # common class: no repeats
    assert all(rep[x['id']]>=4 for x in train if 2 in x['classes'] or 3 in x['classes']) and max(rep.values())<=5
    _,_,report=training.plan(items,training.clean_params({}),['bolts','cabinets','ladder','fence'])
    rows={r['name']:r for r in report['classes']}
    assert rows['ladder']['train_images_balanced']>rows['ladder']['train_images'] and rows['bolts']['train_images_balanced']>=rows['bolts']['train_images']
    assert any('fence: only 1 image' in w for w in report['warnings'])
    none=training.plan(items,training.clean_params({'balance':'none','split_method':'random'}),['a','b','c','d'])[2]
    assert none['totals']['train']==none['totals']['train_balanced']==80

def test_delete_inspection_removes_everything_and_keeps_the_record(monkeypatch):
    from app import main, gpu, reconstruct
    from app.database import SessionLocal
    from app.models import Inspection, Media, Job, Model3D, Detection, ImageReview, Annotation, RegistrationCandidate, StructureFit, Structure, CadScene, PointCloudFile, WorkerTask, TrainingRun, ChunkedUpload, ReviewEvent
    monkeypatch.setenv('AUTH_DISABLED', 'false')
    with TestClient(app) as c:
        def login(role):
            t = c.post('/api/v1/auth/login', json={'email': f'{role}@aeromind.local', 'password': 'AeroMind@123'}).json()['token']; c.cookies.clear(); return {'Authorization': 'Bearer ' + t}
        boss, insp = login('manager'), login('inspector')
        s = _add_site(c,headers=boss,data={'code': 'DEL-1', 'name': 'Delete test'}).json()['id']
        new = lambda n: c.post('/api/v1/inspections', headers=boss, json={'site_id': s, 'label': n}).json()['id']
        photo = lambda i, n: c.post(f'/api/v1/inspections/{i}/media', headers=insp, files={'file': (n, b'\xff\xd8\xff\xd9', 'image/jpeg')}).json()
        full, keep, empty = new('Full one'), new('Kept one'), new('Empty one')
        body = {'workflow': 'manual_qc', 'image_width': 900, 'image_height': 900, 'boxes': [{'class_name': 'bolts', 'x1': 5, 'y1': 5, 'x2': 60, 'y2': 60}]}
        a, k = photo(full, 'a.jpg'), photo(keep, 'k.jpg')
        for m in (a, k): assert c.put(f"/api/v1/media/{m['id']}/annotations", headers=insp, json=body).status_code == 200
        with SessionLocal() as db:
            def build(i, m, st):
                j = Job(inspection_id=i, kind='reconstruction', status='completed'); db.add(j); db.flush()
                m3 = Model3D(inspection_id=i, job_id=j.id, status='completed', dense=True); db.add(m3); db.flush()
                db.add_all([Detection(job_id=j.id, inspection_id=i, media_id=m, frame_index=0, image_width=9, image_height=9, model_name='t', class_id=0, class_name='rru', confidence=.5, x1=0, y1=0, x2=5, y2=5),
                            RegistrationCandidate(model_id=m3.id, inspection_id=i, site_id=s, class_name='rru', x=0, y=0, z=0, confidence=.5, evidence_count=1, media_count=1, point_count=1, spread=0),
                            CadScene(model_id=m3.id, version='1'), PointCloudFile(inspection_id=i, filename='c.las', storage_key=f'old/{i}.las', file_format='las', sha256='x'),
                            *(StructureFit(structure_id=x, model_id=m3.id, inspection_id=i, fitter_version='1', status='ok') for x in st)])
                return j.id, m3.id
            shared, lone = (Structure(site_id=s, label=n, easting=0, northing=0) for n in 'AB'); db.add_all([shared, lone]); db.flush(); shared, lone = shared.id, lone.id
            j1, m1 = build(full, a['id'], [shared, lone]); j2, m2 = build(keep, k['id'], [shared])
            db.add(Media(inspection_id=full, parent_media_id=a['id'], filename='f.jpg', storage_key='old/f.jpg', content_type='image/jpeg', size_bytes=1, sha256='y')); db.commit()
        files = {i: main.ROOT / m['storage_key'] for i, m in ((full, a), (keep, k))}; assert all(f.is_file() for f in files.values())
        recon = [reconstruct.RECON_DIR / f'{i}_{j}' for i, j in ((full, j1), (keep, j2))]
        for r in recon: r.mkdir(parents=True, exist_ok=True); (r / 'sparse.ply').write_bytes(b'x')
        url = f'/api/v1/inspections/{full}'; code = main.inspection_code(full)
        info = c.get(url + '/contents', headers=insp).json(); assert (info['code'], info['empty'], info['busy']) == (code, False, None)
        assert {n: v for n, v in info['contents'].items() if v} == {'photos': 1, 'frames': 1, 'point_clouds': 1, 'detections': 1, 'approved_photos': 1, 'approved_boxes': 1, 'models': 1, 'boxes_3d': 1}
        assert c.delete(url + f'?confirm={code}', headers=insp).status_code == 403  # managers and admins only
        for wrong in ('', '?confirm=' + main.inspection_code(keep)): assert c.delete(url + wrong, headers=boss).status_code == 409
        # never while something is working on it
        def blocked(row, word):
            with SessionLocal() as db: db.add(row); db.commit(); key = row.id
            r = c.delete(url + f'?confirm={code}', headers=boss); assert r.status_code == 409 and word in r.json()['detail'], r.text
            assert word in c.get(url + '/contents', headers=boss).json()['busy']
            with SessionLocal() as db: db.delete(db.get(type(row), key)); db.commit()
        blocked(Job(inspection_id=full, kind='detection', status='running'), 'AI detection')
        blocked(WorkerTask(kind='fit_structures', lane='long', payload={'model_id': m1}), 'GPU worker')
        blocked(TrainingRun(name='del-test', source_model='x', inspection_ids=[full], params={}, class_names=[], epochs=1, status='running'), 'training')
        blocked(ChunkedUpload(id='del', inspection_id=full, kind='media', name='v.mp4', ext='.mp4', key='old/v.mp4', size=1, parts=1, part_size=1), 'upload')
        with SessionLocal() as db: db.add(Job(inspection_id=full, kind='detection', status='awaiting_worker')); db.commit()  # this one never starts
        assert files[full].is_file()
        assert c.delete(url + f'?confirm={code.lower()}', headers=boss).json()['deleted'] == code
        assert c.get(url + '/contents', headers=boss).status_code == 404 and c.delete(url, headers=boss).status_code == 404
        with SessionLocal() as db:
            for model in (Media, Job, Model3D, Detection, ImageReview, Annotation, RegistrationCandidate, StructureFit, PointCloudFile):
                assert not db.query(model).filter_by(inspection_id=full).count(), model
                assert db.query(model).filter_by(inspection_id=keep).count() == 1, model  # the other inspection is untouched
            assert not db.query(CadScene).filter_by(model_id=m1).count() and db.query(CadScene).filter_by(model_id=m2).count() == 1
            assert db.get(Structure, shared) and not db.get(Structure, lone)
            assert not db.query(ReviewEvent).filter_by(inspection_id=full).count()  # SQLite can give the id to a later inspection
        assert not files[full].exists() and files[keep].is_file() and not recon[0].exists() and (recon[1] / 'sparse.ply').is_file()
        assert [i['id'] for i in c.get('/api/v1/workspace', headers=boss).json()['inspections'] if i['site_id'] == s] in ([keep, empty], [empty, keep])
        # the record stays: who deleted it, and what people did in it
        f = c.get('/api/v1/activity', headers=boss, params={'site_id': s}).json()['events']
        assert (f[0]['kind'], f[0]['action'], f[0]['label'], f[0]['user_name']) == ('inspection', 'deleted', 'Full one', 'Operations Manager')
        assert '1 photo, 1 point cloud, 1 detection, 1 photo approval, 1 approved box, 1 3D model, 1 3D box' == f[0]['detail']
        assert any(e['kind'] == 'photo' and e['target_id'] == -a['id'] and e['inspection_label'] == 'Full one' for e in f)
        assert c.delete(f'/api/v1/inspections/{empty}', headers=boss).status_code == 200  # an empty one needs no code
        assert c.get('/api/v1/activity', headers=boss, params={'site_id': s}).json()['events'][0]['detail'] == 'It was empty'

def test_delete_tree_stays_inside_the_data_folders(monkeypatch, tmp_path):
    from app import storage
    calls = []
    class S3:
        def get_paginator(self, _): return self
        def paginate(self, Bucket, Prefix): calls.append(Prefix); return [{'Contents': [{'Key': Prefix + n, 'Size': 1} for n in 'ab']}]
        def delete_object(self, Bucket, Key):
            if Key.endswith('b'): raise RuntimeError('down')
            calls.append(Key)
    monkeypatch.setattr(storage, '_roots', {'uploads': tmp_path.resolve()}); monkeypatch.setattr(storage, 'enabled', lambda: True); monkeypatch.setattr(storage, 'client', lambda: S3()); monkeypatch.setattr(storage, 'PREFIX', 'dev/')
    (tmp_path / 'INS-1').mkdir(); (tmp_path / 'INS-1' / 'x').write_text('x'); (tmp_path / 'INS-10').mkdir()
    assert storage.delete_tree(tmp_path / 'INS-1') == 1 and calls == ['dev/uploads/INS-1/', 'dev/uploads/INS-1/a']  # not INS-10; one could not be deleted
    assert not (tmp_path / 'INS-1').exists() and (tmp_path / 'INS-10').is_dir()
    for bad in (tmp_path, tmp_path.parent, tmp_path / 'INS-10' / '..'):
        with pytest.raises(ValueError): storage.delete_tree(bad)

def _gps_jpeg(lat=17.5, lon=78.5, size=(64, 48)):
    import io
    from PIL import Image
    dms = lambda v: (float(int(v)), float(int(v * 60 % 60)), round(v * 3600 % 60, 4))
    ex = Image.Exif(); ex[0x010F] = 'DJI'; ex[0x0110] = 'M3E'; ex[0x0132] = '2026:12:30 10:00:00'
    if lat is not None: ex[0x8825] = {1: 'N' if lat >= 0 else 'S', 2: dms(abs(lat)), 3: 'E' if lon >= 0 else 'W', 4: dms(abs(lon))}
    b = io.BytesIO(); Image.new('RGB', size, (90, 120, 150)).save(b, 'JPEG', exif=ex); return b.getvalue()

def test_a_tower_needs_a_drone_photo_that_places_it():
    from app import main, site_photo
    from app.database import SessionLocal
    from app.models import Site
    folder = lambda: {p.relative_to(main.ROOT).as_posix() for p in main.ROOT.glob('sites/*/location/*')}
    with TestClient(app) as c:
        look = lambda data, name='a.jpg': c.post('/api/v1/sites/photo-location', files={'photo': (name, data, 'image/jpeg')})
        p = look(_gps_jpeg()).json(); assert abs(p['latitude'] - 17.5) < 1e-5 and abs(p['longitude'] - 78.5) < 1e-5 and p['camera'] == 'DJI M3E' and p['nearby'] == []
        for data, word in ((_gps_jpeg(None), 'no GPS'), (b'\x89PNG\r\n', 'JPEG'), (_gps_jpeg(0.001, 0.001), 'GPS fix'), (_gps_jpeg(95, 10), 'not valid')):
            r = look(data); assert r.status_code == 422 and word in r.json()['detail'], r.text
        # never saved without a usable photo, also when the form is bypassed; nothing stays behind
        count = lambda: len(c.get('/api/v1/sites').json()); n, before = count(), folder(); fields = {'code': 'PHO-1', 'name': 'Photo tower'}
        import json as J
        for r in (c.post('/api/v1/sites', json={**fields, 'latitude': 17.5, 'longitude': 78.5}), c.post('/api/v1/sites', data={'data': J.dumps(fields)}), _add_site(c, fields, photo=_gps_jpeg(None)),
                  _add_site(c, fields, photo=_gps_jpeg()[:400]), _add_site(c, {**fields, 'latitude': 17.6, 'longitude': 78.5}, photo=_gps_jpeg()), _add_site(c, {**fields, 'latitude': 17.5}, photo=_gps_jpeg()),
                  _add_site(c, {'code': 'PHO-1'}, photo=_gps_jpeg())):
            assert r.status_code == 422 and isinstance(r.json()['detail'], str), r.text
        assert count() == n and folder() == before
        s = _add_site(c, fields, photo=_gps_jpeg(size=(3000, 2000))).json(); assert (round(s['latitude'], 5), round(s['longitude'], 5)) == (17.5, 78.5)
        photo, small = c.get('/uploads/' + s['photo_key']), c.get('/uploads/' + site_photo.preview_key(s['photo_key'])); assert photo.status_code == small.status_code == 200 and b'GPS' not in small.content[:20]
        moved = _add_site(c, {'code': 'PHO-2', 'name': 'Pin moved', 'latitude': 17.501, 'longitude': 78.5}, photo=_gps_jpeg()).json(); assert moved['latitude'] == 17.501  # ~111 m from the drone
        assert _add_site(c, {'code': 'pho-1', 'name': 'Again'}, photo=_gps_jpeg()).status_code == 409 and len(folder() - before) == 4
        assert {x['code'] for x in look(_gps_jpeg()).json()['nearby']} == {'PHO-1'}  # PHO-2 is just over 100 m away
        # moving it: near its photo, or with a new photo
        url = f"/api/v1/sites/{s['id']}"
        assert c.patch(url, json={'latitude': 17.5005}).status_code == 200 and c.patch(url, json={'latitude': 18.5}).status_code == 422
        assert c.patch(url, json={'latitude': None, 'longitude': None}).status_code == 422 and c.patch(url, json={'longitude': None}).status_code == 422
        r = c.put(url + '/location-photo', files={'photo': ('b.jpg', _gps_jpeg(-33.9, 151.2), 'image/jpeg')}).json(); assert round(r['latitude'], 4) == -33.9 and r['photo_key'] != s['photo_key']
        assert not (main.ROOT / s['photo_key']).exists() and (main.ROOT / r['photo_key']).is_file()
        assert c.put(url + '/location-photo', files={'photo': ('b.jpg', _gps_jpeg(None), 'image/jpeg')}).status_code == 422 and (main.ROOT / r['photo_key']).is_file()
        # a tower from before photos were required can still be edited, and placed by hand
        with SessionLocal() as db: old = Site(code='PHO-OLD', name='Older'); db.add(old); db.commit(); oid = old.id
        assert c.patch(f'/api/v1/sites/{oid}', json={'name': 'Older one', 'latitude': None, 'longitude': None}).status_code == 200
        assert c.patch(f'/api/v1/sites/{oid}', json={'latitude': 10, 'longitude': 20}).status_code == 200
        for i in (s['id'], moved['id']): assert c.delete(f'/api/v1/sites/{i}').status_code == 204
        assert folder() == before

def test_overview_shows_one_tower_in_the_card_and_on_the_map():
    with TestClient(app) as c:
        a, b = (_add_site(c, {'code': n, 'name': n}).json() for n in ('OVW-1', 'OVW-2'))
        new = lambda s, n: c.post('/api/v1/inspections', json={'site_id': s['id'], 'label': n}).json()['id']
        ov = lambda **p: c.get('/api/v1/overview', params=p).json()
        assert ov(site_id=a['id'])['latest'] is None and ov(site_id=a['id'])['latest_for'] == a['id']
        first, second = new(a, 'A survey'), new(b, 'B survey')
        o = ov(); assert o['latest']['id'] == second and o['latest_for'] is None  # the newest, also before it has files
        for o, s, i in ((o, b, second), (ov(site_id=a['id']), a, first)):
            row = next(x for x in o['sites'] if x['id'] == s['id']); site = o['latest']['site']
            assert o['latest']['id'] == i == row['last_inspection']['id'] and {k: row[k] for k in site} == site and site['latitude'] is not None
        c.patch(f"/api/v1/sites/{b['id']}", json={'latitude': 17.3845}); assert ov()['latest']['site']['latitude'] == 17.3845
        c.patch(f"/api/v1/sites/{b['id']}", json={'status': 'archived'}); assert ov()['latest']['id'] == first
        c.delete(f'/api/v1/inspections/{first}'); assert ov(site_id=a['id'])['latest'] is None

def test_admin_manages_users_and_their_permissions(monkeypatch):
    monkeypatch.setenv('AUTH_DISABLED', 'false')
    with TestClient(app) as c:
        def login(email, pw='AeroMind@123'):
            r = c.post('/api/v1/auth/login', json={'email': email, 'password': pw}); c.cookies.clear(); return {'Authorization': 'Bearer ' + r.json()['token']} if r.status_code == 200 else None
        boss, mgr = login('admin@aeromind.local'), login('manager@aeromind.local'); me = c.get('/api/v1/auth/me', headers=boss).json(); pw = 'SafePassword1!'
        assert set(me['permissions']) == {'inspect', 'manage', 'delete', 'train', 'activity'}
        make = lambda h=boss, **k: c.post('/api/v1/users', headers=h, json={'email': 'pat@example.com', 'name': 'Pat', 'role': 'viewer', 'password': pw, **k})
        assert make(mgr).status_code == 403 and make(permissions=['fly']).status_code == 422 and make(email='nope').status_code == 422 and make(role='boss').status_code == 422
        u = make().json(); url = f"/api/v1/users/{u['id']}"; edit = lambda h=boss, **k: c.patch(url, headers=h, json=k)
        assert u['permissions'] == [] and not u['custom_permissions'] and make(email='PAT@example.com').status_code == 409
        for r in (c.get('/api/v1/users', headers=mgr), c.get('/api/v1/users/permissions', headers=mgr), edit(mgr, name='X y'), c.delete(url, headers=mgr)): assert r.status_code == 403
        pat = login('pat@example.com', pw); inspection = lambda: c.post('/api/v1/inspections', headers=pat, json={'site_id': 1, 'label': 'By Pat'})
        assert inspection().status_code == 403 and c.get('/api/v1/activity', headers=pat).status_code == 403
        # one person's own permissions, at once and nothing more than chosen
        x = edit(permissions=['manage', 'activity']).json(); assert x['permissions'] == ['manage', 'activity'] and x['custom_permissions'] and x['role'] == 'viewer'
        i = inspection(); assert i.status_code == 201 and c.get('/api/v1/activity', headers=pat).status_code == 200
        r = c.delete(f"/api/v1/inspections/{i.json()['id']}", headers=pat); assert r.status_code == 403 and 'permission' in r.json()['detail']
        assert c.post('/api/v1/training/runs', headers=pat, json={'source_model': 'x'}).status_code == 403 and c.get('/api/v1/users', headers=pat).status_code == 403
        assert c.post(f"/api/v1/inspections/{i.json()['id']}/media", headers=pat, files={'file': ('a.jpg', b'\xff\xd8\xff\xd9', 'image/jpeg')}).status_code == 403
        assert edit(permissions=[]).json()['custom_permissions'] is False  # exactly the role's own
        assert edit(role='manager', permissions=['inspect']).json()['permissions'] == ['inspect'] and edit(role='inspector').json()['custom_permissions'] is False
        # details
        x = edit(name=' Pat Lee ', email=' Pat.Lee@Example.com ').json(); assert (x['name'], x['email']) == ('Pat Lee', 'pat.lee@example.com')
        assert edit(email='ADMIN@aeromind.local').status_code == 409 and login('pat@example.com', pw) is None and login('pat.lee@example.com', pw)
        # off, on again, new password: earlier sign-ins stay ended
        assert edit(active=False).json()['active'] is False and login('pat.lee@example.com', pw) is None and edit(active=True).json()['active']
        assert c.get('/api/v1/auth/me', headers=pat).status_code == 401
        pat = login('pat.lee@example.com', pw); edit(password='AnotherSafe2!'); assert c.get('/api/v1/auth/me', headers=pat).status_code == 401 and login('pat.lee@example.com', pw) is None
        # the administrator cannot lock everyone out
        mine = f"/api/v1/users/{me['id']}"; assert c.delete(mine, headers=boss).status_code == 409
        for k in ({'role': 'viewer'}, {'active': False}): assert c.patch(mine, headers=boss, json=k).status_code == 409
        pat = login('pat.lee@example.com', 'AnotherSafe2!'); assert c.delete(url, headers=boss).status_code == 204 and c.delete(url, headers=boss).status_code == 404
        assert c.get('/api/v1/auth/me', headers=pat).status_code == 401 and login('pat.lee@example.com', 'AnotherSafe2!') is None
        # the record: who changed what, without passwords or addresses; the deleted person's work keeps their name
        f = c.get('/api/v1/activity', headers=boss, params={'kinds': 'user'}).json()['events']; f = [e for e in f if e['label'] in ('Pat', 'Pat Lee')]
        assert (f[0]['action'], f[0]['user_name'], f[-1]['action']) == ('deleted', me['name'], 'created') and any('Password reset' in (e['changes'] or []) for e in f)
        assert '@' not in str(f) and 'AnotherSafe' not in str(f)
        assert next(x for x in c.get('/api/v1/inspections', headers=boss).json() if x['id'] == i.json()['id'])['created_by'] == 'Pat'

def test_a_tower_without_location_is_placed_from_its_photos():
    from app.database import SessionLocal
    from app.models import Site
    with TestClient(app) as c:
        def tower(code, photos):
            with SessionLocal() as db: s = Site(code=code, name=code); db.add(s); db.commit(); sid = s.id
            i = c.post('/api/v1/inspections', json={'site_id': sid, 'label': 'Survey'}).json()['id']
            for n, p in enumerate(photos): assert c.post(f'/api/v1/inspections/{i}/media', files={'file': (f'{n}.jpg', p, 'image/jpeg')}).status_code == 201
            return sid, lambda: c.post(f'/api/v1/sites/{sid}/locate-from-photos')
        # round the tower, with one photo without GPS and one from the drive there
        around = [_gps_jpeg(20 + a, 77 + b) for a, b in ((.0003, 0), (-.0003, 0), (0, .0003), (0, -.0003), (0, 0))]
        sid, place = tower('LFP-1', around + [_gps_jpeg(None), _gps_jpeg(20.5, 77.5)])
        r = place(); assert r.status_code == 200 and r.json()['photos_used'] == 5 and abs(r.json()['latitude'] - 20) < 2e-5 and abs(r.json()['longitude'] - 77) < 2e-5
        assert place().status_code == 409  # never moves a tower that has a location
        row = next(s for s in c.get('/api/v1/overview').json()['sites'] if s['id'] == sid); assert row['latitude'] == r.json()['latitude']
        for code, photos in (('LFP-2', []), ('LFP-3', [_gps_jpeg(None)]), ('LFP-4', [_gps_jpeg(10, 70), _gps_jpeg(20, 77)])):
            sid, place = tower(code, photos); assert place().status_code == 422 and c.get('/api/v1/sites').json() and next(s for s in c.get('/api/v1/sites').json() if s['id'] == sid)['latitude'] is None

def test_a_3d_build_uses_the_chosen_media_source(monkeypatch):
    np = pytest.importorskip('numpy')
    from app import main, reconstruct as rc
    from app.database import SessionLocal
    from app.models import Media
    monkeypatch.setattr(rc, 'status', lambda: 'ready'); monkeypatch.setattr(rc, 'MAX_IMAGES', 30); got = {}
    def fake_run(work, photos, videos, dense, progress):
        got.update(photos=len(photos), videos=len(videos)); (work / 'web').mkdir(parents=True); rc.write_ply(work / 'web' / 'points.ply', np.zeros((3, 3), np.float32)); (work / 'web' / 'cameras.json').write_text('[]')
        return {'registered_images': 3, 'images_total': 3, 'sparse_points': 10, 'models_found': 1, 'dense': dense, 'seconds': 1, 'files': {'web_points': 'web/points.ply'}}
    monkeypatch.setattr(rc, 'run', fake_run)
    with TestClient(app) as c:
        i = c.post('/api/v1/inspections', json={'site_id': 1, 'label': 'Source'}).json()['id']; url = f'/api/v1/inspections/{i}'
        def add(n, kind, ext):
            with SessionLocal() as db:
                for k in range(n):
                    key = f'src-{i}-{k}.{ext}'; (main.ROOT / key).write_bytes(b'x'); db.add(Media(inspection_id=i, filename=f'{k:03d}.{ext}', storage_key=key, content_type=kind, sha256='0', size_bytes=1))
                db.commit()
        plan = lambda: c.get(url + '/reconstruction-plan').json()
        def build(**p):
            got.clear(); r = c.post(url + '/reconstruct', params=p); assert r.status_code == 202, r.text
            return c.get(url + '/models').json()[0]['quality']['media'], (got['photos'], got['videos']), r.json()['detail']
        assert plan()['recommended'] is None and c.post(url + '/reconstruct').status_code == 409
        add(5, 'image/jpeg', 'jpg'); assert plan()['recommended'] == 'images' and c.post(url + '/reconstruct', params={'source': 'videos'}).status_code == 409
        add(1, 'video/mp4', 'mp4'); p = plan(); assert p['recommended'] == 'videos' and 'only 5 photos' in p['reason'] and all(o['available'] for o in p['options'].values()) and 'Run AI detection' in p['options']['videos']['note']
        m, used, detail = build(); assert m == {'source': 'videos', 'auto': True, 'photos': 0, 'photos_total': 5, 'videos': 1} and used == (0, 1)
        m, used, _ = build(source='images'); assert m['source'] == 'images' and not m['auto'] and used == (5, 0)
        assert build(source='both')[1] == (5, 1)
        add(35, 'image/jpeg', 'jpeg'); p = plan(); assert p['recommended'] == 'images' and p['options']['images']['summary'].startswith('30 of 40')
        m, used, _ = build(source='images', auto=True); assert m['auto'] and used == (30, 0)
        assert build(source='both')[1] == (20, 1)  # room left for the video's frames
        assert c.post(url + '/reconstruct', params={'source': 'lidar'}).status_code == 422 and c.get('/api/v1/inspections/999999/reconstruction-plan').status_code == 404
        # a dense model made from it says the same; a failed build too
        monkeypatch.setattr(rc, 'densify', lambda src, work, progress, q: fake_run(work, [], [], True, progress)); sid = next(x for x in c.get(url + '/models').json() if x['quality']['media']['source'] == 'videos')['id']
        assert c.post(f'/api/v1/models/{sid}/densify').status_code == 202 and c.get(url + '/models').json()[0]['quality']['media']['source'] == 'videos'
        monkeypatch.setattr(rc, 'run', lambda *a, **k: (_ for _ in ()).throw(rc.Failed('no overlap'))); c.post(url + '/reconstruct', params={'source': 'videos'}); q = c.get(url + '/models').json()[0]['quality']; assert q['error'] and q['media']['source'] == 'videos'

def test_a_video_build_contains_the_frames_detection_looked_at(tmp_path):
    cv2 = pytest.importorskip('cv2'); np = pytest.importorskip('numpy')
    from types import SimpleNamespace as NS
    from app import frames, reconstruct as rc
    v = tmp_path / 'abc_DJI.mp4'; w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*'mp4v'), 30, (160, 120)); rng = np.random.default_rng(0)
    for i in range(200): w.write(cv2.GaussianBlur(rng.integers(0, 255, (120, 160, 3), np.uint8), (5, 5), 1 + i % 4))
    w.release()
    seen = frames.extract(v, tmp_path / 'seen', telemetry=[]); numbers = {f[0] for f in seen}
    media = [NS(id=1, parent_media_id=None, content_type='video/mp4', filename='DJI.mp4', storage_key='x/videos/abc_DJI.mp4', frame_index=None)] \
          + [NS(id=10 + k, parent_media_id=1, content_type='image/jpeg', filename='f', storage_key=f'x/{f[0]}.jpg', frame_index=f[0]) for k, f in enumerate(seen)]
    names = rc.image_names(media, by_frame_number=True); assert rc.image_names(media)[10] == 'frames/10.jpg'
    for k, review in enumerate((None, {str(v): [f[:3] for f in seen]})):  # detection runs after the build, or ran before it
        work = tmp_path / f'w{k}'; work.mkdir(); img, n = rc.prepare_images(work, [], [v], work / 'log', review)
        files = sorted(p.relative_to(img).as_posix() for p in img.rglob('*.jpg')); assert len(files) == n == 20  # still one per 10 frames
        assert len(numbers) == 7 and {names[m.id] for m in media[1:]} <= set(files) and not (work / 'review_frames').exists()
        for f in seen: assert np.array_equal(cv2.imread(str(img / rc.frame_name(v, f[0]))), cv2.imread(str(f[2])))  # the very same picture
        gaps = np.diff([int(f[-10:-4]) for f in files]); assert gaps.max() <= 30
    # a small budget is shared between the videos, and still holds frames detection looked at
    old, rc.MAX_IMAGES = rc.MAX_IMAGES, 8
    try:
        v2 = tmp_path / 'second.mp4'; v2.write_bytes(v.read_bytes()); work = tmp_path / 'w9'; work.mkdir(); img, n = rc.prepare_images(work, [], [v, v2], work / 'log')
        assert n == 8 and {p.parent.name: len(list(p.parent.iterdir())) for p in img.rglob('*.jpg')} == {'abc_DJI': 4, 'second': 4} and all(int(p.stem) in numbers for p in img.rglob('*.jpg'))
    finally: rc.MAX_IMAGES = old

def test_uploaded_files_belong_to_one_inspection_of_one_tower():
    with TestClient(app) as c:
        ins = []
        for code in ('VIS-1', 'VIS-1', 'VIS-2'):  # two inspections of one tower, one of another
            s = next((x for x in c.get('/api/v1/sites').json() if x['code'] == code), None) or _add_site(c, {'code': code, 'name': code}).json()
            i = c.post('/api/v1/inspections', json={'site_id': s['id'], 'label': code}).json()['id']; ins.append(i)
            m = c.post(f'/api/v1/inspections/{i}/media', files={'file': (f'photo-{i}.jpg', _drone_jpeg(1), 'image/jpeg')}).json()
            p = c.post(f'/api/v1/inspections/{i}/pointclouds', files={'file': (f'cloud-{i}.xyz', b'0 0 0\n1 1 1\n', 'text/plain')}); assert p.status_code in (200, 201), p.text
        files = {i: c.get(f'/api/v1/inspections/{i}/media').json() for i in ins}
        for i in ins:
            assert [x['filename'] for x in files[i]] == [f'photo-{i}.jpg'] and all(x['inspection_id'] == i for x in files[i])
            assert [x['filename'] for x in c.get(f'/api/v1/inspections/{i}/pointclouds').json()] == [f'cloud-{i}.xyz']
        # another inspection's file cannot be deleted from here either
        c.post(f'/api/v1/inspections/{ins[0]}/media/delete', json={'media_ids': [files[ins[2]][0]['id']]}); assert len(c.get(f'/api/v1/inspections/{ins[2]}/media').json()) == 1
