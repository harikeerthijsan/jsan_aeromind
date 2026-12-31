"""The drone photo that places a tower on the map: its GPS position (DJI XMP or EXIF), checked before anything is saved."""
from __future__ import annotations

import io, math, uuid
from pathlib import Path
from fastapi import HTTPException
from . import media_paths, scale

MAX_BYTES = 100 * 1024 * 1024
PIN_MAX_M = 500.0      # the pin may be moved from the drone to the tower itself, not to another place
NEARBY_M = 100.0       # another tower this close is pointed out (it may be the same one)

def distance_m(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * scale.EARTH_R * math.asin(min(1.0, math.sqrt(h)))

def read(head: bytes) -> dict:
    """{'latitude', 'longitude', 'camera', 'taken_at'} from the photo's first bytes, or a 422 that says what is wrong."""
    if head[:3] != b'\xff\xd8\xff': raise HTTPException(422, 'Upload the drone photo as the original JPEG file (.jpg)')
    p = scale.read_position(head)
    if not p: raise HTTPException(422, 'This photo has no GPS position. Use the original file from the drone: screenshots, edited copies and photos sent through chat apps lose it')
    lat, lon = p['lat'], p['lon']
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180): raise HTTPException(422, 'The GPS position in this photo is not valid. Use another photo')
    if abs(lat) < .01 and abs(lon) < .01: raise HTTPException(422, 'The drone had no GPS fix when it took this photo (position 0, 0). Use another photo')
    camera = taken = None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(head)) as im: ex = im.getexif()
        text = lambda v: str(v).replace('\0', '').strip() if v else ''
        camera = ' '.join(dict.fromkeys(filter(None, (text(ex.get(0x010F)), text(ex.get(0x0110)))))) or None
        taken = text(ex.get_ifd(0x8769).get(0x9003) or ex.get(0x0132)) or None
    except Exception: pass
    return {'latitude': round(lat, 7), 'longitude': round(lon, 7), 'camera': camera, 'taken_at': taken}

def receive(upload) -> tuple[bytes, dict]:
    """(file, read() of it) of an uploaded photo that really is a readable picture."""
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES: raise HTTPException(413, 'The photo is larger than 100 MB')
    return data, read(data)

def preview(data: bytes) -> bytes:
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.draft('RGB', (1280, 1280)); im = ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((960, 960))
            out = io.BytesIO(); im.save(out, 'JPEG', quality=82); return out.getvalue()
    except Exception: raise HTTPException(422, 'This photo cannot be opened: the file is damaged or incomplete') from None

def key_for(code: str, filename: str | None) -> str:
    return f"sites/{media_paths._segment(code, 'SITE')}/location/{uuid.uuid4().hex[:12]}_{media_paths._segment(Path(filename or 'photo').stem, 'photo', 70)}.jpg"

def preview_key(key: str) -> str: return key[:-len('.jpg')] + '.preview.jpg'

def check_pin(lat, lon, photo_lat, photo_lon):
    d = distance_m((lat, lon), (photo_lat, photo_lon))
    if d > PIN_MAX_M: raise HTTPException(422, f'The location is {d / 1000:,.1f} km from where the drone photo was taken. Move the pin within {PIN_MAX_M:.0f} m of it, or upload a photo of this tower')

def middle(points):
    """((lat, lon), photos used): the median of the photo positions, or None when most were not taken around one place."""
    from statistics import median
    mid = lambda ps: (round(median(p[0] for p in ps), 7), round(median(p[1] for p in ps), 7))
    near = [p for p in points if distance_m(p, mid(points)) <= PIN_MAX_M]
    return (mid(near), len(near)) if len(near) > len(points) / 2 else None
