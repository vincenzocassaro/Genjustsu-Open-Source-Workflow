"""Mandatory human/agent visual review, bound to the exact prepared assets."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone

FILES=('original.mp4','depth.mp4','mask.mp4','composite-silent.mp4')
def is_mesh(folder):
    p=Path(folder)/'workflow-mode.json'
    return p.exists() and json.loads(p.read_text()).get('mode') in ['face_mesh','depth_mesh']

def fingerprint(folder):
    digest=hashlib.sha256()
    names=list(('workflow-mode.json','original.mp4','face-landmarks.json','composite-silent.mp4','seedance-input.mp4') if is_mesh(folder) else FILES)
    if (Path(folder)/'vace-config.json').exists():
        names=['upload.mp4','reference.png','vace-config.json','runtime.json','model-inventory.json','prompt.txt','review.mp4']
        config=json.loads((Path(folder)/'vace-config.json').read_text())
        directories=('frames','masks','conditioning') if config.get('conditioning_mode')=='inpaint_gray_127' else ('frames','masks')
        for directory in directories:
            paths=sorted((Path(folder)/directory).glob('*.png'))
            config=json.loads((Path(folder)/'vace-config.json').read_text())
            if len(paths)!=config['num_frames']:raise ValueError('VACE needs one source frame and dynamic mask per frame.')
            names += [str(p.relative_to(folder)) for p in paths]
    local=(Path(folder)/'facefusion-config.json').exists()
    if local:names=['workflow-mode.json','upload.mp4','facefusion-source.mp4','facefusion-reference.png','facefusion-config.json','facefusion.ini','facefusion-review.mp4']
    if is_mesh(folder) and json.loads((Path(folder)/'workflow-mode.json').read_text()).get('mode')=='depth_mesh':names+=['depth.mp4','mask.mp4','depth-composite-silent.mp4']
    if (Path(folder)/'replacement-scope.json').exists():names+=['replacement-scope.json']
    for name in names:
        path=Path(folder)/name
        if not path.exists():raise ValueError('Prepare the video and mask before review.')
        digest.update(name.encode())
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def state(folder):
    path=Path(folder)/'mask-review.json'
    saved=json.loads(path.read_text()) if path.exists() else {}
    try:current=fingerprint(folder)
    except ValueError:return {'approved':False,'status':'unavailable','note':'Prepare the video first.'}
    if saved.get('fingerprint')!=current:return {'approved':False,'status':'pending','note':'Review every frame of the VACE segment: visible person coverage, hair, hands, clothing, holes, flicker, other people and foreground occluder exclusion.' if (Path(folder)/'vace-config.json').exists() else 'Review the full target-selection preview. Only the intended face may be outlined, including cuts and occlusions.' if (Path(folder)/'facefusion-config.json').exists() else 'Review the entire prepared input: mask coverage for depth mode; facial tracking and overlay alignment for fast mode.','fingerprint':current}
    return saved

def review(folder,approved,note,expected):
    current=fingerprint(folder)
    if current!=expected:raise ValueError('The mask changed. Reload and review the latest preview.')
    data={'approved':approved,'status':'approved' if approved else 'rejected','note':note,'fingerprint':current,'reviewed_at':datetime.now(timezone.utc).isoformat()}
    (Path(folder)/'mask-review.json').write_text(json.dumps(data,indent=2))
    return data

def require_approved(folder):
    if not state(folder).get('approved'):raise ValueError('Input review required: inspect the whole prepared video and approve its current artifacts before submitting.')
