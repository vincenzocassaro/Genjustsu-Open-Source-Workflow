"""Local endpoints use the same persisted job state and artifact review as hosted jobs."""
from pathlib import Path
import json
import shutil
import threading
import uuid
from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse


def register(app, root, runs, jobs):
    def folder_for(ident):
        if len(ident) != 32 or any(c not in '0123456789abcdef' for c in ident):
            raise HTTPException(404)
        folder = runs/ident
        if not (folder/'facefusion-config.json').exists():
            raise HTTPException(404, 'Local job not found.')
        return folder

    def save(ident):
        (runs/ident/'status.json').write_text(json.dumps(jobs[ident]))

    @app.get('/local')
    def local_page():
        return FileResponse(root/'static/facefusion.html')

    @app.post('/jobs/local-facefusion')
    def prepare_local(video: UploadFile = File(...), reference: UploadFile = File(...),
                      replacement_start: float = Form(7), target_anchor: float = Form(7),
                      face_position: int = Form(0), face_distance: float = Form(.3), consent: bool = Form(False)):
        if not consent:
            raise HTTPException(400, 'Confirm consent for the video and reference.')
        if Path(reference.filename or '').suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
            raise HTTPException(400, 'Use a still PNG, JPEG or WebP identity reference.')
        from facefusion_bridge import runtime
        try:
            runtime()
        except (ValueError, OSError) as error:
            raise HTTPException(503, str(error))
        ident = uuid.uuid4().hex
        folder = runs/ident
        folder.mkdir()
        for upload, name in ((video, 'upload.mp4'), (reference, 'identity-upload')):
            with (folder/name).open('wb') as target:
                shutil.copyfileobj(upload.file, target)
        jobs[ident] = {'id': ident, 'state': 'running', 'status': 'Preparing local target review', 'provider': 'facefusion'}
        save(ident)

        def work():
            try:
                from facefusion_bridge import prepare
                def update(message):
                    jobs[ident]['status'] = message
                    save(ident)
                prepare(folder/'upload.mp4', folder, folder/'identity-upload', replacement_start,
                        target_anchor, face_position, face_distance, consent, update)
                jobs[ident].update(state='done', status='Review the entire target-selection preview before swapping.')
            except Exception as error:
                jobs[ident].update(state='error', status=str(error))
            finally:
                (folder/'identity-upload').unlink(missing_ok=True)
                save(ident)
        threading.Thread(target=work, daemon=True).start()
        return jobs[ident]

    @app.post('/jobs/{ident}/generate')
    def generate_local(ident: str):
        folder = folder_for(ident)
        if jobs.get(ident, {}).get('state') == 'running':
            raise HTTPException(409, 'The local job is already running.')
        from generation import submit
        try:
            request_id = submit(folder, provider='facefusion')
        except ValueError as error:
            raise HTTPException(409, str(error))
        jobs[ident] = {'id': ident, 'state': 'running', 'status': 'FaceFusion local render queued', 'provider': 'facefusion'}
        save(ident)

        def work():
            try:
                from generation import wait_and_finish
                def update(message):
                    jobs[ident]['status'] = message
                    save(ident)
                wait_and_finish(folder, request_id, update)
                jobs[ident].update(state='done', status='Local face swap ready with the entire original audio.',
                                   final_url=f'/runs/{ident}/final-preview.mp4')
            except Exception as error:
                jobs[ident].update(state='error', status=str(error))
            save(ident)
        threading.Thread(target=work, daemon=True).start()
        return jobs[ident]

    @app.post('/jobs/{ident}/cancel-local')
    def cancel_local(ident: str):
        folder = folder_for(ident)
        from facefusion_bridge import cancel
        if not cancel(folder):
            raise HTTPException(409, 'No active FaceFusion process to cancel.')
        return {'status': 'Cancellation requested'}

    @app.on_event('startup')
    def mark_interrupted_local_jobs():
        # Never resume or rerun model inference automatically on restart.
        for folder in runs.iterdir():
            saved = folder/'status.json'
            if not folder.is_dir() or not saved.exists():
                continue
            data = json.loads(saved.read_text())
            if data.get('provider') == 'facefusion' and data.get('state') == 'running':
                data.update(state='error', status='Local worker was interrupted. Prepare a new job; no automatic retry.')
                saved.write_text(json.dumps(data))
