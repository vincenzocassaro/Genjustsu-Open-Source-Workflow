"""Inference dispatch shared by the UI and CLI; hosted transports stay isolated."""
from pathlib import Path
import json
from config import generation_provider

CAPABILITIES = {
    'enhancor': {'local': False, 'scope': 'person', 'hd_upgrade': True},
    'fal': {'local': False, 'scope': 'person', 'hd_upgrade': True},
    'facefusion': {'local': True, 'scope': 'face', 'hd_upgrade': False},
}


def job_provider(folder):
    folder = Path(folder)
    for name in ('generation.json', 'facefusion-config.json'):
        if (folder/name).exists():
            return json.loads((folder/name).read_text()).get('provider', 'enhancor')
    return 'enhancor'


def submit(folder, prompt=None, sirio=None, tein=None, status=print, provider=None):
    local_job = (Path(folder)/'facefusion-config.json').exists()
    provider = provider or ('facefusion' if local_job else generation_provider())
    if provider not in CAPABILITIES:
        raise ValueError('Unknown generation provider.')
    if (provider == 'facefusion') != local_job:
        raise ValueError('The selected backend requires its own preparation. Prepare a new job.')
    if provider == 'facefusion':
        if sirio or tein:
            raise ValueError('Local identity references are fixed before target review. Prepare a new job to change them.')
        from facefusion_bridge import submit as local_submit
        return local_submit(folder)
    if not prompt or not sirio:
        raise ValueError('Hosted generation requires a prompt and character reference.')
    from seedance_bridge import submit as hosted_submit
    return hosted_submit(folder, prompt, sirio, tein, status, provider=provider)


def wait_and_finish(folder, request_id, status=print):
    if job_provider(folder) == 'facefusion':
        from facefusion_bridge import wait_and_finish as collect
    else:
        from seedance_bridge import wait_and_finish as collect
    return collect(folder, request_id, status)


def submit_hd(folder):
    if job_provider(folder) == 'facefusion':
        raise ValueError('FaceFusion exports at source resolution and has no paid HD upgrade.')
    from seedance_bridge import submit_hd as hosted_hd
    return hosted_hd(folder)


def saved_request_id(folder, response_file):
    from seedance_bridge import saved_request_id as hosted_id
    return hosted_id(folder, response_file)
