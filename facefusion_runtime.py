"""Provision the selected upstream models, without processing media or disabling checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
args = parser.parse_args()
directory = args.directory.resolve()
os.chdir(directory)
sys.path.insert(0, str(directory))
sys.argv = ['facefusion.py', 'headless-run', '--execution-providers', 'coreml',
            '--processors', 'face_swapper', '--face-swapper-model', 'inswapper_128_fp16',
            '--face-mask-types', 'box', 'occlusion']
from facefusion import state_manager
from facefusion.args import apply_args
from facefusion.program import create_program
from facefusion.processors.modules.face_swapper import core as swapper
from facefusion.processors.modules.face_debugger import core as debugger
from facefusion.core import pre_check, common_pre_check

apply_args(vars(create_program().parse_args()), state_manager.init_item)
if not pre_check() or not common_pre_check() or not swapper.pre_check() or not debugger.pre_check():
    raise SystemExit('FaceFusion model provisioning failed.')
inventory = {}
for path in sorted((directory/'.assets/models').glob('*')):
    if path.is_file():
        with path.open('rb') as source:
            inventory[str(path.relative_to(directory))] = hashlib.file_digest(source, 'sha256').hexdigest()
if not inventory:
    raise SystemExit('No provisioned FaceFusion models found.')
(directory/'.tein-models.json').write_text(json.dumps({
    'revision': 'decc6c9d8f8e014878624452c6e8fe208726b4ec', 'files': inventory}, indent=2))
print('FaceFusion weights provisioned. No video was generated.')
