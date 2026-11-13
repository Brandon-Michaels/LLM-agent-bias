"""Execution-only acceleration. Parent experiment artifacts are never rewritten."""
import os, json, hashlib, shutil, time, fcntl
from pathlib import Path

PERFORMANCE_KEYS = {'workers', 'request_delay'}

def setup_cache_paths(root):
    root=Path(root)
    paths={'XDG_CACHE_HOME':root/'cache/xdg','XDG_CONFIG_HOME':root/'cache/config',
           'VLLM_CACHE_ROOT':root/'cache/vllm','VLLM_CONFIG_ROOT':root/'cache/vllm_config',
           'TRITON_CACHE_DIR':root/'cache/triton','TORCHINDUCTOR_CACHE_DIR':root/'cache/torchinductor',
           'HF_HOME':root/'cache/huggingface','MPLCONFIGDIR':root/'cache/matplotlib'}
    for key,path in paths.items():
        path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    os.environ['VLLM_NO_USAGE_STATS']='1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def validate_config(old,new):
    changes=[k for k in set(old)|set(new) if k not in PERFORMANCE_KEYS and old.get(k)!=new.get(k)]
    if changes:raise RuntimeError('Cannot reuse parent results: experiment settings differ: '+', '.join(sorted(changes)))

def prepare_resume(parent,root,config):
    parent=Path(parent).resolve();root=Path(root).resolve()
    old=json.loads((parent/'manifest.json').read_text());validate_config(old,config)
    identity=hashlib.sha256(json.dumps({'parent':parent.name,'manifest':old},sort_keys=True).encode()).hexdigest()[:16]
    child=root/'accelerated_runs'/identity;child.mkdir(parents=True,exist_ok=True)
    writer=(child/'writer.lock').open('a+')
    try:fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:writer.close();raise RuntimeError('Accelerated run already has a live writer.')
    try:
        # Read-open the existing lock: do not modify any parent files, even metadata.
        with (parent/'writer.lock').open('r') as parent_lock:
            try:fcntl.flock(parent_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('Original run is still active. Stop it before making the resume snapshot.')
            if not (child/'resume_snapshot.json').exists():
                hashes={};counts={}
                for folder in ['tasks','calls','replays']:
                    target=child/folder;target.mkdir(exist_ok=True)
                    sources=sorted((parent/folder).glob('*.json'));counts[folder]=len(sources)
                    for source in sources:
                        # Refuse damaged records instead of silently discarding completed work.
                        json.loads(source.read_text())
                        rel=str(Path(folder)/source.name);hashes[rel]=sha(source)
                        out=target/source.name
                        if out.exists():
                            if sha(out)!=hashes[rel]:raise RuntimeError('Interrupted snapshot differs: '+str(out))
                            continue
                        # Independent copies: writes in the child cannot alter original inodes.
                        tmp=out.with_suffix('.part');shutil.copy2(source,tmp);tmp.replace(out)
                        if sha(out)!=hashes[rel]:raise RuntimeError('Checkpoint copy verification failed: '+rel)
                atomic_json(child/'resume_snapshot.json',{'parent':str(parent),'parent_manifest_sha256':sha(parent/'manifest.json'),
                             'counts':counts,'checkpoint_sha256':hashes,'copied_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
                atomic_json(child/'parent_manifest.json',old)
        return child,writer
    except BaseException:
        writer.close();raise
