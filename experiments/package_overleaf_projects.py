#!/usr/bin/env python
"""Publish two independent Overleaf projects under a strict decimal 50 MB cap."""
from pathlib import Path
from datetime import datetime,timezone
import gzip,hashlib,json,shutil,zipfile

ROOT=Path(__file__).resolve().parent.parent
UPLOAD=ROOT/'overleaf_upload'
SOURCE_DATA=ROOT/'outputs/thesis_supplements/data'
LIMIT=50_000_000


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def file_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())


def sync_supplements():
    target=UPLOAD/'thesis/thesis_assets/data';target.mkdir(parents=True,exist_ok=True)
    entries=[];expected=set()
    for src in sorted(SOURCE_DATA.iterdir()):
        if not src.is_file():continue
        compressed=src.stat().st_size>1_000_000 and src.suffix in ['.csv','.json']
        name=src.name+('.gz' if compressed else '')
        dst=target/name;temp=dst.with_name(dst.name+'.tmp')
        if compressed:
            with src.open('rb') as original,temp.open('wb') as output:
                with gzip.GzipFile(filename='',mode='wb',compresslevel=6,fileobj=output,mtime=0) as zipped:
                    shutil.copyfileobj(original,zipped,1<<20)
            h=hashlib.sha256()
            with gzip.open(temp,'rb') as f:
                for block in iter(lambda:f.read(1<<20),b''):h.update(block)
            assert h.hexdigest()==digest(src),src
        else:shutil.copy2(src,temp)
        temp.replace(dst);expected.add(name)
        entries.append(dict(source=src.name,packaged=name,encoding='gzip' if compressed else 'original',
            original_bytes=src.stat().st_size,packaged_bytes=dst.stat().st_size,
            original_sha256=digest(src),packaged_sha256=digest(dst)))
    manifest=target/'supplement_manifest.json'
    previous=json.loads(manifest.read_text()) if manifest.exists() else {'files':[]}
    # Remove only superseded, previously generated supplement names.
    for entry in previous['files']:
        stale=target/entry['packaged']
        if stale.name not in expected and stale.is_file():stale.unlink()
    manifest.write_text(json.dumps(dict(files=entries,lossless_gzip_round_trip_verified=True,
        full_processing_data=str(SOURCE_DATA.relative_to(ROOT))),indent=2)+'\n')


def make_zip(folder,path):
    temp=path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder))
    assert temp.stat().st_size<LIMIT,(path,temp.stat().st_size)
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(path)
    return dict(path=path.name,bytes=path.stat().st_size,sha256=digest(path))


def publish():
    sync_supplements()
    for name,main in [('thesis','thesis.tex'),('presentation','presentation.tex')]:
        folder=UPLOAD/name
        assert (folder/main).is_file(),folder
        assert not any(p.is_symlink() for p in folder.rglob('*')),folder
        assert file_bytes(folder)<LIMIT,(folder,file_bytes(folder))
    report=dict(limit_bytes=LIMIT,units='decimal MB (1 MB = 1,000,000 bytes)',
        thesis_bytes=file_bytes(UPLOAD/'thesis'),presentation_bytes=file_bytes(UPLOAD/'presentation'),
        combined_folder_bytes=0)
    size_file=UPLOAD/'package_sizes.json'
    for _ in range(6):
        size_file.write_text(json.dumps(report,indent=2)+'\n')
        total=file_bytes(UPLOAD)
        if total==report['combined_folder_bytes']:break
        report['combined_folder_bytes']=total
    assert file_bytes(UPLOAD)==report['combined_folder_bytes']<LIMIT
    assert all(p.stat().st_size<LIMIT for p in UPLOAD.rglob('*') if p.is_file())
    archives=[make_zip(UPLOAD/'thesis',ROOT/'thesis_updated_20261108.zip'),
        make_zip(UPLOAD/'presentation',ROOT/'presentation_updated_20261108.zip'),
        make_zip(UPLOAD,ROOT/'overleaf_upload_updated_20261108.zip')]
    old_alias=ROOT/'overleaf_upload_updated_20261107.zip';temp=old_alias.with_suffix('.zip.tmp')
    shutil.copy2(ROOT/'overleaf_upload_updated_20261108.zip',temp);temp.replace(old_alias)
    audit=dict(updated_utc=datetime.now(timezone.utc).isoformat(),**report,archives=archives,
        all_files_and_projects_under_limit=True,standalone_project_archives=True)
    (ROOT/'outputs/_audit/overleaf_size_validation_20261108.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2),flush=True)
    return audit


if __name__=='__main__':publish()
