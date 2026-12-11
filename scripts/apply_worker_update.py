"""Apply a reviewed incremental Worker package, preserving unrelated files/Git."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import os
import time
from datetime import datetime


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def close_owned_operator(repo, process):
    """Close only this repository's tray process; never its daemon or trainer."""
    import psutil
    cmd=process.cmdline()
    if len(cmd)<3 or Path(cmd[1]).resolve()!=repo/'worker.py' or cmd[-1]!='ui':return False
    root=Path(cmd[cmd.index('--root')+1]).resolve() if '--root' in cmd else Path(os.environ['LOCALAPPDATA'])/'ALPR_Worker'
    marker=root/'operator.json'
    if not marker.is_file():return False
    info=json.loads(marker.read_text('utf-8-sig'))
    if info.get('pid')!=process.pid or abs(info.get('created',0)-process.create_time())>=.1:return False
    command=root/'operator_command.json';temporary=command.with_name(command.name+'.installer-tmp')
    temporary.write_text(json.dumps(dict(view='exit',at=time.time())),encoding='utf-8');temporary.replace(command)
    try:process.wait(4)
    except psutil.TimeoutExpired:
        heartbeat=root/'operator_ui_status.json'
        state=json.loads(heartbeat.read_text('utf-8-sig')) if heartbeat.is_file() else {}
        if time.time()-state.get('at',0)<15:
            raise RuntimeError('Panel Workera nadal pracuje. Zamknij jego ikonę i ponów aktualizację.')
        # A stale UI (e.g. missing icon callback) cannot process the exit request.
        # The operator already accepted closing the tray in the install dialog.
        process.terminate();process.wait(5)
    print('Zamknięto obsługę zasobnika; treningi i dane nie są usuwane.')
    return True


def main():
    parser=argparse.ArgumentParser(description='Kontrolowana aktualizacja ALPR Worker')
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--package',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args();repo=args.repo.resolve();package=args.package.resolve()
    if not (repo/'main.py').is_file():raise ValueError('To nie jest katalog ALPR Desktop z main.py.')
    import psutil
    processes=list(psutil.process_iter(['pid','cmdline','cwd']))
    for process in processes:
        cmd=process.info['cmdline'] or []
        if 'alpr_worker.runner' in cmd or 'auto_annotation_tool.training.training_worker' in cmd:
            raise RuntimeError('Trwa proces treningowy. Aktualizacja kodu jest zablokowana do jego zakończenia.')
    for process in processes:
        try:
            cmd=process.info['cmdline'] or []
            if args.apply and close_owned_operator(repo,process):continue
            # A runner deliberately changes cwd to its private job directory.
            # A legacy runner lacks a source-repository marker; refuse updates
            # while any such training is active rather than miss it by cwd.
            if 'alpr_worker.runner' in cmd or 'auto_annotation_tool.training.training_worker' in cmd or (any(str(x).endswith(('worker.py','main.py')) for x in cmd) and (process.info['cwd']==str(repo) or any(str(repo) in str(x) for x in cmd))):
                raise RuntimeError(f'Worker/proces treningowy {process.pid} nadal działa. Zakończ zadanie i zatrzymaj demona przed aktualizacją.')
        except psutil.Error:pass
    manifest=json.loads((package/'manifest.json').read_text('utf-8'))
    changes=[]
    for row in manifest['files']:
        name=row['path'];relative=PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or ':' in name or '\\' in name:raise ValueError('Nieprawidłowa ścieżka pakietu')
        target=repo/name;source=package/'payload'/name
        if not target.resolve().is_relative_to(repo) or not source.resolve().is_relative_to(package):raise ValueError('Ścieżka wychodzi poza katalog docelowy')
        if sha(source)!=row['sha256']:raise ValueError('Uszkodzony plik pakietu: '+name)
        if target.exists() and not target.is_file():
            raise ValueError('Oczekiwano pliku, ale istnieje katalog lub inny obiekt: '+name)
        current=sha(target) if target.is_file() else None
        if current==row['sha256']:continue
        if current not in row['accepted_before']:
            if current is None:
                raise ValueError('Brakuje pliku wymaganego przez ten pakiet: '+name+'. Aktualizację wstrzymano przed kopiowaniem.')
            raise ValueError('Plik ma nieznaną wersję: '+name+' (SHA-256: '+current+'). Aktualizację wstrzymano; niczego nie nadpisano.')
        changes.append((source,target))
    print('Pliki do aktualizacji:',len(changes),'/',len(manifest['files']))
    if not args.apply:
        print('Kontrola zakończona. Aby zastosować, dodaj --apply. Workspace, .git i ustawienia pozostają bez zmian.');return
    backup=repo/'output/worker_update_backup'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for source,target in changes:
        if target.is_file():
            dest=backup/target.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,dest)
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.worker-update-tmp')
        if temporary.exists():raise ValueError('Pozostał plik po przerwanym zapisie: '+str(temporary))
        shutil.copyfile(source,temporary)
        if sha(temporary)!=sha(source):raise OSError('Błąd integralności przy kopiowaniu')
        temporary.replace(target)
    print('Kod zaktualizowany. Kopia poprzednich plików:',backup)


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,RuntimeError) as exc:
        print('Aktualizacja wstrzymana: '+str(exc),file=sys.stderr)
        raise SystemExit(1)
