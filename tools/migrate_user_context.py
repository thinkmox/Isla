"""Offline migration inventory. Never upgrades summaries to verified evidence."""
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def inventory(root, output):
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    paths=[root/'memory'/n for n in ('MEMORY.md','SELF.md','ROLE_CONTRACT.md')]
    paths += sorted((root/'data').glob('*.db'))
    for path in paths:
        if not path.exists():continue
        relative=str(path.relative_to(root))
        if path.suffix=='.db':
            # SQLite backup includes committed WAL contents.
            with closing(sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True)) as src:
                candidate=output/('snapshot-'+uuid.uuid4().hex+'.db')
                with closing(sqlite3.connect(candidate)) as dst:src.backup(dst)
            digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
            target=output/(digest+'-'+path.name)
            if target.exists():candidate.unlink()
            else:candidate.replace(target)
            records.append(dict(path=relative,backup=str(target),sha256=digest,kind='database'))
            with closing(sqlite3.connect(target)) as db:
                tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if 'state' in tables:
                    for kind,key,body,evidence in db.execute("SELECT kind,key,body,evidence FROM state WHERE kind='relationship' ORDER BY key"):
                        records.append(dict(path=relative,location='state:'+kind+':'+key,text=body,evidence=evidence,
                                            sha256=digest,classification='pending_review',status='unverified'))
            continue
        body=path.read_text(encoding='utf-8')
        digest=hashlib.sha256(body.encode()).hexdigest()
        target=output/(digest+'-'+path.name)
        if not target.exists():target.write_text(body,encoding='utf-8')
        for line,text in enumerate(body.splitlines(),1):
            if text.strip():records.append(dict(path=relative,line=line,text=text,sha256=digest,
                classification='pending_review',status='unverified',reason='archive alone is not direct evidence'))
    manifest=output/'manifest.json'
    payload=dict(format=1,production_changed=False,records=records)
    manifest.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    return payload

def publish_review(service, manifest, review, identities):
    """Publish reviewed direct evidence. identities is an operator-supplied trusted export,
    mapping experience IDs to channel sender IDs; model-generated user IDs are rejected.
    Archive-only entries remain unverified and are never injected as settings.
    """
    reports=[]
    for decision in review:
        record=manifest['records'][decision['record']]
        user=identities.get(str(decision.get('evidence_id')))
        archive_user=identities.get('archive_owner')
        classification=decision['classification']
        provenance=dict(path=record.get('path'),line=record.get('line'),location=record.get('location'),sha256=record.get('sha256'))
        if classification in {'history','pending_inference','pending_agreement'}:
            if not archive_user:raise ValueError('archive requires trusted owner mapping')
            identity=service.archive(archive_user,record['text'],provenance=provenance,classification=classification)
            reports.append(dict(record=decision['record'],status='archived_unverified',id=identity))
            continue
        if classification not in {'agreement','fact'} or not user:
            raise ValueError('direct evidence and trusted identity mapping required')
        with service.authority.connect() as db:
            evidence=db.execute('SELECT source,body,trace,happened FROM experiences WHERE id=?',(decision['evidence_id'],)).fetchone()
        if not evidence or evidence[0]!='chat':raise ValueError('migration evidence must be direct chat')
        quote=decision['quote']
        if not quote or quote not in evidence[1]:raise ValueError('migration evidence span mismatch')
        change={k:decision[k] for k in ('key','body','quote')}
        change.update(kind=classification,scope=decision.get('scope','global'),strength=decision.get('strength','hard'),temporal=decision.get('temporal','current'))
        identity_source=dict(path=record.get('path'),line=record.get('line'),location=record.get('location'),text=record.get('text'),evidence_id=decision['evidence_id'])
        request='migration:'+hashlib.sha256(json.dumps(dict(change=change,source=identity_source,user=user),sort_keys=True).encode()).hexdigest()
        version=service.update(user,[change],expected_version=service.read(user)[0],request=request,
                               source='experience:'+str(decision['evidence_id']),message=evidence[1],observed_at=evidence[3])
        if classification=='agreement' and str(record.get('location','')).startswith('state:relationship:'):
            entry=next(e for e in service.query(user,history=True) if e['version']==version)
            service.mark_legacy_migrated(record['location'],record['text'],user,entry['id'])
        reports.append(dict(record=decision['record'],status='published',user=user,version=version,source=provenance))
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--output',required=True)
    parser.add_argument('--review',type=Path)
    parser.add_argument('--identities',type=Path)
    parser.add_argument('--database',type=Path)
    args=parser.parse_args()
    manifest=inventory(args.root,args.output)
    if args.review:
        if not args.identities or not args.database:parser.error('review requires identities and database')
        from agent.autonomy import AutonomyStore
        from agent.user_context import UserContext
        result=publish_review(UserContext(AutonomyStore(args.database)),manifest,
                              json.loads(args.review.read_text(encoding='utf-8-sig')),
                              json.loads(args.identities.read_text(encoding='utf-8-sig')))
        (Path(args.output)/'publication.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
