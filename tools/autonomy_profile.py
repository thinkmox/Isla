"""Inspect or roll back the versioned SELF authority (never writes legacy SELF.md)."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent.autonomy import AutonomyStore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=Path('data/autonomy.db'))
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('status')
    sub.add_parser('candidates')
    rollback=sub.add_parser('rollback')
    rollback.add_argument('--expected-version',type=int,required=True)
    rollback.add_argument('--target-version',type=int,required=True)
    rollback.add_argument('--reason',required=True)
    args=parser.parse_args()
    if not args.db.is_file():
        parser.error('authority database does not exist; no state changed')
    store=AutonomyStore(args.db)
    try:
        if args.command=='rollback':
            store.rollback_profile(expected_version=args.expected_version,target_version=args.target_version,reason=args.reason,now=datetime.now().astimezone())
        if args.command=='candidates':
            with store.connect() as db:
                profile=dict(meta=dict(db.execute('SELECT key,value FROM autonomy_meta')),
                             candidates=[dict(key=r[0],proposal=r[1],reason=r[2],evidence_ids=json.loads(r[3])) for r in db.execute('SELECT * FROM persona_pool ORDER BY key')])
        else:
            profile=store.current_profile()
    except Exception as exc:
        parser.exit(1,f'Profile operation failed: {exc}\n')
    print(json.dumps(profile,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
