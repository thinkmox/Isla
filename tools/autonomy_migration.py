"""Bound legacy live state while retaining its complete migration history."""
import json,sqlite3
from datetime import datetime
from pathlib import Path

def migrate(root,contract,seed,stamp,attention_path='data/exploration.db'):
    root=Path(root);now=datetime.now().astimezone()
    if not contract.strip() or len(contract.encode())>600 or len(seed.encode())>800:
        raise ValueError('invalid approved persona budget')
    from agent.autonomy import AutonomyStore
    from agent.autonomy_attention import configure_attention_bounds
    from agent.self_state import SelfStateStore
    authority=AutonomyStore(root/'data/autonomy.db')
    profile=root/'memory/SELF.md';old=profile.read_text(encoding='utf-8') if profile.exists() else ''
    authority.backup([profile,root/'memory/VEDA.md',root/'memory/ROLE_CONTRACT.md'],now)
    if old:
        authority.record(source='self',trace='legacy-profile:'+stamp,material='legacy-profile:'+stamp,body=old,happened=now,eligible=False)
    (root/'memory/ROLE_CONTRACT.md').write_text(contract,encoding='utf-8')
    # The approved seed replaces an oversized legacy summary, not its history.
    current=old if old.strip() and len(old.encode())<=800 else seed
    profile.write_text(current,encoding='utf-8')
    authority.initialize_profile(current,now)
    path=root/attention_path;path.parent.mkdir(parents=True,exist_ok=True)
    states=SelfStateStore(path);db=states._conn;db.row_factory=sqlite3.Row
    rows=db.execute("SELECT * FROM self_states WHERE status!='dropped' ORDER BY CASE WHEN status='fading' THEN 1 ELSE 0 END,last_updated_at DESC,state_id").fetchall()
    eligible=[r for r in rows if len((r['content']+r['stance']+r['unresolved_question']).encode())<=1000 and len((r['metadata_json'] or '').encode())<=2000 and len(r['related_memory_ids'].encode())<=1000]
    keep={r['state_id'] for r in eligible[:8]}
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS autonomy_migration_states(stamp TEXT,state_id TEXT,payload TEXT,PRIMARY KEY(stamp,state_id))')
        for row in rows:
            db.execute('INSERT OR IGNORE INTO autonomy_migration_states VALUES(?,?,?)',(stamp,row['state_id'],json.dumps(dict(row),ensure_ascii=False)))
            if row['state_id'] not in keep:
                meta=json.loads(row['metadata_json'] or '{}');meta['capacity_migration']=stamp
                db.execute("UPDATE self_states SET status='dropped',metadata_json=? WHERE state_id=?",(json.dumps(meta,ensure_ascii=False),row['state_id']))
    configure_attention_bounds(states)
    retained=db.execute("SELECT count(*) FROM self_states WHERE status!='dropped'").fetchone()[0]
    states.close()
    return dict(legacy_self_bytes=len(old.encode()),current_self_bytes=len(current.encode()),archived_states=len(rows),retained_states=retained,retired_states=len(rows)-retained)
