"""Bounded autonomy state, evidence, versioned SELF authority and audit history.

Profile publication uses evidence and optimistic-version gates; delivery is external.
All mutations use SQLite transactions so concurrent turns cannot exceed caps.
"""
from __future__ import annotations

import json
import sqlite3
import re
import heapq
import hashlib
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode


def canonical_material(material):
    """Drop transport-only URL variants, retain content-bearing query arguments."""
    parsed=urlsplit(material)
    if parsed.scheme.lower() not in {'http','https'} or not parsed.netloc:
        return material
    query=[(k,v) for k,v in parse_qsl(parsed.query,keep_blank_values=True)
           if not k.lower().startswith('utm_')]
    return urlunsplit((parsed.scheme.lower(),parsed.netloc.lower(),parsed.path,
                       urlencode(query),''))


def token_bound(text: str) -> int:
    # Conservative for byte-based model tokenizers; no optional tokenizer dependency.
    return len(text.encode("utf-8"))


def clip(text: str, budget: int) -> str:
    return text.encode("utf-8")[:budget].decode("utf-8", errors="ignore")


class AutonomyStore:
    def __init__(self, path, local_timezone=timezone(timedelta(hours=8))):
        self.local_timezone = local_timezone
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            old_columns={row[1] for row in db.execute('PRAGMA table_info(experiences)')}
            if old_columns and 'material_root' not in old_columns:
                stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
                backup=self.path.with_name(self.path.stem+'.pre-material-revisions-'+stamp+'-'+uuid.uuid4().hex[:8]+'.db')
                destination=sqlite3.connect(backup)
                try:db.backup(destination)
                finally:destination.close()
            db.executescript('''
                CREATE TABLE IF NOT EXISTS experiences (
                    id INTEGER PRIMARY KEY, source TEXT NOT NULL, trace TEXT NOT NULL,
                    material TEXT NOT NULL UNIQUE, body TEXT NOT NULL,
                    happened TEXT NOT NULL, eligible INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS state (
                    kind TEXT NOT NULL, key TEXT NOT NULL, body TEXT NOT NULL,
                    evidence TEXT NOT NULL, expires TEXT, PRIMARY KEY(kind,key));
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY, action TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS reviews (
                    day TEXT PRIMARY KEY, watermark INTEGER NOT NULL,
                    status TEXT NOT NULL, draft TEXT);
                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY, created TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS communication_ids (key TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS usage (
                    day TEXT NOT NULL, kind TEXT NOT NULL, count INTEGER NOT NULL,
                    PRIMARY KEY(day,kind));
                CREATE TABLE IF NOT EXISTS persona_pool (
                    key TEXT PRIMARY KEY, proposal TEXT NOT NULL, reason TEXT NOT NULL,
                    evidence TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS autonomy_meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
                INSERT OR IGNORE INTO autonomy_meta VALUES('persona_revision',0);
                INSERT OR IGNORE INTO autonomy_meta VALUES('persona_reviewed',0);
            ''')
            db.execute('BEGIN IMMEDIATE')
            columns={row[1] for row in db.execute('PRAGMA table_info(experiences)')}
            if 'material_root' not in columns:db.execute('ALTER TABLE experiences ADD COLUMN material_root TEXT')
            if 'body_hash' not in columns:db.execute('ALTER TABLE experiences ADD COLUMN body_hash TEXT')
            for eid,material,body in db.execute('SELECT id,material,body FROM experiences WHERE material_root IS NULL OR body_hash IS NULL').fetchall():
                digest=hashlib.sha256(' '.join(body.split()).encode()).hexdigest()
                db.execute('UPDATE experiences SET material_root=?,body_hash=? WHERE id=?',(material,digest,eid))
            db.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_experience_revision ON experiences(material_root,body_hash)')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def record(self, *, source, trace, material, body, happened, eligible=True):
        if source not in {"chat", "feed", "lookup", "delivery", "self", "recommendation"}:
            raise ValueError("unknown experience source")
        if not trace or not material:
            raise ValueError("trace and canonical material identity required")
        material=canonical_material(material)
        root=material
        digest=hashlib.sha256(' '.join(body.split()).encode()).hexdigest()
        # Own declarations and recommendations are not independent preference evidence.
        eligible = eligible and source in {"chat", "feed", "lookup"}
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            same=db.execute('SELECT id FROM experiences WHERE material_root=? AND body_hash=?',(root,digest)).fetchone()
            if same:return same[0]
            existing=db.execute('SELECT id FROM experiences WHERE material=?',(material,)).fetchone()
            if existing and source not in {'feed','lookup'}:return existing[0]
            if existing:
                material='revision:'+hashlib.sha256(root.encode()).hexdigest()+':'+digest
            db.execute("INSERT OR IGNORE INTO experiences(source,trace,material,body,happened,eligible,material_root,body_hash) VALUES(?,?,?,?,?,?,?,?)",
                       (source, trace, material, body, happened.isoformat(), int(eligible),root,digest))
            return db.execute("SELECT id FROM experiences WHERE material=?", (material,)).fetchone()[0]

    def history(self, limit=100):
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM experiences ORDER BY id DESC LIMIT ?", (limit,))]

    def retrieve_experiences(self, query, *, watermark, limit=4):
        """Bounded archival retrieval, with room for related possible counterexamples.

        Negation is a retrieval cue, never a truth or preference classification.
        Records are streamed so history growth does not create an unbounded summary.
        """
        def grams(text):
            normalized=''.join(c for c in text.casefold() if c.isalnum())
            return {normalized[i:i+2] for i in range(len(normalized)-1)}
        wanted=grams(query[:1600])
        limit=max(0,min(8,limit))
        if not wanted or not limit:return []
        regular=[];contrast=[]
        with self.connect() as db:
            db.row_factory=sqlite3.Row
            for row in db.execute("SELECT * FROM experiences WHERE id<=? AND source IN ('chat','feed','lookup')",(watermark,)):
                terms=grams(row['body'])
                overlap=len(wanted&terms)
                if not overlap:continue
                score=overlap/max(1,len(wanted|terms))
                record=dict(row)
                entry=(score,-row['id'],record)
                heap=contrast if re.search(r'不|没有|从未|并非|\b(?:not|never|no|dislike)\b',row['body'],re.IGNORECASE) else regular
                heapq.heappush(heap,entry)
                if len(heap)>limit:heapq.heappop(heap)
        # Preserve at least one related contrast when it exists, without declaring it true.
        selected=sorted(contrast,reverse=True)[:max(1,limit//2)]
        selected+=sorted(regular+contrast,reverse=True)
        unique={}
        for _,_,record in selected:
            unique.setdefault(record['id'],record)
            if len(unique)==limit:break
        return list(unique.values())

    def set_state(self, kind, key, body, evidence, *, expires=None):
        caps = {"attention": (8, 1000), "candidate": (8, 800), "relationship": (8, 300), "delivery_boundary": (1, 300)}
        if kind not in caps or not key or token_bound(body) > caps[kind][1]:
            raise ValueError("invalid or oversized bounded state")
        if not evidence:
            raise ValueError("state requires experience evidence")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for eid in evidence:
                if not db.execute("SELECT 1 FROM experiences WHERE id=?", (eid,)).fetchone():
                    raise ValueError("unknown evidence")
            if not db.execute("SELECT 1 FROM state WHERE kind=? AND key=?", (kind,key)).fetchone():
                if db.execute("SELECT count(*) FROM state WHERE kind=?", (kind,)).fetchone()[0] >= caps[kind][0]:
                    raise ValueError("capacity reached; explicitly merge or retire first")
            payload = json.dumps(dict(kind=kind,key=key,body=body,evidence=evidence,expires=expires), ensure_ascii=False)
            db.execute("INSERT INTO audit(action,payload) VALUES('set',?)", (payload,))
            db.execute("INSERT OR REPLACE INTO state VALUES(?,?,?,?,?)", (kind,key,body,json.dumps(evidence),expires))

    def retire(self, kind, key, reason):
        with self.connect() as db:
            row = db.execute("SELECT * FROM state WHERE kind=? AND key=?", (kind,key)).fetchone()
            db.execute("INSERT INTO audit(action,payload) VALUES('retire',?)", (json.dumps([row,reason]),))
            db.execute("DELETE FROM state WHERE kind=? AND key=?", (kind,key))

    def preference_evidence(self, ids, *, counterexamples_checked=False):
        if not counterexamples_checked or len(set(ids)) < 3:
            return False
        with self.connect() as db:
            rows = [db.execute("SELECT eligible,happened,material_root FROM experiences WHERE id=?", (i,)).fetchone() for i in set(ids)]
        if not all(r and r[0] for r in rows):return False
        roots={}
        for _,stamp,root in rows:
            roots.setdefault(root,set()).add(datetime.fromisoformat(stamp).astimezone(self.local_timezone).date())
        matching={}
        def assign(root,seen):
            for day in roots[root]:
                if day in seen:continue
                seen.add(day)
                if day not in matching or assign(matching[day],seen):
                    matching[day]=root;return True
            return False
        for root in roots:
            assign(root,set())
            if len(matching)>=3:return True
        return False

    def reserve_lookup(self, now):
        day = now.astimezone(self.local_timezone).date().isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO usage VALUES(?,'search',0)", (day,))
            return db.execute("UPDATE usage SET count=count+1 WHERE day=? AND kind='search' AND count<2", (day,)).rowcount == 1

    def claim_review(self, now):
        # Local 04:00 windows, with a single catch-up, never one call per missed day.
        local = now.astimezone(self.local_timezone)
        day = (local - timedelta(hours=4)).date().isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            revision=db.execute("SELECT value FROM autonomy_meta WHERE key='persona_revision'").fetchone()[0]
            reviewed=db.execute("SELECT value FROM autonomy_meta WHERE key='persona_reviewed'").fetchone()[0]
            # A claim is an attempt, not proof that its experiences were reviewed.
            # Failed/interrupted batches must be included in the next day's review.
            previous = db.execute("SELECT COALESCE(MAX(watermark),0) FROM reviews WHERE status IN ('draft','skipped')").fetchone()[0]
            watermark = db.execute("SELECT COALESCE(MAX(id),?) FROM (SELECT id FROM experiences WHERE id>? ORDER BY id LIMIT 100)", (previous,previous)).fetchone()[0]
            fresh = db.execute("SELECT 1 FROM experiences WHERE id>? AND id<=? AND source IN ('chat','feed','lookup') LIMIT 1", (previous,watermark)).fetchone()
            if db.execute("SELECT 1 FROM reviews WHERE day=?", (day,)).fetchone():
                return None
            needs_review=bool(fresh) or revision>reviewed
            if needs_review:
                natural_day=local.date().isoformat()
                db.execute("INSERT OR IGNORE INTO usage VALUES(?,'review',0)",(natural_day,))
                if db.execute("UPDATE usage SET count=count+1 WHERE day=? AND kind='review' AND count<1",(natural_day,)).rowcount!=1:
                    return None  # No watermarks advanced when today's call budget is spent.
            db.execute("INSERT INTO reviews VALUES(?,?,?,NULL)", (day,watermark,"claimed" if needs_review else "skipped"))
            if not needs_review:
                return None
            db.row_factory = sqlite3.Row
            experiences = [dict(r) for r in db.execute("SELECT * FROM experiences WHERE id>? AND id<=? AND source IN ('chat','feed','lookup') ORDER BY id LIMIT 100", (previous,watermark))]
            prior = [dict(r) for r in db.execute("SELECT * FROM experiences WHERE id<=? AND source IN ('chat','feed','lookup') ORDER BY id DESC LIMIT 30", (previous,))]
            pending=[dict(key=r[0],proposal=r[1],reason=r[2],evidence_ids=json.loads(r[3])) for r in db.execute('SELECT * FROM persona_pool ORDER BY key')]
            linked=list(dict.fromkeys(eid for item in pending for eid in item['evidence_ids']))
            linked_rows=[dict(r) for eid in linked if (r:=db.execute('SELECT * FROM experiences WHERE id=? AND id<=?',(eid,watermark)).fetchone()) is not None]
            prior=list({r['id']:r for r in linked_rows+prior}.values())
            return dict(day=day, watermark=watermark, previous_watermark=previous, experiences=experiences, prior_experiences=prior,pending_candidates=pending,candidate_revision=revision)

    def replace_persona_candidates(self, items, *, expected_revision=None, reviewed=False):
        import hashlib
        if not isinstance(items,list) or len(items)>8:raise ValueError('persona candidate capacity exceeded')
        prepared=[]
        for item in items:
            proposal=item.get('proposal');reason=item.get('reason');ids=item.get('evidence_ids')
            if not isinstance(proposal,str) or not proposal.strip() or not isinstance(reason,str) or not reason.strip() or not isinstance(ids,list) or not ids or len(set(ids))>8:
                raise ValueError('invalid persona candidate')
            if token_bound(proposal)+token_bound(reason)>800:raise ValueError('persona candidate exceeds budget')
            key=hashlib.sha256(' '.join(proposal.split()).encode()).hexdigest()
            prepared.append((key,proposal,reason,json.dumps(sorted(set(ids)))))
        if len({r[0] for r in prepared})!=len(prepared):raise ValueError('duplicate persona candidate')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            revision=db.execute("SELECT value FROM autonomy_meta WHERE key='persona_revision'").fetchone()[0]
            if expected_revision is not None and revision!=expected_revision:raise ValueError('candidate pool changed during review')
            for item in prepared:
                for eid in json.loads(item[3]):
                    if not db.execute('SELECT 1 FROM experiences WHERE id=?',(eid,)).fetchone():raise ValueError('unknown candidate evidence')
            current=[tuple(r) for r in db.execute('SELECT * FROM persona_pool ORDER BY key')]
            if sorted(prepared)!=current:
                db.execute("INSERT INTO audit(action,payload) VALUES('persona_pool_replaced',?)",(json.dumps(dict(before=current,after=prepared)),))
                db.execute('DELETE FROM persona_pool')
                db.executemany('INSERT INTO persona_pool VALUES(?,?,?,?)',prepared)
                revision+=1
                db.execute("UPDATE autonomy_meta SET value=? WHERE key='persona_revision'",(revision,))
            if reviewed:db.execute("UPDATE autonomy_meta SET value=? WHERE key='persona_reviewed'",(revision,))
            return revision

    def finish_review(self, day, draft, status="draft"):
        with self.connect() as db:
            db.execute("UPDATE reviews SET status=?,draft=? WHERE day=? AND status='claimed'", (status,draft,day))

    def backup(self, files, now):
        payload = {str(p): Path(p).read_text(encoding="utf-8") if Path(p).exists() else None for p in files}
        with self.connect() as db:
            latest = db.execute("SELECT payload FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
            if not latest or json.loads(latest[0]) != payload:
                db.execute("INSERT INTO snapshots(created,payload) VALUES(?,?)", (now.isoformat(),json.dumps(payload)))

    def context(self, contract, self_text, now):
        with self.connect() as db:
            rows = db.execute("SELECT kind,body FROM state WHERE expires IS NULL OR expires>? ORDER BY key", (now.isoformat(),)).fetchall()
        raw = {"contract": contract, "self": self_text,
               "relationship": "\n".join(['Proactive delivery: '+b for k,b in rows if k=='delivery_boundary']+[b for k,b in rows if k == "relationship"]),
               "attention": "\n".join(b for k,b in rows if k == "attention")}
        caps = dict(contract=600,self=800,relationship=300,attention=1294)
        parts = {k: clip(v,caps[k]) for k,v in raw.items()}
        report = {k: dict(used=token_bound(parts[k]), clipped=parts[k]!=raw[k]) for k in raw}
        return parts, report

    def create_communication(self, *, key, origin, reason, evidence, expires, now):
        """Shared wake/exploration inbox. Creation never authorizes delivery."""
        if origin not in {"wake", "exploration", "chat"} or not reason.strip():
            raise ValueError("concrete communication reason required")
        if datetime.fromisoformat(expires) <= now:
            raise ValueError("candidate already expired")
        payload = json.dumps(dict(origin=origin, reason=reason, status="pending",
                                  created=now.isoformat()), ensure_ascii=False)
        if token_bound(payload) > 800 or not evidence:
            raise ValueError("oversized or ungrounded communication")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM communication_ids WHERE key=?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
            for eid in evidence:
                if not db.execute("SELECT 1 FROM experiences WHERE id=?", (eid,)).fetchone():
                    raise ValueError("unknown evidence")
            if db.execute("SELECT count(*) FROM state WHERE kind='candidate'").fetchone()[0] >= 8:
                raise ValueError("communication capacity reached")
            db.execute("INSERT INTO communication_ids VALUES(?,?)", (key,payload))
            db.execute("INSERT INTO state VALUES('candidate',?,?,?,?)", (key,payload,json.dumps(evidence),expires))
            db.execute("INSERT INTO audit(action,payload) VALUES('communication_created',?)", (json.dumps(dict(key=key,body=payload)),))
        return json.loads(payload)

    def transition_communication(self, key, status, *, now, reason=""):
        transitions = {"pending": {"held", "cancelled", "claimed", "expired"},
                       "held": {"pending", "cancelled", "expired"},
                       "claimed": {"delivered", "failed", "cancelled"},
                       "failed": {"pending", "cancelled", "expired"}}
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body,expires FROM state WHERE kind='candidate' AND key=?", (key,)).fetchone()
            if not row:
                raise ValueError("unknown communication candidate")
            payload = json.loads(row[0])
            if status not in transitions.get(payload["status"], set()):
                raise ValueError("invalid communication transition")
            if status in {"pending", "claimed"} and datetime.fromisoformat(row[1]) <= now:
                raise ValueError("expired communication candidate")
            if status=='claimed' and db.execute("SELECT 1 FROM state WHERE kind='candidate' AND key!=? AND json_extract(body,'$.status')='claimed' AND julianday(expires)>julianday(?) LIMIT 1",(key,now.isoformat())).fetchone():
                raise ValueError('another communication is in flight')
            payload.update(status=status, updated=now.isoformat(), outcome_reason=reason)
            db.execute("INSERT INTO audit(action,payload) VALUES('communication',?)", (json.dumps(dict(key=key,**payload)),))
            db.execute("UPDATE communication_ids SET payload=? WHERE key=?", (json.dumps(payload),key))
            if status in {"cancelled", "expired", "delivered", "failed"}:
                # Terminal records remain auditable but do not occupy live capacity.
                db.execute("DELETE FROM state WHERE kind='candidate' AND key=?", (key,))
            else:
                db.execute("UPDATE state SET body=? WHERE kind='candidate' AND key=?", (json.dumps(payload),key))

    def expire_communications(self, now):
        with self.connect() as db:
            keys = [r[0] for r in db.execute("SELECT key FROM state WHERE kind='candidate' AND expires<=?", (now.isoformat(),))]
        for key in keys:
            try:
                self.transition_communication(key,"expired",now=now,reason="validity elapsed")
            except ValueError:
                pass  # Claimed deliveries are settled only by actual receipts.
        return len(keys)

    def initialize_profile(self, text, now):
        """Versioned current SELF. Caller must migrate/validate the old profile first."""
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS self_versions (id INTEGER PRIMARY KEY, parent INTEGER, body TEXT NOT NULL, evidence TEXT NOT NULL, reason TEXT NOT NULL, created TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS self_head (singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            head=db.execute("SELECT version FROM self_head WHERE singleton=1").fetchone()
            if head:
                return head[0]
            if token_bound(text) > 800:
                raise ValueError("SELF exceeds 800 token upper bound; migration required")
            version=db.execute("INSERT INTO self_versions(parent,body,evidence,reason,created) VALUES(NULL,?,'[]','migration',?)",(text,now.isoformat())).lastrowid
            db.execute("INSERT INTO self_head VALUES(1,?)",(version,))
            return version

    def current_profile(self):
        with self.connect() as db:
            row=db.execute("SELECT v.id,v.body FROM self_versions v JOIN self_head h ON h.version=v.id WHERE h.singleton=1").fetchone()
        return dict(version=row[0],body=row[1]) if row else None

    def publish_profile(self, *, expected_version, text, evidence, reason, now,
                        counterexamples_checked, conflict_check, contract):
        """Optimistic publication; semantic review is an explicit upstream gate.

        A conflict check must refer to the precise contract and draft, not a generic
        approval flag. It is not itself proof of model judgment accuracy.
        """
        import hashlib
        fingerprint=hashlib.sha256((contract+'\0'+text).encode('utf-8')).hexdigest()
        if conflict_check != dict(fingerprint=fingerprint, verdict='clear'):
            raise ValueError("missing or stale contract conflict review")
        if not reason.strip() or token_bound(text)>800:
            raise ValueError("invalid SELF proposal")
        if not self.preference_evidence(evidence,counterexamples_checked=counterexamples_checked):
            raise ValueError("insufficient independent preference evidence")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            head=db.execute("SELECT version FROM self_head WHERE singleton=1").fetchone()
            if not head or head[0]!=expected_version:
                raise ValueError("stale SELF proposal")
            old=db.execute("SELECT body FROM self_versions WHERE id=?",(expected_version,)).fetchone()[0]
            if text==old:
                return expected_version
            version=db.execute("INSERT INTO self_versions(parent,body,evidence,reason,created) VALUES(?,?,?,?,?)",
                (expected_version,text,json.dumps(evidence),reason,now.isoformat())).lastrowid
            db.execute("UPDATE self_head SET version=? WHERE singleton=1",(version,))
            db.execute("INSERT INTO audit(action,payload) VALUES('self_publish',?)",(json.dumps(dict(version=version,parent=expected_version,conflict_check=conflict_check)),))
            return version

    def rollback_profile(self, *, expected_version, target_version, reason, now):
        if not reason.strip():
            raise ValueError("rollback reason required")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            head=db.execute("SELECT version FROM self_head WHERE singleton=1").fetchone()
            target=db.execute("SELECT body FROM self_versions WHERE id=?",(target_version,)).fetchone()
            if not head or head[0]!=expected_version or not target:
                raise ValueError("stale rollback or unknown target")
            version=db.execute("INSERT INTO self_versions(parent,body,evidence,reason,created) VALUES(?,?,'[]',?,?)",
                (expected_version,target[0],f"rollback to {target_version}: {reason}",now.isoformat())).lastrowid
            db.execute("UPDATE self_head SET version=? WHERE singleton=1",(version,))
            return version

    def correct_profile(self, *, expected_version, old_quote, replacement, evidence_id,
                        evidence_quote, reason, now, contract, conflict_check, classification):
        """Correct one evidenced factual span; never a whole-profile preference rewrite."""
        import hashlib
        if classification!='factual_error' or not all(isinstance(s,str) and s.strip() for s in (old_quote,evidence_quote,reason)):
            raise ValueError('correction requires a specific factual error and evidence')
        if not isinstance(replacement,str):raise ValueError('invalid correction replacement')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            current=db.execute('SELECT v.id,v.body FROM self_versions v JOIN self_head h ON v.id=h.version WHERE h.singleton=1').fetchone()
            if not current or current[0]!=expected_version:raise ValueError('stale correction')
            if current[1].count(old_quote)!=1:raise ValueError('correction span is missing or ambiguous')
            evidence=db.execute('SELECT source,body FROM experiences WHERE id=?',(evidence_id,)).fetchone()
            if not evidence or evidence[0] not in {'chat','feed','lookup'} or evidence_quote not in evidence[1]:
                raise ValueError('correction lacks actual source evidence')
            text=current[1].replace(old_quote,replacement,1)
            fingerprint=hashlib.sha256((contract+'\0'+text).encode()).hexdigest()
            if conflict_check!=dict(fingerprint=fingerprint,verdict='clear'):
                raise ValueError('missing or stale correction conflict review')
            if token_bound(text)>800:raise ValueError('corrected SELF exceeds budget')
            if text==current[1]:return expected_version
            version=db.execute('INSERT INTO self_versions(parent,body,evidence,reason,created) VALUES(?,?,?,?,?)',
                (expected_version,text,json.dumps([evidence_id]),reason,now.isoformat())).lastrowid
            db.execute('UPDATE self_head SET version=? WHERE singleton=1',(version,))
            db.execute("INSERT INTO audit(action,payload) VALUES('self_correction',?)",(json.dumps(dict(version=version,parent=expected_version,old_quote=old_quote,replacement=replacement,evidence=evidence_id,evidence_quote=evidence_quote,reason=reason,conflict_check=conflict_check)),))
            return version
