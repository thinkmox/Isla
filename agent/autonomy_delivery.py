"""One communication gate for wake/exploration; settlement only from verified authority."""
import hashlib
import json
from datetime import datetime,timedelta,timezone
from agent.expression_delivery import STATUS_DELIVERED,STATUS_DELIVERY_FAILED,STATUS_GENERATION_FAILED


class CommunicationDeferred(RuntimeError):
    pass


class AutonomyDeliveryGate:
    def __init__(self,store,*,send_enabled=False,clock=None):
        self.store=store
        self.send_enabled=send_enabled
        self.ready = lambda msg, now, transport=False: True
        self.clock=clock or (lambda:datetime.now(timezone.utc))
        with store.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS communication_expressions (expression_id TEXT PRIMARY KEY, candidate_key TEXT NOT NULL, origin TEXT NOT NULL, channel TEXT NOT NULL, chat_id TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS communication_content (candidate_key TEXT PRIMARY KEY, envelope TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS communication_materials (candidate_key TEXT PRIMARY KEY, material_root TEXT NOT NULL, body_hash TEXT NOT NULL)')
            if 'enqueued' not in {r[1] for r in db.execute('PRAGMA table_info(communication_expressions)')}:
                db.execute('ALTER TABLE communication_expressions ADD COLUMN enqueued INTEGER NOT NULL DEFAULT 0')

    def admit(self,msg):
        meta=msg.metadata
        origin=msg.sender
        expr=meta.get('expression_id')
        if origin not in {'wake','exploration'} or not meta.get('final_expression') or not expr:
            raise CommunicationDeferred('communication gate requires final expression and authoritative receipt')
        now=self.clock()
        ref=str(meta.get('share_source_ref') or meta.get('intent_id') or '')
        if not ref:raise CommunicationDeferred('missing traceable communication source')
        identity=json.dumps([origin,ref,msg.channel,msg.chat_id],ensure_ascii=False)
        key=hashlib.sha256(identity.encode()).hexdigest()
        reason=str(meta.get('share_reason') or (meta.get('share_context') or {}).get('noticed_why') or (meta.get('share_context') or {}).get('stance') or '').strip()
        if not reason:raise CommunicationDeferred('missing concrete communication reason')
        # Generated candidate rationale is real internal activity, not independent interest evidence.
        eid=self.store.record(source='self',trace=f'{origin}:{ref}',material=f'communication-basis:{key}',body=str(meta.get('share_summary') or reason),happened=now,eligible=False)
        self.store.expire_communications(now)
        candidate=self.store.create_communication(key=key,origin=origin,reason=reason,evidence=[eid],expires=(now+timedelta(hours=24)).isoformat(),now=now)
        if candidate['status'] in {'claimed','delivered','cancelled','expired','failed'}:
            raise CommunicationDeferred('candidate already claimed or terminal; no automatic redelivery')
        if origin=='wake' and meta.get('share_url'):
            from feeds.normalize import experience_body
            source_eid=self.store.record(source='feed',trace=f'wake:{ref}',material=meta['share_url'],body=experience_body(dict(title=meta.get('share_title',''),summary=meta.get('share_summary',''))),happened=now,eligible=False)
            with self.store.connect() as db:
                root,digest=db.execute('SELECT material_root,body_hash FROM experiences WHERE id=?',(source_eid,)).fetchone()
                db.execute('INSERT OR IGNORE INTO communication_materials VALUES(?,?,?)',(key,root,digest))
            if not self.material_is_current(key):
                self.store.transition_communication(key,'cancelled',now=now,reason='source material superseded')
                raise CommunicationDeferred('source material superseded')
        envelope=json.dumps(dict(channel=msg.channel,sender=origin,chat_id=msg.chat_id,
                                 content=msg.content,metadata=meta),ensure_ascii=False)
        if len(envelope.encode('utf-8'))>12000:
            self.store.transition_communication(key,'cancelled',now=now,reason='candidate content exceeds budget')
            raise CommunicationDeferred('oversized communication envelope')
        with self.store.connect() as db:
            db.execute('INSERT OR IGNORE INTO communication_content VALUES(?,?)',(key,envelope))
        hold_reason=('sending disabled' if not self.send_enabled else
                     'explicit user stop boundary' if not self.boundary_allows() else
                     'current timing or governance' if not self.ready(msg,now) else '')
        if hold_reason:
            if candidate['status']=='pending':self.store.transition_communication(key,'held',now=now,reason=hold_reason)
            raise CommunicationDeferred('candidate held: '+hold_reason)
        if candidate['status']=='held':self.store.transition_communication(key,'pending',now=now,reason='sending enabled')
        try:
            self.store.transition_communication(key,'claimed',now=now)
        except ValueError as exc:
            raise CommunicationDeferred(str(exc)) from exc
        with self.store.connect() as db:
            db.execute('INSERT INTO communication_expressions(expression_id,candidate_key,origin,channel,chat_id) VALUES(?,?,?,?,?)',(expr,key,origin,msg.channel,msg.chat_id))
        return key

    async def publish(self,bus,msg):
        expr=msg.metadata.get('expression_id')
        with self.store.connect() as db:
            row=db.execute('SELECT candidate_key FROM communication_expressions WHERE expression_id=?',(expr,)).fetchone()
        if not row:raise CommunicationDeferred('expression was not admitted before delivery preparation')
        key=row[0]
        with self.store.connect() as db:
            if db.execute('UPDATE communication_expressions SET enqueued=1 WHERE expression_id=? AND enqueued=0',(expr,)).rowcount!=1:
                raise CommunicationDeferred('expression already queued or outcome unknown')
        msg.metadata['communication_candidate']=key
        try:
            await bus.publish_inbound(msg)
        except BaseException:
            self.store.transition_communication(key,'failed',now=self.clock(),reason='enqueue failed')
            raise

    def settle(self,result):
        # This callback is registered only with ExpressionSettlementCoordinator.
        if result.status not in {STATUS_DELIVERED,STATUS_DELIVERY_FAILED,STATUS_GENERATION_FAILED}:return
        with self.store.connect() as db:
            row=db.execute('SELECT candidate_key,origin,channel,chat_id FROM communication_expressions WHERE expression_id=?',(result.expression_id,)).fetchone()
        if not row or tuple(row[1:])!=(result.source_kind,result.channel,result.chat_id):return
        now=self.clock()
        target='delivered' if result.status==STATUS_DELIVERED else 'failed'
        with self.store.connect() as db:
            saved=db.execute('SELECT payload FROM communication_ids WHERE key=?',(row[0],)).fetchone()
        if not saved:return
        status=json.loads(saved[0])['status']
        if status not in {'claimed',target}:return
        if status=='claimed':
            self.store.transition_communication(row[0],target,now=now,reason=f'authoritative settlement:{result.settlement_id}')
        if target=='delivered':
            delivered_at=datetime.fromisoformat(result.delivered_at) if result.delivered_at else now
            self.store.record(source='delivery',trace=str(result.settlement_id),material=f'delivered:{result.expression_id}',body=str(getattr(result.event,'text','') or ''),happened=delivered_at,eligible=False)

    def allow_outbound(self,msg):
        expr=(getattr(msg,'metadata',None) or {}).get('expression_id')
        if not expr:return True
        with self.store.connect() as db:
            row=db.execute("SELECT s.body,s.expires,e.candidate_key FROM communication_expressions e LEFT JOIN state s ON s.kind='candidate' AND s.key=e.candidate_key WHERE e.expression_id=?",(expr,)).fetchone()
        if row is None:return True  # Unrelated user/scheduler traffic keeps its existing rules.
        if not row[0] or not self.send_enabled or not self.boundary_allows():return False
        return (json.loads(row[0])['status']=='claimed'
                and datetime.fromisoformat(row[1])>self.clock()
                and self.material_is_current(row[2])
                and self.ready(msg,self.clock(),True))

    def material_is_current(self,key):
        with self.store.connect() as db:
            linked=db.execute('SELECT material_root,body_hash FROM communication_materials WHERE candidate_key=?',(key,)).fetchone()
            if not linked:return True
            latest=db.execute('SELECT body_hash FROM experiences WHERE material_root=? ORDER BY id DESC LIMIT 1',(linked[0],)).fetchone()
        return latest is not None and latest[0]==linked[1]

    def boundary_allows(self):
        with self.store.connect() as db:
            row=db.execute("SELECT body FROM state WHERE kind='delivery_boundary' AND key='proactive'").fetchone()
        return row is None or row[0]=='allow'
