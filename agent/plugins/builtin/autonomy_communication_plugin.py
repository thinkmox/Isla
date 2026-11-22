"""Resume held communication through the same authority and governance gates."""
import asyncio
import json
import logging
from datetime import datetime
from agent.plugins.base import Plugin
from agent.autonomy_delivery import CommunicationDeferred
from bus.events import InboundMessage

logger=logging.getLogger(__name__)


class AutonomyCommunicationPlugin(Plugin):
    name='autonomy_communication'

    def __init__(self,gate,ledger):
        self.gate=gate;self.ledger=ledger;self.task=None

    def initialize(self,ctx):self.ctx=ctx

    async def drain(self):
        now=self.gate.clock()
        self.gate.store.expire_communications(now)
        if not self.gate.send_enabled:return 0
        with self.gate.store.connect() as db:
            rows=db.execute("SELECT c.envelope FROM communication_content c JOIN state s ON s.kind='candidate' AND s.key=c.candidate_key ORDER BY s.key LIMIT 8").fetchall()
        for row in rows:
            data=json.loads(row[0]);msg=InboundMessage(**data)
            try:
                self.gate.admit(msg)
            except CommunicationDeferred:
                continue
            meta=msg.metadata;expr=meta['expression_id']
            self.ledger.prepare(expr,source=msg.sender,state_id=meta.get('state_id',''),intent_id=meta.get('intent_id',''),now=now.timestamp(),metadata=dict(delivery_mode='final_expression',expression_path=meta.get('expression_path','natural')))
            self.ledger.record_share_context(expr,source=msg.sender,channel=msg.channel,chat_id=msg.chat_id,content=msg.content,source_ref=meta.get('share_source_ref',''),title=meta.get('share_title',''),summary=meta.get('share_summary',''),state_id=meta.get('state_id',''),intent_id=meta.get('intent_id',''),now=now.timestamp())
            await self.gate.publish(self.ctx.bus,msg)
            return 1
        return 0

    async def start(self,ctx):
        async def run():
            while True:
                try:await self.drain()
                except Exception:logger.warning('communication resume failed; no automatic requeue',exc_info=True)
                await asyncio.sleep(30)
        self.task=asyncio.create_task(run())

    def terminate(self):
        if self.task:self.task.cancel()
