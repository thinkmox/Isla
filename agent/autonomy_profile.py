"""Single SELF authority adapter; legacy consolidation continues to own MEMORY only."""
from datetime import datetime
from agent.autonomy import token_bound
from agent.consolidation import (ProfileStore, ApplyResult, _strip_ledger_lines,
                                retain_missing_memory_bullets, validate_memory,
                                validate_preserved_bullets)
from agent.persona import atomic_write_text


class VersionedProfileStore(ProfileStore):
    managed_self = True

    def __init__(self, legacy, authority, contract_path):
        super().__init__(legacy.memory_path, legacy.self_path, legacy.backup_dir)
        self.authority = authority
        self.attention_store = None
        self.contract_path = contract_path
        contract = self.read_contract()
        if not contract.strip() or token_bound(contract) > 600:
            raise ValueError("ROLE_CONTRACT.md must be nonempty and fit 600 token upper bound; review migration first")
        # Snapshot original live persona and profile before taking ownership.
        authority.backup([legacy.self_path, legacy.self_path.parent / 'VEDA.md', contract_path], datetime.now().astimezone())
        authority.initialize_profile(legacy.read_self(), datetime.now().astimezone())

    def read_contract(self):
        text = self.contract_path.read_text(encoding='utf-8')
        if not text.strip() or token_bound(text)>600:
            raise ValueError("invalid fixed role contract; not truncated")
        return text

    def read_self(self):
        return self.authority.current_profile()['body']

    def persona_context(self, now, user=None):
        service=getattr(self,'user_context',None)
        mode=getattr(self,'user_context_mode','off')
        if service is not None and (mode=='active' or (mode=='compat' and service.was_active(user))):
            attention=''
            if self.attention_store is not None:
                from agent.autonomy_attention import attention_context_with_report
                attention,_=attention_context_with_report(self.attention_store)
            return service.assemble(user,self.read_contract(),self.read_self(),attention)
        parts, report = self.authority.context(self.read_contract(), self.read_self(), now)
        if self.attention_store is not None:
            from agent.autonomy_attention import attention_context_with_report
            parts['attention'], report['attention'] = attention_context_with_report(self.attention_store)
        # The two identity sections are validated at their write boundaries.
        if report['contract']['clipped'] or report['self']['clipped']:
            raise ValueError("invalid identity budget")
        text = '\n\n'.join(value for value in parts.values() if value)
        # Separators count toward the total budget too.
        if token_bound(text)>3000:
            raise ValueError("assembled autonomy context exceeds budget")
        return text, report

    def apply_memory_draft(self, memory_text, *, retain_missing_memory=True):
        if getattr(self,"user_context_mode","off")=="active":
            raise ValueError("legacy MEMORY archive is read-only in active user context mode")
        memory = _strip_ledger_lines(memory_text.strip())
        before = _strip_ledger_lines(self.read_memory())
        if retain_missing_memory:
            memory = retain_missing_memory_bullets(before, memory)
        if memory:
            memory += '\n'
        validate_memory(memory)
        validate_preserved_bullets(before,memory,document='MEMORY.md')
        backup = self._backup_current()
        atomic_write_text(self.memory_path,memory)
        return ApplyResult(self.memory_path,self.self_path,backup)

    def apply_draft(self, memory_text, self_text, evolved=False, *, retain_missing_memory=False):
        # A legacy writer cannot update even a syntactically valid SELF draft.
        return self.apply_memory_draft(memory_text, retain_missing_memory=retain_missing_memory)
