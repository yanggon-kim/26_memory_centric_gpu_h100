"""CPU-only prospective attribution state; no hooks, GPU operations or timing.

Keep raw observed owners separate from inferred allocation-generation owners.
Unknown/conflicting/missing events remain unresolved. Caller must independently
pin backend, install/calibrate observation hooks and validate actual GPU data.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import threading


class Ownership:
    def __init__(self,request_ids):
        assert request_ids and len(request_ids)==len(set(request_ids))
        assert all(type(r) is str and r and '#' not in r for r in request_ids)
        self.allowed=frozenset(request_ids);self.context=ContextVar('native_request_owner',default=None)
        self.lock=threading.RLock();self.live={};self.generations=[];self.events=[];self.anomalies=[]

    @contextmanager
    def request(self,tensor_id):
        assert type(tensor_id) is str and tensor_id.count('#')==1
        rid,layer=tensor_id.split('#')
        assert rid in self.allowed and layer, 'unregistered request or missing layer'
        token=self.context.set(rid)
        try:yield rid
        finally:self.context.reset(token)

    def event(self,operation,address,status='complete'):
        # Record completed API observations, never assume a failed store freed
        # an address or that a failed free released its allocation.
        assert operation in ('store','load','free') and status in ('complete','failed')
        assert (type(address) is int and address>=0) or (operation=='store' and status=='failed' and address is None)
        owner=self.context.get()
        with self.lock:
            event={'index':len(self.events),'operation':operation,'address':address,
                'status':status,'explicit_request_id':owner,'generation':None}
            self.events.append(event)
            if operation=='store' and status=='failed':
                self.anomalies.append({'event':event['index'],'reason':'failed store has no established allocation generation'})
                return event['index']
            generation=self.live.get(address)
            if operation=='store' and status=='complete':
                if generation is not None:
                    self.generations[generation]['ambiguous']=True
                    self.anomalies.append({'event':event['index'],'reason':'store reused a live address','prior_generation':generation})
                    ambiguous=True
                else:ambiguous=False
                generation=len(self.generations)
                self.generations.append({'index':generation,'address':address,'owner':None,
                    'owner_observations':[],'ambiguous':ambiguous,'free_complete':False})
                self.live[address]=generation
            elif generation is None:
                self.anomalies.append({'event':event['index'],'reason':'no observed live allocation generation'})
            event['generation']=generation
            if generation is not None:
                state=self.generations[generation]
                if owner is not None:
                    state['owner_observations'].append({'event':event['index'],'request_id':owner})
                    if state['owner'] is not None and state['owner']!=owner:
                        state['ambiguous']=True
                        self.anomalies.append({'event':event['index'],'reason':'conflicting request owners','generation':generation})
                    elif state['owner'] is None:state['owner']=owner
                if operation=='free' and status=='complete':
                    state['free_complete']=True
                    if self.live.get(address)==generation:self.live.pop(address)
            return event['index']

    def snapshot(self):
        with self.lock:
            events=copy.deepcopy(self.events);states=copy.deepcopy(self.generations)
            for event in events:
                state=states[event['generation']] if event['generation'] is not None else None
                event['resolved_request_id']=state['owner'] if state and not state['ambiguous'] else None
                event['ownership_scope']='allocation_generation_inference' if event['resolved_request_id'] is not None else 'unresolved'
            return {'classification':'CPU attribution state only; not GPU serving or payload correctness evidence',
                'events':events,'generations':states,'anomalies':copy.deepcopy(self.anomalies),
                'live_generation_count':len(self.live),
                'GPU_execution':False,'performance_qualified':False,'serving_qualified':False}
