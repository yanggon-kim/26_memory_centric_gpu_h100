"""Unsubmitted request-specific native observations; no serving acceptance."""
import copy
import threading
import time


class RequestLedger:
    def __init__(self,connector,request_payload_modes,tensor_record):
        assert request_payload_modes and all(type(rid) is str and rid and '#' not in rid and type(mode) is bool for rid,mode in request_payload_modes.items())
        self.connector=connector;self.native=connector.p2p_nccl_engine;self.record=tensor_record
        assert not hasattr(self.native,'_h200_request_ledger')
        self.lock=threading.RLock();self.in_flight=0;self.closed=False;self.errors=[];self.unassigned_calls=[]
        self.rows={rid:dict(request_id=rid,payload_proof=mode,sent=[],received=[],injected=[],native_receive_completions=[],API_calls=[]) for rid,mode in request_payload_modes.items()}
        self.methods=[(self.native,'send_tensor',self.send),(self.native,'recv_tensor',self.receive),(self.native,'have_received_tensor_id',self.received),(connector,'start_load_kv',self.loaded)]
        self.originals={(id(instance),name):getattr(instance,name) for instance,name,_ in self.methods}
        for instance,name,wrapped in self.methods:setattr(instance,name,wrapped)
        self.native._h200_request_ledger=self

    def row(self,identifier):
        if type(identifier) is str and identifier.count('#')==1:
            rid,layer=identifier.split('#')
            if layer and rid in self.rows:return self.rows[rid]
        with self.lock:self.errors.append(dict(operation='request_route',tensor_id=repr(identifier),error='unregistered or invalid tensor identifier'))
        return None

    def original(self,instance,name):return self.originals[id(instance),name]

    def begin(self,row,operation,identifier=None):
        call=dict(operation=operation,tensor_id=identifier,host_start_unix_ns=time.time_ns(),status='running')
        with self.lock:
            self.in_flight+=1
            if self.closed:self.errors.append(dict(operation=operation,error='call entered detached observer'))
            if row is not None:row['API_calls'].append(call)
            else:self.unassigned_calls.append(call)
        return call

    def finish(self,call,error=None):
        with self.lock:
            call.update(host_end_unix_ns=time.time_ns(),status='failed' if error is not None else 'complete')
            if error is not None:call['error']=repr(error)
            self.in_flight-=1

    def preserve_tensor(self,row,kind,identifier,tensor):
        if row is None:return
        try:
            value=self.record(identifier,tensor,row['payload_proof'])
            with self.lock:
                if any(r['tensor_id']==identifier for r in row[kind]):self.errors.append(dict(operation=kind,tensor_id=identifier,error='duplicate tensor observation'))
                row[kind].append(value)
        except Exception as error:
            with self.lock:self.errors.append(dict(operation=kind,tensor_id=identifier,error=repr(error)))

    def send(self,identifier,tensor,remote=None):
        row=self.row(identifier);call=self.begin(row,'send_tensor',identifier);error=None
        try:
            self.preserve_tensor(row,'sent',identifier,tensor)
            return self.original(self.native,'send_tensor')(identifier,tensor,remote)
        except BaseException as caught:error=caught;raise
        finally:self.finish(call,error)

    def receive(self,identifier,remote=None):
        row=self.row(identifier);call=self.begin(row,'recv_tensor',identifier);error=None
        try:
            tensor=self.original(self.native,'recv_tensor')(identifier,remote)
            self.preserve_tensor(row,'received',identifier,tensor);return tensor
        except BaseException as caught:error=caught;raise
        finally:self.finish(call,error)

    def received(self,identifier):
        row=self.row(identifier);call=self.begin(row,'have_received_tensor_id',identifier);error=None
        try:
            result=self.original(self.native,'have_received_tensor_id')(identifier)
            if row is not None:
                with self.lock:row['native_receive_completions'].append(identifier)
            return result
        except BaseException as caught:error=caught;raise
        finally:self.finish(call,error)

    def loaded(self,context,**kwargs):
        call=self.begin(None,'start_load_kv');error=None
        try:
            if self.connector.is_producer or not any(row['payload_proof'] for row in self.rows.values()):
                return self.original(self.connector,'start_load_kv')(context,**kwargs)
            # The pinned consumer returns before querying connector metadata
            # when there is no attention work. Preserve that native branch.
            if context.attn_metadata is None:
                return self.original(self.connector,'start_load_kv')(context,**kwargs)
            metadata=self.connector._get_connector_metadata()
            result=self.original(self.connector,'start_load_kv')(context,**kwargs)
            if metadata is None:return result
            for request in metadata.requests:
                row=self.rows.get(request.request_id)
                if row is None:
                    with self.lock:self.errors.append(dict(operation='load_route',request_id=request.request_id,error='unregistered request'))
                    continue
                if not row['payload_proof']:continue
                received={r['tensor_id']:r for r in row['received']}
                for name,layer in context.no_compile_layers.items():
                    cache=getattr(layer,'kv_cache',None)
                    if cache is None:continue
                    identifier=request.request_id+'#'+name;source=received[identifier]
                    if cache.shape[1]==2:injected=cache[request.block_ids[:source['shape'][0]],...]
                    else:
                        assert cache.shape[0]==2
                        injected=cache[:,request.block_ids[:source['shape'][1]],...]
                    value=self.record(identifier,injected,True);value.update(injected=True,completed=True)
                    with self.lock:row['injected'].append(value)
                    assert value['shape']==source['shape'] and value['sha256']==source['sha256'], 'received/injected mismatch; observations retained'
            return result
        except BaseException as caught:error=caught;raise
        finally:self.finish(call,error)

    def snapshot(self):
        with self.lock:return dict(classification='prospective native request observations',requests=copy.deepcopy(self.rows),unassigned_API_calls=copy.deepcopy(self.unassigned_calls),observer_errors=copy.deepcopy(self.errors),in_flight_API_calls=self.in_flight,closed=self.closed,
            actual_GPU_validation=False,payload_correctness_qualified=False,performance_qualified=False,
            scope='Per-request identifiers, API spans and optional intrusive payload observations only. Sender completion, paired payload/output/reference, host-pool/drain/source/UUID/isolation/clock/intrusion gates remain external. No global active request and no implicit serving acceptance.')

    def close(self):
        with self.lock:
            if self.closed:return
            if self.in_flight:raise RuntimeError('cannot detach with in-flight native API calls')
            for instance,name,wrapped in reversed(self.methods):
                if getattr(instance,name) is wrapped:setattr(instance,name,self.original(instance,name))
                else:self.errors.append(dict(operation='close',method=name,error='foreign replacement preserved'))
            if getattr(self.native,'_h200_request_ledger',None) is self:del self.native._h200_request_ledger
            self.closed=True
