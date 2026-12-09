"""Prospective per-instance host-pool hooks. No CUDA/NVTX calls or acceptance.

Parent must verify pinned backend/runtime/source and calibrate instrumentation
on actual GPUs. These hooks record host observations, never physical bytes,
clean latency or correctness. Install only on a fresh parent-owned backend.
"""
import inspect
import threading
import time
from h200_pool_request_ownership import Ownership


class Hooks:
    def __init__(self,native,request_ids):
        assert not hasattr(native,'_h200_pool_ownership_hooks'), 'observer already installed'
        self.native=native;self.ownership=Ownership(request_ids);self.lock=threading.RLock()
        self.records=[];self.errors=[];self.installed=[];self.closed=False;self.in_flight=0
        methods=[(native,'recv_tensor','receive')]+[(native.pool,name,operation) for name,operation in
            (('store_tensor','store'),('load_tensor','load'),('free','free'))]
        try:
            for instance,name,operation in methods:
                original=getattr(instance,name);signature=inspect.signature(original)
                first=next(iter(signature.parameters))
                wrapped=self.wrap(original,operation,signature,first)
                setattr(instance,name,wrapped);self.installed.append((instance,name,original,wrapped))
            native._h200_pool_ownership_hooks=self
        except BaseException:
            self.close();raise

    def problem(self,error,operation):
        with self.lock:self.errors.append({'operation':operation,'error':type(error).__name__+': '+str(error)})

    def wrap(self,original,operation,signature,first):
        def observed(*args,**kwargs):
            # Binding errors must still be raised by the original function.
            value=None
            try:value=signature.bind(*args,**kwargs).arguments[first]
            except Exception as error:self.problem(error,operation+'_arguments')
            row={'operation':operation,'host_start_unix_ns':time.time_ns(),
                'host_end_unix_ns':None,'thread_id':threading.get_ident(),
                'status':'running','address':None,'tensor_id':value if operation=='receive' else None,
                'ownership_event':None,'error':None}
            with self.lock:
                if self.closed:self.problem(RuntimeError('call entered detached observer'),operation)
                self.records.append(row);self.in_flight+=1
            token=None
            if operation=='receive':
                # Unknown IDs must not inherit a surrounding request's owner.
                owner=None
                try:
                    assert type(value) is str and value.count('#')==1
                    rid,layer=value.split('#');assert rid in self.ownership.allowed and layer
                    owner=rid
                except Exception as error:self.problem(error,'receive_owner')
                token=self.ownership.context.set(owner)
            result=None;status='running';error_text=None
            try:
                result=original(*args,**kwargs)
                status='complete'
                return result
            except BaseException as error:
                status='failed';error_text=type(error).__name__+': '+str(error);raise
            finally:
                address=None;event=None
                try:
                    if operation!='receive':
                        address=result if operation=='store' and status=='complete' else None if operation=='store' else value
                        event=self.ownership.event(operation,address,status)
                except Exception as error:self.problem(error,operation+'_observation')
                finally:
                    with self.lock:
                        row.update(status=status,error=error_text,address=address,ownership_event=event,
                            host_end_unix_ns=time.time_ns())
                        self.in_flight-=1
                    if token is not None:self.ownership.context.reset(token)
        return observed

    def close(self):
        with self.lock:
            if self.closed:return
            if self.in_flight:
                self.problem(RuntimeError('cannot detach observer while API calls remain active'),'close')
                raise RuntimeError('API calls remain active; drain owned calls before closing hooks')
            for instance,name,original,wrapped in reversed(self.installed):
                if getattr(instance,name) is wrapped:setattr(instance,name,original)
                else:self.problem(RuntimeError('installed method changed; foreign method preserved'),name+'_restore')
            if getattr(self.native,'_h200_pool_ownership_hooks',None) is self:
                del self.native._h200_pool_ownership_hooks
            self.closed=True

    def snapshot(self):
        import copy
        value=self.ownership.snapshot()
        value.pop('GPU_execution')
        value['classification']='Host API observations and CPU attribution; backend execution requires external qualification'
        with self.lock:
            value.update(API_records=copy.deepcopy(self.records),observer_errors=copy.deepcopy(self.errors),
                hooks_closed=self.closed,in_flight_API_calls=self.in_flight,instrumented=True,backend_source_verified=False,
                hook_GPU_validation=False,observer_added_GPU_operations=False,backend_GPU_execution=None,
                scope='Host API observations and conservative allocation-generation associations only; no added GPU copy/sync, physical traffic, payload correctness, clean timing or serving acceptance.')
        return value
