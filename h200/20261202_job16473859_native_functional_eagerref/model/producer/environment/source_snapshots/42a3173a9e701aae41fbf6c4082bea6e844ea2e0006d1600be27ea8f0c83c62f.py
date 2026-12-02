"""Prospective host observer; snapshots never qualify GPU drain or performance."""
import threading
import time


class SendCompletion:
    def __init__(self,native,expected_tensor_ids):
        assert native.send_type in ('PUT','PUT_ASYNC')
        assert expected_tensor_ids and len(expected_tensor_ids)==len(set(expected_tensor_ids))
        assert all(type(value) is str and value.count('#')==1 for value in expected_tensor_ids)
        assert not hasattr(native,'_h200_native_send_completion')
        self.native=native;self.send_type=native.send_type;self.expected=frozenset(expected_tensor_ids);self.lock=threading.RLock()
        self.success=set();self.callbacks=set();self.started=set();self.records=[];self.errors=[];self.in_flight=0;self.closed=False
        self.originals={name:getattr(native,name) for name in ('send_sync','have_sent_tensor_id')}
        self.wrappers={'send_sync':self.send,'have_sent_tensor_id':self.callback}
        for name,wrapped in self.wrappers.items():setattr(native,name,wrapped)
        native._h200_native_send_completion=self

    def note(self,identifier,operation):
        if identifier not in self.expected:self.errors.append(dict(operation=operation,error='unregistered tensor identifier',tensor_id=identifier))

    def send(self,item,*args,**kwargs):
        identifier=getattr(item,'tensor_id',None)
        with self.lock:
            if self.closed:self.errors.append(dict(operation='send_sync',error='call entered detached observer'))
            self.note(identifier,'send_sync');self.in_flight+=1
            if identifier in self.started:self.errors.append(dict(operation='send_sync',error='duplicate tensor send',tensor_id=identifier))
            self.started.add(identifier)
            row=dict(operation='send_sync',tensor_id=identifier,status='running',host_start_unix_ns=time.time_ns(),host_end_unix_ns=None)
            self.records.append(row)
        try:
            result=self.originals['send_sync'](item,*args,**kwargs)
            with self.lock:
                row.update(status='complete',return_value=result)
                if result is True and identifier in self.expected:self.success.add(identifier)
                elif result is not True:self.errors.append(dict(operation='send_sync',error='native send did not return True',tensor_id=identifier))
            return result
        except BaseException as error:
            with self.lock:row.update(status='failed',error=repr(error));self.errors.append(dict(operation='send_sync',error=repr(error),tensor_id=identifier))
            raise
        finally:
            with self.lock:row['host_end_unix_ns']=time.time_ns();self.in_flight-=1

    def callback(self,identifier,*args,**kwargs):
        result=self.originals['have_sent_tensor_id'](identifier,*args,**kwargs)
        with self.lock:
            self.note(identifier,'have_sent_tensor_id')
            if identifier in self.callbacks:self.errors.append(dict(operation='have_sent_tensor_id',error='duplicate callback',tensor_id=identifier))
            if identifier in self.expected:self.callbacks.add(identifier)
            self.records.append(dict(operation='have_sent_tensor_id',tensor_id=identifier,host_observed_unix_ns=time.time_ns()))
        return result

    def snapshot(self):
        import copy
        # Native callback-map retention is not pending transport. Record this
        # observer's finite expected set rather than clearing backend maps.
        with self.native.send_queue_cv:
            queued=[item.tensor_id for item in self.native.send_queue]
        with self.lock:
            complete=self.success==self.expected
            callbacks_ok=self.send_type=='PUT' or self.callbacks==self.expected
            return dict(classification='instrumented host control snapshot; actual GPU validation required',
                expected_tensor_ids=sorted(self.expected),successful_return_ids=sorted(self.success),callback_ids=sorted(self.callbacks),
                missing_successful_returns=sorted(self.expected-self.success),missing_callbacks=sorted(self.expected-self.callbacks),
                queued_tensor_ids=queued,in_flight_send_calls=self.in_flight,
                mechanical_send_conditions_satisfied=complete and callbacks_ok and self.native.send_type==self.send_type and not queued and self.in_flight==0 and not self.errors,
                records=copy.deepcopy(self.records),errors=copy.deepcopy(self.errors),observer_closed=self.closed,
                backend_source_verified=False,actual_GPU_validation=False,transfer_drain_qualified=False,performance_qualified=False,
                scope='No added GPU operation or synchronization. Successful sends/callbacks and queue/in-flight state only; consumer canonical outputs, payload proof, host-pool release, source/UUID/isolation and actual NCCL stream completion must be independently validated. Snapshot can become stale immediately.')

    def close(self):
        with self.lock:
            if self.closed:return
            if self.in_flight:raise RuntimeError('cannot detach observer with in-flight native sends')
            for name,wrapped in self.wrappers.items():
                if getattr(self.native,name) is wrapped:setattr(self.native,name,self.originals[name])
                else:self.errors.append(dict(operation='close',error='foreign method replacement preserved',method=name))
            if getattr(self.native,'_h200_native_send_completion',None) is self:del self.native._h200_native_send_completion
            self.closed=True
