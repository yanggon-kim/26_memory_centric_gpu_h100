"""Finite owned competitor thread; CUDA work is supplied by the numerical actor."""
import math
import threading
import time


class Worker:
    def __init__(self,action,binding,duty,max_lifetime_s=30,startup_timeout_s=60):
        assert duty in (0,.5,1) and math.isfinite(max_lifetime_s) and max_lifetime_s>0
        assert math.isfinite(startup_timeout_s) and startup_timeout_s>0
        self.action=action;self.binding=binding;self.duty=duty
        self.max_lifetime_s=max_lifetime_s;self.startup_timeout_s=startup_timeout_s
        self.stop_event=threading.Event();self.ready=threading.Event();self.thread=None
        self.primary_result=None;self.expired=False;self.errors=[];self.samples=[];self.ready_unix_ns=None;self.stop_requested_unix_ns=None

    def run(self):
        try:
            with self.binding():
                deadline=time.monotonic()+self.max_lifetime_s
                if self.duty==0:self.ready.set()
                while not self.stop_event.is_set():
                    if time.monotonic()>=deadline:self.expired=True;break
                    if self.duty==0:
                        self.stop_event.wait(min(.01,max(0,deadline-time.monotonic())));continue
                    sample=self.action()
                    assert math.isfinite(sample['gpu_active_ms']) and sample['gpu_active_ms']>0
                    self.samples.append(sample)
                    self.ready.set() # At least one actual iteration finished before admission.
                    if self.duty<1:self.stop_event.wait(sample['gpu_active_ms']/1000*(1/self.duty-1))
        except BaseException as error:
            self.errors.append(repr(error));self.stop_event.set();self.ready.set()
        finally:
            self.ready.set()

    def start(self):
        assert self.thread is None,'owned worker cannot be restarted'
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
        assert self.ready.wait(self.startup_timeout_s),'owned competitor startup exceeded declared bound'
        self.ready_unix_ns=time.time_ns()
        assert not self.errors and not self.expired,(self.errors,self.expired)

    def stop(self):
        self.stop_requested_unix_ns=time.time_ns();self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            assert not self.thread.is_alive(),'owned competitor not stopped; no sealed complete evidence'
        assert not self.errors,self.errors
