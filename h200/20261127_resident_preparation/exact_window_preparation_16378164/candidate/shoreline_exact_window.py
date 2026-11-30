"""Exact engine-step window records; CUDA events and clock queries are intrusive.

No GPU imports or synchronization. Caller resolves events only after its existing
trial synchronization. External source/output/clock/placement/intrusion gates
remain mandatory; recording a window alone qualifies neither timing nor BW.
"""
import copy
import math
import time


class Windows:
    def __init__(self,events,request_ids,hardware_sampler=None,clock=time,record_events=True,
                 event_record=None,span_mark=None):
        assert events and request_ids and len(set(request_ids))==len(request_ids)
        ticks=[]
        for first,last in events:
            assert type(first) is type(last) is int and 1<=first<=last
            ticks.extend(range(first,last+1))
        assert len(ticks)==len(set(ticks)),'overlapping windows unsupported'
        self.events=events;self.request_ids=list(request_ids);self.hardware_sampler=hardware_sampler
        assert type(record_events) is bool;self.record_events=record_events
        assert (event_record is None)==(span_mark is None),'both profiling callbacks required'
        self.event_record=event_record;self.span_mark=span_mark
        self.clock=clock;self.next_tick=0;self.active_tick=None;self.rows={}

    def hardware(self):
        before=self.clock.time_ns()
        value=self.hardware_sampler() if self.hardware_sampler is not None else None
        after=self.clock.time_ns()
        assert after>=before
        return copy.deepcopy(value),dict(start_unix_ns=before,end_unix_ns=after)

    def before(self,tick):
        assert tick==self.next_tick and self.active_tick is None,'nonsequential or overlapping engine calls'
        self.active_tick=tick;self.next_tick+=1
        for (first,last),(begin,end) in self.events.items():
            if tick!=first:continue
            row=dict(status='starting',ticks=list(range(first,last+1)),ledger=[],
                wall_start_unix_ns=None,wall_end_unix_ns=None,wall_ms=None,gpu_event_ms=None,
                hardware_before=None,hardware_after=None,clean_timing_qualified=False,
                physical_bandwidth_GB_s=None,primary_J_per_token=None)
            self.rows[(first,last)]=row
            try:
                row['hardware_before'],row['hardware_before_query']=self.hardware()
                if self.span_mark is not None:self.span_mark(f'{first}_{last}/begin')
                row['wall_start_unix_ns']=self.clock.time_ns()
                row['perf_start_ns']=self.clock.perf_counter_ns()
                if self.record_events:
                    if self.event_record is None:begin.record()
                    else:self.event_record(begin,f'{first}_{last}/begin')
                row['status']='recording'
            except BaseException as error:
                row.update(status='failed',error=repr(error));raise

    def after(self,tick,outputs):
        try:return self._after(tick,outputs)
        except BaseException as error:
            for (first,last),row in self.rows.items():
                if first<=tick<=last:row.update(status='failed',error=repr(error))
            raise

    def _after(self,tick,outputs):
        assert self.active_tick==tick,'unpaired or wrong engine return'
        self.active_tick=None
        for key,(begin,end) in self.events.items():
            first,last=key
            if not first<=tick<=last:continue
            row=self.rows[key]
            # End mark stays at the caller's original event boundary. Existing
            # bookkeeping before this hook remains inside the interval; this
            # helper's final ledger validation/clock query follow that end.
            if tick==last:
                if self.record_events:
                    if self.event_record is None:end.record()
                    else:self.event_record(end,f'{first}_{last}/end')
                row['perf_end_ns']=self.clock.perf_counter_ns()
                row['wall_end_unix_ns']=self.clock.time_ns()
                row['wall_ms']=(row['perf_end_ns']-row['perf_start_ns'])/1e6
                if self.span_mark is not None:self.span_mark(f'{first}_{last}/end')
            observed=dict(tick=tick,request_ids=[o.request_id for o in outputs],
                output_token_counts=[len(o.outputs[0].token_ids) if len(o.outputs)==1 else None for o in outputs],
                output_ids=[list(o.outputs[0].token_ids) if len(o.outputs)==1 else None for o in outputs])
            row['ledger'].append(observed)
            try:
                assert set(observed['request_ids'])==set(self.request_ids) and len(outputs)==len(self.request_ids)
                assert all(len(o.outputs)==1 for o in outputs)
                assert observed['output_token_counts']==[tick+1]*len(self.request_ids),'decode progress differs'
                if tick==last:
                    row['hardware_after'],row['hardware_after_query']=self.hardware()
                    row['status']='engine_calls_complete_event_resolution_pending'
            except BaseException as error:
                row.update(status='failed',error=repr(error));raise

    def snapshot(self,resolve_events=False):
        if resolve_events:
            assert self.active_tick is None and set(self.rows)==set(self.events)
            for key,row in self.rows.items():
                assert row['status']=='engine_calls_complete_event_resolution_pending'
                assert [r['tick'] for r in row['ledger']]==row['ticks']
                assert row['wall_end_unix_ns']>=row['wall_start_unix_ns'] and row['wall_ms']>0
                begin,end=self.events[key]
                value=None
                if self.record_events:
                    assert end.query(),'caller must finish its existing trial synchronization first'
                    value=begin.elapsed_time(end);assert math.isfinite(value) and value>0
                row.update(status='complete_instrumented_window_external_gates_pending',gpu_event_ms=value,
                    timed_tokens=len(row['ticks'])*len(self.request_ids))
        return dict(protocol='exact_decode_step_windows_v2',windows=copy.deepcopy(list(self.rows.values())),
            engine_calls_observed=self.next_tick,active_tick=self.active_tick,
            selected_GPU_events_recorded=self.record_events,
            profile_only_markers_used=self.span_mark is not None,
            extra_GPU_synchronization=False,per_step_file_writes=False,
            scope='Selected full engine calls. Wall includes event-record API costs and intervening hooks; CUDA-event elapsed is separate. NVML endpoints are queried outside selected wall brackets but can perturb adjacent execution. Event/endpoint/ledger intrusion, actual stream/kernel coverage, clocks, source/isolation/correctness and same-scope physical counts require separate validation. No automatic bandwidth or energy acceptance.')
