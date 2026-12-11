"""Candidate helpers to inline into the finite actor; not an active launcher."""


def eager_decoder_plan(pair, inputs, role):
    allocation = pair.get('eager_decoder_allocation')
    if allocation is None:
        return None
    assert role in ('producer', 'consumer')
    assert set(allocation) == {'protocol', 'requested_sm_count'}
    assert allocation['protocol'] == 'native_eager_B1C4096_green_v1'
    count = allocation['requested_sm_count']
    assert type(count) is int and count in (112, 132)
    assert pair['payload_proof'] is True, 'real KV payload proof required'
    settings = inputs['engine_settings']
    assert settings['enforce_eager'] is True and settings['dtype'] == 'bfloat16'
    assert type(settings['max_num_seqs']) is int and settings['max_num_seqs'] == 1, 'bounded one-seat functional pilot'
    assert len(inputs['requests']) == 2
    assert all(len(r['prompt_token_ids']) == 4096 and len(r['expected_output_ids']) == 64
        for r in inputs['requests'])
    # Both roles use eager references; only the consumer receives the Green Context.
    return dict(allocation) if role == 'consumer' else None


def observed_eager_worker_settings(engine):
    config = engine.vllm_config
    model = config.model_config
    assert model.enforce_eager is True
    assert config.scheduler_config.max_num_seqs == 1
    dtype = str(model.dtype)
    assert dtype in ('torch.bfloat16', 'bfloat16')
    assert model.quantization is None
    return dict(enforce_eager=True, max_num_seqs=1, dtype=dtype, quantization=None)


class EagerDecoderGreen:
    """Instrumented stream control; endpoints never certify actual kernels."""
    def __init__(self, plan, torch, output, gpu_uuid):
        import contextlib
        from shoreline_green import create, stream_proof
        self.torch = torch
        self.stream_proof = stream_proof
        self.output = output / 'eager_decoder_green.json'
        self.stack = contextlib.ExitStack()
        self.engine = self.original_step = None
        self.calls = 0
        properties = torch.cuda.get_device_properties(0)
        assert 'H200' in properties.name and properties.multi_processor_count == 132
        self.requested = plan['requested_sm_count']
        self.data = dict(status='allocating', protocol=plan['protocol'], gpu_uuid=gpu_uuid,
            requested_sm_count=self.requested, role='consumer', steps=[],
            actual_kernel_placement_qualified=False, clean_timing_qualified=False,
            serving_qualified=False, primary_J_per_token=None,
            scope='All-eager one-seat B1/C4096 real-KV functional control. Decoder and transport/helper kernel grants require separate Nsight evidence. No optimized-path, clean step-latency or end-to-end goodput claim.')
        self.save()
        self.green, self.stream, proof = create(torch, self.requested / 132,
            make_current=True, force_green=True, rounding='nearest')
        self.data.update(status='allocated_pending_validation', allocation=proof)
        self.save()
        assert proof['device_sm_count'] == 132 and proof['actual_sm_count'] == self.requested
        self.data.update(status='allocated_pending_engine', allocation=proof)
        self.stack.enter_context(torch.cuda.stream(self.stream))
        self.save()

    def save(self):
        import json
        temporary = self.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data, indent=2) + '\n')
        temporary.replace(self.output)

    def attach(self, engine):
        observed = observed_eager_worker_settings(engine)
        self.engine, self.original_step = engine, engine.step
        self.data.update(status='engine_attached_pending_capture', observed_enforce_eager=True,
            observed_max_num_seqs=1, observed_engine_settings=observed)

        def bound_step(*args, **kwargs):
            self.calls += 1
            row = dict(call=self.calls, nvtx_range=f'eager_consumer_step:{self.calls}')
            pushed = False
            self.green.set_context()
            try:
                self.torch.cuda.set_stream(self.stream)
                self.torch.cuda.nvtx.range_push(row['nvtx_range']); pushed = True
                row['stream_before'] = self.stream_proof(self.torch.cuda.current_stream())
                outputs = self.original_step(*args, **kwargs)
                row['stream_after'] = self.stream_proof(self.torch.cuda.current_stream())
                row['outputs'] = [dict(request_id=r.request_id,
                    output_ids=[list(item.token_ids) for item in r.outputs]) for r in outputs]
                if outputs:
                    self.data['steps'].append(row)
                    assert len(self.data['steps']) <= 128, 'two full64 one-seat requests only'
                assert row['stream_before']['actual_sm_count'] == self.requested
                assert row['stream_after']['actual_sm_count'] == self.requested
                if outputs and len(self.data['steps']) % 16 == 0:
                    self.save()
                return outputs
            except BaseException as error:
                self.data.update(status='step_failed', failure=repr(error), failed_step=row)
                self.save()
                raise
            finally:
                try:
                    if pushed:
                        self.torch.cuda.nvtx.range_pop()
                finally:
                    self.green.pop_context()
        engine.step = bound_step
        self.save()

    def close(self, actor_status):
        try:
            if self.engine is not None:
                self.engine.step = self.original_step
        finally:
            self.stack.close()
        self.data.update(status='closed_pending_external_review', actor_status=actor_status,
            total_step_calls=self.calls, wrapper_removed=True,
            lifetime_policy='Green Context/stream retained by existing helper until owned process exit')
        self.save()
