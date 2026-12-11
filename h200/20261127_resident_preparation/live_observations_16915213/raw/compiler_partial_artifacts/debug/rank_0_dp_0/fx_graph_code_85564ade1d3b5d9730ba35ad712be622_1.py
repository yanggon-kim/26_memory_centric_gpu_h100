# <eval_with_key>.283


def forward(self, ops):
    get_index = self.get_index('index0')
    load = ops.load('buf0', get_index);  get_index = None
    to_dtype = ops.to_dtype(load, torch.float32, src_dtype = torch.bfloat16);  load = None
    mul = ops.mul(to_dtype, to_dtype);  to_dtype = None
    reduction = ops.reduction(torch.float32, torch.float32, 'sum', mul);  mul = None
    get_index_1 = self.get_index('index1')
    store_reduction = ops.store_reduction('buf1', get_index_1, reduction);  ops = get_index_1 = reduction = store_reduction = None
    return None
    