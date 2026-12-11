# <eval_with_key>.835


def forward(self, ops):
    get_index = self.get_index('index0')
    load = ops.load('buf0', get_index);  get_index = None
    to_dtype = ops.to_dtype(load, torch.float32, src_dtype = torch.bfloat16);  load = None
    get_index_1 = self.get_index('index0')
    load_1 = ops.load('arg4_1', get_index_1);  get_index_1 = None
    to_dtype_1 = ops.to_dtype(load_1, torch.float32, src_dtype = torch.bfloat16);  load_1 = None
    add = ops.add(to_dtype, to_dtype_1);  to_dtype = to_dtype_1 = None
    mul = ops.mul(add, add);  add = None
    reduction = ops.reduction(torch.float32, torch.float32, 'sum', mul);  mul = None
    get_index_2 = self.get_index('index1')
    store_reduction = ops.store_reduction('buf1', get_index_2, reduction);  ops = get_index_2 = reduction = store_reduction = None
    return None
    