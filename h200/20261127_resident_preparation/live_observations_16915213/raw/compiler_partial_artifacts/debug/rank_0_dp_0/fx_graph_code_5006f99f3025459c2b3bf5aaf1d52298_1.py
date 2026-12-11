# <eval_with_key>.843


def forward(self, ops):
    get_index = self.get_index('index0')
    load = ops.load('buf5', get_index);  get_index = None
    to_dtype = ops.to_dtype(load, torch.float32, src_dtype = torch.bfloat16);  load = None
    get_index_1 = self.get_index('index0')
    load_1 = ops.load('buf0', get_index_1);  get_index_1 = None
    to_dtype_1 = ops.to_dtype(load_1, torch.float32, src_dtype = torch.bfloat16);  load_1 = None
    get_index_2 = self.get_index('index0')
    load_2 = ops.load('arg4_1', get_index_2);  get_index_2 = None
    to_dtype_2 = ops.to_dtype(load_2, torch.float32, src_dtype = torch.bfloat16);  load_2 = None
    add = ops.add(to_dtype_1, to_dtype_2);  to_dtype_1 = to_dtype_2 = None
    to_dtype_3 = ops.to_dtype(add, torch.bfloat16, src_dtype = torch.float32);  add = None
    to_dtype_4 = ops.to_dtype(to_dtype_3, torch.float32, src_dtype = torch.bfloat16);  to_dtype_3 = None
    add_1 = ops.add(to_dtype, to_dtype_4);  to_dtype = to_dtype_4 = None
    mul = ops.mul(add_1, add_1);  add_1 = None
    reduction = ops.reduction(torch.float32, torch.float32, 'sum', mul);  mul = None
    get_index_3 = self.get_index('index1')
    store_reduction = ops.store_reduction('buf6', get_index_3, reduction);  ops = get_index_3 = reduction = store_reduction = None
    return None
    