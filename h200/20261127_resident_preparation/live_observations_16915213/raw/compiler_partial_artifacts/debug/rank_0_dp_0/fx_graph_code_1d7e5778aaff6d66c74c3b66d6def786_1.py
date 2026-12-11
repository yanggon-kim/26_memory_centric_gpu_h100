# <eval_with_key>.317


def forward(self, ops):
    get_index = self.get_index('index0')
    load = ops.load('buf3', get_index);  get_index = None
    to_dtype = ops.to_dtype(load, torch.float32, src_dtype = torch.bfloat16);  load = None
    get_index_1 = self.get_index('index0')
    load_1 = ops.load('buf3', get_index_1);  get_index_1 = None
    to_dtype_1 = ops.to_dtype(load_1, torch.float32, src_dtype = torch.bfloat16);  load_1 = None
    neg = ops.neg(to_dtype_1);  to_dtype_1 = None
    exp = ops.exp(neg);  neg = None
    constant = ops.constant(1.0, torch.float32)
    add = ops.add(exp, constant);  exp = constant = None
    truediv = ops.truediv(to_dtype, add);  to_dtype = add = None
    to_dtype_2 = ops.to_dtype(truediv, torch.bfloat16, src_dtype = torch.float32);  truediv = None
    get_index_2 = self.get_index('index1')
    load_2 = ops.load('buf3', get_index_2);  get_index_2 = None
    mul = ops.mul(to_dtype_2, load_2);  to_dtype_2 = load_2 = None
    get_index_3 = self.get_index('index2')
    store = ops.store('buf4', get_index_3, mul, None);  ops = get_index_3 = mul = None
    return store
    