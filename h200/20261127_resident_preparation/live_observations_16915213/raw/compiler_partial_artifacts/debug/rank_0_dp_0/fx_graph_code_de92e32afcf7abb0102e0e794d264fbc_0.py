# <eval_with_key>.275


def forward(self, ops):
    get_index = self.get_index('index0')
    load = ops.load('buf0', get_index);  get_index = None
    to_dtype = ops.to_dtype(load, torch.float32, src_dtype = torch.bfloat16);  load = None
    get_index_1 = self.get_index('index1')
    load_1 = ops.load('buf1', get_index_1);  get_index_1 = None
    constant = ops.constant(5120.0, torch.float32)
    truediv = ops.truediv(load_1, constant);  load_1 = constant = None
    constant_1 = ops.constant(1e-06, torch.float32)
    add = ops.add(truediv, constant_1);  truediv = constant_1 = None
    rsqrt = ops.rsqrt(add);  add = None
    mul = ops.mul(to_dtype, rsqrt);  to_dtype = rsqrt = None
    to_dtype_1 = ops.to_dtype(mul, torch.bfloat16, src_dtype = torch.float32);  mul = None
    get_index_2 = self.get_index('index2')
    load_2 = ops.load('arg3_1', get_index_2);  get_index_2 = None
    mul_1 = ops.mul(to_dtype_1, load_2);  to_dtype_1 = load_2 = None
    get_index_3 = self.get_index('index0')
    store = ops.store('buf2', get_index_3, mul_1, None);  ops = get_index_3 = mul_1 = None
    return store
    