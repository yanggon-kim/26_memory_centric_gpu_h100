# <eval_with_key>.308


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
    get_index_3 = self.get_index('index1')
    load_3 = ops.load('buf7', get_index_3);  get_index_3 = None
    constant = ops.constant(5120.0, torch.float32)
    truediv = ops.truediv(load_3, constant);  load_3 = constant = None
    constant_1 = ops.constant(1e-06, torch.float32)
    add_2 = ops.add(truediv, constant_1);  truediv = constant_1 = None
    rsqrt = ops.rsqrt(add_2);  add_2 = None
    mul = ops.mul(add_1, rsqrt);  add_1 = rsqrt = None
    to_dtype_5 = ops.to_dtype(mul, torch.bfloat16, src_dtype = torch.float32);  mul = None
    get_index_4 = self.get_index('index2')
    load_4 = ops.load('arg7_1', get_index_4);  get_index_4 = None
    mul_1 = ops.mul(to_dtype_5, load_4);  to_dtype_5 = load_4 = None
    get_index_5 = self.get_index('index0')
    store = ops.store('buf8', get_index_5, mul_1, None);  ops = get_index_5 = mul_1 = None
    return store
    