# <eval_with_key>.322


def forward(self, ops):
    get_index = self.get_index('index1')
    load = ops.load('buf9', get_index);  get_index = None
    get_index_1 = self.get_index('index2')
    load_1 = ops.load('arg10_1', get_index_1);  get_index_1 = None
    set_indirect0 = self.set_indirect0(load_1);  load_1 = set_indirect0 = None
    get_index_2 = self.get_index('index3')
    load_2 = ops.load('arg11_1', get_index_2);  get_index_2 = None
    mul = ops.mul(load, load_2);  load = load_2 = None
    get_index_3 = self.get_index('index4')
    load_3 = ops.load('buf9', get_index_3);  get_index_3 = None
    get_index_4 = self.get_index('index2')
    load_4 = ops.load('arg10_1', get_index_4);  get_index_4 = None
    set_indirect1 = self.set_indirect1(load_4);  load_4 = set_indirect1 = None
    get_index_5 = self.get_index('index5')
    load_5 = ops.load('arg11_1', get_index_5);  get_index_5 = None
    mul_1 = ops.mul(load_3, load_5);  load_3 = load_5 = None
    sub = ops.sub(mul, mul_1);  ops = mul = mul_1 = None
    return sub
    