# <eval_with_key>.273


def forward(self, ops):
    get_index = self.get_index('index0')
    load = ops.load('arg0_1', get_index);  get_index = None
    to_dtype = ops.to_dtype(load, torch.int64, src_dtype = torch.int32);  load = None
    set_indirect0 = self.set_indirect0(to_dtype);  to_dtype = set_indirect0 = None
    get_index_1 = self.get_index('index1')
    load_1 = ops.load('arg2_1', get_index_1);  get_index_1 = None
    get_index_2 = self.get_index('index2')
    store = ops.store('buf0', get_index_2, load_1, None);  ops = get_index_2 = load_1 = None
    return store
    