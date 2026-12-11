# <eval_with_key>.324


def forward(self, ops):
    get_index = self.get_index('index0')
    index_expr = ops.index_expr(get_index, torch.int64);  get_index = None
    constant = ops.constant(0, torch.int64)
    ge = ops.ge(index_expr, constant);  index_expr = constant = ge = None
    get_index_1 = self.get_index('index0')
    index_expr_1 = ops.index_expr(get_index_1, torch.int64);  get_index_1 = None
    constant_1 = ops.constant(64, torch.int64)
    lt = ops.lt(index_expr_1, constant_1);  index_expr_1 = constant_1 = None
    masked_subblock1 = self.masked_subblock1(lt, 0.0)
    get_index_2 = self.get_index('index0')
    index_expr_2 = ops.index_expr(get_index_2, torch.int64);  get_index_2 = None
    constant_2 = ops.constant(64, torch.int64)
    ge_1 = ops.ge(index_expr_2, constant_2);  index_expr_2 = constant_2 = None
    get_index_3 = self.get_index('index0')
    index_expr_3 = ops.index_expr(get_index_3, torch.int64);  get_index_3 = None
    constant_3 = ops.constant(128, torch.int64)
    lt_1 = ops.lt(index_expr_3, constant_3);  index_expr_3 = constant_3 = lt_1 = None
    masked_subblock4 = self.masked_subblock4(ge_1, 0.0);  ge_1 = None
    where = ops.where(lt, masked_subblock1, masked_subblock4);  lt = masked_subblock1 = masked_subblock4 = None
    get_index_4 = self.get_index('index10')
    store = ops.store('buf11', get_index_4, where, None);  ops = get_index_4 = where = None
    return store
    