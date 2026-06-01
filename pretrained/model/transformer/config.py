class Config:
    def __init__(self):
        self.epoch_seq_len = 35       # seq_len
        self.frame_seq_len = 29       # max_len
        self.ndim = 128               # 输入特征维度
        self.nclass = 5               # 分类类别数

        # Transformer 参数
        self.frm_d_model = 128        # 保持与输入特征维度一致
        self.frm_d_ff = 512           # 前馈网络的隐藏层大小
        self.frm_num_blocks = 4       # Transformer 编码器块的数量
        self.frm_num_heads = 8        # 注意力头的数量
        self.frm_fc_dropout = 0.3     # 前馈层 dropout
        self.frm_attention_dropout = 0.3  # 注意力 dropout

        # 注意力机制参数
        self.frame_attention_size = 64  # 注意力机制的隐藏层大小

        self.seq_d_model = 128        # 序列级 Transformer 的隐藏维度（保持一致）
        self.seq_d_ff = 512
        self.seq_num_blocks = 4
        self.seq_num_heads = 8
        self.seq_fc_dropout = 0.3
        self.seq_attention_dropout = 0.3

        # Fully connected layer
        self.fc_hidden_size = 256
        self.fc_dropout = 0.5

        # L2 正则化
        self.l2_reg_lambda = 0.001