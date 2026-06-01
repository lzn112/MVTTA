import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer_encoder import TransformerEncoder


class SleepTransformer(nn.Module):
    def __init__(self, config):
        super(SleepTransformer, self).__init__()
        self.config = config

        # Frame-level Transformer
        self.frame_transformer = TransformerEncoder(
            d_model=config.frm_d_model,
            d_ff=config.frm_d_ff,
            num_blocks=config.frm_num_blocks,
            num_heads=config.frm_num_heads,
            maxlen=config.frame_seq_len,
            fc_dropout_rate=config.frm_fc_dropout,
            attention_dropout_rate=config.frm_attention_dropout
        )

        # 自定义注意力机制
        self.frame_attention = Attention(d_model=config.frm_d_model, attention_size=config.frame_attention_size)

        # Normalization Layers
        self.input_bn = nn.BatchNorm1d(num_features=128)
        self.frame_norm = nn.LayerNorm(config.frm_d_model)
        self.attention_norm = nn.LayerNorm(config.frm_d_model)
        self.sequence_norm = nn.LayerNorm(config.seq_d_model)
        self.fc_norm = nn.BatchNorm1d(config.fc_hidden_size)


        # Sequence-level Transformer
        self.sequence_transformer = TransformerEncoder(
            d_model=config.seq_d_model,
            d_ff=config.seq_d_ff,
            num_blocks=config.seq_num_blocks,
            num_heads=config.seq_num_heads,
            maxlen=config.epoch_seq_len,
            fc_dropout_rate=config.seq_fc_dropout,
            attention_dropout_rate=config.seq_attention_dropout
        )

        # 全连接层
        self.fc1 = nn.Linear(config.seq_d_model, config.fc_hidden_size)
        self.fc2 = nn.Linear(config.fc_hidden_size, config.fc_hidden_size)
        self.fc_out = nn.Linear(config.fc_hidden_size, config.nclass)
        self.dropout = nn.Dropout(config.fc_dropout)

    def forward(self, input_x):
        """
        input_x: (batch_size, seq_len, frame_seq_len, ndim)
        """
        batch_size, seq_len, frame_seq_len, ndim = input_x.shape

        # 变换维度，使得 BN 作用于 ndim=128
        input_x = input_x.view(-1, ndim)  # (batch_size * seq_len * frame_seq_len, ndim)
        input_x = self.input_bn(input_x)  # 仅在 feature 维度执行 BN
        input_x = input_x.view(batch_size, seq_len, frame_seq_len, ndim)  # 恢复形状

        # Frame-level Transformer 处理
        frm_trans_X = input_x.view(-1, frame_seq_len, ndim)  # Reshape to (batch_size * seq_len, max_len, ndim)
        frm_trans_out = self.frame_transformer(frm_trans_X)
        frm_trans_out = self.frame_norm(frm_trans_out)

        # Attention Pooling
        attention_out, _ = self.frame_attention(frm_trans_out)  # (batch_size * seq_len, d_model)
        attention_out = self.attention_norm(attention_out)
        attention_out = attention_out.view(batch_size, seq_len, -1)

        # Sequence-level Transformer 处理
        seq_trans_out = self.sequence_transformer(attention_out)  # (batch_size, seq_len, d_model)
        seq_trans_out = self.sequence_norm(seq_trans_out)

        # 输出层
        seq_trans_out = seq_trans_out.view(-1, self.config.seq_d_model)
        fc1_out = F.relu(self.fc1(seq_trans_out))
        fc1_out = self.fc_norm(fc1_out)
        fc1_out = self.dropout(fc1_out)
        fc2_out = F.relu(self.fc2(fc1_out))
        fc2_out = self.dropout(fc2_out)
        scores = self.fc_out(fc2_out)

        # 计算输出
        scores = scores.view(batch_size, seq_len, self.config.nclass)
        predictions = torch.argmax(scores, dim=-1)
        scores = scores.permute(0, 2, 1)  # 调整维度以匹配交叉熵损失

        return scores, predictions

    def reset_parameters(self):
        for _, child in self.named_children():
            if 'reset_parameters' in dir(child):
                child.reset_parameters()


class Attention(nn.Module):
    def __init__(self, d_model, attention_size):
        super(Attention, self).__init__()
        self.attention_size = attention_size
        self.attention_layer = nn.Linear(d_model, attention_size)
        self.context_vector = nn.Linear(attention_size, 1, bias=False)

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        """
        attention_scores = self.attention_layer(x)  # (batch_size, seq_len, attention_size)
        attention_scores = torch.tanh(attention_scores)
        attention_scores = self.context_vector(attention_scores).squeeze(-1)  # (batch_size, seq_len)

        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_out = torch.bmm(attention_weights.unsqueeze(1), x).squeeze(1)  # (batch_size, d_model)

        return attention_out, attention_weights

    def reset_parameters(self):
        for _, child in self.named_children():
            if 'reset_parameters' in dir(child):
                child.reset_parameters()


# 测试代码
if __name__ == '__main__':
    from config import Config
    config = Config()

    model = SleepTransformer(config)

    # 生成示例数据
    input_x = torch.randn(32, config.epoch_seq_len, config.frame_seq_len, config.ndim)
    scores, predictions = model(input_x)

    print("Output Scores Shape:", scores.shape)  # 期待: (batch_size, nclass, seq_len)
    print("Predictions Shape:", predictions.shape)  # 期待: (batch_size, seq_len)
