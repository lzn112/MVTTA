import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, maxlen, d_model):
        super(PositionalEncoding, self).__init__()
        self.pe = self._generate_positional_encoding(maxlen, d_model)

    def _generate_positional_encoding(self, maxlen, d_model):
        """
        生成位置编码，符合 TensorFlow positional_encoding 方式
        """
        position = torch.arange(maxlen).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))

        pe = torch.zeros(maxlen, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0)  # 形状: (1, maxlen, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.device)




class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super(MultiHeadSelfAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除！"

        self.depth = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.dense = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def scaled_dot_product_attention(self, Q, K, V):
        """
        计算注意力权重并应用到 V
        """
        matmul_qk = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.depth)
        attention_weights = torch.softmax(matmul_qk, dim=-1)
        output = torch.matmul(attention_weights, V)
        return output

    def split_heads(self, x, batch_size):
        """
        分割 heads 以支持多头注意力计算
        """
        x = x.view(batch_size, -1, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)  # (batch_size, num_heads, seq_len, depth)

    def forward(self, x):
        batch_size = x.shape[0]

        Q = self.split_heads(self.W_q(x), batch_size)
        K = self.split_heads(self.W_k(x), batch_size)
        V = self.split_heads(self.W_v(x), batch_size)

        attention_output = self.scaled_dot_product_attention(Q, K, V)
        attention_output = attention_output.permute(0, 2, 1, 3).contiguous()
        attention_output = attention_output.view(batch_size, -1, self.d_model)

        output = self.dense(attention_output)
        return self.dropout(output)

    def reset_parameters(self):
        for _, child in self.named_children():
            if 'reset_parameters' in dir(child):
                child.reset_parameters()


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super(FeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(torch.relu(self.fc1(x))))

    def reset_parameters(self):
        for _, child in self.named_children():
            if 'reset_parameters' in dir(child):
                child.reset_parameters()


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, fc_dropout_rate, attention_dropout_rate):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attention = MultiHeadSelfAttention(d_model, num_heads, attention_dropout_rate)
        self.norm1 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, fc_dropout_rate)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(fc_dropout_rate)

    def forward(self, x):
        """
        通过 Transformer Encoder 层
        """
        attn_output = self.self_attention(x)
        x = self.norm1(x + self.dropout(attn_output))  # 残差连接 + LayerNorm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))  # 残差连接 + LayerNorm
        return x

    def reset_parameters(self):
        for _, child in self.named_children():
            if 'reset_parameters' in dir(child):
                child.reset_parameters()


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, d_ff, num_blocks, num_heads, maxlen, fc_dropout_rate, attention_dropout_rate):
        super(TransformerEncoder, self).__init__()
        self.d_model = d_model
        self.num_blocks = num_blocks
        self.maxlen = maxlen

        # 位置编码
        self.positional_encoding = PositionalEncoding(maxlen, d_model)
        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderLayer(d_model, d_ff, num_heads, fc_dropout_rate, attention_dropout_rate)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        """
        x = self.positional_encoding(x)  # 添加位置编码
        for block in self.encoder_blocks:
            x = block(x)
        return x


# 测试代码
if __name__ == '__main__':
    batch_size = 32
    seq_len = 29
    d_model = 128
    d_ff = 512
    num_heads = 8
    num_blocks = 2
    fc_dropout_rate = 0.1
    attention_dropout_rate = 0.1

    encoder = TransformerEncoder(d_model, d_ff, num_blocks, num_heads, seq_len, fc_dropout_rate, attention_dropout_rate)
    dummy_input = torch.randn(batch_size, seq_len, d_model)
    output = encoder(dummy_input)

    print("Transformer Encoder 输出形状:", output.shape)  # 期望: (batch_size, seq_len, d_model)
