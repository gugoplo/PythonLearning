# '''
# 修改日志：
# 2025-4-23： 在generate()方法中添加了top_k和top_p采样
# '''

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json

# load config from json
with open('/home/cat/transformer_learn/src/DecoderOnly/config.json', 'r') as f:
    config = json.load(f)

# Get Hyper-parameters 
d_model = config['model']['d_model']
head_dim = config['model']['head_dim']
num_heads = config['model']['num_head']
num_transformer_blocks = config['model']['num_transformer_blocks']
dropout = config['model']['dropout']
max_token_value = config['model']['max_token_value']
context_length = config['model']['context_length']
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class FeedForwardNetWork(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),  # 上投影
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model),  # 下投影
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.ffn(x)
    
# 单头注意力
# output [batch_size, seq_len, head_dim] = [1, 2, 64] 
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wq = nn.Linear(d_model, head_dim, bias=False)
        self.Wk = nn.Linear(d_model, head_dim, bias=False)
        self.Wv = nn.Linear(d_model, head_dim, bias=False)
        self.register_buffer('mask', torch.tril(torch.ones(context_length, context_length)))  # 16*16下三角掩码
        self.Dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: [batch_size, context_length, d_model]
        B, T, D = x.shape
        Q = self.Wq(x)  # [batch_size, context_length, head_dim]
        K = self.Wk(x)
        V = self.Wv(x)

        output = Q @ K.transpose(-1, -2) / math.sqrt(head_dim)  # [batch_size, context_length, context_length]
        output = output.masked_fill(self.mask[:T, :T] == 0, float('-inf'))  # 掩码未来token
        output = F.softmax(output, dim=-1)
        output = self.Dropout(output)
        output = output @ V  # [batch_size, context_length, head_dim]

        return output 

# 多头注意力 = 单头注意力的结果在head_dim维度concat
# [batch_size, seq_len, d_model(head_nums * head_dim)] = [1, 2, 512]
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Attention() for _ in range(num_heads)])  # 多头注意力
        self.Wo = nn.Linear(d_model, d_model)
        self.Dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = torch.cat([head(x) for head in self.heads], dim=-1)         # 拼接多头结果
        output = self.Dropout(self.Wo(output))
        return output

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention()
        self.ffn = FeedForwardNetWork()

    def forward(self, x):
        x = x + self.mha(self.ln1(x))  # 加法与归一化（多头注意力）
        x = x + self.ffn(self.ln2(x))  # 加法与归一化（前馈网络）
        return x
    
class Model(nn.Module):
    def __init__(self, max_token_value=100256):
        super().__init__()
        self.vocab_linear = nn.Linear(d_model, max_token_value)
        self.te_lookup_table = nn.Embedding(max_token_value, d_model)
        self.transformer_block = nn.Sequential(
            *([TransformerBlock() for _ in range(num_transformer_blocks)] + [nn.LayerNorm(d_model)])  # 堆叠transformer块
        )
        self.device = device  # 存储设备以用于位置编码

    def forward(self, x_batch, y_batch=None):
        B, T = x_batch.shape  # x_batch: [batch_size, context_length]
        
        # 位置编码（移到与x_batch相同的设备）
        pe_lookup_table = torch.zeros(context_length, d_model, device=x_batch.device)
        position = torch.arange(0, context_length, dtype=torch.float, device=x_batch.device).unsqueeze(1)
        div_term = torch.exp(-math.log(10000.0) * torch.arange(0, d_model, 2).float().to(x_batch.device) / d_model)
        pe_lookup_table[:, 0::2] = torch.sin(position * div_term)
        pe_lookup_table[:, 1::2] = torch.cos(position * div_term)
        pe_lookup_table = pe_lookup_table[:T, :]  # [T, d_model]

        # 嵌入 + 位置编码 + 通过transformer层
        output = self.te_lookup_table(x_batch) + pe_lookup_table    # [batch_size, context_length, d_model]
        output = self.transformer_block(output)                     # [batch_size, context_length, d_model]
        logits = self.vocab_linear(output)                          # [batch_size, context_length, max_token_value]

        '''
        最后的输出： logits: [batch_size, context_length, max_token_value]
        对于序列中的每个位置 i（从 0 到 seq_len-1），
        logits[:, i, :] 是一个向量（长度为 max_token_value=100256），表示第i位置的下一个token的概率分布。
        在生成的时候只关心最后一个token的logits，因为最后一个位置的logits决定了下一个要生成的token。
        '''

        # 如果提供了y_batch（训练时），计算损失
        if y_batch is not None:
            B, T, D = logits.shape
            logits_reshape = logits.view(B * T, D)  # [batch_size * context_length, max_token_value]
            y_batch_reshape = y_batch.view(B * T)   # [batch_size * context_length]
            loss = F.cross_entropy(logits_reshape, y_batch_reshape)
        else:
            loss = None

        return logits, loss

    def generate(self, x_batch, max_new_tokens=100, temperature=1.0, top_k=None, top_p=None):
        r'''generate new tokens, support top_k and top_p sampling.

        Args:
            x_batch([batch_size, context_length]): Input prompt
            max_new_tokens(int): total number of new tokens to generate
            temperature(float): temperature for sampling
            top_k(int): k value for top-k sampling, 0 < top_k < vocab_size
            top_p(float): p value for top-p sampling, 0 < top_p < 1
        '''

        for _ in range(max_new_tokens):
            '''
            case: len(prompt) < context_length:
                x_crop = x_batch
                即： 长度小于context_length的时候，则直接把整个prompt送入模型。
            case: len(prompt) > context_length:
                x_crop = x_batch[:, -context_length] 
                即： 长度大于context_length，只取最后context_length个作为prompt输入进模型
            '''
            x_crop = x_batch[:, -context_length:]    # [1, context_length]如果prompt输入超过context_length，则取出最后context_length个token作为输入序列
            logits, _ = self.forward(x_crop)         # [batch_size, context_length, vocab_size]
            logits = logits[:, -1, :] / temperature  # 取最后一个token的logits
            probs = F.softmax(logits, dim=-1)
            
            # top_k sampling
            if top_k is not None:
                # keep only top_k tokens
                top_k = min(top_k, probs.size(-1))                              # 确保top_k不超过词汇表大小
                top_k_probs, top_k_indices = torch.topk(probs, top_k, dim=-1)   # 获取前k个概率和对应的索引
                # Norm top_k probabilities
                top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
                # Sampling from top_k
                sampled_indices = torch.multinomial(top_k_probs, num_samples=1) # [batch_size, 1]
                pred_token = top_k_indices.gather(-1, sampled_indices)            # 根据采样的索引获取对应的token

            # top_p sampling
            elif top_p is not None:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)  # 对概率进行排序
                cum_probs = sorted_probs.cumsum(dim=-1)                                    # [batch_size, vocab_size]
                # chose tokens with cumulative probability < top_p
                mask = cum_probs < top_p
                mask[:, 0] = True
                top_p_probs = sorted_probs * mask.float()                                   # 仅保留累积概率小于top_p的token
                top_p_probs = top_p_probs / top_p_probs.sum(dim=-1, keepdim=True)
                # samping from top_p
                sampled_indices = torch.multinomial(top_p_probs, num_samples=1)
                pred_token = sorted_indices.gather(-1, sampled_indices)                    # 根据采样的索引获取对应的token

            # default sampling
            else:
                pred_token = torch.multinomial(probs, num_samples=1)                        # 根据概率分布取样

            x_batch = torch.cat((x_batch, pred_token), dim=1)
            
        return x_batch


    
    