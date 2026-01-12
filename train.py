import json
import torch
import tiktoken
from model import Model
from tqdm import tqdm  

# load config from json
with open('/home/cat/transformer_learn/src/DecoderOnly/config.json', 'r') as f:
    config = json.load(f)

# Hyper-parameter
batch_size = config["training"]['batch_size']            # 每个训练步的批次数量
context_length = config["training"]['context_length']    # 每个批次的token片段长度
max_iters = config["training"]['max_iters']              # 总训练迭代次数
learning_rate = config["training"]['learning_rate']
eval_interval = config["training"]['eval_interval']      # 评估频率，几轮评估一次
eval_iters = config["training"]['eval_iters']            # 损失函数值的多次采样求平均数，这个超参数代表几次求平均值。
epoch = config["training"]["epoch"]                      # 训练的代数
torch.manual_seed(config["others"]['TORCH_SEED'])        # Random seed
device = "cuda" if torch.cuda.is_available() else "cpu"  # select device 

# 使用UTF-8编码读取CSV文件
with open('/home/cat/transformer_learn/src/DecoderOnly/data/斗破苍穹.txt', 'r') as f:
    text = f.read()

# 对文本进行分词
tokenizer = tiktoken.get_encoding("cl100k_base")          
tokenized_text = torch.tensor(data=tokenizer.encode(text), dtype=torch.long, device=device)

# 分为训练集和验证集
p_size = int(len(tokenized_text) * 0.9)         # 训练集和数据集划分，0.9训练， 0.1验证。 p_size = 4318332
train_data = tokenized_text[:p_size]            # 索引：0 ~ 4318332
valid_data = tokenized_text[p_size:]            # 索引：4318333 ~ 4798147

# 模型的任务是根据x预测y，即给定前context_length个token，预测下一个token。
def get_batch(split):
    data = train_data if split == 'train' else valid_data
    idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))    # 12个随机索引
    x = torch.stack([data[idx : idx + context_length] for idx in idxs])                 # [batch_size, context_length]
    y = torch.stack([data[idx + 1: idx + 1 + context_length] for idx in idxs])          # [batch_size, context_length]
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()                                # 将模型设置成评估模式
    # 每次执行estimate_loss()函数都是计算一次训练
    for split in ['train', 'valid']:           
        losses = torch.zeros(eval_iters)        # 创建一个形状为 (eval_iters,)的张量
        for k in range(eval_iters):             # 使用 eval_iters 控制循环范围
            x, y = get_batch(split)             # 使用正确的 split（'train' 或 'valid'）
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()              # 计算每次评估的平均损失
    model.train()                               # 改回训练模式
    return out                                  # {'train' : 2.323123, 'valid' : 3.1231235} 

# 初始化模型和优化器
model = Model().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 训练循环，使用 tqdm 显示进度条
for e in range(epoch):
    with tqdm(total=max_iters, desc=f"Epoch {e}", unit="step") as pbar:
        for step in range(max_iters):
            if step % eval_interval == 0 or step == max_iters - 1:      # 每 eval_interval（20）次就运行一次评测，或者最后一次评测一次
                losses = estimate_loss()
                # 打印损失值（自带换行）
                print(f"Epoch {e}, Step {step}, Train Loss {round(losses['train'].item(), 3)}, Validation Loss {round(losses['valid'].item(), 3)}")
                # 清空进度条描述（或设置为固定描述）
                pbar.set_description(f"Epoch {e}")
            
            # 将batch及其ground truth输入到模型中
            x, y = get_batch('train')
            _, loss = model(x, y)

            # 反向传播修改权重
            optimizer.zero_grad(set_to_none=True)           # 清空上一轮的梯度，为当前批次的梯度计算做准备。
            loss.backward()                                 # 通过反向传播，计算损失对模型参数的梯度，并存储到 .grad 中。
            optimizer.step()                                # 根据梯度和优化算法更新模型参数，使损失函数值逐步减小。
            
            # 更新进度条
            pbar.update(1)

# 保存模型
torch.save(model.state_dict(), 'model_doupocangqiong.ckpt')