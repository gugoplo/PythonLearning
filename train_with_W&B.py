'''
Hyper-parameters调优：
context length = 32 ~ 2s/step
context_length = 64 ~ 4s/step
'''
import json
import torch
import tiktoken
from model import Model
from tqdm import tqdm  
import wandb

# load config from json
with open('/home/cat/transformer_learn/src/DecoderOnly/config.json', 'r') as f:
    config = json.load(f)

# Init W&B tracking
wandb.init(project="transformer_learn", name="trsfmr_斗破苍穹_20250423_22_48",config=config)

# Hyper-parameter
batch_size = config["training"]['batch_size']            # 每个训练步的批次数量
context_length = config["model"]['context_length']       # 使用model.context_length
max_iters = config["training"]['max_iters']              # 总训练迭代次数
learning_rate = config["training"]['learning_rate']
eval_interval = config["training"]['eval_interval']      # 评估频率，几轮评估一次
eval_iters = config["training"]['eval_iters']            # 损失函数值的多次采样求平均数，这个超参数代表几次求平均值。
epoch = config["training"]["epoch"]                      # 训练的代数
torch.manual_seed(config["others"]['TORCH_SEED'])         # Random seed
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
    model.eval()
    for split in ['train', 'valid']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# 初始化模型和优化器
model = Model().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 训练循环，使用 tqdm 显示进度条
for e in range(epoch):
    with tqdm(total=max_iters, desc=f"Epoch {e}", unit="step") as pbar:
        for step in range(max_iters):
            if step % eval_interval == 0 or step == max_iters - 1:
                losses = estimate_loss()
                print(f"Epoch {e}, Step {step}, Train Loss {round(losses['train'].item(), 3)}, Validation Loss {round(losses['valid'].item(), 3)}")
                # 记录到 W&B
                wandb.log({
                    "epoch": e,
                    "step": step,
                    "train_loss": losses['train'].item(),
                    "valid_loss": losses['valid'].item()
                })
                pbar.set_description(f"Epoch {e}")
            
            # 将batch及其ground truth输入到模型中
            x, y = get_batch('train')
            _, loss = model(x, y)

            # 记录训练损失
            wandb.log({"train_loss_step": loss.item(), "epoch": e, "step": step})

            # Backpropagation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            
            pbar.update(1)

# 保存模型并上传到 W&B
checkpoint = {
    'state_dict': model.state_dict(),
    'hyperparameters': config
}

torch.save(checkpoint, '/home/cat/transformer_learn/ckpt/model_doupocangqiong_20250423.ckpt')
wandb.save('/home/cat/transformer_learn/ckpt/model_doupocangqiong_20250423.ckpt')
wandb.finish()
