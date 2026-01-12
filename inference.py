import torch
import tiktoken
from model import Model
import json

# load config from json
with open('/home/cat/transformer_learn/src/DecoderOnly/config.json', 'r') as f:
    config = json.load(f)
torch.manual_seed(config["others"]["TORCH_SEED"])           # 固定随机数种子才能使得每次的输出结果固定

# select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# load ckpt
checkpoint = torch.load(r'/home/cat/transformer_learn/ckpt/model_doupocangqiong_20250422.ckpt', weights_only=True)
model = Model()
model.load_state_dict(checkpoint['state_dict'])
model.eval()
model.to(device)

# Load the tiktoken tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")

# input prompt
prompt = "萧炎"
prompt_encoded = tokenizer.encode(prompt)                                                
x = (torch.tensor(prompt_encoded, dtype=torch.long, device=device)).unsqueeze(0)      # shape: [batch_size, seq_len]

# run generate 
with torch.no_grad():
    y = model.generate(x, max_new_tokens=500, temperature=1.0, top_p=0.95)
    print('---------------')
    print(tokenizer.decode(y[0].tolist()))
    print('---------------')
