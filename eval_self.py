# eval_self.py
import json
import torch
import re
import time
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel
from reward import calculate_reward

# 配置路径
BASE_MODEL_PATH = "/data0/csy/models/models/google--gemma-3-270m/snapshots/master"
ADAPTER_PATH = "./adapter"
VALID_FILE = "valid.jsonl"
RESULTS_FILE = "results.json"

class StopOnSVGClose(StoppingCriteria):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        last_tokens = input_ids[0, -15:]
        decoded = self.tokenizer.decode(last_tokens)
        if "</svg>" in decoded.lower():
            return True
        return False

def generate_svg(model, tokenizer, system_prompt, user_prompt, stop_criteria, device="cuda"):
    bos_token = tokenizer.bos_token if tokenizer.bos_token else "<bos>"
    text = (
        f"{bos_token}<start_of_turn>system\n{system_prompt}<end_of_turn>\n"
        f"<start_of_turn>user\n{user_prompt}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(device)
    
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id else 1
    
    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,           
            temperature=0.6,          
            top_p=0.9,                
            top_k=50,                             
            repetition_penalty=1.15,  
            eos_token_id=eos_token_id,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id else 0,
            stopping_criteria=StoppingCriteriaList([stop_criteria])  # 检测到 </svg> 停止
        )
    
    generated_ids = outputs[0][inputs.input_ids.shape[-1]:]
    output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    elapsed = time.time() - t0
    # 打印单次生成的字符数和耗时
    print(f"   [生成监控] 长度: {len(output_text)} 字 | 耗时: {elapsed:.2f} 秒")
    return output_text

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在使用的设备: {device}")
    
    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    
    # 实例化停止器
    stop_criteria = StopOnSVGClose(tokenizer)
    
    # 加载基座模型
    print("正在加载基座模型 (Base Model)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, 
        torch_dtype=torch.bfloat16,
    ).to(device)
    
    # 加载微调后的 LoRA Adapter
    print("正在加载微调适配器 (Adapter)...")
    try:
        finetuned_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH).to(device)
        has_adapter = True
    except Exception as e:
        print(f"提示: 未能成功加载微调权重，错误信息: {e}")
        has_adapter = False
        finetuned_model = base_model
        
    # 读取验证集
    with open(VALID_FILE, 'r', encoding='utf-8') as f:
        samples = [json.loads(line) for line in f if line.strip()]
    
    results = []
    
    # 评测样本
    eval_samples = samples[:20] 
    print(f"开始评估，样本总数: {len(eval_samples)}")
    
    for idx, sample in enumerate(eval_samples):
        messages = sample.get("messages", [])
        system_prompt = ""
        user_prompt = ""
        for m in messages:
            if m["role"] == "system":
                system_prompt = m["content"]
            elif m["role"] == "user":
                user_prompt = m["content"]
                break
                
        print(f"\n[{idx+1}/{len(eval_samples)}] 提示词: {user_prompt[:40]}...")
        
        # 基座模型
        print(" -> 基座模型生成中...")
        if has_adapter:
            with finetuned_model.disable_adapter():
                base_output = generate_svg(finetuned_model, tokenizer, system_prompt, user_prompt, stop_criteria, device)
        else:
            base_output = generate_svg(base_model, tokenizer, system_prompt, user_prompt, stop_criteria, device)
        base_score = calculate_reward(user_prompt, base_output)
        
        # 微调模型
        print(" -> 微调模型生成中...")
        if has_adapter:
            ft_output = generate_svg(finetuned_model, tokenizer, system_prompt, user_prompt, stop_criteria, device)
            ft_score = calculate_reward(user_prompt, ft_output)
        else:
            ft_output = "N/A"
            ft_score = 0.0
            
        results.append({
            "prompt": user_prompt,
            "base_output": base_output,
            "base_score": base_score,
            "finetuned_output": ft_output,
            "finetuned_score": ft_score
        })
        
    # 平均分与结果输出
    avg_base = sum(r["base_score"] for r in results) / len(results)
    avg_ft = sum(r["finetuned_score"] for r in results) / len(results) if has_adapter else 0.0
    
    summary = {
        "avg_base_score": round(avg_base, 4),
        "avg_finetuned_score": round(avg_ft, 4),
        "improvement": round(avg_ft - avg_base, 4),
        "details": results
    }
    
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        
    print(f"\nresult:{RESULTS_FILE}")
    print(f"基座模型平均分: {avg_base:.4f}")
    print(f"微调模型平均分: {avg_ft:.4f}")
    print(f"提升幅度 (Δ): {avg_ft - avg_base:.4f}")

if __name__ == "__main__":
    main()