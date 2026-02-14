import os
import torch
from transformers import pipeline
import re

from transformers.utils import logging
logging.set_verbosity_error()   # 只显示 error

MODEL_ID = "google/medgemma-1.5-4b-it"

# 1) dtype 自动选择：优先 bf16，不行就 fp16
def pick_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    # bf16 支持检查（PyTorch 里常见方式）
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

dtype = pick_dtype()

def extract_final(text: str, show_thought: bool = False) -> str:
    # 去掉 <unusedXX> 这类标记本身
    def strip_unused(s: str) -> str:
        return re.sub(r"<unused\d+>", "", s).strip()

    # 有些模型用 <unused94>thought ... <unused95>final
    if "<unused95>" in text:
        thought, final = text.split("<unused95>", 1)
        if show_thought:
            return "THOUGHT:\n" + strip_unused(thought) + "\n\nFINAL:\n" + strip_unused(final)
        return strip_unused(final)

    # 兜底：如果没有 <unused95>，尝试删掉 “Thinking Process:” 段
    if "Thinking Process:" in text and not show_thought:
        return strip_unused(text.split("Thinking Process:", 1)[0])

    return strip_unused(text)


# 2) token（可选，但强烈建议写上，避免环境变量/登录失效）
token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

pipe = pipeline(
    task="image-text-to-text",
    model=MODEL_ID,
    token=token,              # 没有也可以为 None
    torch_dtype=dtype,
    device=0 if torch.cuda.is_available() else -1,  # 单卡：0；CPU：-1
)

# # 让 generate 不再自动提示
# pipe.model.config.pad_token_id = pipe.model.config.eos_token_id
# pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id


# 3) 真正的多轮对话历史（注意：不同模型对 system 支持不一，先不用 system 最稳）
SYSTEM_RULE = {
    "role": "system",
    "content": [{
        "type": "text",
        "text": (
            "You are a helpful medical assistant. "
            "Reply with the final answer only. "
            "Do NOT output thoughts, reasoning, step-by-step analysis, or 'thinking process'. "
            "Do NOT include the word 'thought'."
        )
    }]
}

history = [SYSTEM_RULE]



if __name__ == "__main__":
    print("Enter to send. Type /exit to quit, /clear to reset history.\n")

    while True:
        user_text = input("User: ").strip()
        if not user_text:
            continue
        if user_text.lower() in ("/exit", "exit", "quit"):
            break
        if user_text.lower() in ("/clear", "clear"):
            history = [SYSTEM_RULE]
            print("History cleared.\n")
            continue

        # 把用户输入追加到历史
        history.append({
            "role": "user",
            "content": [{"type": "text", "text": user_text}]
        })

        # 传入整个历史，让模型具备上下文
        out = pipe(text=history, max_new_tokens=512)

        # 兼容输出结构：out[0]["generated_text"] 通常是“完整对话”
        generated = out[0]["generated_text"]
        # 最后一条一般是 assistant 的回复
        assistant_text = generated[-1]["content"]

        print(f"\nAssistant: {extract_final(assistant_text, show_thought=False)}\n")

        # 把 assistant 回复也写回历史，才能继续多轮
        history.append({
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}]
        })
