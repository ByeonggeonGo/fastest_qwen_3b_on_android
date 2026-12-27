"""Saves answers written by the original (unquantized) Qwen2.5-3B to answers.json.
They are the reference for quantization quality (quality.py) and n-gram hit rates (ngram.py).
Rerun only when the prompts change.

    python test/make_answers.py
"""

import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW = 160

ARTICLE = """제주도는 한국에서 가장 큰 섬으로, 약 180만 년 전부터 화산 활동으로 만들어졌다. 섬 한가운데에는 높이 1,947미터의 한라산이 있고, 주변에는 오름이라고 부르는 작은 화산이 360개 넘게 흩어져 있다. 2007년에는 한라산과 성산일출봉, 거문오름 용암동굴계가 유네스코 세계자연유산으로 지정되었다. 물이 잘 빠지는 현무암 지대라 논농사가 어려워 예로부터 밭농사와 물질이 발달했으며, 지금은 감귤 재배와 관광이 섬 경제의 중심이다. 최근에는 관광객이 늘면서 쓰레기 처리와 지하수 부족이 새로운 문제로 떠오르고 있다."""
CODE = '''def average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / len(numbers)

def report(scores):
    for name, values in scores.items():
        print(name, average(values))
'''

# split: eval measures quality, calib finds the important columns during quantization. Never mix them.
PROMPTS = [
    ("eval", "chat", "김치찌개를 맛있게 끓이는 방법을 알려줘."),
    ("eval", "chat", "경복궁은 언제 누가 지었고, 어떤 역사가 있어?"),
    ("eval", "chat", "잠이 안 올 때 어떻게 하면 좋을까?"),
    ("eval", "chat", "Explain why the sky is blue to a ten-year-old."),
    ("eval", "summary", "다음 글을 세 문장으로 요약해줘.\n\n" + ARTICLE),
    ("eval", "edit", "이 코드에서 빈 리스트가 들어와도 오류가 나지 않게 고쳐서 전체 코드를 다시 보여줘.\n\n" + CODE),
    ("eval", "translate", "다음 글을 영어로 번역해줘.\n\n" + ARTICLE),
    ("eval", "math", "사과 3개에 2,400원이면 사과 7개는 얼마야? 풀이도 보여줘."),
    ("calib", "chat", "처음 서울에 온 외국인 친구에게 추천할 하루 일정을 짜줘."),
    ("calib", "chat", "지구 온난화가 왜 문제인지 설명해줘."),
    ("calib", "chat", "면접에서 자기소개는 어떻게 하는 게 좋아?"),
    ("calib", "chat", "What are the main differences between a cat and a dog as pets?"),
    ("calib", "code", "파이썬으로 피보나치 수열을 구하는 함수를 두 가지 방법으로 작성해줘."),
    ("calib", "chat", "세종대왕의 업적을 정리해줘."),
    ("calib", "chat", "커피를 많이 마시면 몸에 어떤 영향이 있어?"),
    ("calib", "mail", "회의 시간을 내일 오후 3시로 옮기자는 메일을 정중하게 써줘."),
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for _, _, p in PROMPTS]
    batch = tok(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0)
    width = batch["input_ids"].shape[1]
    records = []
    for i, (split, kind, _) in enumerate(PROMPTS):
        prompt = batch["input_ids"][i][batch["attention_mask"][i] == 1].tolist()
        answer = out[i, width:].tolist()
        if tok.eos_token_id in answer:
            answer = answer[:answer.index(tok.eos_token_id)]
        records.append({"split": split, "kind": kind, "prompt": prompt, "answer": answer})
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "answers.json")
    with open(path, "w") as f:
        json.dump(records, f)
    print(path, sum(len(r["answer"]) for r in records), "tokens")


if __name__ == "__main__":
    main()
