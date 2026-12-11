import json
from pathlib import Path
from collections import Counter
from prompts import SYSTEM_PROMPT

system = SYSTEM_PROMPT + "\n\nUnity 6 documentation context:\n" + context

def to_mistral_chat(pair: dict) -> dict:
    return {
        "messages": [
            {"role": "system",    "content": system},
            {"role": "user",      "content": pair["instruction"]},
            {"role": "assistant", "content": pair["response"]},
        ]
    }


def prepare(
    input_file:  str = "./dataset/unity6_pairs.jsonl",
    output_file: str = "mistral_finetune.jsonl",
    min_resp:    int = 300,
    max_resp:    int = 6000,
):
    raw = [json.loads(l) for l in Path(input_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Input pairs: {len(raw)}")

    valid, skipped_short, skipped_long, skipped_no_code = 0, 0, 0, 0
    feature_counter = Counter()

    with open(output_file, "w", encoding="utf-8") as out:
        for p in raw:
            resp = p.get("response", "")
            resp_len = len(resp)

            if resp_len < min_resp:
                skipped_short += 1
                continue
            if resp_len > max_resp:
                skipped_long += 1
                continue
            if "using UnityEngine" not in resp and "```csharp" not in resp: # Must contain actual C# code
                skipped_no_code += 1
                continue

            out.write(json.dumps(to_mistral_chat(p)) + "\n")
            valid += 1
            for feat in p.get("unity6_features", []):
                feature_counter[feat] += 1

    print(f"\nOutput pairs : {valid}")
    print(f"Skipped — too short  : {skipped_short}")
    print(f"Skipped — too long   : {skipped_long}")
    print(f"Skipped — no code    : {skipped_no_code}")
    print(f"\nTop Unity 6 features in dataset:")
    for feat, count in feature_counter.most_common(10):
        print(f"  {count:4d}x  {feat}")
    print(f"\nReady for fine-tuning → {output_file}")


if __name__ == "__main__":
    prepare()
