"""Model backends. Each returns llm(system, user) -> text, so the graph does not care which one it gets."""
import sys


def ollama_llm(model="unity-assistant", stream=True, temperature=0.2, num_ctx=4096, num_predict=1200):
    """The merged GGUF through Ollama. Used by Scripts/ask.py."""
    import ollama

    def llm(system, user):
        parts = []
        for chunk in ollama.chat(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            stream=True,
            options={"temperature": temperature, "top_p": 0.9, "num_ctx": num_ctx, "num_predict": num_predict},
        ):
            text = chunk["message"]["content"]
            parts.append(text)
            if stream:
                sys.stdout.write(text)
                sys.stdout.flush()
        if stream:
            print()
        return "".join(parts)

    return llm


def unsloth_llm(model, tokenizer, max_new_tokens=900, temperature=0.2, stream=True, adapter=True):
    """The 4-bit base plus LoRA adapter loaded with Unsloth. Used in the Colab notebook.

    temperature=0 switches to greedy decoding so the same prompt gives the same answer.
    adapter=False runs the base model with the LoRA adapter switched off (to measure what the fine-tune changed)."""
    from contextlib import nullcontext

    if not adapter and not hasattr(model, "disable_adapter"):
        raise ValueError("This model has no LoRA adapter to switch off (it may already be merged).")
    from transformers import TextStreamer

    def llm(system, user):
        prompt = f"[INST] {system}\n\n{user} [/INST]"     # same format as the fine-tuning data
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0 else {"do_sample": False}
        with (nullcontext() if adapter else model.disable_adapter()):
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if stream else None,
                **sampling,                               # temperature=0 means greedy decoding (repeatable, for evals)
            )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return llm