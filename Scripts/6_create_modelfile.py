import glob
from prompts import SYSTEM_PROMPT

files = glob.glob(r"./models/*.gguf")
if not files:
    print("ERROR: No .gguf file found in ./models/")
    print("Check the folder name and contents.")
else:
    gguf_path = files[0].replace("\\", "\\\\")
    content = f"""FROM {gguf_path}

SYSTEM \"\"\"{SYSTEM_PROMPT}\"\"\"

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
"""
    with open(r"./Modelfile", "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Modelfile created using: {gguf_path}")
    