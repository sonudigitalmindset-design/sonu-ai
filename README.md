# Sonu AI

Kaggle (T4 x2) par Qwen3.8-27B-Uncensored (GGUF Q4_K_M + vision mmproj) ko Ollama se chalane wala single-file server.
FastAPI chat UI, Deep Think toggle, .zip / .pdf / code file upload, streaming reply, aur Cloudflare tunnel link deta hai.

## Run (Kaggle)

1. Kaggle notebook me GPU **T4 x2** on karein.
2. **Add-ons > Secrets** me `HF_TOKEN` naam ka secret add karein (Hugging Face token) aur is notebook ke liye enable karein.
   Token code me kabhi hardcode na karein.
3. Notebook cell me:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
!wget -q https://raw.githubusercontent.com/sonudigitalmindset-design/sonu-ai/main/sonu_ai.py -O sonu_ai.py
!python sonu_ai.py
```

4. Output me `SUCCESS! Sonu AI Full Power URL:` ke saath Cloudflare link milega — wahi chat UI hai.

## Notes

- Model: `orcarouter/Qwen3.8-27B-Uncensored-GGUF` (gated — HF account par access + token chahiye)
- Context 32K, port 8040, Ollama Flash Attention + q8_0 KV cache
- Pehli baar model download/build me time lagega; dobara run par installed model reuse hota hai
