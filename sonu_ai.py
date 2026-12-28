import warnings
warnings.filterwarnings("ignore")

import os, sys, time, shutil, subprocess, urllib.request, re, json, threading, requests, traceback, io, zipfile
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()  # Kaggle Secrets / env se set karein, code me token mat likhein
PORT = 8040

def run_cmd(cmd, retries=2):
    for attempt in range(1, retries + 1):
        res = subprocess.run(cmd, shell=True, text=True)
        if res.returncode == 0:
            return True
        time.sleep(2)
    return False

# 1. Purane processes clean & packages install
print("[1/6] Packages install aur purane ports clean ho rahe hain...")
subprocess.run(["pkill", "-9", "-f", "cloudflared"], stderr=subprocess.DEVNULL)
subprocess.run(["pkill", "-9", "-f", "bore"], stderr=subprocess.DEVNULL)
subprocess.run(f"fuser -k 8000/tcp 8010/tcp 8020/tcp 8025/tcp 8030/tcp 8031/tcp 8032/tcp 8035/tcp {PORT}/tcp 2>/dev/null || true", shell=True)
run_cmd("apt-get update -qq && apt-get install -y -qq zstd pciutils curl wget")
run_cmd(f"{sys.executable} -m pip install -q fastapi uvicorn requests huggingface_hub python-multipart pypdf")

# 2. Ollama & Cloudflared install
print("[2/6] Ollama aur Cloudflared install/verify ho raha hai...")
if not shutil.which("ollama"):
    if not run_cmd("curl -fsSL https://ollama.com/install.sh | sh", retries=3):
        raise RuntimeError("Ollama install fail hua. Internet ON check karein.")

if not shutil.which("cloudflared"):
    run_cmd("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared", retries=3)

# 3. Ollama background server start (Full 30GB GPU + Flash Attention)
print("[3/6] Ollama server start ho raha hai (30GB VRAM + Flash Attention)...")
subprocess.run(["pkill", "-9", "-f", "ollama serve"], stderr=subprocess.DEVNULL)
time.sleep(1)
env = os.environ.copy()
env["OLLAMA_ORIGINS"] = "*"
env["OLLAMA_HOST"] = "0.0.0.0:11434"
env["OLLAMA_KEEP_ALIVE"] = "24h"
env["OLLAMA_FLASH_ATTENTION"] = "1"
env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
env["OLLAMA_MAX_LOADED_MODELS"] = "1"
subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)

server_ready = False
for _ in range(25):
    try:
        if urllib.request.urlopen("http://127.0.0.1:11434/", timeout=2).status == 200:
            server_ready = True
            break
    except Exception:
        time.sleep(1)

if not server_ready:
    raise RuntimeError("Ollama server start nahi ho paya.")

# 4. Download & Build Model (32K Context + Full GPU)
tags_json = urllib.request.urlopen("http://127.0.0.1:11434/api/tags").read().decode()
if "qwen3.8:27b-uncensored" not in tags_json:
    print("[4/6] Qwen 3.8 27B + Vision download ho raha hai...")
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN set nahi hai. Kaggle Secrets me HF_TOKEN add karke notebook me enable karein, ya env var set karein.")
    from huggingface_hub import hf_hub_download
    os.makedirs("/kaggle/working/weights", exist_ok=True)
    gguf_path = hf_hub_download(
        repo_id="orcarouter/Qwen3.8-27B-Uncensored-GGUF",
        filename="Qwen3.8-27B-Uncensored-Q4_K_M.gguf",
        local_dir="/kaggle/working/weights",
        token=HF_TOKEN
    )
    mmproj_path = hf_hub_download(
        repo_id="orcarouter/Qwen3.8-27B-Uncensored-GGUF",
        filename="mmproj-Qwen3.8-27B-Uncensored-f16.gguf",
        local_dir="/kaggle/working/weights",
        token=HF_TOKEN
    )
    os.makedirs("/kaggle/working/sonu_build", exist_ok=True)
    with open("/kaggle/working/sonu_build/Modelfile", "w") as f:
        f.write(f"""FROM {gguf_path}
FROM {mmproj_path}
PARAMETER num_ctx 32768
PARAMETER num_batch 1024
PARAMETER num_gpu 999
PARAMETER temperature 0.7
""")
    print("Model build ho raha hai...")
    if not run_cmd("ollama create qwen3.8:27b-uncensored -f /kaggle/working/sonu_build/Modelfile", retries=2):
        raise RuntimeError("Model build fail hua.")
    shutil.rmtree("/kaggle/working/weights", ignore_errors=True)
    shutil.rmtree("/kaggle/working/sonu_build", ignore_errors=True)
else:
    print("[4/6] Model pehle se installed hai.")

# 5. Model ko Dual T4 GPU mein pre-load karein
print("[5/6] Model ko full 30GB Dual T4 GPU mein load kar raha hoon...")
try:
    requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={"model": "qwen3.8:27b-uncensored", "messages": [{"role": "user", "content": "hi"}], "stream": False, "think": False, "options": {"num_predict": 1, "num_ctx": 32768}},
        timeout=300
    )
    print("Model GPU mein ready hai!")
except Exception as e:
    print("Warmup note:", e)

# 6. FastAPI Chat Server (.zip Support + Thinking Mode + Unlimited Output)
print("[6/6] Sonu AI Chat server aur Cloudflare link start ho raha hai...")
app = FastAPI()

ALLOWED_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".htm", ".css", ".scss",
    ".php", ".json", ".md", ".txt", ".sql", ".xml", ".yaml", ".yml", ".ini",
    ".env", ".sh", ".bat", ".c", ".cpp", ".h", ".java", ".kt", ".csv", ".log"
}
IGNORE_DIRS = ("node_modules/", ".git/", "__pycache__/", "vendor/", "dist/", "build/")

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    data = await file.read()
    fname = file.filename or "file"
    ext = os.path.splitext(fname.lower())[1]

    if ext == ".zip":
        extracted = []
        total_chars = 0
        MAX_TOTAL = 100000
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    zname = info.filename
                    if any(ig in zname for ig in IGNORE_DIRS):
                        continue
                    zext = os.path.splitext(zname.lower())[1]
                    if zext in ALLOWED_EXTS or info.file_size < 15000:
                        try:
                            raw = zf.read(info).decode("utf-8", errors="ignore")
                            if "\x00" in raw:
                                continue
                            chunk = raw[:15000]
                            block = f"\n--- FILE: {zname} ---\n{chunk}\n"
                            if total_chars + len(block) > MAX_TOTAL:
                                extracted.append("\n[...baki files context limit ki wajah se skip ki gayi...]")
                                break
                            extracted.append(block)
                            total_chars += len(block)
                        except Exception:
                            pass
            return {
                "ok": True,
                "name": fname,
                "files_count": len(extracted),
                "content": f"ZIP ARCHIVE ({fname}):\n" + "".join(extracted)
            }
        except Exception as e:
            return {"ok": False, "error": f"ZIP read error: {e}"}

    elif ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join([p.extract_text() or "" for p in reader.pages[:40]])[:60000]
        return {"ok": True, "name": fname, "files_count": 1, "content": f"PDF ({fname}):\n{text}"}

    else:
        text = data.decode("utf-8", errors="ignore")[:60000]
        return {"ok": True, "name": fname, "files_count": 1, "content": f"FILE ({fname}):\n{text}"}

CHAT_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sonu AI — Full Power</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #111; color: #e8e8e8; font-family: system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; height: 100vh; }
  .top { background: #1a1a1a; padding: 10px 16px; border-bottom: 1px solid #333; display: flex; justify-content: space-between; align-items: center; gap: 10px; }
  .top-left { display: flex; align-items: center; gap: 10px; }
  button { background: #262626; color: #eee; border: 1px solid #444; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12.5px; }
  button:hover { background: #333; }
  button.on { background: #1b4d3e; border-color: #2ecc71; color: #2ecc71; }
  #chatBox { flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px; }
  .msg { padding: 12px 16px; border-radius: 12px; max-width: 86%; line-height: 1.6; font-size: 14.5px; word-break: break-word; }
  .user { background: #222831; align-self: flex-end; border: 1px solid #394867; white-space: pre-wrap; }
  .ai { background: #1b1b1b; align-self: flex-start; border: 1px solid #333; }
  .ai strong { color: #ffffff; font-weight: 700; }
  .ai h1, .ai h2, .ai h3, .ai h4 { margin: 10px 0 6px; color: #a8c7fa; font-weight: 600; }
  .ai p { margin-bottom: 8px; }
  .ai ul, .ai ol { margin: 6px 0 10px 20px; }
  .ai li { margin-bottom: 4px; }

  .think-box { background: #15171c; border: 1px solid #2e3440; border-radius: 8px; margin-bottom: 10px; padding: 8px 12px; font-size: 13px; color: #9aa0a6; }
  .think-box summary { cursor: pointer; color: #8ab4f8; font-weight: 600; user-select: none; }
  .think-content { margin-top: 8px; white-space: pre-wrap; line-height: 1.5; max-height: 300px; overflow-y: auto; border-top: 1px solid #2e3440; padding-top: 8px; }

  .code-box { background: #0d0e11; border: 1px solid #343840; border-radius: 10px; margin: 10px 0; overflow: hidden; }
  .code-header { background: #202227; padding: 6px 12px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #343840; font-size: 12px; color: #9aa0a6; }
  .copy-btn { background: #2c2f36; border: 1px solid #454a54; color: #e8e8e8; padding: 3px 10px; border-radius: 5px; font-size: 11.5px; cursor: pointer; }
  .copy-btn:hover { background: #3b4049; }
  .code-box pre { margin: 0; padding: 12px; overflow-x: auto; background: transparent; border: none; }
  .ai code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13.5px; background: #252629; padding: 2px 5px; border-radius: 4px; }
  .code-box pre code { background: transparent; padding: 0; color: #e6edf3; }

  .msg-footer { display: flex; justify-content: flex-end; margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.06); }
  .copy-msg-btn { background: transparent; border: 1px solid #383a40; color: #9aa0a6; padding: 3px 9px; border-radius: 5px; font-size: 11.5px; cursor: pointer; }
  .copy-msg-btn:hover { background: #282a2e; color: #fff; }

  .bottom { background: #1a1a1a; padding: 12px 16px; border-top: 1px solid #333; display: flex; gap: 8px; align-items: center; }
  #fileTag { font-size: 12px; color: #2ecc71; max-width: 160px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  #prompt { flex: 1; background: #111; color: #fff; border: 1px solid #444; padding: 10px 12px; border-radius: 8px; font-size: 14.5px; resize: none; outline: none; }
  #sendBtn { background: #2b6cb0; border-color: #2b6cb0; color: #fff; font-weight: 600; padding: 0 18px; height: 40px; }
  #stopBtn { display: none; background: #c53030; border-color: #c53030; color: #fff; font-weight: 600; padding: 0 18px; height: 40px; }
  #stopBtn:hover { background: #9b2c2c; }
</style>
</head>
<body>
  <div class="top">
    <div class="top-left">
      <strong>Sonu AI (32K • Unlimited)</strong>
      <button id="thinkBtn" class="on" onclick="toggleThink()">Deep Think: ON</button>
    </div>
    <button onclick="clearChat()">Clear</button>
  </div>
  <div id="chatBox"></div>
  <div class="bottom">
    <input type="file" id="fileIn" style="display:none;" accept=".zip,.pdf,.txt,.py,.js,.ts,.html,.css,.php,.json,.md,.sql,.csv,.xml,.sh,.c,.cpp,.java,.kt" onchange="uploadFile(event)">
    <button onclick="document.getElementById('fileIn').click()">+ Zip / File</button>
    <span id="fileTag"></span>
    <textarea id="prompt" rows="1" placeholder="Message likhein ya .zip upload karein..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMsg();}"></textarea>
    <button id="sendBtn" onclick="sendMsg()">Send</button>
    <button id="stopBtn" onclick="stopGenerating()">Stop</button>
  </div>

<script>
  marked.setOptions({ breaks: true, gfm: true });
  const STORAGE_KEY = 'sonu_ai_full_v2';
  let messages = [], busy = false, autoScroll = true, abortController = null, thinkOn = true, attachedText = null, attachedName = null;
  const chatBox = document.getElementById('chatBox');

  function toggleThink() {
    thinkOn = !thinkOn;
    const b = document.getElementById('thinkBtn');
    b.innerText = 'Deep Think: ' + (thinkOn ? 'ON' : 'OFF');
    b.classList.toggle('on', thinkOn);
  }

  async function uploadFile(e) {
    const f = e.target.files[0];
    if (!f) return;
    const tag = document.getElementById('fileTag');
    tag.innerText = 'Reading ' + f.name + '...';
    const fd = new FormData();
    fd.append('file', f);
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: fd });
      const data = await res.json();
      if (!data.ok) {
        tag.innerText = 'Error!';
        alert(data.error || 'Upload fail hua');
        return;
      }
      attachedText = data.content;
      attachedName = data.name;
      tag.innerText = `[${data.name} (${data.files_count} files)]`;
    } catch (err) {
      tag.innerText = 'Upload error';
    }
    e.target.value = '';
  }

  function saveHistory() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-40))); } catch (e) {}
  }

  function loadHistory() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (!saved) return;
      messages = JSON.parse(saved) || [];
      chatBox.innerHTML = '';
      messages.forEach(m => {
        if (m.role === 'user') {
          appendMsg('user', m.display || m.content);
        } else {
          const aiDiv = appendMsg('ai', marked.parse(m.content || ''));
          enhanceCodeBoxes(aiDiv);
          addMessageCopyFooter(aiDiv, m.content || '');
        }
      });
      chatBox.scrollTop = chatBox.scrollHeight;
    } catch (e) { messages = []; }
  }

  chatBox.addEventListener('scroll', () => {
    const distanceFromBottom = chatBox.scrollHeight - chatBox.scrollTop - chatBox.clientHeight;
    autoScroll = distanceFromBottom < 80;
  });

  function scrollIfAllowed() {
    if (autoScroll) chatBox.scrollTop = chatBox.scrollHeight;
  }

  function clearChat() {
    stopGenerating();
    messages = [];
    attachedText = null; attachedName = null;
    document.getElementById('fileTag').innerText = '';
    localStorage.removeItem(STORAGE_KEY);
    chatBox.innerHTML = '';
    autoScroll = true;
  }

  function stopGenerating() {
    if (abortController) {
      abortController.abort();
      abortController = null;
    }
  }

  function setBusyState(isBusy) {
    busy = isBusy;
    document.getElementById('sendBtn').style.display = isBusy ? 'none' : 'inline-block';
    document.getElementById('stopBtn').style.display = isBusy ? 'inline-block' : 'none';
  }

  function copyText(text, btn) {
    navigator.clipboard.writeText(text).then(() => {
      const old = btn.innerText;
      btn.innerText = 'Copied!';
      setTimeout(() => { btn.innerText = old; }, 1200);
    });
  }

  function enhanceCodeBoxes(container) {
    container.querySelectorAll('pre').forEach(pre => {
      if (pre.parentElement && pre.parentElement.classList.contains('code-box')) return;
      const codeEl = pre.querySelector('code');
      let lang = 'text';
      if (codeEl && codeEl.className) {
        const m = codeEl.className.match(/language-([a-zA-Z0-9_-]+)/);
        if (m) lang = m[1];
      }
      const box = document.createElement('div');
      box.className = 'code-box';

      const header = document.createElement('div');
      header.className = 'code-header';
      const label = document.createElement('span');
      label.innerText = lang;

      const btn = document.createElement('button');
      btn.className = 'copy-btn';
      btn.innerText = 'Copy';
      btn.onclick = () => copyText(codeEl ? codeEl.innerText : pre.innerText, btn);

      header.appendChild(label);
      header.appendChild(btn);

      pre.parentNode.insertBefore(box, pre);
      box.appendChild(header);
      box.appendChild(pre);
    });
  }

  function addMessageCopyFooter(div, rawText) {
    const oldFooter = div.querySelector('.msg-footer');
    if (oldFooter) oldFooter.remove();
    const footer = document.createElement('div');
    footer.className = 'msg-footer';
    const btn = document.createElement('button');
    btn.className = 'copy-msg-btn';
    btn.innerText = 'Copy All';
    btn.onclick = () => copyText(rawText, btn);
    footer.appendChild(btn);
    div.appendChild(footer);
  }

  function appendMsg(role, content) {
    const div = document.createElement('div');
    div.className = 'msg ' + (role === 'user' ? 'user' : 'ai');
    if (role === 'user') div.innerText = content;
    else div.innerHTML = content;
    chatBox.appendChild(div);
    if (autoScroll) chatBox.scrollTop = chatBox.scrollHeight;
    return div;
  }

  async function sendMsg() {
    if (busy) return;
    const inp = document.getElementById('prompt'), txt = inp.value.trim();
    if (!txt && !attachedText) return;
    inp.value = '';
    autoScroll = true;
    setBusyState(true);
    abortController = new AbortController();

    const displayMsg = attachedName ? `📎 [${attachedName}]\n${txt}` : txt;
    const fullContent = attachedText ? `${attachedText}\n\nUSER QUESTION:\n${txt || 'Is file/zip ko analyze karein.'}` : txt;

    attachedText = null; attachedName = null;
    document.getElementById('fileTag').innerText = '';

    messages.push({ role: 'user', content: fullContent, display: displayMsg });
    saveHistory();
    appendMsg('user', displayMsg);
    const aiDiv = appendMsg('ai', '...');

    let thinkingTxt = '';
    let replyTxt = '';
    let buffer = '';

    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: messages.slice(-30).map(m => ({ role: m.role, content: m.content })),
          think: thinkOn
        }),
        signal: abortController.signal
      });
      const reader = res.body.getReader(), dec = new TextDecoder();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += dec.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.trim()) continue;
          try {
            const ev = JSON.parse(line);
            if (ev.t === 'think') thinkingTxt += ev.v;
            else if (ev.t === 'content') replyTxt += ev.v;
          } catch (e) {}
        }

        let html = '';
        if (thinkingTxt) {
          html += `<details class="think-box" ${replyTxt ? '' : 'open'}><summary>Deep Thinking (${thinkingTxt.length} chars)</summary><div class="think-content">${thinkingTxt.replace(/</g, '&lt;').replace(/>/g, '&gt;')}</div></details>`;
        }
        if (replyTxt) {
          html += marked.parse(replyTxt);
        } else if (!thinkingTxt) {
          html = 'Soch raha hoon...';
        }
        aiDiv.innerHTML = html;
        enhanceCodeBoxes(aiDiv);
        scrollIfAllowed();
      }
    } catch (e) {
      if (e.name === 'AbortError') {
        replyTxt += replyTxt.trim() ? '\n\n*(Stopped)*' : '*(Stopped)*';
        aiDiv.innerHTML = (thinkingTxt ? `<details class="think-box"><summary>Deep Thinking</summary><div class="think-content">${thinkingTxt}</div></details>` : '') + marked.parse(replyTxt);
        enhanceCodeBoxes(aiDiv);
      } else {
        aiDiv.innerText = 'Error: ' + e.message;
      }
    } finally {
      const finalReply = replyTxt.trim();
      if (finalReply) {
        messages.push({ role: 'assistant', content: finalReply });
        saveHistory();
        addMessageCopyFooter(aiDiv, finalReply);
      }
      abortController = null;
      setBusyState(false);
    }
  }

  loadHistory();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home():
    return CHAT_HTML

@app.post("/chat")
async def chat_endpoint(request: Request):
    body = await request.json()
    messages = body.get("messages", [])[-30:]
    use_think = body.get("think", True)

    def generate():
        try:
            with requests.post(
                "http://127.0.0.1:11434/api/chat",
                json={
                    "model": "qwen3.8:27b-uncensored",
                    "messages": messages,
                    "stream": True,
                    "think": use_think,
                    "options": {
                        "num_ctx": 32768,
                        "num_batch": 1024,
                        "num_gpu": 999,
                        "num_predict": -1,
                        "temperature": 0.7
                    }
                },
                stream=True,
                timeout=(15, 900)
            ) as res:
                for line in res.iter_lines(chunk_size=1):
                    if line:
                        data = json.loads(line.decode("utf-8"))
                        msg = data.get("message", {})
                        th = msg.get("thinking", "")
                        ct = msg.get("content", "")
                        if th:
                            yield json.dumps({"t": "think", "v": th}) + "\n"
                        if ct:
                            yield json.dumps({"t": "content", "v": ct}) + "\n"
                        if data.get("done"):
                            break
        except Exception as e:
            yield json.dumps({"t": "content", "v": f"\n\n[Stream Error: {e}]"}) + "\n"

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

server_error = []
def run_server():
    try:
        uvicorn.run(app, host="127.0.0.1", port=PORT, http="h11", loop="asyncio", log_level="warning")
    except Exception:
        server_error.append(traceback.format_exc())

threading.Thread(target=run_server, daemon=True).start()

server_ok = False
for _ in range(15):
    if server_error:
        print("UVICORN ERROR:\n", server_error[0])
        break
    try:
        if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2).status == 200:
            server_ok = True
            break
    except Exception:
        time.sleep(1)

if not server_ok:
    raise RuntimeError("Server start nahi ho paya.")

if os.path.exists("/tmp/sonu_cf.log"):
    os.remove("/tmp/sonu_cf.log")

subprocess.Popen(
    ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}"],
    stdout=open("/tmp/sonu_cf.log", "w"),
    stderr=subprocess.STDOUT
)

public_url = None
for _ in range(25):
    time.sleep(1)
    if os.path.exists("/tmp/sonu_cf.log"):
        with open("/tmp/sonu_cf.log", "r") as f:
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", f.read())
            if m:
                public_url = m.group(0)
                break

print("SUCCESS! Sonu AI Full Power URL:", public_url)
