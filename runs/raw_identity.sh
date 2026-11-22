#!/bin/zsh
# Greedy raw completion that starts inside an answer (<|content_text|>), so the think gate stays closed.
# Usage: raw_identity.sh <port> <model> <out>
port=$1 model=$2 out=$3
prompt='<|message_user|><|content_text|>Explain in three sentences why the sky is blue.<|end_message|><|message_model|><|content_text|>'
curl -s 127.0.0.1:$port/api/generate -d "$(python3 -I -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "prompt": sys.argv[2], "raw": True, "stream": False, "options": {"temperature": 0, "seed": 7, "num_predict": 80}}))' "$model" "$prompt")" \
  | python3 -I -c 'import json,sys; r=json.load(sys.stdin); print(r.get("response", r))' > "$out"
cat "$out"
