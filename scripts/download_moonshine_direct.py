"""Direct downloader for Moonshine streaming models when native DLL is blocked."""
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]
DEST_BASE = ROOT / "models" / "asr" / "moonshine" / "download.moonshine.ai" / "model"

MODELS = {
    "tiny-streaming-en/quantized_26_08_21": [
        "adapter.ort", "cross_kv.ort", "decoder_kv.ort", "decoder_kv_with_attention.ort",
        "encoder.ort", "frontend.model.ort", "frontend.weights.ort", "streaming_config.json", "tokenizer.bin"
    ],
    "small-streaming-en/quantized_26_08_21": [
        "adapter.ort", "cross_kv.ort", "decoder_kv.ort", "decoder_kv_with_attention.ort",
        "encoder.ort", "frontend.model.ort", "frontend.weights.ort", "streaming_config.json", "tokenizer.bin"
    ]
}

def download():
    headers = {"User-Agent": "Mozilla/5.0"}
    with httpx.Client(headers=headers, timeout=60.0) as client:
        for model_sub, files in MODELS.items():
            model_dir = DEST_BASE / Path(model_sub)
            model_dir.mkdir(parents=True, exist_ok=True)
            base_url = f"https://download.moonshine.ai/model/{model_sub}/"
            for f in files:
                dest_file = model_dir / f
                if dest_file.exists() and dest_file.stat().st_size > 0:
                    continue
                url = base_url + f
                print(f"Downloading {url}...")
                resp = client.get(url)
                resp.raise_for_status()
                dest_file.write_bytes(resp.content)
                print(f"Saved {dest_file.name} ({len(resp.content)} bytes)")

if __name__ == "__main__":
    download()
    print("Moonshine models downloaded successfully.")
