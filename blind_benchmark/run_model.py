"""Run the released checkpoint on items.jsonl. CPU only. Resumable.

Uses the makers' _load_model and the same calls as their _predict_batch; the only addition is that
the True and False logits at the answer slot are saved next to the argmax token.
"""
import json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PT = os.path.join(ROOT, "upstream", "Geometric-Reasoner-124M", "demo", "models", "pytorch")
CKPT = os.path.join(ROOT, "upstream", "sophontic-reasoner-phase4b-step1000.safetensors")
sys.path.insert(0, PT)
from pathlib import Path
from sophontic_geometric_reasoning import _load_model

TRUE_ID, FALSE_ID = 17821, 25101


@torch.inference_mode()
def predict(model, tok, prompts, max_len, device):
    from holodiff.data import N_LATENT
    from holodiff.v5_chain_forward import v5_chain_forward
    from holodiff.v5_phase3_data import build_v5_phase3_batch
    batch = build_v5_phase3_batch(tok, [{"question": p, "answer": None, "task": "_demo"} for p in prompts],
                                  max_total_len=max_len, inference=True, device=device)
    T = int(batch["seq_lengths"].max().item())
    out = v5_chain_forward(model, batch["input_ids"][:, :T], latent_positions=batch["latent_positions"],
                           attention_mask=batch["attention_mask"][:, :T], k_steps=N_LATENT)
    idx = torch.arange(len(prompts), device=device)
    logits = out.final_logits[idx, batch["answer_position"], :]
    top = logits.argmax(dim=-1).tolist()
    return [{"output": tok.decode([int(t)]).strip(), "top_id": int(t),
             "logit_true": float(logits[i, TRUE_ID]), "logit_false": float(logits[i, FALSE_ID]),
             "seq_len": int(batch["seq_lengths"][i])} for i, t in enumerate(top)]


def main():
    th = os.cpu_count() or 4
    torch.set_num_threads(th)
    device = torch.device("cpu")
    model, tok, max_len = _load_model(Path(CKPT), device)
    assert TRUE_ID == tok.encode_plain("True")[0] and FALSE_ID == tok.encode_plain("False")[0]
    items = [json.loads(l) for l in open(os.path.join(HERE, "items.jsonl"), encoding="utf-8")]
    out_path = os.path.join(HERE, "my_raw_outputs.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["id"], json.loads(l)["mode"]) for l in open(out_path, encoding="utf-8")}
    s0 = [i for i in items if i["subtest"] == "S0_frozen"]
    rest = sorted([i for i in items if i["subtest"] != "S0_frozen"], key=lambda i: i["n_tokens"])
    jobs = [("single", [i]) for i in s0]                      # S0 at batch size 1
    recheck = s0[::3]                                          # 20 S0 prompts again, in padded batches
    jobs += [("padded_recheck", recheck[k:k + 5]) for k in range(0, len(recheck), 5)]
    k = 0
    while k < len(rest):
        bs = 8 if rest[k]["n_tokens"] <= 300 else 4
        jobs.append(("batched", rest[k:k + bs])); k += bs
    t0 = time.time(); n = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for mode, group in jobs:
            group = [i for i in group if (i["id"], mode) not in done]
            if not group:
                continue
            res = predict(model, tok, [i["prompt"] for i in group], max_len, device)
            for i, r in zip(group, res):
                f.write(json.dumps(dict(id=i["id"], mode=mode, threads=th, **r)) + "\n")
            f.flush(); n += len(group)
            if n % 40 < len(group):
                print(f"{n} prompts {time.time() - t0:.0f}s threads={th} len~{group[-1]['n_tokens']}", flush=True)
    print("DONE", n, f"{time.time() - t0:.0f}s", "max_len", max_len, flush=True)


if __name__ == "__main__":
    main()
