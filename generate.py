import torch
import torch.nn.functional as F

@torch.no_grad()
def generate_code(model, tok, prompt, max_new=64, temperature=0.0, top_k=5):
    model.eval()
    seq, gen_ids = tok.encode_prompt(prompt), []
    for _ in range(max_new):
        logits = model(torch.tensor([seq[-120:]], dtype=torch.long))[0, -1]
        if temperature <= 1e-6:
            nxt = int(torch.argmax(logits).item())
        else:
            vals, idxs = torch.topk(logits / temperature, min(top_k, logits.size(-1)))
            nxt = int(idxs[torch.multinomial(F.softmax(vals, dim=-1), 1).item()].item())
        seq.append(nxt)
        if nxt == tok.eos_id:
            break
        gen_ids.append(nxt)
    return tok.decode_code(gen_ids), len(gen_ids)
