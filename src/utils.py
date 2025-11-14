# src/utils.py
import torch


def clip_gradients(model, max_norm: float = 1.0):
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def generate_text(model, start_text, char2idx, idx2char, device, length=300, temperature=1.0):
    model.eval()
    chars = list(start_text)
    input_ids = torch.tensor(
        [[char2idx.get(ch, 0) for ch in chars]],
        dtype=torch.long,
        device=device,
    )
    hidden = None

    with torch.no_grad():
        for _ in range(length):
            out, hidden = model(input_ids[:, -1:], hidden)
            logits = out[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1).squeeze()
            idx = torch.multinomial(probs, 1).item()
            chars.append(idx2char[idx])
            next_id = torch.tensor([[idx]], device=device)
            input_ids = torch.cat([input_ids, next_id], dim=1)

    return "".join(chars)
