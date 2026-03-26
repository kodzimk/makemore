import torch
import torch.nn.functional as F

names = open("names.txt", "r").read().splitlines()


chars = sorted(set(''.join(names)))
stoi = {c: i+1 for i, c in enumerate(chars)}
stoi['.'] = 0
itos = {i: c for c, i in stoi.items()}
vocab_size = len(stoi)  # 27
print(f"Vocabulary size: {vocab_size}")
print(f"Total names: {len(names)}")


context_size = max(len(n) for n in names) + 2 
print(f"Context size: {context_size}")


def encode(seq):

    while len(seq) < context_size:
        seq = '.' + seq
    return [stoi[c] for c in seq]

xs, ys = [], []
for name in names:
    line = '.' + name + '.'
    for i in range(1, len(line)):
        context = line[:i]          
        target  = line[i]          
        xs.append(encode(context))
        ys.append(stoi[target])

xs = torch.tensor(xs)   
ys = torch.tensor(ys)   
print(f"Training examples: {xs.shape[0]}")

g = torch.Generator().manual_seed(2147483647)
W = torch.randn((context_size * vocab_size, vocab_size), generator=g, requires_grad=True)

xenc = F.one_hot(xs, num_classes=vocab_size).float()  # (N, context_size, vocab_size)
xenc = xenc.view(xs.shape[0], -1)                     # (N, context_size * vocab_size)

learning_rate = 1
epochs = 2000

print("\nTraining...")
for i in range(epochs):
    # forward pass
    logits = xenc @ W
    log_count = logits.exp()
    prob = log_count / log_count.sum(1, keepdim=True)
    loss = -prob[torch.arange(len(ys)), ys].log().mean()

    W.grad = None
    loss.backward()

    W.data -= learning_rate * W.grad

    if i % 20 == 0:
        print(f"step {i:4d} | loss: {loss.item():.4f}")

print(f"\nFinal loss: {loss.item():.4f}")


print("\nGenerated names:")
for _ in range(20):
    out = []
    context = [0] * context_size 

    while True:
        xenc_gen = F.one_hot(torch.tensor(context), num_classes=vocab_size).float()
        xenc_gen = xenc_gen.view(1, -1)

        logits = xenc_gen @ W
        log_count = logits.exp()
        prob = log_count / log_count.sum(1, keepdim=True)

        ix = torch.multinomial(prob.squeeze(), num_samples=1, replacement=True, generator=g).item()

        out.append(itos[ix])
        context = context[1:] + [ix]  

        if ix == 0:
            break

    name = ''.join(out[:-1])  
    if name:
        print(name)