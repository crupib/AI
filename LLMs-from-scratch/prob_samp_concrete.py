import subprocess
import tiktoken
import torch
import gpt_gen_text
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
vocab = { 
        "closer": 0,
        "every": 1, 
        "effort": 2, 
        "forward": 3,
        "inches": 4,
        "moves": 5, 
        "pizza": 6,
        "toward": 7,
        "you": 8,
    } 
inverse_vocab = {v: k for k, v in vocab.items()}

def softmax_with_temperature(logits, temperature):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=0)

def print_sampled_tokens(probas):
    torch.manual_seed(123)
    print("\nSampling 1,000 tokens from the distribution:")
    sample = [torch.multinomial(probas, num_samples=1).item()
             for i in range(1_000)]
    sampled_ids = torch.bincount(
     torch.tensor(sample),
     minlength=len(vocab)
  )
    for i, freq in enumerate(sampled_ids):
        print(f"{freq} x {inverse_vocab[i]}")


def main():
    subprocess.run(["clear"])
    print("Running prob_samp_concrete.py")
    
    inverse_vocab = {v: k for k, v in vocab.items()}
    next_token_logits = torch.tensor(
        [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
    )
    
    probas = torch.softmax(next_token_logits, dim=0)
    next_token_id = torch.argmax(probas).item()
    print("argmax token:", inverse_vocab[next_token_id])
    
    torch.manual_seed(123) 
    next_token_id = torch.multinomial(probas, num_samples=1).item()
    print("multinomial token:", inverse_vocab[next_token_id])
    print_sampled_tokens(probas)
    
    temperatures = [1, 0.1, 5]                                     #1
    scaled_probas = [softmax_with_temperature(next_token_logits, T)
                for T in temperatures]
    for T, probabilities in zip(
        temperatures, scaled_probas):
         print(f"\nTemperature = {T}")
    print_sampled_tokens(probabilities)
    x = torch.arange(len(vocab))
    bar_width = 0.15
    fig, ax = plt.subplots(figsize=(5, 3))
    for i, T in enumerate(temperatures):
        rects = ax.bar(x + i * bar_width, scaled_probas[i], 
                   bar_width, label=f'Temperature = {T}')
    ax.set_ylabel('Probability')
    ax.set_xticks(x)
    ax.set_xticklabels(vocab.keys(), rotation=90)
    ax.legend()
    plt.tight_layout()
    plt.show()
#******************************************************************************    
if __name__ == "__main__":
    main()