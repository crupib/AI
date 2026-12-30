
from asyncio import subprocess

import tiktoken
from tiktoken import model
import torch
import gpt_gen_text

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from pkg.llms_from_scratch.ch04 import generate_text_simple


# ==========================================
# GPT Dataset Class - Chapter 2
# ==========================================

class GPTDatasetV1(Dataset):

    def __init__(self, txt, tokenizer, max_length, stride):

        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(
            txt,
            allowed_special={'<|endoftext|>'}
        )

        for i in range(0, len(token_ids) - max_length, stride):

            input_chunk = token_ids[i:i + max_length]

            target_chunk = token_ids[
                i + 1:i + max_length + 1
            ]

            self.input_ids.append(
                torch.tensor(input_chunk)
            )

            self.target_ids.append(
                torch.tensor(target_chunk)
            )

    def __len__(self):

        return len(self.input_ids)

    def __getitem__(self, idx):

        return self.input_ids[idx], self.target_ids[idx]


# ==========================================
# Create DataLoader - Chapter 2
# ==========================================

def create_dataloader_v1(
        txt,
        batch_size=4,
        max_length=256,
        stride=128,
        shuffle=True,
        drop_last=True,
        num_workers=0):

    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = GPTDatasetV1(
        txt,
        tokenizer,
        max_length,
        stride
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader


# ==========================================
# Text to Token IDs
# ==========================================

def text_to_token_ids(text, tokenizer):

    encoded = tokenizer.encode(
        text,
        allowed_special={'<|endoftext|>'}
    )

    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    return encoded_tensor


# ==========================================
# Token IDs to Text
# ==========================================

def token_ids_to_text(token_ids, tokenizer):

    flat = token_ids.squeeze(0)

    return tokenizer.decode(flat.tolist())


# ==========================================
# Read Training File
# ==========================================

def read_text_file(file_path):

    with open(file_path, "r", encoding="utf-8") as file:

        text_data = file.read()

    return text_data


# ==========================================
# Create Training and Validation Loaders
# ==========================================

def create_train_val_loaders(
        text_data,
        config,
        train_ratio=0.90,
        batch_size=2):

    split_idx = int(train_ratio * len(text_data))

    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    context_length = config["context_length"]

    torch.manual_seed(123)

    # Training DataLoader
    train_loader = create_dataloader_v1(
        train_data,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    # Validation DataLoader
    val_loader = create_dataloader_v1(
        val_data,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    print("\nTraining and validation statistics:")

    print("Training characters:", len(train_data))
    print("Validation characters:", len(val_data))

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    return train_loader, val_loader

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)         #1
    target_batch = target_batch.to(device)      
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)     #1
    else:
        num_batches = min(num_batches, len(data_loader))   #2
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            total_loss += loss.item()    #3
        else:
            break
    return total_loss / num_batches   #4
# ==========================================
# Main Function
# ==========================================

def main():
    import subprocess

    subprocess.run(["clear"])
    # ======================================
    # Initialize Tokenizer and Model
    # ======================================

    tokenizer = tiktoken.get_encoding("gpt2")

    config = gpt_gen_text.GPT_CONFIG_124M

    model = gpt_gen_text.model
    model.eval()

    start_context = "Every effort moves you"

    # ======================================
    # Read Training Data
    # ======================================

    file_path = Path(__file__).resolve().parent / "the-verdict.txt"

    if not file_path.exists():

        print(f"Error: File '{file_path}' not found.")
        return

    text_data = read_text_file(file_path)

    total_characters = len(text_data)

    total_tokens = len(
        tokenizer.encode(
            text_data,
            allowed_special={'<|endoftext|>'}
        )
    )

    print("\nTraining data statistics:")
    print("Characters:", total_characters)
    print("Tokens:", total_tokens)

    # ======================================
    # Create Training and Validation Loaders
    # ======================================

    train_loader, val_loader = create_train_val_loaders(
        text_data=text_data,
        config=config,
        train_ratio=0.90,
        batch_size=2
    )

    # ======================================
    # Inspect Training DataLoader
    # ======================================

    print("\nTraining DataLoader:")

    for batch_idx, (input_batch, target_batch) in enumerate(
            train_loader):

        print(
            f"Batch {batch_idx + 1}:",
            input_batch.shape,
            target_batch.shape
        )

    # ======================================
    # Inspect Validation DataLoader
    # ======================================

    print("\nValidation DataLoader:")

    for batch_idx, (input_batch, target_batch) in enumerate(
            val_loader):

        print(
            f"Batch {batch_idx + 1}:",
            input_batch.shape,
            target_batch.shape
        )

    # ======================================
    # Generate Text
    # ======================================

    token_ids = generate_text_simple(
        model=model,
        idx=text_to_token_ids(
            start_context,
            tokenizer
        ),
        max_new_tokens=10,
        context_size=config["context_length"]
    )

    print("\nInput text:")
    print(start_context)

    print("\nToken IDs:")
    print(token_ids)

    print("\nToken IDs shape:")
    print(token_ids.shape)

    print("\nOutput text:")
    print(token_ids_to_text(token_ids, tokenizer))

    # ======================================
    # Example Inputs and Targets
    # ======================================

    inputs = torch.tensor([
        [16833, 3626, 6100],
        [40, 1107, 588]
    ])

    targets = torch.tensor([
        [3626, 6100, 345],
        [1107, 588, 11311]
    ])

    # ======================================
    # Calculate Logits and Probabilities
    # ======================================

    with torch.no_grad():

        logits = model(inputs)

    probas = torch.softmax(logits, dim=-1)

    print("\nInputs shape:", inputs.shape)
    print("Logits shape:", logits.shape)
    print("Probas shape:", probas.shape)

    # ======================================
    # Find Predicted Token IDs
    # ======================================

    token_ids = torch.argmax(
        probas,
        dim=-1,
        keepdim=True
    )

    print("\nToken IDs:", token_ids)

    print(
        "Targets batch 1:",
        token_ids_to_text(targets[0], tokenizer)
    )

    print(
        "Outputs batch 1:",
        token_ids_to_text(
            token_ids[0].flatten(),
            tokenizer
        )
    )

    print(
        "Targets batch 2:",
        token_ids_to_text(targets[1], tokenizer)
    )

    print(
        "Outputs batch 2:",
        token_ids_to_text(
            token_ids[1].flatten(),
            tokenizer
        )
    )

    # ======================================
    # Extract Target Probabilities
    # ======================================

    print("\n" + "*" * 40)

    text_idx = 0

    target_probas_1 = probas[
        text_idx,
        [0, 1, 2],
        targets[text_idx]
    ]

    print("Text 1:", target_probas_1)

    text_idx = 1

    target_probas_2 = probas[
        text_idx,
        [0, 1, 2],
        targets[text_idx]
    ]

    print("Text 2:", target_probas_2)

    # ======================================
    # Calculate Log Probabilities
    # ======================================

    print("\n" + "*" * 40)

    log_probas = torch.log(
        torch.cat(
            (target_probas_1, target_probas_2)
        )
    )

    print("Log probabilities:", log_probas)

    avg_log_probas = torch.mean(log_probas)

    print(
        "Average log probabilities:",
        avg_log_probas
    )

    neg_avg_log_probas = -avg_log_probas

    print(
        "Negative average log probabilities:",
        neg_avg_log_probas
    )

    # ======================================
    # Flatten Logits and Targets
    # ======================================

    print("\n" + "*" * 40)

    print("Logits shape:", logits.shape)
    print("Targets shape:", targets.shape)

    logits_flat = logits.flatten(0, 1)

    targets_flat = targets.flatten()

    print("Flattened logits:", logits_flat.shape)
    print("Flattened targets:", targets_flat.shape)

    # ======================================
    # Calculate Cross-Entropy Loss
    # ======================================

    loss = torch.nn.functional.cross_entropy(
        logits_flat,
        targets_flat
    )

    print("\nCross-entropy loss:", loss.item())

    print(
        "Manually calculated loss:",
        neg_avg_log_probas.item()
    )

    print(
        "Loss values match:",
        torch.allclose(loss, neg_avg_log_probas)
    )

    # ======================================
    # Calculate Perplexity
    # ======================================

    perplexity = torch.exp(loss)

    print("Perplexity:", perplexity.item())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)   #1
    with torch.no_grad():                                        #2
        train_loss = calc_loss_loader(train_loader, model, device)    #3
        val_loss = calc_loss_loader(val_loader, model, device)
    print("Training loss:", train_loss)
    print("Validation loss:", val_loss)
# ==========================================
# Program Entry Point
# ==========================================

if __name__ == "__main__":

    main()
