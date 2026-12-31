import subprocess
import tiktoken
import torch
import gpt_gen_text

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from pkg.llms_from_scratch.ch04 import generate_text_simple
from GPTModel import GPTModel
from GPT_CONFIG_124M import GPT_CONFIG_124M

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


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


# ==========================================
# Calculate Loss for a Single Batch
# ==========================================

def calc_loss_batch(input_batch, target_batch, model, device):

    input_batch = input_batch.to(device)       #1
    target_batch = target_batch.to(device)

    logits = model(input_batch)

    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )

    return loss


# ==========================================
# Calculate Loss for DataLoader
# ==========================================

def calc_loss_loader(
        data_loader,
        model,
        device,
        num_batches=None):

    total_loss = 0.

    if len(data_loader) == 0:

        return float("nan")

    elif num_batches is None:

        num_batches = len(data_loader)         #1

    else:

        num_batches = min(
            num_batches,
            len(data_loader)
        )                                     #2

    if num_batches <= 0:

        return float("nan")

    for i, (input_batch, target_batch) in enumerate(data_loader):

        if i < num_batches:

            loss = calc_loss_batch(
                input_batch,
                target_batch,
                model,
                device
            )

            total_loss += loss.item()          #3

        else:

            break

    return total_loss / num_batches            #4


# ==========================================
# Train Model
# ==========================================

def train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs,
        eval_freq,
        eval_iter,
        start_context,
        tokenizer):

    train_losses = []
    val_losses = []
    track_tokens_seen = []                     #1

    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):             #2

        model.train()

        for input_batch, target_batch in train_loader:

            optimizer.zero_grad()              #3

            loss = calc_loss_batch(
                input_batch,
                target_batch,
                model,
                device
            )

            loss.backward()                    #4

            optimizer.step()                   #5

            tokens_seen += input_batch.numel()

            global_step += 1

            if global_step % eval_freq == 0:   #6

                train_loss, val_loss = evaluate_model(
                    model,
                    train_loader,
                    val_loader,
                    device,
                    eval_iter
                )

                train_losses.append(train_loss)

                val_losses.append(val_loss)

                track_tokens_seen.append(tokens_seen)

                print(
                    f"Ep {epoch + 1} "
                    f"(Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        generate_and_print_sample(             #7
            model,
            tokenizer,
            device,
            start_context
        )

    return train_losses, val_losses, track_tokens_seen


# ==========================================
# Evaluate Model
# ==========================================

def evaluate_model(
        model,
        train_loader,
        val_loader,
        device,
        eval_iter):

    model.eval()                               #1

    with torch.no_grad():                      #2

        train_loss = calc_loss_loader(
            train_loader,
            model,
            device,
            num_batches=eval_iter
        )

        val_loss = calc_loss_loader(
            val_loader,
            model,
            device,
            num_batches=eval_iter
        )

    model.train()

    return train_loss, val_loss


# ==========================================
# Generate and Print Sample
# ==========================================

def generate_and_print_sample(
        model,
        tokenizer,
        device,
        start_context):

    model.eval()

    context_size = model.pos_emb.weight.shape[0]

    encoded = text_to_token_ids(
        start_context,
        tokenizer
    ).to(device)

    with torch.no_grad():

        token_ids = generate_text_simple(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size
        )

    decoded_text = token_ids_to_text(
        token_ids,
        tokenizer
    )

    print(decoded_text.replace("\n", " "))      #1

    model.train()


# ==========================================
# Plot Training and Validation Losses
# ==========================================

def plot_losses(
        epochs_seen,
        tokens_seen,
        train_losses,
        val_losses):

    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(
        epochs_seen,
        train_losses,
        label="Training loss"
    )

    ax1.plot(
        epochs_seen,
        val_losses,
        linestyle="-.",
        label="Validation loss"
    )

    ax1.set_xlabel("Epochs")

    ax1.set_ylabel("Loss")

    ax1.legend(loc="upper right")

    ax1.xaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    ax2 = ax1.twiny()                           #1

    ax2.plot(
        tokens_seen,
        train_losses,
        alpha=0
    )

    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()

    plt.show()


# ==========================================
# Main Function
# ==========================================

def main():

    subprocess.run(["clear"])

    # ======================================
    # Initialize Tokenizer and Model
    # ======================================

    tokenizer = tiktoken.get_encoding("gpt2")

    config = gpt_gen_text.GPT_CONFIG_124M

    # Previous model initialization:
    # model = gpt_gen_text.model
    # model.eval()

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
    # Add the training loop here next
    # ======================================

    torch.manual_seed(123)

    model = GPTModel(config)

    # Original training code preserved:
    #
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model.to(device)
    # optimizer = torch.optim.AdamW(
    #     model.parameters(),           #1
    #     lr=0.0004, weight_decay=0.1
    # )
    # num_epochs = 10
    # train_losses, val_losses, tokens_seen = train_model_simple(
    #     model, train_loader, val_loader, optimizer, device,
    #     num_epochs=num_epochs, eval_freq=5, eval_iter=5,
    #     start_context="Every effort moves you", tokenizer=tokenizer
    # )

    # ======================================
    # Active Training Code
    # ======================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    print("\nTraining device:", device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004,
        weight_decay=0.1
    )

    num_epochs = 10

    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=num_epochs,
        eval_freq=5,
        eval_iter=5,
        start_context=start_context,
        tokenizer=tokenizer
    )

    # ======================================
    # Plot Training and Validation Losses
    # ======================================

    # epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    # plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)

    # ======================================
    # Generate Text Using Trained Model
    # ======================================

    model.to("cpu")

    model.eval()

    # tokenizer = tiktoken.get_encoding("gpt2")

    with torch.no_grad():

        token_ids = generate_text_simple(
            model=model,
            idx=text_to_token_ids(
                "Every effort moves you",
                tokenizer
            ),
            max_new_tokens=25,
            context_size=config["context_length"]
        )

    print(
        "\nOutput text:\n",
        token_ids_to_text(token_ids, tokenizer)
    )

    # ======================================
    # Save Trained Model (Optional)
    # ======================================

    # torch.save(model.state_dict(), "model.pth")


if __name__ == "__main__":

    main()