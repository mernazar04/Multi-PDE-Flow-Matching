import os
import time
import random
import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.data import DataLoader
from expanded_dataset import ExpandedPDE_Dataset
from model_v02 import SpatioTemporalUNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1
LEARNING_RATE = 1e-4
MAX_HOURS = 10

CHECKPOINT_DIR = "checkpoints_v03"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

LAST_PATH = os.path.join(CHECKPOINT_DIR, "last_v03.pth")
BEST_PATH = os.path.join(CHECKPOINT_DIR, "best_v03.pth")
HISTORY_PATH = os.path.join(CHECKPOINT_DIR, "history_v03.npz")

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)



# DATA
print("Device:", DEVICE)

train_dataset = ExpandedPDE_Dataset("train")
val_dataset = ExpandedPDE_Dataset("val")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)



# MODEL
model = SpatioTemporalUNet().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Model parameters:", sum(p.numel() for p in model.parameters()))
#============================================================================================



# FIXED VALIDATION NOISE AND TIME
val_generator = torch.Generator(device="cpu")
val_generator.manual_seed(SEED + 1)

val_x0 = []
val_t = []

for x, c in val_loader:
    noise = torch.randn(
        x.shape,
        generator=val_generator,
        dtype=x.dtype
    )
    t = torch.rand(
        x.shape[0],
        generator=val_generator
    )
    val_x0.append(noise)
    val_t.append(t)

val_x0 = torch.cat(val_x0, dim=0)
val_t = torch.cat(val_t, dim=0)
#============================================================================================



# CFM LOSS
def calculate_loss(x1, c, x0=None, t=None):

    if x0 is None:
        x0 = torch.randn_like(x1)

    if t is None:
        t = torch.rand(x1.shape[0], device=x1.device)

    t_view = t.view(-1, 1, 1, 1)

    xt = (1 - t_view) * x0 + t_view * x1
    target = x1 - x0

    prediction = model(xt, t, c)

    loss = F.mse_loss(prediction, target)

    return loss
#============================================================================================



# VALIDATION
@torch.no_grad()
def validate():

    model.eval()

    total_loss = 0.0
    count = 0

    for i, (x, c) in enumerate(val_loader):

        x = x.to(DEVICE)
        c = c.to(DEVICE)

        x0 = val_x0[i:i+1].to(DEVICE)
        t = val_t[i:i+1].to(DEVICE)

        loss = calculate_loss(x, c, x0, t)

        total_loss += loss.item()
        count += 1

    model.train()

    return total_loss / count
#============================================================================================



# CHECKPOINT LOADING
history = {
    "train_loss": [],
    "val_loss": []
}

best_val_loss = float("inf")
global_step = 0
start_epoch = 0
elapsed_before = 0.0

if os.path.exists(LAST_PATH):

    print("\nFound previous checkpoint.")

    checkpoint = torch.load(
        LAST_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]
    elapsed_before = checkpoint["elapsed_seconds"]
    best_val_loss = checkpoint["best_val_loss"]

    history = checkpoint["history"]

    print("Resuming from epoch:", start_epoch + 1)
    print("Previous steps:", global_step)
#============================================================================================



# CHECKPOINT SAVING
def save_checkpoint():

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": completed_epochs,
        "global_step": global_step,
        "elapsed_seconds": elapsed_before + (time.time() - start_time),
        "best_val_loss": best_val_loss,
        "history": history
    }

    temp_path = LAST_PATH + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, LAST_PATH)
#============================================================================================



# TRAINING
print("\nStarting training v03")

start_time = time.time()
deadline = start_time + max(0, MAX_HOURS * 3600 - elapsed_before)

completed_epochs = start_epoch

stop_training = False

for epoch in range(7):

    model.train()

    epoch_loss = 0.0
    epoch_steps = 0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", unit="step")

    for x, c in progress_bar:

        if time.time() >= deadline:
            stop_training = True
            break

        x = x.to(DEVICE)
        c = c.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        loss = calculate_loss(x, c)

        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_steps += 1
        global_step += 1

        progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "avg": f"{epoch_loss / epoch_steps:.4f}", "step": global_step})
        
        if global_step % 100 == 0:
            save_checkpoint()

    if epoch_steps > 0:
        train_loss = epoch_loss / epoch_steps
    else:
        break

    if not stop_training and epoch_steps == len(train_loader):

        val_loss = validate()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        completed_epochs = epoch + 1

        print(
            f"\nEpoch {completed_epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                BEST_PATH
            )

            print("New best model saved.")

    else:
        print("Time limit reached during epoch.")
        stop_training = True

    save_checkpoint()

    np.savez(
        HISTORY_PATH,
        train_loss=np.array(history["train_loss"]),
        val_loss=np.array(history["val_loss"])
    )

    if stop_training or time.time() >= deadline:
        break
#============================================================================================



# FINISH
total_elapsed = elapsed_before + (time.time() - start_time)

print("\nTRAINING FINISHED")
print("Completed epochs:", completed_epochs)
print("Global steps:", global_step)
print("Best validation loss:", best_val_loss)
print("Best model:", BEST_PATH)
print("Last checkpoint:", LAST_PATH)