"""
HW3 - Task 1, visualization: what did the conv layers of the trained CNN learn?
Machine Learning & Neural Networks for Neuroscience, Bar-Ilan University.

What the script does, in order:
  1. Loads the CNN that task1_mlp_vs_cnn.py trained and saved (models/cnn.pt).
  2. Figure "filters": draws the learned filters of every conv layer side by
     side, the way the first-layer filters of AlexNet are usually shown.
  3. One figure per conv layer (the first N_LAYERS layers): for several filters
     of that layer shows the images that activate the filter the most:
       - a GENERATED image, built pixel by pixel to excite the filter, and
       - the REAL test images that excite it the most.
  4. Saves every figure as a PNG in the "figures" folder and opens them.

Run (after task1_mlp_vs_cnn.py has finished):  python task1_visualize_cnn.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.utils import make_grid

# Importing the training script also runs its data section, so the test images
# and the normalization values (mean, std) are ready here. Its training part
# does not run, because it sits under `if __name__ == "__main__"`.
from task1_mlp_vs_cnn import CNN, MODELS_DIR, device, load_model, mean, std, x_test

# =============================================================================
# 1. Settings - change these and rerun to see what happens
# =============================================================================
N_LAYERS = 3                    # how many conv layers get a "strongest images" figure (first, second, ...)
N_FILTERS = 8                   # how many filters of each layer are shown (the first ones of the layer)
N_REAL_IMAGES = 3               # real test images shown per filter (the strongest ones)
GRID = 8                        # the filters figure shows GRID x GRID small squares per layer
ASCENT_STEPS = 200              # update steps when generating an image
ASCENT_LEARNING_RATE = 0.05     # size of each update of the generated image

FIGURES_DIR = Path(__file__).parent / "figures"


# =============================================================================
# 2. Helpers
# =============================================================================
def layer_activations(model, x, layer):
    """Run images through the CNN and stop at conv layer number `layer`.

    layer: 0 for the first conv layer, 1 for the second, and so on.
    Returns the activation maps of that layer, shape (batch, filters, height,
    width), taken after BatchNorm and BEFORE ReLU. ReLU turns every negative
    value into 0, and a filter stuck at 0 gives no gradient to follow, so the
    image generation below needs the values from before it.
    """
    seen = 0
    for module in model.features:
        x = module(x)
        if isinstance(module, nn.BatchNorm2d):       # the end of "Conv -> BatchNorm"
            if seen == layer:
                return x
            seen += 1
    raise ValueError(f"the CNN has only {seen} conv layers")


def to_picture(x):
    """Turn a normalized image tensor (3, 32, 32) back into a displayable picture.

    Undoes the normalization of the training script (x * std + mean) and
    returns an array of shape (32, 32, 3) with values 0..1, as imshow expects.
    """
    x = x.cpu() * std[0] + mean[0]
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def stretch(x):
    """Stretch a generated image (3, 32, 32) to the full 0..1 range for display.

    A generated image has no natural brightness scale, so its darkest value is
    shown as 0 and its brightest as 1. Returns an array of shape (32, 32, 3).
    """
    x = x.cpu()
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return x.permute(1, 2, 0).numpy()


# =============================================================================
# 3. Figure 1: the filters of every conv layer
# =============================================================================
def filter_tiles(weights):
    """Turn filters into small pictures with values 0..1.

    weights: tensor (n, c, k, k) with c = 3 (drawn in color) or c = 1 (drawn
             in gray).
    Every filter is scaled by its own largest absolute weight, so that a
    weight of 0 becomes middle gray, positive weights become brighter and
    negative weights darker. Returns a tensor (n, 3, k, k).
    """
    largest = weights.abs().amax(dim=(1, 2, 3), keepdim=True)
    tiles = weights / (2 * largest + 1e-8) + 0.5
    return tiles.expand(-1, 3, -1, -1)               # gray tiles: repeat the one channel 3 times


def show_filters(model):
    """Draw the filters of all the conv layers side by side and save the figure.

    First layer: each filter is kernel x kernel pixels x 3 colors, exactly the
    shape of a tiny RGB image, so it is drawn in color (GRID x GRID filters).

    Deeper layers: each filter has one kernel x kernel slice per INPUT map
    (64, 128, ... of them), which cannot be drawn as one color image. They are
    drawn in gray instead: row r, column c is the slice of filter r that looks
    at input map c, for the first GRID filters and the first GRID input maps.
    """
    convs = [m for m in model.features if isinstance(m, nn.Conv2d)]
    fig, axes = plt.subplots(1, len(convs), figsize=(4 * len(convs), 4.6), squeeze=False)
    for number, (conv, ax) in enumerate(zip(convs, axes[0]), start=1):
        weights = conv.weight.detach().cpu()         # (filters, input maps, kernel, kernel)
        if number == 1:
            tiles = filter_tiles(weights[:GRID * GRID])
            title = f"Layer 1: first {len(tiles)} filters, in color"
        else:
            slices = weights[:GRID, :GRID]           # (GRID filters, GRID input maps, kernel, kernel)
            tiles = filter_tiles(slices.reshape(-1, 1, *slices.shape[2:]))
            title = f"Layer {number}: filters 1-{GRID} (rows)\nx input maps 1-{GRID} (columns)"
        # make_grid glues the tiles into one picture, GRID per row, with a
        # white line between them.
        grid = make_grid(tiles, nrow=GRID, padding=1, pad_value=1.0)
        # interpolation="nearest" keeps the pixels as sharp squares.
        ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Learned filters of the conv layers")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cnn_filters.png", dpi=200)


# =============================================================================
# 4. Figures 2..: the images that activate a filter the most
# =============================================================================
def generate_images(model, layer, filters):
    """Build, for each filter, an image that activates it as strongly as possible.

    This is "activation maximization": training in reverse. In training the
    image is fixed and the weights change to lower the loss. Here the weights
    are fixed and the PIXELS change to raise the activation of one filter.

    filters: list of filter numbers of conv layer `layer`.
    Returns a tensor (len(filters), 3, 32, 32) of normalized images.
    """
    n = len(filters)
    # Start from faint random noise. One image per filter; requires_grad makes
    # PyTorch compute d(activation)/d(pixel).
    images = (0.1 * torch.randn(n, 3, 32, 32, device=device)).requires_grad_()
    optimizer = torch.optim.Adam([images], lr=ASCENT_LEARNING_RATE)
    rows = torch.arange(n, device=device)
    for step in range(ASCENT_STEPS):
        maps = layer_activations(model, images, layer)
        # Image i is judged by filter filters[i] only: the mean of that
        # filter's activation map over all positions.
        score = maps[rows, filters].mean(dim=(1, 2)).sum()
        optimizer.zero_grad()
        (-score).backward()                          # minimizing -score = maximizing the score
        optimizer.step()
        # Keep the pixels in the range real normalized images have. Without a
        # limit the activation could grow forever just by making pixels huge.
        with torch.no_grad():
            images.clamp_(-2, 2)
    return images.detach()


def strongest_real_images(model, layer, filters):
    """Find, for each filter, the test images that activate it the most.

    Uses the same score as generate_images: the mean of the filter's
    activation map. Returns a tensor of image indices into x_test, shape
    (N_REAL_IMAGES, len(filters)); row 0 holds the strongest image of each filter.
    """
    scores = []
    with torch.no_grad():
        for start in range(0, len(x_test), 500):     # 500 images at a time to limit memory
            maps = layer_activations(model, x_test[start:start + 500].to(device), layer)
            scores.append(maps[:, filters].mean(dim=(2, 3)).cpu())
    scores = torch.cat(scores)                       # (test images, filters)
    return scores.topk(N_REAL_IMAGES, dim=0).indices


def show_strongest_images(model, layer):
    """Draw the generated and the real strongest images of one conv layer.

    One column per filter. Top row: the generated image. Rows below: the real
    test images, strongest first.
    """
    n_filters_in_layer = layer_activations(model, x_test[:1].to(device), layer).shape[1]
    filters = list(range(min(N_FILTERS, n_filters_in_layer)))
    generated = generate_images(model, layer, filters)
    real = strongest_real_images(model, layer, filters)

    n_rows = 1 + N_REAL_IMAGES
    fig, axes = plt.subplots(n_rows, len(filters), squeeze=False,
                             figsize=(1.5 * len(filters), 1.6 * n_rows + 0.6))
    for col, filter_number in enumerate(filters):
        axes[0, col].imshow(stretch(generated[col]), interpolation="nearest")
        axes[0, col].set_title(f"filter {filter_number + 1}", fontsize=9)
        for row in range(N_REAL_IMAGES):
            axes[row + 1, col].imshow(to_picture(x_test[real[row, col]]), interpolation="nearest")
    # Row labels on the left; hide the tick marks but keep the labels.
    labels = ["generated"] + [f"real #{i + 1}" for i in range(N_REAL_IMAGES)]
    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel(label, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Conv layer {layer + 1}: images that activate each filter the most")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"cnn_layer{layer + 1}_strongest_images.png", dpi=200)


# =============================================================================
# 5. Run
# =============================================================================
if __name__ == "__main__":
    if not (MODELS_DIR / "cnn.pt").exists():
        raise SystemExit("models/cnn.pt was not found. Run task1_mlp_vs_cnn.py first: "
                         "it trains the CNN and saves it there.")
    cnn = load_model(CNN, "cnn.pt")
    # The weights stay fixed here, so tell PyTorch not to compute gradients for
    # them. Gradients are needed only for the pixels of the generated images.
    for weight in cnn.parameters():
        weight.requires_grad_(False)

    FIGURES_DIR.mkdir(exist_ok=True)
    show_filters(cnn)
    n_conv_layers = sum(isinstance(m, nn.Conv2d) for m in cnn.features)
    for layer in range(min(N_LAYERS, n_conv_layers)):
        show_strongest_images(cnn, layer)
    print("Saved the figures to", FIGURES_DIR)
    plt.show()                                       # open the figures in windows
