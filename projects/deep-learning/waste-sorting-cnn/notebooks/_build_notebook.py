"""Build waste_sorting_cnn.ipynb.

The functions in the notebook are copied out of src/, so the notebook and the
project can never disagree. Change src/, then run this file again.

    python notebooks/_build_notebook.py
"""
import ast
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "waste_sorting_cnn.ipynb"
MODULE = "https://aimlcompanion.ai/module"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n").replace("MODULE/", MODULE + "/")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def take(file, *names):
    """The source of functions, classes or settings, exactly as written in src/."""
    text = (SRC / file).read_text(encoding="utf-8")
    lines = text.splitlines()
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            found[node.name] = (start, node.end_lineno)
        elif isinstance(node, ast.Assign):
            target = node.targets[0]
            names_here = target.elts if isinstance(target, ast.Tuple) else [target]
            start = node.lineno
            while start > 1 and lines[start - 2].startswith("#"):
                start -= 1                          # keep the comment above it
            for name in names_here:
                found[name.id] = (start, node.end_lineno)
    parts = []
    for name in names:
        start, end = found[name]
        parts.append("\n".join(lines[start - 1:end]))
    return "\n\n\n".join(parts)


# ---------------------------------------------------------------------------
md("""
# Sort waste from photos with a CNN

You will train a convolutional neural network (CNN) that looks at a photo of one piece
of waste and names its class, one of **cardboard, glass, metal, paper, plastic, trash**.

You need basic Python. Everything else is explained at the step where the code uses it.
The article that goes with this notebook is on
[AI-ML Companion](MODULE/deepLearning/wasteSortingCnn).

![Data, training, test and inference](https://raw.githubusercontent.com/genieincodebottle/aiml-companion/main/projects/deep-learning/waste-sorting-cnn/docs/architecture.png)

The drawing shows the whole project. You build the model in its parts 1 to 3, and part 4, called
**inference**, uses the finished model on a new photo. The commands in it are for the laptop version. Here
you run cells, and the notebook is split into the smaller parts below.

A notebook is made of cells with text and cells with code. Click this text and press **Shift** and
**Enter**. That runs a cell and moves to the next. Run them all in order, because later cells need the
earlier ones. If a cell says that a name is not defined, run the cells above it first.

| Part | What you do |
|---|---|
| 1 | Set up, and check that the GPU is used |
| 2 | Download the photos and look at them |
| 3 | Split them into training, validation and test photos |
| 4 | Turn a photo into numbers for the model |
| 5 | Write a convolution by hand |
| 6 | Build the CNN |
| 7 | Take one training step and watch the loss fall |
| 8 | Train the plain model |
| 9 | Read the curves and find the problem |
| 10 | Train again on photos that change every time |
| 11 | Measure the model on the test photos |
| 12 | Classify your own photo |
| 13 | Change something and measure again |

## Where to run it

The same notebook runs in three places. Only the setup below is different.

**Google Colab.** Open **Runtime**, **Change runtime type**, pick **T4 GPU**, save. Then
**Runtime**, **Run all**. The photos download by themselves. If Colab has no free GPU, go on without one.
The CPU works too, only slower. Keep the browser tab open while a cell runs. Colab deletes its files when
the session ends, so download anything you want to keep.

**Kaggle.** In the panel on the right, open **Session options** and set **Accelerator** to
**GPU T4 x2**. Then either switch **Internet** on, which needs a phone-verified account, or
click **Add Input**, search for **trashnet** and add **feyzazkefe/trashnet**. Then **Run All**.
The notebook uses one of the two GPUs.

**Your laptop.** Follow the README of the project, then start `jupyter lab`. A GPU is optional.
Without one, training takes about half an hour.
""")

md("""
## 1. Set up

The first cell finds out where the notebook runs and picks a folder for the photos.
""")
code("""
import copy, hashlib, platform, random, shutil, ssl, sys, time, urllib.request, zipfile
from collections import defaultdict
from http.client import HTTPException
from pathlib import Path

import certifi
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

if Path("/kaggle/working").exists():
    PLACE, DATA_DIR = "Kaggle", Path("/kaggle/working/data")
elif "google.colab" in sys.modules:
    PLACE, DATA_DIR = "Colab", Path("/content/data")
else:
    PLACE, DATA_DIR = "laptop", Path("data")
    if Path("../src/data.py").exists():      # started inside the project folder
        DATA_DIR = Path("../data")
print("running on", PLACE)
""")
code(take("settings.py", "CLASSES", "PHOTO_TYPES", "IMAGE_SIZE", "BATCH_SIZE", "LEARNING_RATE", "PLAIN_EPOCHS",
          "AUGMENTED_EPOCHS", "SEED"))
md("""
A **GPU** does many multiplications at the same time, and a CNN is mostly multiplications.
PyTorch only uses the GPU when you move the model and the photos to it, so we ask for the
device once and use that answer everywhere.
""")
code(take("device.py", "pick_device", "describe_device") + """


device = pick_device()
describe_device(device)
if device.type == "cpu":
    print("\\nNo GPU found. That works too. Training both models takes about half an hour.")
""")
md("""
**Check the last lines.** With a GPU they say `Device  cuda`, the name of the GPU, and a sum
calculated on `cuda:0`. If you switched the GPU on and still see `cpu`, the switch has not
taken effect. Save the accelerator setting again, which restarts the session, and run from the top.
""")

md("""
## 2. Get the photos

The dataset is [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang,
free to use under the MIT licence. It has 2,527 photos of single pieces of waste on a white
background, each 512 pixels wide and 384 high.
""")
code(take("data.py", "DATASET_URL", "DATASET_SHA256", "DATASET_CLASSES",
          "find_photo_folder", "get_photo_folder") + """


folder = get_photo_folder()
for name in CLASSES:
    print(f"{name:<12}{len(list((folder / name).glob('*.jpg'))):>5} photos")
""")
md("""
The classes are not the same size. There are 594 photos of paper and only 137 of trash, and
that will show up in the results for trash.

### A photo is a grid of numbers

Every pixel has three **channels**, one number each for red, green and blue, from 0 (none) to
255 (full). A grayscale photo would have one channel. Colour helps here, because cardboard is brown.
""")
code("""
example = folder / "metal" / "metal28.jpg"
with Image.open(example) as file:
    pixels = np.array(file)

print("shape           ", pixels.shape, " height, width, channels")
print("numbers in total", f"{pixels.size:,}")
print("smallest, largest", pixels.min(), pixels.max())
print("top left pixel  ", pixels[0, 0], " red, green, blue")
plt.figure(figsize=(4, 3))
plt.imshow(pixels)
plt.axis("off");
""")

md("""
## 3. Clean and split

Three photos in this dataset are stored under two different labels, for example the same file as
glass and as metal. Nobody can learn from a photo with two right answers, so `list_photos` drops
all six files. It finds them by comparing file contents.

Then the photos are split into three groups.

- **Training** photos, 70%. The model learns from these.
- **Validation** photos, 15%. We compare models and settings on these.
- **Test** photos, 15%. We use them once, at the end.

The model can memorise its training photos, so a score on them says little about new ones. We
also make decisions by looking at the validation score, so that score ends up a little too
good. The test photos stay untouched to give an honest number.
""")
code(take("data.py", "list_photos", "split_photos") + """


photos = list_photos(folder)
splits = split_photos(photos)
print(len(photos), "photos after cleaning")
for part, group in splits.items():
    print(f"{part:<6}{len(group):>5}")
""")

md("""
## 4. From a photo to model input

The model needs every photo at the same size. `open_photo` shrinks the short side to 128 pixels
and cuts out the middle square, so nothing is stretched. At 128 x 128 a photo is 49,152 numbers
instead of 589,824, which makes training much faster.

PyTorch keeps the channels first, so the shape is 3 x 128 x 128. An array of numbers like this
is called a **tensor**.

**Normalization** then moves the values from 0..255 to -1..1. Training starts more smoothly when the
inputs are small and centred on zero.
""")
code(take("data.py", "open_photo", "to_model_input") + """


raw = open_photo(example)
ready = to_model_input(raw)
print("raw  ", tuple(raw.shape), raw.dtype, raw.min().item(), "to", raw.max().item())
print("ready", tuple(ready.shape), ready.dtype, round(ready.min().item(), 2), "to", round(ready.max().item(), 2))
""")
md("Here are a few training photos the way the model sees them, 128 x 128.")
code(take("plots.py", "INK", "for_display", "plot_samples") + """


plot_samples(splits["train"]);
""")
md("""
Look at the paper and plastic rows. Some paper photos show plastic wrappers, and some objects
would be hard for you too. Some answers that count as mistakes later may be wrong labels.

### Augmentation

`augment` makes a slightly different version of a photo each time it is called. It can flip it,
zoom in, or change the brightness. The label stays true, because a flipped bottle is still
a bottle. We leave it off for the first training run and switch it on for the second.

`WastePhotos` holds the resized photos in memory. The `DataLoader` hands them to the model in
**batches** of 32.
""")
code(take("data.py", "augment", "WastePhotos", "make_loaders") + """


plain_loaders = make_loaders(splits, augment_training=False)
images, labels = next(iter(plain_loaders["train"]))
print("images", tuple(images.shape), " batch, channels, height, width")
print("labels", labels[:8].tolist(), "...")
""")

md("""
## 5. What a convolution does

A dense layer on a photo would connect every pixel to every neuron. 128 neurons on 49,152 numbers
need 6.3 million weights, and a bottle in the left corner would have to be learned separately from
a bottle in the right corner.

A **convolution** uses a small grid of weights called a **kernel** or **filter**, 3 x 3 here. It
slides over the photo. At each position it multiplies the nine pixels under it by the nine weights
and adds them up. The sums form a new picture, the **feature map**.

Here it is in Python with NumPy. **Stride** is how many pixels the kernel moves each time. **Padding** is a
border of zeros around the photo, so the kernel can also sit on the edge pixels.
""")
code(take("convolution.py", "VERTICAL_EDGES", "HORIZONTAL_EDGES", "convolve", "relu", "max_pool") + """


tiny = np.array([[0, 0, 9, 9],
                 [0, 0, 9, 9],
                 [0, 0, 9, 9],
                 [0, 0, 9, 9]], dtype=np.float32)
print("dark on the left, bright on the right\\n", tiny)
print("\\nno padding, 4 x 4 becomes 2 x 2\\n", convolve(tiny, VERTICAL_EDGES))
print("\\npadding 1, 4 x 4 stays 4 x 4\\n", convolve(tiny, VERTICAL_EDGES, padding=1))
print("\\npadding 1 and stride 2, half the size\\n", convolve(tiny, VERTICAL_EDGES, stride=2, padding=1))
""")
md("""
Without padding every position of the kernel covers the edge between 0 and 9, so every answer is 36.
With padding, the first column is 0, because nothing changes there. The last column is negative. The
zeros outside the photo look like an edge from bright to dark.

Now the same kernel on a photo. **ReLU** turns negative numbers into 0 and keeps the rest. **Max
pooling** keeps the largest number in every 2 x 2 square, which halves the height and the width.
""")
code(take("plots.py", "plot_convolution") + """


plot_convolution(example);
""")
md("""
The can is round, and each kernel finds a different part of its rim. The first one reacts to the left
and right sides, the second one to the top and bottom. We chose these nine numbers by hand. In a CNN they start random, and training finds useful ones.

PyTorch does exactly the same sum, only much faster.
""")
code("""
small = raw.float().mean(dim=0).numpy() / 255
by_hand = convolve(small, VERTICAL_EDGES, padding=1)
by_torch = nn.functional.conv2d(torch.tensor(small)[None, None],
                                torch.tensor(VERTICAL_EDGES)[None, None], padding=1)[0, 0].numpy()
print("largest difference", f"{np.abs(by_hand - by_torch).max():.6f}")
""")

md("""
## 6. Build the CNN

The model has two parts.

**Four convolution blocks** find features. Each block is a convolution, a ReLU and a max pool.
The first block has 16 kernels and gives 16 feature maps, and later blocks have more.
After each pool a 3 x 3 kernel covers twice as much of the original photo, so later blocks can react
to larger parts such as a rim or a printed label.

**Two dense layers** decide. `Flatten` puts the last 128 maps of 8 x 8 into one row of 8,192
numbers. The dense layers turn that row into six scores, one per class. The highest score is the answer.

Without a ReLU between them, two layers in a row could be replaced by one, and the extra depth would
add nothing. `Dropout` sets a random share of the numbers to 0 during training, another way to make memorising
harder. It does nothing while its value is 0, and we leave it there. Part 13 has an experiment with it.
""")
code(take("model.py", "WasteCNN", "count_weights", "print_shapes") + """


print_shapes(WasteCNN())
""")
md("""
Follow the **output shape** column. The picture gets smaller, from 128 to 8, and the number of maps
grows, from 3 to 128.

The first convolution has 448 weights. One kernel needs 3 x 3 weights for each of the 3 colour
channels plus one extra number called the bias, so 28, and there are 16 kernels. The first dense
layer has more than a million, about nine tenths of the whole model.
""")

md("""
## 7. One training step

Training repeats five lines. Here they are once, on one batch.

1. **Forward pass.** The photos go through the layers and come out as scores.
2. **Loss.** Cross-entropy turns the scores into probabilities and gives one number, large when
   the true class got a low probability.
3. **Clear** the gradients of the step before.
4. **Backpropagation.** PyTorch works backwards through the layers and calculates, for every weight,
   how the loss would change if that weight grew a little. That is its **gradient**.
5. **Optimizer step.** Adam moves every weight a small step in the direction that lowers the loss. The
   **learning rate**, 0.001 here, sets the size of the step.
""")
code("""
torch.manual_seed(SEED)
model = WasteCNN().to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
images, labels = images.to(device), labels.to(device)

for step in range(1, 11):
    scores = model(images)                  # 1. forward pass
    loss = loss_function(scores, labels)    # 2. loss
    optimizer.zero_grad()                   # 3. clear the old gradients
    loss.backward()                         # 4. backpropagation
    optimizer.step()                        # 5. move the weights
    print(f"step {step:2d}  loss {loss.item():.3f}")

print("\\nscores       ", tuple(scores.shape), " 32 photos, 6 scores each")
print("one gradient ", tuple(model.features[0].weight.grad.shape), " same shape as the weights")
""")
md("""
The first loss is close to 1.79. That is the loss of a model that gives each of the six classes the
same probability, `-ln(1/6)`. If yours starts far away from it, something is wrong with the
input or the labels. After a few steps on the same 32 photos the loss falls.
""")

md("""
## 8. Train the plain model

One **epoch** is one pass over all training photos, 56 batches here. After every epoch we measure
the model on the validation photos without changing any weights.

`fit` remembers the weights from the epoch with the best validation accuracy and puts them back at the end.
""")
code(take("train.py", "train_one_epoch", "measure", "fit"))
code("""
torch.manual_seed(SEED)
plain_model = WasteCNN()
plain_history = fit(plain_model, plain_loaders, device, epochs=PLAIN_EPOCHS)
""")

md("## 9. Read the curves")
code(take("plots.py", "plot_curves") + """


plot_curves({"plain": plain_history});
""")
md("""
Compare the two lines in each picture. The blue line is the training photos and the orange line the
validation photos.

At first both get better. Then the training accuracy keeps climbing towards 100% while the
validation accuracy stops, and the validation loss turns around and **rises**. The model is now
memorising the training photos. This is **overfitting**.

| What you see | What it usually is | What to try |
|---|---|---|
| Training good, validation much worse | Overfitting | Augmentation, dropout, more photos |
| Both bad and flat | Underfitting | More epochs, more filters, a higher learning rate |
| Loss jumps up and down or becomes `nan` | Learning rate too high | Divide it by 10 |
| Loss stays near 1.79 | Nothing is learned | Check the labels and the normalization |
""")

md("""
## 10. Fix the overfitting

**Augmentation** changes the training photos a little every epoch, so the model almost never
sees exactly the same photo twice and cannot memorise it so easily. It also makes learning harder, so this run gets 100
epochs instead of 30.
""")
code(take("plots.py", "plot_augmentations") + """


plot_augmentations(example);
""")
code("""
augmented_loaders = make_loaders(splits, augment_training=True)
torch.manual_seed(SEED)
augmented_model = WasteCNN()
augmented_history = fit(augmented_model, augmented_loaders, device, epochs=AUGMENTED_EPOCHS)
plot_curves({"plain": plain_history, "augmented": augmented_history});
""")
code("""
for name, history in [("plain", plain_history), ("augmented", augmented_history)]:
    best = max(history, key=lambda line: line["val_accuracy"])
    print(f"{name:<10} best validation accuracy {best['val_accuracy']:.1%} in epoch {best['epoch']}, "
          f"training accuracy then {best['train_accuracy']:.1%}")
""")

md("""
## 11. Test once

We picked the augmented model by its validation score, so now it meets the test photos for the
first time.

Accuracy is the share of right answers. It hides which classes go wrong, so we also look at

- **recall**, how many of the glass photos did the model find,
- **precision**, when the model says glass, how often is it right,
- the **confusion matrix**, with one row per true class and one column per answer.
""")
code(take("evaluate.py", "predict_all", "confusion_matrix", "class_report", "print_report") + """


truth, predicted, confidence = predict_all(augmented_model, augmented_loaders["test"], device)
matrix = confusion_matrix(truth, predicted)
print_report(matrix)
""")
code(take("plots.py", "plot_confusion_matrix") + """


plot_confusion_matrix(matrix);
""")
md("""
Right answers sit on the diagonal. Read along a row to see what a class gets mistaken for.

There are only 21 trash photos in the test set, so one photo changes the recall for trash by almost 5
points. Don't read much into small differences there.

Now the wrong answers the model was most sure about.
""")
code(take("plots.py", "plot_mistakes") + """


plot_mistakes(splits["test"], truth, predicted, confidence);
""")
md("""
### What the filters react to

These are feature maps from the trained model for one photo. The first layer keeps the outline of
the object and reacts to edges and colours. The fourth layer is 16 x 16 and only marks a few regions.
""")
code(take("plots.py", "plot_feature_maps") + """


plot_feature_maps(augmented_model, example, device);
""")

md("""
## 12. Classify your own photo

This is inference. The model is finished, so its weights stay as they are.

Put one object on a plain, light background and take a photo from above, like the training photos.
Use a JPEG or PNG file. iPhones save HEIC files, so export those as JPEG first.

- **Colab.** Click the folder icon on the left, then upload the photo. Its path is `/content/name.jpg`.
- **Kaggle.** Click **Add Input**, then **Upload**, and add the photo. Kaggle asks for a name for it. Then
  copy its path from the panel.
- **Laptop.** Use the path of the file.

Write the path in quotes after `MY_PHOTO`, for example `"/content/name.jpg"`. While it is `None` the cell uses a test photo.
""")
code(take("predict.py", "classify") + """


MY_PHOTO = None        # for example "/content/bottle.jpg"

photo_path = MY_PHOTO or splits["test"][0][0]
for name, probability in classify(augmented_model, photo_path, device):
    print(f"{name:<12}{probability:>7.1%}")
plt.figure(figsize=(3, 3))
plt.imshow(for_display(open_photo(photo_path)))
plt.axis("off");
""")
md("""
The model always picks one of its six classes. Show it a cat and it still answers with a kind of waste,
sometimes with a high percentage. A photo with a dark or busy background is also unlike
anything it was trained on, so expect worse answers there.

Save the weights if you want to use the model later.
""")
code("""
torch.save(augmented_model.state_dict(), "waste_cnn.pt")
again = WasteCNN().to(device).eval()
again.load_state_dict(torch.load("waste_cnn.pt", map_location=device, weights_only=True))
print("same answer after loading:", classify(again, photo_path, device)[0][0])
""")

md("""
## 13. Things to try

Change one thing at a time and compare the **validation** accuracy.

The settings are in part 1, `to_model_input` is in part 4 and the model is in part 6. After a change,
choose Run all.

1. Set `LEARNING_RATE` to 0.01, then to 0.0001. What happens to the curves? With `PLAIN_EPOCHS = 10`
   it goes faster, and you only need parts 1 to 9.
2. Set `IMAGE_SIZE` to 64. The first dense layer needs a new input size. The error message tells you which.
3. Remove one convolution block, or add a fifth with 256 kernels. The first dense layer then needs
   a new input size, 64 x 16 x 16 or 256 x 4 x 4.
4. Train `WasteCNN(dropout=0.3)`, once with `plain_loaders` and once with `augmented_loaders`.
   Does dropout help, and does it still help on top of augmentation?
5. Turn the photos grey with `v2.Grayscale(num_output_channels=3)` as the first step of
   `to_model_input`. How much does colour matter?
6. Start from a network that was already trained on a million photos. That is
   [transfer learning](MODULE/deepLearning/dlTransferLearning).
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec = {
    "display_name": "Python 3", "language": "python", "name": "python3"}
notebook.metadata.accelerator = "GPU"               # Colab preselects a GPU
notebook.metadata.colab = {"gpuType": "T4", "provenance": []}
for number, cell in enumerate(notebook.cells):
    cell.id = f"cell-{number:02d}"                  # stable ids keep the diff small
nbf.validate(notebook)
nbf.write(notebook, OUT)
print(f"wrote {OUT.name}, {len(cells)} cells")
