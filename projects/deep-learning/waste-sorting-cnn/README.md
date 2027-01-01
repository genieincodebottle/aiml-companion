# Waste Sorting CNN

> **Learn how to build this project step by step on [AI-ML Companion](https://aimlcompanion.ai/module/deepLearning/wasteSortingCnn).** The article explains every concept next to the code that uses it.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Tests](https://img.shields.io/badge/tests-37%20passing-brightgreen)

In this project, you train a model that looks at a photo of one piece of waste and tells you what it is.
It chooses from six classes, which are cardboard, glass, metal, paper, plastic and trash.

The model is a convolutional neural network, or CNN for short. That's a kind of model that finds patterns in images.
You build it in PyTorch and train it from scratch.

You need basic Python, including a little about classes. You don't need to know any deep learning, and you
don't need a GPU.

![Photos from the dataset](example_run/samples.png)

## Project overview

![Data, training, test and inference](docs/architecture.png)

1. **Data:** Organise the photos into three groups.
2. **Training:** The model makes predictions, checks them against the correct answers and adjusts itself. Then you save it.
3. **Testing:** Check how well it works on photos it hasn't seen before.
4. **Inference:** Give the trained model a new photo and get its prediction.

You do the first three once. You repeat inference whenever you want to classify another photo.

## What you get at the end

You train two models and compare them. Both are the same CNN, but they learn from the photos in different ways.

- **Plain model:** It sees the same training photos every time. It learns them almost perfectly but does much
  worse on new photos. This is called overfitting.
- **Augmented model:** It sees every training photo a little changed each time, for example flipped or zoomed in.
  This is called augmentation, and it helps with new photos.

These are our results from a Kaggle T4 GPU.

| | Plain | Augmented |
|---|---|---|
| Passes over the training photos, called epochs | 30 | 100 |
| Accuracy on the training photos, last epoch | 100.0% | 92.2% |
| Accuracy on the validation photos, best epoch | 65.3% | 78.8% |
| Accuracy on the test photos | not scored | **81.4%** |

You also get a command that classifies your own photos.

## Choose where to run it

Everything works in all three places, and the code is the same. Pick one and follow only its section.

| Where | What you need | Time to train both models |
|---|---|---|
| [Google Colab](#run-it-on-google-colab) | A browser and a Google account | Not timed, it offers the same T4 GPU as Kaggle |
| [Kaggle](#run-it-on-kaggle) | A browser and a Kaggle account | About 10 minutes for the whole notebook, on a T4 GPU |
| [Your laptop](#run-it-on-your-laptop) | Python 3.11 or newer | About half an hour on a four-core CPU |

Colab and Kaggle are free websites. You open the project there as a notebook, a page with text and code that you
run piece by piece. The code runs on their computers, so you don't install anything on yours.

If you're unsure, use Google Colab.

---

## Run it on Google Colab

1. **Open the notebook.** Click this button.

   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/genieincodebottle/aiml-companion/blob/main/projects/deep-learning/waste-sorting-cnn/notebooks/waste_sorting_cnn.ipynb)

2. **Switch the GPU on.** Choose **Runtime**, then **Change runtime type**, then **T4 GPU**, then **Save**.
   Sometimes Colab has no free GPU. Go on without one then. Everything still works, only slower.
3. **Run the first cell.** Click the text at the top and press Shift and Enter. This runs one cell and moves to
   the next. Colab warns you that the notebook comes from GitHub. Choose **Run anyway**.
4. **Check the GPU.** Look at the output of the device cell in part 1. `Device  cuda` means that the GPU is on.
5. **Run the rest.** Go on cell by cell, or choose **Runtime**, then **Run all**. The photos download by
   themselves, 43 MB.

Keep the browser tab open while a cell runs. Colab deletes its files when the session ends. To keep your trained
model, download `waste_cnn.pt` from the file panel on the left.

## Run it on Kaggle

1. **Open the notebook.** [Import it into Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/genieincodebottle/aiml-companion/blob/main/projects/deep-learning/waste-sorting-cnn/notebooks/waste_sorting_cnn.ipynb).
2. **Switch the GPU on.** In the panel on the right, open **Session options** and set **Accelerator** to
   **GPU T4 x2**. Kaggle asks for a verified phone number first. If you don't want to give one, skip this step and
   train on the CPU.
3. **Add the photos.** Click **Add Input**, search for `trashnet` and add **feyzazkefe/trashnet**. You can also
   switch **Internet** on instead, and the notebook downloads them.
4. **Run it.** Click **Run All**.
5. **Check the GPU.** Look at the output of the device cell in part 1. `Device  cuda` means that the GPU is on.

---

## Run it on your laptop

This works on Windows, on Linux and on a Mac with an Apple chip. PyTorch has no package for a
Mac with an Intel chip, or for the ARM version of Python on Windows. Use Colab there.

You do the setup once. It has five parts, and all of them happen in the terminal, a window where you type commands.

- **Windows:** Open the Start menu, type PowerShell and press Enter.
- **Mac:** Press Command and Space, type Terminal and press Enter.

Copy one command at a time, press Enter and wait until it has finished.

### Setup 1. Check your Python

| Windows | Mac and Linux |
|---|---|
| `python --version` | `python3 --version` |

You need 3.11 or newer. If you have it, go to setup 2.

If your version is older, or the Microsoft Store opens, install Python from
[python.org](https://www.python.org/downloads/). On Windows, run the file you downloaded and accept what it offers.
If you see a box that adds python.exe to PATH, tick it. Then open a new terminal and check again.

### Setup 2. Get the code

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/deep-learning/waste-sorting-cnn
```

The second command takes you into the project folder. All later commands have to run there.

<details>
<summary><b>If the terminal can't find git, download a ZIP file instead</b></summary>

1. On the [repository page](https://github.com/genieincodebottle/aiml-companion), choose **Code**, then **Download ZIP**.
2. Unpack the file. On Windows, right-click it and choose **Extract All**.
3. Open the unpacked folder, then `projects`, then `deep-learning`.
4. Move the folder `waste-sorting-cnn` to your user folder, for example `C:\Users\you`. If it stays in Downloads,
   the file paths can get too long for Windows, and the installation fails.
5. In the terminal, type `cd` and a space, drag the folder into the window and press Enter.

</details>

### Setup 3. Create an environment

A virtual environment keeps the packages of this project apart from everything else on your laptop.

On Windows

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned -Force
.venv\Scripts\activate
```

PowerShell blocks scripts by default. The second command allows them, but only in this terminal window.

On Mac and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

It worked if the line in the terminal now starts with `(.venv)`.

**When you come back later,** open a terminal, go to the project folder and run these commands again, without the
first one.

### Setup 4. Install the packages

```bash
pip install -r requirements.txt
```

It worked if you see `Successfully installed` near the end. On our Windows laptop, this took 5 minutes and 1 GB of
disk space. On Linux, the download is several GB, because it includes the parts for NVIDIA GPUs.

<details>
<summary><b>Only if you have Windows and an NVIDIA GPU, and want to train on it</b></summary>

On Windows, the command above installs a PyTorch that only uses the CPU. That's enough for this project. To train on
the GPU, replace it with the version that fits your graphics driver. The download is about 3 GB.

First, check that the driver works. This command must print a table with the name of your GPU.

```powershell
nvidia-smi
```

If the terminal can't find it, install the driver from [nvidia.com/drivers](https://www.nvidia.com/drivers) and
try again. Then run these commands.

```powershell
pip uninstall -y torch torchvision
pip install -U uv
uv pip install --torch-backend=auto -r requirements.txt
```

You don't need to install CUDA yourself. The PyTorch package brings the parts it uses.

</details>

### Setup 5. Check that everything works

```bash
python run.py check
```

A few lines appear. You only need the one that starts with `Device`.

| Device | What it is | Training |
|---|---|---|
| `cpu` | The normal processor that every computer has | Slower, but everything works |
| `cuda` | A graphics card from NVIDIA | Faster |
| `mps` | The graphics part of an Apple chip in a Mac | Faster |

Whichever one you see, you're ready. We ran the project with `cuda` and `cpu`, but we had no Mac to test it on.

## The eight steps on your laptop

Run these commands in order. Each one ends by showing you the next.

| Step | Command | What it does | Time on a laptop CPU |
|---|---|---|---|
| 1 | `python run.py check` | Shows what will do the calculations | seconds |
| 2 | `python run.py data` | Downloads the photos and splits them into three groups | about 1 minute |
| 3 | `python run.py filters` | Finds the edges in one photo | seconds |
| 4 | `python run.py shapes` | Shows how the size changes from layer to layer | seconds |
| 5 | `python run.py train plain` | Trains the plain model | 6 to 8 minutes |
| 6 | `python run.py train augmented` | Trains the augmented model | 18 to 25 minutes |
| 7 | `python run.py evaluate` | Scores the augmented model on the test photos | about 20 seconds |
| 8 | `python run.py predict my.jpg` | Classifies your own photo | seconds |

- **Before steps 5 and 6:** Plug the laptop in and keep it awake. The model is only saved at the end. Ctrl and C stops
  a command.
- **For step 8:** Copy a photo into the project folder and use its name instead of `my.jpg`. If you have no photo, use
  `data/dataset-resized/glass/glass1.jpg`.
- **Where your results are:** Pictures, scores and the trained models are in the folder `artifacts`. To open the project
  folder, type `explorer .` on Windows or `open .` on a Mac.

If you want a quick test first, run `python run.py all --epochs 2`. It does steps 1 to 7 with only two epochs, so the
accuracy will be low.

To use the notebook on your laptop instead of these commands, run `jupyter lab notebooks/waste_sorting_cnn.ipynb`.

## What you should see

Your numbers in steps 5 to 7 can differ from ours by a few points. That's normal, because training doesn't end the same way on
every machine. On the test photos, a second GPU run gave us 79.8%, and a laptop CPU gave us 82.2%.

| Step | What to look for |
|---|---|
| 2 | 1,762 training, 378 validation and 381 test photos |
| 4 | 1,146,918 weights in the last line |
| 5 | Training accuracy goes up to 100%, validation accuracy stops at about 65% |
| 6 | The best validation accuracy is close to 79% |
| 7 | An accuracy of about 80%, a table for the classes and the most common mistakes |

These are the learning curves from our run. In the plain model, the two lines move apart, and that's the overfitting.

![Learning curves](example_run/curves.png)

The confusion matrix shows which classes the model mixes up. Each row is the true class, and each column is the
model's answer. All our pictures are in `example_run`.

![Confusion matrix](example_run/confusion_matrix.png)

## When something goes wrong

Look for your message in the first column.

### During the setup

| What you see | Why | What to do |
|---|---|---|
| `running scripts is disabled` | PowerShell blocks the activate script | Run `Set-ExecutionPolicy -Scope Process RemoteSigned -Force`, then activate again |
| `ensurepip is not available` | Python on Ubuntu or Debian comes without `venv` | Run `sudo apt install python3-venv`, then create the environment again |
| `No matching distribution found for torch` | PyTorch has no package for your Python. It's too old, a 32-bit version, on an Intel Mac or an ARM version on Windows | Install the 64-bit Python from python.org, or use Colab |
| `No such file or directory` during `pip install` on Windows | The path of the project folder is too long | Delete `.venv`, move `waste-sorting-cnn` to your user folder and create the environment again |

### When you run a step

| What you see | Why | What to do |
|---|---|---|
| `No module named` and a name | The virtual environment isn't active | Activate it as in setup 3. If the message comes back, repeat setup 4 |
| `can't open file` and `run.py` | The terminal is in another folder | Use `cd` to go to the folder `waste-sorting-cnn` |
| `The download failed` | No connection, or a company network blocks it | The message tells you which file to download and where to put it |
| `There is no trained model yet` | Step 6 hasn't finished | Run `python run.py train augmented` |

### With your own photo

| What you see | Why | What to do |
|---|---|---|
| `There is no file called my.jpg` | The name is different. Windows hides the end of file names, so it may be `my.jpg.jpg` | Copy the name from the list in the message |
| `damaged or not an image this program can read` | iPhones save photos as HEIC | Export the photo as JPEG |

### With the GPU

| What you see | Why | What to do |
|---|---|---|
| `Device  cpu` although you have an NVIDIA GPU | The CPU version of PyTorch is installed | Follow the part for NVIDIA GPUs in setup 4 |
| `CUDA out of memory` | Another program uses the GPU memory, or the GPU has little of it | Close the other program, or set `BATCH_SIZE = 16` in `src/settings.py` |
| `The GPU can't be used` | The GPU is too old for this PyTorch | You don't have to do anything, the CPU takes over. For more speed, use Colab or an [older PyTorch](https://pytorch.org/get-started/previous-versions/) |

### After you changed the code

| What you see | Why | What to do |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied` | The first dense layer gets a different number of inputs now | Run `python run.py shapes` to see how many come out of `Flatten`, then fix the first `nn.Linear` in `src/model.py` |
| `The saved model doesn't fit the code any more` | You changed the image size, the blocks or the classes after training | Run `python run.py train augmented` again |
| The loss is `nan` or jumps around | The learning rate is too high | Divide `LEARNING_RATE` by 10 |
| The loss stays near 1.79 | The model is still guessing | Check that you didn't change the labels or the normalization |

## Try your own changes

Most settings are in `src/settings.py`. Change one thing at a time, train again and compare the validation accuracy.

- **Your own photos:** Make one folder per class inside `data/my-photos`, with at least 100 JPEG or PNG photos each. In
  `src/settings.py`, set `CLASSES` to the folder names in alphabetical order and `DEMO_PHOTO` to one of the photos.
- **Dropout:** This is another fix for overfitting. Run `python run.py train dropout`, or `python run.py train both` to use
  it together with augmentation.
- **Another random start:** Add `--seed 1` to a training command.

We trained four models three times each, for 100 epochs. This is the average of the best validation accuracy.

| Plain | Dropout | Augmentation | Both |
|---|---|---|---|
| 69.0% | 73.4% | 79.0% | 78.8% |

## Know where the model fails

- **Clean backgrounds only:** Every training photo shows one object on a light background. Expect worse results on a full bin.
- **Always one of six:** The model picks one of its six classes, even for a photo of a cat.
- **Some objects appear twice:** At least 46 of the 381 test photos show an object that's also in a training photo, from
  another angle. The model gets 91% of those right and 80% of the others.
- **Few trash photos:** There are only 21 in the test group, so one photo changes the recall of trash by almost 5 points.
  Recall is the share of a class that the model finds.
- **Some labels are doubtful:** Several paper photos show plastic wrappers.

## Files in this project

| File or folder | What it does |
|---|---|
| `run.py` | Runs the eight steps |
| `src/settings.py` | Image size, batch size, learning rate and epochs |
| `src/data.py` | Downloads, cleans, splits and prepares the photos |
| `src/convolution.py` | Convolution, ReLU and pooling in plain NumPy |
| `src/model.py` | The CNN |
| `src/train.py` | The training loop |
| `src/evaluate.py` | Accuracy, recall, precision and the confusion matrix |
| `src/predict.py` | Classifies one photo |
| `src/device.py` | Picks the GPU or the CPU and tests it |
| `src/plots.py` | Draws the pictures |
| `notebooks/` | The same code as a notebook. `_build_notebook.py` creates it |
| `tests/` | 37 tests that need no download and no GPU. Run them with `python run.py test` |
| `example_run/` | Pictures and scores from our run |
| `artifacts/` | Pictures, scores and models from your own runs. It appears with step 2 |
| `docs/` | The drawing at the top |
| `Makefile` | Shortcuts for people who use `make` |

## Learn more about each part

| Topic | Lesson |
|---|---|
| Arrays and shapes | [NumPy](https://aimlcompanion.ai/module/pythonML/numpyIntro) |
| Tensors and gradients in PyTorch | [PyTorch Fundamentals](https://aimlcompanion.ai/module/deepLearning/dlPytorch) |
| Convolution, kernels, padding and stride | [CNN Fundamentals](https://aimlcompanion.ai/module/deepLearning/dlCnnIntro) |
| Pooling | [Pooling & CNN Architectures](https://aimlcompanion.ai/module/deepLearning/dlCnnPooling) |
| How the model learns | [Backpropagation](https://aimlcompanion.ai/module/deepLearning/dlBackprop) |
| Dropout and augmentation | [Regularization](https://aimlcompanion.ai/module/deepLearning/dlRegularization) |

## Dataset

[TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang, MIT licence. The photos aren't stored
in this repository. `src/data.py` downloads them from one fixed version and checks the file.
