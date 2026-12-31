In this tutorial, you train a neural network to read handwritten digits. You also learn what to do when a training is long: stop it early when it no longer improves, save its state, and continue later, exactly where it was.

## What you will build {#result}

A network that reads 97 % of the digits correctly, written by people it has never seen.

![True and predicted digits of the test part](img:confusion)

Each row is a true digit, and each column what the network says. On the diagonal, it is right.

**Time:** about 20 minutes. The script itself runs in less than a minute.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir digits
cd digits
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The dataset {#dataset}

{{dataset}}

{{download}}

Open the ZIP file, and put `optdigits.tra` and `optdigits.tes` in your folder, next to `tutorial.mjs`.

Each row is an image of 8 × 8 pixels. The first 64 columns are the pixels, line by line, from 0 (white) to 16 (black). The last column is the digit, from 0 to 9.

The two files are already a training part and a test part, and **not the same people wrote them**. This is an excellent test: the network must read the writing of strangers.

## 1. Load the two files {#step-1}

{{code load}}

{{output load}}

The files have no column names, so the code writes them: `pixel_0` to `pixel_63`, then `digit`. It also gives the types:

- **`digit` is a category**, not a quantity: 8 is not "twice" 4. This is what makes the training a classification.
- **Every pixel is a whole number.** A pixel that is always 0 or 1 in one of the files would otherwise be read as true or false.

## 2. Look at a digit {#step-2}

{{code look}}

{{output look}}

Always look at your data, even when it is made of numbers.

## 3. Describe the network {#step-3}

{{code network}}

A neural network is a chain of layers. Each one combines the numbers of the layer before. This one goes from 64 pixels to 128 numbers, then 64, then 10: one probability per digit.

- **`epochs`** is the number of times the network sees all the training digits.
- **`earlyStopping`** stops before the end when nothing improves any more. SpinoML puts 10 % of the training digits aside to check this, and keeps the best network. `patience` is the number of epochs to wait before giving up.
- **`dropout`** turns off 20 % of the numbers at random during the training. The network cannot rely on one pixel only, and reads new writings better.
- **`scale_minmax`** brings the pixels between 0 and 1: a neural network learns badly from large numbers.
- **`seed`** fixes the random draws: the first weights, the order of the digits, the dropout.

`network` is a function, because you will train the same one three times.

## 4. Train it {#step-4}

{{code train}}

{{output train}}

`train` returns a **run**, which you can follow while it works. `epoch` arrives regularly with the *loss*: how wrong the network still is. The training stopped by itself at epoch 50, of the 300 allowed.

## 5. Draw the loss {#step-5}

{{code loss}}

![The loss after each epoch](img:loss)

The network learns most of what it knows in ten epochs. If the curve was still going down at the end, more epochs would help. If it went up and down, a smaller `learningRate` would.

## 6. Interrupt a training {#step-6}

Real trainings can last hours. A computer restarts, or you need the machine for something else. A **checkpoint** is a file with the exact state of the training: weights, optimizer, random generator.

{{code pause}}

{{output pause}}

`checkpoint` writes the file every 10 epochs. Here, the code stops the training itself at epoch 20, as a power cut would do. `run.pause()` and `run.resume()` also exist, for a pause in the same process.

## 7. Continue where it was {#step-7}

{{code resume}}

{{output resume}}

The training continues from epoch 20, and gives **exactly the same network** as the training of step 4, to the last digit of every weight. You can interrupt a training without changing its result.

SpinoML checks that you continue the same training: with other data or other settings, it refuses with a `CheckpointMismatchError`.

## 8. Where does it make mistakes? {#step-8}

{{code confusion}}

Look at the chart at the top of this page. The most frequent mistake is an 8 read as a 1, nine times. Now look at one mistake:

{{code mistakes}}

{{output mistakes}}

The network hesitated: it gave 65 % only. In a real application, you could send the uncertain cases to a person: *"below 90 %, ask someone"*.

The test digits are given to `predict` as they were read, with pixels from 0 to 16: the model scales them itself.

## 9. Save it {#step-9}

{{code use}}

## Check your result {#check}

| | Expected |
|---|---|
| Epochs before the early stop | 50 |
| Accuracy on the test part | 0.9694 |
| The interrupted training gives the same network | true |
| Mistakes | 55, of 1,797 |

## The complete script {#script}

{{script}}

## Going further {#further}

- **Change the network:** one layer, more dropout, another optimizer. All the settings are on the page of [MLP](#/docs/models/MLP/instantiate).
- **Compare with a simpler model:** try [RandomForestClassifier](#/docs/models/RandomForestClassifier) on the same data. A neural network is not always the best choice.
- **Keep a checkpoint in a database:** [`checkpointJSON`](#/docs/models/TrainingRun/checkpointJSON).
- **Run long trainings in a server:** [Background jobs, progress and cancellation](#/docs/integrate/background-jobs).
