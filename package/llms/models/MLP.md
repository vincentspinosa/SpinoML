# MLP

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`MLP` is the model `mlp`: fully connected network trained by mini-batch gradient descent (or full-batch L-BFGS). The task follows the target: regression (MSE / MAE / Huber / Poisson / pinball / log-cosh) for a numeric target, softmax cross-entropy or focal loss for categories (sigmoid for two), with optional class weights and label smoothing.

A neural network, for a number or a class: many rows, and columns on similar scales. It has the most settings.

Matches `PyTorch nn.Linear stack + torch.optim (parity tests)`.

Task: Regression. Supports class weights, probabilities.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new MLP(params?: MLPParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **hiddenLayers** (`number[]`; optional, default `[32,16,8]`): The number of neurons of each hidden layer: [32, 16, 8] is three layers. At most 7 layers. A list of numbers.
- **hiddenActivation** (`"relu" | "leaky_relu" | "elu" | "gelu" | "selu" | "silu" | "mish" | "softplus" | "hardswish" | "hardtanh" | "softsign" | "tanh" | "sigmoid" | "linear"`; optional, default `"relu"`): The function applied after each hidden layer.
  - `"relu"`: max(0, x). The usual choice.
  - `"leaky_relu"`: As relu, with a small slope for negative values (**leakySlope**).
  - `"elu"`: As relu, with a smooth curve for negative values (**eluAlpha**).
  - `"gelu"`: A smooth version of relu, used in recent networks.
  - `"selu"`: Keeps the mean and variance of the layers by itself, without **batchNorm**.
  - `"silu"`: x × sigmoid(x), also called swish.
  - `"mish"`: x × tanh(softplus(x)).
  - `"softplus"`: ln(1 + eˣ): a smooth relu, always positive.
  - `"hardswish"`: A faster approximation of silu.
  - `"hardtanh"`: x cut between −1 and 1.
  - `"softsign"`: x / (1 + |x|).
  - `"tanh"`: Hyperbolic tangent, between −1 and 1.
  - `"sigmoid"`: Between 0 and 1.
  - `"linear"`: x itself: the layer only adds and multiplies.
- **layerActivations** (`string[]`; optional, default `[]`): The activation of each hidden layer, one for each. An empty list: hiddenActivation everywhere. A list of texts.
- **layerDropout** (`number[]`; optional, default `[]`): The dropout of each hidden layer, one for each. An empty list: dropout everywhere. A list of numbers.
- **alphaDropout** (`boolean`; optional, default `true`): On the selu layers, use the dropout made for them (it keeps the mean and the variance).
- **init** (`"auto" | "he_normal" | "he_uniform" | "glorot_normal" | "glorot_uniform" | "lecun_normal" | "lecun_uniform" | "torch_default"`; optional, default `"auto"`): How the first weights are drawn.
  - `"auto"`: He normal for the hidden layers and Glorot uniform for the output; LeCun normal when every layer is selu.
  - `"he_normal"`: He, normal distribution. For relu and its variants.
  - `"he_uniform"`: He, uniform distribution.
  - `"glorot_normal"`: Glorot (Xavier), normal distribution. For tanh and sigmoid.
  - `"glorot_uniform"`: Glorot (Xavier), uniform distribution.
  - `"lecun_normal"`: LeCun, normal distribution. For selu.
  - `"lecun_uniform"`: LeCun, uniform distribution.
  - `"torch_default"`: The one PyTorch uses for a linear layer.
- **leakySlope** (`number`; optional, default `0.01`): Slope of leaky_relu for the negative values. A number ≥ 0. Only when **hiddenActivation** is `"leaky_relu"`: refused otherwise.
- **eluAlpha** (`number`; optional, default `1`): The value that elu tends to for very negative inputs, with a minus sign. A number > 0. Only when **hiddenActivation** is `"elu"`: refused otherwise.
- **epochs** (`number`; optional, default `100`): Number of passes over the training rows. A whole number ≥ 1.
- **batchSize** (`number`; optional, default `32`): Number of rows between two corrections of the weights. A whole number ≥ 1.
- **learningRate** (`number`; optional, default `0.001`): Size of each correction of the weights. Too large, the loss jumps; too small, it hardly moves. 0.001 suits adam; sgd often needs 0.01 to 0.1, and adadelta 1. A number > 0.
- **optimizer** (`"adam" | "adamw" | "nadam" | "radam" | "adamax" | "sgd" | "rmsprop" | "adagrad" | "adadelta" | "lbfgs"`; optional, default `"adam"`): How the weights are corrected.
  - `"adam"`: Adapts the size of each correction. The usual choice.
  - `"adamw"`: Adam, with **weightDecay** applied apart from the gradient.
  - `"nadam"`: Adam with Nesterov momentum.
  - `"radam"`: Adam with a careful start: its first corrections are smaller.
  - `"adamax"`: Adam based on the largest gradient.
  - `"sgd"`: Plain gradient descent, with **momentum** when you give it.
  - `"rmsprop"`: Divides each correction by the recent size of the gradients.
  - `"adagrad"`: Divides each correction by the size of all the past gradients.
  - `"adadelta"`: As adagrad, with a memory of the recent gradients only. **learningRate** is usually 1.
  - `"lbfgs"`: A second-order method on all the rows at once, for small datasets. **learningRate** is usually 1. It can't be used with **dropout**, **batchNorm**, **earlyStopping** or **lrSchedule**.
- **beta1** (`number`; optional, default `0.9`): Share of the previous corrections kept in the next one. A number ≥ 0 and < 1. Only when **optimizer** is `"adam"` or `"adamw"` or `"nadam"` or `"radam"` or `"adamax"`: refused otherwise.
- **beta2** (`number`; optional, default `0.999`): How much of the past size of the gradients is kept. A number ≥ 0 and < 1. Only when **optimizer** is `"adam"` or `"adamw"` or `"nadam"` or `"radam"` or `"adamax"` or `"rmsprop"` or `"adadelta"`: refused otherwise.
- **nadamMomentumDecay** (`number`; optional, default `0.004`): Speed at which nadam reduces its momentum. A number ≥ 0. Only when **optimizer** is `"nadam"`: refused otherwise.
- **lbfgsHistorySize** (`number`; optional, default `100`): Number of past steps that L-BFGS remembers. A whole number ≥ 1. Only when **optimizer** is `"lbfgs"`: refused otherwise.
- **lbfgsLineSearch** (`"backtracking" | "none"`; optional, default `"backtracking"`): How the length of each step is chosen. Only when **optimizer** is `"lbfgs"`: refused otherwise.
  - `"backtracking"`: The step is halved until the loss goes down: safer.
  - `"none"`: A fixed step, as PyTorch does by default.
- **eps** (`number`; optional, default `1e-8`): A tiny number that avoids a division by 0. A number > 0.
- **weightDecay** (`number`; optional, default `0`): At each correction, the weights are made smaller by this share. A number ≥ 0.
- **momentum** (`number`; optional, default `0`): Share of the previous correction added to the next one (0: none; 0.9 is usual with sgd). A number ≥ 0. Only when **optimizer** is `"sgd"` or `"rmsprop"`: refused otherwise.
- **dampening** (`number`; optional, default `0`): Share of the new gradient left out of the momentum. A number ≥ 0. Only when **optimizer** is `"sgd"`: refused otherwise.
- **nesterov** (`boolean`; optional, default `false`): Look one step ahead with the momentum. It needs momentum above 0. Only when **optimizer** is `"sgd"`: refused otherwise.
- **amsgrad** (`boolean`; optional, default `false`): The AMSGrad variant: keeps the largest of the past gradients, for a steadier end of the training. Only when **optimizer** is `"adam"` or `"adamw"`: refused otherwise.
- **rmsCentered** (`boolean`; optional, default `false`): Also subtract the mean of the gradients. Only when **optimizer** is `"rmsprop"`: refused otherwise.
- **lrDecay** (`number`; optional, default `0`): How fast adagrad reduces the learning rate. A number ≥ 0. Only when **optimizer** is `"adagrad"`: refused otherwise.
- **shuffle** (`boolean`; optional, default `true`): Shuffle the rows at each epoch.
- **loss** (`"mse" | "mae" | "huber" | "poisson" | "pinball" | "log_cosh"`; optional, default `"mse"`): Regression: which errors are reduced.
  - `"mse"`: Mean squared error.
  - `"mae"`: Mean absolute error: less sensitive to extreme values.
  - `"huber"`: Squared for errors under **huberDelta**, absolute above.
  - `"poisson"`: For counts (0, 1, 2…): the network predicts the logarithm of the rate.
  - `"pinball"`: Predicts the quantile given in **quantile**.
  - `"log_cosh"`: Close to the squared error for small errors, and to the absolute error for large ones.
- **quantile** (`number`; optional, default `0.5`): The quantile to predict (0.5: the median, 0.9: a value rarely exceeded). A number > 0 and < 1. Only when **loss** is `"pinball"`: refused otherwise.
- **classificationLoss** (`"cross_entropy" | "focal"`; optional, default `"cross_entropy"`): Classification: what is reduced.
  - `"cross_entropy"`: The usual loss of a classification.
  - `"focal"`: The rows that are already well predicted count less (**focalGamma**).
- **focalGamma** (`number`; optional, default `2`): How much the easy rows count less (0: they all count the same). A number ≥ 0. Only when **classificationLoss** is `"focal"`: refused otherwise.
- **labelSmoothing** (`number`; optional, default `0`): Classification: how much the true answers are softened (0.1: the network aims for 90 % instead of 100 %). A number ≥ 0 and ≤ 1.
- **classWeight** (`"none" | "balanced"`; optional, default `"none"`): How much the rows of each class count.
  - `"none"`: Every row counts the same.
  - `"balanced"`: The rows of a rare class count more: each class weighs the same in total.
- **huberDelta** (`number`; optional, default `1`): Errors under this are squared, larger ones count less. A number > 0. Only when **loss** is `"huber"`: refused otherwise.
- **dropout** (`number`; optional, default `0`): Share of the neurons switched off at random during the training, against overfitting (0.2: 20 %). A number ≥ 0 and < 1.
- **l1Penalty** (`number`; optional, default `0`): Penalty on the size of the weights: some become 0. A number ≥ 0.
- **l2Penalty** (`number`; optional, default `0`): Penalty on the square of the weights: they stay small. A number ≥ 0.
- **gradClip** (`boolean`; optional, default `false`): Limit the size of the corrections, against jumps of the loss.
- **gradClipMaxNorm** (`number`; optional, default `1`): The largest size allowed. A number > 0. Only when **gradClip** is `true`: refused otherwise.
- **batchNorm** (`boolean`; optional, default `false`): Bring the values of each layer to the same scale, batch by batch.
- **bnMomentum** (`number`; optional, default `0.1`): Share of the new batch in the running mean of batchNorm. A number ≥ 0 and ≤ 1. Only when **batchNorm** is `true`: refused otherwise.
- **bnEps** (`number`; optional, default `0.00001`): A tiny number that avoids a division by 0 in batchNorm. A number > 0. Only when **batchNorm** is `true`: refused otherwise.
- **lrSchedule** (`"none" | "step" | "exponential" | "plateau" | "cosine" | "cosine_restarts" | "linear" | "one_cycle"`; optional, default `"none"`): How the learning rate changes during the training (none: it doesn't).
  - `"none"`: The learning rate does not change.
  - `"step"`: Multiplied by **scheduleGamma** every **scheduleStep** epochs.
  - `"exponential"`: Multiplied by **scheduleExpGamma** at each epoch.
  - `"plateau"`: Multiplied by **scheduleGamma** when the loss has not improved for **schedulePlateauPatience** epochs.
  - `"cosine"`: Goes down along a cosine to **scheduleCosineEtaMin** in **scheduleStep** epochs.
  - `"cosine_restarts"`: The same, and starts again at the top after each period (**scheduleTMult**).
  - `"linear"`: Goes down in a straight line to **scheduleLinearEndFactor** of its value in **scheduleStep** epochs.
  - `"one_cycle"`: Goes up, then down, over the whole training (**oneCyclePctStart**, **oneCycleDivFactor**, **oneCycleFinalDivFactor**).
- **scheduleStep** (`number`; optional, default `10`): A number of epochs: between two changes (step), or for the whole descent (cosine, cosine_restarts, linear). A whole number ≥ 1. Only when **lrSchedule** is `"step"` or `"cosine"` or `"cosine_restarts"` or `"linear"`: refused otherwise.
- **scheduleGamma** (`number`; optional, default `0.1`): What the learning rate is multiplied by, at each change. A number > 0. Only when **lrSchedule** is `"step"` or `"plateau"`: refused otherwise.
- **scheduleExpGamma** (`number`; optional, default `0.99`): At each epoch, the learning rate is multiplied by this. A number > 0. Only when **lrSchedule** is `"exponential"`: refused otherwise.
- **schedulePlateauPatience** (`number`; optional, default `5`): Number of epochs without progress before the learning rate is reduced. A whole number ≥ 1. Only when **lrSchedule** is `"plateau"`: refused otherwise.
- **scheduleCosineEtaMin** (`number`; optional, default `0`): The smallest learning rate of the cosine. A number ≥ 0. Only when **lrSchedule** is `"cosine"` or `"cosine_restarts"`: refused otherwise.
- **scheduleTMult** (`number`; optional, default `1`): Each restart period is this many times longer. A whole number ≥ 1. Only when **lrSchedule** is `"cosine_restarts"`: refused otherwise.
- **scheduleLinearEndFactor** (`number`; optional, default `0`): The last learning rate, as a share of the first one. A number ≥ 0. Only when **lrSchedule** is `"linear"`: refused otherwise.
- **oneCyclePctStart** (`number`; optional, default `0.3`): Share of the training during which the learning rate goes up. A number > 0 and < 1. Only when **lrSchedule** is `"one_cycle"`: refused otherwise.
- **oneCycleDivFactor** (`number`; optional, default `25`): The learning rate starts at its highest value divided by this. A number > 0. Only when **lrSchedule** is `"one_cycle"`: refused otherwise.
- **oneCycleFinalDivFactor** (`number`; optional, default `10000`): It ends at its first value divided by this. A number > 0. Only when **lrSchedule** is `"one_cycle"`: refused otherwise.
- **oneCycleCycleMomentum** (`boolean`; optional, default `true`): Also change the momentum (beta1 for the adam family), between 0.85 and 0.95. Only when **lrSchedule** is `"one_cycle"`: refused otherwise.
- **warmupEpochs** (`number`; optional, default `0`): During the first epochs, the learning rate goes up from a small value. 0: no warm-up. A whole number ≥ 0.
- **warmupStartFactor** (`number`; optional, default `0.3333333333333333`): During the warm-up, the learning rate starts at this share of its value. A number > 0 and ≤ 1.
- **earlyStopping** (`boolean`; optional, default `false`): Stop when the loss of the rows kept aside stops improving, and keep the best weights.
- **patience** (`number`; optional, default `5`): Number of epochs without progress before stopping. A whole number ≥ 1. Only when **earlyStopping** is `true`: refused otherwise.
- **minImprovement** (`number`; optional, default `0`): A smaller improvement doesn't count as progress. A number ≥ 0. Only when **earlyStopping** is `true`: refused otherwise.
- **validationFraction** (`number`; optional, default `0.1`): The share of the training rows kept aside to decide when to stop. A number > 0 and < 1. Only when **earlyStopping** is `true`: refused otherwise.
- **threshold** (`number`; optional, default `0.5`): Two classes: the probability above which the second class is predicted. A number ≥ 0 and ≤ 1.
- **seed** (`string | number | bigint`; optional, default `"0"`): Random seed (results are reproducible for a given seed). Digits only: a text such as `"42"`, a whole number or a bigint.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **task** (`string`): The task.
  - `"regression"`: A quantity.
  - `"binary"`: Two classes.
  - `"multiclass"`: Three classes or more.
- **widths** (`number[]`): The size of each layer, from the columns to the output.
- **lossHistory** (`number[]`): The loss of each epoch.
- **finalLoss** (`number`): The loss of the model kept.
- **earlyStoppedEpoch** (`number | null`): The epoch where the early stopping stopped; null without it.
- **layerActivations** (`string[] | null`): The activation of each hidden layer, when you gave **layerActivations**.
- **lbfgsIterations** (`number | undefined`): With `optimizer: "lbfgs"`: the iterations done.

## Differences from the reference

- Random numbers: Weight initialization, shuffling and dropout masks use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.
- Reference: Compared with PyTorch on identical initial weights and batches; with SpinoML's own initialization results are reproducible but not equal to a PyTorch run with the same seed.
- Convex cases: Without hidden layers the full-batch L-BFGS fit is a ridge or L2 logistic regression, compared with scikit-learn's exact solution; the two optimizers stop at different points of the same optimum, so parity is to 1e-4.

## Example

```ts
import { MLP } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new MLP({ hiddenLayers: [32, 16], epochs: 200 });
const result = await model.train("spending", trainingDataset, { features });
console.log(result.summary);
const predictions = await result.model.predict("new_customers.csv");
console.log(predictions.predictions);
```
