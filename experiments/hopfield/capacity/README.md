# Hopfield capacity experiment

Run the commands from the repository root. The method runners are independent
Python entry points and use the encoder artifacts from the same run directory.
Install the repository and the report's plotting dependency in your environment.

```bash
python -m pip install -e . plotly
python experiments/hopfield/capacity/data_loader.py
python experiments/hopfield/capacity/tune_fabricpc.py
python experiments/hopfield/capacity/baseline_mnist_training.py

for method in fabricpc_control fixed_bank jku storkey ema momentum kalman hybrid; do
    python "experiments/hopfield/capacity/$method.py"
done
python experiments/hopfield/capacity/plot_capacity.py
```

## Run settings

All stages use the full-run output directory defined in run_config.py.
The default is outputs/hopfield_capacity/fashion_full. Baseline training
uses 50 epochs and 12 inference steps by default. Set a different output
directory in run_config.py to keep each run's encoder artifacts separate.

## Dataset cache

The loader, tuner, and trainer read DATASET_ROOT from data_loader.py.
By default it points to the repository's ignored data directory, with
one subdirectory per dataset. Running the loader prepares every registered
dataset. It verifies existing files by SHA-256, creates missing cache
directories, and downloads missing or invalid files from the declared
mirrors. Use --offline to require valid cached files or --dataset to
prepare a single registered dataset.

Register new datasets in the DATASETS mapping in data_loader.py. Supply
mirror base URLs, filenames with SHA-256 digests, dataset sizes, class count,
and the per-class validation count. Datasets using the standard MNIST IDX
layout share the built-in reader. For a different file layout, supply a
read_split function that returns flattened uint8 pixels and integer class
labels for the train and t10k splits.

Fashion-MNIST uses a fixed, stratified 55,000/5,000 split from the official
training data and the separate 10,000-image official test set. The tuner
writes the chosen config and split fingerprint to best_tuned_values.txt.
Full tuning uses 12 inference steps and stores its trial cache under
tuning/t12. Baseline training can reuse an older winner and records the
inference budget used for selection alongside the current budget.
The trainer appends to baselin_training_log.txt and creates it on the first
run. To carry over an older training_log.txt, rename it to
baselin_training_log.txt before starting the trainer.
Each launch adds a timestamped header and starts from epoch 1 with freshly
initialized weights. The trainer exports frozen hidden2 features for the
training split. Every epoch ends with a summary line giving mean
training energy, training accuracy, and validation accuracy. Training
metrics use every sample, including those in the final partial batch.
Validation runs once per epoch on the full validation split with free labels.

The terminal prints each epoch header once. Indented progress lines cover
the first batch, every 500th batch, and the last batch of each epoch.
Each update reports the energy and training accuracy of that batch
at its final inference step.

The saved log has one header per epoch. Detailed entries under it cover
the first and last batch of epoch 1 and every even-numbered epoch. Each
batch header contains inference-step headers with one energy line per
node. After the last inference step, a batch summary gives the final
batch energy and training accuracy. An indented summary closes each
epoch.

## Tune and train JKU independently

The baseline captures its weights before the first optimizer update and
saves them to fabricpc_initial.npz with a checksum in encoder_manifest.json.
If you have an older baseline run, run baseline_mnist_training.py once to
capture the initial checkpoint. Both JKU variants verify and load exactly
that snapshot.

```bash
python experiments/hopfield/capacity/tune_jku.py
python experiments/hopfield/capacity/jku_hidden_state_attractor_training.py
python experiments/hopfield/capacity/jku_readout_training.py
```

The readout variant attaches a JKU attractor to hidden2. The hidden-state
attractor variant attaches one to each hidden layer. Both start at the
baseline's initial weights and use the baseline's batch order, optimizer
settings, and inference budget. Epoch 1 trains the plain FabricPC graph.
At the start of epoch 2, we settle a seeded sample of up to 2,048 training
inputs with only pixels clamped. Then k-means++ seeding chooses 40 actual
latents per memory layer by favoring points far from the prototypes already
chosen. The prototype initializer uses input features alone.

During PC inference, each active memory recalls from the current latent
and adds a local pull toward the recall at every inference step. The table
stays fixed while the states settle. After inference, each table takes an
AdamW step on its layer's squared recall error, differentiating through
the local retrieval passes at fixed settled latents. The network weights
continue to learn from their local prediction errors with the same
optimizer state carried over from warm-up.

The shared prototype-reader ranges and JKU optimizer ranges are in
tuning_ranges.py. The tuner runs on the hidden-state attractor with the
baseline seed and screens 50 candidates for 3 memory epochs after warm-up.
These cover all 45 combinations of beta, retrieval steps, and lookup weight
decay, plus five trials varying
strength or lookup learning rate. Use --full-grid to screen all 540
combinations. Five candidates advance to 8 memory epochs and two to 20.
Validation accuracy ranks the candidates, with validation cross-entropy as
the tie-breaker. Every candidate starts from the same warm-up state.

The tuner stores its trials under models/jku/hidden_state_attractor/tuning
and adds each new selection to models.jku inside best_tuned_values.txt.
Both trainers use the winning hidden-state attractor settings for the
matching baseline and can run in either order after tuning. Each trainer
defaults to the baseline's total epoch count, including warm-up. Smoke mode
uses the same one-epoch warm-up with short trials and fewer examples.

Each variant appends its own jku_training_log.txt and saves its own
jku_checkpoint.npz and jku_metrics.json under models/jku/<variant>. At
completion, each trainer writes its own row to model_comparison.csv in
the run directory. A rerun updates that variant's row for the same baseline.
The tuning_study_id column identifies the shared hyperparameter selection.

## Compare classifiers

```bash
python experiments/hopfield/capacity/compare_models.py
```

The comparison updates the same model_comparison.csv. It loads the
independently saved JKU variants when their checkpoints are available.
It also includes FabricPC, the fixed bank, Storkey, EMA, momentum, Kalman,
and hybrid. Each row identifies the method, variant, seed, checkpoint, and
initial checkpoint where available. Use --methods to run a subset.

The baseline and the two JKU variants share the same initial checkpoint.
The other memory controls use the existing frozen-encoder protocol and fit
memory for 20 epochs by default. The smoke preset uses one memory epoch.
Use --adaptation-epochs to override the frozen-method budget.

Train, validation, and test accuracy are fractions computed with class
labels free on the same splits. Model energy is the shared predictive-coding
energy per validation example with labels clamped. Training times cover
synchronized training steps in seconds. For the JKU variants, the total is
from the standalone run, and the warm-up and joint fitting times are in
jku_metrics.json. The CSV's separate encoder and memory times apply to the
frozen-encoder runs. Older checkpoints retain blank encoder training times.

## Recall protocol

The default sweep uses d=64, N in 16, 40, 64, 256, 1,000, 10,000, and
55,000, and beta in 2, 10, 20, 50, and 100. Each source uses nested target
sets and up to 1,024 queried targets per N. All methods receive the same
queries for a given source, N, and seed. The random source uses normalized
Gaussian vectors. The encoder source uses normalized frozen features. A
query adds independent zero-mean Gaussian noise with component standard
deviation 0.35 divided by the square root of d, then normalizes the result.

Each recalled vector is scored against the original clean target set. A
miss occurs if its closest cosine match has the wrong target ID. The raw
CSV also records cosine reconstruction error and the target's cosine
distance to its closest competing pattern. The memory-off control scores
the corrupted cue directly. Fixed and JKU frozen use a softmax read. JKU
trained applies the implementation's AdamW recall-loss update to the
noisy latents. The four adaptive banks apply their production write
rules to the same noisy latents. Storkey fits the matrix through the
native predictive-coding recall graph using paired noisy and clean
patterns. All write streams use noise draws independent of the scoring
queries. Each trained arm defaults to one write epoch.

The report writes two offline HTML plots and capacity_summary.csv. In the
separation plot, choose an N in the dropdown. The CSV gives the largest
sampled N with error strictly below the chosen threshold, 5% by default.
A blank value indicates that every tested N missed the cutoff. A passing
55,000 is the largest tested size.

For a quick check, add --smoke to each tuning, training, recall, and
plotting command. The loader command needs no flags.
Smoke mode uses outputs/hopfield_capacity/fashion_smoke, two classifier
training epochs, and 80 training examples. Use --help on any runner to inspect its
options.
