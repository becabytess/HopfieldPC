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

After baseline training, run these commands from the repository root.

```bash
python experiments/hopfield/capacity/tune_jku.py
python experiments/hopfield/capacity/jku_training.py
```

Both commands load the saved FabricPC encoder and use its selected batch
size, inference learning rate, and hidden activation. JKU trains a lookup
table at hidden2 with four initial prototypes per training class. It keeps
the encoder projections frozen and uses the capacity experiment's 12
predictive-coding inference steps. JKU retrieval passes are configured
separately.

The shared prototype-reader ranges and JKU optimizer ranges are defined in
tuning_ranges.py. The tuner uses the encoder's seed and screens 20 candidates
for 3 epochs. It advances five candidates to 8 epochs and two to 20 epochs.
Each candidate starts from the same encoder and prototype initialization.
Validation accuracy ranks the candidates, with validation cross-entropy as
the tie-breaker.

Trial results are saved in models/jku/tuning within the run directory.
The tuner adds each new selection to models.jku inside the shared
best_tuned_values.txt. It preserves the FabricPC selection and earlier JKU
selections. The standalone trainer uses the latest selection matching the
current encoder. It defaults to 20 epochs and writes jku_training_log.txt,
jku_checkpoint.npz, and jku_metrics.json under models/jku. The log and
terminal progress use the same layout and batch schedule as the baseline.
Use --smoke on both commands with a smoke encoder for a quick check.

## Compare classifiers

After baseline training, run the classifier comparison on the saved encoder.

```bash
python experiments/hopfield/capacity/compare_models.py
```

The comparison saves model_comparison.csv in the run directory. It includes
FabricPC, the fixed bank, both frozen and trained JKU, Storkey, EMA,
momentum, Kalman, and hybrid. Each row identifies the method, variant, seed,
and encoder checkpoint. Use --methods to run a subset. Repeating the same
comparison reuses completed rows, while a different checkpoint or budget
gets a separate comparison_id.

All memory models share the saved encoder and the benchmark's memory
settings. The explicit banks start with four training prototypes per class.
If a matching standalone JKU run exists, its saved metrics supply the tuned
JKU row in model_comparison.csv.
Adaptive arms fit memory for 20 epochs by default. The smoke preset uses
one memory epoch. Use --adaptation-epochs to override this budget.

Train, validation, and test accuracy are fractions computed from the final
classifier with free labels on the same Fashion-MNIST splits. Model energy
is the shared predictive-coding energy per example on the validation split
with labels clamped. This matches the frozen-memory benchmark's PC energy
column. It isolates the prediction energy shared by the models.

Training times are in seconds and cover synchronized training steps after
batch placement, including first-step compilation. Encoder and memory
fitting times are recorded separately. The total is their sum. Older encoder
checkpoints can be compared. Their encoder training time and total are blank.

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
Smoke mode uses outputs/hopfield_capacity/fashion_smoke, one training
epoch, and 80 training examples. Use --help on any runner to inspect its
options.
