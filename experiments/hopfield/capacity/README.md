# Hopfield capacity experiment

Run the commands from the repository root. The method runners are independent
Python entry points and use the encoder artifacts from the same run directory.
Install the repository and the report's plotting dependency in your environment.

```bash
python -m pip install -e . plotly
run_dir=outputs/hopfield_capacity/fashion
python -m experiments.hopfield.capacity.dataset_loader --dataset fashion-mnist
python -m experiments.hopfield.capacity.tune_fabricpc --run-dir "$run_dir"
python -m experiments.hopfield.capacity.baseline_mnist_training --run-dir "$run_dir" --epochs 100

for method in fabricpc_control fixed_bank jku storkey ema momentum kalman hybrid; do
    python -m "experiments.hopfield.capacity.$method" --run-dir "$run_dir"
done
python -m experiments.hopfield.capacity.plot_capacity --run-dir "$run_dir"
```

## Dataset cache

The default cache is under the repository's ignored data directory. Set
HOPFIELD_DATA_DIR or pass --data-dir to the loader, tuner, and trainer to
select the same cache root. Each registered dataset has its own cache
subdirectory. The loader verifies SHA-256 digests locally, downloads each
missing or invalid file from the declared mirrors, and verifies the download
before publishing it to the cache. Use --offline to require a verified
local cache or --all on the loader to prepare every registered dataset.

Register new datasets in the DATASETS mapping in dataset_loader.py. Supply
mirror base URLs, filenames with SHA-256 digests, dataset sizes, class count,
and the per-class validation count. Datasets using the standard MNIST IDX
layout share the built-in reader. For a different file layout, supply a
read_split function that returns flattened uint8 pixels and integer class
labels for the train and t10k splits.

Fashion-MNIST uses a fixed, stratified 55,000/5,000 split from the official
training data and the separate 10,000-image official test set. The tuner
writes the chosen config and split fingerprint to best_tuned_values.txt.
The trainer writes training_log.txt and exports frozen hidden2 features for
the training split. The log contains one row per epoch, batch, inference
pass, and graph node. Energy is the batch mean for that node. Accuracy
comes from the classifier predictions computed on the same pass.
Use a fresh run directory for each full baseline training run.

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

For a quick check, use a fresh run directory, add --smoke to the tuning and
recall commands, and use --epochs 1 for baseline training. The smoke preset
uses the same data loader and covers N below and above 64 with 80 training
examples. Use --help on each runner to inspect its options.
