# SABRE clean and corruption pilot

This pilot compares the full archived SABRE ResNet-18, three single-component inference ablations using the same frozen weights, and a separately trained Addepalli ResNet-18. It uses 500 images from the official CIFAR-10 test set, 50 per class, with clean inputs, fixed Gaussian noise, and fixed Gaussian blur. The accuracy table and interpretation are in the [midpoint report section](../../docs/Yinuo_midpoint_progress.md).

## Reproduce the reported table

The two checked-in prediction CSVs store the test index, label, prediction, condition, model, and seed. The summary script uses Python's standard library and checks that the results cover paired inputs with the expected labels and sample counts.

From the repository root:

~~~bash
python pilots/sabre_corruptions/summarize.py \
  --predictions pilots/sabre_corruptions/evidence \
  --output sabre-summary.json
~~~

Compare the output to [the verified summary](evidence/summary.json). The referenced test indices are the original CIFAR-10 Python test-batch indices.

## Rerun inference on the lab

Use the CPU Python environment prepared for the pilot. The verified run used PyTorch 2.7.1+cpu, NumPy 2.4.6, and pytorch-wavelets 1.3.0. The asset directory is supplied separately from Git:

~~~text
$ASSETS_ROOT/
  checkpoints/
    addepalli2022efficient_cifar10_resnet18_at.pt
    sabre_cifar10_resnet18.pth
  historical_sabre/
    core/defenses/sabre.py
    models/cifar10.py
    models/denoise.py
  input/
    cifar10_test_batch
~~~

The two weight files and the official test batch are checked against recorded SHA-256 digests. Use the archived SABRE ResNet-18 source that matches the checkpoint. The loader uses the historical defense's clean forward path.

Inside a CPU job on the lab, from the repository root:

~~~bash
for seed in 17 83; do
  python pilots/sabre_corruptions/run_pilot.py \
    --assets-root "$ASSETS_ROOT" \
    --output "results/sabre-pilot/$seed.csv" \
    --seed "$seed" \
    --per-class 50
done
python pilots/sabre_corruptions/summarize.py \
  --predictions results/sabre-pilot \
  --output results/sabre-pilot/summary.json
~~~

Use a fresh output directory for a new run. The report's estimates and intervals apply to the sampled images, the fixed seeds, and the tested corruption strengths.
