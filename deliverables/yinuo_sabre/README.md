# SABRE CIFAR-10 final results

## Shared adversarial evaluation

Use `deliverables/yinuo_sabre/results/wavelet_preprocessing` as the SABRE input to the group finalizer. It contains the metadata, ten attack summaries, all 10,000 attack-by-image records, and the completion marker. The 10,000-image clean accuracy is 92.73%. On the 1,000-image attack subset, clean accuracy is 93.2%, AutoAttack accuracy is 24.6%, and the ten-attack worst-case accuracy is 24.2%. Worst-case accuracy requires a correct prediction on the clean image and under every shared attack.

The evaluation uses the archived CIFAR-10 SABRE ResNet-18 checkpoint with SHA-256 `2229336db40dc6d5d64041e404763ea9953e94d841d1339aff2e3b403134358d`. It follows the shared protocol with seed 2026 and an L-infinity budget of 8/255. Each score uses one native forward draw. Configurations with input randomization enabled use ten internal variants per forward. The runs used PyTorch 2.7.1+cu118 and TorchAttacks 3.5.1.

## BPDA+EOT and component ablations

[The ablation table](ablation_table.csv) reports PGD, EOT-PGD, and BPDA+EOT on the same 1,000 images for full SABRE and three frozen-weight ablations. Full SABRE's PGD and EOT-PGD rows come from the shared run. `results/adaptive/` contains each run's configuration, sample IDs, and individual outcomes. BPDA+EOT retains the native forward and approximates the backward gradient through the SABRE transform with the identity. The reconstruction stage uses its original forward context. The reported accuracies are specific to the recorded attack and prediction settings.

## Clean and common-corruption evaluation

[The report section](corruptions/final_report_section.md) covers 10,000 test images under clean, Gaussian noise, and Gaussian blur conditions. The tables, figure, official test labels, and per-image predictions are under `corruptions/results/`. This comparison uses a separate AT checkpoint from the team's shared adversarial benchmark. The raw records contain test indices, labels, and numerical outcomes. Checkpoint hashes for this evaluation are recorded in the original experiment materials.
