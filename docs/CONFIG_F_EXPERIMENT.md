# Config F — Regularized Targeted Training

## Status

Implementation added as a separate experiment. Training has **not** been run yet, so no improvement is claimed.

## Research question

Does moderate regularization and validation-driven learning-rate control reduce the train/validation generalization gap compared with Config D and the extended-memorization Config E?

## Controlled baseline

Config F reuses the existing targeted split and tokenizer:

- Training set: 173 functions
- Validation set: 43 functions
- Tokenizer: `tokenizer/pythonmind_targeted_bpe.json`
- Model dimensions: 64 embedding, 4 attention heads, 2 Transformer blocks
- Context/block size: 128
- Batch size: 4
- Random seed: 42

The model architecture, tokenizer, dataset files, and existing Config C/D/E scripts are not changed.

## Config F treatment

| Setting | Config F |
|---|---:|
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Weight decay | 0.01 |
| Dropout | 0.10 |
| Gradient clipping | 1.0 |
| Maximum epochs | 100 |
| LR scheduler | ReduceLROnPlateau |
| Scheduler factor | 0.5 |
| Scheduler patience | 3 epochs |
| Minimum learning rate | 0.00001 |
| Early stopping patience | 12 epochs |
| Minimum validation-loss improvement | 0.0001 |

Dropout uses the existing model's attention-probability and feed-forward dropout modules. Weight decay is applied by AdamW. The scheduler lowers the learning rate when validation loss plateaus. Early stopping restores no weights in memory; instead, the script writes the best validation checkpoint whenever a meaningful improvement occurs.

## Outputs

- Best checkpoint: `checkpoints/pythonmind_config_f.pt`
- Epoch history: `reports/config_f_training_history.csv`

The checkpoint records the model dimensions, dataset counts, random seed, optimizer settings, scheduler settings, epoch, and validation metrics.

## Evaluation protocol

After training:

1. Compare Config F with Config D using the same targeted benchmark and generation settings.
2. Compare Config F with Config E's best-validation checkpoint (`checkpoints/pythonmind_config_e.pt`), not only its final memorization checkpoint.
3. Report training loss/accuracy, validation loss/accuracy, train-validation gap, syntax pass rate, execution pass rate, and functional pass rate.
4. Keep the benchmark tasks and tokenizer fixed across comparisons.
5. Do not interpret token accuracy or validation loss alone as proof of better generated programs.

## Interpretation limits

Config F changes dropout, weight decay, learning rate, scheduler, and stopping policy together. It tests this regularized training recipe as a package; it does not isolate the causal contribution of each setting. If the result improves, follow-up ablations should change one factor at a time.

The small validation set (43 functions) makes results noisy. A final claim of generalization should also use a separate unseen-task benchmark that was not used for training or hyperparameter selection.
