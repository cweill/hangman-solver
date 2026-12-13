# Hangman Solver

**Hangman Solver** is a transformer that wins **80.0% of Hangman games on 10,000 unseen English words**, with the standard 6 wrong guesses allowed. It trains on the official Trexquant Hangman challenge word list (227,300 words) and is tested on English words that are not in that list.

It trains a 76M-parameter transformer on game states simulated on the GPU. Training takes about 50 minutes on one [Modal](https://modal.com) H100.

## Results

Win rate with 6 wrong guesses allowed. **Training**: all 227,300 words of the Trexquant list. **Test**: 10,000 words from [NLTK's English word list](https://www.nltk.org/nltk_data/) that are not in the Trexquant list. **Held-out**: 3,000 more such words. Validation (3,000 words) picks checkpoints and dev (20,000 words) chooses between training runs; neither is used for reporting. At 10k games the standard error is about ±0.4 points. See [`data_trexquant/`](data_trexquant/) for the exact word lists.

| Model | Test | Held-out |
|---|---|---|
| 25M-parameter nanochat transformer, 24k steps (mean of 5 seeds) | 77.63% | 78.78% |
| + GRPO fine-tuning (mean of 5 seeds) | 78.88% | 79.79% |
| **76M parameters, dropout 0.25, fixed input mask, 28k steps** | **79.99%** | **80.93%** |

The last model was the best of many training runs compared on dev words (80.69% dev), so its score is slightly optimistic. A second seed of the same recipe scores 80.67% on dev, so the recipe is stable.

## How it works

The model sees a partly revealed word, with `_` for hidden letters, plus the set of letters already guessed wrong. It predicts a probability for every letter at every hidden slot. The player guesses the unguessed letter with the highest probability averaged over the hidden slots.

![How one guess is made: the board t r a _ _ _ o r _ e r with wrong guesses i and l goes into the transformer, which gives letter probabilities for each hidden slot; averaged over the slots, n ranks first, so the player guesses n. Probabilities are illustrative.](assets/how-it-works.svg)

## Training

![How the model is built: Trexquant words (227,300) → simulated games on the GPU → 76M-parameter nanochat transformer, 28k steps → the checkpoint that does best on validation words.](assets/pipeline.svg)

The recipe:

1. **Train on game states, not random masks.** Each step simulates games on the GPU: words are drawn uniformly, letters are guessed in a noisy frequency order, and a random turn of each game becomes a training example.
2. **Wrong guesses as an input.** A 27-dim multi-hot of missed letters is projected and added to every position.
3. **Loss only on hidden letters,** plus a second head that predicts which unguessed letters are in the word.
4. **nanochat backbone:** rotary positions restarting per word, QK-norm, ReLU², RMSNorm, value embeddings, softcapped output, and the Muon optimizer with a warmup/flat/warmdown schedule. Attention is bidirectional within each word.
5. **Bigger and regularized.** 76M parameters, dropout 0.25, 28k steps. A deeper model and more dropout gave the biggest gains; training twice as long made it worse.
6. **A fixed input mask at play time.** Instead of switching dropout off when playing, the model multiplies its inputs by one constant 10% dropout mask per position. This matches what it saw in training and scores better than no mask.

### Training examples and masks

![How training examples are made: 1. a game is simulated on the training word planet with letters guessed in a noisy frequency order, and one turn is sampled (_ _ a _ e t, wrong r i); 2. it is packed into one row with a state of cat (_ a _, wrong e), positions restart per word, each word's wrong guesses are added to its slots, and the loss is taken only at hidden slots; 3. the attention mask lets each slot see only the slots of its own word, in both directions.](assets/training-data.svg)

**Packing** makes training about 2× faster: several words share each 32-slot row, with attention blocked between words and positions restarting per word.

## Reproduce

Training and evaluation run on Modal. You need a Modal account and a Modal secret named `wandb` holding `WANDB_API_KEY`. To use a different secret name, copy `.env.example` to `.env` and set `WANDB_SECRET` there. Checkpoints go to the Modal volume `hangman-runs`.

```bash
# the 76M-parameter model (~50 min on one H100)
uvx --with python-dotenv modal run --detach modal_train.py --name tq_deep24 --dataset trexquant --backbone nanochat \
  --n-layer 24 --dropout 0.25 --steps 28000 --eval-every 7000 --seed 1

# score a checkpoint; test is scored only when named in --eval-splits (e.g. val,oos,dev,test)
uvx --with python-dotenv modal run modal_train.py --name tq_deep24_eval --dataset trexquant --backbone nanochat \
  --evaluate /runs/tq_deep24/best.pt --eval-rules mean
```

GRPO fine-tuning (`--grpo`, starting from `--init-from`) is still available; it helped the 8-layer models but is not part of the best model.

Every run logs train/validation metrics, win rates, tokens/s and MFU to Weights & Biases.

## Files

- `modal_train.py`: training, GRPO fine-tuning, and evaluation on Modal
- `data_trexquant/words_250000_train.txt`: the official Trexquant word list, used for training
- `data_trexquant/{val,oos,test,dev}.txt`: validation, held-out, test and dev words; `make_split.py` and `make_dev.py` build them
- `hangman.py`: game implementation and baseline solver
- `assets/`: the README images and the scripts that draw them

## Citation

If you use this work, please cite it:

```bibtex
@software{weill2026hangmansolver,
  author  = {Weill, Charles},
  title   = {Hangman Solver},
  year    = {2026},
  version = {3.0.0},
  url     = {https://github.com/cweill/hangman-solver},
  license = {MIT}
}
```

The same details are in [`CITATION.cff`](CITATION.cff), which GitHub's "Cite this repository" button reads.

## License

[MIT](LICENSE)
