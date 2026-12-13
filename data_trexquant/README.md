Trexquant-trained split, built by make_split.py (run from the repo root):
- words_250000_train.txt: the official Trexquant Hangman challenge word list, unchanged
  (227,300 words, a-z only, up to 29 letters). All of it is used for training.
- test.txt (10,000), oos.txt (3,000) and val.txt (3,000): NLTK English words that are
  NOT in the Trexquant list (a-z only, length <= 29), shuffled with seed 42. val picks
  checkpoints; it shares no word with test or oos.
- dev.txt (20,000), built by make_dev.py after make_split.py: more words from the same
  NLTK pool, disjoint from every other split, for choosing between runs without
  touching test.
No val, dev, test or oos word appears in train.
