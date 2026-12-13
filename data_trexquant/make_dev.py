"""Write data_trexquant/dev.txt: 20,000 selection-only words from the same NLTK pool as
val/oos/test, disjoint from all of them, from the original test_dictionary.txt words
and from the training list.
Run from the repo root after make_split.py."""

import random

d = "data_trexquant/"
rd = lambda f: open(f).read().split()
az = lambda w: w.isascii() and w.isalpha() and w.islower() and 0 < len(w) <= 29
used = set().union(
    *(rd(f"{d}{n}.txt") for n in ("words_250000_train", "val", "oos", "test"))
)
# the original test_dictionary.txt words not in the training list stay out too
used |= {w for w in rd("test_dictionary.txt") if az(w)}
pool = sorted(
    w
    for w in set(rd("training_dictionary.txt")) | set(rd("test_dictionary.txt"))
    if az(w) and w not in used
)
random.Random(43).shuffle(pool)
open(d + "dev.txt", "w").write("\n".join(pool[:20000]) + "\n")
print(len(pool), "left over; wrote 20000")
