# DS4400 Puzzle 2: What Lives in the Pond?

DS4400 (Machine Learning), Northeastern University, Fall 2026.
Team: Wesley Chapman, Carson Deas, Zachary Gilmore.

## The puzzle

A jar of pond water holds DNA from every species living there, all mixed together. The lab reads the same 300 letter stretch of one gene from 2,000 DNA fragments, but nothing says which species each fragment came from. The goal is to figure out how many species live in the pond and how much of the DNA comes from each.

## Files

| File                      | What it is                                                               |
| ------------------------- | ------------------------------------------------------------------------ |
| `pond_stud.ipynb`         | The notebook with the prompt, our summary, approach, answer and figures  |
| `pond_helpers.py`         | Our helper code (the method, the test on fresh ponds, the figures)       |
| `pond.py`                 | Course provided simulator that makes fresh ponds with the truth attached |
| `pond_reads.csv`          | The pond we were asked to analyze (2,000 fragments × 300 letters)        |
| `fresh_pond_results.json` | Saved test results, created the first time the notebook runs             |

## How to run

```
pip install numpy pandas scikit-learn matplotlib joblib
```

Open `pond_stud.ipynb` and run Restart & Run All. The fresh pond test (100 ponds) takes several minutes the first time, then its results are saved to `fresh_pond_results.json` and later runs are instant. Delete that file to rerun the test from scratch.

## Approach

1. We assumed fragments that differ at only a few letters likely come from the same species, and counted every mismatched letter equally.
2. We split the fragments into groups with k means, trying every k from 6 to 15 (30 random restarts each) and skipping any k that left a group under 5 fragments.
3. For each k, we scored its messiest group, the one whose fragments differ most on average from the group's typical fragment (its most common letter at each position).
4. We picked the k whose messiest group was cleanest, taking the smallest k on a tie.
5. Each species' share is its number of fragments divided by 2,000.

We chose this rule while looking at 30 practice ponds (seeds 100 to 129), then tested it once on 100 ponds it had never seen (seeds 200 to 299).

## Results

**pond_reads.csv:** 14 species. The two largest make up about 40% and 22% of the DNA, and the rest range from about 7% down to under 1%.

**100 fresh ponds:**

| Measure                     | Result             |
| --------------------------- | ------------------ |
| Species count exactly right | 43 of 100          |
| Count too high / too low    | 46 / 11            |
| Average count error         | 1.31 species       |
| Real species found          | 1033 of 1054 (98%) |

**How rare a species can be and still be found:**

| Fragments from the species | Found      |
| -------------------------- | ---------- |
| Under 10                   | 50%        |
| 10 to 19                   | 85%        |
| 20 to 29                   | 94%        |
| 30 or more                 | about 100% |

The method finds nearly every species but tends to overcount by splitting a real species into extra groups. Species with fewer than about 20 of the 2,000 fragments (1% of the DNA) are where it starts to miss.

## AI use

Following the course AI policy, the method was our own. AI was used only as a programming assistant to write and debug code, make plots and edit wording.
