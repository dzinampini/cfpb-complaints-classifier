# Build from the project root
docker build -t cfpb-classifier environment/

# Run interactively inside /workspace
docker run --rm -it cfpb-classifier

# Run training directly on a run folder (mount runs/ to persist outputs on your host)
docker run --rm -v "$(pwd)/environment/inputs/runs:/workspace/runs" cfpb-classifier \
  python3 code/train.py run-1

# Or re-generate the chronological dataset splits
docker run --rm -v "$(pwd)/environment/inputs/data:/workspace/data" cfpb-classifier \
  python3 code/split-data.py


#  Runs tracking
python3 environment/inputs/code/train-v7.py run-9
python3 environment/inputs/code/train-v6.py run-8
python3 environment/inputs/code/train-v5.py run-7
  python3 environment/inputs/code/train-v4.py run-6
  python3 environment/inputs/code/train-v3.py run-5
  python3 environment/inputs/code/train-v2.py run-4
  python3 environment/inputs/code/train.py run-3
  python3 environment/inputs/code/train.py run-2
  python3 environment/inputs/code/train.py run-1


  Fix the retired-class / pre-2018 taxonomy issue (recovering the 6.5 pts and testing alpha / half_life_years cleanly).
Clean XXXX redaction tokens + min_df: 3 + max_iter: 400 (directly helps Debt/Credit Management, Consumer Lending, Vehicle Loan, and Student Loan).
Word + char_wb FeatureUnion or trigrams and/or post-hoc probability multiplier tuning for Macro F1.