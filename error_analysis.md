# Error Analysis

## Observed Errors

The initial TF-IDF based model may produce incorrect or incomplete tags when:

1. A blog uses terminology that was not present in the training dataset.
2. A single article belongs to multiple technical categories.
3. The article contains very little information.
4. Different tags use similar terminology.
5. The training dataset is small.

## Examples

### False Positive

A blog may mention Python briefly but primarily discuss web development.
The model may incorrectly assign Python as a tag because Python-related
keywords have strong TF-IDF weights.

### False Negative

A blog may discuss machine learning concepts without using obvious
machine-learning keywords. The model may fail to assign the Machine Learning
tag.

## Improvements

Possible improvements include:

- Increasing the size of the training dataset.
- Using semantic embeddings.
- Using transformer-based language models.
- Tuning classification thresholds.
- Improving the tag taxonomy.
- Adding human/editor review.
- Removing duplicate or noisy training examples.