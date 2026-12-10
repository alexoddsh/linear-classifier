# Projekt LINALG SF1672

Grupp: Linear Programming 2 
- Karl Alexander Oddshammar
- Victor Colton Oddshammar
- Jakob Bergström
- Carl Kjellberg
- Rasums Willén
- Axel Ahldin


## Summary
We have constructed a linear classifier that classifies handwritten images (0 vs 1s) from the [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) dataset. 

All desired results can be found here: 

- [Project presentation](SF1672%20Grupp%202%20LP%20Presentation.pdf)
- [Summary Results](results.json)
- [Data Files](src/linear_classifier/data)
- [Output Weights](src/linear_classifier/output)

Since the math rendering on github didn't fit my taste, the actual writeup of the related mathematics/the project can be found at [WRITEUP](README_MATH.pdf)

## About the Code

Data is not tracked by git, please run:

```bash
uv run -m src.linear_classifier.data 
```

The data for labels and images will land in the [data](src/linear_classifier/data) folder and nothing else is needed.

To run the centroid method, run:

```bash
uv run -m src.linear_classifier.local_run 
```

### Under constructing, current code is messy and needs mig :(