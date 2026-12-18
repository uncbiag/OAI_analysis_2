# Notebooks

Worked examples of the package, run on the knee image that comes with the test data. Each one is saved with its
outputs, so it can be read on GitHub without running it.

| Notebook | What it shows |
|---|---|
| [`FullDemo.ipynb`](FullDemo.ipynb) | The whole pipeline on one knee with `OAPipeline`, and what each step makes: segmentation, registration, thickness, the atlas map and 2D maps, the sanity checks, the settings and software versions |
| [`SegmentationDemo.ipynb`](SegmentationDemo.ipynb) | The segmentation network in detail: probability maps, masks and their checks, saving them |
| [`ComputeThicknessDemo.ipynb`](ComputeThicknessDemo.ipynb) | The default thickness method in detail: surface meshes, splitting them into inner and outer surfaces, the thickness between them, and the method of earlier versions |
| [`ProbabilityMapThicknessORMIR.ipynb`](ProbabilityMapThicknessORMIR.ipynb) | The other thickness method, from the probability map by parabolic morphology and geodesic dilations (`distance_transform`), step by step |
| [`ProjectDemo.ipynb`](ProjectDemo.ipynb) | Projects, for many cases: creating and running one, what a case keeps, provenance, statuses, and what a change of threshold or parameter redoes |

Each notebook installs the package when it runs on Colab (the badge at its top). Elsewhere, install the package
first (see [install](../docs/install.md)), and `pip install notebook` or `jupyterlab` to open them.

Without a GPU, the notebooks read the probability maps that come with the test case instead of running the
segmentation network, which takes about 15 minutes on a 4-core CPU, and register without fine-tuning uniGradICON,
which needs over 12 GB of RAM on a CPU. Their saved outputs were made on a GPU.

## Testing

The `cpu-test` workflow runs every notebook, with [nbmake](https://github.com/treebeardtech/nbmake), and fails if a
cell raises an error. To run them the same way (nbmake comes with the `dev` extra):

```
pytest --nbmake notebooks
```

After changing a notebook, or the code it shows, save it with fresh outputs, preferably on a GPU:

```
pytest --nbmake --overwrite notebooks/FullDemo.ipynb
```
