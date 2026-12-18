This folder contains files for the
documentation: [https://metadrive-simulator.readthedocs.io/](https://metadrive-simulator.readthedocs.io/).

## Build the documentation locally

Run these commands in the root folder of the repository:

```bash
# MetaDrive and its assets. The build runs MetaDrive code, see "Notebooks that are executed during the build".
pip install -e .
python -m metadrive.pull_asset
# Sphinx and the extensions that source/conf.py loads.
pip install -r documentation/requirements.txt

cd documentation
rm -rf build/ && make html
# or
rm -rf build/ && sphinx-build -j 4 source build
```

`make html` writes the pages to `build/html`. The `sphinx-build` command above writes them to `build`.

Read the Docs builds the published site from `.readthedocs.yaml` in the root folder. It installs
`documentation/requirements.txt` and MetaDrive, downloads the assets with `python -m metadrive.pull_asset`, and then
runs Sphinx with `documentation/source/conf.py`.

Add `-b linkcheck` to the `sphinx-build` command to check links. Some cross-referenced links might be reported as
broken in the result, which is expected. This tool can only check some external links. To check cross-references,
use a tool like `linkchecker`.

## Cross-Reference

### How to reference a section of an `.ipynb` file in an RST file?

Supposing you want to reference a section called `TopDownObservation` in `obs.ipynb`, use

```
`TopDownObservation <obs.html#topdownobservation>`_
```

### How to reference a section of an `.rst` file in an `.ipynb` file?

Supposing you have a section called `Install MetaDrive` in `install.rst`, use

```
 <a href="install.html#install-metadrive">Install MetaDrive</a>
```

### How to reference a section of an `.ipynb` file in an `.ipynb` file?

Supposing you have a section called `Top-down Renderer` in `top_down_render.ipynb`, use

```
 <a href="top_down_render.html#top-down-renderer">Top-down Renderer</a>
 
 or
 
 [Top-down Renderer](top_down_render.ipynb)
```

The second way can not refer to subtitle.

## Notebooks that are executed during the build

`source/conf.py` sets `nb_execution_mode = 'off'`. With this setting, the build does not run a notebook. The page
shows the outputs that are stored in the `.ipynb` file.

A notebook can override this setting in its own file metadata. To list the notebooks that do, run
`grep -l execution_mode source/*.ipynb` in this folder. The build runs a notebook whose mode is `force` every time.
It runs a notebook whose mode is `auto` when at least one of its code cells has no stored output. This is why the
build needs MetaDrive and the assets. A notebook that creates a camera sensor needs an OpenGL context when it is
executed. On a machine without a display, see the section "Servers and other machines without a display" in
`source/install.rst`.

### Execute a whole notebook on every build

To execute a notebook and generate its outputs every time the documentation is built, set in the file metadata:

```python
{
    "mystnb": {
        "execution_mode": "force"
    }
}
```

For more details, see: https://myst-nb.readthedocs.io/en/latest/configuration.html

### Execute only some cells of a notebook

If you only want to execute some cells, first set in the file metadata:

```python
{
    "mystnb": {
        "execution_mode": "auto"
    }
}
```

Then mark every cell that you do not want to run with this cell tag:

```python
{"tags": ["skip-execution"]}
```

The CI job `test_doc_code` in `.github/workflows/main.yml` is separate from the build. It executes every notebook
in `source/` with `pytest --nbmake`, whatever the execution mode of the notebook is. It also skips the cells tagged
`skip-execution`.

## The Colab badge is added by the build

`source/conf.py` runs a small function every time Sphinx starts, for example with `make html`. The function opens
every `.ipynb` file in `source/` and its subfolders. The first cell of each notebook must be a Markdown cell,
otherwise the build stops with an assertion error. If the first cell does not contain the word `colab`, the function
inserts an "Open In Colab" badge after the first line of that cell and saves the notebook. The first line must end
with a line break. Without one, the badge is inserted before the last character of the line. The badge links to the
notebook with the same file name in `documentation/source/` on the `main` branch of `metadriverse/metadrive`.

So after a build, git shows every notebook that had no badge as modified. This happens for a notebook that you added.
Please commit that change as well.
