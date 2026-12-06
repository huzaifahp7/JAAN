# Paper sources

`main.tex` contains the manuscript. `contributions.tex` holds the individual
contributions paragraph for the team to complete. `references.bib` contains the
literature and software references. The figure script reads the saved numerical
results and writes a vector PDF figure along with a PNG preview.

`neurips_2025.sty` comes from the
[official NeurIPS 2025 style package](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip).
The manuscript uses its preprint option and identifies the work as an AA228/CS238
course project. It does not claim conference acceptance or submission.

Build from the `jaan_pomdp` folder with `bash scripts/build_paper.sh`.

The architecture diagram uses a generated illustration styled after the proposal
figure. `figures/architecture.png` is the original image, and
`figures/architecture.pdf` packages it for the manuscript. The image-generation
prompt is saved in `figures/architecture_prompt.txt`.

The language experiment appears in the main results and in `language_appendix.tex`.
It includes the OpenRouter protocol, a controlled interpretation-error test, and
hardware and API usage details. `scripts/make_language_figures.py` regenerates
`language_table.tex` and the language figure from saved results.
