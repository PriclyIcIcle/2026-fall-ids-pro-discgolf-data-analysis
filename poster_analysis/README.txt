Code behind the poster numbers and figures (Python, pandas, scikit-learn, matplotlib).

Put the data next to the scripts (not included, check the PDGA terms before publishing it):
  mpo.csv = throws_clean.csv (MPO),  fpo.csv = throws_clean_FPO.csv (FPO)

Run order:
  1. python results.py    -> results.json, *_players.csv, *_pe.csv   (putt model on MPO and FPO, leakage check, putting vs score, persistence)
  2. python clus.py       -> *_clusters.csv                          (clustering features and principal components)
  3. python charts.py     -> figures_svg/fig_models, fig_c2, fig_stat, fig_score
  4. python clusters.py   -> figures_svg/fig_cl_mpo, fig_cl_fpo, clusters.json

Notes:
- The model is the same pipeline as HW10 (logistic regression, C=0.1, train Green Mountain + MVP Open, test Tour Championship), here also run on FPO.
- clus.py: the cluster assignments are taken from the group's own k-means figures (read from the pictures); the six features (Circle 1 and 2 make rate, OB+penalty throws per hole, birdie share, bogey-or-worse share, strokes vs par per hole) were reconstructed so that k-means (k=4) reproduces exactly the same groups. Check them against the group's clustering notebook.
- Cluster names (Birdie makers, ...) are descriptive labels added for the poster.
