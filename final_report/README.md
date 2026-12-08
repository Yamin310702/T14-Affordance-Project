# Report materials

This folder contains the data and authoring materials for the Team 07 T14 report.

| Folder | Use |
|---|---|
| [guide/](guide/) | Research narrative, claim limits and E01–E28 register |
| [tables/](tables/) | Verified CSV tables and LaTeX versions |
| [figures/](figures/) | Vector plots and selected qualitative examples |
| [analysis/](analysis/) | Verified experiment summaries |
| [cvpr_template/](cvpr_template/) | Official-style camera-ready LaTeX scaffold and bibliography |
| [teammate_analysis/](teammate_analysis/) | Original teammate spreadsheets, kept separate from canonical metrics |
| [tools/](tools/) | Report-chart and LaTeX-table generator |

Use the [writing guide](guide/Report_Writing_Guide.txt) to draft the report. The professor requires 4–6 main pages, unlimited references and at most four optional appendix pages. Include the team, task ID and member names, and confirm the real contribution paragraph. The scaffold is not a finished report.

From the repository root:

```bash
python submission/verify_report_metrics.py
python final_report/tools/build_report_assets.py
```

Compact original numerical records live in `results/`. The full historical paths cited by older records refer to the [original evidence archive](https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/final-research-2026-12-09). Historical files retain their original hashes and claims are governed by the current writing guide.

For Overleaf, use `cvpr_template/` with sibling `tables/latex/` and `figures/`, keeping their relative paths. Do not upload the large raw-evidence archive to Overleaf.

The [compact release](https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/cse-project-final-2026-12-09) provides the report-data ZIP and professor code ZIP. Datasets, checkpoints and environments are excluded from the code ZIP; trained E24 heads are a separate download.
