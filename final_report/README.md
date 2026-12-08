# Final-report materials — Team 07 / T14

Use these files to write the English CVPR-format report. This folder is **not the completed report**.

1. [Writing guide and claim limits](01_report_guide/Report_Writing_Guide.txt).
2. [Complete E01–E28 experiment register](01_report_guide/Experiment_Register_E01_E28.csv).
3. [Verified CSV and LaTeX tables](02_tables/).
4. [Figures and qualitative success/failure examples](03_figures/).
5. [Camera-ready LaTeX starter](09_CVPR_camera_ready_starter/main.tex) and [authoring instructions](09_CVPR_camera_ready_starter/README.txt).
6. [Verified analysis reports](04_verified_analyses/).
7. [Submission status](SUBMISSION_STATUS.json).

The original professor guideline requires 4–6 main pages, unlimited references and at most four optional appendix pages. Use final/camera-ready mode, team number, task ID and member names. Confirm actual contributions with both teammates. The starter has prompts and does not satisfy the finished-report requirement unchanged.

## Complete data download

[Download release `final-research-2026-12-09`](https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/final-research-2026-12-09). It contains:

- `Team07_T14_CVPR_Report_Data_20261209.zip`: full original report evidence, including large prediction arrays. SHA-256: `bc565888bb50b487bf059cebc83959a751939007b254087fde97a2bff7deceaa`.
- `team07_T14_final_code.zip`: source/configuration/notebooks, compact results and a reproduction README. No datasets, checkpoints or virtual environments.
- `T14_E24_Trained_Heads_and_Lock.zip`: the three trained E24 heads and exact provenance lock, separate from the code ZIP.
- Checksums for the downloads.

To keep clones manageable, Git stores compact per-object counts, CSV/JSON/log records and sources under the repository's `research_archive/`. The full release bundle preserves the original `05_original_evidence/research_archive/` layout referred to in the writing guide. Only the full release bundle uses its original all-file hash manifest. This smaller Git folder is a different packaging view.

## Rebuild report exhibits on CPU

From the repository root:

```bash
python -m pip install numpy matplotlib
python submission/verify_report_metrics.py
python final_report/10_tools/build_report_assets.py
```

The first command installs plotting dependencies. The next two read saved result data; they do not train models or run inference. Existing qualitative figures are included. Recreating their geometry renders also requires the original point-cloud dataset, which is excluded from the code submission.

Do not put the 639 MB result archive into Overleaf. Upload only the LaTeX starter and its relative `02_tables/latex` and `03_figures` dependencies.

The original historical notes and teammate spreadsheets retain their original interpretations. The current writing guide and verified run records control final claims. E27/E28 have no qualifying candidate and no confirmation result.
