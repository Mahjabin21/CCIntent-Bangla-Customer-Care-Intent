# Bangla Customer Care Intent Classification: classical results (v3), index

Same numbers as bcci_results_v3.zip; only folders and headers changed (the pandas index column was removed or named).

| Folder | Files | Goes into the report |
|---|---|---|
| 01_data_and_splits | bcci_frozen_splits, bcci_masked_release, template_grouping, leakage_audit, slot_leakage, test_effective_size | Dataset section: Table 1 (dataset and splits), Table 2 (leakage audit) |
| 02_annotation_quality | kappa, mixed_label_templates, privacy_scan | Dataset section: Table 3 (agreement), label-noise and privacy paragraphs |
| 03_model_selection | preprocessing_ablation, validation_selection, word2vec_validation, keyword_rules | Method section: Table 4 (ablation), baselines |
| 04_main_results | repeated_grouped_cv, cv_paired_tests, test_results, test_reliability | Results section: Table 5 (headline CV), Table 6 (frozen test + CIs) |
| 05_error_analysis | test_errors | Error-analysis section |

results.json: machine-readable copy of the headline numbers (split, selected config, CV, paired tests, CIs).
