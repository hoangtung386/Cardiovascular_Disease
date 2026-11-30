# Model Card: Trustworthy CVD Risk Prediction Benchmark

> Generated automatically by Phase P8 (`python -m src.cli p8 --confirm-holdout`).
> Evaluated once on the locked 15% holdout test cohort.

## 1. Benchmark Summary & Final Holdout Evaluation
| variant | feature_set | model | calibrator | train_time_s | infer_time_s | auc | accuracy | f1 | sensitivity | specificity | brier | log_loss | ece | mce | calibration_slope | calibration_intercept | prevalence | n_events | auc_ci_low | auc_ci_high | accuracy_ci_low | accuracy_ci_high | brier_ci_low | brier_ci_high | ece_ci_low | ece_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RAW | engineered | catboost | platt | 1.990129359999628 | 0.00925404699955834 | 0.8003722924331038 | 0.7312821489807583 | 0.7171929824561404 | 0.6817228892700591 | 0.7808036564463912 | 0.1808713644896771 | 0.5417933982045754 | 0.013860200890799222 | 0.04053763460468629 | 0.9676091944425724 | 0.007589025369612067 | 0.49980948752143267 | 5247.0 | 0.7918703238643645 | 0.8087090329604784 | 0.722613831205944 | 0.7396646980377215 | 0.17689327674612956 | 0.184903323987639 | 0.012567286720542536 | 0.024741575037840146 |
| RAW | engineered | xgboost | platt | 0.33267115099988587 | 0.01467193799908273 | 0.8008500617940688 | 0.7336635549628501 | 0.7189949748743718 | 0.6817228892700591 | 0.7855646543515521 | 0.18085715744895628 | 0.5415845906824531 | 0.01139178356825045 | 0.027061694499793787 | 0.9680351639079652 | 0.0029442470187588782 | 0.49980948752143267 | 5247.0 | 0.7922923704042215 | 0.809099721065591 | 0.7250904934273195 | 0.7421413602590969 | 0.17684286636851754 | 0.184887000671557 | 0.0114357166875923 | 0.023304155485745246 |
| RAW | raw_only | catboost | platt | 1.4523507329995482 | 0.006426046000342467 | 0.8001088813997767 | 0.7321394551343113 | 0.7189686188287028 | 0.6855345911949685 | 0.7787088173681204 | 0.1808911007814688 | 0.541910809780824 | 0.013033613620457985 | 0.038512805221568525 | 0.9673385352396883 | 0.007571279515263327 | 0.49980948752143267 | 5247.0 | 0.7916227592322981 | 0.8084273183537296 | 0.7233758811202133 | 0.7405220041912746 | 0.17693907980546875 | 0.18489063690267737 | 0.01327929432186339 | 0.025548298938618832 |

## 2. Stretch Hypothesis Verification
- **C2-a Calibration Target (`ECE < 0.02`):** `0.0114` (Pass: `True`)
- **C2-b Mondrian Group Coverage Gap (`< 2.0 pp` at 90% coverage):** `1.20 pp` (Pass: `True`)
- **C1 Best Locked-Holdout AUC:** `0.8009` (compare against the honest ~0.80 ceiling, not leaky literature).

## 3. Holdout Calibration
| variant | feature_set | model | calibrator | auc | auc_ci_low | auc_ci_high | brier | brier_ci_low | brier_ci_high | log_loss | ece | ece_ci_low | ece_ci_high | mce | calibration_slope | calibration_intercept |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RAW | engineered | catboost | platt | 0.8003722924331038 | 0.7918703238643645 | 0.8087090329604784 | 0.1808713644896771 | 0.17689327674612956 | 0.184903323987639 | 0.5417933982045754 | 0.013860200890799222 | 0.012567286720542536 | 0.024741575037840146 | 0.04053763460468629 | 0.9676091944425724 | 0.007589025369612067 |
| RAW | engineered | xgboost | platt | 0.8008500617940688 | 0.7922923704042215 | 0.809099721065591 | 0.18085715744895628 | 0.17684286636851754 | 0.184887000671557 | 0.5415845906824531 | 0.01139178356825045 | 0.0114357166875923 | 0.023304155485745246 | 0.027061694499793787 | 0.9680351639079652 | 0.0029442470187588782 |
| RAW | raw_only | catboost | platt | 0.8001088813997767 | 0.7916227592322981 | 0.8084273183537296 | 0.1808911007814688 | 0.17693907980546875 | 0.18489063690267737 | 0.541910809780824 | 0.013033613620457985 | 0.01327929432186339 | 0.025548298938618832 | 0.038512805221568525 | 0.9673385352396883 | 0.007571279515263327 |

## 4. Holdout Conformal Coverage
Marginal and Mondrian prediction sets at the smallest configured coverage target. `fallback_marginal` marks groups below the minimum calibration size.
| variant | model | group_axis | group_value | target_coverage | coverage | mean_set_size | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAW | catboost | sex | marginal | 0.9 | 0.8983615926843208 | 1.4181748904553249 | marginal |
| RAW | catboost | sex | gender_1_F | 0.9 | 0.8963432615747567 | 1.4085815393689178 | group |
| RAW | catboost | sex | gender_2_M | 0.9 | 0.898815931108719 | 1.4276103336921422 | group |
| RAW | catboost | age_band | marginal | 0.9 | 0.8983615926843208 | 1.4181748904553249 | marginal |
| RAW | catboost | age_band | 45-54 | 0.9 | 0.8963657678780774 | 1.42063305978898 | group |
| RAW | catboost | age_band | 55+ | 0.9 | 0.8970057337014228 | 1.4807814822679974 | group |
| RAW | catboost | age_band | <45 | 0.9 | 0.8982939632545932 | 1.2460629921259843 | group |
| RAW | catboost | bp_group | marginal | 0.9 | 0.8983615926843208 | 1.4181748904553249 | marginal |
| RAW | catboost | bp_group | Normotensive/Elevated | 0.9 | 0.897633744855967 | 1.367283950617284 | group |
| RAW | catboost | bp_group | Stage1 | 0.9 | 0.8896396396396397 | 1.5221130221130221 | group |
| RAW | catboost | bp_group | Stage2+ | 0.9 | 0.897275204359673 | 1.3313351498637602 | group |
| RAW | xgboost | sex | marginal | 0.9 | 0.8986473614021718 | 1.4199847590017145 | marginal |
| RAW | xgboost | sex | gender_1_F | 0.9 | 0.8995871424358596 | 1.4161014450014744 | group |
| RAW | xgboost | sex | gender_2_M | 0.9 | 0.8972012917115177 | 1.4243810548977396 | group |
| RAW | xgboost | age_band | marginal | 0.9 | 0.8986473614021718 | 1.4199847590017145 | marginal |
| RAW | xgboost | age_band | 45-54 | 0.9 | 0.9001172332942555 | 1.4269636576787808 | group |
| RAW | xgboost | age_band | 55+ | 0.9 | 0.8925461881503504 | 1.478870248460395 | group |
| RAW | xgboost | age_band | <45 | 0.9 | 0.8969816272965879 | 1.227034120734908 | group |
| RAW | xgboost | bp_group | marginal | 0.9 | 0.8986473614021718 | 1.4199847590017145 | marginal |
| RAW | xgboost | bp_group | Normotensive/Elevated | 0.9 | 0.9032921810699589 | 1.3770576131687242 | group |
| RAW | xgboost | bp_group | Stage1 | 0.9 | 0.8912776412776413 | 1.5272317772317772 | group |
| RAW | xgboost | bp_group | Stage2+ | 0.9 | 0.8961852861035422 | 1.317983651226158 | group |
| RAW | catboost | sex | marginal | 0.9 | 0.8989331301200228 | 1.4218898837873881 | marginal |
| RAW | catboost | sex | gender_1_F | 0.9 | 0.8964907107048068 | 1.4119728693600708 | group |
| RAW | catboost | sex | gender_2_M | 0.9 | 0.8972012917115177 | 1.4308396124865446 | group |
| RAW | catboost | age_band | marginal | 0.9 | 0.8989331301200228 | 1.4218898837873881 | marginal |
| RAW | catboost | age_band | 45-54 | 0.9 | 0.8987104337631887 | 1.4267291910902697 | group |
| RAW | catboost | age_band | 55+ | 0.9 | 0.895519218517732 | 1.4820556381397325 | group |
| RAW | catboost | age_band | <45 | 0.9 | 0.8996062992125984 | 1.255249343832021 | group |
| RAW | catboost | bp_group | marginal | 0.9 | 0.8989331301200228 | 1.4218898837873881 | marginal |

## 5. Holdout Subgroup Audit
| group_axis | group_value | auc | ece | tpr | fpr |
| --- | --- | --- | --- | --- | --- |
| sex | gender_1_F | 0.801032239099589 | 0.01255424306712343 | 0.6777546777546778 | 0.21961932650073202 |
| sex | gender_2_M | 0.7991578014184397 | 0.02566826775242115 | 0.6888297872340425 | 0.21840958605664484 |
| age_band | 45-54 | 0.7942571369896626 | 0.019798581567621956 | 0.6074228959749085 | 0.13265306122448983 |
| age_band | 55+ | 0.7366248447647628 | 0.022984579362523717 | 0.7513927576601671 | 0.41589548176374525 |
| age_band | <45 | 0.8357505645641239 | 0.02249686486320855 | 0.5562770562770563 | 0.07062146892655363 |
| bp_group | Normotensive/Elevated | 0.7257518365472911 | 0.022253339827041144 | 0.1565040650406504 | 0.028236914600551 |
| bp_group | Stage1 | 0.7009787673890966 | 0.02091065866671088 | 0.36271906532129583 | 0.14695101632789065 |
| bp_group | Stage2+ | 0.658808624974693 | 0.03066041837015212 | 0.9808495821727019 | 0.8383458646616542 |
| sex | gender_1_F | 0.8019186306155559 | 0.019888186960281336 | 0.675972675972676 | 0.21493411420204978 |
| sex | gender_2_M | 0.7992244356371391 | 0.020586806644839126 | 0.6920212765957446 | 0.21350762527233114 |
| age_band | 45-54 | 0.7948091024177574 | 0.015728550419077593 | 0.6079456351280711 | 0.12967687074829937 |
| age_band | 55+ | 0.7371713903163539 | 0.01977620576368844 | 0.7506963788300836 | 0.40446379967338053 |
| age_band | <45 | 0.8358055942801704 | 0.024159184287743742 | 0.5584415584415584 | 0.07344632768361581 |
| bp_group | Normotensive/Elevated | 0.7248013673318552 | 0.022241879148417004 | 0.15040650406504066 | 0.023415977961432466 |
| bp_group | Stage1 | 0.7005606026527181 | 0.02263901931191742 | 0.3669676048858205 | 0.14161946017993998 |
| bp_group | Stage2+ | 0.6660219926557339 | 0.022714442031228594 | 0.979108635097493 | 0.8358395989974937 |
| sex | gender_1_F | 0.8004192357047408 | 0.012228512435970838 | 0.6825066825066826 | 0.22284040995607612 |
| sex | gender_2_M | 0.7993892828999213 | 0.023806296575341522 | 0.6909574468085107 | 0.21840958605664484 |
| age_band | 45-54 | 0.7939772092841318 | 0.020011673405119706 | 0.6105593308938839 | 0.13818027210884354 |
| age_band | 55+ | 0.7365219232338059 | 0.021146233840514665 | 0.7576601671309192 | 0.41589548176374525 |
| age_band | <45 | 0.835330708212064 | 0.027321256841524304 | 0.5476190476190477 | 0.06873822975517896 |
| bp_group | Normotensive/Elevated | 0.7280965139196847 | 0.025608120094425313 | 0.15853658536585366 | 0.02892561983471076 |
| bp_group | Stage1 | 0.700084659335541 | 0.02036558311862348 | 0.37652681890600104 | 0.15394868377207593 |
| bp_group | Stage2+ | 0.6564646731731836 | 0.02615204278939865 | 0.9784122562674095 | 0.8245614035087719 |

## 6. Clinical Utility (Net Benefit at threshold 0.20)
| model | net_benefit_model | net_benefit_all | net_benefit_none |
| --- | --- | --- | --- |
| catboost | 0.3940115577570331 | 0.3824808487918922 | 0.0 |
| catboost | 0.3871213564488474 | 0.37476185940179085 | 0.0 |
| xgboost | 0.3928073307320148 | 0.3824808487918922 | 0.0 |
| xgboost | 0.38688321585063823 | 0.37476185940179085 | 0.0 |
| catboost | 0.3929978432105822 | 0.3824808487918922 | 0.0 |
| catboost | 0.3872642408077729 | 0.37476185940179085 | 0.0 |

## 7. Global SHAP Feature Attribution (Top 10)
| rank | feature | mean_abs_shap | direction_spearman_r |
| --- | --- | --- | --- |
| 1 | ap_hi | 0.6574544700312623 | 0.889763917862961 |
| 2 | age_years | 0.3334730135349263 | 0.9671263592569468 |
| 3 | bmi | 0.2622041259727087 | 0.9705453660174324 |
| 4 | cholesterol | 0.2297986115971464 | 0.7697761910497691 |
| 5 | weight | 0.1569357673082157 | -0.7661613822442017 |
| 6 | height | 0.1459102865129204 | 0.8166539962706727 |
| 7 | map_bp | 0.1351720990749118 | 0.9237657669704712 |
| 8 | bp_stage | 0.0856213923255555 | 0.8605881906696592 |
| 9 | bp_ratio | 0.0761024395140077 | 0.8482370831209808 |
| 10 | ap_lo | 0.0662743592704128 | 0.8915544386178237 |

## 8. Intended Use, Ethics & Limitations
- **Intended Use:** Methodological benchmarking of leakage-free tabular pipelines, post-hoc calibration, and conformal prediction. **NOT for clinical diagnosis, triage, or treatment.**
- Self-reported lifestyle covariates (`smoke`, `alco`, `active`) are noisy and subject to social-desirability bias.
- Cholesterol and glucose are coarse 1/2/3 tiers; medications, HDL/LDL, HbA1c, ECG, and prior events are absent.
- Blood pressure is rounded at measurement time and contains entry errors; CLEAN removes disproportionately high-risk rows, so RAW/CLEAN must be shown side by side.
- The target `cardio` is a binary screening label, not adjudicated incident disease; label noise caps the honest AUC around 0.80.
- Conformal coverage is valid only under exchangeability; temporal or site-shift deployment invalidates the guarantee.
- Group-conditional (Mondrian) coverage may require larger prediction sets for small strata; this is a fairness/size trade-off, not a defect.
- This model is a methodological benchmark and must **not** be used for clinical diagnosis, triage, or treatment.
