# 027 正式实验结果总览（`RESULTS.md`）

> **协议**：40 文件 × 300 窗 = 12,000 窗（`train=20`, `calib=5`, `test=5`, 探索性 `test_ood=10`）。评估波形分支：`W_A: 027\outputs\formal_20261210\A, W_B_last: 027\outputs\formal_20261210\B_last, W_C_lambda_2: 027\outputs\formal_20261210\C_lambda_2`。`test` 与 `test_ood` 仅用于只读评价。

## 1. 027-D 物理分支专项比较 (`D0` vs `D1` vs `D2`)

| split | module | coarse_acc | coarse_nll | g1_to_g2_fn | g2_to_g1_fp | g1_acc | g1_macro_f1 | wear_recall | broken_recall | wear_precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source_oof | D0_P5_restricted | 0.9797 | 0.0494 | 107.0 | 15.0 | nan | nan | nan | nan | nan |
| source_oof | D1_Pcoarse_nat | 0.972 | 0.0703 | 148.0 | 20.0 | nan | nan | nan | nan | nan |
| source_oof | D1_Pcoarse_bal | 0.9705 | 0.0752 | 164.0 | 13.0 | nan | nan | nan | nan | nan |
| source_oof | D0_P5_tooth3 | nan | nan | nan | nan | 0.9881 | 0.9881 | 0.985 | 0.9792 | 0.9793 |
| source_oof | D1_Ptooth3 | nan | nan | nan | nan | 0.9853 | 0.9853 | 0.97 | 0.9858 | 0.9856 |
| source_oof | D2_twostage | nan | nan | nan | nan | 0.9897 | 0.9897 | 0.9775 | 0.9917 | 0.9915 |
| calib | D0_P5_restricted | 0.9493 | 0.1304 | 71.0 | 5.0 | nan | nan | nan | nan | nan |
| calib | D1_Pcoarse_nat | 0.9407 | 0.1193 | 89.0 | 0.0 | nan | nan | nan | nan | nan |
| calib | D1_Pcoarse_bal | 0.9307 | 0.1381 | 104.0 | 0.0 | nan | nan | nan | nan | nan |
| calib | D0_P5_tooth3 | nan | nan | nan | nan | 0.7256 | 0.6696 | 0.1767 | 1.0 | 1.0 |
| calib | D1_Ptooth3 | nan | nan | nan | nan | 0.6733 | 0.5717 | 0.0233 | 1.0 | 1.0 |
| calib | D2_twostage | nan | nan | nan | nan | 0.7156 | 0.6522 | 0.1467 | 1.0 | 1.0 |
| test | D0_P5_restricted | 0.9773 | 0.0616 | 18.0 | 16.0 | nan | nan | nan | nan | nan |
| test | D1_Pcoarse_nat | 0.994 | 0.0269 | 8.0 | 1.0 | nan | nan | nan | nan | nan |
| test | D1_Pcoarse_bal | 0.992 | 0.0298 | 12.0 | 0.0 | nan | nan | nan | nan | nan |
| test | D0_P5_tooth3 | nan | nan | nan | nan | 0.8033 | 0.7829 | 0.41 | 1.0 | 1.0 |
| test | D1_Ptooth3 | nan | nan | nan | nan | 0.7733 | 0.7453 | 0.33 | 1.0 | 1.0 |
| test | D2_twostage | nan | nan | nan | nan | 0.83 | 0.8186 | 0.4933 | 1.0 | 1.0 |
| test_ood | D0_P5_restricted | 0.9897 | 0.0408 | 19.0 | 12.0 | nan | nan | nan | nan | nan |
| test_ood | D1_Pcoarse_nat | 0.997 | 0.0175 | 8.0 | 1.0 | nan | nan | nan | nan | nan |
| test_ood | D1_Pcoarse_bal | 0.9967 | 0.0183 | 9.0 | 1.0 | nan | nan | nan | nan | nan |
| test_ood | D0_P5_tooth3 | nan | nan | nan | nan | 0.8561 | 0.8488 | 0.5683 | 1.0 | 1.0 |
| test_ood | D1_Ptooth3 | nan | nan | nan | nan | 0.8156 | 0.8003 | 0.4467 | 1.0 | 1.0 |
| test_ood | D2_twostage | nan | nan | nan | nan | 0.87 | 0.8649 | 0.61 | 1.0 | 1.0 |

## 2. 027-E 全链路五分类与基线对照（含 `024/E2`, `024/E2b`）

| split | model | window_acc | macro_f1 | file_vote_correct | file_prob_correct | healthy_recall | broken_recall | missing_tooth_recall | root_crack_recall | wear_recall | wear_precision | broken_harm | ece | nll | temperature | g1_mass_preT | g1_mass_postT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source_oof | 024_E2 | 0.9748 | 0.9746 | 20/20 | 20/20 | 0.9867 | 0.9025 | 1.0 | 1.0 | 0.985 | 0.9809 | 117 | 0.1196 | 0.1853 | 2.2137 | 0.5848 | 0.5978 |
| calib | 024_E2 | 0.796 | 0.7538 | 4/5 | 4/5 | 0.9833 | 0.87 | 1.0 | 0.99 | 0.1367 | 1.0 | 39 | 0.0669 | 0.5161 | 2.2137 | 0.5384 | 0.5349 |
| test | 024_E2 | 0.8593 | 0.8491 | 4/5 | 4/5 | 0.95 | 0.9433 | 1.0 | 0.9967 | 0.4067 | 1.0 | 17 | 0.0791 | 0.3801 | 2.2137 | 0.592 | 0.5945 |
| test_ood | 024_E2 | 0.8773 | 0.8737 | 9/10 | 9/10 | 0.855 | 0.9683 | 1.0 | 0.9967 | 0.5667 | 1.0 | 19 | 0.0886 | 0.3719 | 2.2137 | 0.5973 | 0.6039 |
| source_oof | 024_E2b | 0.9757 | 0.9755 | 20/20 | 20/20 | 0.9867 | 0.9142 | 1.0 | 1.0 | 0.9775 | 0.9915 | 103 | 0.1138 | 0.1772 | 2.153 | 0.5848 | 0.5946 |
| calib | 024_E2b | 0.7933 | 0.749 | 4/5 | 4/5 | 0.9833 | 0.87 | 1.0 | 0.99 | 0.1233 | 1.0 | 39 | 0.0699 | 0.5125 | 2.153 | 0.5384 | 0.5344 |
| test | 024_E2b | 0.8727 | 0.8658 | 4/5 | 4/5 | 0.95 | 0.9433 | 1.0 | 0.9967 | 0.4733 | 1.0 | 17 | 0.0921 | 0.3523 | 2.153 | 0.592 | 0.5935 |
| test_ood | 024_E2b | 0.8853 | 0.8828 | 10/10 | 10/10 | 0.855 | 0.9683 | 1.0 | 0.9967 | 0.6067 | 1.0 | 19 | 0.0959 | 0.3556 | 2.153 | 0.5973 | 0.6019 |
| source_oof | E_D0_soft_W_A | 0.9738 | 0.9736 | 20/20 | 20/20 | 0.9875 | 0.8967 | 1.0 | 1.0 | 0.985 | 0.9809 | 124 | 0.0966 | 0.1591 | 1.94 | 0.5848 | 0.593 |
| calib | E_D0_soft_W_A | 0.7867 | 0.744 | 4/5 | 4/5 | 0.9833 | 0.8867 | 1.0 | 0.9267 | 0.1367 | 1.0 | 34 | 0.0532 | 0.5571 | 1.94 | 0.5384 | 0.5239 |
| test | E_D0_soft_W_A | 0.8593 | 0.8491 | 4/5 | 4/5 | 0.95 | 0.9433 | 1.0 | 0.9967 | 0.4067 | 1.0 | 17 | 0.0675 | 0.3716 | 1.94 | 0.592 | 0.5888 |
| test_ood | E_D0_soft_W_A | 0.9003 | 0.8968 | 9/10 | 9/10 | 0.97 | 0.9683 | 1.0 | 0.9967 | 0.5667 | 1.0 | 19 | 0.0924 | 0.3151 | 1.94 | 0.5973 | 0.5983 |
| source_oof | E_D1_soft_W_A | 0.9643 | 0.9641 | 20/20 | 20/20 | 0.9842 | 0.8675 | 1.0 | 1.0 | 0.97 | 0.9856 | 159 | 0.1535 | 0.2442 | 2.5832 | 0.5854 | 0.5994 |
| calib | E_D1_soft_W_A | 0.7413 | 0.682 | 4/5 | 4/5 | 1.0 | 0.7633 | 0.9967 | 0.9267 | 0.02 | 1.0 | 71 | 0.0889 | 0.6287 | 2.5832 | 0.529 | 0.4998 |
| test | E_D1_soft_W_A | 0.858 | 0.8415 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.99 | 1.0 | 0.33 | 1.0 | 8 | 0.1105 | 0.3836 | 2.5832 | 0.5879 | 0.5792 |
| test_ood | E_D1_soft_W_A | 0.8843 | 0.8753 | 9/10 | 9/10 | 0.9883 | 0.9867 | 1.0 | 1.0 | 0.4467 | 1.0 | 8 | 0.1119 | 0.3583 | 2.5832 | 0.5963 | 0.5956 |
| source_oof | E_D1_hard_W_A | 0.9632 | 0.9629 | 20/20 | 20/20 | 0.9833 | 0.8625 | 1.0 | 1.0 | 0.97 | 0.9856 | 165 | 0.2871 | 0.531 | 6.1893 | 0.5787 | 0.5816 |
| calib | E_D1_hard_W_A | 0.7327 | 0.6736 | 4/5 | 4/5 | 1.0 | 0.72 | 0.9967 | 0.9267 | 0.02 | 1.0 | 84 | 0.2127 | 0.8037 | 6.1893 | 0.5407 | 0.544 |
| test | E_D1_hard_W_A | 0.858 | 0.8415 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.99 | 1.0 | 0.33 | 1.0 | 8 | 0.2346 | 0.5111 | 6.1893 | 0.5953 | 0.5977 |
| test_ood | E_D1_hard_W_A | 0.8843 | 0.8753 | 9/10 | 9/10 | 0.9883 | 0.9867 | 1.0 | 1.0 | 0.4467 | 1.0 | 8 | 0.2467 | 0.5137 | 6.1893 | 0.5977 | 0.5997 |
| source_oof | E_D2_soft_W_A | 0.9672 | 0.967 | 20/20 | 20/20 | 0.985 | 0.8733 | 1.0 | 1.0 | 0.9775 | 0.9915 | 152 | 0.1098 | 0.1887 | 2.0651 | 0.5854 | 0.5982 |
| calib | E_D2_soft_W_A | 0.766 | 0.7289 | 4/5 | 4/5 | 1.0 | 0.7633 | 1.0 | 0.9267 | 0.14 | 1.0 | 71 | 0.0926 | 0.5052 | 2.0651 | 0.529 | 0.5067 |
| test | E_D2_soft_W_A | 0.892 | 0.8854 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.9967 | 1.0 | 0.4933 | 1.0 | 8 | 0.0676 | 0.2836 | 2.0651 | 0.5879 | 0.5808 |
| test_ood | E_D2_soft_W_A | 0.917 | 0.914 | 10/10 | 10/10 | 0.9883 | 0.9867 | 1.0 | 1.0 | 0.61 | 1.0 | 8 | 0.0991 | 0.2723 | 2.0651 | 0.5963 | 0.5959 |
| source_oof | E_D1_soft_W_B_last | 0.964 | 0.9637 | 20/20 | 20/20 | 0.9842 | 0.8658 | 1.0 | 1.0 | 0.97 | 0.9856 | 161 | 0.1903 | 0.2903 | 3.161 | 0.5854 | 0.6092 |
| calib | E_D1_soft_W_B_last | 0.722 | 0.6632 | 4/5 | 4/5 | 1.0 | 0.7267 | 0.9967 | 0.8667 | 0.02 | 1.0 | 82 | 0.1037 | 0.6149 | 3.161 | 0.529 | 0.5115 |
| test | E_D1_soft_W_B_last | 0.858 | 0.8415 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.99 | 1.0 | 0.33 | 1.0 | 8 | 0.1293 | 0.4045 | 3.161 | 0.5879 | 0.5876 |
| test_ood | E_D1_soft_W_B_last | 0.885 | 0.876 | 9/10 | 9/10 | 0.9917 | 0.9867 | 1.0 | 1.0 | 0.4467 | 1.0 | 8 | 0.1422 | 0.3743 | 3.161 | 0.5963 | 0.6054 |
| source_oof | E_D1_hard_W_B_last | 0.9632 | 0.9629 | 20/20 | 20/20 | 0.9833 | 0.8625 | 1.0 | 1.0 | 0.97 | 0.9856 | 165 | 0.244 | 0.4761 | 6.5784 | 0.5787 | 0.5852 |
| calib | E_D1_hard_W_B_last | 0.7207 | 0.6619 | 4/5 | 4/5 | 1.0 | 0.72 | 0.9967 | 0.8667 | 0.02 | 1.0 | 84 | 0.1158 | 0.7261 | 6.5784 | 0.5407 | 0.5483 |
| test | E_D1_hard_W_B_last | 0.858 | 0.8415 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.99 | 1.0 | 0.33 | 1.0 | 8 | 0.1817 | 0.4466 | 6.5784 | 0.5953 | 0.6015 |
| test_ood | E_D1_hard_W_B_last | 0.885 | 0.876 | 9/10 | 9/10 | 0.9917 | 0.9867 | 1.0 | 1.0 | 0.4467 | 1.0 | 8 | 0.1908 | 0.445 | 6.5784 | 0.5977 | 0.6035 |
| source_oof | E_D2_soft_W_B_last | 0.9668 | 0.9666 | 20/20 | 20/20 | 0.985 | 0.8717 | 1.0 | 1.0 | 0.9775 | 0.9915 | 154 | 0.1492 | 0.2346 | 2.5545 | 0.5854 | 0.6071 |
| calib | E_D2_soft_W_B_last | 0.7467 | 0.71 | 4/5 | 4/5 | 1.0 | 0.7267 | 1.0 | 0.8667 | 0.14 | 1.0 | 82 | 0.0833 | 0.5168 | 2.5545 | 0.529 | 0.5128 |
| test | E_D2_soft_W_B_last | 0.892 | 0.8854 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.9967 | 1.0 | 0.4933 | 1.0 | 8 | 0.1005 | 0.3154 | 2.5545 | 0.5879 | 0.5851 |
| test_ood | E_D2_soft_W_B_last | 0.9177 | 0.9147 | 10/10 | 10/10 | 0.9917 | 0.9867 | 1.0 | 1.0 | 0.61 | 1.0 | 8 | 0.1262 | 0.298 | 2.5545 | 0.5963 | 0.6021 |
| source_oof | E_D1_soft_W_C_lambda_2 | 0.9648 | 0.9645 | 20/20 | 20/20 | 0.9842 | 0.87 | 1.0 | 1.0 | 0.97 | 0.9856 | 156 | 0.1758 | 0.271 | 2.9954 | 0.5854 | 0.6086 |
| calib | E_D1_soft_W_C_lambda_2 | 0.7427 | 0.6835 | 4/5 | 4/5 | 1.0 | 0.7467 | 0.9967 | 0.95 | 0.02 | 1.0 | 76 | 0.0966 | 0.5884 | 2.9954 | 0.529 | 0.508 |
| test | E_D1_soft_W_C_lambda_2 | 0.858 | 0.8415 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.99 | 1.0 | 0.33 | 1.0 | 8 | 0.1189 | 0.3897 | 2.9954 | 0.5879 | 0.5874 |
| test_ood | E_D1_soft_W_C_lambda_2 | 0.8823 | 0.8733 | 9/10 | 9/10 | 0.9783 | 0.9867 | 1.0 | 1.0 | 0.4467 | 1.0 | 8 | 0.1251 | 0.3683 | 2.9954 | 0.5963 | 0.604 |
| source_oof | E_D1_hard_W_C_lambda_2 | 0.9632 | 0.9628 | 20/20 | 20/20 | 0.9833 | 0.8625 | 1.0 | 1.0 | 0.97 | 0.9856 | 165 | 0.2395 | 0.4711 | 6.6516 | 0.5787 | 0.5859 |
| calib | E_D1_hard_W_C_lambda_2 | 0.7373 | 0.6783 | 4/5 | 4/5 | 1.0 | 0.72 | 0.9967 | 0.95 | 0.02 | 1.0 | 84 | 0.1312 | 0.7007 | 6.6516 | 0.5407 | 0.5491 |
| test | E_D1_hard_W_C_lambda_2 | 0.858 | 0.8415 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.99 | 1.0 | 0.33 | 1.0 | 8 | 0.174 | 0.4389 | 6.6516 | 0.5953 | 0.6023 |
| test_ood | E_D1_hard_W_C_lambda_2 | 0.8823 | 0.8733 | 9/10 | 9/10 | 0.9783 | 0.9867 | 1.0 | 1.0 | 0.4467 | 1.0 | 8 | 0.1916 | 0.4528 | 6.6516 | 0.5977 | 0.6037 |
| source_oof | E_D2_soft_W_C_lambda_2 | 0.9677 | 0.9674 | 20/20 | 20/20 | 0.985 | 0.8758 | 1.0 | 1.0 | 0.9775 | 0.9915 | 149 | 0.1293 | 0.21 | 2.3418 | 0.5854 | 0.6046 |
| calib | E_D2_soft_W_C_lambda_2 | 0.7673 | 0.7303 | 4/5 | 4/5 | 1.0 | 0.7467 | 1.0 | 0.95 | 0.14 | 1.0 | 76 | 0.0824 | 0.4822 | 2.3418 | 0.529 | 0.5101 |
| test | E_D2_soft_W_C_lambda_2 | 0.892 | 0.8854 | 4/5 | 4/5 | 0.9967 | 0.9733 | 0.9967 | 1.0 | 0.4933 | 1.0 | 8 | 0.0801 | 0.2948 | 2.3418 | 0.5879 | 0.5845 |
| test_ood | E_D2_soft_W_C_lambda_2 | 0.915 | 0.912 | 10/10 | 10/10 | 0.9783 | 0.9867 | 1.0 | 1.0 | 0.61 | 1.0 | 8 | 0.1076 | 0.285 | 2.3418 | 0.5963 | 0.6002 |

## 3. 粗分类误差传播审计 (`Soft` vs `Hard`)

| wave_tag | split | g1_to_g2 | g2_to_g1 | soft_recovers_coarse_error | hard_recovers_coarse_error |
| --- | --- | --- | --- | --- | --- |
| W_A | source_oof | 148 | 20 | 7 | 0 |
| W_A | calib | 89 | 0 | 13 | 0 |
| W_A | test | 8 | 1 | 0 | 0 |
| W_A | test_ood | 8 | 1 | 0 | 0 |
| W_B_last | source_oof | 148 | 20 | 5 | 0 |
| W_B_last | calib | 89 | 0 | 2 | 0 |
| W_B_last | test | 8 | 1 | 0 | 0 |
| W_B_last | test_ood | 8 | 1 | 0 | 0 |
| W_C_lambda_2 | source_oof | 148 | 20 | 10 | 0 |
| W_C_lambda_2 | calib | 89 | 0 | 8 | 0 |
| W_C_lambda_2 | test | 8 | 1 | 0 | 0 |
| W_C_lambda_2 | test_ood | 8 | 1 | 0 | 0 |

## 4. 记录级智能体决策汇总 (`test` & 探索性 `test_ood`)

| model | split | policy | rec_acc_B | coverage | n_accepted | n_errors | sel_risk | policy_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 024_E2 | test | policy_cost_conf | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| 024_E2 | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| 024_E2 | test_ood | policy_cost_conf | 0.9 | 0.6 | 6 | 0 | 0.0 | 0.6 |
| 024_E2 | test_ood | policy_maxp_rule | 0.9 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| 024_E2b | test | policy_cost_conf | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| 024_E2b | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| 024_E2b | test_ood | policy_cost_conf | 1.0 | 0.6 | 6 | 0 | 0.0 | 0.6 |
| 024_E2b | test_ood | policy_maxp_rule | 1.0 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D0_soft_W_A | test | policy_cost_conf | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D0_soft_W_A | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D0_soft_W_A | test_ood | policy_cost_conf | 0.9 | 0.6 | 6 | 0 | 0.0 | 0.6 |
| E_D0_soft_W_A | test_ood | policy_maxp_rule | 0.9 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D1_soft_W_A | test | policy_cost_conf | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D1_soft_W_A | test | policy_maxp_rule | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D1_soft_W_A | test_ood | policy_cost_conf | 0.9 | 0.4 | 4 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_A | test_ood | policy_maxp_rule | 0.9 | 0.4 | 4 | 0 | 0.0 | 0.9 |
| E_D1_hard_W_A | test | policy_cost_conf | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D1_hard_W_A | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D1_hard_W_A | test_ood | policy_cost_conf | 0.9 | 0.4 | 4 | 0 | 0.0 | 0.9 |
| E_D1_hard_W_A | test_ood | policy_maxp_rule | 0.9 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_A | test | policy_cost_conf | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D2_soft_W_A | test | policy_maxp_rule | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D2_soft_W_A | test_ood | policy_cost_conf | 1.0 | 0.3 | 3 | 0 | 0.0 | 1.05 |
| E_D2_soft_W_A | test_ood | policy_maxp_rule | 1.0 | 0.3 | 3 | 0 | 0.0 | 1.05 |
| E_D1_soft_W_B_last | test | policy_cost_conf | 0.8 | 0.4 | 2 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_B_last | test | policy_maxp_rule | 0.8 | 0.4 | 2 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_B_last | test_ood | policy_cost_conf | 0.9 | 0.4 | 4 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_B_last | test_ood | policy_maxp_rule | 0.9 | 0.5 | 5 | 0 | 0.0 | 0.75 |
| E_D1_hard_W_B_last | test | policy_cost_conf | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D1_hard_W_B_last | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D1_hard_W_B_last | test_ood | policy_cost_conf | 0.9 | 0.6 | 6 | 0 | 0.0 | 0.6 |
| E_D1_hard_W_B_last | test_ood | policy_maxp_rule | 0.9 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_B_last | test | policy_cost_conf | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_B_last | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_B_last | test_ood | policy_cost_conf | 1.0 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_B_last | test_ood | policy_maxp_rule | 1.0 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D1_soft_W_C_lambda_2 | test | policy_cost_conf | 0.8 | 0.4 | 2 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_C_lambda_2 | test | policy_maxp_rule | 0.8 | 0.4 | 2 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_C_lambda_2 | test_ood | policy_cost_conf | 0.9 | 0.4 | 4 | 0 | 0.0 | 0.9 |
| E_D1_soft_W_C_lambda_2 | test_ood | policy_maxp_rule | 0.9 | 0.4 | 4 | 0 | 0.0 | 0.9 |
| E_D1_hard_W_C_lambda_2 | test | policy_cost_conf | 0.8 | 0.6 | 3 | 0 | 0.0 | 0.6 |
| E_D1_hard_W_C_lambda_2 | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D1_hard_W_C_lambda_2 | test_ood | policy_cost_conf | 0.9 | 0.6 | 6 | 0 | 0.0 | 0.6 |
| E_D1_hard_W_C_lambda_2 | test_ood | policy_maxp_rule | 0.9 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_C_lambda_2 | test | policy_cost_conf | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_C_lambda_2 | test | policy_maxp_rule | 0.8 | 0.8 | 4 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_C_lambda_2 | test_ood | policy_cost_conf | 1.0 | 0.8 | 8 | 0 | 0.0 | 0.3 |
| E_D2_soft_W_C_lambda_2 | test_ood | policy_maxp_rule | 1.0 | 0.8 | 8 | 0 | 0.0 | 0.3 |
