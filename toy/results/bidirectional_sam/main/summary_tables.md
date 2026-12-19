### Directional sharpness on d_R (held-out batch, analytic frozen tau=0.7 target, rho_eval=0.05), mean over 5 seeds

```
                         L0  dL_minus  dL_plus  dirsharp_max  dirsharp_std  dR_curv_hvp  dR_curv_std  grad_dot_dR  norm_grad_V_R
cond          method                                                                                                            
main_p033_L10 adam   0.5174   0.09992  0.04936       0.09992      0.008068        54.19        10.23     0.007144          9.119
              sam    0.5215  0.004141  0.02913       0.02913      0.002357        11.37       0.7114       0.3069          5.643
              up      2.442      1.23  -0.8991          1.23       0.06424        130.6        6.057       -21.21          11.94
              bidir  0.5319  -0.01321  0.03642       0.03642      0.003087        9.076       0.7924       0.5082          5.512
fav_p080_L10  adam   0.5411   0.05981  0.02359       0.05981       0.00411        29.57        8.586      -0.1128          4.907
              sam    0.5421  0.008399   0.0131        0.0131      0.001138        7.757       0.4645      0.07368          2.879
              up      1.174    0.4811  -0.3265        0.4811       0.04186        58.71        4.421        -8.03          6.408
              bidir  0.5446 5.127e-05  0.01261       0.01261      0.001859         4.98       0.4945       0.1305          2.807
```

### Value rank and distortion (clean final model)

```
                        V_R    V_D    gap  gap_std  gap_true  gap_err  n_correct_rank   V_D_err  det_max_err
cond          method                                                                                        
main_p033_L10 adam   -4.715 -4.999 0.2843   0.0425     -1.36    1.644               0  0.001172     0.007974
              sam    -4.582  -4.89 0.3083   0.0389     -1.36    1.668               0      0.11       0.2316
              up     -6.971 -6.462 -0.509  0.08032     -1.36    0.851               5    -1.462        3.582
              bidir  -4.471 -4.791 0.3207  0.03984     -1.36    1.681               0    0.2087       0.4525
fav_p080_L10  adam   -1.773 -4.999  3.226 0.009022       2.4    0.826               5 0.0009234     0.005305
              sam    -1.747 -4.898  3.152 0.005705       2.4   0.7516               5    0.1017       0.2189
              up     -2.356 -6.272  3.916  0.05439       2.4    1.516               5    -1.272        3.061
              bidir  -1.721 -4.822  3.101 0.004323       2.4   0.7009               5    0.1776       0.3898
```

### Actor (beta=3, clip 100): P(R), greedy, expected arrival time

```
                        P_R  P_R_min  P_R_max  n_greedy_R  T_stoch  T_opt  any_clipped
cond          method                                                                  
main_p033_L10 adam   0.7006   0.6719   0.7402           5    6.953      6        False
              sam    0.7156   0.6903   0.7508           5    6.973      6        False
              up      0.296   0.2693   0.3504           0    6.403      6         True
              bidir  0.7231   0.6955   0.7579           5    6.983      6        False
fav_p080_L10  adam   0.9998   0.9998   0.9998           5    3.601    3.6         True
              sam    0.9997   0.9997   0.9997           5    3.601    3.6         True
              up     0.9998   0.9998   0.9998           5      3.6    3.6         True
              bidir  0.9997   0.9997   0.9997           5    3.601    3.6         True
```

### Actor P(R) vs normalised clipped-weight theory

```
               max_abs_err
cond                      
fav_p080_L10     3.151e-05
main_p033_L10    3.671e-07
```

### Bidirectional vs baselines, paired by seed

```
                                                    bidir     base  diff_mean   diff_min   diff_max  n_bidir_lower
cond          metric                comparison                                                                    
main_p033_L10 dirsharp_max          bidir_vs_adam 0.03642  0.09992   -0.06351   -0.07371    -0.0498              5
                                    bidir_vs_sam  0.03642  0.02913   0.007288   0.005426   0.009959              0
                                    bidir_vs_up   0.03642     1.23     -1.193     -1.303     -1.138              5
              dR_curv_hvp           bidir_vs_adam   9.076    54.19     -45.12     -55.76     -34.42              5
                                    bidir_vs_sam    9.076    11.37     -2.291     -2.479       -2.1              5
                                    bidir_vs_up     9.076    130.6     -121.5       -131     -117.3              5
              det_max_abs_err       bidir_vs_adam  0.4525 0.007974     0.4446     0.4176     0.4867              0
                                    bidir_vs_sam   0.4525   0.2316     0.2209     0.2016     0.2437              0
                                    bidir_vs_up    0.4525    3.582     -3.129     -3.307     -3.009              5
              gap                   bidir_vs_adam  0.3207   0.2843    0.03644    0.02508    0.04664              0
                                    bidir_vs_sam   0.3207   0.3083    0.01241   0.007993     0.0194              0
                                    bidir_vs_up    0.3207   -0.509     0.8298     0.7565     0.8746              0
              actor_P_R             bidir_vs_adam  0.7231   0.7006    0.02243    0.01536    0.02838              0
                                    bidir_vs_sam   0.7231   0.7156   0.007478   0.005102    0.01184              0
                                    bidir_vs_up    0.7231    0.296     0.4271     0.4075      0.444              0
              T_expected_stochastic bidir_vs_adam   6.983    6.953    0.03051    0.02089     0.0386              0
                                    bidir_vs_sam    6.983    6.973    0.01017   0.006939     0.0161              0
                                    bidir_vs_up     6.983    6.403     0.5808     0.5542     0.6039              0
fav_p080_L10  dirsharp_max          bidir_vs_adam 0.01261  0.05981    -0.0472   -0.05142   -0.04234              5
                                    bidir_vs_sam  0.01261   0.0131 -0.0004911  -0.001489  0.0006328              4
                                    bidir_vs_up   0.01261   0.4811    -0.4685     -0.536    -0.4299              5
              dR_curv_hvp           bidir_vs_adam    4.98    29.57     -24.59     -37.77     -16.43              5
                                    bidir_vs_sam     4.98    7.757     -2.777     -3.064     -2.622              5
                                    bidir_vs_up      4.98    58.71     -53.73     -60.26     -49.03              5
              det_max_abs_err       bidir_vs_adam  0.3898 0.005305     0.3845      0.356     0.4237              0
                                    bidir_vs_sam   0.3898   0.2189     0.1709     0.1582     0.1979              0
                                    bidir_vs_up    0.3898    3.061     -2.671     -2.873     -2.471              5
              gap                   bidir_vs_adam   3.101    3.226     -0.125    -0.1398    -0.1148              5
                                    bidir_vs_sam    3.101    3.152    -0.0507   -0.05718   -0.04862              5
                                    bidir_vs_up     3.101    3.916    -0.8147    -0.9104    -0.7684              5
              actor_P_R             bidir_vs_adam  0.9997   0.9998 -6.552e-05  -7.17e-05 -5.668e-05              5
                                    bidir_vs_sam   0.9997   0.9997 -2.935e-05 -3.129e-05 -2.784e-05              5
                                    bidir_vs_up    0.9997   0.9998 -0.0001358 -0.0001507 -0.0001252              5
              T_expected_stochastic bidir_vs_adam   3.601    3.601  0.0001572   0.000136  0.0001721              0
                                    bidir_vs_sam    3.601    3.601  7.044e-05   6.68e-05   7.51e-05              0
                                    bidir_vs_up     3.601      3.6   0.000326  0.0003006  0.0003616              0
```

### Position chosen by the 3-point max (fraction of all 20k steps) and ties

```
                    frac_minus  frac_zero  frac_plus  n_exact_ties  n_near_ties_1e7  n_zero_norm
cond          seed                                                                              
main_p033_L10 0         0.4188          0     0.5813             0                0            0
              1         0.4194          0     0.5806             0                0            0
              2         0.4124          0     0.5876             0                0            0
              3         0.4174          0     0.5826             0                0            0
              4         0.4158          0     0.5843             0                0            0
fav_p080_L10  0         0.4319          0     0.5681             0                0            0
              1         0.4321          0     0.5678             0                0            0
              2         0.4285          0     0.5715             0                0            0
              3         0.4349          0     0.5651             0                0            0
              4         0.4311          0     0.5688             0                0            0
```

### Reuse check of baseline checkpoints: |gap(reloaded) - gap(value_runs.csv)|

```
                    max
cond                   
fav_p080_L10  4.441e-16
main_p033_L10 5.551e-17
```

### Logged steps (early = step <= 200): chosen side and value change at the chosen position

```
                     frac_plus  mean_dV_R  mean_dgap
cond          step                                  
fav_p080_L10  False       0.48  -0.009641  9.712e-05
              True      0.6952    0.04749  0.0007789
main_p033_L10 False       0.55     0.0228    0.00119
              True      0.7619    0.07176    0.00277
```
