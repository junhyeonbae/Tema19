### Value, rank, distortion, actor (clean final models, 5 seeds)

```
                                      V_R    V_D    gap  gap_std  gap_true  gap_abs_err  n_correct   V_D_err  det_max_err     P_R  n_greedy_R  T_stoch  T_opt
cond          objective  optimizer                                                                                                                           
main_p033_L10 expectile  adam      -4.715 -4.999 0.2843   0.0425     -1.36        1.644          0  0.001172     0.007974  0.7006           5    6.953      6
                         bidir     -4.471 -4.791 0.3207  0.03984     -1.36        1.681          0    0.2087       0.4525  0.7231           5    6.983      6
              local_mean adam      -6.348 -4.999 -1.349    0.037     -1.36      0.02811          5 0.0009207     0.008687 0.01727           0    6.023      6
                         bidir     -5.994  -4.76 -1.234  0.03969     -1.36       0.1259          5    0.2399       0.5187  0.0242           0    6.033      6
fav_p080_L10  expectile  adam      -1.773 -4.999  3.226 0.009022       2.4        0.826          5 0.0009234     0.005305  0.9998           5    3.601    3.6
                         bidir     -1.721 -4.822  3.101 0.004323       2.4       0.7009          5    0.1776       0.3898  0.9997           5    3.601    3.6
              local_mean adam      -2.595 -4.999  2.404  0.01536       2.4      0.01058          5 0.0007439     0.005934  0.9987           5    3.603    3.6
                         bidir      -2.48 -4.795  2.316  0.01078       2.4      0.08447          5    0.2047        0.459  0.9984           5    3.604    3.6
```

### Actor P(R) vs theory from the actual clipped weights (max |diff|) and clipping

```
                                max_P_err  any_clipped
cond          model                                   
fav_p080_L10  expectile+adam    1.347e-05         True
              expectile+bidir   6.671e-06         True
              local_mean+adam   6.241e-08         True
              local_mean+bidir  7.122e-08         True
main_p033_L10 expectile+adam    3.258e-07        False
              expectile+bidir   3.671e-07        False
              local_mean+adam   2.941e-08        False
              local_mean+bidir  4.823e-08        False
```

### Directional sharpness on each model's d_R, rho_eval=0.05 — A: all-expectile eval loss (tau=0.7 everywhere, all-expectile fixed-point target)

```
                                       L0  grad_norm  dL_minus   dL_plus  dirsharp_max  dirsharp_std  dR_curv  dR_curv_std
cond          objective  optimizer                                                                                        
main_p033_L10 expectile  adam      0.5174    0.04791   0.09992   0.04936       0.09992      0.008068    54.19        10.23
                         bidir     0.5319      0.656  -0.01321   0.03642       0.03642      0.003087    9.076       0.7924
              local_mean adam      0.6364      2.458    0.2332  -0.05102        0.2332      0.009749    66.34        8.326
                         bidir     0.5927     0.5938   0.04479 -0.007926       0.04479      0.002739    14.76        1.026
fav_p080_L10  expectile  adam      0.5411     0.1132   0.05981   0.02359       0.05981       0.00411    29.57        8.586
                         bidir     0.5446     0.3177 5.127e-05   0.01261       0.01261      0.001859     4.98       0.4945
              local_mean adam      0.6429      1.837    0.1589  -0.04511        0.1589      0.006555    44.44        12.18
                         bidir      0.618     0.6973   0.03784  -0.01913       0.03784      0.001021    7.395       0.8374
```

### Directional sharpness on each model's d_R, rho_eval=0.05 — B: mixed-tau eval loss (tau=0.5 at R, 0.7 elsewhere, mixed fixed-point target)

```
                                       L0  grad_norm   dL_minus  dL_plus  dirsharp_max  dirsharp_std  dR_curv  dR_curv_std
cond          objective  optimizer                                                                                        
main_p033_L10 expectile  adam      0.6871       1.92  -0.001403   0.1408        0.1408      0.003065    48.33        10.13
                         bidir     0.7495      1.737   -0.06488  0.08688       0.08688      0.004045    8.683       0.7796
              local_mean adam       0.561    0.02952     0.1043  0.06188        0.1043      0.006571    59.97        8.292
                         bidir     0.5827     0.8902   -0.02009  0.05233       0.05233      0.003315    12.91        0.873
fav_p080_L10  expectile  adam      0.6398        1.2   0.001965  0.07619       0.07619      0.005059    28.01          8.6
                         bidir     0.6578      1.159   -0.02699  0.03813       0.03813      0.002855    4.466       0.4638
              local_mean adam       0.596     0.2064    0.07953  0.02877       0.07953      0.004614     42.3        12.24
                         bidir     0.5999     0.3971 -0.0004042  0.01698       0.01698       0.00341    6.542       0.8041
```

### Bidirectional 3-point vs Adam within the same objective (paired by seed)

```
                                                    adam   bidir  diff_mean  diff_min   diff_max  pct_mean  n_bidir_lower
cond          objective  metric                                                                                          
main_p033_L10 expectile  gap                      0.2843  0.3207    0.03644   0.02508    0.04664     13.17              0
                         gap_abs_err               1.644   1.681    0.03644   0.02508    0.04664     2.222              0
                         det_max_abs_err        0.007974  0.4525     0.4446    0.4176     0.4867      7575              0
                         V_D_err                0.001172  0.2087     0.2075    0.1904     0.2227       NaN              0
                         actor_P_R                0.7006  0.7231    0.02243   0.01536    0.02838     3.219              0
                         T_expected_stochastic     6.953   6.983    0.03051   0.02089     0.0386    0.4391              0
                         A_dirsharp_max          0.09992 0.03642   -0.06351  -0.07371    -0.0498    -63.34              5
                         A_dR_curv_hvp             54.19   9.076     -45.12    -55.76     -34.42    -82.85              5
                         A_L0                     0.5174  0.5319     0.0145   0.01265    0.01827     2.802              0
                         A_grad_norm             0.04791   0.656     0.6081     0.594     0.6268      3137              0
                         B_dirsharp_max           0.1408 0.08688   -0.05396  -0.05868   -0.04961    -38.32              5
                         B_dR_curv_hvp             48.33   8.683     -39.64    -49.89     -29.14    -81.47              5
                         B_L0                     0.6871  0.7495    0.06239   0.05834    0.06775     9.079              0
                         B_grad_norm                1.92   1.737    -0.1838   -0.2503    -0.1447     -9.58              5
                         n_correct_rank                0       0        NaN       NaN        NaN       NaN            NaN
              local_mean gap                      -1.349  -1.234     0.1146    0.1024     0.1221    -8.507              0
                         gap_abs_err             0.02811  0.1259    0.09777   0.06159     0.1221     506.7              0
                         det_max_abs_err        0.008687  0.5187       0.51    0.4766     0.5324      7335              0
                         V_D_err               0.0009207  0.2399      0.239    0.2199     0.2484       NaN              0
                         actor_P_R               0.01727  0.0242   0.006932  0.006082   0.008744     40.07              0
                         T_expected_stochastic     6.023   6.033   0.009428  0.008271    0.01189    0.1565              0
                         A_dirsharp_max           0.2332 0.04479    -0.1884   -0.2005    -0.1828     -80.8              5
                         A_dR_curv_hvp             66.34   14.76     -51.58    -61.45     -42.34    -77.47              5
                         A_L0                     0.6364  0.5927   -0.04367  -0.04587   -0.04243    -6.862              5
                         A_grad_norm               2.458  0.5938     -1.864    -1.963     -1.813    -75.86              5
                         B_dirsharp_max           0.1043 0.05233   -0.05198  -0.06061   -0.04237    -49.69              5
                         B_dR_curv_hvp             59.97   12.91     -47.06    -56.87     -37.74    -78.13              5
                         B_L0                      0.561  0.5827    0.02171   0.01875    0.02476     3.871              0
                         B_grad_norm             0.02952  0.8902     0.8607    0.8116     0.8838      6217              0
                         n_correct_rank                5       5        NaN       NaN        NaN       NaN            NaN
fav_p080_L10  expectile  gap                       3.226   3.101     -0.125   -0.1398    -0.1148    -3.876              5
                         gap_abs_err               0.826  0.7009     -0.125   -0.1398    -0.1148    -15.13              5
                         det_max_abs_err        0.005305  0.3898     0.3845     0.356     0.4237      8949              0
                         V_D_err               0.0009234  0.1776     0.1767    0.1652     0.1944       NaN              0
                         actor_P_R                0.9998  0.9997 -6.552e-05 -7.17e-05 -5.668e-05 -0.006553              5
                         T_expected_stochastic     3.601   3.601  0.0001572  0.000136  0.0001721  0.004367              0
                         A_dirsharp_max          0.05981 0.01261    -0.0472  -0.05142   -0.04234    -78.91              5
                         A_dR_curv_hvp             29.57    4.98     -24.59    -37.77     -16.43    -82.29              5
                         A_L0                     0.5411  0.5446   0.003495  0.002788   0.004516    0.6458              0
                         A_grad_norm              0.1132  0.3177     0.2045    0.1664     0.2526     184.3              0
                         B_dirsharp_max          0.07619 0.03813   -0.03806  -0.04211   -0.03041    -49.85              5
                         B_dR_curv_hvp             28.01   4.466     -23.55    -36.78     -15.37    -83.13              5
                         B_L0                     0.6398  0.6578    0.01806   0.01718    0.02018     2.822              0
                         B_grad_norm                 1.2   1.159   -0.04111   -0.0879    0.01776    -3.376              4
                         n_correct_rank                5       5        NaN       NaN        NaN       NaN            NaN
              local_mean gap                       2.404   2.316   -0.08866   -0.1092   -0.07519    -3.686              5
                         gap_abs_err             0.01058 0.08447    0.07388   0.05151    0.09437       NaN              0
                         det_max_abs_err        0.005934   0.459      0.453    0.4049      0.504 1.228e+04              0
                         V_D_err               0.0007439  0.2047     0.2039    0.1836     0.2302       NaN              0
                         actor_P_R                0.9987  0.9984 -0.0002778 -0.000338 -0.0002039  -0.02782              5
                         T_expected_stochastic     3.603   3.604  0.0006668 0.0004894  0.0008112   0.01851              0
                         A_dirsharp_max           0.1589 0.03784    -0.1211   -0.1316    -0.1146    -76.16              5
                         A_dR_curv_hvp             44.44   7.395     -37.04    -50.24     -24.19     -82.3              5
                         A_L0                     0.6429   0.618   -0.02494  -0.02553   -0.02418    -3.878              5
                         A_grad_norm               1.837  0.6973      -1.14    -1.204     -1.108    -62.04              5
                         B_dirsharp_max          0.07953 0.01698   -0.06256   -0.0672   -0.05722    -78.69              5
                         B_dR_curv_hvp              42.3   6.542     -35.75    -49.04     -22.89    -83.42              5
                         B_L0                      0.596  0.5999   0.003839   0.00225   0.005937    0.6442              0
                         B_grad_norm              0.2064  0.3971     0.1908    0.1165     0.2817     95.83              0
                         n_correct_rank                5       5        NaN       NaN        NaN       NaN            NaN
```

### Bidirectional 3-point: chosen position fractions (local-mean objective)

```
                               frac_minus  frac_zero  frac_plus  n_exact_ties  n_zero_norm
cond          objective  seed                                                             
main_p033_L10 local_mean 0         0.4348          0     0.5652             0            0
                         1         0.4361          0     0.5638             0            0
                         2         0.4308          0     0.5692             0            0
                         3          0.434          0     0.5661             0            0
                         4         0.4322          0     0.5678             0            0
fav_p080_L10  local_mean 0         0.4401          0     0.5599             0            0
                         1          0.445          0     0.5551             0            0
                         2         0.4349          0     0.5651             0            0
                         3         0.4421          0     0.5579             0            0
                         4          0.439          0      0.561             0            0
```
