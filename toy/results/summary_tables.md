### Value gap V(R,G) - V(D,G) (mean ± std over seeds)

```
                         gap_mean  gap_std  gap_min  gap_max  gap_fixed_point_own_tau  gap_true  n_shortcut  n_seeds  correct_route_rate
p      method                                                                                                                           
0.2000 expectileTD_adam   -2.2834   0.0421  -2.3338  -2.2315                  -2.3158   -4.0000           0        5              1.0000
       expectileTD_sam    -2.1340   0.0366  -2.1680  -2.0766                  -2.3158   -4.0000           0        5              1.0000
       meanTD_adam        -3.9859   0.0330  -4.0354  -3.9577                  -4.0000   -4.0000           0        5              1.0000
0.4500 expectileTD_adam    0.5435   0.0123   0.5299   0.5633                   0.5625   -1.5000           5        5              0.0000
       expectileTD_sam     0.5983   0.0117   0.5850   0.6154                   0.5625   -1.5000           5        5              0.0000
       meanTD_adam        -1.5274   0.0141  -1.5417  -1.5037                  -1.5000   -1.5000           0        5              1.0000
0.8000 expectileTD_adam    3.0267   0.0113   3.0118   3.0399                   3.0323    2.0000           5        5              1.0000
       expectileTD_sam     2.9666   0.0081   2.9532   2.9735                   3.0323    2.0000           5        5              1.0000
       meanTD_adam         1.9888   0.0208   1.9624   2.0134                   2.0000    2.0000           5        5              1.0000
```

### Learned V(R,G), V(D,G) and distance to own-tau analytic fixed point

```
                            V_R     V_D  max_abs_err
p      method                                       
0.2000 expectileTD_adam -7.2819 -4.9985       0.0458
       expectileTD_sam  -7.0164 -4.8824       0.3812
       meanTD_adam      -8.9860 -5.0000       0.0309
0.4500 expectileTD_adam -4.4550 -4.9985       0.0197
       expectileTD_sam  -4.2998 -4.8981       0.3082
       meanTD_adam      -6.5280 -5.0006       0.0280
0.8000 expectileTD_adam -1.9708 -4.9975       0.0179
       expectileTD_sam  -1.9356 -4.9022       0.2752
       meanTD_adam      -3.0106 -4.9995       0.0175
```

### Path choice consequences

```
                         expected_arrival_time  rollout_mean_arrival_time  rollout_success_within_8
p      method                                                                                      
0.2000 expectileTD_adam                 6.0000                     6.0000                    1.0000
       expectileTD_sam                  6.0000                     6.0000                    1.0000
       meanTD_adam                      6.0000                     6.0000                    1.0000
0.4500 expectileTD_adam                 7.5000                     7.4240                    0.4576
       expectileTD_sam                  7.5000                     7.4240                    0.4576
       meanTD_adam                      6.0000                     6.0000                    1.0000
0.8000 expectileTD_adam                 4.0000                     3.9980                    0.8002
       expectileTD_sam                  4.0000                     3.9980                    0.8002
       meanTD_adam                      4.0000                     3.9980                    0.8002
```

### Value-loss sharpness on held-out batch, common frozen analytic tau=0.7 target (mean over seeds)

```
p                                 0.2000                           0.4500                           0.8000                
method                  expectileTD_adam expectileTD_sam expectileTD_adam expectileTD_sam expectileTD_adam expectileTD_sam
heldout_loss                      0.6083          0.6198           0.8102          0.8144           0.6629          0.6640
heldout_grad_norm                 0.1180          0.6604           0.0852          0.4026           0.1594          0.1710
sharp_rand_mean_rho0.01          -0.0000         -0.0000           0.0000         -0.0000           0.0000         -0.0000
sharp_rand_mean_rho0.05          -0.0000         -0.0000           0.0000         -0.0000           0.0000         -0.0000
sharp_rand_mean_rho0.1           -0.0000         -0.0000           0.0000         -0.0000           0.0000         -0.0000
sharp_rand_mean_rho0.5            0.0001         -0.0002           0.0002         -0.0001           0.0001          0.0001
sharp_rand_mean_rho1.0            0.0006         -0.0005           0.0006         -0.0001           0.0005          0.0004
sharp_sam1_rho0.01                0.0038          0.0077           0.0049          0.0050           0.0034          0.0023
sharp_sam1_rho0.05                0.0693          0.0587           0.1095          0.0415           0.0573          0.0225
sharp_sam1_rho0.1                 0.2571          0.1656           0.4532          0.1215           0.2245          0.0713
sharp_sam1_rho0.5                 4.8367          2.1373          14.4976          1.7491           7.2979          1.1085
sharp_sam1_rho1.0                14.9344          5.7702          76.0816          4.8169          41.7708          3.0072
```

### Sharpness, SAM vs Adam paired by seed

```
                                  adam     sam  sam_over_adam  seeds_sam_lower
metric                  p                                                     
sharp_rand_mean_rho0.01 0.2000 -0.0000 -0.0000         0.6581                5
                        0.4500  0.0000 -0.0000         0.6564                5
                        0.8000  0.0000 -0.0000        -0.5878                4
sharp_rand_mean_rho0.05 0.2000 -0.0000 -0.0000        -6.5614                5
                        0.4500  0.0000 -0.0000        -4.7909                5
                        0.8000  0.0000 -0.0000        -0.4486                4
sharp_rand_mean_rho0.1  0.2000 -0.0000 -0.0000         5.8292                5
                        0.4500  0.0000 -0.0000        -2.3256                5
                        0.8000  0.0000 -0.0000        -0.3335                4
sharp_rand_mean_rho0.5  0.2000  0.0001 -0.0002        -2.3174                5
                        0.4500  0.0002 -0.0001        -0.4136                5
                        0.8000  0.0001  0.0001         0.7784                3
sharp_rand_mean_rho1.0  0.2000  0.0006 -0.0005        -0.8767                5
                        0.4500  0.0006 -0.0001        -0.1584                5
                        0.8000  0.0005  0.0004         0.7364                4
sharp_sam1_rho0.01      0.2000  0.0038  0.0077         2.0768                0
                        0.4500  0.0049  0.0050         1.0308                2
                        0.8000  0.0034  0.0023         0.6949                5
sharp_sam1_rho0.05      0.2000  0.0693  0.0587         0.8554                5
                        0.4500  0.1095  0.0415         0.3804                5
                        0.8000  0.0573  0.0225         0.4062                5
sharp_sam1_rho0.1       0.2000  0.2571  0.1656         0.6494                5
                        0.4500  0.4532  0.1215         0.2689                5
                        0.8000  0.2245  0.0713         0.3270                5
sharp_sam1_rho0.5       0.2000  4.8367  2.1373         0.4453                5
                        0.4500 14.4976  1.7491         0.1211                5
                        0.8000  7.2979  1.1085         0.1558                5
sharp_sam1_rho1.0       0.2000 14.9344  5.7702         0.3889                5
                        0.4500 76.0816  4.8169         0.0637                5
                        0.8000 41.7708  3.0072         0.0739                5
```

### Per-state mean deviation V - V*_0.7 (tau=0.7 methods)

```
p                0.2000                           0.4500                           0.8000                
method expectileTD_adam expectileTD_sam expectileTD_adam expectileTD_sam expectileTD_adam expectileTD_sam
S                0.0118          0.1417          -0.0114          0.1080           0.0034          0.0539
D                0.0015          0.1176           0.0015          0.1019           0.0025          0.0978
d1               0.0004          0.0813           0.0010          0.0723           0.0013          0.0731
d2              -0.0001          0.0522           0.0006          0.0484           0.0007          0.0516
d3              -0.0003          0.0272           0.0004          0.0270           0.0004          0.0297
d4              -0.0002          0.0100           0.0002          0.0108           0.0001          0.0137
R                0.0339          0.2994          -0.0175          0.1377          -0.0031          0.0321
f1               0.0148          0.3812           0.0087          0.3082           0.0152          0.2752
f2               0.0109          0.3200           0.0061          0.2641           0.0111          0.2382
f3               0.0076          0.2600           0.0043          0.2163           0.0083          0.1986
f4               0.0048          0.2111           0.0030          0.1774           0.0059          0.1654
f5               0.0029          0.1629           0.0020          0.1383           0.0040          0.1302
f6               0.0014          0.1197           0.0015          0.1041           0.0023          0.1001
f7               0.0003          0.0818           0.0009          0.0717           0.0012          0.0706
f8              -0.0002          0.0527           0.0006          0.0471           0.0005          0.0499
f9              -0.0003          0.0276           0.0004          0.0276           0.0003          0.0308
f10             -0.0002          0.0096           0.0002          0.0108           0.0001          0.0125
```

### Supplementary: p=0.45, SAM radius sweep (rho=0 is expectileTD_adam)

```
                         gap_mean  gap_std  gap_min  n_shortcut     V_R     V_D  max_abs_err  sharp_sam1_rho005  sharp_rand_rho1
method           rho                                                                                                            
expectileTD_adam 0.0000    0.5435   0.0123   0.5299           5 -4.4550 -4.9985       0.0197             0.1095           0.0006
expectileTD_sam  0.0100    0.5645   0.0128   0.5537           5 -4.3869 -4.9515       0.1653             0.0474           0.0001
                 0.0500    0.5983   0.0117   0.5850           5 -4.2998 -4.8981       0.3082             0.0415          -0.0001
                 0.2000    0.7920   0.0306   0.7583           5 -4.1758 -4.9678       0.2617             0.0220           0.0005
                 0.5000    0.5517   0.1711   0.3732           5 -4.3487 -4.9004       0.3226             0.0194           0.0004
                 1.0000    1.3104   0.1894   1.1649           5 -3.7008 -5.0113       0.7367             0.0134           0.0009
```
