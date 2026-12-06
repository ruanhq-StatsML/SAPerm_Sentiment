# LLM Eval OOD-as-Regularization Board

Target: current-round gold prevalence μ = E[Y].
Silver labels only on the current round; gold anchors historical reliability.

Estimators climb from naive silver aggregation → constant HERO →
nonlinear covariate prior → OOD-shrunk prior → control-variate refinement.

## shift_gamma = 0.00

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.1015 | 0.0724 | 0.1179 |
| `hero1_constant` | 0.1096 | 0.1312 | 0.1350 |
| `hero1_covariate` | 0.0982 | 0.0755 | 0.1110 |
| `hero_ood` | 0.1055 | 0.0827 | 0.1202 |
| `hero_ood_cv` | 0.1055 | 0.0819 | 0.1225 |

## shift_gamma = 0.20

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.1560 | 0.0632 | 0.1668 |
| `hero1_constant` | 0.1312 | 0.0595 | 0.1425 |
| `hero1_covariate` | 0.1052 | 0.0845 | 0.1249 |
| `hero_ood` | 0.1113 | 0.0832 | 0.1304 |
| `hero_ood_cv` | 0.1336 | 0.0711 | 0.1493 |

## shift_gamma = 0.40

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.2745 | 0.0432 | 0.2775 |
| `hero1_constant` | 0.3090 | 0.0400 | 0.3113 |
| `hero1_covariate` | 0.1898 | 0.0492 | 0.1953 |
| `hero_ood` | 0.2014 | 0.0442 | 0.2056 |
| `hero_ood_cv` | 0.2072 | 0.0843 | 0.2217 |

## shift_gamma = 0.60

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.4110 | 0.0635 | 0.4153 |
| `hero1_constant` | 0.4643 | 0.0833 | 0.4708 |
| `hero1_covariate` | 0.1350 | 0.1222 | 0.1754 |
| `hero_ood` | 0.1657 | 0.1479 | 0.2137 |
| `hero_ood_cv` | 0.2864 | 0.1650 | 0.3254 |

## shift_gamma = 0.80

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.4625 | 0.0712 | 0.4673 |
| `hero1_constant` | 0.5401 | 0.0762 | 0.5448 |
| `hero1_covariate` | 0.2556 | 0.1393 | 0.2869 |
| `hero_ood` | 0.2535 | 0.1054 | 0.2720 |
| `hero_ood_cv` | 0.4129 | 0.1681 | 0.4419 |

## shift_gamma = 1.00

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.6040 | 0.0571 | 0.6064 |
| `hero1_constant` | 0.6987 | 0.0441 | 0.6999 |
| `hero1_covariate` | 0.3728 | 0.2251 | 0.4281 |
| `hero_ood` | 0.4265 | 0.1877 | 0.4613 |
| `hero_ood_cv` | 0.3083 | 0.1842 | 0.3532 |

## shift_gamma = 0.60 + concept_beta = 0.40

| method | abs_bias | sd | rmse |
| --- | ---: | ---: | ---: |
| `majority` | 0.4944 | 0.0666 | 0.4980 |
| `hero1_constant` | 0.5827 | 0.1166 | 0.5920 |
| `hero1_covariate` | 0.3201 | 0.1857 | 0.3606 |
| `hero_ood` | 0.3500 | 0.2000 | 0.3931 |
| `hero_ood_cv` | 0.4147 | 0.0360 | 0.4159 |
