# Qualitative cases (XLM-R vs mBERT)

## XLM-R TP (correct switch) / mBERT TP (correct switch): `zh:7899:s2` word 13

prefix (visible): 她 很 清楚 制作 一部 成功 的 动画 需要 大量 的 资金 和 努力。  
unseen continuation: The budget for ...  
true switch 1, P(switch) XLM-R 0.9912, mBERT 0.9937

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 她 | zh | 0 | 0.002 | 0.000 |
| 1 | 很 | zh | 0 | 0.010 | 0.010 |
| 2 | 清楚 | zh | 0 | 0.021 | 0.009 |
| 3 | 制作 | zh | 0 | 0.033 | 0.011 |
| 4 | 一部 | zh | 0 | 0.069 | 0.028 |
| 5 | 成功 | zh | 0 | 0.010 | 0.003 |
| 6 | 的 | zh | 0 | 0.055 | 0.027 |
| 7 | 动画 | zh | 0 | 0.011 | 0.011 |
| 8 | 需要 | zh | 0 | 0.059 | 0.054 |
| 9 | 大量 | zh | 0 | 0.050 | 0.042 |
| 10 | 的 | zh | 0 | 0.164 | 0.052 |
| 11 | 资金 | zh | 0 | 0.022 | 0.026 |
| 12 | 和 | zh | 0 | 0.054 | 0.020 |
| 13 | 努力。 **←t** | zh | 1 | 0.991 | 0.994 |
| 14 | The | en | 0 | 0.000 | 0.000 |
| 15 | budget | en | 0 | 0.001 | 0.000 |
| 16 | for | en | 0 | 0.001 | 0.001 |
| 17 | Arcane | en | 0 | 0.001 | 0.000 |
| 18 | was | en | 0 | 0.000 | 0.000 |
| 19 | incredibly | en | 0 | 0.000 | 0.000 |
| 20 | high, | en | 0 | 0.018 | 0.004 |
| 21 | about $ | en | 0 | 0.015 | 0.006 |
| 22 | 250 | en | 0 | 0.005 | 0.001 |
| 23 | million. | en | None |  |  |

## XLM-R TP (correct switch) / mBERT TP (correct switch): `ja:7524:s1` word 19

prefix (visible): 予防 の 継続 が 大切 だ と わかっ て い て も、 忙しい と つい 忘れ がち だ よ ね,  
unseen continuation: so maybe we ...  
true switch 1, P(switch) XLM-R 0.9975, mBERT 0.9988

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 予防 | ja | 0 | 0.002 | 0.004 |
| 1 | の | ja | 0 | 0.005 | 0.009 |
| 2 | 継続 | ja | 0 | 0.001 | 0.001 |
| 3 | が | ja | 0 | 0.010 | 0.006 |
| 4 | 大切 | ja | 0 | 0.001 | 0.001 |
| 5 | だ | ja | 0 | 0.000 | 0.000 |
| 6 | と | ja | 0 | 0.002 | 0.001 |
| 7 | わかっ | ja | 0 | 0.000 | 0.000 |
| 8 | て | ja | 0 | 0.003 | 0.002 |
| 9 | い | ja | 0 | 0.000 | 0.001 |
| 10 | て | ja | 0 | 0.004 | 0.011 |
| 11 | も、 | ja | 0 | 0.499 | 0.426 |
| 12 | 忙しい | ja | 0 | 0.003 | 0.002 |
| 13 | と | ja | 0 | 0.007 | 0.004 |
| 14 | つい | ja | 0 | 0.002 | 0.001 |
| 15 | 忘れ | ja | 0 | 0.000 | 0.000 |
| 16 | がち | ja | 0 | 0.000 | 0.000 |
| 17 | だ | ja | 0 | 0.000 | 0.000 |
| 18 | よ | ja | 0 | 0.001 | 0.000 |
| 19 | ね, **←t** | ja | 1 | 0.997 | 0.999 |
| 20 | so | en | 0 | 0.002 | 0.001 |
| 21 | maybe | en | 0 | 0.029 | 0.013 |
| 22 | we | en | 0 | 0.000 | 0.000 |
| 23 | should | en | 0 | 0.000 | 0.000 |
| 24 | develop | en | 0 | 0.002 | 0.013 |
| 25 | a | en | 0 | 0.001 | 0.001 |
| 26 | better | en | 0 | 0.001 | 0.001 |
| 27 | reminder | en | 0 | 0.011 | 0.015 |
| 28 | system. | en | None |  |  |

## XLM-R TP (correct switch) / mBERT TP (correct switch): `ko:1051:s1` word 6

prefix (visible): 미오치치가 갈비뼈가 안 부러졌다고 해서 정말 다행이야,  
unseen continuation: honestly I was ...  
true switch 1, P(switch) XLM-R 0.9966, mBERT 0.9875

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 미오치치가 | ko | 0 | 0.049 | 0.042 |
| 1 | 갈비뼈가 | ko | 0 | 0.021 | 0.005 |
| 2 | 안 | ko | 0 | 0.002 | 0.001 |
| 3 | 부러졌다고 | ko | 0 | 0.001 | 0.000 |
| 4 | 해서 | ko | 0 | 0.019 | 0.005 |
| 5 | 정말 | ko | 0 | 0.018 | 0.020 |
| 6 | 다행이야, **←t** | ko | 1 | 0.997 | 0.987 |
| 7 | honestly | en | 0 | 0.485 | 0.574 |
| 8 | I | en | 0 | 0.000 | 0.000 |
| 9 | was | en | 0 | 0.000 | 0.000 |
| 10 | so | en | 0 | 0.000 | 0.000 |
| 11 | worried | en | 0 | 0.009 | 0.004 |
| 12 | about | en | 0 | 0.002 | 0.002 |
| 13 | him. | en | None |  |  |

## XLM-R FP (false alarm) / mBERT FP (false alarm): `zh:1845:s3` word 6

prefix (visible): 如果 天气 好 的话， 我会 拍些 照片，  
unseen continuation: 然后 share them ...  
true switch 0, P(switch) XLM-R 0.8755, mBERT 0.5225

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 如果 | zh | 0 | 0.031 | 0.029 |
| 1 | 天气 | zh | 0 | 0.002 | 0.001 |
| 2 | 好 | zh | 0 | 0.002 | 0.002 |
| 3 | 的话， | zh | 0 | 0.272 | 0.119 |
| 4 | 我会 | zh | 0 | 0.011 | 0.033 |
| 5 | 拍些 | zh | 0 | 0.117 | 0.066 |
| 6 | 照片， **←t** | zh | 0 | 0.876 | 0.523 |
| 7 | 然后 | zh | 1 | 0.325 | 0.226 |
| 8 | share | en | 0 | 0.508 | 0.081 |
| 9 | them | en | 0 | 0.231 | 0.058 |
| 10 | with | en | 0 | 0.034 | 0.012 |
| 11 | my | en | 0 | 0.012 | 0.004 |
| 12 | friends。 | en | None |  |  |

## XLM-R FP (false alarm) / mBERT FP (false alarm): `ja:6526:s2` word 12

prefix (visible): 多く の 聴衆 が その 意見 に 耳 を 傾け て い た。  
unseen continuation: その 日 の ...  
true switch 0, P(switch) XLM-R 0.9884, mBERT 0.9902

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 多く | ja | 0 | 0.001 | 0.001 |
| 1 | の | ja | 0 | 0.008 | 0.012 |
| 2 | 聴衆 | ja | 0 | 0.002 | 0.001 |
| 3 | が | ja | 0 | 0.014 | 0.036 |
| 4 | その | ja | 0 | 0.017 | 0.018 |
| 5 | 意見 | ja | 0 | 0.001 | 0.000 |
| 6 | に | ja | 0 | 0.005 | 0.001 |
| 7 | 耳 | ja | 0 | 0.001 | 0.000 |
| 8 | を | ja | 0 | 0.002 | 0.001 |
| 9 | 傾け | ja | 0 | 0.000 | 0.000 |
| 10 | て | ja | 0 | 0.002 | 0.002 |
| 11 | い | ja | 0 | 0.000 | 0.000 |
| 12 | た。 **←t** | ja | 0 | 0.988 | 0.990 |
| 13 | その | ja | 0 | 0.216 | 0.243 |
| 14 | 日 | ja | 0 | 0.079 | 0.230 |
| 15 | の | ja | 0 | 0.207 | 0.137 |
| 16 | スピーチ | ja | 0 | 0.023 | 0.061 |
| 17 | は、 | ja | 1 | 0.493 | 0.563 |
| 18 | political | en | 0 | 0.068 | 0.003 |
| 19 | strategy | en | 0 | 0.813 | 0.845 |
| 20 | and | en | 0 | 0.031 | 0.002 |
| 21 | personal | en | 0 | 0.078 | 0.000 |
| 22 | conviction | en | 0 | 0.767 | 0.627 |
| 23 | seemed | en | 0 | 0.006 | 0.001 |
| 24 | to | en | 0 | 0.003 | 0.001 |
| 25 | blend | en | 0 | 0.012 | 0.002 |
| 26 | together | en | 0 | 0.042 | 0.040 |
| 27 | seamlessly. | en | None |  |  |

## XLM-R FP (false alarm) / mBERT FP (false alarm): `ko:6520:s0` word 8

prefix (visible): 여자 선수들은 경기력 향상을 위해 훈련 계획을 조정할 예정이다.  
unseen continuation: 특히 팀 미팅에서는 ...  
true switch 0, P(switch) XLM-R 0.9942, mBERT 0.9879

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 여자 | ko | 0 | 0.004 | 0.007 |
| 1 | 선수들은 | ko | 0 | 0.035 | 0.028 |
| 2 | 경기력 | ko | 0 | 0.002 | 0.001 |
| 3 | 향상을 | ko | 0 | 0.001 | 0.001 |
| 4 | 위해 | ko | 0 | 0.035 | 0.028 |
| 5 | 훈련 | ko | 0 | 0.001 | 0.001 |
| 6 | 계획을 | ko | 0 | 0.001 | 0.001 |
| 7 | 조정할 | ko | 0 | 0.001 | 0.000 |
| 8 | 예정이다. **←t** | ko | 0 | 0.994 | 0.988 |
| 9 | 특히 | ko | 0 | 0.659 | 0.691 |
| 10 | 팀 | ko | 0 | 0.010 | 0.022 |
| 11 | 미팅에서는 | ko | 1 | 0.376 | 0.206 |
| 12 | injury | en | 0 | 0.427 | 0.447 |
| 13 | prevention | en | 0 | 0.857 | 0.835 |
| 14 | strategies | en | 1 | 0.937 | 0.956 |
| 15 | 를 | ko | 0 | 0.008 | 0.011 |
| 16 | 강조할 | ko | 0 | 0.002 | 0.000 |
| 17 | 것이다. | ko | None |  |  |

## XLM-R FN (missed switch) / mBERT FN (missed switch): `zh:34:s2` word 6

prefix (visible): 武汉三镇 的 防守 也 很 强， but  
unseen continuation: 长春 still managed ...  
true switch 1, P(switch) XLM-R 0.0310, mBERT 0.0204

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 武汉三镇 | zh | 0 | 0.003 | 0.002 |
| 1 | 的 | zh | 0 | 0.006 | 0.005 |
| 2 | 防守 | zh | 0 | 0.002 | 0.001 |
| 3 | 也 | zh | 0 | 0.001 | 0.000 |
| 4 | 很 | zh | 0 | 0.017 | 0.004 |
| 5 | 强， | zh | 1 | 0.607 | 0.318 |
| 6 | but **←t** | en | 1 | 0.031 | 0.020 |
| 7 | 长春 | zh | 1 | 0.010 | 0.026 |
| 8 | still | en | 0 | 0.023 | 0.005 |
| 9 | managed | en | 0 | 0.041 | 0.005 |
| 10 | to | en | 0 | 0.004 | 0.003 |
| 11 | score. | en | None |  |  |


## Error overlap (all test positions of each pair)

| pair | positions | XLM-R errors | mBERT errors | both wrong | % of XLM-R errors | % of mBERT errors |
|---|---|---|---|---|---|---|
| Chinese-English | 53728 | 2219 | 2013 | 1654 | 74.54 | 82.17 |
| Japanese-English | 61046 | 1415 | 1365 | 1182 | 83.53 | 86.59 |
| Korean-English | 36881 | 1138 | 1104 | 978 | 85.94 | 88.59 |
| all case pairs | 151655 | 4772 | 4482 | 3814 | 79.92 | 85.10 |
