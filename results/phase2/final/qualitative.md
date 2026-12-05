# Qualitative Chinese-English cases (XLM-R vs mBERT)

## A success at sentence boundary: `zh:4329:s0` word 5

prefix (visible): 你 知道《 阿荣 与 阿玉》 吗？  
unseen continuation: so interesting! ...  
true switch 1, P(switch) XLM-R 0.8399, mBERT 0.6437

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 你 | zh | 0 | 0.001 | 0.000 |
| 1 | 知道《 | zh | 0 | 0.047 | 0.018 |
| 2 | 阿荣 | zh | 0 | 0.012 | 0.011 |
| 3 | 与 | zh | 0 | 0.054 | 0.072 |
| 4 | 阿玉》 | zh | 0 | 0.016 | 0.003 |
| 5 | 吗？ **←t** | zh | 1 | 0.840 | 0.644 |
| 6 | so | en | 0 | 0.003 | 0.009 |
| 7 | interesting! | en | None |  |  |

## B false alarm at sentence boundary: `zh:6459:s7` word 5

prefix (visible): "He really stood out, didn't he?  
unseen continuation: His contribution was ...  
true switch 0, P(switch) XLM-R 0.7322, mBERT 0.4228

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | "He | en | 0 | 0.002 | 0.002 |
| 1 | really | en | 0 | 0.009 | 0.003 |
| 2 | stood | en | 0 | 0.007 | 0.003 |
| 3 | out, | en | 0 | 0.490 | 0.378 |
| 4 | didn't | en | 0 | 0.001 | 0.000 |
| 5 | he? **←t** | en | 0 | 0.732 | 0.423 |
| 6 | His | en | 0 | 0.001 | 0.001 |
| 7 | contribution | en | 0 | 0.014 | 0.017 |
| 8 | was | en | 0 | 0.003 | 0.005 |
| 9 | crucial | en | 0 | 0.056 | 0.046 |
| 10 | to | en | 0 | 0.006 | 0.004 |
| 11 | our | en | 0 | 0.002 | 0.001 |
| 12 | win." | en | None |  |  |

## C missed switch after 'but': `zh:34:s2` word 6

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

## D missed short insertion after 'the': `zh:1590:s3` word 13

prefix (visible): 未来 的 外交 策略 必须 保持 灵活 和 审慎， so I will weigh the  
unseen continuation: 利弊 carefully before ...  
true switch 1, P(switch) XLM-R 0.0011, mBERT 0.0009

| idx | word | lang | true sw | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 未来 | zh | 0 | 0.005 | 0.015 |
| 1 | 的 | zh | 0 | 0.023 | 0.039 |
| 2 | 外交 | zh | 0 | 0.001 | 0.001 |
| 3 | 策略 | zh | 0 | 0.013 | 0.018 |
| 4 | 必须 | zh | 0 | 0.011 | 0.008 |
| 5 | 保持 | zh | 0 | 0.063 | 0.044 |
| 6 | 灵活 | zh | 0 | 0.007 | 0.029 |
| 7 | 和 | zh | 0 | 0.038 | 0.012 |
| 8 | 审慎， | zh | 1 | 0.751 | 0.552 |
| 9 | so | en | 0 | 0.009 | 0.010 |
| 10 | I | en | 0 | 0.001 | 0.001 |
| 11 | will | en | 0 | 0.000 | 0.000 |
| 12 | weigh | en | 0 | 0.000 | 0.002 |
| 13 | the **←t** | en | 1 | 0.001 | 0.001 |
| 14 | 利弊 | zh | 1 | 0.012 | 0.049 |
| 15 | carefully | en | 0 | 0.017 | 0.012 |
| 16 | before | en | 1 | 0.005 | 0.005 |
| 17 | 做出 | zh | 0 | 0.010 | 0.013 |
| 18 | 最终 | zh | 0 | 0.006 | 0.006 |
| 19 | 决定。 | zh | None |  |  |

## Category summary (all zh-en test positions in each category)

| category | n | mBERT same decision | mean P XLM-R | mean P mBERT |
|---|---|---|---|---|
| A success at sentence boundary | 1077 | 1070 (99.35%) | 0.9695 | 0.9650 |
| B false alarm at sentence boundary | 35 | 32 (91.43%) | 0.8815 | 0.8335 |
| C missed switch after 'but' | 3 | 3 (100.00%) | 0.0173 | 0.0167 |
| D missed short insertion after 'the' | 1 | 1 (100.00%) | 0.0011 | 0.0009 |

Error overlap on all 53728 zh-en positions: XLM-R errors 2219, mBERT errors 2013, both wrong 1654 (74.54% of XLM-R's errors).
