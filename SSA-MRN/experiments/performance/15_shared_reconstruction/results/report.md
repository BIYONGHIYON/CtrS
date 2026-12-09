# QB B0/B1 K4 controlled experiment

| Reference | Change | Observed difference | Decision |
|---|---|---|---|
| Fresh B0 | B1 shared three-stage restoration | RR PSNR +0.300014 dB; provisional FR QNR -0.039261 | Review seed42 before deciding seed43 |

## 1. Purpose and status

Both models completed 100 epochs and full RR20/FR20 evaluation. Remote archival has not been verified.

## 2. Changes and conditions

QB; K4; seed42; batch=micro32; fused Adam; fixed lr1e-4; final output MSE; AMP FP16; channels-last; strict deterministic; TF32 disabled.
B0 is the original single-output adapter. B1 repeats the same core/error encoder/scalar alpha three times with zero error, trainable encoder bias and unconstrained alpha initialized to 0.1. No B2.
Identical initial core hashes and all 100 epoch order hashes were checked. See protocol.json and initialization_pair.json.
Best selected by FP32 validation MSE; test was not used for epoch/configuration selection.

## 3. Quantitative results

| Model | Best epoch | Validation MSE | RR PSNR | RR SAM | RR MSE peak1 | FR QNR provisional |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 97 | 0.000172096363 | 37.371084 | 4.946089 | 0.000218160682 | 0.909722 |
| B1 | 94 | 0.000164554876 | 37.671097 | 4.838250 | 0.000202637929 | 0.870462 |

Scene rows and all metrics: [results](results.json), [paired differences](paired_comparison.json).

## 4. Previous research differences

Historical K6 B1 minus separately trained B0: PSNR +0.236541 dB, SAM -0.133224 deg, MSE -1.36760636e-5, provisional QNR -0.037049. Those runs differed in optimizer/session/order/resume and are not controlled K4 results.
Current B1-minus-B0 values are in paired_comparison.json. They are a single-seed observation.

## 5. Measured curves

![Measured learning](learning.png)

![Test comparison](test_comparison.png)

## 6. Fixed RR panels

Selection was fixed before training: [selection.json](selection.json). MS panels share GT 1-99% contrast; LR uses nearest-neighbor enlargement. FR has no GT.

![B0 scene 1](B0/RR_scene_01.png)

![B0 scene 8](B0/RR_scene_08.png)

![B0 scene 11](B0/RR_scene_11.png)

![B0 scene 13](B0/RR_scene_13.png)

![B0 scene 19](B0/RR_scene_19.png)

![B1 scene 1](B1/RR_scene_01.png)

![B1 scene 8](B1/RR_scene_08.png)

![B1 scene 11](B1/RR_scene_11.png)

![B1 scene 13](B1/RR_scene_13.png)

![B1 scene 19](B1/RR_scene_19.png)

## 7. Weights and evidence

## 8. Limitations and next decision

FR has no high-resolution GT. QNR/D_s use scikit-image bicubic rather than MATLAB-bit-exact resizing; Q2n/SCC parity also remains limited. Improvements are not guaranteed. Seed43 was not launched; decide after reviewing RR/FR differences and measured cost.
