# Dev-split exploration, 2026-12-19

54 dev questions of `eval/golden_drafted.jsonl` (labels after the model review). Output of `scripts/explore_dev.py`. These runs chose the settings, so the winner's numbers are optimistic; see the test-split files for the held-out result.

Inputs: `text` = passage only; `prod` = title, section, passage; `half` = the same with long passages split into two overlapping halves, best score counts; `w150` = the same with 150-word windows. `mix` = weight of the first-stage score.

```
## first stage
dense prod                                R5 0.676  R10 0.759  MRR 0.473  nDCG10 0.535  R20 0.815  R30 0.815
bm25 title,section,text=(0.5, 0.0, 1.0)   R5 0.806  R10 0.907  MRR 0.617  nDCG10 0.684  R20 0.944  R30 0.963
bm25 title,section,text=(1, 0, 1)         R5 0.806  R10 0.907  MRR 0.619  nDCG10 0.686  R20 0.944  R30 0.972
bm25 title,section,text=(2, 0, 1)         R5 0.806  R10 0.917  MRR 0.610  nDCG10 0.681  R20 0.944  R30 0.954
bm25 title,section,text=(0.5, 0.5, 1)     R5 0.806  R10 0.907  MRR 0.628  nDCG10 0.692  R20 0.944  R30 0.963
bm25 title,section,text=(1, 1, 1)         R5 0.806  R10 0.907  MRR 0.630  nDCG10 0.694  R20 0.944  R30 0.972
bm25 title,section,text=(2, 1, 1)         R5 0.806  R10 0.917  MRR 0.624  nDCG10 0.691  R20 0.944  R30 0.954
prod rrf k=60 weights=(1, 1)              R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
prod rrf k=10 weights=(1, 1)              R5 0.778  R10 0.852  MRR 0.575  nDCG10 0.637  R20 0.981  R30 0.981
prod rrf k=5 weights=(1, 1)               R5 0.759  R10 0.907  MRR 0.585  nDCG10 0.657  R20 0.981  R30 0.981
prod rrf k=60 weights=(1, 2)              R5 0.759  R10 0.870  MRR 0.584  nDCG10 0.649  R20 0.963  R30 0.963
prod rrf k=10 weights=(1, 2)              R5 0.796  R10 0.907  MRR 0.633  nDCG10 0.695  R20 0.981  R30 0.981
prod rrf k=60 weights=(1, 3)              R5 0.759  R10 0.870  MRR 0.628  nDCG10 0.681  R20 0.963  R30 0.963
prod convex alpha=0.2                     R5 0.787  R10 0.889  MRR 0.616  nDCG10 0.678  R20 0.963  R30 0.963
prod convex alpha=0.3                     R5 0.769  R10 0.870  MRR 0.612  nDCG10 0.670  R20 0.963  R30 0.963
prod convex alpha=0.4                     R5 0.769  R10 0.852  MRR 0.602  nDCG10 0.658  R20 0.944  R30 0.944
prod convex alpha=0.5                     R5 0.787  R10 0.815  MRR 0.601  nDCG10 0.650  R20 0.852  R30 0.852
prod convex alpha=0.6                     R5 0.750  R10 0.778  MRR 0.592  nDCG10 0.634  R20 0.815  R30 0.815
prod convex alpha=0.7                     R5 0.741  R10 0.778  MRR 0.589  nDCG10 0.632  R20 0.815  R30 0.815
prod convex alpha=0.8                     R5 0.741  R10 0.778  MRR 0.603  nDCG10 0.642  R20 0.815  R30 0.815

## --input text
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.778  R10 0.815  MRR 0.520  nDCG10 0.591  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.778  R10 0.815  MRR 0.534  nDCG10 0.602  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.778  R10 0.815  MRR 0.537  nDCG10 0.604  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.778  R10 0.815  MRR 0.552  nDCG10 0.615  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.778  R10 0.815  MRR 0.568  nDCG10 0.625  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.843  R10 0.907  MRR 0.581  nDCG10 0.659  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.843  R10 0.907  MRR 0.586  nDCG10 0.663  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.824  R10 0.907  MRR 0.573  nDCG10 0.654  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.824  R10 0.926  MRR 0.582  nDCG10 0.664  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.796  R10 0.907  MRR 0.581  nDCG10 0.656  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.861  R10 0.907  MRR 0.594  nDCG10 0.670  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.861  R10 0.907  MRR 0.600  nDCG10 0.674  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.843  R10 0.907  MRR 0.588  nDCG10 0.664  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.843  R10 0.907  MRR 0.596  nDCG10 0.671  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.815  R10 0.907  MRR 0.585  nDCG10 0.660  R20 0.981  R30 0.981
depth=30 mix=0.0                          R5 0.833  R10 0.889  MRR 0.581  nDCG10 0.655  R20 0.944  R30 0.981
depth=30 mix=1.0                          R5 0.833  R10 0.907  MRR 0.591  nDCG10 0.666  R20 0.944  R30 0.981
depth=30 mix=2.0                          R5 0.806  R10 0.907  MRR 0.584  nDCG10 0.661  R20 0.944  R30 0.981
depth=30 mix=4.0                          R5 0.824  R10 0.907  MRR 0.593  nDCG10 0.668  R20 0.944  R30 0.981
depth=30 mix=8.0                          R5 0.815  R10 0.907  MRR 0.581  nDCG10 0.656  R20 0.944  R30 0.981

## --input prod
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.796  R10 0.815  MRR 0.596  nDCG10 0.646  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.796  R10 0.815  MRR 0.596  nDCG10 0.646  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.796  R10 0.815  MRR 0.607  nDCG10 0.652  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.796  R10 0.815  MRR 0.619  nDCG10 0.660  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.787  R10 0.815  MRR 0.619  nDCG10 0.659  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.889  R10 0.907  MRR 0.646  nDCG10 0.707  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.889  R10 0.907  MRR 0.651  nDCG10 0.710  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.870  R10 0.907  MRR 0.661  nDCG10 0.715  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.870  R10 0.907  MRR 0.668  nDCG10 0.720  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.843  R10 0.889  MRR 0.632  nDCG10 0.686  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.907  R10 0.926  MRR 0.660  nDCG10 0.722  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.907  R10 0.926  MRR 0.668  nDCG10 0.727  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.889  R10 0.926  MRR 0.678  nDCG10 0.732  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.889  R10 0.926  MRR 0.685  nDCG10 0.737  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.861  R10 0.907  MRR 0.640  nDCG10 0.697  R20 0.981  R30 0.981
depth=30 mix=0.0                          R5 0.880  R10 0.926  MRR 0.647  nDCG10 0.712  R20 0.944  R30 0.981
depth=30 mix=1.0                          R5 0.880  R10 0.926  MRR 0.664  nDCG10 0.724  R20 0.944  R30 0.981
depth=30 mix=2.0                          R5 0.870  R10 0.926  MRR 0.675  nDCG10 0.729  R20 0.944  R30 0.981
depth=30 mix=4.0                          R5 0.870  R10 0.926  MRR 0.683  nDCG10 0.735  R20 0.944  R30 0.981
depth=30 mix=8.0                          R5 0.843  R10 0.907  MRR 0.637  nDCG10 0.695  R20 0.963  R30 0.981

## --input half
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.796  R10 0.815  MRR 0.686  nDCG10 0.703  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.796  R10 0.815  MRR 0.691  nDCG10 0.707  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.796  R10 0.815  MRR 0.698  nDCG10 0.714  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.796  R10 0.815  MRR 0.699  nDCG10 0.715  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.796  R10 0.815  MRR 0.685  nDCG10 0.707  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.880  R10 0.926  MRR 0.743  nDCG10 0.773  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.880  R10 0.926  MRR 0.740  nDCG10 0.770  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.843  R10 0.926  MRR 0.738  nDCG10 0.769  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.843  R10 0.926  MRR 0.737  nDCG10 0.769  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.852  R10 0.907  MRR 0.716  nDCG10 0.752  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.880  R10 0.944  MRR 0.758  nDCG10 0.789  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.880  R10 0.944  MRR 0.754  nDCG10 0.785  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.843  R10 0.944  MRR 0.752  nDCG10 0.784  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.843  R10 0.944  MRR 0.755  nDCG10 0.787  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.852  R10 0.926  MRR 0.734  nDCG10 0.769  R20 0.981  R30 0.981
depth=30 mix=0.0                          R5 0.880  R10 0.926  MRR 0.753  nDCG10 0.781  R20 0.981  R30 0.981
depth=30 mix=1.0                          R5 0.880  R10 0.926  MRR 0.750  nDCG10 0.777  R20 0.981  R30 0.981
depth=30 mix=2.0                          R5 0.843  R10 0.926  MRR 0.748  nDCG10 0.776  R20 0.981  R30 0.981
depth=30 mix=4.0                          R5 0.843  R10 0.926  MRR 0.752  nDCG10 0.781  R20 0.981  R30 0.981
depth=30 mix=8.0                          R5 0.852  R10 0.907  MRR 0.731  nDCG10 0.763  R20 0.981  R30 0.981

## --input w150 --depth 20
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.796  R10 0.815  MRR 0.666  nDCG10 0.687  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.796  R10 0.815  MRR 0.679  nDCG10 0.697  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.796  R10 0.815  MRR 0.680  nDCG10 0.698  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.796  R10 0.815  MRR 0.687  nDCG10 0.707  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.796  R10 0.815  MRR 0.664  nDCG10 0.692  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.861  R10 0.926  MRR 0.717  nDCG10 0.751  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.843  R10 0.926  MRR 0.727  nDCG10 0.759  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.843  R10 0.926  MRR 0.721  nDCG10 0.754  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.806  R10 0.926  MRR 0.721  nDCG10 0.759  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.815  R10 0.926  MRR 0.695  nDCG10 0.740  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.880  R10 0.944  MRR 0.735  nDCG10 0.769  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.861  R10 0.944  MRR 0.745  nDCG10 0.777  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.861  R10 0.944  MRR 0.739  nDCG10 0.772  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.824  R10 0.944  MRR 0.739  nDCG10 0.777  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.833  R10 0.944  MRR 0.713  nDCG10 0.758  R20 0.981  R30 0.981

## --model cross-encoder/ettin-reranker-17m-v1 --max-length 1024 --input text
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.639  R10 0.815  MRR 0.452  nDCG10 0.532  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.639  R10 0.815  MRR 0.456  nDCG10 0.536  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.639  R10 0.815  MRR 0.466  nDCG10 0.544  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.657  R10 0.815  MRR 0.481  nDCG10 0.556  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.694  R10 0.815  MRR 0.530  nDCG10 0.597  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.731  R10 0.889  MRR 0.497  nDCG10 0.586  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.731  R10 0.889  MRR 0.496  nDCG10 0.586  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.713  R10 0.889  MRR 0.497  nDCG10 0.585  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.694  R10 0.889  MRR 0.511  nDCG10 0.595  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.704  R10 0.889  MRR 0.545  nDCG10 0.625  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.731  R10 0.861  MRR 0.527  nDCG10 0.603  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.722  R10 0.889  MRR 0.522  nDCG10 0.609  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.741  R10 0.907  MRR 0.527  nDCG10 0.614  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.731  R10 0.889  MRR 0.531  nDCG10 0.611  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.722  R10 0.870  MRR 0.543  nDCG10 0.619  R20 0.981  R30 0.981
depth=30 mix=0.0                          R5 0.731  R10 0.815  MRR 0.513  nDCG10 0.581  R20 0.944  R30 0.981
depth=30 mix=1.0                          R5 0.722  R10 0.815  MRR 0.509  nDCG10 0.581  R20 0.926  R30 0.981
depth=30 mix=2.0                          R5 0.741  R10 0.861  MRR 0.517  nDCG10 0.594  R20 0.926  R30 0.981
depth=30 mix=4.0                          R5 0.731  R10 0.870  MRR 0.526  nDCG10 0.603  R20 0.944  R30 0.981
depth=30 mix=8.0                          R5 0.722  R10 0.870  MRR 0.541  nDCG10 0.618  R20 0.963  R30 0.981

## --model cross-encoder/ettin-reranker-17m-v1 --max-length 1024 --input prod
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.685  R10 0.815  MRR 0.470  nDCG10 0.542  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.685  R10 0.815  MRR 0.491  nDCG10 0.557  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.704  R10 0.815  MRR 0.503  nDCG10 0.566  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.713  R10 0.815  MRR 0.510  nDCG10 0.575  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.713  R10 0.815  MRR 0.518  nDCG10 0.583  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.694  R10 0.880  MRR 0.503  nDCG10 0.587  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.713  R10 0.898  MRR 0.535  nDCG10 0.609  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.769  R10 0.898  MRR 0.536  nDCG10 0.609  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.759  R10 0.898  MRR 0.540  nDCG10 0.615  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.750  R10 0.898  MRR 0.530  nDCG10 0.611  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.685  R10 0.880  MRR 0.528  nDCG10 0.605  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.704  R10 0.898  MRR 0.559  nDCG10 0.629  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.741  R10 0.880  MRR 0.561  nDCG10 0.625  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.741  R10 0.898  MRR 0.557  nDCG10 0.628  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.750  R10 0.880  MRR 0.530  nDCG10 0.607  R20 0.981  R30 0.981
depth=30 mix=0.0                          R5 0.667  R10 0.815  MRR 0.513  nDCG10 0.578  R20 0.954  R30 0.981
depth=30 mix=1.0                          R5 0.667  R10 0.833  MRR 0.547  nDCG10 0.605  R20 0.972  R30 0.981
depth=30 mix=2.0                          R5 0.741  R10 0.824  MRR 0.552  nDCG10 0.606  R20 0.972  R30 0.981
depth=30 mix=4.0                          R5 0.741  R10 0.861  MRR 0.551  nDCG10 0.616  R20 0.981  R30 0.981
depth=30 mix=8.0                          R5 0.731  R10 0.861  MRR 0.528  nDCG10 0.601  R20 0.981  R30 0.981

## --model cross-encoder/ettin-reranker-17m-v1 --max-length 1024 --input half --depth 20
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.759  R10 0.815  MRR 0.620  nDCG10 0.659  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.741  R10 0.815  MRR 0.627  nDCG10 0.663  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.741  R10 0.815  MRR 0.627  nDCG10 0.664  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.741  R10 0.815  MRR 0.621  nDCG10 0.664  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.796  R10 0.815  MRR 0.626  nDCG10 0.668  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.824  R10 0.907  MRR 0.684  nDCG10 0.731  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.824  R10 0.907  MRR 0.687  nDCG10 0.730  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.824  R10 0.907  MRR 0.679  nDCG10 0.726  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.796  R10 0.907  MRR 0.655  nDCG10 0.711  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.833  R10 0.889  MRR 0.640  nDCG10 0.697  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.843  R10 0.926  MRR 0.694  nDCG10 0.742  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.843  R10 0.926  MRR 0.701  nDCG10 0.745  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.843  R10 0.926  MRR 0.696  nDCG10 0.743  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.815  R10 0.926  MRR 0.672  nDCG10 0.728  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.852  R10 0.907  MRR 0.645  nDCG10 0.704  R20 0.981  R30 0.981

## --model cross-encoder/ettin-reranker-32m-v1 --max-length 1024 --input prod
candidates only                           R5 0.787  R10 0.815  MRR 0.565  nDCG10 0.623  R20 0.981  R30 0.981
depth=10 mix=0.0                          R5 0.657  R10 0.815  MRR 0.542  nDCG10 0.594  R20 0.981  R30 0.981
depth=10 mix=1.0                          R5 0.685  R10 0.815  MRR 0.544  nDCG10 0.595  R20 0.981  R30 0.981
depth=10 mix=2.0                          R5 0.685  R10 0.815  MRR 0.553  nDCG10 0.603  R20 0.981  R30 0.981
depth=10 mix=4.0                          R5 0.685  R10 0.815  MRR 0.556  nDCG10 0.605  R20 0.981  R30 0.981
depth=10 mix=8.0                          R5 0.731  R10 0.815  MRR 0.564  nDCG10 0.612  R20 0.981  R30 0.981
depth=15 mix=0.0                          R5 0.750  R10 0.898  MRR 0.609  nDCG10 0.663  R20 0.981  R30 0.981
depth=15 mix=1.0                          R5 0.778  R10 0.917  MRR 0.613  nDCG10 0.670  R20 0.981  R30 0.981
depth=15 mix=2.0                          R5 0.759  R10 0.917  MRR 0.610  nDCG10 0.668  R20 0.981  R30 0.981
depth=15 mix=4.0                          R5 0.722  R10 0.917  MRR 0.595  nDCG10 0.657  R20 0.981  R30 0.981
depth=15 mix=8.0                          R5 0.787  R10 0.880  MRR 0.579  nDCG10 0.637  R20 0.981  R30 0.981
depth=20 mix=0.0                          R5 0.796  R10 0.917  MRR 0.634  nDCG10 0.691  R20 0.981  R30 0.981
depth=20 mix=1.0                          R5 0.796  R10 0.935  MRR 0.636  nDCG10 0.696  R20 0.981  R30 0.981
depth=20 mix=2.0                          R5 0.778  R10 0.935  MRR 0.628  nDCG10 0.687  R20 0.981  R30 0.981
depth=20 mix=4.0                          R5 0.741  R10 0.935  MRR 0.600  nDCG10 0.665  R20 0.981  R30 0.981
depth=20 mix=8.0                          R5 0.769  R10 0.898  MRR 0.579  nDCG10 0.640  R20 0.981  R30 0.981
depth=30 mix=0.0                          R5 0.796  R10 0.880  MRR 0.625  nDCG10 0.676  R20 0.954  R30 0.981
depth=30 mix=1.0                          R5 0.778  R10 0.880  MRR 0.624  nDCG10 0.675  R20 0.954  R30 0.981
depth=30 mix=2.0                          R5 0.741  R10 0.917  MRR 0.621  nDCG10 0.678  R20 0.954  R30 0.981
depth=30 mix=4.0                          R5 0.722  R10 0.917  MRR 0.597  nDCG10 0.658  R20 0.963  R30 0.981
depth=30 mix=8.0                          R5 0.750  R10 0.880  MRR 0.576  nDCG10 0.634  R20 0.963  R30 0.981
```
