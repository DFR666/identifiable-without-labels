# E43 CEB BirdMAE-XCL

- estimators r: {'source_prior': 0.0298, 'mean_sig': 0.4141, 'mean_cs': 0.5019, 'anchor': 0.8204, 'top3': 0.6283, 'bbse_sig': 0.6935, 'bbse_cs': 0.7245, 'acc_cs': 0.1644, 'agme': 0.2514}
- gate: sigmoid accept=False (neg 0.1696, sat 0.639), clip-softmax accept=True (neg 0.0146, sat 0.001)
- protocol selected clip_softmax: r 0.7245 TV 0.3949 mass ratio 0.452
- anchor rule selected clip_softmax: r 0.7245
- screening: {'raw_0.5': {'macro_f1': 0.0109, 'micro_f1': 0.0006}, 'pmt_bbse': {'macro_f1': 0.3311, 'micro_f1': 0.3627}, 'top_1': {'macro_f1': 0.3207, 'micro_f1': 0.3419}}
