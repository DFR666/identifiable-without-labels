# E44 WUS and Kenya with BirdMAE-XCL

## WUS
- estimators r: {'source_prior': 0.683, 'mean_sig': 0.3137, 'mean_cs': 0.4157, 'anchor': 0.1613, 'bbse_sig': 0.6102, 'bbse_cs': 0.6615, 'acc_cs': 0.6829, 'agme': 0.7148}
- accepted ['clip_softmax']; selection {'selected': 'anchor_guard', 'r': 0.1609, 'tv': 0.5606, 'mass_ratio': 1.547}; anchor rule {'selected': 'anchor_guard', 'r': 0.1609}
- screening {'raw_0.5': {'macro_f1': 0.2912, 'micro_f1': 0.428}, 'pmt_bbse': {'macro_f1': 0.3542, 'micro_f1': 0.4101}, 'top_1': {'macro_f1': 0.3636, 'micro_f1': 0.4139}}

## Kenya
- estimators r: {'source_prior': 0.2651, 'mean_sig': 0.3693, 'mean_cs': 0.4056, 'anchor': 0.4713, 'bbse_sig': 0.2786, 'bbse_cs': 0.2492, 'acc_cs': 0.2604, 'agme': 0.3093}
- accepted ['clip_softmax']; selection {'selected': 'anchor_guard', 'r': 0.4704, 'tv': 0.4612, 'mass_ratio': 4.91}; anchor rule {'selected': 'anchor_guard', 'r': 0.4704}
- screening {'raw_0.5': {'macro_f1': 0.1424, 'micro_f1': 0.2166}, 'pmt_bbse': {'macro_f1': 0.1817, 'micro_f1': 0.2045}, 'top_1': {'macro_f1': 0.1365, 'micro_f1': 0.1622}}
