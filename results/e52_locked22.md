# E52 locked protocol on 22 cells

| Cell | anchor r | locked r | avg r | anchor PMT | locked PMT | avg PMT |
|---|---|---|---|---|---|---|
| PER/birdnet | 0.9372 | 0.9372 | 0.9419 | 0.2388 | 0.2421 | 0.2708 |
| PER/perch | 0.6933 | 0.7175 | 0.7175 | 0.1764 | 0.1708 | 0.1708 |
| NES/birdnet | 0.9743 | 0.9765 | 0.9711 | 0.5026 | 0.4691 | 0.4882 |
| NES/perch | 0.6997 | 0.7291 | 0.7291 | 0.3732 | 0.3695 | 0.3695 |
| UHH/birdnet | 0.9486 | 0.8815 | 0.9312 | 0.3127 | 0.2771 | 0.2916 |
| UHH/perch | 0.6852 | 0.9351 | 0.9351 | 0.2365 | 0.2542 | 0.2542 |
| HSN/birdnet | 0.9942 | 0.9979 | 0.9945 | 0.5033 | 0.4537 | 0.5017 |
| HSN/perch | 0.9441 | 0.9476 | 0.9476 | 0.3583 | 0.3286 | 0.3286 |
| CEB/birdnet | 0.8917 | 0.8572 | 0.8264 | 0.2452 | 0.2368 | 0.2529 |
| CEB/perch | 0.951 | 0.9724 | 0.9724 | 0.3464 | 0.342 | 0.342 |
| CEB/birdnetplus | 0.9288 | 0.9444 | 0.9463 | 0.3813 | 0.3869 | 0.4382 |
| XCM/birdnet | 0.9638 | 0.9619 | 0.849 | 0.9219 | 0.8905 | 0.8795 |
| XCM/perch | 0.9849 | 0.9604 | 0.9604 | 0.9497 | 0.9199 | 0.9199 |
| WUS/birdnet | 0.8703 | 0.7666 | 0.9218 | 0.3611 | 0.259 | 0.3212 |
| WUS/birdnetplus | 0.5244 | 0.6019 | 0.7022 | 0.4067 | 0.2956 | 0.3777 |
| WUS/perch | 0.3587 | 0.4873 | 0.4873 | 0.3302 | 0.2633 | 0.2633 |
| CEB/birdmae | 0.8206 | 0.7245 | 0.7245 | 0.3615 | 0.3311 | 0.3311 |
| WUS/birdmae | 0.1609 | 0.1609 | 0.1609 | 0.3635 | 0.3635 | 0.3635 |
| Kenya/birdmae | 0.4704 | 0.4704 | 0.4704 | 0.1831 | 0.1831 | 0.1831 |
| Kenya/birdnet | 0.7293 | 0.7293 | 0.5465 | 0.1858 | 0.1858 | 0.2091 |
| Kenya/perch | 0.736 | 0.6283 | 0.6283 | 0.2092 | 0.2073 | 0.2073 |
| Kenya/birdnetplus | 0.8655 | 0.5004 | 0.5088 | 0.2428 | 0.2961 | 0.2616 |

## Summary

- BirdSet: anchor {'mean_r': 0.8596, 'min_r': 0.6852, 'mean_pmt': 0.3377}, locked {'mean_r': 0.8903, 'min_r': 0.7175, 'mean_pmt': 0.3206}, avg {'mean_r': 0.896, 'min_r': 0.7175, 'mean_pmt': 0.3344}
- CEB: anchor {'mean_r': 0.898, 'min_r': 0.8206, 'mean_pmt': 0.3336}, locked {'mean_r': 0.8746, 'min_r': 0.7245, 'mean_pmt': 0.3242}, avg {'mean_r': 0.8674, 'min_r': 0.7245, 'mean_pmt': 0.341}
- XCM: anchor {'mean_r': 0.9744, 'min_r': 0.9638, 'mean_pmt': 0.9358}, locked {'mean_r': 0.9611, 'min_r': 0.9604, 'mean_pmt': 0.9052}, avg {'mean_r': 0.9047, 'min_r': 0.849, 'mean_pmt': 0.8997}
- WUS: anchor {'mean_r': 0.4786, 'min_r': 0.1609, 'mean_pmt': 0.3654}, locked {'mean_r': 0.5042, 'min_r': 0.1609, 'mean_pmt': 0.2954}, avg {'mean_r': 0.568, 'min_r': 0.1609, 'mean_pmt': 0.3314}
- Kenya: anchor {'mean_r': 0.7003, 'min_r': 0.4704, 'mean_pmt': 0.2052}, locked {'mean_r': 0.5821, 'min_r': 0.4704, 'mean_pmt': 0.2181}, avg {'mean_r': 0.5385, 'min_r': 0.4704, 'mean_pmt': 0.2153}

## LOCO

- r held BirdSet: picked anchor (design {'anchor': 0.7326, 'locked': 0.6976, 'avg': 0.6932}), test r 0.8596 pmt 0.3377
- r held CEB: picked anchor (design {'anchor': 0.7523, 'locked': 0.7439, 'avg': 0.7446}), test r 0.898 pmt 0.3336
- r held XCM: picked anchor (design {'anchor': 0.7592, 'locked': 0.7483, 'avg': 0.7532}), test r 0.9744 pmt 0.9358
- r held WUS: picked anchor (design {'anchor': 0.8455, 'locked': 0.8262, 'avg': 0.8112}), test r 0.4786 pmt 0.3654
- r held Kenya: picked avg (design {'anchor': 0.7962, 'locked': 0.8089, 'avg': 0.8177}), test r 0.5385 pmt 0.2153
- pmt held BirdSet: picked anchor (design {'anchor': 0.392, 'locked': 0.3686, 'avg': 0.3822}), test r 0.8596 pmt 0.3377
- pmt held CEB: picked anchor (design {'anchor': 0.3809, 'locked': 0.3572, 'avg': 0.3701}), test r 0.898 pmt 0.3336
- pmt held XCM: picked anchor (design {'anchor': 0.3159, 'locked': 0.2958, 'avg': 0.3113}), test r 0.9744 pmt 0.9358
- pmt held WUS: picked anchor (design {'anchor': 0.3738, 'locked': 0.3636, 'avg': 0.3722}), test r 0.4786 pmt 0.3654
- pmt held Kenya: picked anchor (design {'anchor': 0.4094, 'locked': 0.3808, 'avg': 0.398}), test r 0.7003 pmt 0.2052
