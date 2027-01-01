# E38 locked protocol and LOCO

## Locked (pre-WUS) rule vs three-way average

| Cell | locked r | locked PMT | avg r | avg PMT |
|---|---|---|---|---|
| PER/birdnet | 0.937 | 0.242 | 0.942 | 0.271 |
| PER/perch | 0.718 | 0.171 | 0.718 | 0.171 |
| NES/birdnet | 0.977 | 0.469 | 0.971 | 0.488 |
| NES/perch | 0.729 | 0.369 | 0.729 | 0.369 |
| UHH/birdnet | 0.881 | 0.277 | 0.931 | 0.292 |
| UHH/perch | 0.935 | 0.254 | 0.935 | 0.254 |
| HSN/birdnet | 0.998 | 0.454 | 0.995 | 0.502 |
| HSN/perch | 0.948 | 0.329 | 0.948 | 0.329 |
| CEB/birdnet | 0.857 | 0.237 | 0.826 | 0.253 |
| CEB/perch | 0.972 | 0.342 | 0.972 | 0.342 |
| CEB/birdnetplus | 0.944 | 0.387 | 0.946 | 0.438 |
| XCM/birdnet | 0.962 | 0.890 | 0.849 | 0.879 |
| XCM/perch | 0.960 | 0.920 | 0.960 | 0.920 |
| WUS/birdnet | 0.767 | 0.259 | 0.922 | 0.321 |
| WUS/birdnetplus | 0.602 | 0.296 | 0.702 | 0.378 |

## LOCO weights

- held-out BirdSet: chosen w = (0.0, 0.0, 1.0); test r 0.860, PMT 0.336; fixed equal weights r 0.770, PMT 0.301
- held-out CEB: chosen w = (0.0, 0.0, 1.0); test r 0.924, PMT 0.353; fixed equal weights r 0.725, PMT 0.336
- held-out XCM: chosen w = (0.0, 0.0, 1.0); test r 0.974, PMT 0.873; fixed equal weights r 0.813, PMT 0.874
- held-out WUS: chosen w = (0.0, 0.2, 0.8); test r 0.726, PMT 0.364; fixed equal weights r 0.812, PMT 0.350

## LOCO selection rule (candidates: anchor, locked, avg)

- criterion pmt, held-out BirdSet: picked anchor (design {'anchor': 0.5160428571428571, 'locked': 0.4758142857142857, 'avg': 0.5044857142857143}); test r 0.860, PMT 0.338
- criterion pmt, held-out CEB: picked anchor (design {'anchor': 0.4451, 'locked': 0.4108416666666667, 'avg': 0.4311416666666667}); test r 0.924, PMT 0.324
- criterion pmt, held-out XCM: picked anchor (design {'anchor': 0.3417307692307692, 'locked': 0.3142615384615385, 'avg': 0.33903076923076925}); test r 0.974, PMT 0.936
- criterion pmt, held-out WUS: picked anchor (design {'anchor': 0.4266384615384615, 'locked': 0.4108615384615385, 'avg': 0.4236846153846154}); test r 0.697, PMT 0.384
- criterion r, held-out BirdSet: picked avg (design {'anchor': 0.8735571428571429, 'locked': 0.8663999999999998, 'avg': 0.8826428571428572}); test r 0.896, PMT 0.334
- criterion r, held-out CEB: picked avg (design {'anchor': 0.8516666666666667, 'locked': 0.8677666666666668, 'avg': 0.8834499999999998}); test r 0.915, PMT 0.344
- criterion r, held-out XCM: picked avg (design {'anchor': 0.849446153846154, 'locked': 0.8665307692307693, 'avg': 0.8874692307692307}); test r 0.905, PMT 0.900
- criterion r, held-out WUS: picked locked (design {'anchor': 0.8920615384615386, 'locked': 0.9091307692307692, 'avg': 0.9017307692307692}); test r 0.684, PMT 0.277
