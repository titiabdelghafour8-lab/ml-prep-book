# Investigation 4: what a strong report contains

**What happens.** Near zero, tanh(z) is close to z, so each layer multiplies the size of the signal by about the scale s, forward and backward.
The gradient of layer l is (signal entering l) times (gradient coming back to l). With s below 1 these are about s^l and
s^(depth - l), so the product is the same for **every** layer, about s^depth.

**The trap.** At scale 0.5 the ratio between first and last layer is near 1, which looks healthy. But every gradient is about 1e-6, and the
network cannot learn. A ratio alone is not a diagnosis. Look at the absolute size too.

At scale 3, tanh saturates. The forward signal stays near 1 while the backward one is amplified, so the first layers get gradients hundreds of
times larger than the last one.

**The healthy zone.** For tanh it is slightly above 1. For ReLU it is sqrt(2) = 1.41: ReLU sets half of the
values to 0, which halves the mean square, and a factor of 2 in the variance restores it. That is the 2 / n_in of Section 4.10.

**Grade yourself**
- 1 point: you plotted all layers, not only two
- 1 point: you predicted the effect of depth (try 10, 20, 40) before running it
- 1 point: you explained why all layers vanish together when s < 1
- 1 point: you repeated it with `activation="relu"` and found its zone
- 1 point: you connected your result to training, by training one good and one bad setting
