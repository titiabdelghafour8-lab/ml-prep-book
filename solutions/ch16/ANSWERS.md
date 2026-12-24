# Answers for chapter 16

## Exercise 16.1
(a) One output looks at $3 \cdot 3 \cdot 3 = 27$ numbers. With 64 kinds of outputs and one bias each: $27 \cdot 64 + 64 = 1{,}792$ weights. It is used at $32 \cdot 32$ places: $1024 \cdot 27 \cdot 64 = 1{,}769{,}472$ multiplications. The full layer has $3072 \cdot 65{,}536 + 65{,}536 = 201{,}392{,}128$ weights. The convolution has 112,000 times fewer weights, but each one works 1,024 times.

(b) Gaps 1, 2, 4 with kernel 3: $1 + 2 \cdot (1 + 2 + 4) = 15$. With strides: the first layer sees 3 places, and its outputs are 2 apart. The second adds $2 \cdot 2$, which gives 7, and its outputs are 4 apart. The third adds $2 \cdot 4$: 15 again. The first stack gives an output for every place, the second one only for every fourth. With kernel 2 and doubling gaps, $L$ layers see $2^L$ places. $2^{16} = 65{,}536$ is too small, so 17 layers.

(c) The gradient is $w^{40}$. For $w = 0.9$ it is 0.015, for $w = 1.1$ it is 45, and for $w = 1$ with the slope 0.8 it is $0.8^{40} = 0.00013$. The way back is a product with 40 factors: it explodes or vanishes, if the factor is not very close to 1.

(d) The scores are 2, 1 and 0. The loss is $\ln(e^2 + e + 1) - 2 = 0.408$. With the temperature 0.1 the scores are 10, 5 and 0, and the loss is 0.007. If all vectors are equal: $\ln 3 = 1.099$, for every temperature.

(e) With $b = 0$, half of the state is left after 1 place. With $b = 4$, $z = 0.982$, and $\ln 0.5/\ln 0.982 = 38$ places.

## Exercise 16.7
1. **Skin.** A convolution gives the same answer when the spot is somewhere else. It does not when the spot is *turned*. Show the training turned copies, since here the angle says nothing. Then test it: turn one picture, and compare the answers.
2. **Customers.** Neighbours in a table have no meaning. If you swap two columns, nothing should change, but a convolution changes. Use boosted trees or a linear model (Chapters 6 and 7).
3. **Baskets.** A basket has no order, and the network reads one. Bread, milk and milk, bread get two different answers. Give each product a vector, and add the vectors: a sum does not know the order.
4. **Machine.** The pattern is 3 seconds long and can be anywhere: a convolution that sees a few seconds, then the maximum over the hour. A recurrent network would have to carry the sign over up to 3,600 steps.
5. **98%.** How many candidates does the search have, and does the same place stand on both sides of the split? Split by groups, search among as many names as the user, and compare with the edit distance.
6. **Rain.** Here the place matters: behind the mountain it is dry. A convolution uses the same weights everywhere and cannot know where it is. Give it the place as an input, for example the height and the coordinates.

## Explain it out loud
1. The same weights at every place. Then it has far fewer weights, each one learns from all places, and a pattern is recognized wherever it stands. This is right if a pattern means the same everywhere. It is wrong if the place itself matters.
2. A layer with kernel $k$ and gap $g$ adds $(k-1)g$ places. With the gaps 1, 2, 4 and so on, and kernel 2, $L$ layers see $2^L$ places. Without growing gaps, only $L + 1$.
3. The last state depends on the first input through all states between. The gradient is a product with one factor per place: the weight matrix and the slopes of tanh. If it makes vectors shorter on average, the product goes to 0 exponentially.
4. The new state is a mixture of the old one and a proposal. If the gate is near 1, the state passes almost unchanged, and so does the gradient. But PyTorch starts the gate at 1/2, and then a gated network forgets almost as fast as a simple one. A positive bias repairs it.
5. The network gives every word the same vector. All pairs are at distance 0 then, and the loss is perfect. Something must push different words apart: other examples in a softmax.
6. The temperature divides the cosines before the softmax. A small one looks almost only at the most similar wrong answers. A large one treats all alike.
7. The same place, or the same spelling, can be in both parts. Then the test asks for things that the model has seen. I join everything that is connected into groups, and split the groups.
8. A simple method, such as the edit distance. The same network without training. And the same split and number of candidates for all.
