# Answers for chapter 12

## Exercise 12.1
(a) The two embeddings are $f = (1, 1)$, so $h = \ln 2 + \ln 3 = \ln 6$ and $z = (0, \ln 6)$. The softmax is $p = (\frac17, \frac67)$, and the loss is $\ln 7 = 1.946$. Now back. $\bar z = (-\frac67, \frac67)$.
$\bar V = h\,\bar z = (-1.536, 1.536)$. $\bar h = \bar z V^\top = \frac67$. $\bar W = f^\top \bar h = (\frac67, \frac67)$. The first place gets $\frac67 \ln 2 = 0.594$ and the second one $\frac67 \ln 3 = 0.942$. Both are character 1, so
$\bar E = (0, 1.536, 0)$. With `+=`, only the last one stays: 0.942.

(b) The mean is 2 and the standard deviation 1, so $s = (-1, 1)$. With $\bar s = (1, 0)$: $\bar u = r\,(\bar s - \text{mean}(\bar s) - s \cdot \text{mean}(\bar s \cdot s)) = (1 - 0.5 - 0.5,\; 0 - 0.5 + 0.5) = (0, 0)$.
Without a formula: with two examples, the smaller one always becomes −1 and the larger one +1, wherever they are. If you move $u$ a little, nothing comes out differently. So the gradient must be zero. So never use batch normalization when each unit has only two values.

## Exercise 12.6, on the models of this chapter
Take Kneser-Ney with 6 characters and the trained network (start 0). Choose the share on the names for choices, never on the test names. The best share of the tables is 0.54. On the test names, the tables alone get 1.787, the network alone 1.810, and the mixture **1.730**. Its gain over the tables is 0.057 (95% interval 0.053 to 0.061). The two models make different mistakes, and that is worth more than a slightly better model of the same kind.

## Exercise 12.7
1. **The first loss is 9.** Knowing nothing costs $\ln 28 = 3.33$. The network is sure of wrong things. First look at the size of the first scores, and make the last weights small. If the scores are small and the loss is still 9, the loss is wrong, for example a sum instead of a mean.
2. **More units for one character.** On the names it has counted, no model with one character can beat the table of pairs. It gets 2.39 on new names, and the network has reached the same. More units cannot add information that is not in the input. Give it a longer context.
3. **Two units.** $1.81 / \ln 2 = 2.61$ bits per character. Model B has 2.55 and is better, if both really predicted the same characters, with the same end marks. Then compute the difference in pairs, with an interval.
4. **Right gradients, and it diverges.** The check proves that the direction is right. It says nothing about the length of the step. Lower the rate first (Section 5.2). Then look at the first loss, and at the size of the gradients.
5. **1.40 is too good.** Our best is 1.81. The number of the record belongs to a place, and several places share a name. The model has seen many of the held-out names. Count how many are in the training part, and split by name.

## Explain it out loud
1. The probability of every possible next piece, given the ones before. To write, draw one piece from these probabilities, add it to the text, and ask again, until the end mark comes. The probability of a whole text is the product of these steps.
2. The number of possible contexts grows by the size of the alphabet with each character. Most contexts occur once or never, so their row is a guess. Way one: let the row lean on the shorter context, more when it has few counts. Way two: a model that shares what it learns between similar contexts, such as a network with embeddings.
3. A look-up copies one row to every place where the character occurs. The gradient of a copy is a sum, so row $c$ gets the sum of the gradients of all its places. With one-hot rows: $e = OE$, so $\bar E = O^\top \bar e$. `E[x] += de` reads all rows first and writes them back one after another, so that only the last one of each character stays.
4. Predicted minus true, divided by N. For the last layer: $h^\top \bar z$ for the weights, the sum over the rows for the bias, and $\bar z V^\top$ goes on. Times $1 - h^2$. The same three results for the first layer. Then reshape, and add each part to the row of its character.
5. A wrong gradient can still point roughly downhill, and the other weights learn around the error. In our example the loss fell almost like the right one, and ended 0.01 to 0.02 higher. The proof is a comparison with differences, or with an independent engine, per array, in double precision, at weights where the gradients are not almost zero.
6. The logarithm of the number of classes: equal chances for all. Ten times more means that the network is sure of wrong answers. Usually the last weights are too large. It wastes the first part of the training and can push units into the flat part of tanh.
7. The mean and the variance come from the whole batch. If one example moves, both move, and so do the standardized values of all others. So the gradient of one example contains terms from the others.
8. Compare both on the same new examples, in pairs. Draw whole groups for the interval, here names. Train from several starts: is the gain larger than the difference between starts? Then the cost: training, answers per second, one more system to maintain. A real gain of 1% can still not be worth it.
